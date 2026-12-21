// 对应 InfiniTrain/src/core/ccl/cuda/nccl_impl.cc，把 NCCL 调用逐一换成 CNCL。
//
// CNCL 与 NCCL 的关键差异（已对 cncl.h 核对）：
//   1) 集合通信 API 多一个末参 cnrtQueue_t queue（对应 NCCL 的 cudaStream_t）。
//      框架传进来的 Stream* 经 dynamic_cast<MluStream*> 取 mlu_queue()。
//   2) UniqueId 叫 cnclCliqueId（128B + 8B hash），由 cnclGetCliqueId 产生。
//   3) 单进程多卡初始化用 cnclInitComms(comms, num_comm, dev_list, rank_list, nrank, clique_id)，
//      不是 NCCL 的 ncclCommInitAll。框架 CommInitAll(comms, ndev, devlist) 传进来的是
//      通信组的全局 rank 数组，这里把 rank_list[i]=i（组内下标）、dev_list[i]=devlist[i]%DeviceCount()，
//      再 cnrtSetDevice 到每张卡后调 cnclInitComms。
//   4) cnclDataType_t：cnclHalf/cnclBfloat16/cnclFloat32/cnclInt8/cnclInt16/cnclInt32/cnclInt64/
//      cnclUint8/cnclUint16/cnclUint32/cnclUint64（注意 cncl.h 无 cnclFloat64）。
//      int64 映射到 cnclInt64：框架的 ProcessGroup::Scatter 按原始 dtype 下发 token 等整型张量。
//   5) cnclReduceOp_t 只有 cnclSum/cnclProd/cnclMax/cnclMin，没有 cnclAvg。
//      框架 ReduceOpType::kAvg（DDP 默认 average_in_collective=true 时梯度 AllReduce、
//      以及 example 的 loss AllReduce 都会用到）在此实现为 cnclSum 后原地乘 1/nrank
//      （kernels::mlu::ScalarForwardLaunch，与集合通信同一条 queue，顺序天然保证）。
//      只映射 Sum 不缩放是错的：2 卡 smoke 的 loss 会变成 2 倍、梯度被放大 world_size 倍。
//   6) CNCL 有原生 cnclAlltoAll（见 cncl.h:1508），直接调用，无需 Send/Recv 回退。
//   7) CNCL 有 cnclGetCommAsyncError（见 cncl.h:1698），GetAsyncError 据此报告 CclStatus。
//   8) Send 的完成语义要对齐 NCCL：ncclSend 入队即返回，不要求对端 Recv 已在执行；
//      cnclSend 会占住所在 queue 直到对端 Recv 的设备任务执行。框架按 NCCL 语义在一条
//      通信流上交替收发，直接入队会让 PP 1F1B n>=2 循环等待。所以 Send 先把数据拷进
//      后端暂存区，真正的 cnclSend 放到每个 (comm, peer) 一条的后端 queue 上做；进程
//      退出前要等这些在途 cnclSend 送达（SendChannel 析构），多进程模式下发送方会先于
//      对端 Recv 退出，否则最后一份梯度随进程丢失。组调用（Scatter / Gather）内的 Send 例外：
//      CNCL 要求同一个 comm 在一次组调用里只用一个队列，所以组内直接发在框架给的通信流上。

#include "cncl_impl.h"

#include <chrono>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <cnrt.h>
#include <glog/logging.h>

#include "infini_train/include/common/common.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/runtime/runtime_common.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/nn/parallel/reduce_op_type.h"

#include "cncl_common.h"
#include "common/common_mlu.h"
#include "kernels/mlu_kernel_api.h"
#include "runtime/mlu_runtime_common.h"

namespace infini_train::core {
namespace {

// CNRT_CHECK / CNCL_CHECK 是在 common_mlu.h 里 #define 的预处理宏，不属于任何
// 命名空间，包含该头后即全局可用，无需 using。

inline const std::unordered_map<DataType, cnclDataType_t> &CnclDtypeMap() {
    static const std::unordered_map<DataType, cnclDataType_t> map = {
        {DataType::kINT8, cnclInt8},         {DataType::kUINT8, cnclUint8},     {DataType::kINT16, cnclInt16},
        {DataType::kUINT16, cnclUint16},     {DataType::kINT32, cnclInt32},     {DataType::kUINT32, cnclUint32},
        {DataType::kUINT64, cnclUint64},     {DataType::kINT64, cnclInt64},     {DataType::kFLOAT16, cnclHalf},
        {DataType::kBFLOAT16, cnclBfloat16}, {DataType::kFLOAT32, cnclFloat32},
    };
    return map;
}

// 框架 ReduceOpType → cnclReduceOp_t。kAvg 无对应算子，这里只返回 cnclSum；
// 平均语义由调用方在集合通信之后用 ScaleAvg 补上（见文件头注释 5）。
inline cnclReduceOp_t ToCnclReduceOp(nn::parallel::comm::ReduceOpType op) {
    switch (op) {
    case nn::parallel::comm::ReduceOpType::kSum:
        return cnclSum;
    case nn::parallel::comm::ReduceOpType::kProd:
        return cnclProd;
    case nn::parallel::comm::ReduceOpType::kMin:
        return cnclMin;
    case nn::parallel::comm::ReduceOpType::kMax:
        return cnclMax;
    case nn::parallel::comm::ReduceOpType::kAvg:
        return cnclSum;
    }
    LOG(FATAL) << "Unsupported ReduceOpType: " << static_cast<int>(op);
    return cnclSum;
}

inline cnclDataType_t ToCnclDtype(DataType dtype) {
    const auto &map = CnclDtypeMap();
    auto it = map.find(dtype);
    CHECK(it != map.end()) << "CNCL does not support dtype " << static_cast<int>(dtype);
    return it->second;
}

inline cnclComm_t GetCnclComm(const CclComm *comm) {
    auto *cncl_comm = dynamic_cast<const CnclComm *>(comm);
    CHECK_NOTNULL(cncl_comm);
    return cncl_comm->cncl_comm();
}

inline void SetCnclComm(CclComm *comm, cnclComm_t cncl_comm) {
    auto *typed = dynamic_cast<CnclComm *>(comm);
    CHECK_NOTNULL(typed);
    typed->set_cncl_comm(cncl_comm);
}

inline const cnclCliqueId &GetCnclCliqueId(const CclUniqueId &unique_id) {
    auto *cncl_uid = dynamic_cast<const CnclUniqueId *>(&unique_id);
    CHECK_NOTNULL(cncl_uid);
    return *cncl_uid->cncl_clique_id();
}

inline cnrtQueue_t GetMluQueue(Stream *stream) {
    auto *mlu_stream = dynamic_cast<infini_train::core::mlu::MluStream *>(stream);
    CHECK_NOTNULL(mlu_stream);
    return mlu_stream->mlu_queue();
}

inline kernels::mlu::MluScalarType ToMluScalarType(DataType dtype) {
    switch (dtype) {
    case DataType::kFLOAT16:
        return kernels::mlu::MluScalarType::kF16;
    case DataType::kBFLOAT16:
        return kernels::mlu::MluScalarType::kBF16;
    case DataType::kFLOAT32:
        return kernels::mlu::MluScalarType::kF32;
    default:
        LOG(FATAL) << "CNCL kAvg scaling does not support dtype " << static_cast<int>(dtype);
    }
    return kernels::mlu::MluScalarType::kF32;
}

// kAvg = Sum + 原地乘 1/nrank。CNCL 无 cnclAvg，Sum 完成后用后端的标量乘
// kernel 在原地缩放：ScalarForwardLaunch 每元素读自己写自己，out==in 安全；
// 它跑在 process_group 传入的同一台设备当前 stream（MluStream::mlu_queue）
// 上，与前面的 cncl 集合通信天然保序，无需额外同步。
// root_only：Reduce 只有 root 收到有效结果，非 root 不缩放。
void ScaleAvg(void *buf, size_t count, DataType dtype, const CclComm *comm, Stream *stream, bool root_only, int root) {
    int nrank = 0;
    CNCL_CHECK(cnclGetCommCount(&nrank, GetCnclComm(comm)));
    CHECK_GT(nrank, 0);
    if (root_only) {
        int myrank = 0;
        CNCL_CHECK(cnclGetCommRank(&myrank, GetCnclComm(comm)));
        if (myrank != root) {
            return;
        }
    }
    kernels::mlu::ScalarForwardLaunch(buf, buf, 1.0f / nrank, kernels::mlu::MluBinaryOp::kMul, ToMluScalarType(dtype),
                                      static_cast<int64_t>(count), GetMluQueue(stream));
}

// 组调用（CclGroupGuard）按线程计数。组调用内的点对点发送不能走后台暂存队列：CNCL 要求同一个 comm 在
// 一次组调用里只用一个队列，所以组内要像 NCCL 那样直接发在框架给的通信流上（见 CnclImpl::Send）。
int *GroupCallDepth() {
    static thread_local int depth = 0;
    return &depth;
}

} // namespace

Device::DeviceType CnclImpl::Type() const { return Device::DeviceType::kPrivateUse1; }

void CnclImpl::GroupStart() const {
    CNCL_CHECK(cnclGroupStart());
    ++*GroupCallDepth();
}

void CnclImpl::GroupEnd() const {
    CNCL_CHECK(cnclGroupEnd());
    --*GroupCallDepth();
}

void CnclImpl::GetAsyncError(const CclComm *comm, CclStatus *async_error) const {
    // cnclGetCommAsyncError 返回 CNCL_RET_SUCCESS 表示无异步错误，否则返回错误码。
    // 这里只报告状态、不直接 FATAL：框架会在适当时机处理 kError。
    cnclResult_t cncl_err = cnclGetCommAsyncError(GetCnclComm(comm));
    if (async_error != nullptr) {
        *async_error = (cncl_err == CNCL_RET_SUCCESS) ? CclStatus::kSuccess : CclStatus::kError;
    }
}

void CnclImpl::GetUniqueId(CclUniqueId **unique_id) const {
    CHECK_NOTNULL(unique_id);
    if (*unique_id == nullptr) {
        *unique_id = new CnclUniqueId();
    }
    auto *cncl_uid = dynamic_cast<CnclUniqueId *>(*unique_id);
    CHECK_NOTNULL(cncl_uid);
    CNCL_CHECK(cnclGetCliqueId(cncl_uid->cncl_clique_id()));
}

// 框架单进程多卡路径（process_group.cc InitSingleProcess）调用本函数，
// devlist 是该通信组的全局 rank：整世界时为 [0,1,...,ndev-1]，TP4 x DP2 的
// DP 组则是 {0,2} 这类非连续列表。框架按“组内下标”使用 group rank
// （global_group_rank_map_），CNCL 也要求 rank_list 小于 nrank，
// 所以 rank_list[i] 必须传位置 i，不能传全局 rank。
// dev_list[i] 取该 rank 所在的卡，用同一个 clique_id 一次性初始化所有卡。
void CnclImpl::CommInitAll(CclComm **comms, int ndev, const int *devlist) const {
    CHECK_NOTNULL(comms);
    CHECK_GT(ndev, 0);
    CHECK_NOTNULL(devlist);

    auto *guard_impl = GetDeviceGuardImpl(Device::DeviceType::kPrivateUse1);
    const int device_count = guard_impl->DeviceCount();
    CHECK_GT(device_count, 0);

    cnclCliqueId clique_id{};
    CNCL_CHECK(cnclGetCliqueId(&clique_id));

    std::vector<int> dev_list(static_cast<size_t>(ndev));
    std::vector<int> rank_list(static_cast<size_t>(ndev));
    std::vector<cnclComm_t> cncl_comms(static_cast<size_t>(ndev), nullptr);

    int current_device = -1;
    MLU_CNRT_CHECK(cnrtGetDevice(&current_device));

    for (int i = 0; i < ndev; ++i) {
        rank_list[static_cast<size_t>(i)] = i;
        dev_list[static_cast<size_t>(i)] = devlist[i] % device_count;
        if (comms[static_cast<size_t>(i)] == nullptr) {
            comms[static_cast<size_t>(i)] = new CnclComm();
        }
    }

    // cnclInitComms 签名：cnclComm_t* comms, int num_comm,
    // const int* dev_list, const int* rank_list, int nrank, cnclCliqueId_t clique_id。
    // 注意 cnclCliqueId_t 是 typedef struct cnclCliqueId*（指针），所以传 &clique_id。
    // 它内部会逐卡 cnrtSetDevice，不需要调用方预先切卡。
    CNCL_CHECK(cnclInitComms(cncl_comms.data(), ndev, dev_list.data(), rank_list.data(), ndev, &clique_id));

    for (int i = 0; i < ndev; ++i) { SetCnclComm(comms[static_cast<size_t>(i)], cncl_comms[static_cast<size_t>(i)]); }

    // 恢复调用前的 device
    MLU_CNRT_CHECK(cnrtSetDevice(current_device));
}

void CnclImpl::CommInitRank(CclComm **comm, int nranks, const CclUniqueId &unique_id, int rank) const {
    CHECK_NOTNULL(comm);
    CHECK_GT(nranks, 0);
    CHECK_GE(rank, 0);
    CHECK_LT(rank, nranks);

    if (*comm == nullptr) {
        *comm = new CnclComm();
    }

    // cnclCommInitRankConfig 签名：cnclComm_t*, int nrank,
    // const cnclCliqueId_t clique_id, int myrank, cnclCommConfig_t config。
    // clique_id 是 cnclCliqueId*（typedef struct cnclCliqueId*），需要取地址。
    // config 传 nullptr 表示用默认配置（cncl.h 注释明确支持）。
    auto *cncl_uid = dynamic_cast<const CnclUniqueId *>(&unique_id);
    CHECK_NOTNULL(cncl_uid);
    cnclCliqueId clique_id = *cncl_uid->cncl_clique_id(); // 拷一份，取地址传给 C 接口
    cnclComm_t cncl_comm = nullptr;
    cnclCommConfig_t config = nullptr;
    CNCL_CHECK(cnclCommInitRankConfig(&cncl_comm, nranks, &clique_id, rank, config));

    SetCnclComm(*comm, cncl_comm);
}

void CnclImpl::CommDestroy(CclComm *comm) const {
    if (comm == nullptr) {
        return;
    }
    CNCL_CHECK(cnclFreeComm(GetCnclComm(comm)));
    SetCnclComm(comm, nullptr);
}

void CnclImpl::AllReduce(const void *sendbuff, void *recvbuff, size_t count, DataType dtype,
                         nn::parallel::comm::ReduceOpType reduce_op, const CclComm *comm, Stream *stream) const {
    CNCL_CHECK(cnclAllReduce(sendbuff, recvbuff, count, ToCnclDtype(dtype), ToCnclReduceOp(reduce_op),
                             GetCnclComm(comm), GetMluQueue(stream)));
    if (reduce_op == nn::parallel::comm::ReduceOpType::kAvg) {
        ScaleAvg(recvbuff, count, dtype, comm, stream, /*root_only=*/false,
                 /*root=*/0);
    }
}

void CnclImpl::Broadcast(const void *sendbuff, void *recvbuff, size_t count, DataType dtype, int root,
                         const CclComm *comm, Stream *stream) const {
    // 框架按 NCCL 语义在非根 rank 传 nullptr；cnclBroadcast 要求 sendbuff 非空（只有根 rank 读它的内容）。
    CNCL_CHECK(cnclBroadcast(sendbuff != nullptr ? sendbuff : recvbuff, recvbuff, count, ToCnclDtype(dtype), root,
                             GetCnclComm(comm), GetMluQueue(stream)));
}

void CnclImpl::Reduce(const void *sendbuff, void *recvbuff, size_t count, DataType dtype,
                      nn::parallel::comm::ReduceOpType reduce_op, int root, const CclComm *comm, Stream *stream) const {
    CNCL_CHECK(cnclReduce(sendbuff, recvbuff, count, ToCnclDtype(dtype), ToCnclReduceOp(reduce_op), root,
                          GetCnclComm(comm), GetMluQueue(stream)));
    if (reduce_op == nn::parallel::comm::ReduceOpType::kAvg) {
        ScaleAvg(recvbuff, count, dtype, comm, stream, /*root_only=*/true, root);
    }
}

void CnclImpl::AllGather(const void *sendbuff, void *recvbuff, size_t count, DataType dtype, const CclComm *comm,
                         Stream *stream) const {
    CNCL_CHECK(cnclAllGather(sendbuff, recvbuff, count, ToCnclDtype(dtype), GetCnclComm(comm), GetMluQueue(stream)));
}

void CnclImpl::ReduceScatter(const void *sendbuff, void *recvbuff, size_t recv_count, DataType dtype,
                             nn::parallel::comm::ReduceOpType reduce_op, const CclComm *comm, Stream *stream) const {
    CNCL_CHECK(cnclReduceScatter(sendbuff, recvbuff, recv_count, ToCnclDtype(dtype), ToCnclReduceOp(reduce_op),
                                 GetCnclComm(comm), GetMluQueue(stream)));
    if (reduce_op == nn::parallel::comm::ReduceOpType::kAvg) {
        // scatter 后每个 rank 拿到的是自己的 chunk，各自缩放即可。
        ScaleAvg(recvbuff, recv_count, dtype, comm, stream, /*root_only=*/false,
                 /*root=*/0);
    }
}

// CNCL 有原生 cnclAlltoAll（见 cncl.h:1508），直接调用，不走 Send/Recv 回退。
void CnclImpl::AlltoAll(const void *sendbuff, void *recvbuff, size_t count, DataType dtype, const CclComm *comm,
                        Stream *stream) const {
    CHECK_NE(sendbuff, recvbuff) << "CnclImpl::AlltoAll does not support in-place.";
    CNCL_CHECK(cnclAlltoAll(sendbuff, recvbuff, count, ToCnclDtype(dtype), GetCnclComm(comm), GetMluQueue(stream)));
}

namespace {

// Send 的暂存区（见文件头注释 8）。done 在发送 queue 上记录，触发后这块才能复用；
// 暂存区只增不减，随进程退出。
struct SendBuffer {
    void *ptr = nullptr;
    size_t capacity = 0;
    bool in_flight = false;
    Event *done = nullptr;
};

// 退出等待的截止时间，所有通道共用（从第一个通道析构起 10 分钟）。
std::chrono::steady_clock::time_point ExitDrainDeadline() {
    static const auto deadline = std::chrono::steady_clock::now() + std::chrono::minutes(10);
    return deadline;
}

struct SendChannel {
    Stream *queue = nullptr;
    std::vector<std::unique_ptr<SendBuffer>> buffers;

    // 进程退出时等本通道在途的 cnclSend 送达：多进程模式下发送方会先于对端 Recv 退出，不等则最后一份梯度随进程丢失。
    ~SendChannel() {
        auto *guard = GetDeviceGuardImpl(Device::DeviceType::kPrivateUse1);
        while (std::chrono::steady_clock::now() < ExitDrainDeadline()) {
            bool in_flight = false;
            for (auto &buffer : buffers) {
                if (!buffer->in_flight) {
                    continue;
                }
                if (guard->EventQuery(buffer->done) != RuntimeStatus::kNotReady) {
                    buffer->in_flight = false; // kSuccess = 已送达；kError = 查不了，等也无益
                }
                in_flight = in_flight || buffer->in_flight;
            }
            if (!in_flight) {
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    }
};

// 每个 (comm, peer) 一条发送 queue，故意不销毁（同 MluStream 的考虑）。
SendChannel *GetSendChannel(cnclComm_t comm, int peer) {
    static std::mutex mu;
    static std::map<std::pair<cnclComm_t, int>, SendChannel> channels;
    std::lock_guard<std::mutex> lock(mu);
    auto &channel = channels[{comm, peer}];
    if (channel.queue == nullptr) {
        auto *guard = GetDeviceGuardImpl(Device::DeviceType::kPrivateUse1);
        int low = 0, high = 0;
        guard->GetStreamPriorityRange(&low, &high);
        channel.queue = guard->CreateStreamWithPriority(guard->GetDevice(), high);
    }
    return &channel;
}

// 回收已传完的暂存区，并取一块容量够的空闲块；没有就新申请（同步 cnrtMalloc，
// 只在该通道首次遇到更大尺寸时发生）。
SendBuffer *AcquireSendBuffer(SendChannel *channel, size_t bytes) {
    auto *guard = GetDeviceGuardImpl(Device::DeviceType::kPrivateUse1);
    for (auto &buffer : channel->buffers) {
        if (buffer->in_flight && guard->EventQuery(buffer->done) == RuntimeStatus::kSuccess) {
            buffer->in_flight = false;
        }
    }
    for (auto &buffer : channel->buffers) {
        if (!buffer->in_flight && buffer->capacity >= bytes) {
            return buffer.get();
        }
    }
    auto buffer = std::make_unique<SendBuffer>();
    guard->Malloc(&buffer->ptr, bytes);
    buffer->capacity = bytes;
    guard->EventCreateWithFlags(&buffer->done, EventFlag::kDisableTiming);
    channel->buffers.push_back(std::move(buffer));
    return channel->buffers.back().get();
}

} // namespace

void CnclImpl::Send(const void *buff, size_t count, DataType dtype, int peer, const CclComm *comm,
                    Stream *stream) const {
    // 组调用内（框架的 Scatter / Gather）：直接发在框架给的通信流上，不走暂存队列（见 GroupCallDepth）。
    if (*GroupCallDepth() > 0) {
        CNCL_CHECK(cnclSend(const_cast<void *>(buff), count, ToCnclDtype(dtype), peer, GetCnclComm(comm),
                            GetMluQueue(stream)));
        return;
    }
    const size_t bytes = count * kDataTypeToSize.at(dtype);
    SendChannel *channel = GetSendChannel(GetCnclComm(comm), peer);
    SendBuffer *staging = AcquireSendBuffer(channel, bytes);
    staging->in_flight = true;
    auto *guard = GetDeviceGuardImpl(Device::DeviceType::kPrivateUse1);

    // 框架通信流上只留下这次拷贝；之后的 done 事件不等对端。
    guard->MemcpyAsync(staging->ptr, buff, bytes, MemcpyKind::kD2D, stream);
    Event *ready = nullptr;
    guard->EventCreateWithFlags(&ready, EventFlag::kDisableTiming);
    guard->EventRecord(ready, stream);
    guard->StreamWaitEvent(channel->queue, ready, 0);
    guard->EventDestroy(ready);

    CNCL_CHECK(cnclSend(staging->ptr, count, ToCnclDtype(dtype), peer, GetCnclComm(comm), GetMluQueue(channel->queue)));
    guard->EventRecord(staging->done, channel->queue);
}

void CnclImpl::Recv(void *buff, size_t count, DataType dtype, int peer, const CclComm *comm, Stream *stream) const {
    CNCL_CHECK(cnclRecv(buff, count, ToCnclDtype(dtype), peer, GetCnclComm(comm), GetMluQueue(stream)));
}

INFINI_TRAIN_REGISTER_CCL_IMPL(Device::DeviceType::kPrivateUse1, CnclImpl)

} // namespace infini_train::core

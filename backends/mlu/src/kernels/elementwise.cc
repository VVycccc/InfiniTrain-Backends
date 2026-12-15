#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <ostream>
#include <utility>
#include <vector>

#include "glog/logging.h"
#include <cnrt.h>

#include "infini_train/include/common/common.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/runtime/runtime_common.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#include "kernels/mlu_kernel_api.h"
#include "runtime/mlu_dispatch.h"
#include "runtime/mlu_runtime_common.h"

namespace infini_train::kernels::mlu {
namespace {

cnrtQueue_t CurrentQueue(const Device &device) {
    return dynamic_cast<infini_train::core::mlu::MluStream *>(
               infini_train::core::GetDeviceGuardImpl(device.type())->GetStream(device))
        ->mlu_queue();
}

// Right-align both input shapes to the output rank, matching CUDA broadcast metadata.
MluBroadcastMeta MakeBroadcastMeta(const std::vector<int64_t> &a_dims, const std::vector<int64_t> &b_dims,
                                   const std::vector<int64_t> &out_dims) {
    MluBroadcastMeta m{};
    const int ndim = static_cast<int>(out_dims.size());
    CHECK_LE(ndim, MLU_MAX_BROADCAST_DIMS) << "Broadcast ndim exceeds MLU_MAX_BROADCAST_DIMS";
    m.ndim = ndim;

    auto align = [&](const std::vector<int64_t> &dims) {
        CHECK_LE(dims.size(), out_dims.size()) << "Broadcast input rank exceeds output rank";
        std::vector<int64_t> shape(ndim, 1);
        std::copy_backward(dims.begin(), dims.end(), shape.end());
        for (int i = 0; i < ndim; ++i) {
            CHECK(shape[i] == 1 || shape[i] == out_dims[i]) << "Incompatible broadcast dimension";
        }
        return shape;
    };
    const auto a_shape = align(a_dims);
    const auto b_shape = align(b_dims);

    const auto a_str = ComputeStrides(a_shape);
    const auto b_str = ComputeStrides(b_shape);
    const auto out_str = ComputeStrides(out_dims);

    for (int i = 0; i < ndim; ++i) {
        m.a_strides[i] = a_str[i];
        m.b_strides[i] = b_str[i];
        m.out_strides[i] = out_str[i];
        m.a_shape[i] = a_shape[i];
        m.b_shape[i] = b_shape[i];
    }
    return m;
}

bool ShapesEqual(const std::vector<int64_t> &a, const std::vector<int64_t> &b) { return a == b; }

std::shared_ptr<Tensor> Promote(const std::shared_ptr<Tensor> &t, DataType promoted) {
    return t->Dtype() == promoted ? t : std::make_shared<Tensor>(t->To(promoted));
}

std::shared_ptr<Tensor> UnaryForwardImpl(const std::shared_ptr<Tensor> &input, MluUnaryOp op) {
    auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(), input->GetDevice());
    const auto queue = CurrentQueue(input->GetDevice());
    core::mlu::DispatchMluFunc<INFINI_MLU_FLOATING_TYPES>(
        input->Dtype(),
        [=]<typename T>() {
            UnaryForwardLaunch(output->DataPtr(), input->DataPtr(), op, MluTypeTag<T>(),
                               static_cast<int64_t>(input->NumElements()), queue);
        },
        "MLU UnaryForward");
    return output;
}

// aux is the forward output for tanh/exp/sigmoid and the forward input otherwise.
std::shared_ptr<Tensor> UnaryBackwardImpl(const std::shared_ptr<Tensor> &grad_output,
                                          const std::shared_ptr<Tensor> &aux, MluUnaryOp op) {
    const auto dtype = grad_output->Dtype();
    const auto aux_dtype = aux ? aux->Dtype() : dtype;
    const DataType promoted = PromoteDataTypes(dtype, aux_dtype);
    auto g = Promote(grad_output, promoted);
    auto x = aux ? Promote(aux, promoted) : nullptr;
    auto grad_in = std::make_shared<Tensor>(grad_output->Dims(), promoted, grad_output->GetDevice());
    const auto queue = CurrentQueue(grad_output->GetDevice());
    core::mlu::DispatchMluFunc<INFINI_MLU_FLOATING_TYPES>(
        promoted,
        [=]<typename T>() {
            UnaryBackwardLaunch(grad_in->DataPtr(), g->DataPtr(), x ? x->DataPtr() : g->DataPtr(), op, MluTypeTag<T>(),
                                static_cast<int64_t>(g->NumElements()), queue);
        },
        "MLU UnaryBackward");
    return grad_in;
}

std::shared_ptr<Tensor> BinaryForwardImpl(const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b,
                                          MluBinaryOp op) {
    CHECK(a->GetDevice() == b->GetDevice());
    const auto meta = MakeBroadcastMeta(a->Dims(), b->Dims(), a->Dims());
    const DataType promoted = PromoteDataTypes(a->Dtype(), b->Dtype());
    auto ap = Promote(a, promoted);
    auto bp = Promote(b, promoted);

    auto output = std::make_shared<Tensor>(a->Dims(), promoted, a->GetDevice());
    if (!output->NumElements()) {
        return output;
    }
    const auto queue = CurrentQueue(a->GetDevice());
    core::mlu::DispatchMluFunc<INFINI_MLU_FLOATING_TYPES>(
        promoted,
        [=]<typename T>() {
            BinaryForwardLaunch(output->DataPtr(), ap->DataPtr(), bp->DataPtr(), op, MluTypeTag<T>(), meta,
                                static_cast<int64_t>(output->NumElements()), queue);
        },
        "MLU BinaryForward");
    return output;
}

std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>>
BinaryBackwardImpl(const std::shared_ptr<Tensor> &grad_output, const std::shared_ptr<Tensor> &a,
                   const std::shared_ptr<Tensor> &b, const std::vector<int64_t> &a_dims,
                   const std::vector<int64_t> &b_dims, MluBinaryOp op) {
    CHECK(grad_output->Dims() == a_dims) << "Binary gradient shape mismatch";
    CHECK(!a || a->GetDevice() == grad_output->GetDevice());
    CHECK(!b || b->GetDevice() == grad_output->GetDevice());
    const auto meta = MakeBroadcastMeta(a_dims, b_dims, a_dims);
    auto dtype = grad_output->Dtype();
    const auto a_dtype = a ? a->Dtype() : dtype;
    const auto b_dtype = b ? b->Dtype() : dtype;
    const DataType promoted = PromoteDataTypes(a_dtype, b_dtype);
    auto g = Promote(grad_output, promoted);
    auto ap = a ? Promote(a, promoted) : nullptr;
    auto bp = b ? Promote(b, promoted) : nullptr;
    if (!ap) {
        ap = g;
    }
    if (!bp) {
        bp = g;
    }

    auto device = grad_output->GetDevice();
    auto grad_a = std::make_shared<Tensor>(a_dims, promoted, device);
    auto grad_b = std::make_shared<Tensor>(b_dims, promoted, device);

    if (!g->NumElements()) {
        if (grad_b->NumElements()) {
            grad_b->Fill(0.0);
        }
        return {grad_a, grad_b};
    }
    const auto queue = CurrentQueue(device);
    const int64_t numel_a = grad_a->NumElements();
    const int64_t numel_b = grad_b->NumElements();
    const int64_t numel_out = g->NumElements();
    core::mlu::DispatchMluFunc<INFINI_MLU_FLOATING_TYPES>(
        promoted,
        [=]<typename T>() {
            BinaryBackwardLaunch(grad_a->DataPtr(), grad_b->DataPtr(), g->DataPtr(), ap->DataPtr(), bp->DataPtr(), op,
                                 MluTypeTag<T>(), meta, numel_a, numel_b, numel_out, queue);
        },
        "MLU BinaryBackward");
    return {grad_a, grad_b};
}

std::shared_ptr<Tensor> ScalarForwardImpl(const std::shared_ptr<Tensor> &input, float value, MluBinaryOp op) {
    auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(), input->GetDevice());
    const auto queue = CurrentQueue(input->GetDevice());
    core::mlu::DispatchMluFunc<INFINI_MLU_ALL_NUMERIC_TYPES>(
        input->Dtype(),
        [=]<typename T>() {
            ScalarForwardLaunch(output->DataPtr(), input->DataPtr(), value, op, MluTypeTag<T>(),
                                static_cast<int64_t>(input->NumElements()), queue);
        },
        "MLU ScalarForward");
    return output;
}

std::shared_ptr<Tensor> ScalarBackwardImpl(const std::shared_ptr<Tensor> &grad_output, float value, MluBinaryOp op) {
    auto grad_in = std::make_shared<Tensor>(grad_output->Dims(), grad_output->Dtype(), grad_output->GetDevice());
    const auto queue = CurrentQueue(grad_output->GetDevice());
    core::mlu::DispatchMluFunc<INFINI_MLU_FLOATING_TYPES>(
        grad_output->Dtype(),
        [=]<typename T>() {
            ScalarBackwardLaunch(grad_in->DataPtr(), grad_output->DataPtr(), value, op, MluTypeTag<T>(),
                                 static_cast<int64_t>(grad_output->NumElements()), queue);
        },
        "MLU ScalarBackward");
    return grad_in;
}

} // namespace

std::shared_ptr<Tensor> NegForward(const std::shared_ptr<Tensor> &input) {
    return UnaryForwardImpl(input, MluUnaryOp::kNeg);
}
std::shared_ptr<Tensor> NegBackward(const std::shared_ptr<Tensor> &grad_output) {
    return UnaryBackwardImpl(grad_output, nullptr, MluUnaryOp::kNeg);
}
std::shared_ptr<Tensor> ReciprocalForward(const std::shared_ptr<Tensor> &input) {
    return UnaryForwardImpl(input, MluUnaryOp::kReciprocal);
}
std::shared_ptr<Tensor> ReciprocalBackward(const std::shared_ptr<Tensor> &grad_output,
                                           const std::shared_ptr<Tensor> &input) {
    return UnaryBackwardImpl(grad_output, input, MluUnaryOp::kReciprocal);
}
std::shared_ptr<Tensor> SinForward(const std::shared_ptr<Tensor> &input) {
    return UnaryForwardImpl(input, MluUnaryOp::kSin);
}
std::shared_ptr<Tensor> SinBackward(const std::shared_ptr<Tensor> &grad_output, const std::shared_ptr<Tensor> &input) {
    return UnaryBackwardImpl(grad_output, input, MluUnaryOp::kSin);
}
std::shared_ptr<Tensor> CosForward(const std::shared_ptr<Tensor> &input) {
    return UnaryForwardImpl(input, MluUnaryOp::kCos);
}
std::shared_ptr<Tensor> CosBackward(const std::shared_ptr<Tensor> &grad_output, const std::shared_ptr<Tensor> &input) {
    return UnaryBackwardImpl(grad_output, input, MluUnaryOp::kCos);
}
std::shared_ptr<Tensor> TanhForward(const std::shared_ptr<Tensor> &input) {
    return UnaryForwardImpl(input, MluUnaryOp::kTanh);
}
std::shared_ptr<Tensor> TanhBackward(const std::shared_ptr<Tensor> &grad_output,
                                     const std::shared_ptr<Tensor> &output) {
    return UnaryBackwardImpl(grad_output, output, MluUnaryOp::kTanh);
}
std::shared_ptr<Tensor> RsqrtForward(const std::shared_ptr<Tensor> &input) {
    return UnaryForwardImpl(input, MluUnaryOp::kRsqrt);
}
std::shared_ptr<Tensor> RsqrtBackward(const std::shared_ptr<Tensor> &grad_output,
                                      const std::shared_ptr<Tensor> &input) {
    return UnaryBackwardImpl(grad_output, input, MluUnaryOp::kRsqrt);
}
std::shared_ptr<Tensor> ExpForward(const std::shared_ptr<Tensor> &input) {
    return UnaryForwardImpl(input, MluUnaryOp::kExp);
}
std::shared_ptr<Tensor> ExpBackward(const std::shared_ptr<Tensor> &grad_output, const std::shared_ptr<Tensor> &output) {
    return UnaryBackwardImpl(grad_output, output, MluUnaryOp::kExp);
}
std::shared_ptr<Tensor> LogForward(const std::shared_ptr<Tensor> &input) {
    return UnaryForwardImpl(input, MluUnaryOp::kLog);
}
std::shared_ptr<Tensor> LogBackward(const std::shared_ptr<Tensor> &grad_output, const std::shared_ptr<Tensor> &input) {
    return UnaryBackwardImpl(grad_output, input, MluUnaryOp::kLog);
}
std::shared_ptr<Tensor> SigmoidForward(const std::shared_ptr<Tensor> &input) {
    return UnaryForwardImpl(input, MluUnaryOp::kSigmoid);
}
std::shared_ptr<Tensor> SigmoidBackward(const std::shared_ptr<Tensor> &output,
                                        const std::shared_ptr<Tensor> &grad_output) {
    return UnaryBackwardImpl(grad_output, output, MluUnaryOp::kSigmoid);
}

std::shared_ptr<Tensor> PowForward(const std::shared_ptr<Tensor> &input, float exponent, bool scalar_is_base) {
    auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(), input->GetDevice());
    const float e = exponent;
    const auto queue = CurrentQueue(input->GetDevice());
    core::mlu::DispatchMluFunc<INFINI_MLU_FLOATING_TYPES>(
        input->Dtype(),
        [=]<typename T>() {
            PowForwardLaunch(output->DataPtr(), input->DataPtr(), e, scalar_is_base, MluTypeTag<T>(),
                             static_cast<int64_t>(input->NumElements()), queue);
        },
        "MLU PowForward");
    return output;
}

std::shared_ptr<Tensor> PowBackward(const std::shared_ptr<Tensor> &grad_output, const std::shared_ptr<Tensor> &input,
                                    float exponent, bool scalar_is_base) {
    const DataType promoted = PromoteDataTypes(grad_output->Dtype(), input->Dtype());
    auto g = Promote(grad_output, promoted);
    auto x = Promote(input, promoted);
    auto grad_in = std::make_shared<Tensor>(g->Dims(), promoted, g->GetDevice());
    const float e = exponent;
    const auto queue = CurrentQueue(g->GetDevice());
    core::mlu::DispatchMluFunc<INFINI_MLU_FLOATING_TYPES>(
        promoted,
        [=]<typename T>() {
            PowBackwardLaunch(grad_in->DataPtr(), g->DataPtr(), x->DataPtr(), e, scalar_is_base, MluTypeTag<T>(),
                              static_cast<int64_t>(g->NumElements()), queue);
        },
        "MLU PowBackward");
    return grad_in;
}

namespace {
std::shared_ptr<Tensor> CompareForward(const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b,
                                       MluCompareOp op) {
    CHECK(a->GetDevice() == b->GetDevice());
    const auto promoted = PromoteDataTypes(a->Dtype(), b->Dtype());
    auto ap = Promote(a, promoted);
    auto bp = Promote(b, promoted);
    const auto &ad = a->Dims();
    const auto &bd = b->Dims();
    std::vector<int64_t> dims(std::max(ad.size(), bd.size()));
    for (std::size_t i = 0; i < dims.size(); ++i) {
        const auto x = i < ad.size() ? ad[ad.size() - 1 - i] : 1;
        const auto y = i < bd.size() ? bd[bd.size() - 1 - i] : 1;
        CHECK(x == y || x == 1 || y == 1) << "Incompatible comparison shapes";
        dims[dims.size() - 1 - i] = x == 1 ? y : x;
    }
    auto output = std::make_shared<Tensor>(dims, DataType::kBOOL, a->GetDevice());
    const auto meta = MakeBroadcastMeta(a->Dims(), b->Dims(), output->Dims());
    const auto queue = CurrentQueue(a->GetDevice());
    core::mlu::DispatchMluFunc<INFINI_MLU_ALL_NUMERIC_AND_LOGICAL_TYPES>(
        promoted,
        [=]<typename T>() {
            CompareForwardLaunch(output->DataPtr(), ap->DataPtr(), bp->DataPtr(), MluTypeTag<T>(), meta,
                                 static_cast<int64_t>(output->NumElements()), op, queue);
        },
        "MLU EqualsForward");
    return output;
}

std::shared_ptr<Tensor> CompareScalarForward(const std::shared_ptr<Tensor> &input, float scalar, MluCompareOp op) {
    auto output = std::make_shared<Tensor>(input->Dims(), DataType::kBOOL, input->GetDevice());
    const double value = static_cast<double>(scalar);
    const auto queue = CurrentQueue(input->GetDevice());
    core::mlu::DispatchMluFunc<INFINI_MLU_ALL_NUMERIC_AND_LOGICAL_TYPES>(
        input->Dtype(),
        [=]<typename T>() {
            CompareScalarForwardLaunch(output->DataPtr(), input->DataPtr(), value, MluTypeTag<T>(),
                                       static_cast<int64_t>(input->NumElements()), op, queue);
        },
        "MLU EqualsScalarForward");
    return output;
}

} // namespace
std::shared_ptr<Tensor> EqualsForward(const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
    return CompareForward(a, b, MluCompareOp::kEquals);
}
std::shared_ptr<Tensor> EqualsScalarForward(const std::shared_ptr<Tensor> &x, float value) {
    return CompareScalarForward(x, value, MluCompareOp::kEquals);
}
std::shared_ptr<Tensor> GeScalarForward(const std::shared_ptr<Tensor> &input, float scalar) {
    // 对齐上游 CUDA：输出保持输入 dtype（1/0 值），非 bool
    auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(), input->GetDevice());
    const double value = static_cast<double>(scalar);
    const auto queue = CurrentQueue(input->GetDevice());
    core::mlu::DispatchMluFunc<INFINI_MLU_ALL_NUMERIC_TYPES>(
        input->Dtype(),
        [=]<typename T>() {
            GeScalarForwardLaunch(output->DataPtr(), input->DataPtr(), value, MluTypeTag<T>(),
                                  static_cast<int64_t>(input->NumElements()), queue);
            ::infini_train::core::mlu::DebugSyncQueue(queue, "GeScalarForward");
        },
        "MLU GeScalarForward");
    return output;
}

std::shared_ptr<Tensor> LtScalarForward(const std::shared_ptr<Tensor> &input, float scalar) {
    // 对齐上游 CUDA：输出保持输入 dtype（1/0 值），非 bool
    auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(), input->GetDevice());
    const double value = static_cast<double>(scalar);
    const auto queue = CurrentQueue(input->GetDevice());
    core::mlu::DispatchMluFunc<INFINI_MLU_ALL_NUMERIC_TYPES>(
        input->Dtype(),
        [=]<typename T>() {
            LtScalarForwardLaunch(output->DataPtr(), input->DataPtr(), value, MluTypeTag<T>(),
                                  static_cast<int64_t>(input->NumElements()), queue);
            ::infini_train::core::mlu::DebugSyncQueue(queue, "LtScalarForward");
        },
        "MLU LtScalarForward");
    return output;
}

std::shared_ptr<Tensor> LogicalForwardImpl(const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b,
                                           MluBinaryOp op) {
    // Or/And 走全类型通道（对齐上游 CUDA OrForward/AndForward 的 INFINI_ALL_NUMERIC_TYPES）：
    // TP 掩码路径在 int64 的位置张量上做比较结果合并。eval 在设备内经 float 中转，
    // 对 1/0 判定无精度损失；算术算子仍走 BinaryForwardImpl 的浮点通道不受影响。
    const DataType promoted = PromoteDataTypes(a->Dtype(), b->Dtype());
    auto ap = Promote(a, promoted);
    auto bp = Promote(b, promoted);
    // 与 CUDA 版一致：只假设 b -> a 单向广播
    CHECK(a->NumElements() >= b->NumElements() && a->NumElements() % b->NumElements() == 0);

    auto output = std::make_shared<Tensor>(a->Dims(), promoted, a->GetDevice());
    const auto meta = MakeBroadcastMeta(ap->Dims(), bp->Dims(), output->Dims());
    const auto queue = CurrentQueue(a->GetDevice());
    core::mlu::DispatchMluFunc<INFINI_MLU_ALL_NUMERIC_TYPES>(
        promoted,
        [=]<typename T>() {
            BinaryForwardLaunch(output->DataPtr(), ap->DataPtr(), bp->DataPtr(), op, MluTypeTag<T>(), meta,
                                static_cast<int64_t>(output->NumElements()), queue);
            ::infini_train::core::mlu::DebugSyncQueue(queue, "LogicalForward");
        },
        "MLU LogicalForward");
    return output;
}

std::shared_ptr<Tensor> OrForward(const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
    // 对齐上游 CUDA：同 dtype 广播二元，非零判真输出 1/0；反向框架层 FATAL 不注册
    return LogicalForwardImpl(a, b, MluBinaryOp::kOr);
}
std::shared_ptr<Tensor> AndForward(const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
    return LogicalForwardImpl(a, b, MluBinaryOp::kAnd);
}

std::shared_ptr<Tensor> GeForward(const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
    // 对齐上游 CUDA：同 dtype 广播二元比较，1/0；反向框架层 FATAL 不注册
    return LogicalForwardImpl(a, b, MluBinaryOp::kGe);
}
std::shared_ptr<Tensor> GtForward(const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
    return LogicalForwardImpl(a, b, MluBinaryOp::kGt);
}
std::shared_ptr<Tensor> LeForward(const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
    return LogicalForwardImpl(a, b, MluBinaryOp::kLe);
}
std::shared_ptr<Tensor> LtForward(const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
    return LogicalForwardImpl(a, b, MluBinaryOp::kLt);
}
std::shared_ptr<Tensor> GtScalarForward(const std::shared_ptr<Tensor> &input, float scalar) {
    // 对齐上游 CUDA：输出保持输入 dtype（1/0 值），非 bool
    auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(), input->GetDevice());
    const double value = static_cast<double>(scalar);
    const auto queue = CurrentQueue(input->GetDevice());
    core::mlu::DispatchMluFunc<INFINI_MLU_ALL_NUMERIC_TYPES>(
        input->Dtype(),
        [=]<typename T>() {
            GtScalarForwardLaunch(output->DataPtr(), input->DataPtr(), value, MluTypeTag<T>(),
                                  static_cast<int64_t>(input->NumElements()), queue);
            ::infini_train::core::mlu::DebugSyncQueue(queue, "GtScalarForward");
        },
        "MLU GtScalarForward");
    return output;
}
std::shared_ptr<Tensor> LeScalarForward(const std::shared_ptr<Tensor> &input, float scalar) {
    auto output = std::make_shared<Tensor>(input->Dims(), input->Dtype(), input->GetDevice());
    const double value = static_cast<double>(scalar);
    const auto queue = CurrentQueue(input->GetDevice());
    core::mlu::DispatchMluFunc<INFINI_MLU_ALL_NUMERIC_TYPES>(
        input->Dtype(),
        [=]<typename T>() {
            LeScalarForwardLaunch(output->DataPtr(), input->DataPtr(), value, MluTypeTag<T>(),
                                  static_cast<int64_t>(input->NumElements()), queue);
            ::infini_train::core::mlu::DebugSyncQueue(queue, "LeScalarForward");
        },
        "MLU LeScalarForward");
    return output;
}

// ----------------------------- 二元 -----------------------------

std::shared_ptr<Tensor> AddForward(const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
    return BinaryForwardImpl(a, b, MluBinaryOp::kAdd);
}
std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> AddBackward(const std::shared_ptr<Tensor> &grad_output,
                                                                        const std::vector<int64_t> &a_dims,
                                                                        const std::vector<int64_t> &b_dims) {
    return BinaryBackwardImpl(grad_output, nullptr, nullptr, a_dims, b_dims, MluBinaryOp::kAdd);
}
std::shared_ptr<Tensor> AddScalarForward(const std::shared_ptr<Tensor> &input, float scalar) {
    return ScalarForwardImpl(input, scalar, MluBinaryOp::kAdd);
}
std::shared_ptr<Tensor> AddScalarBackward(const std::shared_ptr<Tensor> &grad_output) {
    return ScalarBackwardImpl(grad_output, 0.0f, MluBinaryOp::kAdd);
}

std::shared_ptr<Tensor> SubForward(const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
    return BinaryForwardImpl(a, b, MluBinaryOp::kSub);
}
std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> SubBackward(const std::shared_ptr<Tensor> &grad_output,
                                                                        const std::vector<int64_t> &a_dims,
                                                                        const std::vector<int64_t> &b_dims) {
    return BinaryBackwardImpl(grad_output, nullptr, nullptr, a_dims, b_dims, MluBinaryOp::kSub);
}

std::shared_ptr<Tensor> MulForward(const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
    return BinaryForwardImpl(a, b, MluBinaryOp::kMul);
}
std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> MulBackward(const std::shared_ptr<Tensor> &grad_output,
                                                                        const std::shared_ptr<Tensor> &a,
                                                                        const std::shared_ptr<Tensor> &b) {
    return BinaryBackwardImpl(grad_output, a, b, a->Dims(), b->Dims(), MluBinaryOp::kMul);
}
std::shared_ptr<Tensor> MulScalarForward(const std::shared_ptr<Tensor> &input, float scalar) {
    return ScalarForwardImpl(input, scalar, MluBinaryOp::kMul);
}
std::shared_ptr<Tensor> MulScalarBackward(const std::shared_ptr<Tensor> &grad_output, float scalar) {
    return ScalarBackwardImpl(grad_output, scalar, MluBinaryOp::kMul);
}

std::shared_ptr<Tensor> DivForward(const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b) {
    return BinaryForwardImpl(a, b, MluBinaryOp::kDiv);
}
std::pair<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> DivBackward(const std::shared_ptr<Tensor> &grad_output,
                                                                        const std::shared_ptr<Tensor> &a,
                                                                        const std::shared_ptr<Tensor> &b) {
    return BinaryBackwardImpl(grad_output, a, b, a->Dims(), b->Dims(), MluBinaryOp::kDiv);
}

namespace {
std::shared_ptr<Tensor> SwiGLU(const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &grad) {
    auto dims = input->Dims();
    CHECK(!dims.empty());
    CHECK_EQ(dims.back() % 2, 0);
    dims.back() /= 2;
    if (grad) {
        CHECK(grad->Dims() == dims);
        CHECK(grad->GetDevice() == input->GetDevice());
    }
    auto dtype = grad ? PromoteDataTypes(input->Dtype(), grad->Dtype()) : input->Dtype();
    auto x = Promote(input, dtype);
    auto g = grad ? Promote(grad, dtype) : nullptr;
    auto out = std::make_shared<Tensor>(grad ? input->Dims() : dims, dtype, input->GetDevice());
    if (!out->NumElements()) {
        return out;
    }
    auto queue = CurrentQueue(input->GetDevice());
    core::mlu::DispatchMluFunc<INFINI_MLU_FLOATING_TYPES>(
        dtype,
        [&]<typename T>() {
            SwiGLULaunch(x->DataPtr(), g ? g->DataPtr() : nullptr, out->DataPtr(), x->NumElements() / 2, dims.back(),
                         MluTypeTag<T>(), queue);
        },
        "MLU SwiGLU");
    return out;
}
} // namespace
std::shared_ptr<Tensor> SwiGLUForward(const std::shared_ptr<Tensor> &x) { return SwiGLU(x, nullptr); }
std::shared_ptr<Tensor> SwiGLUBackward(const std::shared_ptr<Tensor> &x, const std::shared_ptr<Tensor> &g) {
    return SwiGLU(x, g);
}
} // namespace infini_train::kernels::mlu

REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, NegForward, infini_train::kernels::mlu::NegForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, NegBackward, infini_train::kernels::mlu::NegBackward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, ReciprocalForward,
                infini_train::kernels::mlu::ReciprocalForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, ReciprocalBackward,
                infini_train::kernels::mlu::ReciprocalBackward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, SinForward, infini_train::kernels::mlu::SinForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, SinBackward, infini_train::kernels::mlu::SinBackward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, CosForward, infini_train::kernels::mlu::CosForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, CosBackward, infini_train::kernels::mlu::CosBackward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, TanhForward, infini_train::kernels::mlu::TanhForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, TanhBackward, infini_train::kernels::mlu::TanhBackward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, PowForward, infini_train::kernels::mlu::PowForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, PowBackward, infini_train::kernels::mlu::PowBackward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, RsqrtForward, infini_train::kernels::mlu::RsqrtForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, RsqrtBackward,
                infini_train::kernels::mlu::RsqrtBackward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, ExpForward, infini_train::kernels::mlu::ExpForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, ExpBackward, infini_train::kernels::mlu::ExpBackward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, LogForward, infini_train::kernels::mlu::LogForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, LogBackward, infini_train::kernels::mlu::LogBackward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, SigmoidForward,
                infini_train::kernels::mlu::SigmoidForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, SigmoidBackward,
                infini_train::kernels::mlu::SigmoidBackward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, EqualsForward,
                infini_train::kernels::mlu::EqualsForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, EqualsScalarForward,
                infini_train::kernels::mlu::EqualsScalarForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, AddForward, infini_train::kernels::mlu::AddForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, AddBackward, infini_train::kernels::mlu::AddBackward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, AddScalarForward,
                infini_train::kernels::mlu::AddScalarForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, AddScalarBackward,
                infini_train::kernels::mlu::AddScalarBackward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, SubForward, infini_train::kernels::mlu::SubForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, SubBackward, infini_train::kernels::mlu::SubBackward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, MulForward, infini_train::kernels::mlu::MulForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, MulBackward, infini_train::kernels::mlu::MulBackward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, MulScalarForward,
                infini_train::kernels::mlu::MulScalarForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, MulScalarBackward,
                infini_train::kernels::mlu::MulScalarBackward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, DivForward, infini_train::kernels::mlu::DivForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, DivBackward, infini_train::kernels::mlu::DivBackward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, SwiGLUForward,
                infini_train::kernels::mlu::SwiGLUForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, SwiGLUBackward,
                infini_train::kernels::mlu::SwiGLUBackward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, LtForward, infini_train::kernels::mlu::LtForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, LtScalarForward,
                infini_train::kernels::mlu::LtScalarForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, LeForward, infini_train::kernels::mlu::LeForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, LeScalarForward,
                infini_train::kernels::mlu::LeScalarForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, GtForward, infini_train::kernels::mlu::GtForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, GtScalarForward,
                infini_train::kernels::mlu::GtScalarForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, GeForward, infini_train::kernels::mlu::GeForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, GeScalarForward,
                infini_train::kernels::mlu::GeScalarForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, AndForward, infini_train::kernels::mlu::AndForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, OrForward, infini_train::kernels::mlu::OrForward)

// Linear / Matmul on the MLU backend.
//
// With USE_CNNL and unless MLU_CNNL_GEMM=0, the seven entry points (Linear forward and
// backward, Matmul forward and backward) run on the device through CNNL
// (cnnlMatMul_v2, cnnlStrideBatchMatMul_v3, cnnlBiasAdd and cnnlBiasAddBackward_v2). The
// handle comes from MluGuardImpl::GetBlasHandle and is bound to the current stream; the
// workspace is reused per (device, queue) to avoid a synchronous allocation per call.
// Shapes or dtypes CNNL does not take, as well as MLU_CNNL_GEMM=0, fall back to the host
// GEMM below, which is compiled with -O3 -ffp-contract=off so that the accumulation
// order stays sequential in k and the results do not depend on the optimizer.

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

#ifdef USE_CNNL
#include <cnnl.h>
#include <cnrt.h>

#include "common/common_mlu.h"
#endif

#include "runtime/mlu_dispatch.h"
#include "runtime/mlu_runtime_common.h"

namespace infini_train::kernels::mlu {
namespace {

// C(m,n) = op(A)(m,k) * op(B)(k,n) + beta * C(m,n), row major; lda / ldb / ldc are row strides.
void HostGemm(bool trans_a, bool trans_b, int64_t m, int64_t n, int64_t k, const float *a, int64_t lda, const float *b,
              int64_t ldb, float beta, float *c, int64_t ldc) {
    // When B is transposed it is stored (n,k) row major and the i-k-j loop below would stride
    // across rows; pack it into a contiguous (k,n) first. Only the layout changes, every output
    // element still sees the same factors added in the same k order.
    std::vector<float> b_packed;
    if (trans_b) {
        b_packed.resize(static_cast<size_t>(k) * static_cast<size_t>(n));
#pragma omp parallel for schedule(static)
        for (int64_t p = 0; p < k; ++p) {
            float *dst = b_packed.data() + p * n;
            for (int64_t j = 0; j < n; ++j) { dst[j] = b[j * ldb + p]; }
        }
        b = b_packed.data();
        ldb = n;
        trans_b = false;
    }
    // i-k-j keeps the inner loop on contiguous B and C rows; k ascends so the sum order is fixed.
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < m; ++i) {
        float *c_row = c + i * ldc;
        for (int64_t j = 0; j < n; ++j) { c_row[j] = beta == 0.0f ? 0.0f : beta * c_row[j]; }
        for (int64_t p = 0; p < k; ++p) {
            const float av = trans_a ? a[p * lda + i] : a[i * lda + p];
            if (av == 0.0f) {
                continue;
            }
            const float *b_row = b + p * ldb;
            for (int64_t j = 0; j < n; ++j) { c_row[j] += av * b_row[j]; }
        }
    }
}

// Device tensor <-> host float buffer; 16-bit floats go through float.
std::vector<float> ToHostFloat(const std::shared_ptr<Tensor> &t, Device::DeviceType type) {
    const size_t num = t->NumElements();
    std::vector<float> host(num);
    if (num == 0) {
        return host;
    }
    auto *impl = infini_train::core::GetDeviceGuardImpl(type);
    switch (t->Dtype()) {
    case DataType::kFLOAT32:
        impl->Memcpy(host.data(), t->DataPtr(), num * sizeof(float), infini_train::core::MemcpyKind::kD2H);
        break;
    case DataType::kFLOAT16:
    case DataType::kBFLOAT16: {
        std::vector<uint16_t> raw(num);
        impl->Memcpy(raw.data(), t->DataPtr(), num * sizeof(uint16_t), infini_train::core::MemcpyKind::kD2H);
        for (size_t i = 0; i < num; ++i) {
            if (t->Dtype() == DataType::kFLOAT16) {
                host[i] = infini_train::detail::Fp16BitsToFloat(raw[i]);
            } else {
                host[i] = infini_train::detail::Bf16BitsToFloat(raw[i]);
            }
        }
        break;
    }
    default:
        LOG(FATAL) << "MLU GEMM fallback: unsupported dtype " << static_cast<int>(t->Dtype());
    }
    return host;
}

void FromHostFloat(const std::vector<float> &host, const std::shared_ptr<Tensor> &t, Device::DeviceType type) {
    const size_t num = t->NumElements();
    if (num == 0) {
        return;
    }
    auto *impl = infini_train::core::GetDeviceGuardImpl(type);
    switch (t->Dtype()) {
    case DataType::kFLOAT32:
        impl->Memcpy(t->DataPtr(), host.data(), num * sizeof(float), infini_train::core::MemcpyKind::kH2D);
        break;
    case DataType::kFLOAT16:
    case DataType::kBFLOAT16: {
        std::vector<uint16_t> raw(num);
        for (size_t i = 0; i < num; ++i) {
            raw[i] = t->Dtype() == DataType::kFLOAT16 ? infini_train::detail::FloatToFp16Bits(host[i])
                                                      : infini_train::detail::FloatToBf16Bits(host[i]);
        }
        impl->Memcpy(t->DataPtr(), raw.data(), num * sizeof(uint16_t), infini_train::core::MemcpyKind::kH2D);
        break;
    }
    default:
        LOG(FATAL) << "MLU GEMM fallback: unsupported dtype " << static_cast<int>(t->Dtype());
    }
}

int64_t NumElementsOf(const std::vector<int64_t> &dims) {
    return std::accumulate(dims.begin(), dims.end(), int64_t{1}, std::multiplies<int64_t>());
}

// The row count is the product of the batch axes, even when the feature axis is empty.
int64_t LinearRows(const std::vector<int64_t> &dims) {
    return std::accumulate(dims.begin(), dims.end() - 1, int64_t{1}, std::multiplies<int64_t>());
}

void CheckLinearGradient(const std::vector<int64_t> &input, const std::vector<int64_t> &grad, int64_t in_features,
                         int64_t out_features) {
    CHECK_GE(input.size(), 2);
    CHECK_EQ(grad.size(), input.size()) << "Linear gradient rank mismatch";
    CHECK_EQ(input.back(), in_features) << "Linear input width mismatch";
    CHECK_EQ(grad.back(), out_features) << "Linear gradient width mismatch";
    for (size_t i = 0; i + 1 < input.size(); ++i) {
        CHECK_EQ(input[i], grad[i]) << "Linear gradient batch dimensions must match";
    }
}

std::vector<int64_t> MatmulOutputDims(const std::vector<int64_t> &left, const std::vector<int64_t> &right) {
    CHECK_GE(left.size(), 2);
    CHECK_EQ(left.size(), right.size()) << "Matmul ranks must match";
    const auto rank = left.size();
    for (size_t i = 0; i < rank - 2; ++i) { CHECK_EQ(left[i], right[i]) << "Matmul batch dimensions must match"; }
    CHECK_EQ(left.back(), right[rank - 2]) << "Matmul contraction dimensions must match";
    auto out = left;
    out.back() = right.back();
    return out;
}

#ifdef USE_CNNL

bool CnnlGemmEnabled() {
    static const bool enabled = [] {
        const char *raw = std::getenv("MLU_CNNL_GEMM");
        if (raw == nullptr || raw[0] == '\0') {
            return true;
        }
        return std::strcmp(raw, "0") != 0 && std::strcmp(raw, "false") != 0;
    }();
    return enabled;
}

bool ToCnnlDtype(DataType dtype, cnnlDataType_t *out) {
    switch (dtype) {
    case DataType::kFLOAT32:
        *out = CNNL_DTYPE_FLOAT;
        return true;
    case DataType::kBFLOAT16:
        *out = CNNL_DTYPE_BFLOAT16;
        return true;
    case DataType::kFLOAT16:
        *out = CNNL_DTYPE_HALF;
        return true;
    default:
        return false;
    }
}

bool FitsInt32(int64_t n) { return n > 0 && n <= std::numeric_limits<int32_t>::max(); }

// One workspace per (device index, queue) and thread, so that a CNNL call does not pay for a
// synchronous cnrtMalloc / cnrtFree every time. It is deliberately never released, like the
// streams and handles in mlu_runtime_common, because CNRT may already be gone at static
// destruction time.
void *GetCnnlWorkspace(Device device, cnrtQueue_t queue, size_t bytes) {
    if (bytes == 0) {
        return nullptr;
    }
    struct Entry {
        int dev_idx = -1;
        cnrtQueue_t queue = nullptr;
        void *ptr = nullptr;
        size_t cap = 0;
    };
    static thread_local std::vector<Entry> pool;
    const int dev_idx = static_cast<int>(device.index());
    Entry *slot = nullptr;
    for (auto &e : pool) {
        if (e.dev_idx == dev_idx && e.queue == queue) {
            slot = &e;
            break;
        }
    }
    if (!slot) {
        pool.push_back(Entry{dev_idx, queue, nullptr, 0});
        slot = &pool.back();
    }
    if (bytes > slot->cap) {
        auto *impl = core::GetDeviceGuardImpl(device.type());
        auto *stream = impl->GetStream(device);
        if (slot->ptr) {
            impl->FreeAsync(slot->ptr, stream);
            slot->ptr = nullptr;
            slot->cap = 0;
        }
        // Grow to at least double and round up to 4 KiB so that growth happens rarely.
        size_t next_cap = std::max(bytes, slot->cap * 2);
        next_cap = (next_cap + 4095) & ~size_t{4095};
        impl->Malloc(&slot->ptr, next_cap);
        slot->cap = next_cap;
    }
    return slot->ptr;
}

std::pair<cnnlHandle_t, cnrtQueue_t> GetCnnlContext(Device device) {
    auto *impl = core::GetDeviceGuardImpl(device.type());
    auto *blas = dynamic_cast<core::mlu::MluBlasHandle *>(impl->GetBlasHandle(device));
    auto *stream = dynamic_cast<core::mlu::MluStream *>(impl->GetStream(device));
    CHECK_NOTNULL(blas);
    CHECK_NOTNULL(stream);
    return {blas->cnnl_handle(), stream->mlu_queue()};
}

std::shared_ptr<Tensor> CastIfNeeded(const std::shared_ptr<Tensor> &t, DataType target) {
    return t->Dtype() == target ? t : std::make_shared<Tensor>(t->To(target));
}

bool TryCnnlMatMul2DRaw(Device device, bool trans_a, bool trans_b, int64_t m, int64_t n, int64_t k, const void *a_ptr,
                        const void *b_ptr, void *d_ptr, DataType dtype, DataType acc_dtype, const char *debug_name) {
    if (!CnnlGemmEnabled() || !FitsInt32(m) || !FitsInt32(n) || !FitsInt32(k)) {
        return false;
    }
    cnnlDataType_t cnnl_dt;
    cnnlDataType_t cnnl_acc_dt;
    if (!ToCnnlDtype(dtype, &cnnl_dt) || !ToCnnlDtype(acc_dtype, &cnnl_acc_dt)) {
        return false;
    }

    auto [handle, queue] = GetCnnlContext(device);
    int adims[2] = {static_cast<int>(trans_a ? k : m), static_cast<int>(trans_a ? m : k)};
    int bdims[2] = {static_cast<int>(trans_b ? n : k), static_cast<int>(trans_b ? k : n)};
    int ddims[2] = {static_cast<int>(m), static_cast<int>(n)};

    cnnlTensorDescriptor_t a_desc = nullptr, b_desc = nullptr, d_desc = nullptr;
    cnnlMatMulDescriptor_t mm_desc = nullptr;
    cnnlMatMulAlgo_t algo = nullptr;
    cnnlMatMulHeuristicResult_t heur = nullptr;
    MLU_CNNL_CHECK(cnnlCreateTensorDescriptor(&a_desc));
    MLU_CNNL_CHECK(cnnlCreateTensorDescriptor(&b_desc));
    MLU_CNNL_CHECK(cnnlCreateTensorDescriptor(&d_desc));
    MLU_CNNL_CHECK(cnnlSetTensorDescriptor(a_desc, CNNL_LAYOUT_ARRAY, cnnl_dt, 2, adims));
    MLU_CNNL_CHECK(cnnlSetTensorDescriptor(b_desc, CNNL_LAYOUT_ARRAY, cnnl_dt, 2, bdims));
    MLU_CNNL_CHECK(cnnlSetTensorDescriptor(d_desc, CNNL_LAYOUT_ARRAY, cnnl_acc_dt, 2, ddims));

    MLU_CNNL_CHECK(cnnlCreateMatMulDescriptor(&mm_desc));
    MLU_CNNL_CHECK(cnnlCreateMatMulAlgo(&algo));
    MLU_CNNL_CHECK(cnnlCreateMatMulHeuristicResult(&heur));
    cnnlDataType_t compute_type = CNNL_DTYPE_FLOAT;
    int32_t ta = trans_a ? 1 : 0;
    int32_t tb = trans_b ? 1 : 0;
    int32_t use_beta = 0;
    int32_t allow_tf32 = 0;
    MLU_CNNL_CHECK(cnnlSetMatMulDescAttr(mm_desc, CNNL_MATMUL_DESC_COMPUTE_TYPE, &compute_type, sizeof(compute_type)));
    MLU_CNNL_CHECK(cnnlSetMatMulDescAttr(mm_desc, CNNL_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
    MLU_CNNL_CHECK(cnnlSetMatMulDescAttr(mm_desc, CNNL_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
    MLU_CNNL_CHECK(cnnlSetMatMulDescAttr(mm_desc, CNNL_MATMUL_USE_BETA, &use_beta, sizeof(use_beta)));
    MLU_CNNL_CHECK(cnnlSetMatMulDescAttr(mm_desc, CNNL_MATMUL_ALLOW_TF32, &allow_tf32, sizeof(allow_tf32)));

    int count = 0;
    size_t ws_size = 0;
    cnnlStatus_t qst
        = cnnlGetMatMulAlgoHeuristic(handle, mm_desc, a_desc, b_desc, d_desc, d_desc, nullptr, 1, &heur, &count);
    bool ok = (qst == CNNL_STATUS_SUCCESS && count >= 1);
    if (ok) {
        MLU_CNNL_CHECK(cnnlGetMatMulHeuristicResult(heur, algo, &ws_size));
        void *ws = GetCnnlWorkspace(device, queue, ws_size);
        float alpha = 1.0f;
        float beta = 0.0f;
        cnnlStatus_t rst = cnnlMatMul_v2(handle, mm_desc, algo, &alpha, a_desc, a_ptr, b_desc, b_ptr, &beta, d_desc,
                                         d_ptr, ws, ws_size, d_desc, d_ptr);
        if (rst != CNNL_STATUS_SUCCESS) {
            ok = false;
        } else if (debug_name != nullptr) {
            core::mlu::DebugSyncQueue(queue, debug_name);
        }
    }

    MLU_CNNL_CHECK(cnnlDestroyMatMulHeuristicResult(heur));
    MLU_CNNL_CHECK(cnnlDestroyMatMulAlgo(algo));
    MLU_CNNL_CHECK(cnnlDestroyMatMulDescriptor(mm_desc));
    MLU_CNNL_CHECK(cnnlDestroyTensorDescriptor(a_desc));
    MLU_CNNL_CHECK(cnnlDestroyTensorDescriptor(b_desc));
    MLU_CNNL_CHECK(cnnlDestroyTensorDescriptor(d_desc));
    return ok;
}

std::shared_ptr<Tensor> TryCnnlMatMul2D(bool trans_a, bool trans_b, int64_t m, int64_t n, int64_t k,
                                        const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b,
                                        const std::vector<int64_t> &out_dims, DataType out_dtype, Device device,
                                        const char *debug_name, bool force_f32_out = false) {
    if (!CnnlGemmEnabled()) {
        return nullptr;
    }
    const DataType compute_dt = PromoteDataTypes(a->Dtype(), b->Dtype());
    const DataType acc_dt = (force_f32_out || out_dtype == DataType::kFLOAT32) ? DataType::kFLOAT32 : compute_dt;
    cnnlDataType_t unused_dt;
    if (!ToCnnlDtype(compute_dt, &unused_dt) || !ToCnnlDtype(acc_dt, &unused_dt)) {
        return nullptr;
    }
    auto a_use = CastIfNeeded(a, compute_dt);
    auto b_use = CastIfNeeded(b, compute_dt);
    auto out = std::make_shared<Tensor>(out_dims, acc_dt, device);
    if (!TryCnnlMatMul2DRaw(device, trans_a, trans_b, m, n, k, a_use->DataPtr(), b_use->DataPtr(), out->DataPtr(),
                            compute_dt, acc_dt, debug_name)) {
        return nullptr;
    }
    if (!force_f32_out && out_dtype != acc_dt) {
        return std::make_shared<Tensor>(out->To(out_dtype));
    }
    return out;
}

bool TryCnnlBiasAdd(Device device, const std::shared_ptr<Tensor> &bias, const std::shared_ptr<Tensor> &output,
                    int64_t rows, int64_t out_features) {
    if (!CnnlGemmEnabled() || !FitsInt32(rows) || !FitsInt32(out_features)) {
        return false;
    }
    auto b_use = CastIfNeeded(bias, output->Dtype());
    cnnlDataType_t cnnl_dt;
    if (!ToCnnlDtype(output->Dtype(), &cnnl_dt)) {
        return false;
    }

    auto [handle, queue] = GetCnnlContext(device);
    int bdims[1] = {static_cast<int>(out_features)};
    int ydims[2] = {static_cast<int>(rows), static_cast<int>(out_features)};
    cnnlTensorDescriptor_t b_desc = nullptr, y_desc = nullptr;
    MLU_CNNL_CHECK(cnnlCreateTensorDescriptor(&b_desc));
    MLU_CNNL_CHECK(cnnlCreateTensorDescriptor(&y_desc));
    MLU_CNNL_CHECK(cnnlSetTensorDescriptor(b_desc, CNNL_LAYOUT_ARRAY, cnnl_dt, 1, bdims));
    MLU_CNNL_CHECK(cnnlSetTensorDescriptor(y_desc, CNNL_LAYOUT_ARRAY, cnnl_dt, 2, ydims));

    size_t ws_size = 0;
    cnnlStatus_t st = cnnlGetBiasAddWorkspaceSize(handle, b_desc, y_desc, &ws_size);
    bool ok = (st == CNNL_STATUS_SUCCESS);
    if (ok) {
        void *ws = GetCnnlWorkspace(device, queue, ws_size);
        float alpha = 1.0f;
        float beta = 1.0f;
        st = cnnlBiasAdd(handle, &alpha, b_desc, b_use->DataPtr(), ws, ws_size, &beta, y_desc, output->DataPtr());
        ok = (st == CNNL_STATUS_SUCCESS);
        if (ok) {
            core::mlu::DebugSyncQueue(queue, "LinearForwardBias");
        }
    }
    MLU_CNNL_CHECK(cnnlDestroyTensorDescriptor(b_desc));
    MLU_CNNL_CHECK(cnnlDestroyTensorDescriptor(y_desc));
    return ok;
}

bool TryCnnlBiasAddBackward(Device device, const std::shared_ptr<Tensor> &grad_output,
                            const std::shared_ptr<Tensor> &grad_bias, int64_t rows, int64_t out_features) {
    if (!CnnlGemmEnabled() || !FitsInt32(rows) || !FitsInt32(out_features)) {
        return false;
    }
    cnnlDataType_t cnnl_dt;
    if (!ToCnnlDtype(grad_output->Dtype(), &cnnl_dt)) {
        return false;
    }

    auto [handle, queue] = GetCnnlContext(device);
    int ydims[2] = {static_cast<int>(rows), static_cast<int>(out_features)};
    int bdims[1] = {static_cast<int>(out_features)};
    cnnlTensorDescriptor_t y_desc = nullptr, b_desc = nullptr;
    MLU_CNNL_CHECK(cnnlCreateTensorDescriptor(&y_desc));
    MLU_CNNL_CHECK(cnnlCreateTensorDescriptor(&b_desc));
    MLU_CNNL_CHECK(cnnlSetTensorDescriptor(y_desc, CNNL_LAYOUT_ARRAY, cnnl_dt, 2, ydims));
    MLU_CNNL_CHECK(cnnlSetTensorDescriptor(b_desc, CNNL_LAYOUT_ARRAY, cnnl_dt, 1, bdims));

    size_t ws_size = 0;
    cnnlStatus_t st = cnnlGetBiasAddBackwardWorkspaceSize(handle, y_desc, b_desc, 1, &ws_size);
    bool ok = (st == CNNL_STATUS_SUCCESS);
    if (ok) {
        void *ws = GetCnnlWorkspace(device, queue, ws_size);
        st = cnnlBiasAddBackward_v2(handle, y_desc, grad_output->DataPtr(), 1, b_desc, grad_bias->DataPtr(), ws,
                                    ws_size);
        ok = (st == CNNL_STATUS_SUCCESS);
        if (ok) {
            core::mlu::DebugSyncQueue(queue, "LinearBackwardBias");
        }
    }
    MLU_CNNL_CHECK(cnnlDestroyTensorDescriptor(y_desc));
    MLU_CNNL_CHECK(cnnlDestroyTensorDescriptor(b_desc));
    return ok;
}

bool TryCnnlBatchMatMulRaw(Device device, bool trans_a, bool trans_b, int64_t bs, int64_t m, int64_t n, int64_t k,
                           const void *a_ptr, const void *b_ptr, void *d_ptr, DataType dtype, DataType acc_dtype,
                           const char *debug_name) {
    if (!CnnlGemmEnabled() || !FitsInt32(bs) || !FitsInt32(m) || !FitsInt32(n) || !FitsInt32(k)) {
        return false;
    }
    const int64_t a_total = bs * m * k;
    const int64_t b_total = bs * k * n;
    const int64_t d_total = bs * m * n;
    if (!FitsInt32(a_total) || !FitsInt32(b_total) || !FitsInt32(d_total)) {
        return false;
    }
    cnnlDataType_t cnnl_dt;
    cnnlDataType_t cnnl_acc_dt;
    if (!ToCnnlDtype(dtype, &cnnl_dt) || !ToCnnlDtype(acc_dtype, &cnnl_acc_dt)) {
        return false;
    }

    auto [handle, queue] = GetCnnlContext(device);
    int ad[1] = {static_cast<int>(a_total)};
    int bd[1] = {static_cast<int>(b_total)};
    int dd[1] = {static_cast<int>(d_total)};
    cnnlTensorDescriptor_t a_desc = nullptr, b_desc = nullptr, d_desc = nullptr;
    MLU_CNNL_CHECK(cnnlCreateTensorDescriptor(&a_desc));
    MLU_CNNL_CHECK(cnnlCreateTensorDescriptor(&b_desc));
    MLU_CNNL_CHECK(cnnlCreateTensorDescriptor(&d_desc));
    MLU_CNNL_CHECK(cnnlSetTensorDescriptor(a_desc, CNNL_LAYOUT_ARRAY, cnnl_dt, 1, ad));
    MLU_CNNL_CHECK(cnnlSetTensorDescriptor(b_desc, CNNL_LAYOUT_ARRAY, cnnl_dt, 1, bd));
    MLU_CNNL_CHECK(cnnlSetTensorDescriptor(d_desc, CNNL_LAYOUT_ARRAY, cnnl_acc_dt, 1, dd));

    cnnlStrideBatchMatMulDescriptor_t desc = nullptr;
    cnnlStrideBatchMatMulAlgo_t algo = nullptr;
    cnnlStrideBatchMatMulHeuristicResult_t heur = nullptr;
    MLU_CNNL_CHECK(cnnlCreateStrideBatchMatMulDescriptor(&desc));
    MLU_CNNL_CHECK(cnnlCreateStrideBatchMatMulAlgo(&algo));
    MLU_CNNL_CHECK(cnnlCreateStrideBatchMatMulHeuristicResult(&heur));
    int32_t max_bdim = 1;
    int32_t allow_tf32 = 0;
    cnnlDataType_t compute_type = CNNL_DTYPE_FLOAT;
    MLU_CNNL_CHECK(cnnlSetStrideBatchMatMulDescAttr(desc, CNNL_STRIDE_BMM_MAX_BATCH_DIM, &max_bdim, sizeof(max_bdim)));
    MLU_CNNL_CHECK(cnnlSetStrideBatchMatMulDescAttr(desc, CNNL_STRIDE_BMM_ALLOW_TF32, &allow_tf32, sizeof(allow_tf32)));
    MLU_CNNL_CHECK(
        cnnlSetStrideBatchMatMulDescAttr(desc, CNNL_STRIDE_BMM_COMPUTE_TYPE, &compute_type, sizeof(compute_type)));

    const int32_t m32 = static_cast<int32_t>(m);
    const int32_t n32 = static_cast<int32_t>(n);
    const int32_t k32 = static_cast<int32_t>(k);
    const int32_t lda = trans_a ? m32 : k32;
    const int32_t ldb = trans_b ? k32 : n32;
    const int32_t ldd = n32;
    int32_t bsz[1] = {static_cast<int32_t>(bs)};
    int64_t sa[1] = {m * k};
    int64_t sb[1] = {k * n};
    int64_t sd[1] = {m * n};
    float alpha = 1.0f;
    float beta = 0.0f;
    int count = 0;
    size_t ws_size = 0;
    cnnlStatus_t qst = cnnlGetStrideBatchMatMulAlgoHeuristic_v2(handle, desc, a_desc, b_desc, d_desc, d_desc, trans_a,
                                                                trans_b, &alpha, &beta, m32, n32, k32, lda, ldb, ldd,
                                                                ldd, bsz, sa, sb, sd, sd, nullptr, 1, &heur, &count);
    bool ok = (qst == CNNL_STATUS_SUCCESS && count >= 1);
    if (ok) {
        MLU_CNNL_CHECK(cnnlGetStrideBatchMatMulHeuristicResult(heur, &algo, &ws_size));
        void *ws = GetCnnlWorkspace(device, queue, ws_size);
        cnnlStatus_t rst = cnnlStrideBatchMatMul_v3(handle, desc, algo, trans_a, trans_b, m32, n32, k32, bsz, &alpha,
                                                    a_desc, a_ptr, lda, sa, b_desc, b_ptr, ldb, sb, &beta, d_desc,
                                                    d_ptr, ldd, sd, ws, ws_size, d_desc, d_ptr, ldd, sd);
        if (rst != CNNL_STATUS_SUCCESS) {
            ok = false;
        } else if (debug_name != nullptr) {
            core::mlu::DebugSyncQueue(queue, debug_name);
        }
    }

    MLU_CNNL_CHECK(cnnlDestroyStrideBatchMatMulHeuristicResult(heur));
    MLU_CNNL_CHECK(cnnlDestroyStrideBatchMatMulAlgo(algo));
    MLU_CNNL_CHECK(cnnlDestroyStrideBatchMatMulDescriptor(desc));
    MLU_CNNL_CHECK(cnnlDestroyTensorDescriptor(a_desc));
    MLU_CNNL_CHECK(cnnlDestroyTensorDescriptor(b_desc));
    MLU_CNNL_CHECK(cnnlDestroyTensorDescriptor(d_desc));
    return ok;
}

std::shared_ptr<Tensor> TryCnnlBatchMatMul(bool trans_a, bool trans_b, int64_t bs, int64_t m, int64_t n, int64_t k,
                                           const std::shared_ptr<Tensor> &a, const std::shared_ptr<Tensor> &b,
                                           const std::vector<int64_t> &out_dims, DataType out_dtype, Device device,
                                           const char *debug_name, bool force_f32_out = false) {
    if (bs == 1) {
        return TryCnnlMatMul2D(trans_a, trans_b, m, n, k, a, b, out_dims, out_dtype, device, debug_name, force_f32_out);
    }
    if (!CnnlGemmEnabled()) {
        return nullptr;
    }
    const DataType compute_dt = PromoteDataTypes(a->Dtype(), b->Dtype());
    const DataType acc_dt = force_f32_out ? DataType::kFLOAT32 : compute_dt;
    cnnlDataType_t unused_dt;
    if (!ToCnnlDtype(compute_dt, &unused_dt) || !ToCnnlDtype(acc_dt, &unused_dt)) {
        return nullptr;
    }
    auto a_use = CastIfNeeded(a, compute_dt);
    auto b_use = CastIfNeeded(b, compute_dt);
    auto out = std::make_shared<Tensor>(out_dims, acc_dt, device);
    if (!TryCnnlBatchMatMulRaw(device, trans_a, trans_b, bs, m, n, k, a_use->DataPtr(), b_use->DataPtr(),
                               out->DataPtr(), compute_dt, acc_dt, debug_name)) {
        return nullptr;
    }
    if (!force_f32_out && out_dtype != acc_dt) {
        return std::make_shared<Tensor>(out->To(out_dtype));
    }
    return out;
}

#endif // USE_CNNL

} // namespace

// -----------------------------------------------------------------------------
// Linear
// -----------------------------------------------------------------------------

std::shared_ptr<Tensor> LinearForward(const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &weight,
                                      bool transpose, const std::shared_ptr<Tensor> &bias) {
    const auto &input_dims = input->Dims();
    CHECK_GE(input_dims.size(), 2);
    const int64_t in_features = *input_dims.rbegin();

    const auto &weight_dims = weight->Dims();
    CHECK_EQ(weight_dims.size(), 2);
    CHECK_EQ(in_features, weight_dims[transpose ? 1 : 0]);
    const int64_t out_features = weight_dims[transpose ? 0 : 1];

    CHECK(input->GetDevice() == weight->GetDevice()) << "Linear weight device mismatch";
    if (bias) {
        CHECK(input->GetDevice() == bias->GetDevice()) << "Linear bias device mismatch";
        CHECK_EQ(bias->Dims().size(), 1);
        CHECK_EQ(bias->Dims()[0], out_features);
    }

    auto output_dims = input_dims;
    *output_dims.rbegin() = out_features;
    const int64_t rows = LinearRows(input_dims);
    if (rows == 0 || out_features == 0) {
        return std::make_shared<Tensor>(output_dims, input->Dtype(), input->GetDevice());
    }

#ifdef USE_CNNL
    // For a 16-bit forward with bias, let the matmul produce FP32, add the bias in FP32 and round
    // once on the way back, instead of rounding twice.
    const bool f32_bias_fuse = (bias != nullptr) && (input->Dtype() != DataType::kFLOAT32);
    if (auto cnnl_out = TryCnnlMatMul2D(false, transpose, rows, out_features, in_features, input, weight, output_dims,
                                        input->Dtype(), input->GetDevice(), "LinearForward", f32_bias_fuse)) {
        if (!bias || TryCnnlBiasAdd(cnnl_out->GetDevice(), bias, cnnl_out, rows, out_features)) {
            if (f32_bias_fuse && cnnl_out->Dtype() != input->Dtype()) {
                cnnl_out = std::make_shared<Tensor>(cnnl_out->To(input->Dtype()));
            }
            return cnnl_out;
        }
    }
#endif
    auto output = std::make_shared<Tensor>(output_dims, input->Dtype(), input->GetDevice());

    auto in_host = ToHostFloat(input, input->GetDevice().type());
    auto w_host = ToHostFloat(weight, weight->GetDevice().type());
    std::vector<float> out_host(static_cast<size_t>(rows * out_features));

    // output = input * weight^T when transpose is true and weight is [out, in].
    HostGemm(false, transpose, rows, out_features, in_features, in_host.data(), in_features, w_host.data(),
             transpose ? in_features : out_features, 0.0f, out_host.data(), out_features);

    if (bias) {
        auto b_host = ToHostFloat(bias, bias->GetDevice().type());
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t j = 0; j < out_features; ++j) { out_host[r * out_features + j] += b_host[j]; }
        }
    }

    FromHostFloat(out_host, output, output->GetDevice().type());
    return output;
}

std::shared_ptr<Tensor> LinearBackwardInput(const std::shared_ptr<Tensor> &weight,
                                            const std::shared_ptr<Tensor> &grad_output, bool transpose,
                                            int64_t in_features, int64_t out_features,
                                            const std::vector<int64_t> &input_dims) {
    CheckLinearGradient(input_dims, grad_output->Dims(), in_features, out_features);
    CHECK(weight->GetDevice() == grad_output->GetDevice()) << "Linear weight device mismatch";
    CHECK_EQ(weight->Dims().size(), 2);
    CHECK_EQ(weight->Dims()[transpose ? 1 : 0], in_features) << "Linear weight width mismatch";
    CHECK_EQ(weight->Dims()[transpose ? 0 : 1], out_features) << "Linear weight width mismatch";
    // Same dtype policy as the CUDA / MACA backends: the GEMM runs in the dtype the forward used and the incoming
    // gradient is cast to it first, so an FP32 gradient from CrossEntropy does not turn the whole backward into FP32.
    // FIXME: the bf16 result is stored in FP32 like on CUDA / MACA; revisit when autograd/autocast owns this.
    const auto compute_dtype = weight->Dtype();
    const auto output_dtype = compute_dtype == DataType::kBFLOAT16 ? DataType::kFLOAT32 : compute_dtype;
    const int64_t rows = LinearRows(input_dims);
    if (rows == 0 || in_features == 0) {
        return std::make_shared<Tensor>(input_dims, output_dtype, grad_output->GetDevice());
    }
    auto grad_input = std::make_shared<Tensor>(input_dims, output_dtype, grad_output->GetDevice());
    if (!grad_output->NumElements()) {
        grad_input->Fill(0.0);
        return grad_input;
    }
    auto grad_compute = CastIfNeeded(grad_output, compute_dtype);
#ifdef USE_CNNL
    // transpose=true: weight is [out, in] and grad_input = grad_output * weight (NN);
    // transpose=false: weight is [in, out] and grad_input = grad_output * weight^T (NT).
    if (auto cnnl_out = TryCnnlMatMul2D(false, !transpose, rows, in_features, out_features, grad_compute, weight,
                                        input_dims, output_dtype, grad_output->GetDevice(), "LinearBackwardInput",
                                        output_dtype != compute_dtype)) {
        return cnnl_out;
    }
#endif

    auto g_host = ToHostFloat(grad_compute, grad_compute->GetDevice().type());
    auto w_host = ToHostFloat(weight, weight->GetDevice().type());
    std::vector<float> gi_host(static_cast<size_t>(rows * in_features));

    if (transpose) {
        HostGemm(false, false, rows, in_features, out_features, g_host.data(), out_features, w_host.data(), in_features,
                 0.0f, gi_host.data(), in_features);
    } else {
        HostGemm(false, true, rows, in_features, out_features, g_host.data(), out_features, w_host.data(), out_features,
                 0.0f, gi_host.data(), in_features);
    }

    FromHostFloat(gi_host, grad_input, grad_input->GetDevice().type());
    return grad_input;
}

std::shared_ptr<Tensor> LinearBackwardWeight(const std::shared_ptr<Tensor> &input,
                                             const std::shared_ptr<Tensor> &grad_output, bool transpose,
                                             int64_t in_features, int64_t out_features) {
    CheckLinearGradient(input->Dims(), grad_output->Dims(), in_features, out_features);
    CHECK(input->GetDevice() == grad_output->GetDevice()) << "Linear gradient device mismatch";
    // Same dtype policy as the CUDA / MACA backends: the GEMM runs in the dtype the forward used and the incoming
    // gradient is cast to it first, so an FP32 gradient from CrossEntropy does not turn the whole backward into FP32.
    // FIXME: the bf16 result is stored in FP32 like on CUDA / MACA; revisit when autograd/autocast owns this.
    const auto compute_dtype = input->Dtype();
    const auto output_dtype = compute_dtype == DataType::kBFLOAT16 ? DataType::kFLOAT32 : compute_dtype;
    const std::vector<int64_t> weight_dims
        = transpose ? std::vector<int64_t>{out_features, in_features} : std::vector<int64_t>{in_features, out_features};
    auto grad_weight = std::make_shared<Tensor>(weight_dims, output_dtype, grad_output->GetDevice());
    if (!grad_weight->NumElements()) {
        return grad_weight;
    }
    const int64_t rows = LinearRows(input->Dims());
    if (!rows) {
        grad_weight->Fill(0.0);
        return grad_weight;
    }
    auto grad_compute = CastIfNeeded(grad_output, compute_dtype);
#ifdef USE_CNNL
    // transpose=true: grad_weight(out,in) = grad_output^T(out,rows) * input(rows,in);
    // transpose=false: grad_weight(in,out) = input^T(in,rows) * grad_output(rows,out).
    auto cnnl_out = transpose ? TryCnnlMatMul2D(true, false, out_features, in_features, rows, grad_compute, input,
                                                weight_dims, output_dtype, grad_output->GetDevice(),
                                                "LinearBackwardWeight", output_dtype != compute_dtype)
                              : TryCnnlMatMul2D(true, false, in_features, out_features, rows, input, grad_compute,
                                                weight_dims, output_dtype, grad_output->GetDevice(),
                                                "LinearBackwardWeight", output_dtype != compute_dtype);
    if (cnnl_out) {
        return cnnl_out;
    }
#endif

    auto in_host = ToHostFloat(input, input->GetDevice().type());
    auto g_host = ToHostFloat(grad_compute, grad_compute->GetDevice().type());
    std::vector<float> gw_host(static_cast<size_t>(out_features * in_features));

    if (transpose) {
        HostGemm(true, false, out_features, in_features, rows, g_host.data(), out_features, in_host.data(), in_features,
                 0.0f, gw_host.data(), in_features);
    } else {
        HostGemm(true, false, in_features, out_features, rows, in_host.data(), in_features, g_host.data(), out_features,
                 0.0f, gw_host.data(), out_features);
    }

    FromHostFloat(gw_host, grad_weight, grad_weight->GetDevice().type());
    return grad_weight;
}

std::shared_ptr<Tensor> LinearBackwardBias(const std::shared_ptr<Tensor> &grad_output, int64_t out_features) {
    CHECK_GE(grad_output->Dims().size(), 2);
    CHECK_EQ(grad_output->Dims().back(), out_features) << "Linear bias gradient width mismatch";
    // Same dtype policy as the CUDA / MACA backends: the GEMM runs in the dtype the forward used and the incoming
    // gradient is cast to it first, so an FP32 gradient from CrossEntropy does not turn the whole backward into FP32.
    // FIXME: the bf16 result is stored in FP32 like on CUDA / MACA; revisit when autograd/autocast owns this.
    const auto compute_dtype = grad_output->Dtype();
    const auto output_dtype = compute_dtype == DataType::kBFLOAT16 ? DataType::kFLOAT32 : compute_dtype;
    auto grad_bias
        = std::make_shared<Tensor>(std::vector<int64_t>{out_features}, output_dtype, grad_output->GetDevice());
    if (!grad_bias->NumElements()) {
        return grad_bias;
    }
    const int64_t rows = LinearRows(grad_output->Dims());
    if (!rows) {
        grad_bias->Fill(0.0);
        return grad_bias;
    }
#ifdef USE_CNNL
    if (grad_bias->Dtype() == grad_output->Dtype()
        && TryCnnlBiasAddBackward(grad_output->GetDevice(), grad_output, grad_bias, rows, out_features)) {
        return grad_bias;
    }
#endif

    auto g_host = ToHostFloat(grad_output, grad_output->GetDevice().type());
    std::vector<float> gb_host(static_cast<size_t>(out_features), 0.0f);
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t j = 0; j < out_features; ++j) { gb_host[j] += g_host[r * out_features + j]; }
    }

    FromHostFloat(gb_host, grad_bias, grad_bias->GetDevice().type());
    return grad_bias;
}

// -----------------------------------------------------------------------------
// Matmul (batched: the last two axes are the matrix, batch axes must match)
// -----------------------------------------------------------------------------

std::shared_ptr<Tensor> MatmulForward(const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &other) {
    const auto &input_dims = input->Dims();
    const auto &other_dims = other->Dims();
    const auto output_dims = MatmulOutputDims(input_dims, other_dims);
    CHECK(input->GetDevice() == other->GetDevice()) << "Matmul device mismatch";

    const int64_t m = input_dims[input_dims.size() - 2];
    const int64_t k = input_dims[input_dims.size() - 1];
    const int64_t n = other_dims[other_dims.size() - 1];
    const int64_t bs = NumElementsOf(std::vector<int64_t>(input_dims.begin(), input_dims.end() - 2));

    if (bs == 0 || m == 0 || n == 0) {
        return std::make_shared<Tensor>(output_dims, input->Dtype(), input->GetDevice());
    }
#ifdef USE_CNNL
    if (auto cnnl_out = TryCnnlBatchMatMul(false, false, bs, m, n, k, input, other, output_dims, input->Dtype(),
                                           input->GetDevice(), "MatmulForward")) {
        return cnnl_out;
    }
#endif
    auto output = std::make_shared<Tensor>(output_dims, input->Dtype(), input->GetDevice());

    auto a_host = ToHostFloat(input, input->GetDevice().type());
    auto b_host = ToHostFloat(other, other->GetDevice().type());
    std::vector<float> out_host(static_cast<size_t>(bs * m * n));

    for (int64_t b = 0; b < bs; ++b) {
        HostGemm(false, false, m, n, k, a_host.data() + b * m * k, k, b_host.data() + b * k * n, n, 0.0f,
                 out_host.data() + b * m * n, n);
    }

    FromHostFloat(out_host, output, output->GetDevice().type());
    return output;
}

std::shared_ptr<Tensor> MatmulBackwardInput(const std::shared_ptr<Tensor> &other,
                                            const std::shared_ptr<Tensor> &grad_output,
                                            const std::vector<int64_t> &input_dims) {
    const auto &other_dims = other->Dims();
    const auto &grad_dims = grad_output->Dims();
    CHECK_GE(grad_dims.size(), 2);
    CHECK_EQ(grad_dims.size(), other_dims.size()) << "Matmul ranks must match";
    CHECK_EQ(grad_dims.back(), other_dims.back()) << "Matmul output width mismatch";
    const int64_t m = grad_dims[grad_dims.size() - 2];
    const int64_t n = grad_dims[grad_dims.size() - 1];
    const int64_t k = other_dims[other_dims.size() - 2];
    const int64_t bs = NumElementsOf(std::vector<int64_t>(grad_dims.begin(), grad_dims.end() - 2));
    // Same dtype policy as the CUDA / MACA backends: the GEMM runs in the dtype the forward used and the incoming
    // gradient is cast to it first, so an FP32 gradient from CrossEntropy does not turn the whole backward into FP32.
    // FIXME: the bf16 result is stored in FP32 like on CUDA / MACA; revisit when autograd/autocast owns this.
    const auto compute_dtype = other->Dtype();
    const auto output_dtype = compute_dtype == DataType::kBFLOAT16 ? DataType::kFLOAT32 : compute_dtype;

    if (bs == 0 || m == 0 || k == 0) {
        return std::make_shared<Tensor>(input_dims, output_dtype, grad_output->GetDevice());
    }
    auto grad_input = std::make_shared<Tensor>(input_dims, output_dtype, grad_output->GetDevice());
    auto grad_compute = CastIfNeeded(grad_output, compute_dtype);
#ifdef USE_CNNL
    // grad_input(bs,m,k) = grad(bs,m,n) * other(bs,k,n)^T
    if (auto cnnl_out
        = TryCnnlBatchMatMul(false, true, bs, m, k, n, grad_compute, other, input_dims, output_dtype,
                             grad_output->GetDevice(), "MatmulBackwardInput", output_dtype != compute_dtype)) {
        return cnnl_out;
    }
#endif

    auto g_host = ToHostFloat(grad_compute, grad_compute->GetDevice().type());
    auto b_host = ToHostFloat(other, other->GetDevice().type());
    std::vector<float> gi_host(static_cast<size_t>(bs * m * k));

    for (int64_t b = 0; b < bs; ++b) {
        HostGemm(false, true, m, k, n, g_host.data() + b * m * n, n, b_host.data() + b * k * n, n, 0.0f,
                 gi_host.data() + b * m * k, k);
    }

    FromHostFloat(gi_host, grad_input, grad_input->GetDevice().type());
    return grad_input;
}

std::shared_ptr<Tensor> MatmulBackwardOther(const std::shared_ptr<Tensor> &input1,
                                            const std::shared_ptr<Tensor> &grad_output,
                                            const std::vector<int64_t> &other_dims) {
    const auto &input_dims = input1->Dims();
    const auto &grad_dims = grad_output->Dims();
    CHECK_GE(input_dims.size(), 2);
    CHECK_EQ(grad_dims.size(), input_dims.size()) << "Matmul ranks must match";
    CHECK_EQ(grad_dims[grad_dims.size() - 2], input_dims[input_dims.size() - 2]) << "Matmul row count mismatch";
    const int64_t m = input_dims[input_dims.size() - 2];
    const int64_t k = input_dims[input_dims.size() - 1];
    const int64_t n = grad_dims[grad_dims.size() - 1];
    const int64_t bs = NumElementsOf(std::vector<int64_t>(input_dims.begin(), input_dims.end() - 2));
    // Same dtype policy as the CUDA / MACA backends: the GEMM runs in the dtype the forward used and the incoming
    // gradient is cast to it first, so an FP32 gradient from CrossEntropy does not turn the whole backward into FP32.
    // FIXME: the bf16 result is stored in FP32 like on CUDA / MACA; revisit when autograd/autocast owns this.
    const auto compute_dtype = input1->Dtype();
    const auto output_dtype = compute_dtype == DataType::kBFLOAT16 ? DataType::kFLOAT32 : compute_dtype;

    if (bs == 0 || k == 0 || n == 0) {
        return std::make_shared<Tensor>(other_dims, output_dtype, grad_output->GetDevice());
    }
    auto grad_other = std::make_shared<Tensor>(other_dims, output_dtype, grad_output->GetDevice());
    auto grad_compute = CastIfNeeded(grad_output, compute_dtype);
#ifdef USE_CNNL
    // grad_other(bs,k,n) = input(bs,m,k)^T * grad(bs,m,n)
    if (auto cnnl_out
        = TryCnnlBatchMatMul(true, false, bs, k, n, m, input1, grad_compute, other_dims, output_dtype,
                             grad_output->GetDevice(), "MatmulBackwardOther", output_dtype != compute_dtype)) {
        return cnnl_out;
    }
#endif

    auto a_host = ToHostFloat(input1, input1->GetDevice().type());
    auto g_host = ToHostFloat(grad_compute, grad_compute->GetDevice().type());
    std::vector<float> go_host(static_cast<size_t>(bs * k * n));

    for (int64_t b = 0; b < bs; ++b) {
        HostGemm(true, false, k, n, m, a_host.data() + b * m * k, k, g_host.data() + b * m * n, n, 0.0f,
                 go_host.data() + b * k * n, n);
    }

    FromHostFloat(go_host, grad_other, grad_other->GetDevice().type());
    return grad_other;
}

} // namespace infini_train::kernels::mlu

REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, LinearForward,
                infini_train::kernels::mlu::LinearForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, LinearBackwardInput,
                infini_train::kernels::mlu::LinearBackwardInput)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, LinearBackwardWeight,
                infini_train::kernels::mlu::LinearBackwardWeight)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, LinearBackwardBias,
                infini_train::kernels::mlu::LinearBackwardBias)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, MatmulForward,
                infini_train::kernels::mlu::MatmulForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, MatmulBackwardInput,
                infini_train::kernels::mlu::MatmulBackwardInput)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, MatmulBackwardOther,
                infini_train::kernels::mlu::MatmulBackwardOther)

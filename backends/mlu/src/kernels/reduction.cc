// 对应上游 src/kernels/cuda/reduction.cu 的 host 集成部分；设备 kernel 在 reduction.mlu。
// 沿 dim 求 Max / Min / Sum / Mean：dim 前后各维折叠成 N/W，该维为 H，按 (n*H+h)*W+w 寻址。
// Max / Min 的 backward 用严格比较重放找首个 argmax，tie 时梯度归最早出现的元素
// （与 CPU ReduceOpBackwardMask 的 > / < 语义一致）。

#include <algorithm>
#include <functional>
#include <memory>
#include <numeric>
#include <utility>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/common/common.h"
#include "infini_train/include/core/runtime/device_guard.h"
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

// PyTorch 惯例：负维从尾部数（CPU/CUDA 参考实现均支持，这里归一化到 [0, ndim)）
int64_t NormalizeDim(const std::vector<int64_t> &dims, int64_t dim) {
    if (dim < 0) {
        dim += static_cast<int64_t>(dims.size());
    }
    return dim;
}

// 从完整输入形状算折叠后的 N/H/W（dim 之前各维之积 / 该维长度 / 之后各维之积）
struct LineDims {
    int64_t N;
    int64_t H;
    int64_t W;
};

LineDims MakeLineDims(const std::vector<int64_t> &input_dims, int64_t dim) {
    CHECK_GE(dim, 0) << "Currently we do not support negative dimension";
    CHECK_LT(dim, input_dims.size());
    LineDims d;
    d.N = std::accumulate(input_dims.begin(), input_dims.begin() + dim, int64_t(1), std::multiplies<int64_t>());
    d.H = input_dims[dim];
    d.W = std::accumulate(input_dims.begin() + dim + 1, input_dims.end(), int64_t(1), std::multiplies<int64_t>());
    return d;
}

std::vector<int64_t> OutputDims(const std::vector<int64_t> &input_dims, int64_t dim, bool keep_dim) {
    auto dims = input_dims;
    if (keep_dim) {
        dims[dim] = 1;
    } else {
        dims.erase(dims.begin() + dim);
    }
    return dims;
}
} // namespace

std::shared_ptr<Tensor> MaxForward(const std::shared_ptr<Tensor> &input, const int64_t dim, const bool keep_dim) {
    const auto ld = MakeLineDims(input->Dims(), NormalizeDim(input->Dims(), dim));
    CHECK_GT(ld.H, 0) << "MLU Max: cannot reduce an empty axis";
    auto output = std::make_shared<Tensor>(OutputDims(input->Dims(), NormalizeDim(input->Dims(), dim), keep_dim),
                                           input->Dtype(), input->GetDevice());
    const auto queue = CurrentQueue(input->GetDevice());
    core::mlu::DispatchMluFunc<INFINI_MLU_FLOATING_TYPES>(
        input->Dtype(),
        [=]<typename T>() {
            MaxForwardLaunch(input->DataPtr(), output->DataPtr(), ld.H, ld.W, ld.N * ld.W, MluTypeTag<T>(), queue);
            ::infini_train::core::mlu::DebugSyncQueue(queue, "MaxForward");
        },
        "MLU MaxForward");
    return output;
}

std::shared_ptr<Tensor> MaxBackward(const std::shared_ptr<Tensor> &grad_output, const std::shared_ptr<Tensor> &input,
                                    const std::shared_ptr<Tensor> & /*reduced*/, const int64_t dim,
                                    const bool keep_dim) {
    auto grad_input = std::make_shared<Tensor>(input->Dims(), input->Dtype(), input->GetDevice());
    const auto ld = MakeLineDims(input->Dims(), NormalizeDim(input->Dims(), dim));
    CHECK_EQ(grad_output->NumElements(), ld.N * ld.W);
    const auto queue = CurrentQueue(input->GetDevice());
    core::mlu::DispatchMluFunc<INFINI_MLU_FLOATING_TYPES>(
        input->Dtype(),
        [=]<typename T>() {
            MaxBackwardLaunch(input->DataPtr(), grad_output->DataPtr(), grad_input->DataPtr(), ld.H, ld.W, ld.N * ld.W,
                              MluTypeTag<T>(), queue);
            ::infini_train::core::mlu::DebugSyncQueue(queue, "MaxBackward");
        },
        "MLU MaxBackward");
    return grad_input;
}

std::shared_ptr<Tensor> MinForward(const std::shared_ptr<Tensor> &input, const int64_t dim, const bool keep_dim) {
    const auto ld = MakeLineDims(input->Dims(), NormalizeDim(input->Dims(), dim));
    CHECK_GT(ld.H, 0) << "MLU Min: cannot reduce an empty axis";
    auto output = std::make_shared<Tensor>(OutputDims(input->Dims(), NormalizeDim(input->Dims(), dim), keep_dim),
                                           input->Dtype(), input->GetDevice());
    const auto queue = CurrentQueue(input->GetDevice());
    core::mlu::DispatchMluFunc<INFINI_MLU_FLOATING_TYPES>(
        input->Dtype(),
        [=]<typename T>() {
            MinForwardLaunch(input->DataPtr(), output->DataPtr(), ld.H, ld.W, ld.N * ld.W, MluTypeTag<T>(), queue);
            ::infini_train::core::mlu::DebugSyncQueue(queue, "MinForward");
        },
        "MLU MinForward");
    return output;
}

std::shared_ptr<Tensor> MinBackward(const std::shared_ptr<Tensor> &grad_output, const std::shared_ptr<Tensor> &input,
                                    const std::shared_ptr<Tensor> & /*reduced*/, const int64_t dim,
                                    const bool keep_dim) {
    auto grad_input = std::make_shared<Tensor>(input->Dims(), input->Dtype(), input->GetDevice());
    const auto ld = MakeLineDims(input->Dims(), NormalizeDim(input->Dims(), dim));
    CHECK_EQ(grad_output->NumElements(), ld.N * ld.W);
    const auto queue = CurrentQueue(input->GetDevice());
    core::mlu::DispatchMluFunc<INFINI_MLU_FLOATING_TYPES>(
        input->Dtype(),
        [=]<typename T>() {
            MinBackwardLaunch(input->DataPtr(), grad_output->DataPtr(), grad_input->DataPtr(), ld.H, ld.W, ld.N * ld.W,
                              MluTypeTag<T>(), queue);
            ::infini_train::core::mlu::DebugSyncQueue(queue, "MinBackward");
        },
        "MLU MinBackward");
    return grad_input;
}
std::shared_ptr<Tensor> SumForward(const std::shared_ptr<Tensor> &input, const int64_t dim, const bool keep_dim) {
    const auto ld = MakeLineDims(input->Dims(), NormalizeDim(input->Dims(), dim));
    auto output = std::make_shared<Tensor>(OutputDims(input->Dims(), NormalizeDim(input->Dims(), dim), keep_dim),
                                           input->Dtype(), input->GetDevice());
    const auto queue = CurrentQueue(input->GetDevice());
    core::mlu::DispatchMluFunc<INFINI_MLU_FLOATING_TYPES>(
        input->Dtype(),
        [=]<typename T>() {
            SumForwardLaunch(input->DataPtr(), output->DataPtr(), ld.H, ld.W, ld.N * ld.W, /*is_mean=*/false,
                             MluTypeTag<T>(), queue);
            ::infini_train::core::mlu::DebugSyncQueue(queue, "SumForward");
        },
        "MLU SumForward");
    return output;
}

std::shared_ptr<Tensor> SumBackward(const std::shared_ptr<Tensor> &grad_output, const std::vector<int64_t> &input_dims,
                                    const int64_t dim, const bool keep_dim) {
    auto grad_input = std::make_shared<Tensor>(input_dims, grad_output->Dtype(), grad_output->GetDevice());
    const auto ld = MakeLineDims(input_dims, NormalizeDim(input_dims, dim));
    CHECK_EQ(grad_output->NumElements(), ld.N * ld.W);
    const auto queue = CurrentQueue(grad_output->GetDevice());
    core::mlu::DispatchMluFunc<INFINI_MLU_FLOATING_TYPES>(
        grad_output->Dtype(),
        [=]<typename T>() {
            SumBackwardLaunch(grad_output->DataPtr(), grad_input->DataPtr(), ld.H, ld.W, ld.N * ld.W, /*is_mean=*/false,
                              MluTypeTag<T>(), queue);
            ::infini_train::core::mlu::DebugSyncQueue(queue, "SumBackward");
        },
        "MLU SumBackward");
    return grad_input;
}

std::shared_ptr<Tensor> MeanForward(const std::shared_ptr<Tensor> &input, const int64_t dim, const bool keep_dim) {
    const auto ld = MakeLineDims(input->Dims(), NormalizeDim(input->Dims(), dim));
    auto output = std::make_shared<Tensor>(OutputDims(input->Dims(), NormalizeDim(input->Dims(), dim), keep_dim),
                                           input->Dtype(), input->GetDevice());
    const auto queue = CurrentQueue(input->GetDevice());
    core::mlu::DispatchMluFunc<INFINI_MLU_FLOATING_TYPES>(
        input->Dtype(),
        [=]<typename T>() {
            SumForwardLaunch(input->DataPtr(), output->DataPtr(), ld.H, ld.W, ld.N * ld.W, /*is_mean=*/true,
                             MluTypeTag<T>(), queue);
            ::infini_train::core::mlu::DebugSyncQueue(queue, "MeanForward");
        },
        "MLU MeanForward");
    return output;
}

std::shared_ptr<Tensor> MeanBackward(const std::shared_ptr<Tensor> &grad_output, const std::vector<int64_t> &input_dims,
                                     const int64_t dim, const bool keep_dim) {
    auto grad_input = std::make_shared<Tensor>(input_dims, grad_output->Dtype(), grad_output->GetDevice());
    const auto ld = MakeLineDims(input_dims, NormalizeDim(input_dims, dim));
    CHECK_EQ(grad_output->NumElements(), ld.N * ld.W);
    const auto queue = CurrentQueue(grad_output->GetDevice());
    core::mlu::DispatchMluFunc<INFINI_MLU_FLOATING_TYPES>(
        grad_output->Dtype(),
        [=]<typename T>() {
            SumBackwardLaunch(grad_output->DataPtr(), grad_input->DataPtr(), ld.H, ld.W, ld.N * ld.W, /*is_mean=*/true,
                              MluTypeTag<T>(), queue);
            ::infini_train::core::mlu::DebugSyncQueue(queue, "MeanBackward");
        },
        "MLU MeanBackward");
    return grad_input;
}
} // namespace infini_train::kernels::mlu

REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, SumForward, infini_train::kernels::mlu::SumForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, SumBackward, infini_train::kernels::mlu::SumBackward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, MeanForward, infini_train::kernels::mlu::MeanForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, MeanBackward, infini_train::kernels::mlu::MeanBackward)

REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, MaxForward, infini_train::kernels::mlu::MaxForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, MaxBackward, infini_train::kernels::mlu::MaxBackward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, MinForward, infini_train::kernels::mlu::MinForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, MinBackward, infini_train::kernels::mlu::MinBackward)

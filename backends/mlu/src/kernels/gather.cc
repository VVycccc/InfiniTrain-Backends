// 对应上游 src/kernels/cuda/gather.cu 的 host 集成部分；设备 kernel 在 gather.mlu。
// 沿 dim 聚合，index 为 int64（负下标归一并 clamp，同 CPU/CUDA 的 norm_index 预处理）。
// 为折叠成 N/H/W 三层线性索引，要求 index 的非 dim 维与 input 完全相同（上游允许 <=，
// 框架内现有调用均为同形；如遇不同形调用会在此 CHECK 出并按需推广为 stride 版）。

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

int64_t NormalizeDim(const std::vector<int64_t> &dims, int64_t dim) {
    if (dim < 0) {
        dim += static_cast<int64_t>(dims.size());
    }
    return dim;
}
} // namespace

std::shared_ptr<Tensor> GatherForward(const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &index,
                                      int64_t dim) {
    CHECK(index->Dtype() == DataType::kINT64) << "MLU Gather: index must be int64";
    const auto &in_dims = input->Dims();
    const auto &idx_dims = index->Dims();
    CHECK_EQ(in_dims.size(), idx_dims.size());
    const int64_t d = NormalizeDim(in_dims, dim);
    CHECK_GE(d, 0);
    CHECK_LT(d, in_dims.size());
    for (int64_t i = 0; i < static_cast<int64_t>(in_dims.size()); ++i) {
        if (i != d) {
            CHECK_EQ(idx_dims[i], in_dims[i]) << "MLU Gather: index/input must match on non-gather dims";
        }
    }

    const int64_t N = std::accumulate(in_dims.begin(), in_dims.begin() + d, int64_t(1), std::multiplies<int64_t>());
    const int64_t W = std::accumulate(in_dims.begin() + d + 1, in_dims.end(), int64_t(1), std::multiplies<int64_t>());
    const int64_t H_in = in_dims[d];
    const int64_t H_out = idx_dims[d];

    auto output = std::make_shared<Tensor>(idx_dims, input->Dtype(), input->GetDevice());
    const auto queue = CurrentQueue(input->GetDevice());
    core::mlu::DispatchMluFunc<INFINI_MLU_FLOATING_TYPES>(
        input->Dtype(),
        [=]<typename T>() {
            GatherForwardLaunch(input->DataPtr(), index->DataPtr(), output->DataPtr(), H_in, H_out, W, N * H_out * W,
                                MluTypeTag<T>(), queue);
            ::infini_train::core::mlu::DebugSyncQueue(queue, "GatherForward");
        },
        "MLU GatherForward");
    return output;
}

std::shared_ptr<Tensor> GatherBackward(const std::shared_ptr<Tensor> &grad_output, const std::shared_ptr<Tensor> &index,
                                       int64_t dim, const std::vector<int64_t> &input_dims) {
    CHECK(index->Dtype() == DataType::kINT64) << "MLU Gather: index must be int64";
    const auto &idx_dims = index->Dims();
    const int64_t d = NormalizeDim(input_dims, dim);
    CHECK_GE(d, 0);
    CHECK_LT(d, input_dims.size());

    const int64_t N
        = std::accumulate(input_dims.begin(), input_dims.begin() + d, int64_t(1), std::multiplies<int64_t>());
    const int64_t W
        = std::accumulate(input_dims.begin() + d + 1, input_dims.end(), int64_t(1), std::multiplies<int64_t>());
    const int64_t H_in = input_dims[d];
    const int64_t H_out = idx_dims[d];
    CHECK_EQ(grad_output->NumElements(), N * H_out * W);

    auto grad_input = std::make_shared<Tensor>(input_dims, grad_output->Dtype(), grad_output->GetDevice());
    const auto queue = CurrentQueue(grad_output->GetDevice());
    core::mlu::DispatchMluFunc<INFINI_MLU_FLOATING_TYPES>(
        grad_output->Dtype(),
        [=]<typename T>() {
            GatherBackwardLaunch(index->DataPtr(), grad_output->DataPtr(), grad_input->DataPtr(), H_in, H_out, W, N * W,
                                 MluTypeTag<T>(), queue);
            ::infini_train::core::mlu::DebugSyncQueue(queue, "GatherBackward");
        },
        "MLU GatherBackward");
    return grad_input;
}
} // namespace infini_train::kernels::mlu

REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, GatherForward,
                infini_train::kernels::mlu::GatherForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, GatherBackward,
                infini_train::kernels::mlu::GatherBackward)

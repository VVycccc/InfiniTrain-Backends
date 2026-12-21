// 对应上游 src/kernels/cuda/gather.cu 的 host 集成部分；设备 kernel 在 gather.mlu。
// 沿 dim 聚合，index 为 int64（负下标归一并 clamp，同 CPU/CUDA 的 norm_index 预处理）。
// 设备 kernel 把 input / index / output 折叠成 N/H/W 三层线性索引，要求 index 在非 dim 维上与 input 同形
// （框架里的 MoE 排序、TP 的 loss 都是这一种）。index 在非 dim 维上比 input 小的时候（上游允许 <=），
// 转 routing.cc 里基于 release CPU kernel 的通用路径。
// GatherBackward 同时是框架 ScatterAdd 的前向入口，不经过 GatherForward，所以两个入口各自做完整的检查。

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

// Gather along `dim` through the release CPU kernel (routing.cc), for index tensors that are smaller than the
// input on a non-gather axis.
std::shared_ptr<Tensor> GatherForwardHost(const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &index,
                                          int64_t dim);

namespace {

cnrtQueue_t CurrentQueue(const Device &device) {
    return dynamic_cast<infini_train::core::mlu::MluStream *>(
               infini_train::core::GetDeviceGuardImpl(device.type())->GetStream(device))
        ->mlu_queue();
}

// Checks shared by both entry points: an int64 index next to the data, and a valid axis.
int64_t CheckGatherArgs(const std::shared_ptr<Tensor> &data, const std::shared_ptr<Tensor> &index, int64_t dim) {
    CHECK(index->Dtype() == DataType::kINT64) << "MLU Gather: index must be int64";
    CHECK(data->GetDevice() == index->GetDevice()) << "MLU Gather: data and index must be on the same device";
    CHECK_EQ(data->Dims().size(), index->Dims().size());
    const int64_t d = dim < 0 ? dim + static_cast<int64_t>(data->Dims().size()) : dim;
    CHECK_GE(d, 0);
    CHECK_LT(d, static_cast<int64_t>(data->Dims().size()));
    return d;
}
} // namespace

std::shared_ptr<Tensor> GatherForward(const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &index,
                                      int64_t dim) {
    const auto &in_dims = input->Dims();
    const auto &idx_dims = index->Dims();
    const int64_t d = CheckGatherArgs(input, index, dim);
    // Align with PyTorch semantics: index.size(d) <= input.size(d) for d != dim
    for (int64_t i = 0; i < static_cast<int64_t>(in_dims.size()); ++i) {
        if (i != d) {
            CHECK_LE(idx_dims[i], in_dims[i])
                << "MLU Gather: index.size(" << i << ") must be <= input.size(" << i << ") on non-gather dims";
        }
    }
    CHECK(index->NumElements() == 0 || in_dims[d] > 0) << "MLU Gather: cannot gather from an empty axis";

    bool spans_other_dims = true;
    for (int64_t i = 0; i < static_cast<int64_t>(in_dims.size()) && spans_other_dims; ++i) {
        spans_other_dims = i == d || idx_dims[i] == in_dims[i];
    }
    if (!spans_other_dims) {
        return GatherForwardHost(input, index, d);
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
    const auto &idx_dims = index->Dims();
    const int64_t d = CheckGatherArgs(grad_output, index, dim);
    CHECK_EQ(input_dims.size(), idx_dims.size());
    // The kernel reads the index line by line next to the gradient, so both must cover every other axis fully.
    CHECK(grad_output->Dims() == idx_dims) << "MLU GatherBackward: gradient must have the shape of the index";
    for (int64_t i = 0; i < static_cast<int64_t>(input_dims.size()); ++i) {
        if (i != d) {
            CHECK_EQ(idx_dims[i], input_dims[i])
                << "MLU GatherBackward: index.size(" << i << ") must equal input.size(" << i << ") on non-gather dims";
        }
    }

    const int64_t N
        = std::accumulate(input_dims.begin(), input_dims.begin() + d, int64_t(1), std::multiplies<int64_t>());
    const int64_t W
        = std::accumulate(input_dims.begin() + d + 1, input_dims.end(), int64_t(1), std::multiplies<int64_t>());
    const int64_t H_in = input_dims[d];
    const int64_t H_out = idx_dims[d];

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

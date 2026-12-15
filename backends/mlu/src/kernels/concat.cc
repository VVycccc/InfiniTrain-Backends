// 对应上游 src/kernels/cuda/concat.cu 的 host 集成部分。
// 设备侧复用 split.mlu 的拷贝 kernel（声明见 mlu_kernel_api.h）：
// ConcatForward 与 SplitBackward 是同一映射（块连续 -> 目标 strided 行段），
// ConcatBackward 与 SplitForward 是同一映射（目标 strided 行段 -> 块连续），角色对调零新代码。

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

std::shared_ptr<Tensor> ConcatForward(const std::vector<std::shared_ptr<Tensor>> &inputs, int64_t dim) {
    CHECK(!inputs.empty());
    const auto &base_dims = inputs[0]->Dims();
    const int64_t d = NormalizeDim(base_dims, dim);
    CHECK_GE(d, 0);
    CHECK_LT(d, base_dims.size());

    for (const auto &t : inputs) {
        CHECK(t->Dims() == base_dims) << "MLU Concat: all inputs must match on non-concat dims";
    }
    int64_t H_in = 0;
    for (const auto &t : inputs) { H_in += t->Dims()[d]; }
    const int64_t N = std::accumulate(base_dims.begin(), base_dims.begin() + d, int64_t(1), std::multiplies<int64_t>());
    const int64_t W
        = std::accumulate(base_dims.begin() + d + 1, base_dims.end(), int64_t(1), std::multiplies<int64_t>());

    auto out_dims = base_dims;
    out_dims[d] = H_in;
    auto output = std::make_shared<Tensor>(out_dims, inputs[0]->Dtype(), inputs[0]->GetDevice());
    const auto queue = CurrentQueue(inputs[0]->GetDevice());
    core::mlu::DispatchMluFunc<INFINI_MLU_ALL_NUMERIC_TYPES>(
        inputs[0]->Dtype(),
        [=]<typename T>() {
            int64_t start = 0;
            for (const auto &t : inputs) {
                const int64_t H_out = t->Dims()[d];
                // 块连续 -> 输出 strided 行段：SplitBackwardLaunch 的映射
                SplitBackwardLaunch(t->DataPtr(), output->DataPtr(), H_in, H_out, W, start, N * H_out * W,
                                    MluTypeTag<T>(), queue);
                start += H_out;
            }
            ::infini_train::core::mlu::DebugSyncQueue(queue, "ConcatForward");
        },
        "MLU ConcatForward");
    return output;
}

std::vector<std::shared_ptr<Tensor>> ConcatBackward(const std::shared_ptr<Tensor> &grad_output,
                                                    const std::vector<std::vector<int64_t>> &input_dims_list,
                                                    int64_t dim) {
    CHECK(!input_dims_list.empty());
    const auto &base_dims = input_dims_list[0];
    const int64_t d = NormalizeDim(base_dims, dim);
    CHECK_GE(d, 0);
    CHECK_LT(d, base_dims.size());

    int64_t H_in = 0;
    for (const auto &dims : input_dims_list) { H_in += dims[d]; }
    const int64_t N = std::accumulate(base_dims.begin(), base_dims.begin() + d, int64_t(1), std::multiplies<int64_t>());
    const int64_t W
        = std::accumulate(base_dims.begin() + d + 1, base_dims.end(), int64_t(1), std::multiplies<int64_t>());
    CHECK_EQ(grad_output->NumElements(), N * H_in * W);

    const auto queue = CurrentQueue(grad_output->GetDevice());
    std::vector<std::shared_ptr<Tensor>> grads;
    grads.reserve(input_dims_list.size());
    core::mlu::DispatchMluFunc<INFINI_MLU_ALL_NUMERIC_TYPES>(
        grad_output->Dtype(),
        [&]<typename T>() {
            int64_t start = 0;
            for (const auto &dims : input_dims_list) {
                auto grad = std::make_shared<Tensor>(dims, grad_output->Dtype(), grad_output->GetDevice());
                const int64_t H_out = dims[d];
                // 输出 strided 行段 -> 块连续：SplitForwardLaunch 的映射
                SplitForwardLaunch(grad_output->DataPtr(), grad->DataPtr(), H_in, H_out, W, start, N * H_out * W,
                                   MluTypeTag<T>(), queue);
                start += H_out;
                grads.push_back(std::move(grad));
            }
            ::infini_train::core::mlu::DebugSyncQueue(queue, "ConcatBackward");
        },
        "MLU ConcatBackward");
    return grads;
}
} // namespace infini_train::kernels::mlu

REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, ConcatForward,
                infini_train::kernels::mlu::ConcatForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, ConcatBackward,
                infini_train::kernels::mlu::ConcatBackward)

// 对应上游 src/kernels/cuda/split.cu 的 host 集成部分；设备 kernel 在 split.mlu。
// PP 路径按 stage 切层时由框架 autograd transform.cc 的 SplitFunction 调用
// （SplitForward / SplitBackward），语义与 CPU/MACA 实现一致。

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
} // namespace

std::vector<std::shared_ptr<Tensor>> SplitForward(const std::shared_ptr<Tensor> &input, int64_t split_size, int dim) {
    CHECK_GT(split_size, 0);
    CHECK_GE(dim, 0) << "Currently we do not support negative dimension";
    const auto &input_dims = input->Dims();
    CHECK_LT(dim, input_dims.size());

    const int64_t N
        = std::accumulate(input_dims.begin(), input_dims.begin() + dim, int64_t(1), std::multiplies<int64_t>());
    const int64_t W
        = std::accumulate(input_dims.begin() + dim + 1, input_dims.end(), int64_t(1), std::multiplies<int64_t>());
    const int64_t H_in = input_dims[dim];
    const auto queue = CurrentQueue(input->GetDevice());

    std::vector<std::shared_ptr<Tensor>> outputs;
    for (int64_t start = 0; start < H_in; start += split_size) {
        const int64_t H_out = std::min(split_size, H_in - start);
        auto output_dims = input_dims;
        output_dims[dim] = H_out;
        auto output = std::make_shared<Tensor>(output_dims, input->Dtype(), input->GetDevice());
        core::mlu::DispatchMluFunc<INFINI_MLU_ALL_NUMERIC_TYPES>(
            input->Dtype(),
            [=]<typename T>() {
                SplitForwardLaunch(input->DataPtr(), output->DataPtr(), H_in, H_out, W, start, N * H_out * W,
                                   MluTypeTag<T>(), queue);
                ::infini_train::core::mlu::DebugSyncQueue(queue, "SplitForward");
            },
            "MLU SplitForward");
        outputs.push_back(std::move(output));
    }
    return outputs;
}

std::shared_ptr<Tensor> SplitBackward(const std::vector<int64_t> &input_dims, int64_t split_size, int dim,
                                      const std::vector<std::shared_ptr<Tensor>> &grad_outputs) {
    CHECK_GT(split_size, 0);
    CHECK_GE(dim, 0) << "Currently we do not support negative dimension";
    CHECK_LT(dim, input_dims.size());
    CHECK(!grad_outputs.empty());
    CHECK_EQ(grad_outputs.size(), (input_dims[dim] + split_size - 1) / split_size);

    const auto &grad = grad_outputs[0];
    auto grad_input = std::make_shared<Tensor>(input_dims, grad->Dtype(), grad->GetDevice());
    // split_size 不整除时尾块更短，未覆盖区域必须保持 0
    grad_input->Fill(0.0);

    const int64_t N
        = std::accumulate(input_dims.begin(), input_dims.begin() + dim, int64_t(1), std::multiplies<int64_t>());
    const int64_t W
        = std::accumulate(input_dims.begin() + dim + 1, input_dims.end(), int64_t(1), std::multiplies<int64_t>());
    const int64_t H_in = input_dims[dim];
    const auto queue = CurrentQueue(grad->GetDevice());

    core::mlu::DispatchMluFunc<INFINI_MLU_ALL_NUMERIC_TYPES>(
        grad->Dtype(),
        [=]<typename T>() {
            for (int64_t start = 0, idx = 0; start < H_in; start += split_size, ++idx) {
                const int64_t H_out = std::min(split_size, H_in - start);
                SplitBackwardLaunch(grad_outputs[idx]->DataPtr(), grad_input->DataPtr(), H_in, H_out, W, start,
                                    N * H_out * W, MluTypeTag<T>(), queue);
            }
            ::infini_train::core::mlu::DebugSyncQueue(queue, "SplitBackward");
        },
        "MLU SplitBackward");
    return grad_input;
}
} // namespace infini_train::kernels::mlu

REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, SplitForward, infini_train::kernels::mlu::SplitForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, SplitBackward,
                infini_train::kernels::mlu::SplitBackward)

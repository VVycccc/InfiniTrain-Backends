// 对应上游 src/kernels/cuda/outer.cu 的 host 集成部分；设备 kernel 在 outer.mlu。

#include <cstdint>
#include <memory>
#include <tuple>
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

std::shared_ptr<Tensor> InDtype(const std::shared_ptr<Tensor> &tensor, DataType dtype) {
    return tensor->Dtype() == dtype ? tensor : std::make_shared<Tensor>(tensor->To(dtype));
}
} // namespace

std::shared_ptr<Tensor> OuterForward(const std::shared_ptr<Tensor> &input, const std::shared_ptr<Tensor> &other) {
    CHECK_EQ(input->Dims().size(), 1);
    CHECK_EQ(other->Dims().size(), 1);
    CHECK(input->GetDevice() == other->GetDevice());
    CHECK(other->Dtype() == input->Dtype()) << "MLU Outer: both inputs must have one dtype";

    const int64_t M = input->Dims()[0];
    const int64_t N = other->Dims()[0];
    auto output = std::make_shared<Tensor>(std::vector<int64_t>{M, N}, input->Dtype(), input->GetDevice());
    if (!output->NumElements()) {
        return output;
    }
    const auto queue = CurrentQueue(input->GetDevice());
    core::mlu::DispatchMluFunc<INFINI_MLU_FLOATING_TYPES>(
        input->Dtype(),
        [=]<typename T>() {
            OuterForwardLaunch(input->DataPtr(), other->DataPtr(), output->DataPtr(), M, N, MluTypeTag<T>(), queue);
            ::infini_train::core::mlu::DebugSyncQueue(queue, "OuterForward");
        },
        "MLU OuterForward");
    return output;
}

std::tuple<std::shared_ptr<Tensor>, std::shared_ptr<Tensor>> OuterBackward(const std::shared_ptr<Tensor> &input,
                                                                           const std::shared_ptr<Tensor> &other,
                                                                           const std::shared_ptr<Tensor> &grad_output) {
    CHECK_EQ(grad_output->Dims().size(), 2);
    const int64_t M = input->Dims()[0];
    const int64_t N = other->Dims()[0];
    CHECK_EQ(grad_output->Dims()[0], M);
    CHECK_EQ(grad_output->Dims()[1], N);

    // The compute dtype comes from the saved inputs, not from the gradient. The gradients are accumulated in FP32;
    // an empty axis gives zero gradients (the reduction loop then has nothing to add).
    const DataType compute = PromoteDataTypes(input->Dtype(), other->Dtype());
    CHECK(compute == DataType::kFLOAT32 || compute == DataType::kBFLOAT16) << "MLU OuterBackward: unsupported dtype";
    const auto in = InDtype(input, compute);
    const auto rhs = InDtype(other, compute);
    const auto grad = InDtype(grad_output, compute);
    const auto device = grad_output->GetDevice();
    auto grad_input = std::make_shared<Tensor>(std::vector<int64_t>{M}, DataType::kFLOAT32, device);
    auto grad_other = std::make_shared<Tensor>(std::vector<int64_t>{N}, DataType::kFLOAT32, device);
    if (M > 0 || N > 0) {
        const auto queue = CurrentQueue(device);
        core::mlu::DispatchMluFunc<INFINI_MLU_FLOATING_TYPES>(
            compute,
            [=]<typename T>() {
                OuterBackwardLaunch(in->DataPtr(), rhs->DataPtr(), grad->DataPtr(), grad_input->DataPtr(),
                                    grad_other->DataPtr(), M, N, MluTypeTag<T>(), queue);
                ::infini_train::core::mlu::DebugSyncQueue(queue, "OuterBackward");
            },
            "MLU OuterBackward");
    }
    return {grad_input, grad_other};
}
} // namespace infini_train::kernels::mlu

REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, OuterForward, infini_train::kernels::mlu::OuterForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, OuterBackward,
                infini_train::kernels::mlu::OuterBackward)

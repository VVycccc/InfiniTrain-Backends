// 对应上游 src/kernels/cuda/vocab_parallel_cross_entropy.cu 的 Backward host 集成部分；
// 设备 kernel 在 vocab_parallel_cross_entropy.mlu。前向由 tensor_parallel.cc 用基础算子组合，
// 反向需要专用 kernel（softmax_local / 掩码 / 平滑项一起参与）。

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

std::shared_ptr<Tensor> VocabParallelCrossEntropyBackward(const std::shared_ptr<Tensor> &grad_output,
                                                          const std::shared_ptr<Tensor> &softmax_local,
                                                          const std::shared_ptr<Tensor> &target_mask,
                                                          const std::shared_ptr<Tensor> &masked_target,
                                                          const std::shared_ptr<Tensor> &valid_mask_local,
                                                          int64_t vocab_size_local, int64_t vocab_size_original,
                                                          float label_smoothing) {
    const int64_t rows = softmax_local->NumElements() / vocab_size_local;
    CHECK_EQ(masked_target->NumElements(), rows);
    CHECK_EQ(target_mask->NumElements(), rows);
    CHECK_EQ(valid_mask_local->NumElements(), vocab_size_local);

    const int dloss_is_scalar = grad_output->Dims().empty() ? 1 : 0;
    if (!dloss_is_scalar) {
        CHECK_EQ(grad_output->NumElements(), rows);
    }

    auto grad_input
        = std::make_shared<Tensor>(softmax_local->Dims(), softmax_local->Dtype(), softmax_local->GetDevice());
    const auto queue = CurrentQueue(softmax_local->GetDevice());
    const float one_minus_label_smoothing = 1.0f - label_smoothing;
    const float smoothing_term = label_smoothing / static_cast<float>(vocab_size_original);
    core::mlu::DispatchMluFunc<INFINI_MLU_FLOATING_TYPES>(
        softmax_local->Dtype(),
        [=]<typename T>() {
            VocabParallelCEBackwardLaunch(softmax_local->DataPtr(), grad_output->DataPtr(), target_mask->DataPtr(),
                                          masked_target->DataPtr(), valid_mask_local->DataPtr(), grad_input->DataPtr(),
                                          rows, vocab_size_local, dloss_is_scalar, one_minus_label_smoothing,
                                          smoothing_term, MluTypeTag<T>(), queue);
            ::infini_train::core::mlu::DebugSyncQueue(queue, "VocabParallelCrossEntropyBackward");
        },
        "MLU VocabParallelCrossEntropyBackward");
    return grad_input;
}
} // namespace infini_train::kernels::mlu

REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, VocabParallelCrossEntropyBackward,
                infini_train::kernels::mlu::VocabParallelCrossEntropyBackward)

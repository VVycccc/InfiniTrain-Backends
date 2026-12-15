#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <unordered_map>
#include <vector>

#include "glog/logging.h"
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
using TensorPtr = std::shared_ptr<Tensor>;
using Shape = std::vector<int64_t>;
int64_t Axis(const Shape &dims, int64_t dim) {
    const auto rank = static_cast<int64_t>(dims.size());
    if (dim < 0) {
        dim += rank;
    }
    CHECK_GE(dim, 0);
    CHECK_LT(dim, rank);
    return dim;
}
int64_t Inner(const Shape &dims, int64_t dim) {
    return std::accumulate(dims.begin() + dim + 1, dims.end(), int64_t{1}, std::multiplies<int64_t>());
}
Shape Reduced(Shape dims, int64_t dim, bool keep) {
    if (keep) {
        dims[dim] = 1;
    } else {
        dims.erase(dims.begin() + dim);
    }
    return dims;
}
// A reduction and the gradient of a repeat have the same contiguous layout;
// their reverse operations broadcast one value to each member of the group.
TensorPtr Group(const TensorPtr &src, const Shape &out_dims, int64_t group, int64_t inner, bool reduce, bool mean) {
    auto out = std::make_shared<Tensor>(out_dims, src->Dtype(), src->GetDevice());
    if (!out->NumElements()) {
        return out;
    }
    auto device = src->GetDevice();
    auto *stream = dynamic_cast<core::mlu::MluStream *>(core::GetDeviceGuardImpl(device.type())->GetStream(device));
    CHECK(stream);
    core::mlu::DispatchMluFunc<INFINI_MLU_FLOATING_TYPES>(
        src->Dtype(),
        [&]<typename T>() {
            GroupLaunch(src->DataPtr(), out->DataPtr(), out->NumElements(), group, inner, reduce, mean, MluTypeTag<T>(),
                        stream->mlu_queue());
        },
        "MLU group reduction or broadcast");
    return out;
}
} // namespace
// Concat is implemented in concat.cc; Stack is a concat of singleton views along the new axis.
TensorPtr ConcatForward(const std::vector<TensorPtr> &inputs, int64_t dim);
std::vector<TensorPtr> ConcatBackward(const TensorPtr &g, const std::vector<Shape> &shapes, int64_t dim);
TensorPtr RepeatInterleaveForward(const TensorPtr &input, int64_t repeat, int64_t dim) {
    auto dims = input->Dims();
    dim = Axis(dims, dim);
    CHECK_GT(repeat, 0);
    CHECK_LE(dims[dim], std::numeric_limits<int64_t>::max() / repeat);
    dims[dim] *= repeat;
    auto out = std::make_shared<Tensor>(dims, input->Dtype(), input->GetDevice());
    if (out->SizeInBytes()) {
        auto device = input->GetDevice();
        auto *stream = dynamic_cast<core::mlu::MluStream *>(core::GetDeviceGuardImpl(device.type())->GetStream(device));
        CHECK(stream);
        RepeatBytes(input->DataPtr(), out->DataPtr(), out->SizeInBytes(), repeat,
                    Inner(dims, dim) * kDataTypeToSize.at(input->Dtype()), stream->mlu_queue());
    }
    return out;
}
TensorPtr RepeatInterleaveBackward(const TensorPtr &g, const Shape &dims, int64_t dim) {
    dim = Axis(dims, dim);
    auto shape = g->Dims();
    CHECK_EQ(shape.size(), dims.size());
    auto extent = shape[dim];
    shape[dim] = dims[dim];
    CHECK(shape == dims);
    if (!dims[dim]) {
        CHECK_EQ(extent, 0);
        return std::make_shared<Tensor>(dims, g->Dtype(), g->GetDevice());
    }
    CHECK_EQ(extent % dims[dim], 0);
    CHECK_GE(extent, dims[dim]);
    return Group(g, dims, extent / dims[dim], Inner(dims, dim), true, false);
}
TensorPtr StackForward(const std::vector<TensorPtr> &inputs, int64_t dim) {
    CHECK(!inputs.empty());
    auto dims = inputs.front()->Dims();
    auto expanded = dims;
    expanded.push_back(1);
    dim = Axis(expanded, dim);
    expanded = dims;
    expanded.insert(expanded.begin() + dim, 1);
    std::vector<TensorPtr> views;
    for (const auto &p : inputs) {
        CHECK(p->Dims() == dims);
        views.push_back(std::make_shared<Tensor>(*p, 0, expanded));
    }
    return ConcatForward(views, dim);
}
std::vector<TensorPtr> StackBackward(const Shape &dims, int64_t dim, const TensorPtr &g) {
    dim = Axis(g->Dims(), dim);
    auto shape = g->Dims();
    auto count = shape[dim];
    shape.erase(shape.begin() + dim);
    CHECK(shape == dims);
    shape.insert(shape.begin() + dim, 1);
    auto parts = ConcatBackward(g, std::vector<Shape>(count, shape), dim);
    for (auto &p : parts) { p = std::make_shared<Tensor>(*p, 0, dims); }
    return parts;
}
std::vector<TensorPtr> TopKForward(const TensorPtr &x, int64_t k, int64_t dim, bool largest, bool sorted) {
    auto dims = x->Dims();
    dim = Axis(dims, dim);
    const int64_t width = dims[dim];
    CHECK_GT(k, 0);
    CHECK_LE(k, width);
    dims[dim] = k;
    auto values = std::make_shared<Tensor>(dims, x->Dtype(), x->GetDevice());
    auto indices = std::make_shared<Tensor>(dims, DataType::kINT64, x->GetDevice());
    if (values->NumElements()) {
        auto device = x->GetDevice();
        auto *stream = dynamic_cast<core::mlu::MluStream *>(core::GetDeviceGuardImpl(device.type())->GetStream(device));
        CHECK(stream);
        core::mlu::DispatchMluFunc<INFINI_MLU_FLOATING_TYPES>(
            x->Dtype(),
            [&]<typename T>() {
                TopKLaunch(x->DataPtr(), values->DataPtr(), static_cast<int64_t *>(indices->DataPtr()),
                           values->NumElements() / k, width, k, Inner(dims, dim), largest, MluTypeTag<T>(),
                           stream->mlu_queue());
            },
            "MLU TopK");
    }
    return {values, indices};
}
TensorPtr TopKBackward(const TensorPtr &g, const TensorPtr &indices, const Shape &dims, int64_t dim) {
    dim = Axis(dims, dim);
    CHECK(g->GetDevice() == indices->GetDevice() && indices->Dtype() == DataType::kINT64
          && g->Dims() == indices->Dims());
    auto shape = g->Dims();
    CHECK_EQ(shape.size(), dims.size());
    auto k = shape[dim];
    shape[dim] = dims[dim];
    CHECK(shape == dims);
    CHECK_GT(k, 0);
    CHECK_LE(k, dims[dim]);
    auto out = std::make_shared<Tensor>(dims, g->Dtype(), g->GetDevice());
    if (out->NumElements()) {
        auto device = g->GetDevice();
        auto *stream = dynamic_cast<core::mlu::MluStream *>(core::GetDeviceGuardImpl(device.type())->GetStream(device));
        CHECK(stream);
        core::mlu::DispatchMluFunc<INFINI_MLU_FLOATING_TYPES>(
            g->Dtype(),
            [&]<typename T>() {
                TopKGradLaunch(g->DataPtr(), static_cast<const int64_t *>(indices->DataPtr()), out->DataPtr(),
                               out->NumElements(), dims[dim], k, Inner(dims, dim), MluTypeTag<T>(),
                               stream->mlu_queue());
            },
            "MLU TopKBackward");
    }
    return out;
}
} // namespace infini_train::kernels::mlu

REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, RepeatInterleaveForward,
                infini_train::kernels::mlu::RepeatInterleaveForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, RepeatInterleaveBackward,
                infini_train::kernels::mlu::RepeatInterleaveBackward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, StackForward, infini_train::kernels::mlu::StackForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, StackBackward,
                infini_train::kernels::mlu::StackBackward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, TopKForward, infini_train::kernels::mlu::TopKForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, TopKBackward, infini_train::kernels::mlu::TopKBackward)

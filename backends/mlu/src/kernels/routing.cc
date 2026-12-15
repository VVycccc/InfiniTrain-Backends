#include <cstdint>
#include <memory>
#include <ostream>
#include <vector>

#include "glog/logging.h"

#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/tensor.h"

namespace infini_train::kernels::mlu {
namespace {
using TensorPtr = std::shared_ptr<Tensor>;
using Shape = std::vector<int64_t>;
constexpr auto kCpu = Device::DeviceType::kCPU;
TensorPtr On(const TensorPtr &x, Device d) { return std::make_shared<Tensor>(x->To(d)); }
TensorPtr Host(const TensorPtr &x) { return On(x, Device(kCpu, 0)); }
} // namespace
// Use the release's checked CPU routing kernels until native indexed copies are available.
TensorPtr ScatterForward(const TensorPtr &values, const TensorPtr &indices, const Shape &dims) {
    CHECK(values->GetDevice() == indices->GetDevice());
    CHECK(!dims.empty());
    auto shape = indices->Dims();
    CHECK_EQ(shape.size(), dims.size());
    shape.back() = dims.back();
    CHECK(shape == dims);
    auto x = Host(values), idx = Host(indices);
    auto y = Dispatcher::Instance()
                 .GetKernel({kCpu, "ScatterForward"})
                 .Call<TensorPtr, const TensorPtr &, const TensorPtr &, const Shape &>(x, idx, dims);
    return On(y, values->GetDevice());
}
TensorPtr ScatterBackward(const TensorPtr &g, const TensorPtr &indices) {
    CHECK(g->GetDevice() == indices->GetDevice());
    CHECK(!g->Dims().empty());
    auto shape = indices->Dims();
    CHECK_EQ(g->Dims().size(), shape.size());
    shape.back() = g->Dims().back();
    CHECK(shape == g->Dims());
    auto x = Host(g), idx = Host(indices);
    auto y = Dispatcher::Instance()
                 .GetKernel({kCpu, "ScatterBackward"})
                 .Call<TensorPtr, const TensorPtr &, const TensorPtr &>(x, idx);
    return On(y, g->GetDevice());
}
} // namespace infini_train::kernels::mlu
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, ScatterForward,
                infini_train::kernels::mlu::ScatterForward)
REGISTER_KERNEL(infini_train::Device::DeviceType::kPrivateUse1, ScatterBackward,
                infini_train::kernels::mlu::ScatterBackward)

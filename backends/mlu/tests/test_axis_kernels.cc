// Reference checks for the host entry points of the kernels the tensor- and pipeline-parallel paths add:
// reductions along any axis, masked fill with masks broadcast over singleton axes, concat of inputs that differ in
// length, the gather / scatter-add shape checks and the outer product. Expected values come from plain loops over
// coordinates.

#include <algorithm>
#include <cstdint>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "infini_train/include/autograd/gather.h"
#include "infini_train/include/autograd/outer.h"
#include "infini_train/include/autograd/reduction.h"
#include "infini_train/include/autograd/transform.h"
#include "infini_train/include/core/runtime/device_guard.h"
#include "infini_train/include/core/runtime/runtime_common.h"
#include "infini_train/include/datatype.h"
#include "infini_train/include/device.h"
#include "infini_train/include/dispatcher.h"
#include "infini_train/include/nn/parallel/global.h"
#include "infini_train/include/tensor.h"
#include "infini_train_mlu/backend.h"

namespace {

using infini_train::DataType;
using infini_train::Device;
using infini_train::Tensor;
using Shape = std::vector<int64_t>;
using TensorPtr = std::shared_ptr<Tensor>;

const Device kMlu{Device::DeviceType::kPrivateUse1, 0};
constexpr float kFillValue = -1e4f;

int64_t Numel(const Shape &dims) {
    return std::accumulate(dims.begin(), dims.end(), int64_t{1}, std::multiplies<int64_t>{});
}

Shape Coordinates(const Shape &dims, int64_t flat) {
    Shape coords(dims.size());
    for (size_t d = dims.size(); d-- > 0;) {
        coords[d] = flat % dims[d];
        flat /= dims[d];
    }
    return coords;
}

int64_t FlatIndex(const Shape &coords, const Shape &dims) {
    int64_t flat = 0;
    for (size_t d = 0; d < dims.size(); ++d) { flat = flat * dims[d] + coords[d]; }
    return flat;
}

// Copies between the host and the device and waits, so the queue has drained when the host side is used.
void CopySync(void *dst, const void *src, size_t bytes, infini_train::core::MemcpyKind kind, const Device &device) {
    const infini_train::core::DeviceGuard guard(device);
    infini_train::core::GetDeviceGuardImpl(device.type())->Memcpy(dst, src, bytes, kind);
}

template <typename T> TensorPtr ToMlu(const std::vector<T> &values, const Shape &dims, DataType dtype) {
    auto tensor = std::make_shared<Tensor>(dims, dtype, kMlu);
    CopySync(tensor->DataPtr(), values.data(), values.size() * sizeof(T), infini_train::core::MemcpyKind::kH2D, kMlu);
    return tensor;
}

std::vector<float> ToHost(const TensorPtr &tensor) {
    std::vector<float> host(tensor->NumElements());
    CopySync(host.data(), tensor->DataPtr(), tensor->SizeInBytes(), infini_train::core::MemcpyKind::kD2H,
             tensor->GetDevice());
    return host;
}

// Casts a device tensor to another dtype through the backend's Cast kernel.
TensorPtr Cast(const TensorPtr &tensor, DataType dtype) { return std::make_shared<Tensor>(tensor->To(dtype)); }

void ExpectValues(const std::vector<float> &actual, const std::vector<float> &expected) {
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) { EXPECT_FLOAT_EQ(actual[i], expected[i]) << "flat index " << i; }
}

// Small integers with repeats, so Max and Min meet ties.
std::vector<float> Values(const Shape &dims) {
    std::vector<float> values(Numel(dims));
    for (size_t i = 0; i < values.size(); ++i) {
        values[i] = static_cast<float>(static_cast<int>((i * 7 + 3) % 11) - 5);
    }
    return values;
}

// Same normalization as the gather kernels: negative indices count from the end, then clamp to [0, size).
int64_t NormalizeIndex(int64_t index, int64_t size) {
    if (index < 0) {
        index += size;
    }
    return std::clamp(index, int64_t{0}, size - 1);
}

// A mask is broadcast over its trailing axes when each of its dims is 1 or equals the aligned input dim, and over
// its leading axes otherwise. Returns the flat index of the mask entry that selects input element `flat`.
int64_t MaskIndex(const Shape &shape, const Shape &mask, int64_t flat) {
    const size_t rank = shape.size();
    const size_t k = mask.size();
    bool trailing = k <= rank;
    for (size_t i = 0; trailing && i < k; ++i) { trailing = mask[i] == 1 || mask[i] == shape[rank - k + i]; }
    const auto coords = Coordinates(shape, flat);
    const size_t offset = trailing ? rank - k : 0;
    int64_t index = 0;
    for (size_t i = 0; i < k; ++i) {
        int64_t stride = 1;
        for (size_t j = i + 1; j < k; ++j) { stride *= mask[j]; }
        if (mask[i] != 1) {
            index += coords[offset + i] * stride;
        }
    }
    return index;
}

} // namespace

TEST(MluAxisKernelsTest, ReductionsAlongEveryAxis) {
    const Shape dims{2, 3, 4};
    const auto x = Values(dims);
    const auto input = ToMlu(x, dims, DataType::kFLOAT32);
    // The input value at `coords` with coordinate `d` replaced by `h`.
    const auto along = [&](const Shape &coords, int64_t d, int64_t h) {
        auto c = coords;
        c[d] = h;
        return x[FlatIndex(c, dims)];
    };
    for (int64_t dim : {int64_t{0}, int64_t{1}, int64_t{2}, int64_t{-1}, int64_t{-3}}) {
        const int64_t d = dim < 0 ? dim + 3 : dim;
        for (bool keep : {false, true}) {
            SCOPED_TRACE("dim " + std::to_string(dim) + (keep ? ", keep_dim" : ", no keep_dim"));
            Shape out_dims = dims;
            if (keep) {
                out_dims[d] = 1;
            } else {
                out_dims.erase(out_dims.begin() + d);
            }
            const int64_t n = Numel(out_dims);
            std::vector<float> sum(n), mean(n), max(n), min(n), grad(n);
            std::vector<float> sum_grad(x.size()), mean_grad(x.size()), max_grad(x.size(), 0.0f),
                min_grad(x.size(), 0.0f);
            for (int64_t o = 0; o < n; ++o) {
                auto coords = Coordinates(out_dims, o);
                if (!keep) {
                    coords.insert(coords.begin() + d, 0);
                }
                float acc = 0.0f;
                int64_t arg_max = 0, arg_min = 0;
                for (int64_t h = 0; h < dims[d]; ++h) {
                    const float v = along(coords, d, h);
                    acc += v;
                    if (v > along(coords, d, arg_max)) {
                        arg_max = h;
                    }
                    if (v < along(coords, d, arg_min)) {
                        arg_min = h;
                    }
                }
                // The gradient of Max / Min goes to the first argmax / argmin, as on the CPU backend.
                sum[o] = acc;
                mean[o] = acc / static_cast<float>(dims[d]);
                max[o] = along(coords, d, arg_max);
                min[o] = along(coords, d, arg_min);
                grad[o] = 0.5f * static_cast<float>(o + 1);
                for (int64_t h = 0; h < dims[d]; ++h) {
                    coords[d] = h;
                    const int64_t f = FlatIndex(coords, dims);
                    sum_grad[f] = grad[o];
                    mean_grad[f] = grad[o] / static_cast<float>(dims[d]);
                    max_grad[f] = h == arg_max ? grad[o] : 0.0f;
                    min_grad[f] = h == arg_min ? grad[o] : 0.0f;
                }
            }
            const auto upstream = ToMlu(grad, out_dims, DataType::kFLOAT32);

            infini_train::autograd::Sum sum_fn(dim, keep);
            ExpectValues(ToHost(sum_fn.Apply({input})[0]), sum);
            ExpectValues(ToHost(sum_fn.Backward({upstream})[0]), sum_grad);

            infini_train::autograd::Mean mean_fn(dim, keep);
            ExpectValues(ToHost(mean_fn.Apply({input})[0]), mean);
            ExpectValues(ToHost(mean_fn.Backward({upstream})[0]), mean_grad);

            infini_train::autograd::Max max_fn(dim, keep);
            ExpectValues(ToHost(max_fn.Apply({input})[0]), max);
            ExpectValues(ToHost(max_fn.Backward({upstream})[0]), max_grad);

            infini_train::autograd::Min min_fn(dim, keep);
            ExpectValues(ToHost(min_fn.Apply({input})[0]), min);
            ExpectValues(ToHost(min_fn.Backward({upstream})[0]), min_grad);
        }
    }
}

TEST(MluAxisKernelsTest, MaskedFillBroadcastsSingletonAxes) {
    struct Case {
        Shape shape;
        Shape mask;
        const char *name;
    };
    const std::vector<Case> cases = {
        {{2, 3}, {2, 1}, "one entry per row; also a valid trailing mask"},
        {{2, 3}, {1, 3}, "one entry per column, repeated over the rows"},
        {{2, 3}, {2, 3}, "elementwise"},
        {{2, 3}, {1}, "scalar mask"},
        {{2, 3, 4}, {2, 3, 1}, "trailing axis broadcast"},
        {{2, 3, 4}, {3, 1}, "aligned to the trailing axes"},
        {{2, 3, 4}, {1, 3, 4}, "shared [1, T, T] mask"},
        {{2, 3, 4}, {2, 1, 4}, "singleton between varying axes"},
        {{2, 3, 4, 5}, {2, 1, 4, 5}, "per-batch [B, 1, T, T] attention mask"},
        {{2, 3, 4, 5}, {2, 3, 1, 1}, "one entry per (batch, head)"},
        {{2, 3, 4, 5}, {1, 1, 4, 5}, "shared causal [1, 1, T, T] mask"},
    };
    for (const auto &c : cases) {
        SCOPED_TRACE(c.name);
        const auto x = Values(c.shape);
        const auto input = ToMlu(x, c.shape, DataType::kFLOAT32);
        std::vector<float> mask_values(Numel(c.mask));
        for (size_t i = 0; i < mask_values.size(); ++i) { mask_values[i] = (i * 5 + 1) % 3 == 0 ? 1.0f : 0.0f; }
        const auto mask = ToMlu(mask_values, c.mask, DataType::kFLOAT32);
        const int64_t n = Numel(c.shape);
        std::vector<float> out(n), ones(n, 1.0f), grad(n);
        for (int64_t f = 0; f < n; ++f) {
            const bool selected = mask_values[MaskIndex(c.shape, c.mask, f)] == 1.0f;
            out[f] = selected ? kFillValue : x[f];
            grad[f] = selected ? 0.0f : 1.0f;
        }
        infini_train::autograd::Mask fn(mask, kFillValue);
        ExpectValues(ToHost(fn.Apply({input})[0]), out);
        ExpectValues(ToHost(fn.Backward({ToMlu(ones, c.shape, DataType::kFLOAT32)})[0]), grad);
    }
}

TEST(MluAxisKernelsTest, ConcatAcceptsDifferentLengths) {
    struct Case {
        int64_t dim;
        std::vector<Shape> inputs;
    };
    const std::vector<Case> cases = {
        {0, {{2, 3}, {1, 3}, {3, 3}}},          {1, {{2, 3}, {2, 2}, {2, 1}}}, {-1, {{2, 3}, {2, 2}}},
        {1, {{2, 3, 4}, {2, 1, 4}, {2, 2, 4}}}, {0, {{0, 3}, {2, 3}}},
    };
    for (const auto &c : cases) {
        SCOPED_TRACE("concat dim " + std::to_string(c.dim));
        const int64_t d = c.dim < 0 ? c.dim + static_cast<int64_t>(c.inputs[0].size()) : c.dim;
        Shape out_dims = c.inputs.front();
        std::vector<int64_t> offsets;
        int64_t total = 0;
        for (const auto &shape : c.inputs) {
            offsets.push_back(total);
            total += shape[d];
        }
        out_dims[d] = total;

        std::vector<TensorPtr> inputs;
        std::vector<std::vector<float>> values;
        for (const auto &shape : c.inputs) {
            values.push_back(Values(shape));
            inputs.push_back(ToMlu(values.back(), shape, DataType::kFLOAT32));
        }
        std::vector<float> out(Numel(out_dims)), grad(Numel(out_dims));
        for (int64_t f = 0; f < Numel(out_dims); ++f) { grad[f] = 0.25f * static_cast<float>(f + 1); }
        std::vector<std::vector<float>> grads(values.size());
        for (size_t i = 0; i < values.size(); ++i) {
            grads[i].assign(values[i].size(), 0.0f);
            for (int64_t f = 0; f < Numel(c.inputs[i]); ++f) {
                auto coords = Coordinates(c.inputs[i], f);
                coords[d] += offsets[i];
                grads[i][f] = grad[FlatIndex(coords, out_dims)];
            }
        }
        for (int64_t f = 0; f < Numel(out_dims); ++f) {
            const auto coords = Coordinates(out_dims, f);
            for (size_t i = 0; i < values.size(); ++i) {
                if (coords[d] >= offsets[i] && coords[d] < offsets[i] + c.inputs[i][d]) {
                    auto in_coords = coords;
                    in_coords[d] -= offsets[i];
                    out[f] = values[i][FlatIndex(in_coords, c.inputs[i])];
                }
            }
        }

        infini_train::autograd::Concat fn(c.dim);
        ExpectValues(ToHost(fn.Apply(inputs)[0]), out);
        const auto actual_grads = fn.Backward({ToMlu(grad, out_dims, DataType::kFLOAT32)});
        ASSERT_EQ(actual_grads.size(), inputs.size());
        for (size_t i = 0; i < inputs.size(); ++i) { ExpectValues(ToHost(actual_grads[i]), grads[i]); }
    }
}

TEST(MluAxisKernelsTest, GatherAlongDim0) {
    const Shape dims{3, 4};
    const auto x = Values(dims);
    const auto input = ToMlu(x, dims, DataType::kFLOAT32);

    // A same-shaped index with negative and out-of-range entries takes the device kernel. The gradient of repeated
    // indices adds up.
    const Shape idx_dims{2, 4};
    std::vector<int64_t> idx(Numel(idx_dims));
    for (size_t i = 0; i < idx.size(); ++i) { idx[i] = static_cast<int>((i * 5 + 3) % 7) - 2; }
    std::vector<float> out(idx.size()), grad(idx.size()), grad_input(x.size(), 0.0f);
    for (size_t i = 0; i < idx.size(); ++i) {
        const int64_t row = NormalizeIndex(idx[i], dims[0]);
        out[i] = x[row * dims[1] + static_cast<int64_t>(i) % dims[1]];
        grad[i] = static_cast<float>(i + 1);
        grad_input[row * dims[1] + static_cast<int64_t>(i) % dims[1]] += grad[i];
    }
    infini_train::autograd::Gather device_fn(0);
    ExpectValues(ToHost(device_fn.Apply({input, ToMlu(idx, idx_dims, DataType::kINT64)})[0]), out);
    const auto grads = device_fn.Backward({ToMlu(grad, idx_dims, DataType::kFLOAT32)});
    EXPECT_EQ(grads.size(), 2u);
    ExpectValues(ToHost(grads[0]), grad_input);

    // Index [2, 1] on a [3, 4] input only covers column 0: it is smaller than the input on another axis and goes
    // through the release CPU kernel.
    const std::vector<int64_t> small_idx{2, -1};
    const std::vector<float> small_out{x[2 * dims[1]], x[2 * dims[1]]};
    infini_train::autograd::Gather host_fn(0);
    ExpectValues(ToHost(host_fn.Apply({input, ToMlu(small_idx, {2, 1}, DataType::kINT64)})[0]), small_out);
}

TEST(MluAxisKernelsTest, ScatterAddRejectsAnIndexSmallerThanTheValues) {
    // Output [2, 4], axis 1, values [2, 2], index [1, 2]: the index buffer has no second row, so the kernel must
    // refuse the call instead of reading past it. ScatterAdd::Forward is exactly this dispatch; the autograd
    // wrapper is not used because a forked process cannot enter the device guard it sets up.
    const std::vector<float> values(4, 1.0f);
    const std::vector<int64_t> idx{1, 3};
    const auto mlu_values = ToMlu(values, {2, 2}, DataType::kFLOAT32);
    const auto mlu_idx = ToMlu(idx, {1, 2}, DataType::kINT64);
    EXPECT_DEATH(
        {
            infini_train::Dispatcher::Instance().Call<std::shared_ptr<Tensor>>(
                {kMlu.type(), "GatherBackward"}, mlu_values, mlu_idx, int64_t{1}, Shape{2, 4});
        },
        "must have the shape of the index");
}

TEST(MluAxisKernelsTest, OuterProduct) {
    // input [M] times other [N] gives [M, N]; the gradients reduce the rows and the columns of the upstream gradient.
    const int64_t M = 5, N = 7;
    const auto a = Values({M});
    const auto b = Values({N});
    const auto input = ToMlu(a, {M}, DataType::kFLOAT32);
    const auto other = ToMlu(b, {N}, DataType::kFLOAT32);
    std::vector<float> out(M * N), grad(M * N), grad_input(M, 0.0f), grad_other(N, 0.0f);
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            out[m * N + n] = a[m] * b[n];
            grad[m * N + n] = 0.5f * static_cast<float>(m * N + n + 1);
            grad_input[m] += grad[m * N + n] * b[n];
            grad_other[n] += grad[m * N + n] * a[m];
        }
    }

    infini_train::autograd::Outer fn;
    const auto result = fn.Apply({input, other});
    EXPECT_EQ(result[0]->Dims(), (Shape{M, N}));
    ExpectValues(ToHost(result[0]), out);
    const auto grads = fn.Backward({ToMlu(grad, {M, N}, DataType::kFLOAT32)});
    ExpectValues(ToHost(grads[0]), grad_input);
    ExpectValues(ToHost(grads[1]), grad_other);
}

TEST(MluAxisKernelsTest, OuterProductBfloat16GivesFloat32Gradients) {
    // As on CUDA, the gradients of a bf16 outer product are accumulated in and returned as FP32. The values are
    // small integers and halves, which bf16 holds exactly.
    const int64_t M = 5, N = 7;
    const auto a = Values({M});
    const auto b = Values({N});
    const auto input = Cast(ToMlu(a, {M}, DataType::kFLOAT32), DataType::kBFLOAT16);
    const auto other = Cast(ToMlu(b, {N}, DataType::kFLOAT32), DataType::kBFLOAT16);
    std::vector<float> out(M * N), grad(M * N), grad_input(M, 0.0f), grad_other(N, 0.0f);
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            out[m * N + n] = a[m] * b[n];
            grad[m * N + n] = 0.5f * static_cast<float>(m * N + n + 1);
            grad_input[m] += grad[m * N + n] * b[n];
            grad_other[n] += grad[m * N + n] * a[m];
        }
    }

    infini_train::autograd::Outer fn;
    const auto result = fn.Apply({input, other});
    EXPECT_EQ(static_cast<int>(result[0]->Dtype()), static_cast<int>(DataType::kBFLOAT16));
    ExpectValues(ToHost(Cast(result[0], DataType::kFLOAT32)), out);
    const auto grads = fn.Backward({Cast(ToMlu(grad, {M, N}, DataType::kFLOAT32), DataType::kBFLOAT16)});
    EXPECT_EQ(static_cast<int>(grads[0]->Dtype()), static_cast<int>(DataType::kFLOAT32));
    EXPECT_EQ(static_cast<int>(grads[1]->Dtype()), static_cast<int>(DataType::kFLOAT32));
    ExpectValues(ToHost(grads[0]), grad_input);
    ExpectValues(ToHost(grads[1]), grad_other);
}

int main(int argc, char **argv) {
    ::testing::InitGoogleTest(&argc, argv);
    infini_train::backends::mlu::RegisterBackend();
    infini_train::nn::parallel::global::GlobalEnv::Instance().Init(
        /*nthread_per_process=*/1,
        /*tensor_parallel_size=*/1,
        /*sequence_parallel_enabled=*/false,
        /*pipeline_parallel_size=*/1,
        /*virtual_pipeline_parallel_size=*/1,
        /*expert_parallel_size=*/1,
        /*expert_tensor_parallel_size=*/1);
    return RUN_ALL_TESTS();
}

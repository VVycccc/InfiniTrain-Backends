#pragma once

// Launcher ABI shared by host C++20 and device C++17 translation units.
// Keep framework headers out of this interface: cncc cannot compile them.

#include <stdint.h>

#include <cnrt.h>

namespace infini_train::kernels::mlu {

// Map host scalar types to launcher dtype tags.
enum class MluScalarType : int {
    kBool = 0,
    kU8,
    kI8,
    kU16,
    kI16,
    kU32,
    kI32,
    kU64,
    kI64,
    kF16,
    kBF16,
    kF32,
    kF64,
};

// Interpret the low bytes of value_bits according to the scalar type.
void FillLaunch(void *data, uint64_t value_bits, MluScalarType type, int64_t num_elements, cnrtQueue_t queue);

void CastLaunch(void *dst, const void *src, MluScalarType dst_type, MluScalarType src_type, int64_t num_elements,
                cnrtQueue_t queue);

// Accumulate tensor += grad * rate.
void AccumulateGradLaunch(const void *grad, float rate, void *tensor, MluScalarType type, int64_t num_elements,
                          cnrtQueue_t queue);

// Adam update with bias-correction factors computed by the host.
void AdamAccumulateGradLaunch(const void *grad, void *param, void *m, void *v, float learning_rate, float beta1,
                              float beta2, float eps, float bias_correction_m, float bias_correction_v,
                              MluScalarType type, int64_t num_elements, cnrtQueue_t queue);
bool AccumulateGradVecLaunch(const void *grad, float rate, void *tensor, MluScalarType type, int64_t num_elements,
                             cnrtQueue_t queue);
bool AdamAccumulateGradVecLaunch(const void *grad, void *param, void *m, void *v, float learning_rate, float beta1,
                                 float beta2, float eps, float bias_correction_m, float bias_correction_v,
                                 MluScalarType type, int64_t num_elements, cnrtQueue_t queue);

// -----------------------------------------------------------------------------
// elementwise
// -----------------------------------------------------------------------------

// POD broadcast metadata passed by value. Shapes are right-aligned; strides assume contiguous storage.
#define MLU_MAX_BROADCAST_DIMS 8
struct MluBroadcastMeta {
    int32_t ndim;
    int64_t a_strides[MLU_MAX_BROADCAST_DIMS];
    int64_t b_strides[MLU_MAX_BROADCAST_DIMS];
    int64_t out_strides[MLU_MAX_BROADCAST_DIMS];
    int64_t a_shape[MLU_MAX_BROADCAST_DIMS];
    int64_t b_shape[MLU_MAX_BROADCAST_DIMS];
};

enum class MluUnaryOp : int {
    kNeg = 0,
    kReciprocal,
    kTanh,
    kRsqrt,
    kExp,
    kLog,
    kSin,
    kCos,
    kSigmoid,
};

enum class MluBinaryOp : int {
    kAdd = 0,
    kSub,
    kMul,
    kDiv,
    // 逻辑二元（非零判真，输出 1/0；反向框架层 FATAL，仅前向）
    kOr,
    kAnd,
    // 比较二元（输出 1/0；反向框架层 FATAL，仅前向）
    kGe,
    kGt,
    kLe,
    kLt,
};

// Apply out[i] = op(in[i]); low-precision arithmetic uses float intermediates.
void UnaryForwardLaunch(void *out, const void *in, MluUnaryOp op, MluScalarType type, int64_t num_elements,
                        cnrtQueue_t queue);

// aux is the forward output for tanh/exp/sigmoid and the forward input for other unary operations.
void UnaryBackwardLaunch(void *grad_in, const void *grad_out, const void *aux, MluUnaryOp op, MluScalarType type,
                         int64_t num_elements, cnrtQueue_t queue);

// scalar_is_base selects exponent^in instead of in^exponent.
void PowForwardLaunch(void *out, const void *in, float exponent, bool scalar_is_base, MluScalarType type,
                      int64_t num_elements, cnrtQueue_t queue);
void PowBackwardLaunch(void *grad_in, const void *grad_out, const void *in, float exponent, bool scalar_is_base,
                       MluScalarType type, int64_t num_elements, cnrtQueue_t queue);

// Apply the binary operation after mapping output indices to broadcast input offsets.
void BinaryForwardLaunch(void *out, const void *a, const void *b, MluBinaryOp op, MluScalarType type,
                         MluBroadcastMeta meta, int64_t num_elements, cnrtQueue_t queue);

// Use direct writes for equal shapes; broadcast gradients use deterministic float gather reductions.
void BinaryBackwardLaunch(void *grad_a, void *grad_b, const void *grad_out, const void *a, const void *b,
                          MluBinaryOp op, MluScalarType type, MluBroadcastMeta meta, int64_t numel_a, int64_t numel_b,
                          int64_t numel_out, cnrtQueue_t queue);

// float32 向量化路径（elementwise_vec.mlu）。各自只覆盖满足条件的算子 / 布局：能处理时发射并返回 true，
// 否则不发射、返回 false，由调用方走标量 kernel。开关见 mlu_fast_path.h。
bool BinaryForwardVecLaunchF32(void *out, const void *a, const void *b, MluBinaryOp op, MluBroadcastMeta meta,
                               int64_t num_elements, cnrtQueue_t queue);
// bf16 / fp16 二元前向的向量化路径；type 只接受 kBF16 / kF16，布局条件同 BinaryForwardVecLaunchF32
bool BinaryForwardVecLaunch16(void *out, const void *a, const void *b, MluBinaryOp op, MluBroadcastMeta meta,
                              int64_t num_elements, MluScalarType type, cnrtQueue_t queue);
bool ExpForwardVecLaunchF32(void *out, const void *in, MluUnaryOp op, int64_t num_elements, cnrtQueue_t queue);
bool UnaryForwardVecLaunch(void *out, const void *in, MluUnaryOp op, MluScalarType type, int64_t num_elements,
                           cnrtQueue_t queue);
bool UnaryBackwardVecLaunchF32(void *grad_in, const void *grad_out, const void *aux, MluUnaryOp op,
                               int64_t num_elements, cnrtQueue_t queue);
bool UnaryBackwardVecLaunch16(void *grad_in, const void *grad_out, const void *aux, MluUnaryOp op, MluScalarType type,
                              int64_t num_elements, cnrtQueue_t queue);
bool PowForwardVecLaunchF32(void *out, const void *in, float exponent, bool scalar_is_base, int64_t num_elements,
                            cnrtQueue_t queue);
bool PowForwardVecLaunch16(void *out, const void *in, float exponent, bool scalar_is_base, MluScalarType type,
                           int64_t num_elements, cnrtQueue_t queue);
bool PowBackwardVecLaunchF32(void *grad_in, const void *grad_out, const void *in, float exponent, bool scalar_is_base,
                             int64_t num_elements, cnrtQueue_t queue);
bool PowBackwardVecLaunch16(void *grad_in, const void *grad_out, const void *in, float exponent, bool scalar_is_base,
                            MluScalarType type, int64_t num_elements, cnrtQueue_t queue);
bool ScalarForwardVecLaunchF32(void *out, const void *in, float scalar, MluBinaryOp op, int64_t num_elements,
                               cnrtQueue_t queue);
bool ScalarForwardVecLaunch16(void *out, const void *in, float scalar, MluBinaryOp op, MluScalarType type,
                              int64_t num_elements, cnrtQueue_t queue);
bool ScalarBackwardVecLaunchF32(void *grad_in, const void *grad_output, float scalar, MluBinaryOp op,
                                int64_t num_elements, cnrtQueue_t queue);
bool ScalarBackwardVecLaunch16(void *grad_in, const void *grad_output, float scalar, MluBinaryOp op, MluScalarType type,
                               int64_t num_elements, cnrtQueue_t queue);
bool BinaryBackwardVecLaunchF32(void *grad_a, void *grad_b, const void *grad_output, const void *a, const void *b,
                                MluBinaryOp op, MluBroadcastMeta meta, int64_t numel_a, int64_t numel_b,
                                int64_t numel_out, cnrtQueue_t queue);
bool BinaryBackwardVecLaunch16(void *grad_a, void *grad_b, const void *grad_output, const void *a, const void *b,
                               MluBinaryOp op, MluBroadcastMeta meta, int64_t numel_a, int64_t numel_b,
                               int64_t numel_out, MluScalarType type, cnrtQueue_t queue);

// Scalar Add/Mul; the framework reduces scalar Sub/Div to these operations.
void ScalarForwardLaunch(void *out, const void *in, float scalar, MluBinaryOp op, MluScalarType type,
                         int64_t num_elements, cnrtQueue_t queue);
void ScalarBackwardLaunch(void *grad_in, const void *grad_out, float scalar, MluBinaryOp op, MluScalarType type,
                          int64_t num_elements, cnrtQueue_t queue);

// Equality produces bool output and has no backward kernel.
enum class MluCompareOp { kEquals, kLt, kLe, kGt, kGe, kAnd, kOr };
void CompareForwardLaunch(void *out, const void *a, const void *b, MluScalarType type, MluBroadcastMeta meta,
                          int64_t num_elements, MluCompareOp op, cnrtQueue_t queue);
void CompareScalarForwardLaunch(void *out, const void *in, double scalar, MluScalarType type, int64_t num_elements,
                                MluCompareOp op, cnrtQueue_t queue);

// -----------------------------------------------------------------------------
// embedding
// -----------------------------------------------------------------------------

// Token IDs are int64; out-of-range IDs are skipped, matching CUDA.
void EmbeddingForwardLaunch(const void *input, void *output, const void *weight, int64_t num_tokens, int64_t embed_dim,
                            int64_t vocab_size, MluScalarType type, cnrtQueue_t queue);
// Zero grad_weight before launch; each vocabulary row has a single writer.
void EmbeddingBackwardLaunch(const void *input, const void *grad_output, void *grad_weight, int64_t num_tokens,
                             int64_t embed_dim, int64_t vocab_size, MluScalarType type, cnrtQueue_t queue);
bool EmbeddingForwardVecLaunch(const void *input, void *output, const void *weight, int64_t num_tokens,
                               int64_t embed_dim, int64_t vocab_size, int elem_size, cnrtQueue_t queue);
bool EmbeddingBackwardVecLaunch(const void *input, const void *grad_output, void *grad_weight, int64_t num_tokens,
                                int64_t embed_dim, int64_t vocab_size, MluScalarType type, cnrtQueue_t queue);

// Row-wise normalization and loss reductions use float intermediates.

// input is [num_tokens, embed_dim]; mean_out and rstd_out are non-null FP32 buffers.
void LayerNormForwardLaunch(const void *input, const void *weight, const void *bias, float *mean_out, float *rstd_out,
                            void *output, float eps, int64_t num_tokens, int64_t embed_dim, MluScalarType type,
                            cnrtQueue_t queue);
void LayerNormBackwardLaunch(const void *input, const void *grad_output, const float *mean, const float *rstd,
                             const void *weight, void *grad_input, void *grad_weight, void *grad_bias,
                             int64_t num_tokens, int64_t embed_dim, MluScalarType type, cnrtQueue_t queue);
bool LayerNormForwardVecLaunch(const void *input, const void *weight, const void *bias, float *mean_out,
                               float *rstd_out, void *output, float eps, int64_t num_tokens, int64_t embed_dim,
                               MluScalarType type, cnrtQueue_t queue);
bool LayerNormInputGradVecLaunch(const void *input, const void *grad_output, const float *mean, const float *rstd,
                                 const void *weight, void *grad_input, int64_t num_tokens, int64_t embed_dim,
                                 MluScalarType type, cnrtQueue_t queue);
// LayerNorm 反向中 grad_weight / grad_bias 的向量化路径（layernorm_vec.mlu）
void LayerNormParameterGradVecLaunchF32(void *grad_weight, void *grad_bias, const void *input, const void *grad_output,
                                        const float *mean, const float *rstd, int64_t num_tokens, int64_t embed_dim,
                                        cnrtQueue_t queue);
bool LayerNormParameterGradVecLaunch(void *grad_weight, void *grad_bias, const void *input, const void *grad_output,
                                     const float *mean, const float *rstd, int64_t num_tokens, int64_t embed_dim,
                                     MluScalarType type, cnrtQueue_t queue);

// The host decomposes dimensions into outer, axis and inner extents.
void SoftmaxForwardLaunch(void *output, const void *input, int64_t outer_size, int64_t axis_size, int64_t inner_size,
                          MluScalarType type, cnrtQueue_t queue);
void SoftmaxBackwardLaunch(void *grad_input, const void *grad_output, const void *output, int64_t outer_size,
                           int64_t axis_size, int64_t inner_size, MluScalarType type, cnrtQueue_t queue);
bool SoftmaxForwardVecLaunch(void *output, const void *input, int64_t outer_size, int64_t axis_size, int64_t inner_size,
                             MluScalarType type, cnrtQueue_t queue);
bool SoftmaxBackwardVecLaunch(void *grad_input, const void *grad_output, const void *output, int64_t outer_size,
                              int64_t axis_size, int64_t inner_size, MluScalarType type, cnrtQueue_t queue);

// Targets are uint8 or int64. Return one loss per sample; the host averages in FP64, matching CUDA.
void CrossEntropyForwardLaunch(const void *input, const void *target, void *loss, int64_t bs, int64_t num_classes,
                               MluScalarType target_type, MluScalarType input_type, cnrtQueue_t queue);
void CrossEntropyBackwardLaunch(const void *input, void *grad_input, const void *target, const void *grad_output,
                                int64_t bs, int64_t num_classes, MluScalarType target_type, MluScalarType input_type,
                                cnrtQueue_t queue);

// -----------------------------------------------------------------------------
// transform (transpose / slice / tril / triu / mask)
// -----------------------------------------------------------------------------

// POD indexing metadata passed by value to device kernels.
#define MLU_MAX_META_DIMS 8
struct MluIndexMeta {
    int32_t ndim;
    int64_t dims[MLU_MAX_META_DIMS]; // Slice output dimensions.
    int64_t in_strides[MLU_MAX_META_DIMS];
    int64_t out_strides[MLU_MAX_META_DIMS];
    int64_t starts[MLU_MAX_META_DIMS]; // Slice only.
    int64_t steps[MLU_MAX_META_DIMS];  // Slice only.
};

// 向量化转置 / 切片（transform_vec.mlu，纯数据移动，对所有数值类型逐位一致）。elem_size 为元素字节数。
// 能处理时发射并返回 true；否则不发射、返回 false，由调用方走标量 kernel。
bool TransposeVecLaunch(const void *input, void *output, MluIndexMeta meta, int64_t dim0, int64_t dim1,
                        int64_t num_elements, int elem_size, cnrtQueue_t queue);
bool SliceForwardVecLaunch(const void *input, void *output, MluIndexMeta meta, int64_t num_elements, int elem_size,
                           cnrtQueue_t queue);
bool SliceBackwardVecLaunch(const void *grad_output, void *grad_input, MluIndexMeta meta, int64_t num_elements,
                            int elem_size, cnrtQueue_t queue);
// 向量化 MaskedFill（transform_vec.mlu），按 MaskForwardLaunch 的两种寻址方式分块处理，逐位同标量 kernel。
// lead 为 true 时要求 mask_extent * inner == num_elements（掩码恰好铺满输入）；不满足时不发射、返回 false。
bool MaskVecLaunch(const void *input, const void *mask, void *output, uint32_t one_bits, uint32_t fill_bits, bool lead,
                   int64_t mask_extent, int64_t inner, int64_t num_elements, int elem_size, cnrtQueue_t queue);

// Forward and backward both retain selected elements and zero the rest; upper selects Triu.
void TrilTriuLaunch(const void *input, void *output, int64_t rows, int64_t cols, int64_t diagonal, bool upper,
                    MluScalarType type, cnrtQueue_t queue);

// Use input/output strides; backward transposes the same dimension pair.
void TransposeLaunch(const void *input, void *output, MluIndexMeta meta, int64_t dim0, int64_t dim1,
                     int64_t num_elements, MluScalarType type, cnrtQueue_t queue);

// Populate output dims, both strides, starts and steps; zero grad_input before backward launch.
void SliceForwardLaunch(const void *input, void *output, MluIndexMeta meta, int64_t num_elements, MluScalarType type,
                        cnrtQueue_t queue);
void SliceBackwardLaunch(const void *grad_output, void *grad_input, MluIndexMeta meta, int64_t num_elements,
                         MluScalarType type, cnrtQueue_t queue);

// The mask is in the tensor's dtype; entries equal to one are selected. With `lead` one entry covers an `inner` run
// of the input (read at (i / inner) % mask_extent); otherwise the mask repeats along the elements (i % mask_extent).
void MaskForwardLaunch(const void *input, const void *mask, void *output, float value, bool lead, int64_t mask_extent,
                       int64_t inner, int64_t num_elements, MluScalarType type, cnrtQueue_t queue);
void MaskBackwardLaunch(const void *grad_output, const void *mask, void *grad_input, bool lead, int64_t mask_extent,
                        int64_t inner, int64_t num_elements, MluScalarType type, cnrtQueue_t queue);

void GroupLaunch(const void *input, void *output, int64_t n, int64_t group, int64_t inner, bool reduce, bool mean,
                 MluScalarType type, cnrtQueue_t queue);

void SwiGLULaunch(const void *x, const void *grad, void *out, int64_t n, int64_t width, MluScalarType type,
                  cnrtQueue_t queue);

void TopKLaunch(const void *x, void *v, int64_t *ids, int64_t rows, int64_t w, int64_t k, int64_t inner, bool largest,
                MluScalarType type, cnrtQueue_t queue);
void TopKGradLaunch(const void *g, const int64_t *ids, void *out, int64_t n, int64_t w, int64_t k, int64_t inner,
                    MluScalarType type, cnrtQueue_t queue);

void RepeatBytes(const void *input, void *output, int64_t bytes, int64_t repeat, int64_t inner_bytes,
                 cnrtQueue_t queue);

// >= 标量比较：输出与输入同 dtype（1/0 值），语义对齐上游 CUDA GeScalarForward（非 bool）
void GeScalarForwardLaunch(void *out, const void *in, double scalar, MluScalarType type, int64_t num_elements,
                           cnrtQueue_t queue);

// < 标量比较：输出与输入同 dtype（1/0 值），语义对齐上游 CUDA LtScalarForward
void LtScalarForwardLaunch(void *out, const void *in, double scalar, MluScalarType type, int64_t num_elements,
                           cnrtQueue_t queue);

// > / <= 标量比较：输出与输入同 dtype（1/0 值），语义对齐上游 CUDA（非 bool）
void GtScalarForwardLaunch(void *out, const void *in, double scalar, MluScalarType type, int64_t num_elements,
                           cnrtQueue_t queue);
void LeScalarForwardLaunch(void *out, const void *in, double scalar, MluScalarType type, int64_t num_elements,
                           cnrtQueue_t queue);

// -----------------------------------------------------------------------------
// split
// -----------------------------------------------------------------------------
// 沿 dim 等分切块的连续拷贝：H_in 为该维原长，H_out 为本块长度，W 为块内行宽，
// start 为本块起始行；num_elements = N * H_out * W（N 为 dim 之前各维之积）
void SplitForwardLaunch(const void *input, void *output, int64_t H_in, int64_t H_out, int64_t W, int64_t start,
                        int64_t num_elements, MluScalarType type, cnrtQueue_t queue);
void SplitBackwardLaunch(const void *grad_output, void *grad_input, int64_t H_in, int64_t H_out, int64_t W,
                         int64_t start, int64_t num_elements, MluScalarType type, cnrtQueue_t queue);

// -----------------------------------------------------------------------------
// reduction（Max / Min / Sum / Mean）
// -----------------------------------------------------------------------------
// 沿 dim 归约：input 按连续布局看成 [N][H][W]（H 为该维长度，W 为该维之后各维之积），n_lines = N*W；
// 第 i 条线对应输出元素 i，input 基址 (i / W) * H * W + i % W，线上步长 W。
// Max / Min 的 backward 梯度归该线首个 argmax（严格比较重放，与 CPU 语义一致）；
// Sum / Mean 以 float 累加后一次舍入回 T，Mean 的反向逐份 g/H。
void MaxForwardLaunch(const void *input, void *output, int64_t H, int64_t W, int64_t n_lines, MluScalarType type,
                      cnrtQueue_t queue);
void MinForwardLaunch(const void *input, void *output, int64_t H, int64_t W, int64_t n_lines, MluScalarType type,
                      cnrtQueue_t queue);
void MaxBackwardLaunch(const void *input, const void *grad_output, void *grad_input, int64_t H, int64_t W,
                       int64_t n_lines, MluScalarType type, cnrtQueue_t queue);
void MinBackwardLaunch(const void *input, const void *grad_output, void *grad_input, int64_t H, int64_t W,
                       int64_t n_lines, MluScalarType type, cnrtQueue_t queue);
void SumForwardLaunch(const void *input, void *output, int64_t H, int64_t W, int64_t n_lines, bool is_mean,
                      MluScalarType type, cnrtQueue_t queue);
void SumBackwardLaunch(const void *grad_output, void *grad_input, int64_t H, int64_t W, int64_t n_lines, bool is_mean,
                       MluScalarType type, cnrtQueue_t queue);

// 末轴归约（W == 1，每条线是连续的一段）前向的向量化路径（reduction_vec.mlu）：
// float32 / bf16 / fp16 的 Max、Sum / Mean；能处理时发射并返回 true，否则不发射、返回 false。
void MaxForwardVecLaunchF32(const void *input, void *output, int64_t H, int64_t n_lines, cnrtQueue_t queue);
bool MaxForwardVecLaunch(const void *input, void *output, int64_t H, int64_t n_lines, MluScalarType type,
                         cnrtQueue_t queue);
bool SumForwardVecLaunch(const void *input, void *output, int64_t H, int64_t n_lines, bool is_mean, MluScalarType type,
                         cnrtQueue_t queue);

// -----------------------------------------------------------------------------
// gather
// -----------------------------------------------------------------------------
// 沿 dim 聚合（要求 index 形状在非 dim 维与 input 相同）：H_in/H_out 为该维长度，
// W 为行宽；index 为 int64 且与 output 同布局；负下标归一并 clamp 到 [0, H_in)。
// backward 确定性重放：每条线对 H_in 逐位置累加匹配 grad（tie 相加，与 CPU 一致，无原子）
void GatherForwardLaunch(const void *input, const void *index, void *output, int64_t H_in, int64_t H_out, int64_t W,
                         int64_t num_elements, MluScalarType type, cnrtQueue_t queue);
void GatherBackwardLaunch(const void *index, const void *grad_output, void *grad_input, int64_t H_in, int64_t H_out,
                          int64_t W, int64_t n_lines, MluScalarType type, cnrtQueue_t queue);

// -----------------------------------------------------------------------------
// outer
// -----------------------------------------------------------------------------
// 外积：output[m, n] = input[m] * other[n]，input [M]、other [N]，output 与输入同为 type 类型。
void OuterForwardLaunch(const void *input, const void *other, void *output, int64_t M, int64_t N, MluScalarType type,
                        cnrtQueue_t queue);
// 反向：grad_input[m] = sum_n grad[m, n] * other[n]，grad_other[n] = sum_m grad[m, n] * input[m]；
// input / other / grad 同为 type 类型，grad_input / grad_other 为 FP32 缓冲区。
void OuterBackwardLaunch(const void *input, const void *other, const void *grad, void *grad_input, void *grad_other,
                         int64_t M, int64_t N, MluScalarType type, cnrtQueue_t queue);

// -----------------------------------------------------------------------------
// vocab parallel cross entropy（TP 专用 loss）
// -----------------------------------------------------------------------------
// dloss 为标量（Dims 为空）或 [rows]；masked_target 为 int64（<0 表示无目标）；
// target_mask/valid_mask_local 为与 softmax 同 dtype 的 0/1 掩码
void VocabParallelCEBackwardLaunch(const void *softmax_local, const void *dloss_buf, const void *target_mask_row,
                                   const void *masked_target, const void *valid_mask_local, void *grad_input,
                                   int64_t rows, int64_t V_local, int dloss_is_scalar, float one_minus_label_smoothing,
                                   float smoothing_term, MluScalarType type, cnrtQueue_t queue);

} // namespace infini_train::kernels::mlu

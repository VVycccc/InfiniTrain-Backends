# MLU backend (Cambricon)

`backends/mlu` registers a `PrivateUse1` backend named `mlu` for Cambricon MLU devices. It runs
single-card training and, with CNCL, the multi-card layouts of the framework: DP, TP, SP, PP,
ZeRO, recomputation and LoRA. The provider registers the GPT-2, Llama 3, Mixtral and Qwen 3
examples.

## Architecture in one paragraph

InfiniTrain exposes third-party devices through the `PrivateUse1` mechanism: no new
`DeviceType` enum and no InfiniTrain source file changes. This provider registers the backend
from `src/backend.cc` (`infini_train::backends::mlu::RegisterBackend`):

- `src/runtime/` - device guard, stream (CNRT queue), event (notifier), dispatch helpers;
- `src/core/ccl/` - the CNCL implementation of the framework's `CclImpl`, compiled only when CNCL is used;
- `src/kernels/*.mlu` - pure BANG C device code, compiled by `cncc`; the `*_vec.mlu` files hold the
  vectorized kernels, and `MLU_EW_FAST=0` switches back to the scalar ones;
- `src/kernels/*.cc` - host-side integration (dispatch + `REGISTER_KERNEL`), compiled by the host compiler;
- `src/kernels/mlu_kernel_api.h` - the launcher interface between the two;
- `include/infini_train_mlu/backend.h` - the only public header: the registration entry point
  used by examples and tools;
- `third_party/bang_host/` - two MIT-licensed Cambricon headers (`bang_fp16.h`, `bang_bf16.h`)
  vendored for host compilation; see the README there for why and for the single local
  modification.

## Requirements

| Item | Version used during development |
|---|---|
| Device | MLU590 (tested on MLU590-M9 and MLU590-M9D) |
| Driver | v6.5.52 |
| CNRT | 7.7.3 |
| cncc | 5.7.6 (clang 11.1 based) |
| Host compiler | GCC 13 (the framework needs C++20; GCC 11 lacks `<format>`) |
| CMake / Ninja | CMake >= 3.28, Ninja |
| InfiniTrain | v0.7.0 (`c90338c`) |

Two libraries are optional; both are looked up under `NEUWARE_HOME` when the project is configured.

| Library | CMake option | With it | Without it |
|---|---|---|---|
| CNNL | `INFINITRAIN_MLU_WITH_CNNL` (default `ON`) | Linear and Matmul run on the device through CNNL | host GEMM |
| CNCL | `INFINITRAIN_MLU_WITH_CNCL` (default `ON`) | multi-card training through the framework's `ProcessGroup` / DDP | single-card runtime; the collective sources are not compiled |

A library that is not installed, or switched off explicitly, only prints a configure warning.
`MLU_CNNL_GEMM=0` moves the GEMMs back to the host at run time, as do shapes and dtypes that CNNL
does not take. Gather uses a device kernel when the index has the input's size outside the gathered
axis and the release CPU kernel otherwise; Scatter uses the release CPU kernel. The multi-card
results below were recorded with CNCL 1.30.8 and CNNL 2.2.14.

## Build and test

```bash
git submodule update --init --recursive
cmake -S . -B build-mlu -G Ninja -DINFINITRAIN_BACKEND=mlu -DUSE_CUDA=OFF \
  -DBUILD_TEST=ON -DCMAKE_POLICY_VERSION_MINIMUM=3.5
cmake --build build-mlu -j8
ctest --test-dir build-mlu -L '^mlu$' -j1 --output-on-failure
```

`-L '^mlu$'` runs three kinds of tests, all on device 0 (`MLU_VISIBLE_DEVICES` picks the card):

- the nine shared PrivateUse1 suites (`test_*_mlu`);
- six device programs (`test_mlu_vec_*`) that compare each vector kernel with its scalar version bit for bit;
- `test_mlu_axis_kernels` and `test_mlu_axis_kernels_scalar`, which run the reduction, masked-fill,
  concat, gather and outer entry points against values computed on the CPU, once with the vector
  kernels and once with `MLU_EW_FAST=0`.

On MLU590-M9D all 17 entries pass, in the default launch mode and with `MLU_DEBUG_SYNC=1`. This backend has no
resettable pool peak; the framework displays zero for unavailable peak memory statistics.

## Single-card model checks

From the repository root, copy `backends/mlu/scripts/single_card.json` outside the checkout and replace the model-specific input and weight paths. Run the pinned framework script (requires `jq`) for one or more model tags. The runner cleans the configured `BUILD_DIR`; use a dedicated build directory. The default build command assumes it is two levels below the repository root. Configure and run the shared tests separately as shown above.

```bash
bash third_party/InfiniTrain/scripts/run_models_and_profile.bash \
  --test-config /path/to/single_card.json --only-run gpt2
```

Tags: `gpt2`, `llama3`, `mixtral`, `qwen3`. Each model needs its own compatible tokenizer data and checkpoint. Compilation and small architecture tests do not establish full checkpoint training support. Embedding indices must lie in `[0, vocabulary_size)`; out-of-range handling is not covered by this provider's training results.

## Multi-card validation

The multi-card entry is the upstream runner with its own `scripts/test_config.json`
(`bash third_party/InfiniTrain/scripts/run_models_and_profile.bash --only-run <tag>`). The GPT-2 cases need the
checkpoint in the grouped layout written by `tools/export_gpt2_llmc_grouped.py`.

On 8 x MLU590-M9D all 86 GPT-2 cases pass at the official batch sizes (10 / 40 / 80) and iteration counts, 45 in
FP32 and 41 in BF16, on one binary and in the script's default launch mode (`MLU_DEBUG_SYNC` is not set): basic 16,
zero 14, 8_proc 10, lr_scheduler 10, recompute 14, lora 16 and checkpoint 6. The whole set takes 1 h 49 min of wall
time, 43 min of it training (the step times multiplied by the iteration counts, summed over the cases). Every step
loss is identical to the earlier runs made with `MLU_DEBUG_SYNC=1`.

In FP32 the layouts at the official total batch of 5120 tokens agree to 1e-6 over the ten steps: DP8 prints
5.219545 ... 4.800731 and the TP layouts 5.219546 ... 4.800732. In BF16 the multi-card layouts differ slightly
more, by less than 0.005 at step 10 (DP8 4.751565, ZeRO DP8 4.753028, TP4 4.752314, PP8 4.755935). Per step, a
single card takes 0.6 s at batch 4 and 8.4 s at batch 80, DP8 1.2 s at batch 10 per card, TP4 3.7 s at batch 40 and
PP8 2.2 s at batch 10.

A quick check of one multi-card path is the smoke script, which runs one step of DataParallel on N cards:

```bash
BUILD_DIR=build-mlu GPT2_LLMC_FILE=<grouped checkpoint> GPT2_INPUT_BIN=<tokens .bin> \
  bash backends/mlu/tools/run_dp_smoke.sh 8 5120
```

The first-step loss must not change with the card count (the official DP8 case prints 5.219545); a loss that grows
with it means the average in the collective is broken.

## v0.7.0 single-card results

After adding shape and label checks, GPT-2 124M completed one step at batch 1 and sequence length 8 in FP32 (loss 8.488958) and BF16 (loss 8.395541). The longer GPT-2 and synthetic model runs below were recorded before these additional checks.

On MLU590-M9, all nine MLU-labelled CTest suites passed. Both CNNL-enabled and CNNL-disabled builds passed checks for padded LayerNorm parameter gradients, negative-axis transpose, mixed BF16/FP32 equality, BF16 linear on a non-GPT-2 shape, signed 64-bit index casts, and the v0.7.0 Gather index convention.

| Training check | Inputs | Observed result |
| --- | --- | --- |
| GPT-2 124M, FP32 | Historical checkpoint and token data; batch 1, sequence 8 | One step; loss 8.488958 |
| GPT-2 124M, BF16 | Same assets; batch 4, sequence 64, total batch 256, two iterations | Loss 5.331841, 5.033720; both steps completed |
| Llama 3 and Qwen 3, FP32 | One-layer synthetic checkpoints and token data; batch 1, sequence 8 | One step each; absolute loss differences from CPU below 0.000003 |
| Mixtral, FP32 | Generated weights matching the release's 32-layer TinyMixtral configuration; one sequence of 8 tokens | One step; loss 11.733735 |

The FP32 model checks used the upstream model runner. The three synthetic cases exercise training and are not evaluations of pretrained checkpoints. For the two-step GPT-2 check use `--dtype bfloat16 --batch_size 4 --sequence_length 64 --total_batch_size 256 --num_iteration 2 --overfit_single_batch true --val_loss_every 0 --sample_every 0`.

On MLU590-M9, synchronized BF16 embedding backward for 256 tokens (106 unique), a vocabulary of 50,257 and width 768 took 58.23 s with one task and 1.47 s with row-parallel execution (median after warm-up, including output allocation and zeroing). All 38,597,376 gradient values matched the reference bit for bit. The GPT-2 BF16 single-step check at batch 1, sequence 8 used FP32 for both embedding gradients, so this operator result does not establish a GPT-2 training speedup.

## Previous single-card results

| Run on MLU590-M9 | Result |
| --- | --- |
| GPT-2 FP32, historical single-card run | 10/10 steps, exit 0 ([evidence](https://github.com/Nebulixeay/InfiniTrain-Backends/tree/4988ae053992b46f8d128c45c7f0299293b7147b/backends/mlu/docs/experiments/single-card/2026-11-05-fp32-10-steps)) |
| GPT-2 BF16, previous optimized revision (November 24) | 10/10 steps; 201.69 s/step. Maximum relative loss difference from the November 17 MLU baseline: 0.526%. |

Both ten-step results predate this v0.7.0 adaptation; they are not accuracy measurements for a new revision.

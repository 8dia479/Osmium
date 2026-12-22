# Osmium benchmarks and measurement status

All numbers below are measurements from the described CPU sandbox, unless explicitly labeled an estimate. No RTX 3060 or other GPU measurements are available in this environment.

## Current environment

- Host reported: x86_64 Intel Xeon Processor @ 2.60 GHz, 2 vCPUs, 3.8 GiB RAM.
- Compiler: g++ 12.2, C++17, `-O2 -Wall -Wextra -pedantic`.
- `nvidia-smi`, `nvcc`, NVIDIA device nodes, Vulkan tools, `/dev/dri`: absent.
- CUDA backend: not implemented; tensor storage and operators are CPU-only. Vulkan source remains a nonfunctional skeleton.

Run `bash scripts/gpu_probe.sh` on the future target PC to inventory the GPU/toolchain. The probe does not itself verify Osmium CUDA support. Optional CUDA source/build/test paths are documented in `CUDA_BACKEND.md`; they have not been compiled here.

## Current GLR architecture sizing (formula only)

Command: `./benchmarks/estimate_glr_model.py`.

For the illustrative configuration vocab=32,000, dim=1,536, hidden=6,144, layers=22, the exact current GLR tensor-shape formula yields **980,783,616 parameters**. F32 weights alone are 3.923 GB decimal; a basic FP32 Adam weight+gradient+two-moment estimate is 15.693 GB before activations. The script does not instantiate or train this model. This GLR architecture is the repository's recurrent reference model. A small CPU TransformerLite reference now exists, but neither it nor the GLR estimate is evidence of a validated 1B training path.

## TransformerLite parameter and memory lower-bound sizing (formula only)

Run `python3 benchmarks/estimate_transformer_memory.py` (no tensors are allocated). The default illustrative configuration—vocab 32,000, dim 2,048, hidden 8,192, 13 layers, 16 heads, context 2,048—counts **1,007,736,832 parameters** using the current TransformerLite tensor shapes, including separate embedding/head and learned position table. It estimates 16.124 GB for F32 weights+gradients+two F32 Adam moments; 2.047 GB for blockwise INT8 moment arrays/scales; and 10.109 GB for F32 weights+gradients plus that experimental 8-bit state. The attention probabilities retained by the eager backward graph occupy 3.250 GiB by formula at this configuration; block-level recomputation reduces that particular component to one layer's 0.250 GiB, but leaves block-boundary activations and all other tensors. With recomputation, F32 weights+gradients plus AdamW8bit state and one layer's attention probabilities total about 9.665 GiB before these other activations/workspaces. This suggests a possible but tight lower-bound budget, not a fit guarantee; the implementation has no GPU execution, allocator/workspace study, or VRAM measurement. The estimator makes no training or quality claim.

Command: `./benchmarks/estimate_training.py` (Python 3 standard library only). Defaults: 1,000,000,000 parameters, 20,000,000,000 tokens, six hours.

- Required average token rate: **925,926 tokens/s**.
- Dense training arithmetic lower-bound assumption: approximately `6 * parameter_count * token_count` FLOPs; result **1.2e20 FLOPs**.
- Required sustained compute under that assumption: **5.56e15 FLOP/s**.
- FP32 weights + FP32 gradients + two FP32 Adam moments: **16 GB decimal**, before activations/workspaces.
- BF16 weights + BF16 gradients + FP32 Adam moments: **12 GB decimal**, before activations/workspaces.

These are transparent order-of-magnitude arithmetic estimates, not measured hardware performance, and exclude attention overhead, data movement, optimizer math, framework inefficiency, checkpointing, communication, and activation memory. The 6-hour RTX 3060 goal remains **unverified and not demonstrated**; the optimizer-state lower bounds alone illustrate the need for a designed memory strategy on a 12 GB card.

## CPU architecture comparison including TransformerLite (synthetic/local corpus)

Reproduce with `make -j2 build/bin/bench_arch && ./build/bin/bench_arch`. The benchmark now includes a simple single-sequence decoder-only TransformerLite with learned absolute position embeddings, causal multi-head attention, RMSNorm, and SwiGLU, alongside GLR/RWKV-lite/RetNet-lite/Mamba-lite. It is F32 CPU reference code, not fused or GPU integrated. It trains for 120 steps on 14,080 tokens from a repeated local phrase and validates on the contiguous 3,520-token tail; the split is not an independent corpus or quality benchmark.

Latest sandbox run with vocab=32, dim=64, hidden=128, layers=2, sequence length=16: TransformerLite 87,360 params, 420.928 ms training (4,561 tokens/s), inference 1.067 ms/sequence, peak tracked tensor bytes 1,040,908, train CE 0.08432, validation CE 0.05236. Same-run GLR: 94,656 params, 495.207 ms, 3,877 tok/s, validation CE 0.03641; RWKV-lite: 78,272 params, 427.432 ms, 4,492 tok/s, validation CE 0.13870; RetNet-lite: 78,272 params, 411.336 ms, 4,668 tok/s, validation CE 0.04160; Mamba-lite: 78,272 params, 411.411 ms, 4,667 tok/s, validation CE 0.03361. Parameter counts differ by block structure. These are smoke metrics on the same tiny repetitive corpus, not a quality/ranking claim; no large-scale Transformer, held-out text, CUDA, or target-scale evidence. Peak-memory numbers use `MemoryManager`-tracked Tensor storage (including attention probability tensors), but exclude remaining STL temporaries and allocator overhead.

The TransformerLite context sweep (dim=64, hidden=128, two layers) measured per-step time 2.419/3.387/6.482/13.070 ms and peak tracked tensor bytes 863,756/1,040,908/1,407,500/2,189,836 at sequence lengths 8/16/32/64. The model includes learned position embeddings sized to the configured max sequence length. Results are small CPU measurements; the source implementation stores attention probabilities and uses scalar loops, so do not extrapolate to long contexts.

The same benchmark compares six training steps with block checkpointing off/on at vocab=256, dim=64, hidden=128, 3 layers, seq=64. Latest rerun mean step time was 23.734/29.714 ms and tracked peak tensor storage was 3,509,772/2,264,588 B, a 35.5% reduction in this small CPU case with 25.2% higher step time in this run. Final loss was 3.52469 in both modes; timing noise is substantial. This is a tracked-tensor measurement, not GPU VRAM or full process RSS; tests verify gradient parity, but memory scaling and production utility remain unvalidated.

## Existing CPU training smoke (small, not 1B)

See `AUTONOMOUS_PROGRESS.md` Mission 4 section for the exact small character model run: file-backed 19,550-byte synthetic/local corpus, 3,840 training tokens, 120 steps, final train loss 0.62347, validation loss 0.83174, about 2,662 tokens/s, peak process RSS about 6.9 MiB. This is a pipeline smoke test only, not a scaling or quality result.

## Quantization

`make -j2 build/bin/bench_quant && ./build/bin/bench_quant` compares CPU FP32 matmul with current INT8/INT4 reference paths over several synthetic sizes. INT4 weights are packed for storage but nibbles are unpacked for arithmetic; no specialized kernel/acceleration claim. Detailed metrics are recorded in `AUTONOMOUS_PROGRESS.md`.

## Obsidian prototype

`make -j2 build/bin/bench_obsidian && ./build/bin/bench_obsidian`. Synthetic Gaussian data only. Results and limitations are in `OBSIDIAN.md`; current compact serialized adaptive prototype is slower and larger than existing INT4 in the measured case.

## Quantized linear CPU reference (measured, synthetic weights)

Reproduce with `make -j2 build/bin/bench_quant && ./build/bin/bench_quant`. The benchmark compares current F32 matmul with dynamic-activation INT8 per-tensor/per-output-channel and INT4 `QuantizedLinear`. Integer products accumulate in int32; INT4 weights are actually nibble-packed in the weight object but decoded inside the scalar CPU loop. Outputs are dequantized F32. No SIMD-specific or hardware quantized kernel is used. Reported weight bytes include scales (and optional bias, absent in this benchmark), not activation/output memory.

Representative results from one sandbox run (2 vCPU, g++ `-O2`, timings are noisy):

| Case | F32 ms | INT8 per-tensor ms / bytes / output MSE | INT8 per-channel ms / bytes / output MSE | INT4 ms / bytes / output MSE |
|---|---:|---:|---:|---:|
| 512x512x512 | 78.955 / 1,048,576 B | 95.299 / 262,148 B / 0.007613 | 94.171 / 264,192 B / 0.005798 | 190.653 / 131,076 B / 1.195 |
| 1x1024x1024 | 0.696 / 4,194,304 B | 1.049 / 1,048,580 B / 0.01313 | 1.039 / 1,052,672 B / 0.008933 | 1.443 / 524,292 B / 2.728 |

In this final recorded rerun, both INT8 paths were slower than F32 (about 1.2x at 512-square and 1.5x for the single-row case); earlier runs varied, illustrating timing noise. INT4 is about 2.4x slower at 512-square and about 2.1x slower for the 1x1024 vector case. INT4 achieves smaller weight payload but materially higher output error in these tests. These are synthetic random matrices, not trained-model accuracy or end-to-end inference measurements. Earlier `QuantizedLinear` stored INT4 weights expanded internally; this pass corrected it to retain packed nibbles and to accumulate integer products in int32 before dequantization.

For a layer-wise weight-only report on an initialized GLR reference model, run `make -j2 build/bin/bench_quant_glr && ./build/bin/bench_quant_glr`. One run on the deterministic 123,328-parameter config (vocab 256, dim 64, hidden 128, 2 layers) measured FP32 493,312 B, per-tensor INT8 123,528 B (aggregate parameter MSE 7.88e-7), per-channel INT8 137,192 B (3.70e-7), and packed INT4 61,864 B (2.58e-4). The report prints each tensor separately. These are untrained initialized weights; this does not measure model output distortion, loss, perplexity, generation quality, or trained-model accuracy. See `AUTONOMOUS_PROGRESS.md` for implementation/test record.

## Trained toy-model quantization output check (not language quality)

Reproduce with `make -j2 build/bin/bench_quant_trained && ./build/bin/bench_quant_trained`. It trains a TinyMLP on four XOR examples for 400 CPU AdamW steps, then compares logits using quantized linear layers (F32 biases, dynamic per-tensor INT8 activations, F32 outputs). The same four examples are used for the reported `correct/4`; this is a smoke test, not a held-out evaluation.

Recorded run: FP32 168 weight+bias bytes, 4/4 correct; INT8 per-tensor 80 B, logits MSE 5.10e-4, max error 0.0520, 4/4; INT8 per-output-channel 112 B, MSE 1.54e-4, max error 0.0220, 4/4; packed INT4 64 B, MSE 0.286, max error 0.932, 4/4. This suggests severe INT4 logit distortion despite preserving this tiny task's decisions. It is not evidence for a dense LM's perplexity/generation quality. Quantized compute is inference-only and scalar CPU; no speed measurement or GPU acceleration is claimed.

## Trained tiny-GLR output-head quantization check (CPU only)

Run `make -j2 build/bin/bench_quant_glr_output && ./build/bin/bench_quant_glr_output`. It trains a small character GLR for 120 steps on the first 80% of a deterministic repeated local corpus, then quantizes only the final `lm_head` while leaving embedding, recurrent blocks, normalization and activations F32. It reports output-logit MSE/max error, cross-entropy/perplexity and next-token top-1 on a contiguous 960-token tail. This is a very small single split, not a benchmark-quality corpus or a claim about full-model quantization.

Recorded run: FP32 head 2,432 B, CE 0.354183, PPL 1.425015, 873/960 correct; INT8 per-tensor head 612 B, logits MSE 2.58e-4, CE 0.354206, PPL 1.425049, 873/960; INT8 per-output-channel head 684 B, MSE 1.97e-4, CE 0.353934, PPL 1.424660, 873/960; INT4 head 308 B, MSE 0.04796, CE 0.366311, PPL 1.442404, 873/960. All upstream model components stay F32, so these are projection-only effects and not whole-model compression results. No speed or GPU claim.

## Experimental 8-bit AdamW moment-state storage (CPU reference)

`AdamW8bitOptimizer` keeps model parameters and gradients in F32 and performs scalar CPU AdamW arithmetic in F32, but stores first/second moments as blockwise signed/unsigned 8-bit arrays with one F32 scale per block. For 1,024 parameters and block size 128, the test-observed state payload is 2,112 B versus 8,192 B for two dense FP32 moments (74.2% smaller, excluding allocator/object overhead). This is a storage prototype, not an optimizer speed result or a drop-in numerical-equivalence claim. It is not fused, CUDA-backed, or integrated with mixed precision. Checkpoint serialization and split-run restore are covered by `adamw8bit_quantized_state_and_resume`; quantization is lossy across updates. A deterministic CPU smoke test trains identically seeded 2-8-2 TinyMLPs on the same four XOR examples for 400 updates: F32 AdamW CE 0.000958575, AdamW8bit CE 0.000953235, and maximum final parameter absolute difference 0.558896. Training and evaluation examples are identical. The similar toy CE despite materially different parameter values is not evidence of optimizer equivalence, held-out generalization, or large-model training quality. The approximately 1B-parameter scale arithmetic is about 2.03 GB of moment arrays+scales rather than 8 GB of FP32 moments at block size 256, before parameters, gradients, activations, allocator overhead, and all other runtime state; this is an estimate, not a GPU memory measurement.

Run `make -j2 build/bin/bench_adamw8bit && ./build/bin/bench_adamw8bit` for an optimizer-only CPU timing. It uses 262,144 F32 parameters, a fixed gradient, 20 updates per repetition, five repetitions, with gradient copying and zeroing included in the timed update loop (no model forward/backward). Latest sandbox run measured median totals of 32.290 ms for standard AdamW and 68.720 ms for AdamW8bit, so the prototype took about 2.13x longer while reducing moment payload from 2,097,152 B to 532,480 B (74.61%). This is only a small CPU scalar reference measurement; it is not training throughput or a GPU performance estimate.

## Software binary16/bfloat16 conversion probe (not mixed-precision training)

Run `make -j2 build/bin/bench_low_precision && ./build/bin/bench_low_precision`. This converts 1,048,576 seeded Gaussian F32 values to a packed 16-bit host representation and back; it reports median software encode/decode times over five timed repetitions and round-trip error.

Recorded run: source 4,194,304 B; both formats 2,097,152 B. Binary16 encode/decode medians 12.382/3.836 ms, MSE 6.835e-9, max error 4.883e-4. Bfloat16 6.200/0.979 ms, MSE 4.372e-7, max error 3.906e-3. This only validates bit conversion and compact host storage. `save_safetensors_low_precision()` now writes standard F16/BF16 safetensors payloads, while both regular and mmap readers convert them into F32 Tensor storage. Osmium `Tensor` still stores `std::vector<float>`; computation remains F32. This is not FP16/BF16 Tensor execution, loss scaling, GPU acceleration, or training throughput.

## Optional CUDA operation benchmark / monitoring (not run here)

On a CUDA toolkit + GPU host: `make cuda-probe`, `make cuda-test`, `make cuda-bench`; use `bash scripts/gpu_monitor.sh 1 20` concurrently for utilization/VRAM samples. CUDA benchmark is a naive F32 kernel and explicitly reports no Tensor Core use. The sources are not CUDA-compiled or GPU-validated in this sandbox. An estimate based on measured sustained FLOP/s is available via `./benchmarks/estimate_gpu_training.py --params ... --tokens ... --sustained-tflops ...`; it is an idealized compute estimate, not a training measurement.

## Future RTX 3060 validation checklist

Before reporting a GPU result, capture: GPU model/VRAM/driver, CUDA toolkit/compiler, code commit, model/config/parameter count, tokenizer, exact corpus + token count + split, precision, optimizer, sequence/batch/accumulation, wall time, tokens/s, peak VRAM/RAM, validation loss/perplexity, and checkpoint-resume verification. Run `scripts/gpu_probe.sh` first. No GPU measurement in this document substitutes for that test.

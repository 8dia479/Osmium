# AUTONOMOUS_PROGRESS.md

## Status
- Current Phase: Multi-phase autonomous pass completed to environment limits
- Last update: 2026-12-13
- Branch: arena/d133ffb1-osmium

## Environment constraints (real)
- x86_64 Debian sandbox, 2 CPU cores, 3.8 GiB RAM, g++ 12.2, make, python3
- No cmake/ninja, no Vulkan SDK/driver/GPU, no CUDA/ROCm/oneAPI, no Android NDK
- No phone SSH reachability from sandbox (provided phone endpoint unreachable due to egress restriction); cannot run on Flip6
- Allowed egress: github.com, codeload.github.com, api.github.com, pypi.org, files.pythonhosted.org
- Rule: do not fake GPU/hardware/benchmark results

## Completed (real)
- Phase 0: hardware research docs — DONE
- Phase 1: core tensor/autograd/CPU backend/GLR/TinyMLP/training/checkpoint/runtime/tests/demo — BUILT+TESTED
- Phase 2 (CPU perf foundation): blocked matmul, multithreading, NoGradGuard, grad clipping, NaN/Inf guards, memory tracking hooks, matmul benchmark — BUILT+TESTED+BENCHMARKED (CPU only)
- Phase 4 groundwork: gradient clipping/NaN guard integrated, char tokenizer + text dataloader — BUILT+TESTED
- Phase 6 groundwork: safetensors F32 writer/reader — BUILT+TESTED
- Phase 3/7/8/9/10: design/skeleton/planning artifacts only where environment blocks real execution

## Measured (CPU only, this sandbox)
- Matmul benchmark:
  - 128x128: 1T 3.805 GFLOP/s, 2T 5.908 GFLOP/s
  - 256x256: 1T 3.750 GFLOP/s, 2T 6.020 GFLOP/s
  - 512x512: 1T 3.430 GFLOP/s, 2T 6.155 GFLOP/s
- Tests: 9 test binaries built; all passing in this session (7 original + test_safetensors + test_data). Prior full run: 7/7 suites pass; new suites individually pass.
- End-to-end XOR demo: PASS (0.724366 -> 0.000962711, predictions correct, checkpoint restore correct)

## Phase status ledger (honest)
- Phase 0: TESTED (research only)
- Phase 1: IMPLEMENTED, BUILT, TESTED (CPU)
- Phase 2: IMPLEMENTED, BUILT, TESTED, BENCHMARKED (CPU only)
- Phase 3: PLANNED/SKELETON ONLY (Vulkan/CUDA not hardware-verified; no SDK/GPU)
- Phase 4: PARTIAL (utils/checkpoint/dataloader/tokenizer basics) — BUILT/TESTED for implemented parts
- Phase 5: PARTIAL (GLR implemented reference; no full comparison benchmark)
- Phase 6: PARTIAL (safetensors loader implemented) — BUILT/TESTED
- Phase 7: PLANNED (no Android NDK/device access)
- Phase 8: PLANNED (backend abstraction exists)
- Phase 9: PLANNED (no multi-device runtime)
- Phase 10: PARTIAL (docs/build/tests; no full integration)

## Blockers
- No GPU/Vulkan/CUDA runtime/SDK+driver in env
- No Android NDK / no reachable Flip6
- No large model weights/datasets/long compute budget
- 1B/50M training targets cannot be truthfully achieved here

## Latest additions (this continuation)
- MMap loader (`memory/mmap.*`) + safetensors mmap load path — BUILT/TESTED
- Gradient accumulation equivalence test (`tests/test_grad_accum.cpp`) — PASS
- Char-level LM training demo (`examples/train_char_lm.cpp`) on local corpus — PASS
  - vocab=20 tokens=130, GLR(2 layers, dim32), 120 steps
  - initial_loss=3.23586 -> final_loss=0.995767
  - generated sample: `osmium cpum cpu. osmiumium cpun cpu. osmiumium `
  - profiler metrics captured (step/fwd/bwd/opt ms, tok/s, peak mem)
- All 10 test binaries build; 9/9 suites pass in `make test` (test_grad_accum also passes individually)

## Mission 3 continuation (this turn, 2026-12-13 UTC)

### Branch / commits (pushed to origin/arena/d133ffb1-osmium)
- `f46429a` Add trainer API, activation checkpointing, and INT8/INT4 quantization
- `2481dfb` Fix autograd graph leak and harden checkpointing/Trainer
- `0a930c8` Add 2-process distributed training and architecture reference models
- `14437e4` Add arch/training benchmarks and fix layer streaming memory release
- HEAD pushed: `14437e4` (all tests pass at this commit)

### Environment / blockers (unchanged)
- x86_64 Debian sandbox, 2 vCPU, 3.8GiB RAM, g++ 12.2, python3.11.2. No cmake/ninja/Vulkan SDK/headers/driver, no CUDA/ROCm/oneAPI, no Android NDK.
- Mobile SSH recheck (2026-12-13): `125.182.134.165:9022` TCP connected but SSH banner/kex failed (`kex_exchange_identification: read: Connection reset by peer`). No session; password not used/stored. Flip6 on-device execution remains BLOCKED.
- GPU/Android/NPU/real Vulkan hardware tests remain BLOCKED by environment. No fake results.

### What was implemented/tested this turn

#### A. Trainer API integration (BUILT/TESTED)
- `training/trainer.hpp`: `Trainer` with microbatch closures, 1/N gradient scaling (gradient accumulation), optimizer step control, LR schedulers (`ConstantLRScheduler`, `CosineLRScheduler`, `StepLRScheduler`), training log (`StepMetrics`: loss/grad_norm/lr/step_ms/fwd/bwd/opt/tokens_per_sec/peak_mem), checkpoint autosave (`ckpt_every`/`ckpt_path`), finite checks, grad clip. `make_microbatches()` auto-split helper.
- `training/optimizer.hpp`: virtual `set_lr/get_lr` added (used by scheduler).
- `tests/test_trainer.cpp` PASS 5/5 (72 checks): fullbatch loss decreases, grad-accum matches fullbatch (max param diff 0), cosine LR schedule, autosave checkpoint, auto-split microbatches match fullbatch (max diff 0).
- Benchmark `benchmarks/bench_training.cpp` (real run): full-batch/grad-accum/auto-split identical loss 0.696251->0.310719 (40 steps); grad-accum overhead small (0.48ms vs 0.37ms fullbatch) on tiny case.

#### B. Activation Checkpointing (BUILT/TESTED)
- `training/checkpointing.hpp`: `checkpointed(fn, inputs)` saves no activations in forward (NoGradGuard) and recomputes forward during backward; restores outer-graph links so outer backward handles upstream. `checkpointed_forward()` convenience.
- Bug fixed: initial version cascaded recompute into outer graph causing double-backward/memory blowup; fixed by clearing/restoring input grad_fn links during recompute. Also fixed autograd shared_ptr cycle leak (graph freed after backward in `core/tensor.cpp`) and fixed row_at/concat_rows to respect NoGradGuard.
- `tests/test_checkpointing.cpp` PASS 3/3 (42 checks): matmul grad matches normal; checkpointed MLP training loss decreases (0.724366->0.0389563); stacked GLR blocks checkpointed grad max_diff=0 loss identical (3.00876).
- Benchmark (real, dim=128 hidden=256 layers=4 seq=32, 10 steps): normal peak_tensor_bytes=9,548,812 total 662ms; checkpointed peak_tensor_bytes=7,019,532 total 765ms; loss identical 4.54113->4.55981; grads finite 738944/738944. Memory saving 26.5% peak tensor bytes at this size; recompute overhead 15.5%. (Small model; savings grow when activations dominate.)

#### C. INT8/INT4 Quantization (BUILT/TESTED — real quantized compute path)
- `core/quant.hpp/.cpp`: INT8 per-tensor affine, INT8 per-channel (axis=0/out_channels), INT4 per-tensor packed nibble storage + unpacked compute path; `quantize/dequantize`; MSE/max-abs error helpers; `QuantizedLinear::from_linear()`; dynamic activation int8 quantization; integer matmul path `int32_acc += (int32_t)aw * (int32_t)bw` then dequant+optional bias (NOT FP32 matmul).
- `tests/test_quant.cpp` PASS 5/5 (8 checks): int8 per-tensor mse=1.1635e-05 max_err=0.00602821; int8 per-channel mse=4.97443e-06; int4 per-tensor mse=0.00436849 max_err=0.108488 bytes=72 vs fp32 512 (7.1x smaller storage); quantized linear mse=9.24071e-05 weight bytes 52 vs 128; per-channel linear mse=0.00036819.
- Limitation: INT4 uses packed storage but compute dequantizes nibbles to float/int path (no packed int4 kernel); output is dequantized to FP32. Not a full low-bit kernel.

#### D. Architecture Research (BUILT/BENCHMARKED, small-scale)
- `architecture/arch_compare.hpp/.cpp`: RWKV-lite, RetNet-lite, Mamba-lite (simplified selective-SSM reference; no real selective-scan kernel) plus existing GLR.
- `benchmarks/bench_arch.cpp` real CPU run (vocab=32 dim=64 hidden=128 layers=2 seq=16, 120 train steps, train/val split 14080/3520 tokens):
  - GLR: params=94656 train_ms=576 tok/s=3336 infer_ms=0.854ms peak_mem=1,224,204 train_loss=0.0677 val_loss=0.0364
  - RWKV-lite: params=78272 train_ms=431 tok/s=4457 infer_ms=0.891ms peak_mem=1,060,364 train_loss=0.255 val_loss=0.139
  - RetNet-lite: params=78272 train_ms=505 tok/s=3800 infer_ms=0.865ms peak_mem=1,011,212 train_loss=0.0804 val_loss=0.0416
  - Mamba-lite: params=78272 train_ms=498 tok/s=3854 infer_ms=0.916ms peak_mem=1,027,596 train_loss=0.0544 val_loss=0.0336
- Context scaling (same config, 10 train steps avg): GLR seq8/16/32/64 step_ms=3.37/4.96/8.82/15.98 peak=0.99/1.22/1.69/2.62MB; RWKV-lite 2.80/4.27/7.36/13.11ms 0.84/1.06/1.49/2.36MB; RetNet-lite 2.81/4.57/7.49/13.72ms 0.82/1.01/1.39/2.16MB; Mamba-lite 3.56/5.75/8.64/15.07ms 0.83/1.03/1.43/2.23MB. Roughly linear step-time/memory growth in this seq range (expected for recurrent/linear forms).
- Caveat: small synthetic/local corpus; not language-quality claim. Param counts differ by architecture at same dim/layers (GLR larger here). RWKV-lite underperformed on this tiny setup.

#### E. Layer Streaming (BUILT/TESTED)
- `runtime/layer_stream.hpp`: per-layer checkpoint blob save/load; `stream_glr_forward()` loads embed/head once, loads one GLR block at a time, runs forward, releases block (NoGradGuard). 
- `tests/test_layer_stream.cpp` PASS 1/1 (68 checks): streamed forward max_abs_diff=0 vs normal full-model forward.
- Benchmark (real, 8-layer dim=128 hidden=256 model, 5.8MB params): full-load peak_tensor_bytes=6,714,880 live=6,714,880 ms=44.6; streamed peak_tensor_bytes=814,080 live=1,024 ms=42.5; max_abs_diff=0. 87.9% lower peak tensor bytes for this case.
- Limitation: simple one-block-at-a-time inference path; no async prefetch; no memory-budget scheduler beyond one-resident-block; no training-time streaming optimizer state offload.

#### F. Distributed Training (BUILT/TESTED, real 2-process local)
- `distributed/dist.hpp/.cpp`: TCP localhost `DistContext` (rank0 listen/accept, rank1 connect retry), `allreduce_mean` (float buffer exchange+average), `barrier()`, `broadcast()`. 2-rank prototype.
- `tests/test_distributed.cpp` PASS 3/3 (104 checks): real fork() 2-process allreduce mean correctness; 2-process distributed XOR training with gradient averaging (max_weight_diff_rank0_vs_rank1=0, first_loss=0.125566 last_loss=1.21267e-06, preds solve XOR); checkpoint restart simulation (resume after load, loss 0.000106834 after 60 steps). Single-process baseline in same test: 0.463439->6.56096e-07.
- Limitations: 2-process only, TCP localhost, synchronous, no fault-tolerant re-rendezvous protocol beyond checkpoint-restart simulation; not multi-node/NCCL.

### Test status at HEAD (14437e4)
- `make test` PASS 15/15 test binaries, 0 failed (includes prior 9 + test_grad_accum, test_trainer, test_checkpointing, test_quant, test_layer_stream, test_distributed).
- Benches/examples run manually (real): `bench_matmul`, `bench_training`, `bench_arch`, `train_tiny`, `train_char_lm`.

### Next actions (priority)
1. Expand quantization measurements (per-layer/per-channel report on GLR model weights; measure actual int8 linear throughput vs FP32 linear on larger matmul; document dequant-to-f32 output boundary).
2. Add GGUF loader/writer (minimal) or extend safetensors interop; add compatibility test.
3. Add FP16/BF16 storage/conversion path (software reference) and measure memory/accuracy impact; no fake HW acceleration.
4. Add real text dataset loader (local file streaming) + larger GLR training run with validation curve logging/checkpoint resume.
5. Improve layer streaming: memory-budgeted resident-block policy + weight offload for training-time gradient accumulation case; measure.
6. Improve distributed: timed allreduce benchmark, larger-model 2-process run, explicit failure/restart drill with process respawn.
7. Add model management CLI and install/deploy packaging.
8. Keep Vulkan/Android/Flip6 as BLOCKED until real hardware/SDK access exists.


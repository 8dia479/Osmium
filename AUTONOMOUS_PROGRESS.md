# AUTONOMOUS_PROGRESS.md

## Status
- Current Phase: Mission 2 checkpoint v3 and optional low-level CUDA source committed; CUDA integration/validation remain hardware-blocked. Mission 3 CPU quantization, checked resume, and software low-precision conversion coverage improved; CUDA integration/hardware verification and 1B goal remain open.
- Last update: 2026-12-13
- Branch: arena/d133ffb1-osmium
- Current HEAD before Mission 2 changes (pushed): `6049fb66457bbe9d2e9f857b3e8a3b4f22e1ed4c`

## Environment constraints (real)
- x86_64 Debian sandbox, 2 CPU cores, 3.8 GiB RAM, g++ 12.2, make, python3
- No cmake/ninja, no Vulkan SDK/driver/GPU, no CUDA/ROCm/oneAPI, no Android NDK
- Phone endpoint TCP connects from this sandbox but SSH banner/kex is reset by the remote side; cannot run on Flip6 from here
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
- Limitation (original version): INT4 weights were packed for storage but expanded before the linear operation. This was superseded in the 2026-12-13 continuation below: current `QuantizedLinear` keeps packed nibbles and performs scalar integer multiply-accumulate after nibble extraction; it is still not a SIMD or hardware INT4 kernel, and outputs are dequantized to FP32.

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


## Mission 4 continuation (this turn, 2026-12-13 UTC)

### Branch / HEAD
- Branch: `arena/d133ffb1-osmium` (active)
- Verified starting HEAD before Mission 4 work: `be34742`
- Mission 4 commits (pushed): `ab7e84e`, `6ca4345`, `7fa2974` (+ this progress update commit)
- Final pushed HEAD: see `git log --oneline -1` (this file updated in final commit)

### Environment
- x86_64 Debian sandbox, 2 vCPU, 3.8GiB RAM, g++ 12.2, python3.11.2, make, git, gh.
- No cmake/ninja/Vulkan SDK/headers/driver, no CUDA/ROCm/oneAPI, no Android NDK, no aarch64 cross compiler.
- GitHub API reachable from sandbox (`curl https://api.github.com` HTTP 200; `gh auth status` logged in as 8dia479).

### Priority 0 — Phone connectivity (prototype, honestly scoped)
- Did NOT retry direct SSH as primary strategy. One-shot recheck only: TCP to `125.182.134.165:9022` connects; SSH banner/kex still fails with `kex_exchange_identification: read: Connection reset by peer`. No session/password used.
- Added GitHub-based async job transport prototype (`phone_agent/osmium_agent.py`, `phone_agent/publish_job.py`, `phone_agent/README.md`, schema + sample jobs).
  - Transport modes: `file` (local/testable) and `github` issues (HTTPS API poll).
  - Safety: allowlisted tasks only (`connectivity_test`, `build`, `test`, `bench`, `run_example`); rejects unknown tasks/arbitrary shell commands; dry-run default; credentials read from env only (`OSMIUM_GITHUB_TOKEN`/`GITHUB_TOKEN`/`GH_TOKEN`), never printed/stored.
  - Job controls: job_id, local dedup state, lease claim comment/file, lease TTL metadata, heartbeat timestamp in state, timeout on subprocess, retry metadata field, resumable local state (skip succeeded).
- Verification (real):
  - Arena/sandbox GitHub API access: **OK** (`python3 phone_agent/osmium_agent.py --mode dry-run --transport github --repo 8dia479/Osmium --connectivity-test --once` => api_root 200, repo access 200 for 8dia479/Osmium).
  - File dry-run: **OK** (`python3 phone_agent/osmium_agent.py --mode dry-run --transport file --jobs-dir phone_agent/sample_jobs` => 001-connectivity dry_run_ok, 002-build-test dry_run_ok, 099-bad-shell rejected as not allowlisted).
  - Termux GitHub API access: **UNVERIFIED** (not run on device).
  - Actual native AArch64 build/run on Flip6: **UNVERIFIED** (not run on device).
- Blocker/fallback: no direct SSH/remote shell path; GitHub transport is the prototype. Real device proof requires running agent on Termux.

### Priority 1 — Quantization benchmarks (BUILT/BENCHMARKED)
- `benchmarks/bench_quant.cpp` (real run: `./build/bin/bench_quant`).
- Notes: FP32 reference = existing CPU ops::matmul. INT8/INT4 = QuantizedLinear dynamic activation quant + int32 accumulation + dequantized FP32 output. INT4 is **packed for storage** but arithmetic unpacks nibbles (no int4 kernel, no hardware acceleration claimed).
- Measured (this sandbox CPU, reproducible seeds/warmup/iters shown by benchmark):
  - 64x64x64 (w=3,i=20): FP32 0.180ms 2.91 GFLOP/s 16384B; INT8-pt 0.273ms 1.92 GFLOP/s 4100B mse 7.55e-4 maxabs 1.19e-1; INT8-pc 0.332ms 1.58 GFLOP/s 4352B mse 4.50e-4 maxabs 8.61e-2; INT4-pt 0.286ms 1.84 GFLOP/s 4100B mse 1.44e-1 maxabs 1.33.
  - 128x128x128 (w=2,i=10): FP32 1.79ms 2.34 GFLOP/s 65536B; INT8-pt 2.80ms 1.50 GFLOP/s mse 1.75e-3; INT8-pc 1.83ms 2.30 GFLOP/s mse 1.19e-3; INT4-pt 1.95ms 2.15 GFLOP/s mse 3.08e-1.
  - 256x256x256 (w=2,i=8): FP32 10.69ms 3.14 GFLOP/s 262144B; INT8-pt 12.12ms 2.77 GFLOP/s mse 4.23e-3; INT8-pc 12.96ms 2.59 GFLOP/s mse 3.00e-3; INT4-pt 12.00ms 2.80 GFLOP/s mse 6.63e-1 (packed payload 32768B).
  - 512x512x512 (w=1,i=4): FP32 71.32ms 3.76 GFLOP/s 1048576B; INT8-pt 103.17ms 2.60 GFLOP/s mse 7.61e-3; INT8-pc 98.39ms 2.73 GFLOP/s mse 5.80e-3; INT4-pt 104.93ms 2.56 GFLOP/s mse 1.20.
  - 1x1024x1024 vec-mat (w=1,i=4): FP32 1.20ms 1.75 GFLOP/s 4194304B; INT8-pt 0.78ms 2.70 GFLOP/s mse 1.31e-2; INT8-pc 0.77ms 2.71 GFLOP/s mse 8.93e-3; INT4-pt 0.77ms 2.71 GFLOP/s mse 2.73 (packed payload 524288B).
- Interpretation (honest): current scalar INT8 path is slower than optimized FP32 for most square matmuls (overhead/no SIMD); storage reduction is real (INT8 ~4x, INT4 packed payload ~8x); INT4 error is much larger than INT8.

### Priority 2 — GGUF support (BUILT/TESTED, minimal)
- `runtime/gguf.hpp/.cpp`: minimal GGUF v3 F32 reader/writer. Validates magic/version/ndims/dims/offsets/bounds/overflow; supports metadata string/u32/i32/f32/bool (and skips arrays/scalars for basic compat); rejects unsupported tensor types explicitly (F32 only supported).
- `tests/test_gguf.cpp` PASS 6/6 (32 checks): roundtrip+metadata, bad magic, bad version, unsupported tensor type, truncated/out-of-bounds data, shape mismatch on load.

### Priority 3 — Safetensors compatibility hardening (BUILT/TESTED)
- Hardened `runtime/safetensors.cpp` bounds checks (invalid offsets / out-of-bounds in stream loader too).
- Expanded `tests/test_safetensors.cpp` PASS 6/6 (126 checks): roundtrip+mmap, multi-tensor/offsets, truncated header reject, bad offsets out-of-bounds reject, unsupported dtype reject, missing-name leaves tensor unchanged.
- Not claimed: full safetensors spec compatibility / external fixture parity (minimal parser).

### Priority 4 — Real streaming training (BUILT/TESTED/RUN)
- `data/tokenizer.hpp/.cpp`: added `StreamingTextDataLoader` (mmap file-backed, on-the-fly char encode, bounded batch buffers, train/val byte-range split, seek/reset/tell). `test_streaming_loader.cpp` PASS 2/2 (14871 checks) matching in-memory loader and split/seek behavior.
- `examples/train_streaming.cpp`: real local file-backed experiment (deterministic local corpus, no download).
- Real run (`./build/bin/train_streaming`): corpus_bytes=19550 vocab=28 seed=42 train/val split 17595/1955 bytes (549/61 batches, seq=32, batch=1). Train loss 4.13711 -> 0.62347; val loss 3.74149 -> 0.83174 over 120 steps; tokens_seen=3840 elapsed=1.4s tok/s~2662; peak_rss_kb=6932 peak_tensor_bytes=1,306,892; checkpoints saved at 40/80/120; checkpoint resume test loaded step 120 with matching val loss 0.8.
- Resume run (`./build/bin/train_streaming --resume ...`): resumed from step 120, continued to 240; val loss 0.77543 -> 0.46630; final checkpoint load/resume verified. Log written.
- Caveat: tiny local corpus/model; validates streaming pipeline/metrics/checkpoint resume, not language quality.

### Priority 5 — ARM64/Termux build preparation (BUILT/TESTED as scripts)
- Added `scripts/detect_platform.sh`, `scripts/build_termux.sh`, `scripts/build_aarch64_cross.sh`, and phone_agent README notes.
- Real sandbox checks: detect script runs and reports x86_64/non-Termux; Termux build script built project successfully in sandbox (`bash scripts/build_termux.sh all` PASS build). Cross-compile script correctly reports no aarch64 cross compiler found in sandbox (no false claim).
- Not verified: actual Termux package install/build/run on Flip6 (device blocked).

### Tests (real, this turn)
- `make test` PASS **17/17** test binaries, 0 failed.
- New/expanded: `test_gguf` (6/6), `test_streaming_loader` (2/2), `test_safetensors` (6/6 expanded), existing 14 still passing.

### Unresolved blockers / next
- Flip6/Termux real execution still blocked (SSH kex reset; no on-device proof). GitHub job transport is prototype only until run on device.
- No aarch64 cross compiler/NDK in sandbox; cross-build script present but not executed against a real toolchain.
- Quantized INT8/INT4 kernels not SIMD-optimized; INT4 arithmetic is unpacked reference path.
- GGUF/safetensors support is minimal subset (F32-focused), not full spec parity.
- Next: SIMD/int8 kernel experiments, GGUF metadata/tensor-type expansion, larger real corpus run, Android/Termux on-device execution evidence via job agent.

## Mission: Osmium 1B Training / Obsidian (current development pass, 2026-12-13 UTC)

### Branch/starting point and repository integrity
- Active branch: `arena/d133ffb1-osmium`; fetched `origin/arena/d133ffb1-osmium` at `1e8466f` (which contains earlier Mission 4 commits) and confirmed the original working tree matched that remote snapshot exactly.
- Local checkout initially had base HEAD `95881fa` with the populated code present as untracked files. Backed up the workspace to `/tmp/osmium_backup_ws`, compared it recursively against the fetched remote branch, confirmed identical content, then fast-forwarded current branch to remote `1e8466f`; no content was lost or overwritten. No branch switch/reset of user modifications (none existed) or force push.
- CPU environment: x86_64 Intel Xeon @2.60GHz, 2 vCPUs, 3.8GiB RAM, g++12.2; no `nvcc`, `nvidia-smi`, NVIDIA device nodes, Vulkan tools, or `/dev/dri`.

### Existing code survey
- Read and assessed tensor/autograd, CPU F32 ops, backend registry, Vulkan skeleton, optimizer/trainer/checkpoint, tokenizer/streaming loader, GLR, quantization, mmap/memory tracker, safetensors/GGUF, two-process distributed reference, tests and Makefile.
- CUDA device storage/operators/autograd are absent; Vulkan backend reports unavailable. Existing auto-gradient/checkpointing/quantization/streaming components are CPU-only. At survey time the trainer checkpoint saved parameters/meta only (changed later in this pass; see the training-state continuation below). Scheduler state/RNG remain outside checkpoints, and generic data cursor persistence is not yet implemented.

### Implemented this pass
1. **Shape/tensor overflow safety:** `core/shape.hpp` now checked-add/multiply for numel and contiguous strides; empty shapes return zero strides without overflowing. Tests cover overflowing extents and empty tensors with large extents.
2. **Checkpoint hardening:** `training/checkpoint.cpp` rejects unsupported format versions/nonfinite loss, checks file/header/name/dim/count/shape/payload bounds, rejects duplicate parameter names and trailing data, validates all target shapes before mutation, and saves via temporary file + rename. Added truncation/no-partial-mutation and unsupported-version tests. This does not add optimizer/scheduler/data/RNG state.
3. **Obsidian CPU research prototype:** new `core/obsidian.hpp/.cpp` implements signed symmetric groupwise quantization with 2/3/4/6/8-bit packed values, per-group scale, adaptive selection using measured group RMSE vs relative RMS budget, malformed metadata validation, decompression and packed decode-on-the-fly CPU matvec. No GPU kernel, serialization format, codebook/residual path or real-model quality evaluation.
4. **Benchmarks/docs:** added `benchmarks/bench_obsidian.cpp`, `OBSIDIAN.md`, `BENCHMARKS.md`, `benchmarks/estimate_training.py`, `scripts/gpu_probe.sh`, and replaced stale roadmap with measured implementation state in `ROADMAP.md`.
5. **Makefile correctness:** added compiler-generated dependency files (`-MMD -MP`) for objects and executable targets; avoids using stale objects after header changes. A full clean rebuild generated/checks these depfiles.

### Validation and failure analysis
- Baseline before edits: `make -j2 all && make test` PASS 17/17.
- An incremental run immediately after changing the inline shape helper failed one new stride test because the old Makefile did not track header dependencies and reused stale `tensor.o`. Added dependency tracking; clean rebuild reproduced correct code and passed. No tests were removed/relaxed.
- Final after the implementation in this pass: clean `make -j2 all`, `make test` PASS **18/18 test binaries, 0 failed**. `make -j2 benchmarks` and `make -j2 build/bin/train_streaming` also built successfully. `test_obsidian` 5/5 (now 21 checks); `test_checkpoint` 5/5 (new invalid-version and truncation transactional tests).
- Benchmark command: `make -j2 build/bin/bench_obsidian && ./build/bin/bench_obsidian`.
  - CPU/synthetic only, group size 128, candidate widths 2/3/4/6/8, relative RMSE threshold 0.035.
  - 256x256: 6b=64,128 elems, 8b=1,408; packed payload 49,504B; metadata objects 20,480B; in-memory estimate 69,984B vs FP32 262,144B (3.75x total ratio); MSE 2.69073951e-7; max abs 0.0012616; quantized matvec 1.4128ms vs FP32 0.2208ms.
  - 1024x1024: 6b=1,029,888, 8b=18,688; payload 791,104B; metadata 327,680B; total estimate 1,118,784B vs FP32 4,194,304B (3.75x); MSE 2.71881362e-7; max abs 0.0013819; packed matvec 15.8931ms vs FP32 2.9670ms.
  - Existing symmetric packed INT4 comparison on these same synthetic weights: 256x256 MSE 1.09399407e-5 / 32,776B; 1024x1024 MSE 1.74358411e-5 / 524,296B. Obsidian prototype trades more storage and much slower CPU matvec for lower synthetic MSE. **Does not meet target compression; not a model quality result.**
- 1B estimate command `./benchmarks/estimate_training.py`: for 1B params, 20B tokens, 6h: 925,925 tokens/s required; ~1.2e20 FLOPs at assumption 6NT; ~5.56e15 sustained FLOP/s; simple FP32 Adam weights+grad+moments 16GB decimal (BF16 weights/grads + FP32 moments 12GB), excluding activations/workspaces. Arithmetic only, not device benchmark.
- GPU probe `bash scripts/gpu_probe.sh`: no nvidia-smi/nvcc/GPU nodes/Vulkan tool; accurately reports CUDA unimplemented and Vulkan skeleton.

### Current limitations / explicit no-claims
- RTX 3060 1B/20B/6h target remains unmeasured and unachieved/unverified. No CUDA backend or GPU compute path exists, and current dense model is a CPU reference GLR architecture, not a validated 1B Transformer training implementation.
- Current streaming train checkpoint has weights+meta only, not exact optimizer/scheduler/data/RNG resume.
- Obsidian remains a CPU prototype that is slower and larger-in-memory than the existing INT4 in the synthetic benchmark; no Q2/Q3 comparison on an actual model, no perplexity, no task accuracy, no generation quality, no GPU direct execution.
- No MoE routing/paging/offload runtime yet.
- Current sandbox CPU measurements are not RTX3060/Mobile measurements.

### Next work
1. Complete training-state persistence with scheduler and generic sampler/data cursor/RNG; exact equivalence currently verified for model+AdamW/SGD only, with deterministic stream cursor derived in the example.
2. Add proper parameterized dense decoder/model config, numerical gradchecks, benchmark/perf baselines and make CI-friendly target structure.
3. Continue CUDA backend source/tooling preparation without claiming compile/runtime success until CUDA is available; first verify storage/ops interface before kernels.
4. Expand Obsidian baseline comparisons/real-model evaluation data workflow; reject or revise current adaptive scheme based on memory+latency results.
5. Design MoE router/expert paging around measurable explicit host/device budget once tensor/device abstraction exists.
6. Keep 1B/20B/6h as target until an actual RTX 3060 run verifies throughput, validation, peak VRAM/RAM, checkpoint resume.

### Training-state checkpoint continuation (same mission, implemented after the Obsidian pass)
- Added versioned optimizer state serialization for SGD (momentum buffers + hyperparameters) and AdamW (step, first/second moments, hyperparameters) in `training/optimizer.hpp`.
- Added checkpoint format v2 API `save_training_checkpoint` / `load_training_checkpoint`; v2 stores model weights + length-delimited optimizer state. Existing v1 model-only checkpoints remain loadable via `load_checkpoint`; v1 is not accepted by training-state loader. Writes use temp file + rename. The loader rolls model parameters back if optimizer-state validation fails.
- `Trainer` autosave now writes v2 optimizer state. `examples/train_streaming.cpp` uses v2; for its deterministic fixed-order corpus, training cursor is derived from global optimizer step and split length (cursor is not a generic serialized field). Checkpoint verification reloads model+optimizer.
- Added split-run equivalence tests for AdamW (moments, step, config) and SGD momentum. Both compare the final parameters with uninterrupted training within 1e-7.
- Updated test harness to count failed test cases, not individual failed CHECK assertions, preventing unsigned underflow in failure summary.
- Commands: `make -j2 build/bin/test_checkpoint build/bin/test_trainer build/bin/train_streaming`; `./build/bin/test_checkpoint` PASS 7/7 (157 checks); `./build/bin/test_trainer` PASS 5/5 (72 checks).
- Real streaming run with v2: clean run 120 steps final val loss 0.83174, 2,155 tok/s overall, peak RSS 8,164KB, peak tensor bytes 1,306,892; resumed from step 120 with derived cursor 3,840 tokens and restored AdamW state, continued to step 240 (step-240 val loss 0.57275), 2,352 tok/s overall, peak RSS 8,420KB. v2 re-load verified at step 240. This is a tiny CPU experiment, not scale evidence.
- Remaining: scheduler state, generic sampler/data cursor and RNG are not serialized. The example's cursor derivation applies only to fixed-order deterministic data/no dropout.
- The clean validation immediately before optimizer-state changes passed 18/18. After the continuation, targeted checkpoint/trainer tests passed, then `make -j2 all && make test` passed 18/18 test binaries (**16,017 checks**, 0 failed); dependency tracking rebuilt changed headers correctly. Benchmarks and the streaming example built without warnings; two-part streaming run and v2 re-load completed.

### GLR 1B sizing groundwork (formula only)
- Added `glr_model_parameter_count(const GLRConfig&)` using checked arithmetic and tested against an actually allocated small GLR model parameter total (`test_glr` now 4/4, 147 checks).
- Added `benchmarks/estimate_glr_model.py` and `BENCHMARKS.md` architecture sizing section. Current GLR shape config vocab=32,000, dim=1,536, hidden=6,144, layers=22 yields exactly 980,783,616 parameters; FP32 weights 3.923 GB decimal, naive FP32 Adam weights+grad+two moments 15.693 GB before activations. The script does not allocate/train the model; this is not a scalable Transformer or 1B run claim.
- Command verified: `./benchmarks/estimate_glr_model.py`.
- Final clean `make clean && make -j2 all && make test` PASS 18/18 binaries, 16,017 checks, 0 failed; `make -j2 benchmarks` and `make -j2 build/bin/train_streaming` build cleanly with 0 warnings.

## Mission 2 — CUDA Training Engine & Full-State Checkpoint (2026-12-13)

### Required start procedure
- Verified branch `arena/d133ffb1-osmium`, local HEAD `6049fb66457bbe9d2e9f857b3e8a3b4f22e1ed4c`, and exact match with `origin/arena/d133ffb1-osmium`; clean worktree.
- Created `/tmp/osmium_mission2_backup_6049fb6.tar.gz` (140 KiB; excluded `.git`/build artifacts).
- Read `AUTONOMOUS_PROGRESS.md`, `ROADMAP.md`, `BENCHMARKS.md`, `OBSIDIAN.md`, `TEST_REPORT.md`; ran baseline `make -j2 all && make test`, PASS 18/18.
- Re-inspected Tensor/autograd, Trainer/optimizer/checkpoint, streaming data, backend registry, Vulkan skeleton, quantization, model/GLR, memory, serialization, tests and Makefile. Confirmed CUDA device storage/operator dispatch/autograd do not exist.

### Mission A — checkpoint v3 (CPU implementation and tests)
- Added version 3 `save_training_checkpoint_v3` / `load_training_checkpoint_v3` with model parameters, SGD/AdamW state+hyperparameters+step, built-in scheduler type/config, global step, epoch, data cursor/order, dataset identity, training config, opaque CPU/GPU RNG blobs, gradient-accumulation progress plus optional accumulated gradient tensors, and loss-scaler metadata.
- Optimizer internal state now carries parameter names/shapes to reject mismatched ordering; legacy optimizer state v1 remains accepted. Outer checkpoint v1/v2 remains readable. Built-in schedulers serialize state; old custom scheduler source compatibility retained, but custom schedules must override serialization to persist their parameters.
- Save path: temporary file, flush/fsync, atomic rename, parent-directory fsync attempt; v3 payload has FNV-1a corruption checksum. Parser bounds-checks and validates checksum before restoring. This is an integrity checksum, not cryptographic authentication.
- `Trainer` autosave now writes v3 at optimizer-step boundaries; streaming example stores corpus fingerprint/order/config, CPU RNG representation, step/epoch/cursor and resumes model+optimizer from v3.
- Tests: `test_checkpoint` 9/9 (260 checks) includes v3 scheduler/optimizer split-run equivalence, SGD/AdamW exact final params, CPU RNG roundtrip/next draw, metadata fields, partial accumulated-gradient restore, parameter ordering rejection, corruption/truncation, failed replacement preserves target, abandoned partial `.tmp` doesn't replace target, and v1/v2 compatibility paths. `test_trainer` 5/5 (75 checks), including v3 autosave metadata roundtrip.
- Scope limits: CPU/GPU RNG blobs are caller-provided opaque bytes; no GPU generator exists. Scaler is metadata only; no mixed-precision scaler implementation. Exact auto-resume needs caller to validate dataset/order/config and restore external data state. Trainer auto-save only occurs after optimizer steps; arbitrary process interruption mid-microbatch is not automatically captured, though v3 can store caller-supplied accumulated gradients.

### Mission B/C — optional CUDA low-level source (UNCOMPILED / NOT INTEGRATED)
- Added optional `backend/cuda/cuda_kernels.hpp/.cu`, `backend/cuda/cuda_backend.hpp`, `backend/cuda/cuda_probe.cu`, and `tests/test_cuda_backend.cu`.
- Source contains F32 device allocation/free, async H2D/D2H, stream sync, device memory info, errors, elementwise/scalar/unary, sum/mean, basic matmul, RMSNorm, embedding, stable row softmax, indexed cross entropy, and naive scaled dot-product attention. CUDA registry capability adapter included.
- Added Makefile opt-in targets `cuda`, `cuda-probe`, `cuda-test`, `cuda-bench`; CPU `all` excludes all `.cu` files. Added `benchmarks/bench_cuda.cu`, `scripts/build_cuda.sh`, `scripts/gpu_monitor.sh`, richer `scripts/gpu_probe.sh`, and `CUDA_BACKEND.md`.
- `make cuda` attempted; exact blocker: `make: nvcc: No such file or directory`. `nvidia-smi`, CUDA device nodes, Vulkan tools/GPU also absent. CUDA source was **not compiled, linked, or run**; no CPU/CUDA parity, leak test, GPU memory/utilization, Tensor Core, or RTX 3060 claim.
- Explicit limits: core Tensor Storage is still host `std::vector<float>`; no GPU Tensor/autograd/optimizer/training/mixed precision; kernels are reference quality, matmul is naive and attention recomputes scores. Tensor Cores unused.

### Mission D — GPU measurement prep
- GPU capability/VRAM query source uses CUDA device properties when compiled on a CUDA host; shell probe reports driver, memory, GPU/memory utilization, power and temperature if `nvidia-smi` exists. Monitor samples available via `scripts/gpu_monitor.sh`.
- CUDA event bench source covers basic matmul and attention; `benchmarks/estimate_gpu_training.py` requires user-supplied measured sustained TFLOP/s and labels estimates. No such measurement possible here.

### Mission E — Obsidian compact representation
- Existing adaptive prototype measured: in-memory group metadata was 40B per group and dominated storage. Added OBQ1 compact serializer with derived offsets/counts, 1B bit-width + F32 scale/group, packed values, FNV-1a checksum, parse validation and corruption test.
- Synthetic CPU bench (`./build/bin/bench_obsidian`): 256x256 serializes to 52,124B vs existing Q4 32,776B (MSE 2.69e-7 vs 1.09e-5); 1024x1024 serializes to 832,124B vs Q4 524,296B (MSE 2.72e-7 vs 1.74e-5). Packed CPU matvec remains slower than F32 (latest run about 0.988ms vs 0.180ms, and 15.889ms vs 2.914ms). Still loses compression and speed to Q4; no Q2/model perplexity/accuracy/generation/GPU evaluation.

### Mission F — model scaling
- Exact checked GLR count script estimates config vocab32k/dim1536/hidden6144/layers22 at 980,783,616 parameters; does not allocate or train this size. Existing local streaming model remains tiny CPU-only.
- 1B/20B tokens/6h RTX3060 target not achieved or validated. No MoE runtime implemented.

### Test / build snapshot for this pass
- Final clean CPU build/test after implementation: `make clean && make -j2 all && make test` PASS **18/18 binaries, 16,129 checks, 0 failed**; benchmark and streaming example targets build with 0 warnings.
- Python syntax check for estimator scripts and `bash -n` for shell scripts pass.
- Streaming example real CPU run writes v3; 120-step initial invocation val loss 0.83174, approx 2,171 tok/s, peak RSS ~8,320 KB; resumed invocation to step 240, step-240 val loss 0.57275, approx 2,126 tok/s, peak RSS ~8,244 KB, peak tracked tensor bytes 1,306,892. Tiny corpus/model only.
- Updated `ROADMAP.md`, `BENCHMARKS.md`, `OBSIDIAN.md`, `CUDA_BACKEND.md`, `TEST_REPORT.md`.

### Next work / blockers
1. CUDA source compile and unit tests on a machine with nvcc and a device; then implement actual device-aware Tensor storage/dispatch/backward/optimizer before GPU training.
2. Extend v3 integration to a generic dataset/sampler and RNG provider, enforce dataset/config fingerprint checks in Trainer API, and implement actual mixed precision scaler state.
3. Tune kernels only after correctness tests on GPU; naive CUDA references are not usable performance kernels.
4. Obsidian must beat INT4 on real-model memory/quality/speed, not only synthetic error.
5. No scale ladder, MoE paging, or 1B run until hardware and model training path exist.

## Autonomous continuation — Mission 2/3 CPU quantization correction and measurement (2026-12-13 UTC)

### Scope selected
Mission 2 CUDA integration remains blocked by missing toolkit/device, so progressed an available Mission 3 item: make INT8/INT4 CPU quantized-linear semantics match their documented storage/accumulation claims, harden quantized data validation, and add layer-wise GLR parameter quantization evidence. This is still preparatory CPU work, not GPU training or proof of 1B viability.

### Implementation
- `core/quant.cpp`: `QuantizedLinear` now stores actual packed INT4 nibble weights (instead of retaining an unpacked int8 copy); the reference CPU path extracts signed nibble values and accumulates integer products in `int32` before applying scales and bias once per output.
- Added an explicit reduction-length guard so worst-case `127*127*K` cannot overflow signed int32. Rejects non-finite activations, invalid scales/bias metadata, invalid per-channel axis, malformed quantized payload sizes, and non-finite source tensors before quantization.
- `QuantizedLinear::weight_bytes()` now reflects the packed INT4 vector plus scales and optional bias, not a theoretical packed size. Dynamic activation quantization remains per-tensor INT8; output remains F32. This remains a scalar CPU reference, not SIMD or accelerated INT4.
- Added tests proving packed payload size and real total size reduction, numerical behavior, axis/non-finite rejection, malformed data rejection.
- Added `benchmarks/bench_quant_glr.cpp`: layer-by-layer parameter-only MSE/byte report for deterministically initialized GLR (vocab 256, dim 64, hidden 128, two layers, 123,328 parameters). It explicitly does not claim trained-model quality or output parity.

### Validation and measurements
- `make -j2 all && make test && make -j2 benchmarks`: PASS, 18/18 binaries; total checks 16,152, zero failed. `test_quant`: 7/7 cases, 31 checks.
- `./build/bin/bench_quant` run (2-vCPU sandbox, g++ -O2, synthetic seeded matrices):
  - Final rerun 512x512x512: FP32 78.955ms / 1,048,576 weight B; INT8 per-tensor 95.299ms / 262,148 B / output MSE 0.007613; INT8 per-channel 94.171ms / 264,192 B / MSE 0.005798; INT4 190.653ms / 131,076 B / MSE 1.195.
  - Final rerun 1x1024x1024: FP32 0.696ms / 4,194,304 weight B; INT8 per-tensor 1.049ms / 1,048,580 B / MSE 0.01313; INT8 per-channel 1.039ms / 1,052,672 B / MSE 0.008933; INT4 1.443ms / 524,292 B / MSE 2.728.
  - These noisy synthetic CPU matmul cases show INT8 slower than F32 in the final run, and scalar INT4 materially slower with high output error. No hardware acceleration or model quality claim.
- `./build/bin/bench_quant_glr`: aggregate parameter-only report on initialized small GLR: FP32 493,312 B; INT8 per-tensor 123,528 B / aggregate MSE 7.875e-7; INT8 per-channel 137,192 B / 3.704e-7; INT4 61,864 B / 2.579e-4. `BENCHMARKS.md` documents reproductions, results and limits.
- `git diff --check` passed. CUDA unchanged and remains uncompiled/unverified; 1B target remains not achieved.

### Next autonomous priorities
1. Improve Trainer’s resume integration so checkpoint global step, dataset/config identity, and caller-provided RNG state have a coherent first-class API rather than requiring separate manual coordination.
2. Audit checkpoint v3 save/load bounds and transactional guarantees, add negative cases, and keep resume claims narrow.
3. Continue CPU-scale dense GLR training/validation smoke tests and trainable parameter quantization/output-distortion reporting; do not equate initialized-weight MSE with quality.
4. Continue CUDA implementation only as source-level engineering possible without hardware; compilation/parity/training stay unverified until a CUDA host is available.
5. Keep documenting the gaps: device Tensor/autograd/optimizer, mixed precision, fused/Tensor-Core kernels, real trained-model INT/Q2 comparisons, scale ladder, and 20B-token RTX 3060 benchmark remain open.

## Autonomous continuation — checked resume integration in Trainer (2026-12-13 UTC)

### Implementation
- Added `TrainingResumeRequirements` (dataset identity, data ordering/sampler identity, normalized training config). `load_training_checkpoint_v3` compares all three exactly after checksum/parse but before parameter or optimizer mutation. A mismatch returns false and leaves the caller's `resume_out` untouched.
- Added `Trainer::load_training_state(path, requirements)` and `next_step_index()`. Trainer's `global_step` now means completed optimizer updates; after a successful step, its next index is `step_index+1`. Periodic autosave cadence is based on completed updates, and the saved state points to the next zero-based step.
- Added tests for rejection-before-mutation and a full Trainer split-run: 4 steps saved, restored using different constructor LR/scheduler settings, continued from `next_step_index`, and final parameters match the uninterrupted 8-step run. Matching data/order/config required.

### Validation
- Full CPU suite after the quantization milestone and Trainer change: `make -j2 all && make test && make -j2 benchmarks` PASS 18/18 binaries, **16,199 checks**, zero failed. After the subsequent atomic-save hardening, final rerun again passed 18/18 with **17,226 checks**; checkpoint 11 tests/1,320 checks, quant 7/31, Trainer 7/89. CUDA still uncompiled and unverified.
- `TRAINING_ENGINE.md`, `TEST_REPORT.md`, `ROADMAP.md`, and this progress ledger updated. New quant GLR benchmark included in `make benchmarks`.

### Remaining follow-up
- Trainer still cannot generically restore arbitrary RNG engines or data samplers; applications provide the opaque RNG state and restore data themselves. Scaler state is metadata only. The checkpoint API now guards expected dataset/order/config identity before mutation but does not magically make custom loader/sampler replay exact.
- Next: check atomic save edge cases, optimizer schema/config validation, data-cursor contract; then continue CPU trained-model quantization/output-distortion tests. CUDA implementation/test blockers and RTX 3060 performance remain environment-dependent.

## Autonomous continuation — checkpoint atomic-save audit (2026-12-13 UTC)

- Found a concurrency weakness during checkpoint audit: every process wrote to the same `path.tmp`, so overlapping writers could truncate/interleave the same temporary file before rename.
- Save now reserves a unique same-directory `path.tmp.XXXXXX` via `mkstemp`, writes/fsyncs it, atomically renames it over the target, and attempts parent-directory fsync. Stale conventional `.tmp` files remain ignored. Also rejected v3 files whose checksummed payload is shorter than the 28-byte header, avoiding an unsigned size-underflow path in later parser bounds logic.
- Added a two-thread, 24-save test to the checkpoint suite. The final target loads as a complete file whose parameter set and metadata correspond to one writer; it does not accept a torn mixture.
- Final `make -j2 all && make test && make -j2 benchmarks`: PASS 18/18, **17,226 checks**, zero failures. `test_checkpoint`: 11/11, 1,320 checks.
- `TEST_REPORT.md`, `ROADMAP.md`, and `AUTONOMOUS_PROGRESS.md` document current result. No CUDA code was compiled or validated.

## Autonomous continuation — trained toy-model quantization output check (2026-12-13 UTC)

- Added `benchmarks/bench_quant_trained.cpp`: trains TinyMLP on four XOR samples for 400 CPU AdamW updates, then replaces each Linear with QuantizedLinear and measures logits MSE/max error, exact four-example accuracy, and total weight+bias storage.
- Result: FP32 168 B, 4/4; INT8 per-tensor 80 B, logits MSE 5.10e-4 / max 0.0520 / 4/4; INT8 per-output-channel 112 B, MSE 1.54e-4 / max 0.0220 / 4/4; packed INT4 64 B, MSE 0.286 / max 0.932 / 4/4.
- This is deliberately labeled a four-example toy smoke test, not an independent validation set or language-model quality result. INT4 causes high logit distortion despite unchanged decisions on this tiny task. No GPU/speed claim.
- `BENCHMARKS.md` now includes the reproduction and limitations. Next run the full CPU suite and benchmark build, then commit/push if clean. Continue with trained GLR output distortion and checkpoint/cursor semantics; CUDA remains blocked by environment.

## Autonomous continuation — trained tiny-GLR output-head quantization (2026-12-13 UTC)

- Added `benchmarks/bench_quant_glr_output.cpp`: deterministic tiny GLR character model trained 120 steps on an 80% corpus split; only `lm_head` is replaced with quantized inference, while embeddings/recurrent layers/norm/activation remain F32. Evaluates a contiguous 960-token tail and reports logits error, CE/PPL, and next-token accuracy.
- Measured: FP32 head 2,432 B, CE 0.354183, PPL 1.425015, 873/960; INT8 per-tensor 612 B, logit MSE 2.58e-4, CE 0.354206, PPL 1.425049, same accuracy; INT8 per-channel 684 B, MSE 1.97e-4, CE 0.353934, PPL 1.424660, same accuracy; INT4 308 B, MSE 0.04796, CE 0.366311, PPL 1.442404, same accuracy.
- This is projection-only, tiny-model, one contiguous split. It is not full-model quality, statistically meaningful evaluation, speed, GPU, or 1B evidence. Documented in `BENCHMARKS.md`.
- Next intended feasible Mission 3 work was a software FP16/BF16 conversion/storage probe; that work is implemented and tested in the section below.

## Autonomous continuation — binary16/bfloat16 software representation (2026-12-13 UTC)

- Added `core/low_precision.hpp/.cpp`: IEEE binary16 and bfloat16 F32 bit conversions, round-to-nearest-even, signed zero, subnormal handling, infinity/NaN handling, and explicit packed host-side uint16 representation with validated F32 decode.
- Added `tests/test_low_precision.cpp` covering ties-to-even, min-normal/subnormal/overflow, NaN/Inf, 2x storage reduction, random-value reconstruction error, and malformed shape/payload. Targeted result: 4/4, 28 checks.
- Added `benchmarks/bench_low_precision.cpp`; one 1024² F32 random-value run: 4,194,304 B -> 2,097,152 B; binary16 encode/decode median 12.382/3.836 ms, MSE 6.835e-9, max error 4.883e-4; bfloat16 6.200/0.979 ms, MSE 4.372e-7, max error 3.906e-3.
- Explicit boundary: core Tensor remains host F32; these conversion buffers are not consumed by ops/autograd/training, do not implement loss scaling, and provide no GPU/Tensor Core result. This is groundwork, not mixed-precision support.
- Reproduction and limitations added to `BENCHMARKS.md`; roadmap and training-engine docs updated. Next: run all 19 test binaries and benchmarks cleanly, then continue with low-precision checkpoint interoperability/optimizer state and trained-model validation.

### Final verification for low-precision continuation
- `make -j2 all && make test && make -j2 benchmarks && git diff --check`: PASS; **19/19 test binaries, 17,254 checks, zero failures**. `test_low_precision` 4/4, 28 checks. All benchmark sources—including quantized toy/GLR and low-precision probes—compile under the default CPU toolchain.
- No CUDA compilation/parity/GPU result is claimed. The low-precision code is a conversion/packed-buffer layer only, outside Tensor storage/autograd/optimizer.

## Autonomous continuation — safetensors binary16/bfloat16 interoperability (2026-12-13 UTC)

- Added `save_safetensors_low_precision(path, params, format)` to emit F16 or BF16 typed payloads with little-endian 16-bit elements and standard tensor header/offset metadata.
- Standard and mmap safetensors readers now accept F16/BF16 and convert values to existing F32 Tensor buffers. Default writer remains F32. Added tests for both formats, multi-tensor offsets, F32 conversion error, file-size reduction and mmap parity; unsupported I64 remains rejected.
- Hardened mmap header bounds against `header_len + 8` overflow; malformed `UINT64_MAX` header length is rejected by both readers.
- Targeted `test_safetensors`: 7/7, 148 checks. Full suite still needs rerun for this latest addition; expected total is 19 binaries. Docs updated in `BENCHMARKS.md`, `ROADMAP.md`, and `RUNTIME_ENGINE.md`.
- Boundary remains: these are file-boundary conversions into F32 tensors, not half storage/autograd/kernel execution. Next perform full test/build, then commit/push. Continue to audit quantized and low-precision model-state serialization without claiming CUDA.

### Safetensors F16/BF16 final verification
- After the file-format changes, `make -j2 all && make test && make -j2 benchmarks && git diff --check` passed: **19/19 binaries, 17,276 checks**, zero failures. `test_safetensors` is now 7/7, 148 checks; all benchmark targets compile.
- The sandbox still has no `nvcc`, GPU, CUDA devices, or NVIDIA driver; no CUDA source was compiled/run. F16/BF16 file payloads convert to F32; not hardware low-precision training.

## Autonomous continuation — experimental blockwise 8-bit AdamW state

- Added `AdamW8bitOptimizer` as a separately named opt-in CPU prototype. Parameters/gradients and arithmetic remain F32; `m`/`v` moments are stored signed/unsigned INT8 with dynamic F32 scales per block. It serializes its full local state and hyperparameters using optimizer state type 3, with schema checks before mutation.
- Added test for state footprint, optimizer update continuation from serialized state, and reject-truncated-state without changing live state. Targeted `test_training` passes 4/4, 1,044 checks. Observed payload for 1,024 weights and block 128 is 2,112 B vs 8,192 B FP32 moments (74.2% less, excluding allocator overhead). This verifies storage and deterministic resume of the same quantized implementation, not equivalence to FP32 AdamW or training quality.
- Review found/fixed a decoder ordering mismatch while adding round-trip coverage: encoded moment bytes and scale payloads are length-prefixed interleaved, so the reader must consume each component in exactly that sequence.
- Updated `BENCHMARKS.md` with this limited measured storage result and a clearly labeled 1B scale estimate. Final validation before checkpoint integration: `make -j2 all && make test && make -j2 benchmarks && git diff --check` PASS, **19/19 test binaries, 18,309 checks, zero failures**. Benchmarks compile successfully. A new v3 checkpoint integration test for AdamW8bit was then added and passed targeted `test_checkpoint` (12/12, 1,330 checks); final full suite/build is pending. No CUDA/GPU claims.

### AdamW8bit checkpoint-v3 integration coverage
- Added an end-to-end checkpoint-v3 save/load test that restores both model parameters and the experimental optimizer's quantized moments/scales, checks metadata/global step, enforces dataset/order/config identity, and compares the next update against uninterrupted execution. Targeted `test_checkpoint` passes 12/12, 1,330 checks.
- The checkpoint mechanism is verified to transport this optimizer's own serialized state. This does not imply lower numerical error or FP32 AdamW equivalence. Final `make -j2 all && make test && make -j2 benchmarks && git diff --check` passes: **19/19 test binaries, 18,319 checks, zero failures**; benchmark targets are current and compile.

### AdamW8bit toy convergence smoke
- Added a deterministic TinyMLP XOR CPU smoke training test using the blockwise quantized-moment optimizer (400 steps, four training examples). It reaches loss <0.2 and all four examples classified correctly; targeted `test_training` passes 5/5, 1,050 checks.
- Added a same-initialization FP32 AdamW reference in the test for a limited numeric comparison: after 400 CPU updates, AdamW8bit XOR CE 0.000953235, F32 AdamW CE 0.000958575; max absolute parameter difference 0.558896. Same four examples train and evaluate both. Similar toy loss with large parameter divergence underscores that the result is not optimizer equivalence, held-out generalization, LM quality, or performance evidence. See `BENCHMARKS.md`.
- Full validation after these changes: `make -j2 all && make test && make -j2 benchmarks && git diff --check` PASS, **19/19 test binaries, 18,327 checks, zero failures**. Test report and benchmark/training docs updated.

### AdamW8bit optimizer-only CPU timing
- Added `benchmarks/bench_adamw8bit.cpp`. It times zero-grad + fixed-gradient copy + optimizer update, excludes model forward/backward, 262,144 parameters, 20 steps, five repetitions. Latest sandbox run: FP32 AdamW 32.290 ms median and 2,097,152 B moment payload; AdamW8bit 68.720 ms and 532,480 B payload, 74.61% moment reduction but 2.13x slower in this CPU scalar case. No GPU or end-to-end training inference.
- Moved AdamW bias-correction powers outside the per-element loop to avoid recomputing the same scalar for every parameter; benchmark includes this corrected baseline. `make -j2 all && make test && make -j2 benchmarks && ./build/bin/bench_adamw8bit && git diff --check` passed; full tests remain 19/19, 18,327 checks.

## Autonomous continuation — causal attention and CPU TransformerLite reference

- Added `ops::causal_multihead_attention(q,k,v,heads)` for one sequence `(T,D)`: stable causal softmax, `D % heads` validation, custom backward for Q/K/V. Finite differences cover every element of a 3x4, two-head case; future V perturbations do not change earlier outputs. `test_attention`: 3/3, 48 checks.
- Added `TransformerLiteBlock`/`TransformerLiteModel` to architecture comparison: learned absolute position embeddings, pre-RMSNorm causal multi-head attention, residuals, SwiGLU FFN, separate F32 embedding/head, configured max sequence length, and overflow-checked parameter estimator. Verified model parameter count, sequence bound, causality, gradients, optimizer update, exact logits across model-only checkpoint save/load, and block-level activation-checkpoint gradient parity. `test_transformer`: 6/6, 173 checks.
- Added opt-in `ArchConfig::activation_checkpointing`, which recomputes TransformerLite blocks on backward. Normal-vs-recomputed loss and every parameter gradient match within 1e-5. This is block-level activation recomputation only. In a small CPU bench (vocab256/dim64/3 layers/seq64), tracked peak Tensor storage fell 35.5% (3,509,772 to 2,264,588 B) while mean step time rose 51.5% in this run (noisy CPU timing); not a VRAM result.
- ASan exposed a dangling reference in existing `checkpointed_forward`: its wrapper captured a temporary function by reference. Changed the helper to own/move the callable. TransformerLite checkpointing test now passes normally and under AddressSanitizer (`detect_leaks=0`; no invalid access reported).
- This is explicitly a pedagogical, single-sequence CPU F32 Transformer reference: no batching/KV cache, no fused kernels, no CUDA dispatch, and not a validated 1B recipe. It addresses only a first correctness/shape rung of the dense decoder objective. The attention op now stores saved probabilities in Tensor storage so `MemoryManager` includes them; STL temporaries and allocator overhead remain excluded.
- Extended `bench_arch` and ran the same small repeated-phrase corpus comparison. TransformerLite (vocab32/dim64/hidden128/2 layers/seq16) has 87,360 parameters, 420.928 ms for 120 steps, 4,561 tok/s, 1.067 ms inference/sequence, 1,040,908 tracked peak tensor bytes, train CE 0.08432 and contiguous-tail CE 0.05236. This split is repetitive local text, not an independent language-quality evaluation. Same-run values and context sweep are recorded in `BENCHMARKS.md`.
- Targeted attention, TransformerLite tests and architecture benchmark passed. Final `make -j2 all && make test && make -j2 benchmarks && git diff --check` passes: **21/21 test binaries, 18,548 checks, zero failures**.

### TransformerLite 1B-scale shape/memory arithmetic (no allocation)
- Added `benchmarks/estimate_transformer_memory.py`, matching the tested TransformerLite parameter formula and reporting F32 Adam lower bounds, estimated blockwise AdamW8bit state, and attention-probability storage required by the current backward path.
- Default illustrative config vocab=32k, dim=2048, hidden=8192, 13 layers, seq=2048, heads=16 counts 1,007,736,832 parameters. Formula outputs: F32 weights+grad+Adam moments 16.124 GB; F32 weights+grad + AdamW8bit moments/scales 10.109 GB; eager saved attention probabilities 3.250 GiB, or 0.250 GiB for one layer under block recomputation. The eager sum exceeds 12GB before other activations; block recomputation brings these selected terms to about 9.665 GiB but excludes boundary/other activations and is not a fit guarantee. No allocation, GPU measurement, or training performed.
- Script was run at default and tiny test shapes and passed `python3 -m py_compile`. At that historical milestone the full CPU suite was 21/21, 18,548 checks. No CUDA claim.

### TransformerLite streaming-training integration follow-up
- Added `examples/train_transformer_streaming.cpp`: a file-backed mmap CPU training path for the small TransformerLite reference, using block activation recomputation and v3 checkpoints with model/AdamW state, corpus fingerprint, ordering/config identity, cursor, epoch, and global step.
- Fresh-process smoke run with local repeated text (`seq_len=8`): first invocation trained two steps and saved checkpoint at step 2/cursor 16; second invocation loaded that checkpoint and continued to step 3/cursor 24. Forward/backward, AdamW, validation, and checkpoint save/load all ran successfully. A changed-corpus resume was rejected by the saved dataset identity.
- This is only basic integration evidence: no uninterrupted-vs-resumed equivalence was tested, the corpus is synthetic/repetitive, and the program is CPU-only. It does not establish LM quality, scale, CUDA support, or target feasibility. Details in `TEST_REPORT.md` and `TRAINING_ENGINE.md`.
- The previous attention-memory/checkpoint benchmark follow-up was committed and pushed as `b8b152a`; the streaming example and initial documentation were subsequently committed and pushed as `0c9249c`.

## 2026-12-13 milestone review — CPU exactness, text smoke, GPU blocker

- Synced the active worktree to `origin/arena/d133ffb1-osmium` before editing; current changes are on the assigned branch.
- Added `transformer_lite_v3_split_run_restores_model_and_adamw_exactly`: two-layer TransformerLite with block recomputation, AdamW and v3 state is compared across six uninterrupted updates vs. three updates + fresh model/optimizer restore + three updates. Targeted `test_transformer` passed 7/7, 234 checks; optimizer state, every parameter and logits match exactly on this fixed deterministic fixture. Follow-up full CPU build/test/benchmark/example validation passed 21/21 binaries, 18,627 checks, zero failures.
- Extended `train_transformer_streaming` to report pre/post contiguous-tail character validation CE, greedy samples, update/loop timings and CPU throughput, process peak RSS and tracked Tensor peak. Latest rerun on 16,415 bytes of concatenated local README/TRAINING_ENGINE/ROADMAP text: 95,296 parameters, 120 updates, 3,840 tokens, CE 4.97745 -> 3.27792, loop 1.87035 s including periodic evaluation/checkpoint I/O, update-only 1.04563 s, loop/update throughput 2,053/3,672 tok/s, peak RSS 22,576 KiB, tracked Tensor peak 1,177,612 B. Sample remains garbled; not general quality evidence or GPU benchmark.
- Updated `README.md`, added `BENCHMARK.md`, refreshed `ARCHITECTURE.md`, and expanded `ROADMAP.md` with current implementation boundaries, estimates and risk. The one-hour 1B/20B-token arithmetic is 5.56M tok/s and 33.3 PFLOP/s; this is an arithmetic lower bound, not measured performance. The environment lacks `nvcc`, `nvidia-smi`, and NVIDIA device nodes, so CUDA integration, VRAM and RTX 3060 validation remain blocked.
- Conservative work estimate for credible target validation: 324–644 focused engineering hours, versus about 72–80 conventional work hours before the requested Dec 26/27 weekend. Goal has low likelihood by deadline without immediate RTX 3060/CUDA host access and a defined quality threshold/token budget.

## Current CPU memory tracking and GPU-return automation follow-up

- Fixed `MemoryManager` accounting so resetting stats while tensors remain alive preserves the live-byte/allocation baseline and cannot underflow `allocated - freed`; zero-element tensors no longer increment live allocation count. Added explicit `live_bytes` and test coverage for frees across a reset and empty storage.
- Added `scripts/cuda_validate.sh` and `make cuda-validate`: future CUDA host builds the kernel object/probe/parity binary/benchmark separately from device execution, then records whether compile passed, no device was detected, or actual kernel tests and microbenchmark ran. It retains build/test/benchmark logs and before/after `nvidia-smi` snapshots. Shell syntax passed; run on this host correctly reports `CUDA_COMPILE=BLOCKED`, `CUDA_EXECUTION=NOT_RUN` (`nvcc` missing). This is automation only; CUDA code was not compiled here.
- Latest full CPU validation after memory tracker and CPU attention-reference changes: `make -j2 all && make test && make -j2 benchmarks && make -j2 build/bin/train_transformer_streaming && python3 -m py_compile ... && bash -n ... && git diff --check` passed **22/22 test binaries, 18,641 checks**. Latest `bench_arch` recomputation run measured 23.734/29.714 ms per step without/with checkpointing and 3,509,772/2,264,588 tracked bytes (35.5% lower tracked peak; CPU only, timing noisy).
- Streaming quality smoke rerun after adding update-phase timers: same CE 4.97745→3.27792; loop 1.87035 s including periodic eval/checkpoint; update-only 1.04563 s excluding loader/eval/checkpoint; throughput 2,053/3,672 tokens/s; peak RSS 22,576 KiB and tracked Tensor peak 1,177,612 B. Generated sample remains poor.

### CPU-only weekend scope re-estimate
- Explicitly exclude RTX 3060 access/measurements from current work, per user constraint. `ROADMAP.md` now separates the CPU-server-only plan (32–63 remaining focused hours; realistic 32–55-hour subset in the estimated 72–80 available conventional work hours) from all GPU-dependent follow-up.
- Current worktree contains the memory-tracker fix, a shared CPU-only CUDA-attention reference and test, and scripts for future CUDA build/test status and GPU metric capture. No CUDA compilation or GPU test was attempted because the toolkit/device is absent.

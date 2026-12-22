# Osmium Roadmap — 1B Training and Obsidian

Status is grounded in code/tests on branch `arena/d133ffb1-osmium`; CPU validation must not be presented as GPU validation.

## Phase 1 — Existing engine stability (partially complete; CPU baseline)

- [x] C++17 build and 22 current CPU test suites pass (`make test`, including Safetensors F16/BF16, causal attention, TransformerLite, and experimental AdamW8bit coverage).
- [x] CPU F32 tensor/autograd, ops, basic SGD/AdamW, model/checkpoint, data streaming, gradient accumulation, activation checkpoint prototype, 2-process TCP distributed reference.
- [x] Safetensors F32 support plus explicit F16/BF16 export and import-to-F32 (including mmap reader); minimal GGUF v3 F32 reader/writer, with explicit limits.
- [x] Tensor shape multiplication/contiguous-stride overflow checks; malformed checkpoint bounds and transactional load hardening, covered by CPU tests.
- [x] CPU Tensor memory tracker live-byte accounting survives stats reset with outstanding tensors; zero-size storage does not leak live-allocation counts. This is not CUDA VRAM management.
- [x] Version-2 checkpoints serialize SGD momentum and AdamW moments/hyperparameters; split-run tests match uninterrupted parameter updates.
- [x] Checkpoint v3 stores optimizer/config, built-in scheduler state, global step, epoch/data cursor/order, dataset identity, training-config blob, opaque CPU/GPU RNG blobs, accumulation progress/optional accumulated gradients, scaler metadata, and FNV-1a corruption checksum.
- [x] Unique same-directory temp-file + fsync + atomic rename; v1/v2 model-only/training-state loading remains supported; concurrent writer, corrupt/truncated, and failed-write preservation tests.
- [ ] Exact arbitrary resume remains caller-dependent: application must validate dataset identity/order/config and restore actual RNG/scaler/GPU backend state. Trainer autosaves at optimizer-step boundaries (no partial accumulation); v3 API supports serialized partial gradients but not automatic mid-microbatch interrupt handling.
- [ ] More finite-difference gradchecks and randomized differential/numerical tests for all ops.
- [ ] Continuous performance regression baselines and CI integration.

## Phase 2 — GPU backend (low-level source prototype only; uncompiled here)

- [x] Optional CUDA source for device alloc/free, H2D/D2H async copies/streams, F32 elementwise/unary/reduction/basic matmul/RMSNorm/embedding/softmax/cross-entropy/reference attention, probe and parity test source.
- [ ] Source compilation/static CUDA compiler verification and device parity tests (no nvcc/GPU in current sandbox).
- [ ] Integrate device-aware Tensor storage and operator dispatch; GPU autograd and optimizer path.
- [ ] FP16/BF16, tested numerical parity and Tensor Core kernels.
- [x] GPU capability/VRAM/utilization probe and benchmark preparation scripts/sources.
- [ ] RTX 3060 build, correctness, memory, and throughput validation.

The low-level CUDA sources are deliberately excluded from default CPU builds. See `CUDA_BACKEND.md`; none were compiled/run here.

## Phase 3 — Training optimization (partially prototyped)

- [x] Gradient accumulation, microbatching, activation recompute prototype (including TransformerLite block-level recompute with gradient parity test), mmap text input, gradient clipping, basic LR schedulers.
- [x] Software IEEE binary16/bfloat16 conversion and packed host-side representation with round-to-nearest-even, subnormal/special-value and storage/error tests.
- [ ] Integrate low precision into Tensor storage/ops/autograd, implement loss scaling, and validate numerical parity; current Tensor computation/storage remains F32.
- [x] Experimental blockwise INT8 AdamW moment-state storage with serialized-state restore test; F32 params/gradients/math only, lossy state and CPU reference (not fused or performance/quality validated).
- [ ] Verified fused optimizers/kernels, memory-efficient attention, optimizer offload.
- [ ] Separate memory accounting for host allocations, CUDA allocations, activations, optimizer states, and data buffers.
- [x] Checkpoint v3 stores model/optimizer/built-in scheduler/data metadata/caller RNG blobs and supports checked CPU Trainer split-run restore; loader can enforce dataset/order/config requirements before mutating state.
- [ ] General exact replay with automatic dataset sampler, RNG-engine and actual mixed-precision scaler restore remains caller/backend dependent.
- [ ] Measure accuracy-equivalent throughput and peak memory on representative model sizes.

## Phase 4 — Obsidian (prototype only)

- [x] CPU groupwise adaptive 2/3/4/6/8-bit signed packed quantization prototype; validation tests; synthetic CPU microbenchmark.
- [ ] Establish comparable Q2/Q3/Q4 baselines on actual models.
- [ ] File format, codebook/residual research, importance allocation, layer-aware config search.
- [ ] Real-model held-out perplexity/accuracy/generation comparison and compression/decompression/RAM/VRAM measurement.
- [ ] Fused GPU decode/matvec and actual GPU runtime measurements.

The current prototype is not the finished algorithm; synthetic run currently underperforms existing INT4 in total in-memory size and latency. See `OBSIDIAN.md`.

## Phase 5 — MoE runtime (not implemented)

- [ ] Router/top-k correctness and load-balancing tests.
- [ ] Expert storage abstraction with explicit host/device budgets.
- [ ] Bounded LRU expert cache, paging/offload and transfer cost measurement.
- [ ] Shared experts, quantized experts and multi-GPU abstraction.
- [ ] Synthetic memory/cost tests, then supported real MoE models.

## Phase 6 — Scale tests

- [x] Add exact GLR and TransformerLite parameter-count formulas and allocation-free sizing scripts; illustrative counts are recorded as formulas only, not allocations/training.
- [x] Add small CPU `TransformerLiteModel` reference with learned positions, causal multi-head attention, SwiGLU FFN, exact parameter counter, and causal/gradient tests.
- [x] Add a file-backed CPU TransformerLite training integration example with activation recomputation and v3 checkpoint resume smoke coverage; exact split-run equivalence is not established for this example.
- [ ] Validate scalable dense decoder architecture, tokenizer/data format, and optimized GPU kernels before the training ladder; TransformerLite is an educational single-sequence F32 reference, not a validated 1B design.
- [ ] 10M, 100M, 300M, 500M, 1B stepwise tests with loss stability, tokens/s, memory, and exact resume.
- [ ] Reproducible 20B-token RTX 3060 benchmark protocol.

## Active target

RTX 3060 12GB, 1B dense, 20B tokens, within six hours is a **goal only**. Lower-bound arithmetic and memory examples are in `BENCHMARKS.md`; no claim of achievement until measured on that hardware.

## Milestone execution plan and conservative effort estimate

Snapshot: 2026-12-13 UTC; requested deadline is the weekend of 2026-12-26/27, about 13–14 calendar days away. Estimates are engineering effort, excluding procurement/queue time and repeated hardware runs. Several workstreams can overlap but correctness and GPU debugging are serial dependencies.

| Priority | Remaining work to credible evidence | Estimate | Current state |
|---|---|---:|---|
| 1. CPU correctness | Audit ops/training/checkpoint transactional behavior, run sanitizers and full suite | 8–16 h | Full CPU suite/build/benchmarks/example passed after the model-specific test: 22/22 binaries, 18,641 checks |
| 2. Split-run equivalence | Model + optimizer + scheduler/data cursor + required identity; interruption and mismatch tests | 4–12 h | Deterministic fixed-data TransformerLite+AdamW v3 split run now matches exactly; generic caller-owned RNG/data remains a boundary |
| 3. Language quality | Corpus/license/data controls, proper train/validation/test, baseline/post-training perplexity and repeatable generation | 16–32 h | Tiny project-text character-level CE/generation smoke exists; output is weak and not an independent benchmark |
| 4. CUDA training path | Device Tensor/storage, dispatch, backward/autograd, optimizer, full-state checkpoint integration and tests | 80–160 h | Not implemented; existing files are low-level CUDA prototypes only |
| 5. GPU memory/VRAM | Allocator/lifetime/stream handling, mixed precision/loss scaling, peak accounting, OOM tests | 40–80 h | Not implemented or measurable here |
| 6. Activation recompute/checkpoint optimization | GPU parity, save/recompute policy, actual peak VRAM and time sweeps | 24–48 h | CPU block recomputation exists; GPU behavior unverified |
| 7. Kernel/fusion optimization | Profile-guided GEMM/attention/optimizer kernels, numerical and sanitizer validation | 64–120 h | Current CUDA reference kernels are untuned; no GPU profile exists |
| 8. RTX 3060 benchmark | Repeatable quality-matched throughput/VRAM/RAM/utilization/energy runs | 32–64 h | Requires target GPU, CUDA driver/toolkit, Nsight/Compute Sanitizer and realistic corpus |
| 9. Scale ladder | Stability/resume/quality runs at 10M→100M→300M→500M→1B with measured settings | 40–80 h | No large-model training evidence |
| Documentation/release | Reproduce results and update reports/rollback artifacts | 16–32 h | This milestone's README, BENCHMARK.md and ARCHITECTURE.md are refreshed |

Estimated total: **324–644 focused engineering hours** (about 41–81 eight-hour days; likely more elapsed time because GPU profiling/debugging depends on a target host). Only roughly 9–10 conventional workdays (72–80 h at 8 h/day) fit between now and that weekend, with 13–14 calendar days total. CPU correctness and some evaluation/docs can fit; an integrated, tuned, quality-validated CUDA 1B engine cannot credibly be promised from the current code state and this environment.

## Target interpretation, feasibility and blockers

The requested “about one hour to target quality” does not define the training token budget, corpus, tokenizer, validation metric or quality threshold. Those must be fixed before a quality-matched performance claim is meaningful. If the previous 20B-token target is retained, the arithmetic-only lower bound is about 5.56M tokens/s and 33.3 PFLOP/s for one hour under 6 FLOPs/parameter/token. This is far beyond a credible single RTX 3060 training target even before runtime inefficiencies; the actual rate must be measured and no RTX result exists here.

The illustrative 1.008B TransformerLite sizing formula estimates 10.109 GB for F32 weights+gradients plus its experimental AdamW8bit moments/scales, with one layer of attention probabilities adding 0.250 GiB under block recomputation. That leaves unverified headroom for other activations/workspaces and does not represent a GPU allocation. Current TransformerLite is single-sequence F32 CPU code; it is not an optimized 1B architecture. 12GB fit cannot be inferred from that formula.

Required external resources before GPU stages:
- An RTX 3060 12GB system with known board/driver, adequate host RAM and stable storage.
- A pinned supported CUDA toolkit/compiler and C++ toolchain, plus Nsight Systems/Compute and Compute Sanitizer.
- A defined training dataset/tokenizer with permitted use, held-out test split, numeric quality target and accepted baseline.
- Time to run memory/throughput/stability sweeps; one successful allocation is not enough to establish stable training.

## Next actions (in execution order)

1. Finish full CPU suite/build/benchmarks after TransformerLite v3 equivalence and evaluation harness changes; run sanitizers on touched paths.
2. Strengthen and document held-out text evaluation without overclaiming the tiny character-level smoke; preserve exact split-run fixture and failure cases.
3. When a GPU host is available, compile and test the existing low-level CUDA prototype first; do not start performance tuning before parity/error handling.
4. Integrate device Tensor storage/autograd/optimizer in small CPU+CUDA-parity increments, then implement VRAM/stream-safe allocation and checkpoint restoration.
5. Profile actual target traces; optimize GEMM/attention/fusion/recompute only against correctness, quality and peak-memory gates.
6. Run the same pinned workload on RTX 3060 and scale model/data gradually. Report achieved scale and quality honestly; if the one-hour target misses, report its measured bottleneck rather than relaxing criteria silently.
7. Only after stable benchmarking, add a self-optimization harness for bounded candidate selection and rollback. Automatic kernel generation is not a current milestone deliverable.

The RTX 3060 1B one-hour objective remains **unverified, with low likelihood by this deadline** given the current single-CPU environment and required CUDA integration effort. The estimate is not a declaration that work is complete; GPU-dependent stages remain blocked pending hardware/toolchain access.

## CPU-server-only scope through the requested weekend

No RTX 3060 access is assumed or requested for this plan. From the 2026-12-13 planning date to Dec 26/27, about 9–10 conventional workdays (72–80 h at eight hours/day) remain.

| CPU-only work that can proceed | Remaining estimate | Exit evidence |
|---|---:|---|
| Broader CPU operator/training/checkpoint audit, full sanitizers and edge cases | 6–12 h | Full CPU suite passes; TransformerLite and Tensor ASan suites pass; broad randomized/operator audit remains |
| Memory accounting and CPU allocation/temporary profiling | 2–6 h | Live/peak reset edge and zero-size accounting tests pass; broader RSS vs. tracked-byte profiling remains |
| Activation-recompute CPU time/memory policy and checkpoint boundary tests | 6–12 h | Gradient parity and small CPU sweep exist; repeated shapes/variance and policy work remain |
| Checkpoint application-state and interrupted/resumed training cases | 4–8 h | Fixed-fixture exact split run and corpus mismatch rejection exist; broader application-state cases remain |
| Text-quality evaluation harness and stronger local held-out evaluation | 12–20 h | Baseline/post CE and generation smoke exist; corpus quality, cleaner holdout and repeatability remain |
| CPU references for low-level CUDA semantics and future-host automation | 1–3 h | CPU attention oracle and future-host scripts exist; only CPU/static checks possible here |
| Documentation/reproducibility handoff | 1–2 h | Required docs synchronized; final review and runbook polish remain |

This is **32–63 focused hours** from the current state. A realistic weekend target is a 32–55 hour subset: finish correctness/sanitizer coverage, improve checkpoint and memory edge cases, gather repeated CPU recompute/throughput baselines, and strengthen the available text evaluation harness. The upper end has limited contingency within about 72–80 conventional work hours. Scope should be cut before test validity or measurement honesty. We should not use the CPU-only deadline to imply the CUDA stages are complete.

## GPU-dependent follow-up (deferred, no hardware request)

The following remain separately blocked by current code/toolchain/device state, not part of the CPU-only weekend promise: CUDA compilation/runtime validation, device Tensor/autograd/optimizer integration, mixed-precision training, device allocator and stream lifetime correctness, GPU checkpoint continuation, model-scale VRAM sweeps, utilization/throughput measurement, and actual 10M→1B RTX 3060 quality/stability scaling. `make cuda-validate` and `scripts/gpu_run_capture.sh` are prepared for a future environment but correctly refuse or report no execution when required tools/devices are absent. CUDA compilation is currently **not performed**, GPU tests are **not run**, and there is no CUDA training implementation to benchmark.

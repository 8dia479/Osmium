# Osmium Roadmap — 1B Training and Obsidian

Status is grounded in code/tests on branch `arena/d133ffb1-osmium`; CPU validation must not be presented as GPU validation.

## Phase 1 — Existing engine stability (partially complete; CPU baseline)

- [x] C++17 build and 21 current CPU test suites pass (`make test`, including Safetensors F16/BF16, causal attention, TransformerLite, and experimental AdamW8bit coverage).
- [x] CPU F32 tensor/autograd, ops, basic SGD/AdamW, model/checkpoint, data streaming, gradient accumulation, activation checkpoint prototype, 2-process TCP distributed reference.
- [x] Safetensors F32 support plus explicit F16/BF16 export and import-to-F32 (including mmap reader); minimal GGUF v3 F32 reader/writer, with explicit limits.
- [x] Tensor shape multiplication/contiguous-stride overflow checks; malformed checkpoint bounds and transactional load hardening, covered by CPU tests.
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

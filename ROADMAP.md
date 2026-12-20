# Osmium Roadmap — 1B Training and Obsidian

Status is grounded in code/tests on branch `arena/d133ffb1-osmium`; CPU validation must not be presented as GPU validation.

## Phase 1 — Existing engine stability (partially complete; CPU baseline)

- [x] C++17 build and 18 current CPU test suites pass (`make test` at current work in progress).
- [x] CPU F32 tensor/autograd, ops, basic SGD/AdamW, model/checkpoint, data streaming, gradient accumulation, activation checkpoint prototype, 2-process TCP distributed reference.
- [x] Safetensors hardening and minimal GGUF v3 F32 reader/writer, with explicit limited support.
- [x] Tensor shape multiplication/contiguous-stride overflow checks added; malformed checkpoint bounds and transactional load hardening added (tests pending final full run).
- [x] Version-2 checkpoints serialize SGD momentum and AdamW moments/hyperparameters; split-run tests match uninterrupted parameter updates.
- [ ] Scheduler state, generic data cursor and RNG state included in checkpoints; exact arbitrary mid-epoch resume.
- [ ] More finite-difference gradchecks and randomized differential/numerical tests for all ops.
- [ ] Continuous performance regression baselines and CI integration.

## Phase 2 — GPU backend (not implemented)

- [ ] CUDA device memory/storage and tensor transfers.
- [ ] CUDA matmul/elementwise/reduction; backward/autograd and optimizer path.
- [ ] FP32/FP16/BF16 with tested numerical parity and Tensor Core kernels.
- [ ] Backend capability probing and CPU fallback that is explicit and tested.
- [ ] RTX 3060 build, correctness, memory, and throughput validation.

CPU-only prep exists: `scripts/gpu_probe.sh`, `benchmarks/estimate_training.py`. There is no CUDA compiler or GPU in current sandbox; no CUDA success claim.

## Phase 3 — Training optimization (partially prototyped)

- [x] Gradient accumulation, microbatching, activation recompute prototype, mmap text input, gradient clipping, basic LR schedulers.
- [ ] Verified fused optimizers/kernels, mixed precision, memory-efficient attention, optimizer offload.
- [ ] Separate memory accounting for host allocations, CUDA allocations, activations, optimizer states, and data buffers.
- [ ] A robust training-state checkpoint (model + optimizer + scheduler + data cursor + RNG) and exact resume test.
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

- [x] Add exact GLR parameter-count formula and allocation-free sizing script; a 980,783,616-parameter shape config is now recorded (formula only).
- [ ] Define/validate scalable dense decoder architecture and tokenizer/data format before training ladder.
- [ ] 10M, 100M, 300M, 500M, 1B stepwise tests with loss stability, tokens/s, memory, and exact resume.
- [ ] Reproducible 20B-token RTX 3060 benchmark protocol.

## Active target

RTX 3060 12GB, 1B dense, 20B tokens, within six hours is a **goal only**. Lower-bound arithmetic and memory examples are in `BENCHMARKS.md`; no claim of achievement until measured on that hardware.

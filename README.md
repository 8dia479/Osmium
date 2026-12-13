# Osmium

Osmium is an independent AI training and runtime project (Phase 1 foundation). It is **not** based on TinyTrain or previous projects.

This repository currently contains a working Phase 1 baseline:
- Core tensor system (CPU, f32)
- Dynamic autograd (reverse-mode)
- CPU backend (reference)
- Minimal model architecture components (Linear, Embedding, RMSNorm, GLR block)
- Training loop (SGD/AdamW, cross-entropy, checkpoint save/load)
- Runtime inference path
- Tests and an end-to-end tiny training+inference example

## What Works Now (verified)

- Small MLP trained from scratch on XOR (loss 0.724 -> 0.00096, 400 steps) with correct inference.
- Checkpoint save/load roundtrip preserves inference results.
- GLR (Gated Linear Recurrent) block forward/backward works; tiny GLR LM trains on a toy sequence task.
- 6 test suites / 31 tests / 306 checks pass.

See `TEST_REPORT.md` for actual outputs.

## What Is Not Implemented Yet

- Real Vulkan/CUDA/ROCm kernels (Vulkan backend is a skeleton, reported unavailable)
- f16/bf16/int8 compute paths
- Real large-model loader (GGUF/safetensors)
- Distributed/multi-device training
- Production-grade memory planner / mmap / layer streaming
- Full parallel-scan GLR training kernel (current GLR is correct but small-scale reference form)

## Quick Start

```bash
make test
./build/bin/osmium_train_tiny
```

See `BUILD_GUIDE.md`.

## Repository Layout

```text
Osmium/
  core/         # tensor, dtype, shape, device, backend interface, ops/autograd support
  backend/      # cpu backend + vulkan skeleton
  memory/       # memory stats/tracking
  architecture/ # model modules (Linear/Embedding/RMSNorm/GLR/TinyMLP)
  training/     # optimizer, checkpoint
  runtime/      # inference runtime
  tests/        # C++ tests
  examples/     # end-to-end demos
  benchmarks/   # (placeholder for Phase 1+)
  docs/         # phase research docs (Phase 0)
```

## Key Documents

- `ARCHITECTURE.md` — architecture candidates and selected GLR design
- `TRAINING_ENGINE.md` — training/autograd/checkpoint design
- `RUNTIME_ENGINE.md` — runtime/inference design
- `BACKEND_DESIGN.md` — backend abstraction and roadmap
- `MEMORY_DESIGN.md` — memory model and future plan
- `BUILD_GUIDE.md` — build/test commands
- `TEST_REPORT.md` — actual test and demo results
- `ROADMAP.md` — next steps

## Phase 0 Research

Phase 0 hardware research (Flip6/Adreno 750 vs RTX 3060, Android AI compute, universal backend) is included in:
- `HARDWARE_OVERVIEW.md`
- `FLIP6_GPU_ANALYSIS.md`
- `RTX3060_ANALYSIS.md`
- `GPU_COMPARISON.md`
- `ANDROID_AI_COMPUTE.md`
- `UNIVERSAL_BACKEND_RESEARCH.md`
- `HARDWARE_RESEARCH_SUMMARY.md`

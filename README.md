# Osmium

Osmium is an experimental AI training runtime. This repository currently provides a **CPU F32 reference training stack**, checkpoint/data utilities, architecture prototypes and a low-level CUDA kernel prototype. It is not yet a CUDA training engine and has no verified large-model or RTX 3060 result.

## Current verified status (2026-12-13)

- C++17 CPU build and **22 CPU test binaries** passed in the latest full run; latest test totals are tracked in [`TEST_REPORT.md`](TEST_REPORT.md).
- CPU F32 Tensor/autograd, SGD/AdamW, experimental CPU AdamW8bit state, streaming character data, model/checkpoint formats v1–v3, and small GLR/TransformerLite references exist.
- A deterministic fixed-data TransformerLite + activation-recomputation + AdamW split-run test now restores v3 model/optimizer state and matches every parameter/logit exactly on that fixture.
- A tiny character-level held-out text smoke reduced validation CE from 4.97745 to 3.27792 in 120 CPU updates, but its generated sample remains garbled. This is not a general language-quality result.
- **CUDA training is not implemented or tested.** Existing CUDA files are low-level prototype kernels only; Tensor storage, autograd, optimizer and training do not dispatch to CUDA. This sandbox has no `nvcc` or NVIDIA GPU.
- The target—1B parameters trained to a defined quality in about one hour on RTX 3060 12GB—is **not achieved or validated**. The quality threshold and token budget must be specified. If the earlier 20B-token scale is retained, arithmetic alone requires about 5.56M tokens/s and 33.3 PFLOP/s for one hour, before overhead; see [`BENCHMARK.md`](BENCHMARK.md).

The checked-in CPU measurements, estimates and limitations are separated in [`BENCHMARK.md`](BENCHMARK.md) and [`BENCHMARKS.md`](BENCHMARKS.md). Never treat estimates as measured VRAM/performance.

## Build and test (CPU)

```sh
make -j2 all
make test
make -j2 benchmarks
make -j2 build/bin/train_transformer_streaming
# On a CUDA-toolkit host: compile/probe/test/benchmark the low-level CUDA prototype
make cuda-validate
# Once a GPU training executable exists, collect utilization/VRAM samples:
scripts/gpu_run_capture.sh build/gpu-run ./build/bin/your_gpu_training_binary --config ...
```

The small file-backed TransformerLite training/evaluation example accepts a local text corpus and can resume from a v3 checkpoint:

```sh
./build/bin/train_transformer_streaming \
  --corpus ./my_text.txt \
  --checkpoint /tmp/osmium_transformer.ckpt \
  --steps 120 --seq-len 32
./build/bin/train_transformer_streaming \
  --corpus ./my_text.txt \
  --checkpoint /tmp/osmium_transformer.ckpt \
  --steps 40 --seq-len 32 --resume
```

The example reports contiguous-tail character-level validation CE before/after training, a greedy sample, update-only and end-to-end loop CPU throughput (the latter includes periodic validation/checkpoint I/O), peak process RSS and tracked Tensor bytes. It is intended for small CPU integration experiments, not a production LM recipe. Resume rejects a changed corpus/config identity; exact split-run is verified separately by a fixed deterministic unit fixture, not asserted for all external sampling/RNG setups.

## Main documents

- [`ARCHITECTURE.md`](ARCHITECTURE.md) — current code structure, data flow, CPU and CUDA boundaries.
- [`TRAINING_ENGINE.md`](TRAINING_ENGINE.md) — training, autograd and checkpoint behavior.
- [`BENCHMARK.md`](BENCHMARK.md) — this milestone's measured CPU smoke, estimates, constraints and empty GPU evidence boundary.
- [`BENCHMARKS.md`](BENCHMARKS.md) — historical CPU measurements and formula-based estimates.
- [`TEST_REPORT.md`](TEST_REPORT.md) — test commands/results and CUDA status.
- [`ROADMAP.md`](ROADMAP.md) — remaining work, conservative schedule and risk assessment.
- [`CUDA_BACKEND.md`](CUDA_BACKEND.md) — low-level prototype limitations and expected CUDA-host steps.
- [`OBSIDIAN.md`](OBSIDIAN.md) — separate quantization research prototype status.

## Milestone schedule estimate

From 2026-12-13 to the 2026-12-26/27 weekend there are about 13–14 calendar days. The remaining work to a credible 1B RTX 3060 training result is estimated at **roughly 324–644 engineering hours**, with substantial overlap and hardware iteration; that exceeds the remaining calendar window for one engineer. The separately estimated remaining CPU-server-only work through that weekend is **32–63 hours**; a 32–55 hour subset focused on correctness, memory accounting, checkpointing and a repeatable CPU evaluation harness is the realistic target within about 72–80 conventional work hours. GPU-dependent work is a separate follow-up, not requested from the current environment. The one-hour quality objective still needs a numeric quality target and agreed data/token budget.

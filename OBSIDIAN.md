# Obsidian — research status

## Status (CPU prototype, not a release format)

Implemented in `core/obsidian.hpp/.cpp`: adaptive, symmetric, per-group scalar quantization for CPU research.

- Groups use configurable fixed element counts (default 64).
- Candidate signed widths default to 2, 3, 4, 6, and 8 bits; signed values are bit-packed (including non-byte-aligned widths). The asymmetric most-negative code is intentionally unused to retain symmetric scales.
- Each group stores a float scale. The encoder chooses the smallest configured width whose measured group RMSE is no greater than `max_relative_rmse * group_RMS`; if no candidate passes, it uses the largest width.
- `decompress` validates metadata and reconstructs F32. `matvec` decodes packed weights on the fly and accumulates in CPU F64 before returning F32.
- No learned codebooks, residual coding, layer importance search, file serialization, GPU kernel, CUDA/Vulkan integration, model loader, perplexity evaluation, or MoE support is implemented.

This is an experiment, **not the completed Obsidian algorithm**. It makes no lossless-quality claim and is not yet directly GPU executable.

## Reproducible synthetic microbenchmark

Command:

```sh
make -j2 build/bin/bench_obsidian
./build/bin/bench_obsidian
```

Environment: x86_64 Intel Xeon sandbox, g++ 12.2, 2 vCPUs, 3.8 GiB RAM; CPU only. No model/dataset. Seed is fixed in code. It reports single-run wall time, payload bytes, in-memory group metadata, MSE/max error and matvec output error. Timings are preliminary and noisy; they are not a model-quality benchmark.

Recorded run with group_size=128 and relative RMSE limit 0.035:

| Shape | Chosen widths | Packed payload | In-memory size estimate | Ratio vs FP32 | MSE | Max abs error | Packed matvec vs FP32 matvec |
|---|---|---:|---:|---:|---:|---:|---:|
| 256x256 | 6-bit 64,128 values; 8-bit 1,408 | 49,504 B | 69,984 B | 3.75x | 2.6907e-7 | 0.001262 | 1.413 ms vs 0.221 ms |
| 1024x1024 | 6-bit 1,029,888 values; 8-bit 18,688 | 791,104 B | 1,118,784 B | 3.75x | 2.7188e-7 | 0.001382 | 15.893 ms vs 2.967 ms |

Comparison on the **same synthetic Gaussian weights** with existing symmetric per-tensor packed INT4:
- 256x256: INT4 MSE 1.0940e-5, bytes 32,776; Obsidian prototype MSE is lower but its in-memory estimate is 69,984 B (larger than INT4).
- 1024x1024: INT4 MSE 1.7436e-5, bytes 524,296; Obsidian prototype in-memory estimate is 1,118,784 B (larger than INT4).

Interpretation: this first prototype demonstrates a working variable-width bitstream and group-adaptive selection, but **does not meet the compression objective** on this run. It is slower than FP32 matvec due to scalar bit extraction, and actual memory ratio includes 40-byte `GroupMeta` objects per group (implementation estimate, not a serialized-file size). There is no GPU result.

## Quality gate before any model claim

Still required: real supported model weights; calibration data separate from evaluation; held-out perplexity and task accuracy; generated-text comparison; actual serialized bytes; peak host/GPU memory; compression/decompression throughput; actual GPU kernel timing; repeatable reference-vs-compressed inference. No model quality result has been measured here.

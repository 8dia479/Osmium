# Obsidian — research status

## Status (CPU prototype, not a release format)

Implemented in `core/obsidian.hpp/.cpp`: adaptive, symmetric, per-group scalar quantization for CPU research.

- Groups use configurable fixed element counts (default 64).
- Candidate signed widths default to 2, 3, 4, 6, and 8 bits; signed values are bit-packed (including non-byte-aligned widths). The asymmetric most-negative code is intentionally unused to retain symmetric scales.
- Each group stores a float scale. The encoder chooses the smallest configured width whose measured group RMSE is no greater than `max_relative_rmse * group_RMS`; if no candidate passes, it uses the largest width.
- `decompress` validates metadata and reconstructs F32. `matvec` decodes packed weights on the fly and accumulates in CPU F64 before returning F32.
- Added compact `OBQ1` serialization: little-endian dimensions, one byte bit width + F32 scale per group, packed payload and FNV-1a checksum. Group offsets/counts and RMSE are derived/omitted. This improves storage relative to the earlier in-memory `GroupMeta` accounting but is still not competitive with INT4 in the current results.
- No learned codebooks, residual coding, layer importance search, model loader, GPU kernel, CUDA/Vulkan integration, perplexity evaluation, or MoE support is implemented.

This is an experiment, **not the completed Obsidian algorithm**. It makes no lossless-quality claim and is not directly GPU executable.

## Reproducible synthetic microbenchmark

Command:

```sh
make -j2 build/bin/bench_obsidian
./build/bin/bench_obsidian
```

Environment: x86_64 Intel Xeon sandbox, g++ 12.2, 2 vCPUs, 3.8 GiB RAM; CPU only. No model/dataset. Seed is fixed in code. It reports single-run wall time, packed payload bytes, actual compact serialized bytes, in-memory group metadata estimate, MSE/max error and matvec output error. Timings are preliminary and noisy; they are not a model-quality benchmark.

Recorded run with group_size=128 and relative RMSE limit 0.035:

| Shape | Chosen widths | Packed payload | OBQ1 serialized | Ratio vs FP32 serialized | MSE | Max abs error | Packed matvec vs FP32 matvec |
|---|---|---:|---:|---:|---:|---:|---:|
| 256x256 | 6-bit 64,128 values; 8-bit 1,408 | 49,504 B | 52,124 B | 5.03x | 2.6907e-7 | 0.001262 | 0.988 ms vs 0.180 ms |
| 1024x1024 | 6-bit 1,029,888 values; 8-bit 18,688 | 791,104 B | 832,124 B | 5.04x | 2.7188e-7 | 0.001382 | 15.889 ms vs 2.914 ms |

Existing symmetric packed INT4 comparison on the same synthetic Gaussian weights:
- 256x256: INT4 MSE 1.0940e-5 / 32,776 B; Obsidian OBQ1 is 52,124 B (larger).
- 1024x1024: INT4 MSE 1.7436e-5 / 524,296 B; Obsidian OBQ1 is 832,124 B (larger).

Interpretation: group-adaptive selection plus compact serialization works and achieves lower MSE on this synthetic input, but the format is **less compressed than existing INT4** and packed decode is substantially slower than FP32. It therefore does not yet meet the compression or runtime objective. This is not a Q2 comparison, and lower synthetic MSE does not establish model quality.

## Quality gate before any model claim

Still required: real supported model weights; calibration data separate from evaluation; held-out perplexity and task accuracy; generated-text comparison; actual serialized bytes; peak host/GPU memory; compression/decompression throughput; actual GPU kernel timing; repeatable reference-vs-compressed inference. No model quality result has been measured here.

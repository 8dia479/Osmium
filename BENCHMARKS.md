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

For the illustrative configuration vocab=32,000, dim=1,536, hidden=6,144, layers=22, the exact current GLR tensor-shape formula yields **980,783,616 parameters**. F32 weights alone are 3.923 GB decimal; a basic FP32 Adam weight+gradient+two-moment estimate is 15.693 GB before activations. The script does not instantiate or train this model. This GLR architecture is the repository's recurrent reference model, not evidence of a validated Transformer or a 1B training path.

## 1B / 20B-token / six-hour target arithmetic

Command: `./benchmarks/estimate_training.py` (Python 3 standard library only). Defaults: 1,000,000,000 parameters, 20,000,000,000 tokens, six hours.

- Required average token rate: **925,926 tokens/s**.
- Dense training arithmetic lower-bound assumption: approximately `6 * parameter_count * token_count` FLOPs; result **1.2e20 FLOPs**.
- Required sustained compute under that assumption: **5.56e15 FLOP/s**.
- FP32 weights + FP32 gradients + two FP32 Adam moments: **16 GB decimal**, before activations/workspaces.
- BF16 weights + BF16 gradients + FP32 Adam moments: **12 GB decimal**, before activations/workspaces.

These are transparent order-of-magnitude arithmetic estimates, not measured hardware performance, and exclude attention overhead, data movement, optimizer math, framework inefficiency, checkpointing, communication, and activation memory. The 6-hour RTX 3060 goal remains **unverified and not demonstrated**; the optimizer-state lower bounds alone illustrate the need for a designed memory strategy on a 12 GB card.

## Existing CPU training smoke (small, not 1B)

See `AUTONOMOUS_PROGRESS.md` Mission 4 section for the exact small character model run: file-backed 19,550-byte synthetic/local corpus, 3,840 training tokens, 120 steps, final train loss 0.62347, validation loss 0.83174, about 2,662 tokens/s, peak process RSS about 6.9 MiB. This is a pipeline smoke test only, not a scaling or quality result.

## Quantization

`make -j2 build/bin/bench_quant && ./build/bin/bench_quant` compares CPU FP32 matmul with current INT8/INT4 reference paths over several synthetic sizes. INT4 weights are packed for storage but nibbles are unpacked for arithmetic; no specialized kernel/acceleration claim. Detailed metrics are recorded in `AUTONOMOUS_PROGRESS.md`.

## Obsidian prototype

`make -j2 build/bin/bench_obsidian && ./build/bin/bench_obsidian`. Synthetic Gaussian data only. Results and limitations are in `OBSIDIAN.md`; current compact serialized adaptive prototype is slower and larger than existing INT4 in the measured case.

## Optional CUDA operation benchmark / monitoring (not run here)

On a CUDA toolkit + GPU host: `make cuda-probe`, `make cuda-test`, `make cuda-bench`; use `bash scripts/gpu_monitor.sh 1 20` concurrently for utilization/VRAM samples. CUDA benchmark is a naive F32 kernel and explicitly reports no Tensor Core use. The sources are not CUDA-compiled or GPU-validated in this sandbox. An estimate based on measured sustained FLOP/s is available via `./benchmarks/estimate_gpu_training.py --params ... --tokens ... --sustained-tflops ...`; it is an idealized compute estimate, not a training measurement.

## Future RTX 3060 validation checklist

Before reporting a GPU result, capture: GPU model/VRAM/driver, CUDA toolkit/compiler, code commit, model/config/parameter count, tokenizer, exact corpus + token count + split, precision, optimizer, sequence/batch/accumulation, wall time, tokens/s, peak VRAM/RAM, validation loss/perplexity, and checkpoint-resume verification. Run `scripts/gpu_probe.sh` first. No GPU measurement in this document substitutes for that test.

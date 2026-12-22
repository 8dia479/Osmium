# Test Report — Mission 2 (CPU verified; CUDA unverified)

## Repository/build context

- Branch: `arena/d133ffb1-osmium`
- Pre-mission HEAD verified against origin: `6049fb66457bbe9d2e9f857b3e8a3b4f22e1ed4c`.
- Environment: x86_64 Debian sandbox, Intel Xeon @ 2.60GHz, 2 vCPUs, 3.8 GiB RAM, g++ 12.2, C++17.
- `nvcc`, `nvidia-smi`, CUDA device nodes, Vulkan tools and `/dev/dri` are absent.

## Final CPU verification

Commands:

```sh
make clean
make -j2 all
make test
make -j2 benchmarks
make -j2 build/bin/train_streaming
```

Results: latest full CPU verification on 2026-12-13 — `make -j2 all && make test && make -j2 benchmarks && make -j2 build/bin/train_transformer_streaming && python3 -m py_compile benchmarks/estimate_training.py benchmarks/estimate_transformer_memory.py && git diff --check` — passed: **22/22 test binaries, 18,641 checks, zero failures**. Benchmarks and streaming example built; Python estimator syntax checks and `bash -n` for GPU helper scripts passed. `make cuda` and `scripts/cuda_validate.sh` were attempted separately; both correctly report missing `nvcc`, so no CUDA compilation or GPU result is claimed.

| Suite | Tests | Checks |
|---|---:|---:|
| test_attention | 3/3 | 48 |
| test_autograd | 6/6 | 37 |
| test_cuda_reference | 3/3 | 14 |
| test_checkpoint | 12/12 | 1,330 |
| test_checkpointing | 3/3 | 42 |
| test_data | 2/2 | 8 |
| test_distributed | 3/3 | 104 |
| test_gguf | 6/6 | 32 |
| test_glr | 4/4 | 147 |
| test_grad_accum | 1/1 | 42 |
| test_layer_stream | 1/1 | 68 |
| test_low_precision | 4/4 | 28 |
| test_obsidian | 6/6 | 28 |
| test_ops | 10/10 | 35 |
| test_quant | 7/7 | 31 |
| test_safetensors | 7/7 | 148 |
| test_streaming_loader | 2/2 | 14,871 |
| test_tensor | 7/7 | 45 |
| test_trainer | 7/7 | 89 |
| test_training | 5/5 | 1,052 |
| test_training_utils | 3/3 | 208 |
| test_transformer | 7/7 | 234 |

TransformerLite v3 split-run coverage uses activation recomputation, fixed sequence order and AdamW: a six-update uninterrupted run is compared to a three-update checkpoint plus fresh-model/optimizer restore and three further updates. The test verifies v3 cursor/global step, exact serialized AdamW state, every final parameter and logits; this deterministic fixture matches exactly. The complete 7-test TransformerLite suite also passed an AddressSanitizer build (`ASAN_OPTIONS=abort_on_error=1:detect_leaks=0`) with no invalid-access report. It does not establish exact replay for arbitrary caller-controlled sampler/RNG/backend state.

`test_tensor` additionally verifies that MemoryManager reset preserves live bytes/allocations as the new peak baseline, does not underflow when pre-reset storage is freed later, and does not count zero-sized tensor storage. This suite passed an AddressSanitizer build (`ASAN_OPTIONS=abort_on_error=1:detect_leaks=0`) with 7/7 tests and no invalid-access report.

Checkpoint-specific coverage also includes v1/v2 compatibility, v3 scheduler/optimizer/model/data/RNG/scaler-state round trip, partial accumulated gradients, deterministic AdamW and SGD split-run equivalence, parameter-order mismatch rejection, dataset/order/config requirements rejected before parameter mutation, concurrent writers leaving one complete checkpoint, checksum corruption, truncation, failed replacement preserving the prior target, and a leftover partial `.tmp` file that does not replace the committed target. Writers use unique same-directory `mkstemp` files before atomic rename. `Trainer` tests also perform a split run with deliberately different optimizer/scheduler constructor settings, load checkpoint state under matching external identity requirements, resume from `next_step_index()`, and match uninterrupted parameters exactly.

## TransformerLite streaming-training integration smoke

Built `make -j2 build/bin/train_transformer_streaming`, then ran two separate invocations against the same temporary corpus/checkpoint (`--seq-len 8`, two training steps followed by `--resume` for one step). The first process saved v3 state at step 2 with cursor 16; the second restored step 2/cursor 16 and saved step 3/cursor 24. Both invocations completed forward/backward, AdamW updates, validation, and checkpoint save. A resume attempt using a changed corpus was rejected (exit 3) by the dataset-identity requirement. This demonstrates basic fresh-process pipeline integration and mismatch rejection only; it does not prove uninterrupted-vs-resumed equivalence, universal replay, language quality, or GPU behavior. The synthetic repeated corpus was local and small.

## Small held-out language-model smoke (CPU only)

`train_transformer_streaming` reports contiguous-tail validation CE before/after training, a greedy continuation from a validation-tail prompt, update-only and loop timings/throughput, peak process RSS and tracked Tensor bytes. Reproduction and exact outputs are in `BENCHMARK.md`. On concatenated local README/engine/roadmap text (16,415 bytes), tiny char-level TransformerLite validation CE changed 4.97745 → 3.27792 over 120 updates/3,840 tokens; update-only throughput was 3,672 tok/s and loop throughput including periodic evaluation/checkpointing was 2,053 tok/s. Generated text remained garbled. This is a local smoke/evaluation harness, not an independent language-quality benchmark or target-quality result.

## CUDA verification status

`make cuda` was attempted and failed as expected:

```text
nvcc -std=c++17 -O2 -I. -c backend/cuda/cuda_kernels.cu -o build/obj/cuda/cuda_kernels.o
make: nvcc: No such file or directory
```

This is an environment blocker, not a passing CUDA test. CUDA source files and tests are excluded from default builds. **No CUDA compilation, GPU unit test, numerical parity, leak test, utilization, VRAM, Tensor Core, RTX 3060, or GPU training result is claimed.** See `CUDA_BACKEND.md` for the implementation boundary and commands for a CUDA host.

## Full-state checkpoint v3 CPU experiment

Commands: `./build/bin/train_streaming`, then `./build/bin/train_streaming --resume --ckpt /tmp/osmium_stream_train.ckpt --log /tmp/osmium_stream_train_resume.log`.

The deterministic, tiny local byte corpus experiment writes v3 model + AdamW state + dataset fingerprint/order + training config + CPU RNG serialization + scaler metadata + step/epoch/cursor. One run reached step 120 (validation loss 0.83174); resumed run loaded v3 at step 120 and continued to step 240 (step-240 validation loss 0.57275). Full-state reload was confirmed at both endpoints. CPU overall throughput in the final rerun was about 2,171 tokens/s initial invocation and 2,126 tokens/s resumed invocation, peak RSS about 8,320 KB / 8,244 KB, peak tracked tensor bytes 1,306,892. These numbers describe a small CPU smoke test only, not model scale or quality.

## Obsidian compact format benchmark

Command: `make -j2 build/bin/bench_obsidian && ./build/bin/bench_obsidian`.

Synthetic Gaussian weights only; no real model or quality evaluation. Current OBQ1 compact serialized sizes: 52,124 B for 256² and 832,124 B for 1024², versus existing per-tensor INT4 at 32,776 B / 524,296 B. Adaptive prototype MSE is lower for these samples but the output is larger and packed CPU matvec slower than FP32. See `OBSIDIAN.md` for details.

## Quantization follow-up (CPU reference only)

`QuantizedLinear` now retains packed INT4 weights and performs integer accumulation before dequantizing outputs to F32. Latest `bench_quant` results and the small initialized-GLR per-tensor/per-channel/INT4 weight-only report are recorded in `BENCHMARKS.md`. The scalar INT4 path is slower than F32 in the measured cases, and the layer-wise report is on untrained initialized weights; neither establishes trained-model quality. No SIMD/GPU kernel or INT4 acceleration is claimed.

## 1B target status

`./benchmarks/estimate_glr_model.py` reports a formula-only 980,783,616-parameter GLR shape at vocab 32k, dim 1536, hidden 6144, 22 layers; it does not instantiate or train this model. The 1B/20B-token/6-hour RTX 3060 goal remains **unverified and not achieved**. CPU results do not substitute for GPU validation.

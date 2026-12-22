# Osmium milestone benchmark report

**Snapshot date:** 2026-12-13 UTC. **Target weekend:** 2026-12-26/27 (13–14 calendar days from this snapshot).

## Environment and evidence boundary

- Sandbox: x86_64 Intel Xeon, 2 vCPUs, 3.8 GiB RAM; g++ 12.2, C++17, `-O2`.
- CUDA toolkit, `nvcc`, `nvidia-smi`, NVIDIA device nodes and GPU are absent. **No CUDA source was compiled or run. No GPU, VRAM, utilization, RTX 3060 or Tensor Core result is available.**
- CPU timings below are local smoke measurements; they are not target-device performance and must not be extrapolated to a 1B model.

## CPU correctness and checkpoint evidence

Reproduce the repository suite with `make -j2 all && make test`. Latest full CPU run after the memory-tracker fix, CUDA CPU-reference test, TransformerLite v3 split-run test and evaluation-harness changes: **22/22 binaries passed, 18,641 checks**. The targeted TransformerLite suite is 7/7 tests, 234 checks.

The new `transformer_lite_v3_split_run_restores_model_and_adamw_exactly` test uses a fixed six-example token sequence, two-layer CPU TransformerLite with activation recomputation, AdamW, and v3 checkpoint save/load after update 3. It checks restored cursor/global step, full serialized optimizer state, every final parameter, and final logits. **All matched exactly (maximum parameter difference 0.0) for this deterministic fixture.** It does not establish exact replay for randomized sampling, external data sources, CUDA/scaler state or arbitrary application state.

Existing independent coverage also includes AdamW/SGD and `Trainer` split-run equivalence, checkpoint corruption/truncation handling, dataset/order/config mismatch rejection before model mutation, model-only TransformerLite checkpoint logits, and activation-recompute gradient parity. See `TEST_REPORT.md` for the suite inventory.

## Small held-out text and generation smoke

Reproduce the latest small CPU run:

```sh
make -j2 build/bin/train_transformer_streaming
cat README.md TRAINING_ENGINE.md ROADMAP.md > /tmp/osmium_project_text.txt
./build/bin/train_transformer_streaming \
  --corpus /tmp/osmium_project_text.txt \
  --checkpoint /tmp/osmium_project_eval.ckpt \
  --steps 120 --seq-len 32
```

This makes a contiguous 90/10 byte split, character tokenizer, 95,296-parameter two-layer TransformerLite (`dim=64`, `hidden=128`, four heads), batch 1, AdamW at 0.002, block recomputation enabled. The held-out prompt is taken from the validation tail; validation CE is measured before and after updates.

| Metric | Observed |
|---|---:|
| Baseline contiguous-tail validation CE | 4.97745 |
| Final contiguous-tail validation CE | 3.27792 |
| Training updates / tokens | 120 / 3,840 |
| Loop wall time (includes 12 validation passes and periodic checkpoint I/O) | 1.87035 s |
| Update-only time (excludes validation/checkpoint and batch loading) | 1.04563 s |
| Loop throughput (includes periodic validation/checkpoint) | 2,053.09 tokens/s |
| Update-only throughput | 3,672.42 tokens/s |
| Mean forward / backward / optimizer time per update | 1.89250 / 6.13403 / 0.67417 ms |
| Process peak RSS | 22,576 KiB |
| Tracked Tensor peak | 1,177,612 B |

Greedy sample before training: `s existing INT4 in total in-memo55iX5555555X555555>+XF5555}4&+w4+444444444444444`

Greedy sample after training: `s existing INT4 in total in-memononen tens t t on ren ten r oreren renen ren ren`

The sample becomes more text-like but remains visibly garbled. This is repository documentation as a tiny domain corpus, a single contiguous split, and a short character-level run; it is **not** an independent language benchmark, validated quality target, statistically controlled comparison, or evidence of useful general generation. CE reduction on this split alone does not show the requested target quality. The benchmark records CPU RSS and tracked tensor storage, not GPU memory.

## Existing CPU architecture and optimization measurements

The existing `BENCHMARKS.md` records prior CPU-only results: tiny GLR/TransformerLite architecture comparison, context sweep, checkpointing memory/time comparison, AdamW8bit optimizer-state/timing prototype, quantization, and the formula-only 1B memory estimator. Key constraints:

- TransformerLite is single-sequence, F32 CPU reference code; current model lacks batching, KV cache, optimized attention and CUDA dispatch.
- Latest repeated `bench_arch` run: activation recomputation reduced *tracked Tensor* peak by 35.5% (3,509,772 to 2,264,588 B); six-step mean time was 23.734 ms without vs. 29.714 ms with recomputation (+25.2% in this noisy CPU run). This is not GPU VRAM evidence.
- AdamW8bit moment storage is a CPU prototype; it does not reduce parameter/gradient storage and ran about 2.13x slower than FP32 AdamW in one scalar CPU benchmark.

## CUDA attention CPU oracle

Added a header-only CPU reference for the low-level CUDA module's *noncausal* scaled attention layout `[B,H,S,D]`; the existing `ops::causal_multihead_attention` is intentionally not substituted because its mask semantics differ. The shared oracle is now included by the future CUDA parity test and is independently compiled/tested on CPU for head/batch layout, stable softmax, noncausal semantics, invalid input and dimension overflow. Targeted `test_cuda_reference` passed 3/3, 14 checks. This validates the oracle only, not CUDA code.

## One-hour feasibility arithmetic (not a device benchmark)

For the earlier specified scale of 1B trainable parameters and 20B tokens, the existing transparent estimator gives:

- Required average rate in one hour: **5.56 million tokens/s**.
- Dense decoder arithmetic at the common approximate `6 * params * tokens` rule: **1.2e20 FLOPs**, or **33.3 PFLOP/s sustained for an hour**, before attention overhead, data movement, optimizer work, recomputation, checkpoint I/O and inefficiency.
- F32 weights + gradients + two F32 Adam moments: **16 GB decimal**, before activations/workspaces. The formula-only TransformerLite configuration estimates F32 weights+gradients plus its experimental INT8 Adam moments/scales at 10.109 GB, and one layer's saved-attention probabilities at 0.250 GiB under block recomputation. This leaves little/unproven headroom within 12 GB once other activations, workspaces, allocator behavior and CUDA runtime are included.

The 1-hour target lacks a defined token budget and numeric quality threshold, so it cannot be predicted as a single outcome. If it means 20B tokens in one hour, the arithmetic and memory constraints make a single RTX 3060 12GB target **not credible with the current design**; actual hardware measurement is still required to quantify any smaller feasible scale. Creating 1B-sized weights or estimating a fit is not training.

## GPU reporting template (unfilled)

No GPU results are available. On an RTX 3060 host, each run must record GPU model/VRAM, driver/CUDA/compiler versions, model parameter count, dataset and tokenizer fingerprint, train/validation split, optimizer/precision/sequence/batch/accumulation settings, starting and ending weights or update count, held-out quality before/after, elapsed time, peak VRAM, peak host RSS, utilization samples and benchmark command. Compare against a baseline at the same model, data and quality criterion. Do not fill this table from CPU measurements or formula estimates.

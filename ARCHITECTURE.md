# Osmium architecture and optimization boundaries

**Status snapshot: 2026-12-13.** This describes code that exists now and distinguishes it from planned GPU training work. The design priority is correctness and measurement before adding performance layers.

## 1. Current execution architecture

### Tensor and autograd (`core/`)

- `Tensor` currently owns contiguous CPU F32 storage; reverse-mode autograd records operation closures/edges and runs backward in reverse graph order.
- Core differentiable ops include matrix multiply, elementwise/unary operations, gathers, indexed cross entropy, RMSNorm-related pieces and causal multi-head attention.
- Causal attention is a single-sequence reference. Its backward saves attention probabilities in Tensor storage, so this part contributes to `MemoryManager` tracking.
- `backend/cuda/cuda_reference.hpp` provides a CPU-only reference for the CUDA prototype's noncausal `[B,H,S,D]` attention semantics; a separate CPU test validates that oracle. It is not a CUDA implementation. Other STL temporaries and allocator overhead are not comprehensively tracked.
- Tensor device/backend interfaces and low-level CUDA source do **not** mean Tensor is device-resident or operators dispatch to CUDA.

### Models (`architecture/`)

- `TinyMLP`: correctness/training smoke model.
- `OsmiumTinyGLRModel`: small single-sequence gated recurrent GLR reference; recurrence is step-unrolled CPU work, not a fused/parallel scan kernel.
- `TransformerLiteModel`: small decoder-only reference consisting of token and learned-position embeddings, pre-RMSNorm causal multi-head attention, residual paths, SwiGLU feed-forward blocks, final norm and language-model head. It uses F32 CPU tensors, one sequence per forward, no batching and no KV cache.
- `ArchConfig::activation_checkpointing` optionally recomputes TransformerLite blocks during backward. Loss/gradient parity and one small memory/time comparison exist; GPU VRAM, scaling benefit and optimal checkpoint granularity have not been measured.
- RWKV-lite, RetNet-lite and Mamba-lite are comparison/reference implementations, not production kernels.

### Training and optimizer (`training/`)

- CPU training composes model forward, indexed cross entropy, backward, gradient clipping/accumulation and optimizer step. `Trainer` provides CPU metrics and optional checkpoint callbacks.
- AdamW and SGD run on CPU F32. `AdamW8bitOptimizer` is an experimental CPU blockwise quantized moment-state implementation; parameters, gradients and arithmetic remain F32. It is not fused or a validated quality/performance substitute for standard AdamW.
- Schedulers include constant, cosine and step variants. Mixed-precision Tensor execution, loss scaling and GPU optimizer updates are absent.

### Data and checkpointing

- `CharTokenizer` is a simple byte/character tokenizer. `StreamingTextDataLoader` mmaps local text and encodes each batch on demand; this is not a production subword tokenizer or general dataset/sampler layer.
- Checkpoint v1 stores named model tensors; v2 adds supported optimizer state; v3 adds optimizer/scheduler state plus caller-supplied step, cursor, epoch, data/config identity, RNG blobs, scaler metadata and optional partial gradients.
- Checkpoint code can enforce dataset/order/config identity before mutating state. Applications remain responsible for serializing the actual sampler/RNG/scaler/device state and restoring data at the saved cursor. A deterministic TransformerLite fixture now tests exact v3 split-run restoration, including all parameters, AdamW serialized state and logits; arbitrary replay is not implied.

## 2. Training data flow

For the current CPU TransformerLite example:

1. Read a local corpus path and construct a byte-level character vocabulary.
2. Split by byte offset into a 90% training range and a contiguous 10% validation tail.
3. mmap and stream one fixed-length sequence at a time.
4. Run model forward → token cross entropy → autograd backward → AdamW update.
5. Optionally recompute each TransformerLite block during backward.
6. Validate held-out CE, save a v3 checkpoint, and emit a greedy continuation sample.

The included tiny corpus/results are an integration/quality smoke test only. This split does not constitute broad, decontaminated language-model evaluation.

## 3. CUDA boundary

`backend/cuda/` contains optional low-level F32 kernels/wrappers and probe/test/benchmark source. It includes simple reference matmul/attention among other operations. The missing integration layers are material:

- Device-aware Tensor allocation, RAII ownership, host/device transfer and asynchronous lifetime tracking.
- Operator dispatch for forward and backward, with CPU/CUDA parity and finite-difference checks.
- CUDA autograd execution or a device-aware graph/tape, plus GPU optimizer/gradient clipping/accumulation.
- Mixed precision and loss scaling; safe memory planning and OOM/error recovery.
- Tiled high-throughput GEMM, optimized attention, fused optimizer/update kernels and profiler-guided launch/stream tuning.
- End-to-end GPU training/checkpoint/resume and GPU memory/throughput/quality measurement.

There is no CUDA test result in the present environment: `nvcc`, NVIDIA devices and `nvidia-smi` are absent. See `CUDA_BACKEND.md`.

## 4. Memory accounting

`MemoryManager` reports tracked Tensor storage; it is not an authoritative process-RSS or VRAM allocator. Its live-byte counter now survives a statistics reset (the current live set becomes the new peak baseline), avoiding unsigned underflow when old Tensor storage is freed after reset; zero-element tensors do not count as live allocations. A CPU unit test covers reset-with-live-storage and zero-size cases. The formula-only TransformerLite estimator identifies selected model/gradient/optimizer/attention terms but excludes other activations, CUDA workspaces, allocator fragmentation, runtime allocations and data buffers. A future GPU memory manager must own device allocations, expose peak/live/free counters, use stream-aware deferred frees/events, and fail safely on OOM. Activation recomputation must be measured against peak VRAM and step time on the actual target card.

## 5. Mixed-precision integration design (planned, not implemented)

The current packed F16/BF16 utilities only convert file payloads/host representations; Tensor compute and training remain F32. The safe integration sequence is:

1. Separate storage dtype from accumulation dtype and device placement in `Storage`; preserve `Tensor::data()` only for CPU F32 or make unsupported host dereference fail loudly. Current CPU F32 callers must remain source-compatible during the transition.
2. Add typed host/device storage ownership through RAII; dispatch each op by device and storage dtype rather than casting device pointers through the current F32 API.
3. Keep reductions, attention score/softmax accumulation, gradient accumulation and numerically sensitive optimizer calculations in F32 initially. Add BF16/F16 forward/backward parity tests against CPU F32 on bounded inputs before enabling training.
4. Add an explicit precision policy (`F32`, `BF16`, `FP16`) and scaler state to the training config/checkpoint. Dynamic loss scaling is required for FP16; BF16 behavior must be tested rather than assumed. Detect nonfinite values and ensure a skipped update also does not advance scheduler/data/optimizer state inconsistently.
5. Only then select parameter/master-weight and optimizer-state representations. F32 master weights are the conservative numerical baseline but costly; BF16 direct updates or 8-bit moments are separate accuracy/performance experiments, not defaults.
6. Checkpoint precision policy, actual optimizer/scaler state and dtype metadata; prove split-run equivalence for each supported policy on CPU/reference tests, then GPU parity and stability tests.

The existing Safetensors low-precision file conversion and software F16/BF16 conversion are reusable boundaries, not evidence of this compute path. No Tensor F16/BF16 operation or mixed-precision training is currently implemented.

## 6. Self-optimization foundations (not implemented as an optimizer)

Existing useful building blocks are deterministic small benchmarks, CPU `Trainer` phase timings, benchmark outputs and explicit configuration structs. No code currently auto-profiles a target GPU, searches settings, generates kernels, decides whether an optimization is valid, or rolls back regressions.

A safe future loop should be evidence-first:

1. Capture workload/config/hardware/compiler fingerprint and a correctness baseline.
2. Profile the real training step and attribute time/memory by operation.
3. Generate bounded candidate configs/kernels from a reviewed template set.
4. Gate every candidate on deterministic correctness/numerical tolerance and memory safety.
5. Benchmark repeated warm runs against the same baseline and quality criterion.
6. Keep changes only with statistically meaningful improvement; retain source/config/artifacts for rollback.

Kernel code generation should wait until reliable CUDA correctness tests and hardware profiling exist.

## 7. Build, test and reference commands

```sh
make -j2 all
make test
make -j2 benchmarks
make -j2 build/bin/train_transformer_streaming
./build/bin/train_transformer_streaming --corpus ./text.txt --steps 120 --seq-len 32
```

The latest measured CPU run and limitations are in [`BENCHMARK.md`](BENCHMARK.md). CUDA setup and status are in [`CUDA_BACKEND.md`](CUDA_BACKEND.md).

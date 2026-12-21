# Osmium Training Engine (Phase 1)

## 1. Scope

Implemented (CPU/reference scope):
- Dynamic reverse-mode autograd and F32 cross-entropy training
- SGD, AdamW, plus experimental blockwise INT8 AdamW moment-state prototype
- Atomic model/training checkpoints with resumable built-in optimizer/scheduler state
- TinyMLP and tiny GLR training smoke tests; single-sequence TransformerLite with causal multi-head attention and optional block-level activation recomputation
- `examples/train_transformer_streaming.cpp`: small file-backed CPU TransformerLite training path with activation recomputation and v3 model/AdamW/data-identity/cursor checkpoints; smoke-tested across a fresh-process resume, not a general-purpose Trainer integration
- Gradient clipping, accumulation/microbatching, LR schedulers, file-backed streaming-loader prototypes, and a two-process TCP CPU distributed reference

Not implemented or not production-ready:
- Mixed-precision Tensor execution (F16/BF16 compute kernels and loss scaling)
- CUDA Tensor/autograd/training integration; no GPU validation
- General production tokenizer/data/sampler pipeline or exact automatic RNG/sampler replay
- Large-model sharding/offload and optimized attention/optimizer kernels

## 2. Autograd Design

### 2.1 Graph model

- Dynamic graph built during forward ops.
- Each `TensorImpl` may own:
  - `storage` (float32 contiguous CPU buffer)
  - `requires_grad`
  - `grad` (accumulated gradient tensor)
  - `grad_fn` (producer node)

### 2.2 GradFn

```cpp
struct GradFn {
  std::string name;
  std::vector<Edge> inputs; // edges to input tensor impls + their grad_fns
  std::function<void(const Tensor&)> backward; // closure captures output/input impls
};
```

Backward closures capture output/input tensor impls. The engine seeds the root gradient and executes nodes in reverse topological order.

### 2.3 Supported differentiable ops (Phase 1)

- add/sub/mul (elementwise)
- add_scalar/mul_scalar
- matmul (2D)
- causal multi-head attention (single sequence, custom Q/K/V backward)
- transpose (2D)
- relu/sigmoid/tanh/silu/gelu
- exp/log/neg
- sum/mean/sum_rows/mean_rows
- softmax/log_softmax (2D)
- cross_entropy (indices and one-hot)
- gather_rows/embedding
- row_slice/concat_rows (model helper)
- rms_norm/layer_norm

## 3. Optimizers

### 3.1 SGD

- Parameters: `lr`, `momentum`, `weight_decay`
- Supports momentum buffer and L2-style weight decay term.

### 3.2 AdamW

- Parameters: `lr`, `beta1`, `beta2`, `eps`, `weight_decay`
- Decoupled weight decay.
- Bias correction.

### 3.3 Experimental blockwise `AdamW8bitOptimizer`

- Keeps F32 parameters and gradients and performs scalar F32 CPU AdamW math; quantizes first and second moment state to signed/unsigned 8-bit values with one dynamic F32 scale per block.
- Exposes versioned optimizer-state serialization and has a v3 checkpoint save/restore test plus a deterministic four-example TinyMLP smoke test.
- Intended only as an opt-in memory-footprint prototype. Its moment quantization is lossy. A four-example XOR smoke comparison reached training CE 0.000953235 versus 0.000958575 for same-seed FP32 AdamW after 400 updates, but final parameter max-absolute difference was 0.558896; this is not held-out or language-model evidence. No fused kernel or CUDA support exists; an optimizer-only CPU probe was about 2.13x slower in one 262k-parameter sandbox run. No representative-scale convergence study has been validated.

All optimizers operate on a flat list of named parameters (`ParamRef{name, tensor}`).

## 4. Loss

- `cross_entropy_indices(logits[B,C], targets[B])` — mean negative log-likelihood over batch.
- Numerically stable softmax (max subtraction).
- Backward: `(softmax - one_hot) / B`.

## 5. Checkpoint Format

Binary file (`OSMCHK1\0` magic):

1. magic (8 bytes)
2. version (u32)
3. step (u64)
4. loss (f32)
5. param_count (u32)
6. for each parameter:
   - name length (u32)
   - name bytes
   - ndim (u32)
   - dims (u64 * ndim)
   - numel (u64)
   - float32 data

Restore matches parameters by name and validates shape/numel. Version 2 adds optimizer state. Version 3 adds optimizer/schema, built-in scheduler state, global completed step, epoch and cursor, sampler/order identifier, dataset identity, train-config identity, caller-provided opaque CPU/GPU RNG blobs, optional accumulated gradients, scaler metadata, FNV-1a corruption checksum, and temp-file/fsync/rename save semantics. Built-in schedulers persist their configuration; custom schedulers must implement state serialization.

For safer resume, `TrainingResumeRequirements` supplies exact expected dataset/order/config identities; the loader compares these before mutating model parameters or optimizer state. `Trainer::next_step_index()` returns the completed optimizer-update count and is the next zero-based step index for continuation. Its split-run test matches uninterrupted parameters with a restored optimizer and scheduler.

Limits: RNG blobs are opaque and application-owned; this library does not restore arbitrary RNG engines automatically. Scaler fields are metadata only—there is no mixed-precision scaler. Data sampler/cursor restoration is still caller-owned. Trainer periodic autosave occurs after optimizer steps, not mid-microbatch.

## 6. Verified Training Result (actual)

XOR task, TinyMLP (2->8->2), AdamW, 400 steps:

- initial loss: `0.724366`
- final loss: `0.000962711`
- predictions: `0,0,1,1` (expected)
- checkpoint restore preserved predictions

GLR tiny LM smoke test (toy sequence mapping, 120 steps):

- initial loss: `3.70457`
- final loss: `0.00235`

See `TEST_REPORT.md` for full outputs.

## 7. Training Stability / Limitations

- Tensor storage and autograd remain host F32 only; reserved F16 dtype is not an implemented Tensor storage path. Separate software binary16/bfloat16 conversion plus a packed host-side experiment exists, but no operators consume it.
- Gradient clipping, finite-value checks, gradient accumulation, microbatch splitting, schedulers and streaming data examples exist and have CPU tests.
- Mixed precision and loss scaling are not implemented; checkpoint scaler values are metadata only.
- GLR recurrence is a correctness-oriented CPU reference with a dynamic autograd graph, not a fused scan kernel.
- No GPU training dispatch, optimizer offload, tensor/model sharding, or memory-budgeted training runtime.
- General exact replay still depends on application-supplied data, config, and RNG restoration; see v3 limits above.

## 8. Next Training Work

1. Implement device-aware Tensor storage/dispatch, CUDA autograd and optimizer integration; compile and verify on a real CUDA host before performance claims.
2. Implement tested mixed-precision storage/compute and actual loss scaling only when the backend supports it.
3. Develop fused GLR scan/matmul/optimizer kernels and measure against CPU reference.
4. Add trained-model activation/output distortion and held-out quality evaluations for quantized paths.
5. Validate staged model sizes and the 20B-token target on the actual RTX 3060; do not substitute estimates for measurements.

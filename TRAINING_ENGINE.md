# Osmium Training Engine (Phase 1)

## 1. Scope

Implemented in this phase:
- Dynamic reverse-mode autograd
- Basic loss (cross-entropy)
- SGD and AdamW optimizers
- Parameter update path
- Checkpoint save/load
- End-to-end training demo (TinyMLP XOR)
- GLR tiny model training smoke test

Not implemented yet:
- Mixed precision execution (f16/bf16 kernels)
- Distributed training
- Gradient clipping/accumulation scheduler
- Dataloader pipeline
- Large-model sharding/offload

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

Both optimizers operate on a flat list of named parameters (`ParamRef{name, tensor}`).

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

Restore matches parameters by name and validates shape/numel.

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

- Float32 only.
- No gradient clipping.
- No NaN/Inf guards yet.
- No mixed precision loss scaling.
- Recurrence is unrolled in Python-like graph style (correct but not optimized).
- No batching/data loader abstraction.

## 8. Next Training Work

1. Add gradient clipping and NaN detection.
2. Add gradient accumulation.
3. Add LR scheduler.
4. Add mixed precision path (FP16/BF16 where backend supports).
5. Add fused kernels for GLR scan.
6. Add dataset/tokenizer pipeline.

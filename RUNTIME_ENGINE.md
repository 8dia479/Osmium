# Osmium Runtime Engine (Phase 1)

## 1. Scope

Implemented:
- Runtime object with CPU-first execution
- Checkpoint loading into model parameters
- TinyMLP class prediction inference
- Tiny GLR token prediction (argmax) inference
- End-to-end demo: train -> save checkpoint -> load -> infer

Implemented only as limited CPU groundwork:
- Safetensors F32 plus F16/BF16 export and import-to-F32; minimal GGUF v3 F32 reader/writer (not full format coverage)
- Reference CPU INT8/INT4 `QuantizedLinear` inference path (INT4 storage packed, scalar compute)
- MMap-backed F32 safetensors load and one-layer-at-a-time GLR inference prototype

Still not implemented:
- General production model-format/runtime coverage (including ONNX)
- Quantized model-wide GLR dispatch or low-bit autograd/training
- CUDA/Vulkan execution backends integrated into Tensor/autograd
- General tokenizer/sampler/streaming generation API

## 2. Runtime Flow

```text
Model definition + parameters
        |
   load checkpoint (optional)
        |
      forward()
        |
 logits / outputs
        |
 prediction/sampling
```

Phase 1 uses eager execution (ops run immediately on CPU). This is simple and easy to debug.

## 3. Current API (C++)

- `Runtime::load_checkpoint(path, params, meta)`
- `Runtime::predict_classes(TinyMLP&, input)` -> argmax per row
- `Runtime::predict_next_tokens(OsmiumTinyGLRModel&, tokens)` -> argmax per token position

## 4. Execution Model

### 4.1 Eager mode (implemented)

- Operations execute immediately.
- Autograd graph is built dynamically when tensors require grad.
- Inference can run with no-grad tensors.

### 4.2 Planned graph mode

- Build static/optimized op graph.
- Fuse elementwise ops.
- Plan memory reuse/layer streaming.
- Backend-specific kernel selection.

## 5. Memory Behavior (current)

- CPU tensors allocate contiguous `std::vector<float>` storage.
- No memory pool/reuse yet.
- MemoryManager tracks stats hooks (basic structure).

For large models, this is insufficient. See `MEMORY_DESIGN.md`.

## 6. Low Precision / Large Model Plan

- Software binary16/bfloat16 conversion and packed host buffers exist; safetensors can export F16/BF16 and regular/mmap readers convert them to F32.
- Tensor storage and all current ops/autograd remain F32; there is no F16/BF16 compute, loss scaling, or hardware acceleration.
- INT8/INT4 quantized linear inference exists as a scalar CPU reference; it is not integrated as model-wide dispatch and quantized training is unsupported.
- Layer streaming is a small CPU GLR inference prototype, not a general memory-budgeted/offloaded training runtime.

## 7. Verified Runtime Result

`./build/bin/osmium_train_tiny`:
- model trained from scratch
- checkpoint saved
- checkpoint loaded into fresh model
- restored inference predictions: `0,0,1,1` (PASS)

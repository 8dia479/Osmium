# Osmium Runtime Engine (Phase 1)

## 1. Scope

Implemented:
- Runtime object with CPU-first execution
- Checkpoint loading into model parameters
- TinyMLP class prediction inference
- Tiny GLR token prediction (argmax) inference
- End-to-end demo: train -> save checkpoint -> load -> infer

Not implemented:
- Production model format loader (GGUF/safetensors/ONNX)
- Quantized weight runtime (int4/int8 packed)
- Memory-mapped weights
- Layer streaming/offload for large models
- Vulkan/CUDA execution backends
- Tokenizer/sampler/streaming generation API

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

- FP16/BF16 tensor dtypes are declared but not implemented.
- INT8/INT4 quantized storage is planned.
- Layered memory manager will load/execute/release layers (or mmap) for models larger than active RAM/VRAM budget.

## 7. Verified Runtime Result

`./build/bin/osmium_train_tiny`:
- model trained from scratch
- checkpoint saved
- checkpoint loaded into fresh model
- restored inference predictions: `0,0,1,1` (PASS)

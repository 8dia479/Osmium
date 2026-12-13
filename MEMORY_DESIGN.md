# Osmium Memory Design (Phase 1)

## 1. Current State (Implemented)

Phase 1 memory is intentionally simple:

- Tensor storage is contiguous CPU `std::vector<float>` (f32).
- Tensors use `shared_ptr` to storage/impl.
- `MemoryManager` tracks basic allocation stats (structure in place).
- No custom pool, no mmap, no device memory allocator yet.

This is sufficient for correctness and small tests.

## 2. Memory Requirements (from goals)

Long-term goals create very different memory regimes:

| Goal | Why memory is hard |
|---|---|
| 1B model training on RTX 3060 (2h target) | Params + grads + optimizer states + activations can exceed 12GB VRAM |
| 50M model training on Flip6 (10min target) | 12GB shared mobile RAM, OS contention, thermal limits |
| Run much larger models than usual | Need streaming/offload/quantization/layer execution |

These goals are not claimed as achieved.

## 3. Planned Memory Architecture

### 3.1 Tensor storage abstraction

```text
TensorImpl
  -> StorageHandle
      -> CPU heap / pinned host / Vulkan buffer / CUDA buffer / mmap
```

### 3.2 Allocator layers

- **Tracking allocator**: stats/debug (Phase 1 base)
- **Pool allocator**: reuse fixed-size/arena blocks
- **Device allocator**: backend-specific buffers
- **MMap loader**: read-only weights from disk

### 3.3 Training memory controls

- Gradient checkpointing (recompute activations)
- Micro-batching
- Optimizer state sharding/quantization (future)
- Activation lifetime planning

### 3.4 Large-model layered execution

For models larger than active memory:

1. Load layer N weights
2. Execute layer N
3. Release/reuse buffer
4. Keep KV/state only as needed

This is required for "run much larger models than usual" on constrained devices.

## 4. Mobile-Specific Constraints (Flip6)

- 12GB LPDDR5X shared with Android + apps + NPU/GPU.
- ~76.8 GB/s theoretical bandwidth (shared).
- Background process kills possible.
- Must checkpoint frequently and cap working set.

## 5. Phase 1 Measurements

No heavy profiler integration yet. The XOR demo trains in ~3.23 ms and allocates small tensors only.
Memory instrumentation beyond basic counters is a Phase 2 task.

## 6. Next Memory Work

1. Add real allocation hooks in tensor storage.
2. Add buffer pool/reuse.
3. Add mmap weight loader.
4. Add layer streaming executor.
5. Add backend device allocators (Vulkan/CUDA).

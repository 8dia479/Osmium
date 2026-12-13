# Osmium Backend Design (Phase 1)

## 1. Goal

Support heterogeneous hardware without CUDA lock-in.

Priority (project requirement):
1. CPU
2. Vulkan Compute
3. NVIDIA CUDA
4. AMD ROCm
5. Intel GPU
6. Android GPU / NPU

## 2. Backend Interface

Implemented base interface (`core/backend.hpp`):

- `device_type()`
- `name()`
- `capabilities()`
- `available()`

`BackendRegistry` allows registering/discovering backends.

## 3. Capability Model

`BackendCapabilities` currently tracks:
- `f32/f16/bf16/int8`
- `vulkan_compute/cuda`
- `unified_memory`
- notes

Planned additions:
- tensor core / matrix accel type
- max allocation
- shared/local memory
- async queues/streams
- kernel compile support
- device name/driver version

## 4. Current Backends

### CPU (implemented)
- Status: **available**
- Precision: f32
- Role: reference backend, correctness baseline, fallback

### Vulkan (skeleton)
- Status: **not implemented / unavailable in this environment**
- Reason: no Vulkan SDK/headers/driver in sandbox
- Role: future portable GPU backend

The Vulkan skeleton is intentionally non-fake: it registers and reports unavailable.

## 5. Planned Backend Strategy

| Backend | Status | Primary use |
|---|---|---|
| CPU | Implemented (f32) | Reference + fallback |
| Vulkan | Skeleton | Portable GPU compute (desktop+Android) |
| CUDA | Planned | NVIDIA performance/training |
| ROCm/HIP | Planned | AMD GPUs |
| SYCL/Level Zero | Planned | Intel GPUs |
| QNN/NNAPI delegate | Planned | Android/Snapdragon NPU/GPU delegation |

## 6. Kernel Dispatch Plan

Phase 1 executes ops directly in C++ CPU code. Next phase:

```text
Op request -> capability check -> backend kernel dispatch -> fallback
```

Hot ops to port first:
- matmul/gemm
- rmsnorm/layernorm
- softmax
- silu/gelu
- attention/GLR recurrent step

## 7. Android / Flip6 Notes

- Prefer Vulkan for portable GPU compute.
- Prefer QNN for Snapdragon NPU-accelerated inference.
- Keep CPU fallback.
- NNAPI is legacy (deprecated in Android 15) and should not be core dependency.

## 8. CUDA Lock-in Avoidance

- No CUDA types in public core API.
- Backend-specific code isolated under `backend/`.
- Same tests run against all backends (golden outputs).
- CPU reference remains mandatory.

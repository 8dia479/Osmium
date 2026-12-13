# Universal Backend Research — Cross-Vendor AI Compute Architecture

> **Project:** Universal AI — Hardware Research Phase 0  
> **Date:** 2026-12-13  
> **Scope:** Architecture research only. No implementation, no code reuse, no benchmarks.  
> **Goal:** Define a backend strategy for future support of NVIDIA/AMD/Intel GPUs, integrated GPUs, ARM/x86 CPUs, Android phones, and mobile NPUs without CUDA lock-in.

## 1. Design Problem

The target hardware set is heterogeneous:

| Target | Examples | Native strengths | Main fragmentation |
|---|---|---|---|
| NVIDIA GPU | RTX 3060 | CUDA, Tensor Cores, mature DL stack | Vendor lock-in if CUDA-first |
| AMD GPU | RDNA/CDNA desktop/iGPU | ROCm/HIP, Vulkan/OpenCL | ROCm availability varies by GPU/OS |
| Intel GPU | Arc, Xe iGPU | SYCL/oneAPI, Level Zero, Vulkan/OpenCL | Driver/runtime maturity varies |
| Integrated GPUs | Intel/AMD/Apple/mobile | Low power, shared memory | Low bandwidth, inconsistent compute features |
| ARM CPU | Android, Apple Silicon, SBCs | NEON/SVE/dotprod, ubiquitous | Performance varies widely |
| x86 CPU | Desktop/server | AVX2/AVX-512/AMX | ISA fragmentation |
| Android phone | Flip6/Adreno | Vulkan, NPU delegates | Driver quirks, OS restrictions |
| Mobile NPU | Hexagon/Apple Neural Engine/Samsung NPU etc. | High perf/W for INT8/INT4 inference | Vendor SDKs, closed/runtime-specific |

A single low-level API cannot be optimal everywhere. The right answer is a **common runtime abstraction + pluggable backends + capability-based scheduling**.

## 2. Candidate Compute Backends

### 2.1 Backend comparison

| Backend | Cross-vendor? | Training suitability | Inference suitability | Android suitability | Notes |
|---|---|---|---|---|---|
| **CUDA** | NVIDIA only | Excellent | Excellent | No | Best NVIDIA performance, but lock-in |
| **Vulkan compute** | Broad (NVIDIA/AMD/Intel/mobile GPUs) | Medium (possible, harder) | Good | Good (best portable GPU option) | Explicit API; driver variance is main risk |
| **OpenCL** | Broad in theory | Medium | Medium | Mixed (OEM exposure varies) | Portability promise > practical consistency |
| **SYCL / oneAPI** | Multi-vendor (Intel strong; others via plugins/targets) | Good | Good | Limited on Android | Strong C++ abstraction; ecosystem/toolchain weight |
| **HIP/ROCm** | AMD primary (NVIDIA portability layer exists historically) | Good on AMD | Good on AMD | No | Useful AMD path; not universal |
| **Metal** | Apple only | Medium | Good | No (iOS/macOS only) | Needed for Apple support |
| **WebGPU/wgpu** | Broad via native backends | Low-medium | Medium | Possible (via layers/apps) | Good portability, but less control/perf for heavy training |
| **CPU (native kernels)** | Universal | Low-medium | Universal baseline | Yes | Mandatory fallback/reference backend |
| **Vendor NPU SDKs (QNN/Core ML/NNAPI delegates)** | Vendor-specific | Low | Excellent for supported models | Yes (Android) / iOS via Core ML | Essential for mobile efficiency |

### 2.2 Practical selection

For Universal AI:

- **Primary portable GPU backend:** Vulkan compute.
- **Primary NVIDIA performance backend:** CUDA (optional but important).
- **Primary Android/Snapdragon NPU backend:** QNN (and LiteRT delegate path where appropriate).
- **Primary CPU backend:** C++/Rust kernels + platform SIMD (NEON/AVX2/AVX-512/AMX where available).
- **Secondary/experimental:** OpenCL, SYCL, WebGPU depending on target platform.

## 3. Proposed Architecture: 3-Layer Design

```text
+-------------------------------------------------------------+
|                Universal AI Frontend / Graph                |
|  (model definition, training loop, optimizer, checkpoint)  |
+-----------------------------+-------------------------------+
                              |
+-----------------------------v-------------------------------+
|                Universal Runtime / IR Layer                  |
|  - Tensor IR / op graph                                     |
|  - shape/dtype/layout inference                             |
|  - memory planner / allocator abstraction                   |
|  - scheduler (device selection, fallback, fusion rules)     |
|  - capability registry                                      |
+----+----------+----------+----------+-----------+-----------+
     |          |          |          |           |
+----v---+ +----v---+ +----v---+ +----v----+ +----v-----+
| CUDA   | | Vulkan | | Metal  | | CPU     | | NPU/Deleg|
|Backend | |Backend | |Backend | |Backend  | |Backend   |
+--------+ +--------+ +--------+ +---------+ +----------+
```

### 3.1 Layer A — Frontend

Responsibilities:
- Define model/training graph (forward, loss, backward/autodiff, optimizer).
- User-facing API (Python/Rust/C++ planned later).
- Checkpoint format and training state.

No device-specific code.

### 3.2 Layer B — Universal Runtime (core)

Responsibilities:
- Device discovery and capability registry.
- Tensor/buffer abstraction.
- Operator registry and dispatch.
- Memory planning and lifetime tracking.
- Execution planning (sync/async, streams/queues).
- Fallback and heterogeneous placement.
- Profiling/telemetry hooks.

### 3.3 Layer C — Backends

Each backend implements a small, strict interface:

- `enumerate_devices()`
- `get_capabilities()`
- `allocate_buffer()` / `import_buffer()`
- `compile_kernel()` / `create_pipeline()`
- `execute_op()` / `record_graph()`
- `copy()` / `sync()`
- `profile_event()`

Backends may have specialized kernel packs for key ops (GEMM, conv, attention, normalization, elementwise).

## 4. Common Abstraction (What Must Be Unified)

### 4.1 Device capabilities (not device names)

The runtime should make decisions based on capabilities:

| Capability | Example values |
|---|---|
| compute_api | cuda, vulkan, opencl, metal, cpu, qnn |
| float32 | yes/no |
| float16 | yes/no/slow |
| bfloat16 | yes/no |
| int8 | yes/no (dotprod/matmul) |
| int4 | yes/no |
| shared_memory_bytes | integer |
| max_buffer_size | integer |
| unified_memory | yes/no |
| tensor_cores/matrix_accel | none/cuda_tensor/hexagon/qnn/etc |
| async_queues | count |
| kernel_compilation | runtime/offline/none |
| thermal_headroom_api | available/unavailable |

### 4.2 Tensor abstraction

Minimum tensor metadata:
- dtype
- shape
- strides/layout
- device
- storage handle
- quantization params (scale/zero-point/blockwise) for INT4/INT8

### 4.3 Operator abstraction

Operators should be described semantically, not as backend kernels:

- `matmul`, `conv2d`, `softmax`, `rmsnorm`, `attention`, `add`, `mul`, `reduce`, etc.
- Backend lowers supported ops to kernels.
- Unsupported ops trigger fallback (CPU or another backend).

### 4.4 Memory abstraction

Need explicit support for:

- dedicated VRAM (RTX 3060)
- unified/shared memory (Flip6/mobile)
- host-visible staging buffers
- memory-mapped weights (useful on mobile)
- quantized packed formats

## 5. Backend Strategy by Hardware

### 5.1 NVIDIA (RTX 3060 and others)

- Preferred: CUDA backend.
- Kernels/libs: cuBLASLt/CUTLASS/cuDNN/TensorRT where useful.
- Fallback portable path: Vulkan compute.
- Reason: CUDA gives the best training/inference performance and tooling.

### 5.2 AMD GPU

- Preferred long-term: HIP/ROCm backend on supported platforms.
- Portable baseline: Vulkan compute.
- Optional: OpenCL for legacy/compat cases.
- Reason: ROCm support is good on selected GPUs/OSes but not universal.

### 5.3 Intel GPU / iGPU

- Preferred: SYCL/oneAPI (Level Zero backend) or Vulkan compute.
- Portable baseline: Vulkan/OpenCL/CPU fallback.
- Reason: Intel's SYCL path is strategic for Xe; Vulkan gives broader deployment.

### 5.4 ARM/x86 CPU

- Mandatory CPU backend with architecture-specific kernels.
- ARM: NEON, dotprod, i8mm (where available).
- x86: AVX2/AVX-512/AMX (where available).
- Used as reference, scheduler node, and fallback.

### 5.5 Android smartphone (Flip6)

- Inference backends (priority): QNN (HTP/GPU/CPU) -> Vulkan -> CPU.
- Training backends (research): CPU reference first, Vulkan experimental.
- Runtime must integrate Android thermal/battery/lifecycle signals.

### 5.6 Mobile NPU

- Treat as delegate backend with operator constraints.
- Require graph partitioning: supported subgraph on NPU, remainder on GPU/CPU.
- Use quantization-aware workflow.

## 6. How to Avoid CUDA Lock-In

1. **Never expose CUDA types in frontend APIs.** (No `cudaStream_t`, no CUDA tensors in public interfaces.)
2. **Make CUDA one backend plugin.** Same op registration mechanism as Vulkan/CPU.
3. **Write kernels to a backend-neutral IR first.** Then lower to CUDA/Vulkan/CPU.
4. **Use capability-based dispatch.** "Needs fp16 matmul + 8GB local buffer" not "needs NVIDIA".
5. **Maintain CPU reference kernels.** Every critical op has a correctness baseline.
6. **Test all backends with same golden vectors.** Numerical tolerance per dtype/backend.
7. **Separate storage format from execution backend.** Model files should not embed CUDA assumptions.

## 7. Suggested Op/Kernel Priorities (Phase 1+)

To support small-model inference and tiny training experiments, prioritize:

1. `matmul` / `gemm` (FP32, FP16, INT8 quantized)
2. `add/mul/gelu/silu`
3. `rmsnorm/layernorm`
4. `softmax`
5. `attention` (decode + prefill)
6. `embedding` / `copy` / `reshape`
7. `cross_entropy` (training)
8. `adamw/sgd` (training)

These cover a minimal transformer path.

## 8. Android-Specific Runtime Considerations

| Concern | Design response |
|---|---|
| Thermal throttling | ADPF-aware scheduler; dynamic batch/token/step throttling |
| Process death | Frequent atomic checkpoints |
| Shared memory pressure | Memory planner with hard caps; mmap weights; quantized weights |
| Driver bugs (Vulkan/OpenCL) | Backend capability denylist by SoC/driver version; shader variants |
| NNAPI deprecation | Do not build core around NNAPI; keep as optional legacy delegate |
| NPU operator gaps | Graph partitioning + fallback |

## 9. Risks and Mitigations

| Risk | Severity | Mitigation |
|---|---|---|
| Vulkan driver inconsistencies on mobile | High | Per-device test matrix, conservative shader features, fallback |
| Too much abstraction overhead | Medium | Kernel fusion, graph capture, backend-specific fast paths |
| NPU fragmentation | High | Delegate interface; accept partial graph acceleration |
| Training on phone infeasible for most models | High | Scope to micro-training/adapters; offload heavy training to desktop |
| Backend maintenance explosion | Medium | Start with 3 backends: CPU + Vulkan + CUDA (plus QNN delegate) |

## 10. Recommended Phase 1 Backend Roadmap

### MVP (minimum viable)
- CPU backend (reference, FP32/INT8)
- Vulkan backend (FP16/FP32 inference kernels)
- CUDA backend (NVIDIA training/inference)

### Phase 1.5 (mobile/edge)
- QNN delegate backend for Snapdragon
- Android thermal/lifecycle-aware execution manager
- Quantized model loader (GGUF-like or custom block format)

### Phase 2
- AMD HIP/ROCm backend
- Intel SYCL backend
- Metal backend (Apple)

## 11. Sources

- Vulkan overview: https://www.vulkan.org/
- Vulkan 1.3 spec (Khronos): https://registry.khronos.org/vulkan/specs/1.3-extensions/html/
- OpenCL overview (Khronos): https://www.khronos.org/opencl/
- SYCL overview (Khronos): https://www.khronos.org/sycl/
- Intel oneAPI/SYCL: https://www.intel.com/content/www/us/en/developer/tools/oneapi/overview.html
- NVIDIA CUDA programming guide: https://docs.nvidia.com/cuda/cuda-c-programming-guide/
- AMD ROCm: https://rocm.docs.amd.com/
- Android NNAPI: https://developer.android.com/ndk/guides/neuralnetworks
- Android ADPF: https://developer.android.com/games/optimize/adpf
- Qualcomm AI Engine Direct: https://www.qualcomm.com/developer/software/qualcomm-ai-engine-direct-sdk
- ONNX Runtime execution providers: https://onnxruntime.ai/docs/execution-providers/
- wgpu/WebGPU portability: https://wgpu.rs/

*Note: This is an architecture research document. Backend choices should be validated with prototype microbenchmarks in a later phase (not executed in Phase 0).*

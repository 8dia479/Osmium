# Hardware Research Summary — Universal AI Phase 0

> **Project:** Universal AI — Hardware Research Phase 0  
> **Date:** 2026-12-13  
> **Status:** Research/documentation complete (no device testing, no benchmarking, no model training)  
> **Deliverables:** 7 markdown documents in repository root.

## 1. What Was Researched

This phase analyzed, from public sources only:

- **Galaxy Z Flip6** (Snapdragon 8 Gen 3 for Galaxy / Adreno 750 / 12 GB LPDDR5X / Android 17 target environment)
- **NVIDIA RTX 3060 12 GB** (Ampere GA106)
- Mobile AI compute pathways on Android (Vulkan/OpenCL/NNAPI/QNN/CPU mixed)
- A universal backend strategy for future cross-vendor support

No SSH, Termux, device access, benchmark execution, or TinyTrain code reuse was used.

## 2. Final Conclusions

### 2.1 Flip6 actual AI compute potential

**Potential (realistic):**
- Good candidate for **on-device quantized inference** of small/mobile models.
- Can likely run **small LLMs** (quantized) with optimized runtimes, but with strict memory/thermal limits.
- Useful as an **edge AI experimentation node** for runtime behavior, scheduling, and thermal-aware execution.

**Not realistic:**
- Primary training machine.
- Sustained full-model training/fine-tuning for medium/large models.
- Stable long background training without aggressive checkpoint/thermal control.

**Key numbers (public/derived):**
- Adreno 750 peak FP32: ~2.77–3.07 TFLOPS (third-party derived, not official Qualcomm figure).
- Memory: 12 GB LPDDR5X shared, 76.8 GB/s theoretical bandwidth.
- API support: Vulkan 1.3, OpenCL 2.0 FP, OpenGL ES 3.2 (platform-level).

### 2.2 Structural difference vs RTX 3060

| Dimension | Flip6 / Adreno 750 | RTX 3060 12 GB | Structural meaning |
|---|---|---|---|
| Compute class | Mobile SoC GPU + NPU | Desktop discrete GPU | Different design targets (power efficiency vs sustained throughput) |
| FP32 | ~2.8–3.1 TFLOPS (derived) | 12.74 TFLOPS | 4.1–4.6× theoretical gap |
| Memory | 12 GB LPDDR5X shared, 76.8 GB/s | 12 GB GDDR6 dedicated, 360 GB/s | Same nominal size, very different bandwidth/isolation |
| Matrix accel | Hexagon NPU (delegate path) | 112 Tensor Cores | RTX has programmable training-grade tensor path |
| Software stack | Android/QNN/NNAPI legacy/Vulkan | CUDA/cuDNN/TensorRT/PyTorch | RTX is dramatically easier for AI dev |
| Power/thermal | 4000 mAh phone, throttles | 170 W TGP, active cooling | RTX can sustain heavy workloads |
| Best role | Edge inference / experiments | Local training/inference baseline | Complementary, not equivalent |

### 2.3 Biggest bottlenecks for smartphone training

1. **Memory bandwidth (76.8 GB/s) and shared RAM** — limits both training and token-generation workloads.
2. **Thermal throttling in foldable form factor** — sustained compute causes heat and clock drops.
3. **No standard mobile training stack** — CUDA-like training ecosystem does not exist on Android.
4. **Android lifecycle/power constraints** — background execution and process death interrupt long runs.
5. **Runtime fragmentation** — Vulkan/OpenCL/NPU behavior differs by vendor/driver/OEM.

### 2.4 Mobile GPU technologies that can be used

| Technology | Use now? | Role | Notes |
|---|---|---|---|
| Vulkan compute | Yes (primary portable GPU path) | Custom inference kernels / experimental compute | Must handle driver variance; validate per device |
| OpenCL | Conditional | Optional Adreno acceleration path | Not uniformly available/accessible on Android |
| NNAPI | Legacy only | Compatibility inference delegate | Deprecated in Android 15; do not build core around it |
| QNN / AI Engine Direct | Yes (Snapdragon-specific) | Best NPU access path | Vendor-specific; quantized/operator constraints |
| LiteRT delegates / ONNX Runtime EPs | Yes | Practical inference integration | Preferred over raw NNAPI app code |
| CPU NEON + threads | Yes | Baseline/fallback/control | Always available, lower throughput |

### 2.5 Design direction to support all manufacturers' GPUs

Use a **capability-based universal runtime** with pluggable backends:

- **Frontend:** device-agnostic graph/training API.
- **Runtime:** tensor abstraction, memory planner, op dispatch, scheduler, fallback, profiling.
- **Backends:** CUDA (NVIDIA), Vulkan (portable GPU), CPU (universal), QNN (Snapdragon NPU), later ROCm/SYCL/Metal.

Rules:
- No CUDA types in public API.
- Capability-based selection (dtype/ops/memory/features), not vendor-name branching.
- CPU reference kernels for correctness.
- Per-backend kernel packs for hot ops (GEMM/attention/norm).
- On Android, thermal- and lifecycle-aware scheduling with checkpoint recovery.

## 3. Recommended Next Development Phase (Phase 1)

### 3.1 Validate these hypotheses first

1. **Vulkan feasibility hypothesis:** A small FP16/INT8 GEMM + attention kernel set can run correctly on Adreno 750 with acceptable stability.
2. **Memory-budget hypothesis:** A tiny model (or adapter-only training) can fit within a safe mobile memory envelope on 12 GB shared RAM.
3. **Thermal-burst hypothesis:** Short checkpointed compute bursts can sustain useful progress without severe throttling or app termination.
4. **NPU delegate hypothesis:** QNN/LiteRT path provides better perf/W than GPU path for supported quantized inference ops.
5. **Unified abstraction hypothesis:** One op graph can execute on CPU+Vulkan+CUDA with consistent outputs (within tolerance).

### 3.2 Phase 1 (research-to-prototype) plan — no premature optimization

1. Define minimal runtime IR and tensor/buffer API.
2. Implement CPU reference backend (correctness baseline).
3. Prototype Vulkan backend for 3 ops: matmul, elementwise, softmax/rmsnorm.
4. Prototype CUDA backend for same ops (desktop baseline).
5. Build a tiny inference demo model (not training) on desktop + Android target architecture.
6. Add instrumentation: latency, memory, thermal state, fallback reason.
7. Only after correctness: test micro-training (single tiny layer/adapter) with checkpoints.

## 4. Risk Register

| Risk | Impact | Mitigation |
|---|---|---|
| Adreno Vulkan driver/compiler bugs | Wrong outputs/crashes | Strict shader variants, golden tests, denylist by driver |
| Mobile training too slow/unstable | Phase fails to produce useful training | Re-scope to inference + adapter micro-updates |
| Backend complexity grows too fast | Stalled development | Limit MVP to CPU+Vulkan+CUDA |
| NPU integration fragmented | Delayed mobile performance | Keep NPU as optional delegate, not core dependency |
| Thermal/battery constraints | Poor UX / interrupted runs | Burst scheduler + checkpoints + user-visible foreground mode |

## 5. Document Index

- `HARDWARE_OVERVIEW.md` — phase scope, hardware snapshot, key findings.
- `FLIP6_GPU_ANALYSIS.md` — Flip6/Adreno 750 detailed analysis.
- `RTX3060_ANALYSIS.md` — RTX 3060 12 GB detailed analysis.
- `GPU_COMPARISON.md` — side-by-side AI compute comparison.
- `ANDROID_AI_COMPUTE.md` — Android compute pathways and mobile training feasibility.
- `UNIVERSAL_BACKEND_RESEARCH.md` — cross-vendor backend architecture strategy.
- `HARDWARE_RESEARCH_SUMMARY.md` — executive summary and next-step hypotheses.

## 6. Final Statement

For Universal AI, the evidence supports a **hybrid strategy**:

- Use **RTX 3060-class desktop GPUs** for real training and reference performance.
- Use **Flip6-class mobile devices** as inference and constrained edge-adaptation targets.
- Build a **portable runtime** (Vulkan/CPU first, CUDA for NVIDIA acceleration, QNN for Snapdragon NPU) instead of a CUDA-only design.

This is the most realistic path to "train/runtime everywhere" without overclaiming what a phone can do. 

## 7. Sources (primary)

- Qualcomm Snapdragon 8 Gen 3: https://www.qualcomm.com/smartphones/products/8-series/snapdragon-8-gen-3-mobile-platform
- Qualcomm AI Engine Direct SDK: https://www.qualcomm.com/developer/software/qualcomm-ai-engine-direct-sdk
- Samsung Galaxy Z Flip6 support specs: https://www.samsung.com/levant/support/model/SM-F741BLBAMEA/
- Android NDK NNAPI: https://developer.android.com/ndk/guides/neuralnetworks
- AOSP Android 15 notes (NNAPI deprecation): https://source.android.com/docs/whatsnew/android-15-release
- Android ADPF: https://developer.android.com/games/optimize/adpf
- NVIDIA RTX 3060: https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3060-3060ti/
- NVIDIA Ampere architecture whitepaper: https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.pdf
- Vulkan: https://www.vulkan.org/
- SYCL: https://www.khronos.org/sycl/
- OpenCL: https://www.khronos.org/opencl/

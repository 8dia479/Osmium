# Android AI Compute Feasibility — Universal AI Phase 0

> **Project:** Universal AI — Hardware Research Phase 0  
> **Date:** 2026-12-13  
> **Scope:** Public documentation and ecosystem research only. No device access, no Termux/SSH, no on-device benchmarks, no training runs.  
> **Target context:** Galaxy Z Flip6 (Snapdragon 8 Gen 3 for Galaxy / Adreno 750 / 12 GB LPDDR5X / Android 17 target environment).

## 1. Question

Can an Android phone (specifically a Flip6-class device) be used for AI compute, and what parts of that are realistic for **inference**, **fine-tuning/micro-training**, and **sustained training**?

Short answer:

- **Inference:** Yes, realistic for small/quantized models with the right runtime.
- **Micro-training / adaptation:** Possibly feasible in narrow cases (tiny models, tiny batches, checkpointed bursts), but high engineering complexity.
- **General training:** Not practical as a primary training platform.

## 2. Android Compute Pathways

| Pathway | What it is | Flip6/Adreno 750 support | Practical support for AI | Dev difficulty | Verdict |
|---|---|---|---|---|---|
| CPU (ARM64 + NEON/dotprod) | CPU threads via Android NDK; NN libraries use ARM kernels | Yes (Cortex-X4/A720/A520) | Good baseline; always available | Low-medium | **Best fallback / control plane** |
| Vulkan compute | GPU compute shaders via Vulkan 1.x | Yes, Vulkan 1.3 advertised | Promising for custom inference kernels; driver quirks exist | High | **Best portable GPU compute path (with validation burden)** |
| OpenCL | GPU compute API via vendor OpenCL runtime | Adreno advertises OpenCL 2.0 FP; Android exposure is OEM/runtime dependent | Can be fast on supported Adreno paths; portability uncertain | High | **Opportunistic, not universal** |
| NNAPI (NDK) | Android neural network API (delegates to drivers) | Present historically; **deprecated in Android 15** | Useful for legacy inference delegation; inconsistent driver quality | Medium | **Legacy compatibility only** |
| Qualcomm QNN / AI Engine Direct | Vendor SDK targeting CPU/GPU/HTP (Hexagon) | Yes on Snapdragon platforms (device/SDK constraints apply) | Best route to Hexagon NPU performance for supported models | High | **Best Snapdragon performance path, vendor-locked** |
| LiteRT (TFLite) delegates | Runtime abstraction over NNAPI/GPU/XNNPACK/other delegates | Yes (app integration) | Practical production path for inference | Low-medium | **Recommended app-level inference route** |
| ONNX Runtime Mobile (NNAPI/QNN/etc EP) | Cross-runtime inference EPs | Possible depending EP/device packaging | Good for model portability; EP behavior varies | Medium | **Good portability layer** |
| Custom NPU kernels by app | Direct low-level NPU programming | Not generally available to normal apps | Not practical | Very high / blocked | **No (for general app developers)** |

## 3. Vulkan Compute on Android

### 3.1 Why Vulkan matters

Vulkan is the most realistic *cross-vendor GPU compute API* on Android because:

- It is part of the Android graphics/compute ecosystem.
- Adreno, Mali, and other modern mobile GPUs expose Vulkan.
- It supports compute shaders and explicit memory/dispatch control.
- It can be used without CUDA.

### 3.2 Feasibility for AI workloads

Feasible uses:

- Matrix multiplication / quantized matmul kernels.
- Convolution kernels.
- Attention kernels (with careful memory layout).
- LLM inference runtimes (e.g., ggml/llama.cpp Vulkan paths).

Constraints:

- Must ship/tune SPIR-V kernels per GPU behavior.
- Workgroup size, shared memory, subgroup behavior, and driver compiler bugs affect correctness/performance.
- FP16/INT8 shader support and performance vary.

### 3.3 Driver-risk evidence (important)

Public project reports (secondary evidence, not this project's tests) show real Vulkan-on-Adreno pitfalls:

- `llamadart-native` issue #244 documents Adreno 750 producing incorrect quantized output when certain shader/compiler feature combinations were used (integer-dot-related path), while other compiler/runtime combinations passed. This demonstrates **compiler/driver sensitivity**.
- `stable-diffusion-native` issue #2 reports Adreno 750 Vulkan pipeline creation crashes and other device-specific Vulkan/OpenCL instability for SD workloads on tested devices.

**Implication:** Vulkan is viable but needs a strict device matrix, shader feature gating, and correctness tests (golden outputs) per SoC/driver.

## 4. OpenCL on Android

### 4.1 Support status

- Adreno 750 advertises OpenCL 2.0 FP at platform/spec level.
- Unlike desktop OS environments, Android does not provide a universal, stable app-facing OpenCL guarantee across all vendors/OEM images.

### 4.2 Practical reality

- Some Snapdragon devices expose usable OpenCL drivers.
- Availability, library location, permissions, and reliability can vary.
- Performance can be good for some kernels but deployment is fragile.

### 4.3 Recommendation

Use OpenCL as an **optional backend** when detected and validated. Do not make it the only mobile GPU path.

## 5. Android NNAPI / NPU Access

### 5.1 NNAPI status

Android NDK docs (current page content as of 2026) state:

- NNAPI is available on Android 8.1 (API 27)+.
- NNAPI is designed for ML frameworks/runtimes, not typical direct app use.
- NNAPI was **deprecated in Android 15**.
- NNAPI can distribute work across accelerators (NN hardware, GPU, DSP) or CPU fallback.

AOSP Android 15 notes also state: "Starting in Android 15, the Neural Networks API (NNAPI NDK API) is deprecated..." (drivers/HAL continue in that context).

### 5.2 What this means for Flip6 (Android 17 target)

- NNAPI may still exist for compatibility on devices, but it is not a forward-looking primary API.
- New development should prefer LiteRT / vendor delegates / platform ML APIs that map to current accelerator paths.

### 5.3 NPU access reality

For Snapdragon/Adreno+Hexagon devices:

- **Indirect access (practical):** LiteRT NNAPI delegate (legacy), LiteRT Qualcomm delegate, ONNX Runtime QNN EP, Qualcomm AI Engine Direct (QNN), MediaPipe/ML Kit pathways where applicable.
- **Direct app-level custom NPU programming:** generally not available. QNN gives access to HTP backend but still through Qualcomm's SDK/runtime abstractions and supported operator/model constraints.

Also, the NPU path usually requires quantized models for HTP/NPU efficiency (QNN HTP commonly targets quantized workflows).

## 6. CPU + GPU Mixed Compute

### 6.1 Why mixed compute is the realistic mobile design

A phone has heterogeneous processors:

- CPU: flexible, control-heavy, good for ops not suited to GPU/NPU.
- GPU: parallel math, but driver/dispatch overhead.
- NPU: efficient quantized inference.

A practical runtime should schedule by operator characteristics:

| Op / task | Preferred processor (typical) |
|---|---|
| Control flow, tokenization, sampling prep, small ops | CPU |
| Quantized transformer blocks (supported) | NPU (HTP) |
| Custom parallel kernels / fallback acceleration | GPU (Vulkan) |
| Unsupported NPU ops | CPU or GPU fallback |

### 6.2 Costs/risks

- Synchronization overhead between CPU/GPU/NPU.
- Memory format conversions (layout/quantization/dequantization).
- Driver fallback unpredictability (NNAPI especially).
- Debugging complexity.

## 7. Mobile Memory Constraints

| Constraint | Impact on AI training/inference |
|---|---|
| 12 GB shared RAM | Model weights, activations, KV cache, OS, and app all compete |
| 76.8 GB/s bandwidth | Limits token generation and backprop throughput |
| No dedicated VRAM | No isolated large GPU memory pool |
| Android low-memory killing | Background/large processes may be killed |
| Storage speed (UFS 4.0) helps but not RAM | Checkpoint offload possible but slower than RAM |

### 7.1 Training memory multipliers

Training needs more than inference:

- Parameters
- Gradients
- Optimizer states (Adam-like can multiply parameter memory)
- Activations/intermediates (or recomputation cost)

For a 1B-parameter FP16 model, parameters alone are ~2 GB; full Adam training can exceed phone memory quickly. This is why only tiny-model or highly optimized training (LoRA/quantized/gradient checkpointing/micro-batching) is even discussable.

## 8. Charging-While-Training Feasibility

### 8.1 Technical possibility

Possible in principle if the app controls workload, thermals, and checkpoints.

### 8.2 Practical risks

- **Heat stacking:** charging + sustained compute increases temperature.
- **Throttling:** CPU/GPU clocks drop, making training unstable/slow.
- **Battery wear:** prolonged high temperature harms battery health.
- **User constraints:** phone may be unusable (hot, laggy).
- **Power budget instability:** sustained performance may still be lower than short bursts.

### 8.3 Recommendation

If attempted later (research phase only), use:

- thermal monitoring (ADPF thermal API / device signals),
- low duty-cycle bursts (compute/sleep windows),
- charge-state awareness,
- aggressive checkpointing,
- hard temperature/clock/failure stop conditions.

## 9. Thermal Control

Android provides power/thermal management concepts relevant to sustained workloads:

- **Sustained performance mode** (API/Power HAL concept; device support varies).
- **ADPF (Android Dynamic Performance Framework):** thermal headroom, performance hints, game mode, fixed performance mode.
- **Thermal status/headroom APIs** let apps reduce workload before severe throttling.

For AI training, a "thermal-aware scheduler" should:

1. Monitor thermal headroom/status.
2. Reduce batch/sequence/threads/frequency of compute steps.
3. Pause when severe.
4. Resume from checkpoint after cooldown.

## 10. Training Interruption / Checkpoint Recovery

This is mandatory on Android.

### 10.1 Interruption sources

- App backgrounding / process death.
- Thermal throttling or device protection shutdown.
- Battery drain.
- User switching apps.
- OS memory pressure.

### 10.2 Required checkpoint design

- Frequent small checkpoints (weights/adapter/optimizer slice as needed).
- Atomic write (write temp then rename).
- Versioned checkpoint metadata (step, LR, RNG state, data cursor, loss).
- Resume validation (hash/shape/dtype checks).
- Bounded checkpoint size; rotate old checkpoints.

### 10.3 Android background execution constraints

Long-running background work is constrained by Doze/app standby/background limits. Practical options depend on app type:

- Foreground service (with user-visible notification) for active long task.
- WorkManager for deferrable/background-safe tasks (not ideal for continuous high-load training).
- User-initiated data transfer / specialized foreground service types as policy allows.

For experimental training, a foreground, user-aware mode with explicit "training active" UI is more realistic than silent background training.

## 11. Background Learning Feasibility

| Mode | Feasibility | Notes |
|---|---|---|
| Foreground (screen on / user aware) | Medium | Best control; still thermal/battery limited |
| Foreground service (approved use case) | Low-medium | Policy/UX constraints; must be transparent |
| Background (WorkManager/Doze-limited) | Low | Interrupted, throttled, not suitable for continuous training |
| While device idle/charging overnight | Low-medium (experimental only) | Needs strict thermal limits and checkpointing; battery health risk |

## 12. Feasibility Matrix

| Scenario | Flip6 feasibility | Main blockers | Required mitigations |
|---|---|---|---|
| Quantized LLM inference (small model) | **Medium-high** | Memory bandwidth, thermals, runtime integration | 4-bit/8-bit quantization, Vulkan/QNN backend, small context |
| Vision/audio inference (mobile model) | **High** | Delegate compatibility | LiteRT/QNN/NNAPI legacy delegates |
| On-device micro-finetune (tiny adapter) | **Low-medium** | RAM, heat, runtime complexity, no standard mobile training stack | Tiny batches, gradient checkpointing, adapter-only, checkpoint/resume |
| Full model training | **Very low** | RAM, bandwidth, thermals, battery, OS interruptions | Not recommended on phone |
| Continuous background training | **Very low** | Android lifecycle/power policy + thermals | Foreground-only experimental mode |

## 13. Recommendation for Universal AI

1. Treat Android phone as **edge inference + adaptive learning node**, not primary trainer.
2. Use **Vulkan compute** as portable GPU path; add **QNN** as Snapdragon-optimized path.
3. Keep CPU fallback for correctness.
4. Design training as **checkpointed burst training** (minutes, not hours).
5. Prefer **adapter/low-rank/partial-parameter updates** over full-model training.
6. Make thermal and battery policy first-class runtime inputs.

## 14. Sources

- Android NDK NNAPI: https://developer.android.com/ndk/guides/neuralnetworks
- AOSP Android 15 (NNAPI deprecation): https://source.android.com/docs/whatsnew/android-15-release
- Android ADPF overview: https://developer.android.com/games/optimize/adpf
- Android ADPF thermal: https://developer.android.com/games/optimize/adpf/thermal
- AOSP performance/power management: https://source.android.com/docs/core/power/performance
- Qualcomm Snapdragon 8 Gen 3: https://www.qualcomm.com/smartphones/products/8-series/snapdragon-8-gen-3-mobile-platform
- Qualcomm AI Engine Direct SDK overview: https://deepwiki.com/qdsp6sw/qualcomm-ai-engine-direct-sdk
- ONNX Runtime QNN EP docs (backend options/constraints): https://onnxruntime.ai/docs/execution-providers/QNN-ExecutionProvider.html
- Qualcomm QNN/HTP backend guidance (third-party tutorial summary): https://github.com/DakeQQ/Tutorial-ONNX-Runtime-Execution-Providers/blob/main/Qualcomm/README.md
- Vulkan Adreno driver issue evidence (secondary): https://github.com/leehack/llamadart-native/issues/244
- Android GPU/Vulkan ML ecosystem issue evidence (secondary): https://github.com/leehack/stable-diffusion-native/issues/2
- Android background/work/power policy (general): https://developer.android.com/about/versions/oreo/background, https://developer.android.com/develop/background-work/background-tasks/persistent

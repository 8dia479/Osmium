# Hardware Overview — Universal AI (Phase 0)

> **Project:** Universal AI — Hardware Research Phase 0  
> **Date:** 2026-12-13 (research compilation date)  
> **Scope:** Public-spec research only. No device access, no SSH/ADB/Termux, no benchmarks executed, no model training/inference runs, no TinyTrain code reused.  
> **Method:** Official vendor documentation first (Qualcomm, Samsung, NVIDIA, Android Developers, Android Open Source Project), supplemented by reputable third-party spec aggregators and technical reviews. Every major number is labeled as **official/spec-sheet**, **vendor-stated**, **third-party derived/estimated**, or **unmeasured**.

## 1. Purpose

This document defines the Phase 0 hardware baseline for a future **Universal AI Training & Runtime** project. The immediate targets are:

- **Mobile/edge device:** Samsung Galaxy Z Flip6 (Snapdragon 8 Gen 3 for Galaxy, Adreno 750, 12 GB LPDDR5X, Android 17 target environment as specified by the project).
- **Desktop GPU reference:** NVIDIA GeForce RTX 3060 12 GB (Ampere GA106).

The goal is to determine what is *plausible* for on-device AI compute, where the hard limits are, and what abstraction strategy can support heterogeneous hardware later (NVIDIA/AMD/Intel GPUs, iGPUs, ARM/x86 CPUs, Android phones, mobile NPUs).

## 2. Target Hardware Snapshot

| Category | Galaxy Z Flip6 (project target) | RTX 3060 12 GB (reference) | Evidence type |
|---|---|---|---|
| SoC / GPU | Qualcomm Snapdragon 8 Gen 3 for Galaxy (SM8650-AC), Adreno 750 | NVIDIA GA106 (Ampere), GeForce RTX 3060 12 GB | Official/vendor + third-party |
| CPU | 1× Cortex-X4 @ up to 3.39/3.4 GHz + 3× Cortex-A720 @ 3.1/3.15 GHz + 2× Cortex-A720 @ 2.9/2.96 GHz + 2× Cortex-A520 @ 2.2/2.27 GHz (8-core, ARMv9.2) | Host CPU dependent (desktop system) | Samsung/GSMArena/NanoReview (minor clock notation differences across sources) |
| GPU clock | Up to ~1000 MHz for "for Galaxy" Adreno 750 (third-party/vendor-derived; Qualcomm generic page states Adreno 750 without a single public max clock number) | Base 1320 MHz / Boost 1777 MHz | Samsung/NanoReview/Notebookcheck; NVIDIA spec |
| GPU execution units | 6 Adreno compute units / 1536 ALUs (FP32 lane accounting varies by source; see Flip6 analysis) | 28 SMs, 3584 CUDA cores, 112 Tensor Cores (3rd gen), 28 RT Cores (2nd gen) | NanoReview/CPU-Monkey/DeviceInfo; NVIDIA/TechPowerUp |
| Memory (system/VRAM) | 12 GB LPDDR5X (shared CPU/GPU/NPU) | 12 GB GDDR6 (dedicated VRAM) | Samsung/GSMArena; NVIDIA |
| Memory bus / bandwidth | 4×16-bit LPDDR5X, 4800 MHz, **76.8 GB/s** theoretical peak | 192-bit GDDR6, 15 Gbps effective, **360 GB/s** | NanoReview/Qualcomm platform data; NVIDIA |
| FP32 compute (peak) | **Not officially published by Qualcomm.** Third-party estimates range ~2.3–3.1 TFLOPS depending on clock/ALU counting (see `FLIP6_GPU_ANALYSIS.md`) | **12.74 TFLOPS** (FP32, shader) | Third-party derived; NVIDIA/TechPowerUp |
| FP16 compute (peak) | **Not officially published.** Some sources claim 2:1 FP16 over FP32 for Adreno; others report inconsistent numbers. Treat as **uncertain/estimated**. | **12.74 TFLOPS** non-tensor FP16 (1:1) / **~25.5 TFLOPS** tensor FP16/BF16 dense (101.9 TFLOPS sparse FP16-capable tensor throughput class varies by reporting) | Third-party; NVIDIA/TechPowerUp |
| INT8 / AI throughput | NPU/AI Engine claimed strong (Qualcomm: up to 98% faster Hexagon NPU vs prior gen; platform-level AI claims). No public per-op TOPS figure for the phone SKU in the official product brief. Third-party "35 TOPS" claims exist but are not official Qualcomm Flip6 SKU documentation. | **101.9 INT8 TOPS** dense tensor (203.8 sparse) per TechPowerUp/NVIDIA-derived spec sheets; 13 shader TFLOPS / 101 tensor TOPS marketing figure from NVIDIA launch materials | Qualcomm product brief/AIE whitepaper; NVIDIA/WCCFTech/TechPowerUp |
| API / compute stack | Vulkan 1.3, OpenCL 2.0 FP, OpenGL ES 3.2, DirectX 12 (platform capability listing) | CUDA 8.6, DirectX 12 Ultimate, Vulkan 1.3, OpenGL 4.6, OpenCL (via NVIDIA driver) | Qualcomm; NVIDIA |
| AI software stack | Android NNAPI (deprecated in Android 15, still present), Qualcomm AI Engine Direct (QNN), LiteRT/TFLite delegates, ONNX Runtime QNN EP, Vulkan/OpenCL custom kernels | CUDA, cuDNN, TensorRT, PyTorch/TensorFlow, Vulkan compute, OpenCL | AOSP/Android Dev; Qualcomm; NVIDIA |
| Power envelope | Phone SoC-class; whole-device battery 4000 mAh, 25 W wired charging. Sustained power limited by thermal envelope (no official GPU TDP published) | 170 W board TGP | Samsung spec; NVIDIA |
| Sustained behavior | Foldable chassis, vapor chamber present (Flip6 first), but still throttles under sustained GPU/CPU stress; peak surface temps ~44 °C reported in third-party tests | Desktop cooling dependent; sustained clocks generally stable with adequate cooling/power | Android Authority/Sammobile/Notebookcheck; general NVIDIA design |

## 3. What the Numbers Mean (and What They Do Not)

### 3.1 Peak FLOPS are not usable AI performance
Peak arithmetic throughput is a ceiling. Real AI workload throughput depends on:

- Memory bandwidth (weights/activations/KV-cache movement).
- Memory capacity and fragmentation (can the model fit?).
- Precision support actually exposed by the runtime/driver (FP16/INT8/NPU path).
- Kernel quality (vendor libraries vs custom shaders).
- Thermal throttling and power policy.
- Synchronization/dispatch overhead (especially harmful on mobile GPUs).

### 3.2 Mobile "shared memory" changes the bottleneck
The Flip6's 12 GB LPDDR5X is shared among CPU, GPU, NPU, camera ISP, modem, and OS. The GPU does not own a dedicated high-bandwidth VRAM pool like the RTX 3060. This means:

- Less effective memory available for AI models than nominal 12 GB.
- Lower bandwidth (76.8 GB/s vs 360 GB/s) and higher contention.
- Better latency to CPU-accessible buffers in some patterns, but much lower peak throughput.

### 3.3 Training vs inference are different problems
- **Inference** can be feasible on mobile for small/quantized models when delegates are mature.
- **Training** is much harder: optimizer states, gradients, activations, checkpointing, and backward passes multiply memory and bandwidth pressure. On a 12 GB shared-memory phone with thermal limits, training is constrained to very small models, tiny batches, short runs, or heavily optimized/partial training.

## 4. Platform Capability Matrix (Phase 0)

| Capability | Flip6 / Adreno 750 | RTX 3060 12 GB | Confidence |
|---|---|---|---|
| FP32 shader math | Yes (Vulkan/OpenCL/GL ES compute capability exposed at platform level) | Yes (CUDA + shaders) | High |
| FP16 shader math | Likely supported in GPU APIs/drivers; practical performance/precision depends on driver path | Yes (1:1 FP32 in CUDA cores for FP16 shader on GA106; Tensor Cores accelerate matrix FP16/BF16) | Medium (mobile) / High (NVIDIA) |
| INT8 matrix acceleration | Primarily via Hexagon NPU / QNN / NNAPI delegates; GPU INT8 via OpenCL/Vulkan kernels possible but not equivalent to desktop tensor cores | Yes (Tensor Cores, INT8) | Medium / High |
| Vulkan compute | Supported (Vulkan 1.3 advertised). Real-world ML kernels may hit driver/compiler bugs (see Android AI compute notes) | Supported (Vulkan 1.3) | High (support) / Medium (ML robustness on mobile) |
| OpenCL | Adreno advertises OpenCL 2.0 FP; Android app access is not standardized/guaranteed across all OEM images | Supported by NVIDIA driver on desktop OS | Medium / High |
| CUDA | No | Yes (SM 8.6) | High |
| On-device training practicality | Low-to-moderate for tiny models/micro-batches; high engineering risk | Moderate for small/medium models (12 GB VRAM limit) | Medium (qualitative) |

## 5. Key Findings (Executive)

1. **The Flip6 is an inference-first mobile AI target, not a training workstation.** Its Adreno 750 + Hexagon NPU can run quantized inference workloads, but sustained training is constrained by 76.8 GB/s shared memory, thermal throttling, and battery/OS limits.
2. **RTX 3060 12 GB is structurally superior for training.** It offers ~4.7× theoretical memory bandwidth, dedicated 12 GB VRAM, mature CUDA/Tensor Core software, and far higher sustainable compute.
3. **The biggest Flip6 training bottleneck is memory+thermals, not just raw FLOPS.** Even if peak FP32 looks "TFLOPS-class," sustained bandwidth, shared RAM, and heat dissipation cap real workloads.
4. **The most realistic mobile GPU path is Vulkan compute (portable) with cautious kernel selection; OpenCL is device/OEM-fragile.** NPU access is best through platform runtimes (LiteRT/QNN/NNAPI legacy) rather than direct app-level custom kernels.
5. **A universal backend must be an abstraction layer, not a CUDA clone.** Design around capability discovery, buffer/queue/execution-graph primitives, and backend-specific kernel packs (Vulkan, CUDA, Metal, CPU, NPU delegates).

## 6. Deliverables in This Phase

- `HARDWARE_OVERVIEW.md` (this file)
- `FLIP6_GPU_ANALYSIS.md`
- `RTX3060_ANALYSIS.md`
- `GPU_COMPARISON.md`
- `ANDROID_AI_COMPUTE.md`
- `UNIVERSAL_BACKEND_RESEARCH.md`
- `HARDWARE_RESEARCH_SUMMARY.md`

## 7. Sources

### Official / primary
- Qualcomm Snapdragon 8 Gen 3 product page: https://www.qualcomm.com/smartphones/products/8-series/snapdragon-8-gen-3-mobile-platform
- Qualcomm product brief (SM8650Q-AB): https://www.qualcomm.com/content/dam/qcomm-martech/dm-assets/documents/Snapdragon-8-Gen-3-SM8650-Q-AB-Product-Brief.pdf
- Qualcomm on-device generative AI whitepaper (Hexagon NPU / AI Engine): https://www.qualcomm.com/content/dam/qcomm-martech/dm-assets/documents/Unlocking-on-device-generative-AI-with-an-NPU-and-heterogeneous-computing.pdf
- Samsung Galaxy Z Flip6 official support specs: https://www.samsung.com/levant/support/model/SM-F741BLBAMEA/
- NVIDIA GeForce RTX 3060 family page (spec table): https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3060-3060ti/
- NVIDIA Ampere GA102 GPU architecture whitepaper (A100 tensor-core behavior; architectural background): https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.pdf
- Android NDK Neural Networks API guide (NNAPI): https://developer.android.com/ndk/guides/neuralnetworks
- Android AOSP Android 15 release notes (NNAPI deprecation note): https://source.android.com/docs/whatsnew/android-15-release
- Android ADPF / thermal / power management: https://developer.android.com/games/optimize/adpf, https://developer.android.com/games/optimize/adpf/thermal, https://source.android.com/docs/core/power/performance

### Secondary (spec aggregators / reviews; used for cross-checks)
- GSMArena Galaxy Z Flip6 specs: https://www.gsmarena.com/samsung_galaxy_z_flip6-13192.php
- NanoReview Snapdragon 8 Gen 3: https://nanoreview.net/en/soc/qualcomm-snapdragon-8-gen-3
- NanoReview Galaxy Z Flip6: https://nanoreview.net/en/phone/samsung-galaxy-z-flip-6
- Notebookcheck Adreno 750: https://www.notebookcheck.net/Qualcomm-Adreno-750-GPU-Benchmarks-and-Specs.762136.0.html
- Notebookcheck RTX 3060: https://www.notebookcheck.net/NVIDIA-GeForce-RTX-3060-Desktop-GPU-Benchmarks-and-Specs.579000.0.html
- TechPowerUp RTX 3060 12 GB: https://www.techpowerup.com/gpu-specs/geforce-rtx-3060-12-gb.c3682
- Android Authority Flip6 vapor chamber / sustained performance test: https://www.androidauthority.com/galaxy-z-flip-6-benchmarks-3458862/
- Samsung Galaxy Z Flip6 Wikipedia (spec summary; cross-checked): https://en.wikipedia.org/wiki/Samsung_Galaxy_Z_Flip_6

*Note: Third-party numbers (FLOPS, clocks, TOPS, benchmark scores) were cross-checked where possible but may differ by SKU, measurement method, or counting convention. No claim in this document is based on first-hand benchmark execution.*

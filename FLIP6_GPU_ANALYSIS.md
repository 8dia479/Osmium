# Flip6 GPU / SoC Analysis — Galaxy Z Flip6 (Snapdragon 8 Gen 3 for Galaxy)

> **Project:** Universal AI — Hardware Research Phase 0  
> **Date:** 2026-12-13  
> **Scope:** Public documentation/spec analysis only. No device access, no benchmark execution, no model training.  
> **Target device (project spec):** Samsung Galaxy Z Flip6, Snapdragon 8 Gen 3 for Galaxy, Adreno 750, 12 GB LPDDR5X, Android 17 environment.

## 1. Device & SoC Identity

| Item | Value | Evidence / confidence |
|---|---|---|
| Device | Samsung Galaxy Z Flip6 (SM-F741x family) | Samsung / GSMArena / Wikipedia |
| SoC | Qualcomm Snapdragon 8 Gen 3 for Galaxy (SM8650-AC) | Samsung (Levant support page), GSMArena, NanoReview |
| CPU configuration | 1× Cortex-X4 @ 3.39 GHz + 3× Cortex-A720 @ 3.1 GHz + 2× Cortex-A720 @ 2.9 GHz + 2× Cortex-A520 @ 2.2 GHz (GSMArena). Samsung Korea lists 3.4/3.15/2.96/2.27 GHz. Minor notation differences reflect rounding/marketing. | **Official/third-party (high confidence on configuration, minor clock notation variance)** |
| Process | 4 nm (TSMC N4P / 4 nm class per vendor/third-party) | Qualcomm/Samsung/Notebookcheck |
| GPU | Qualcomm Adreno 750 | Qualcomm/Samsung |
| NPU / AI | Qualcomm Hexagon NPU (AI Engine) | Qualcomm product brief / whitepaper |
| RAM | 12 GB LPDDR5X | Samsung/GSMArena/NanoReview/DeviceInfo |
| Storage | 256/512 GB UFS 4.0 (not directly relevant to compute) | Samsung/GSMArena |
| Battery / charging | 4000 mAh; 25 W wired / 15 W wireless / 4.5 W reverse wireless | Samsung/GSMArena |
| Cooling | Vapor chamber (first in Flip line; Android Authority reports 150% larger than S23 Ultra's vapor chamber) | Android Authority (secondary) |
| OS target (project) | Android 17 environment | Project specification |

## 2. Adreno 750 GPU Architecture (Publicly Known)

Qualcomm publishes limited low-level microarchitectural detail for Adreno GPUs compared with NVIDIA desktop GPUs. The analysis below separates **officially stated** facts from **third-party estimates**.

### 2.1 Officially stated / platform-level facts

From Qualcomm's Snapdragon 8 Gen 3 product page and product brief:

- GPU: Qualcomm Adreno.
- Graphics APIs: **OpenGL ES 3.2, OpenCL 2.0 FP, Vulkan 1.3**.
- GPU performance claim: "up to 25% improved performance and 25% better power efficiency" (vs prior generation, Qualcomm claim).
- Gaming features: hardware-accelerated ray tracing with global illumination, Unreal Engine 5.2 Lumen support claim, Adreno Frame Motion Engine 2.0, Snapdragon Game Super Resolution.
- HLOS support includes Android.

Qualcomm does **not** publish (on the public product page/brief): ALU count, TMU/ROP counts, cache sizes, peak FP32/FP16/INT8 GPU TOPS, memory bandwidth limits per IP block, or a formal CUDA-like compute capability table.

### 2.2 Third-party architectural estimates (not official)

| Attribute | Commonly reported value | Source(s) | Confidence |
|---|---:|---|---|
| Adreno generation | Adreno 700-series | Notebookcheck / NanoReview | Medium |
| GPU frequency (8 Gen 3) | 903 MHz (base/typical listing) | NanoReview/CPU-Monkey | Medium |
| GPU frequency (8 Gen 3 for Galaxy) | ~1000 MHz | Samsung Korea spec / NanoReview / Notebookcheck | Medium-high (consistent across multiple sources) |
| Compute units / pipelines | 6 CUs / 6 pipelines (reporting varies) | NanoReview / CPU-Monkey | Low-medium (vendor not explicit) |
| Shading units / ALUs | 1536 (NanoReview) / 1280 (CPU-Monkey FP32 calc implies different count) | NanoReview / CPU-Monkey | **Low (conflicting)** |
| FP32 peak | ~2.77 TFLOPS (NanoReview, 903 MHz) to ~3.07 TFLOPS ("for Galaxy") | NanoReview | **Derived estimate** |
| FP32 peak (alternate) | 2.29 TFLOPS @ 0.9 GHz | CPU-Monkey | **Derived estimate (conflicting method)** |
| FP16 peak (alternate) | 4.57 TFLOPS @ 0.9 GHz | CPU-Monkey | **Derived estimate** |
| Vulkan | 1.3 | Qualcomm / Notebookcheck / NanoReview | High |
| OpenCL | 2.0 FP | Qualcomm / NanoReview | High |
| Ray tracing | Hardware-accelerated (mobile RT) | Qualcomm / CPU-Monkey | High (feature exists), low (no throughput spec) |

**Interpretation:** The Adreno 750 is clearly a high-end mobile GPU with modern graphics/compute API support. However, **exact compute-unit counts and FLOPS must be treated as estimates** because Qualcomm does not publish a desktop-style shader-core specification. For planning, use ranges, not a single "official TFLOPS" number.

## 3. Clock and Theoretical Compute Throughput

### 3.1 Why FLOPS numbers conflict

Third-party sites use different assumptions:

- Different assumed ALU counts (e.g., 1536 vs 1280 equivalent lanes).
- Different clocks (903 MHz generic vs 1000 MHz for Galaxy).
- FP16 counted as 2× FP32 on some sites, 1:1 on others depending on pipeline definition.
- "GFLOPS" naming is sometimes inconsistent in community posts.

### 3.2 Practical planning range (derived, not official)

Using the most common third-party assumption (1536 FP32 ALUs, 2 FLOPs/FMA per cycle):

| Variant | Assumed clock | Derived FP32 peak | Derived FP16 peak (if 2:1) | Status |
|---|---:|---:|---:|---|
| Snapdragon 8 Gen 3 (generic) | 903 MHz | 1536 × 2 × 0.903 = **2.77 TFLOPS** | **5.55 TFLOPS** | Derived estimate |
| Snapdragon 8 Gen 3 for Galaxy | 1000 MHz | 1536 × 2 × 1.000 = **3.07 TFLOPS** | **6.14 TFLOPS** | Derived estimate |

If the actual ALU count is lower (as some databases imply), real peak FP32 would be lower. **No official Qualcomm confirmation** was found for these exact values.

### 3.3 What this means for AI

Even at ~2.8–3.1 TFLOPS FP32 peak (estimated), the Flip6 is far below desktop GPUs in sustained matrix throughput because:

- Mobile GPU clocks throttle under heat/power limits.
- Memory bandwidth is only 76.8 GB/s.
- There are no desktop-class tensor cores exposed as CUDA tensor ops.
- Runtime/driver overhead for compute dispatch is proportionally larger.

## 4. Precision / Numeric Format Support

| Format | Hardware/platform support | Practical AI usability on Android | Confidence |
|---|---|---|---|
| FP32 | Yes (GPU compute APIs support float32; CPU supports FP32) | Usable, but highest bandwidth/power cost; often too slow for large models | High |
| FP16 | Adreno/Vulkan/OpenCL ecosystems generally support FP16; Qualcomm platform supports mixed precision AI workflows. Exact Adreno 750 FP16 throughput not officially published. | Common for mobile inference acceleration; must validate per kernel/driver | Medium |
| BF16 | Not advertised as a primary Adreno GPU compute format in public Snapdragon 8 Gen 3 materials | Generally not a mobile GPU target; CPU/NPU paths vary | Low-medium |
| INT8 | Strongly relevant for NPU and quantized inference (QNN/LiteRT/NNAPI delegates historically) | Best practical path for on-device inference throughput/efficiency | High (for quantized inference generally) |
| INT4 | Supported in Qualcomm AI stack narratives for LLM-era quantization (platform/AI Engine claims; tooling dependent) | Useful for LLM inference with compatible runtime; training use is specialized | Medium |

**Important:** "Support exists" does not mean "easy to use from an arbitrary app." NPU INT8/INT4 acceleration is typically accessed through vendor/runtime stacks, not direct raw kernel programming.

## 5. Memory Subsystem

| Property | Value | AI implication |
|---|---:|---|
| RAM size | 12 GB LPDDR5X | Total pool is shared by Android, apps, GPU, NPU, camera, etc. Model + runtime + activations must fit in a contested pool. |
| Memory type | LPDDR5X | Mobile-optimized power/latency; much lower bandwidth than desktop GDDR6. |
| Memory frequency | 4800 MHz (NanoReview/spec sheets) | High for mobile, but bus width limits peak bandwidth. |
| Bus | 4×16-bit (64-bit total) | 76.8 GB/s theoretical peak. |
| Peak bandwidth | 76.8 GB/s | Major bottleneck for transformer/LLM inference and any training workload. |
| GPU memory model | Unified/shared memory with CPU/NPU | Zero-copy patterns are possible in principle, but OS/driver constraints apply; no dedicated VRAM. |

### Practical memory budget (rough, unmeasured)

On a 12 GB phone, the OS and background services can consume several GB. A realistic AI workload may only have a fraction of RAM available without aggressive process management. This is a planning risk for:

- Local LLM inference (weights + KV cache).
- Training (weights + gradients + optimizer state + activations).
- Checkpoint saving (temporary storage spikes).

## 6. GPU Compute Accessibility on Android

### 6.1 Vulkan

- **Support:** Vulkan 1.3 is advertised by Qualcomm for Snapdragon 8 Gen 3 / Adreno 750.
- **Use for AI:** Viable for custom compute shaders (matmul/conv/attention kernels), and used by projects like llama.cpp Vulkan backend.
- **Real-world caveat:** Driver/compiler maturity varies by vendor and SoC. Public issue reports show Adreno Vulkan shader/compiler bugs can produce crashes or incorrect outputs on some kernels/builds (example evidence: llamadart/ggml Vulkan Adreno issues). This is a **portability/validation risk**, not a reason to reject Vulkan.

### 6.2 OpenCL

- **Support:** Adreno 750 advertises OpenCL 2.0 FP (platform spec tables).
- **Use for AI:** Historically used for mobile ML compute; some runtimes can leverage it.
- **Real-world caveat:** OpenCL is not a uniformly supported Android application API across OEMs. Access may depend on vendor libraries, permissions, and device image. Treat as **opportunistic**, not universal.

### 6.3 Android NNAPI

- **Status:** NNAPI NDK API available since API 27 but **deprecated in Android 15** (AOSP release notes). Android 17 target means NNAPI should be considered legacy/compatibility, not a new primary investment.
- **Role:** Useful as a legacy delegation layer when drivers are good; behavior/quality varies by OEM driver.
- **Training:** Not a training API; inference-oriented.

### 6.4 Qualcomm AI Engine Direct / QNN

- **Status:** Official Qualcomm SDK route for CPU/GPU/HTP (Hexagon) backends.
- **Pros:** Closest path to real NPU performance.
- **Cons:** Vendor-specific, model/operator constraints, quantization workflow, deployment complexity; not a universal cross-vendor backend.

## 7. Thermal / Power / Sustained Performance

### 7.1 Form-factor constraints

The Flip6 is a thin foldable (187 g, 4000 mAh). It has less thermal mass and less sustained dissipation headroom than slab flagships and far less than desktop GPUs.

### 7.2 Evidence from third-party sustained tests

Android Authority (Flip6 benchmark article, 2024) reported:

- A vapor chamber was added (first Z Flip with vapor chamber; described as 150% larger than S23 Ultra's).
- 3DMark Wild Life Extreme stress: Flip6 stability 46.4% vs S24 47.9%; Solar Bay 48.0% vs 43.6% (mixed comparison, but close to S24 class).
- Flip6 reached ~40 °C quickly and peaked around **44.2 °C** (vs 41.1 °C reported for Flip5 in that test).
- Conclusion: vapor chamber improves stability somewhat but does not eliminate heat/throttling.

Notebookcheck/other reviews similarly observed throttling under sustained stress (e.g., 3DMark stress stability values below 70%, depending on test).

### 7.3 Implications for AI training

- Long training loops will trigger thermal throttling and frequency drops.
- Sustained wattage will drain 4000 mAh quickly; charging while training adds heat.
- Background execution limits (Android lifecycle, process death, Doze/app standby) can interrupt long runs.
- A practical training design would need checkpointing, resumability, thermal-aware scheduling, and short compute bursts.

## 8. AI Capability Assessment (Flip6)

### 8.1 Strengths

- Modern high-end mobile GPU (Vulkan 1.3/OpenCL 2.0 FP).
- Strong NPU/AI Engine ecosystem for quantized inference.
- 12 GB RAM is good for a phone (better than 8 GB class for model residency).
- Unified memory can avoid some copies when using CPU+GPU/NPU coordinated runtimes.

### 8.2 Weaknesses / risks

- No official public GPU FLOPS/TOPS spec; performance planning is uncertain.
- 76.8 GB/s memory bandwidth is low for large-model training/inference.
- Shared memory with OS and other subsystems.
- Thermal throttling in foldable form factor.
- Android background restrictions and vendor-specific driver behavior.
- NNAPI deprecated; vendor NPU access fragmented.

### 8.3 Bottom line

**Flip6 is suitable as an experimental on-device inference node and a constrained micro-training/finetuning research target.** It is not suitable as a primary model-training machine. The realistic role is: run small quantized models, test mobile runtime behavior, and validate edge-friendly training strategies (tiny models, adapter-style updates, federated/partial training, checkpointed bursts).

## 9. Sources

- Qualcomm Snapdragon 8 Gen 3 Mobile Platform: https://www.qualcomm.com/smartphones/products/8-series/snapdragon-8-gen-3-mobile-platform
- Qualcomm product brief PDF: https://www.qualcomm.com/content/dam/qcomm-martech/dm-assets/documents/Snapdragon-8-Gen-3-SM8650-Q-AB-Product-Brief.pdf
- Qualcomm AI Engine Direct / QNN overview (DeepWiki mirror of docs): https://deepwiki.com/qdsp6sw/qualcomm-ai-engine-direct-sdk
- Qualcomm whitepaper (NPU/heterogeneous compute): https://www.qualcomm.com/content/dam/qcomm-martech/dm-assets/documents/Unlocking-on-device-generative-AI-with-an-NPU-and-heterogeneous-computing.pdf
- Samsung Galaxy Z Flip6 (Levant) specs: https://www.samsung.com/levant/support/model/SM-F741BLBAMEA/
- Samsung Korea Galaxy Z Flip6 specs: https://www.samsung.com/sec/smartphones/galaxy-z-flip6-sm-f741/SM-F741NZSAKOO/
- GSMArena Galaxy Z Flip6: https://www.gsmarena.com/samsung_galaxy_z_flip6-13192.php
- NanoReview Snapdragon 8 Gen 3: https://nanoreview.net/en/soc/qualcomm-snapdragon-8-gen-3
- NanoReview Galaxy Z Flip6: https://nanoreview.net/en/phone/samsung-galaxy-z-flip-6
- Notebookcheck Adreno 750: https://www.notebookcheck.net/Qualcomm-Adreno-750-GPU-Benchmarks-and-Specs.762136.0.html
- CPU-Monkey Adreno 750: https://www.cpu-monkey.com/en/igpu-qualcomm_adreno_750
- Android Authority Flip6 benchmarks/vapor chamber: https://www.androidauthority.com/galaxy-z-flip-6-benchmarks-3458862/
- Android NNAPI (NDK): https://developer.android.com/ndk/guides/neuralnetworks
- Android 15 release notes (NNAPI deprecation): https://source.android.com/docs/whatsnew/android-15-release
- Android power/performance management: https://source.android.com/docs/core/power/performance
- Android ADPF thermal: https://developer.android.com/games/optimize/adpf/thermal
- Public Vulkan driver-compat evidence (Adreno): https://github.com/leehack/llamadart-native/issues/244, https://github.com/leehack/stable-diffusion-native/issues/2

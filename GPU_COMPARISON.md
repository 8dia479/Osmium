# GPU Comparison — Galaxy Z Flip6 (Adreno 750) vs RTX 3060 12 GB

> **Project:** Universal AI — Hardware Research Phase 0  
> **Date:** 2026-12-13  
> **Scope:** Public-spec comparison only. No local benchmarks were executed. No device was accessed.  
> **Rule:** Where no first-hand or reliable public measurement is available for the *exact* comparison metric, it is marked **미측정 (not measured)**.

## 1. Comparison Targets

| Item | Flip6 / Adreno 750 (mobile SoC GPU) | RTX 3060 12 GB (desktop discrete GPU) |
|---|---|---|
| Device class | Foldable smartphone (Galaxy Z Flip6, SM8650-AC) | Desktop PCIe graphics card |
| Silicon | Snapdragon 8 Gen 3 for Galaxy, Adreno 750 | GA106, Ampere |
| Memory | 12 GB LPDDR5X shared | 12 GB GDDR6 dedicated |
| Power envelope | Phone SoC thermal/power budget (no published GPU TDP) | 170 W board TGP |
| Primary AI stack | Android NNAPI (legacy/deprecated), QNN, LiteRT delegates, Vulkan/OpenCL | CUDA/cuDNN/TensorRT/PyTorch/Vulkan/OpenCL |

## 2. Side-by-Side Spec Comparison

| Metric | Adreno 750 (Flip6 / 8 Gen 3 for Galaxy) | RTX 3060 12 GB | Winner / note |
|---|---:|---:|---|
| Peak FP32 (shader) | ~2.77–3.07 TFLOPS **(third-party derived, not official)** | 12.74 TFLOPS (official/TechPowerUp) | RTX 3060 by ~4.1–4.6× (theoretical) |
| Peak FP16 | ~5.5–6.1 TFLOPS **if 2:1 assumption holds (derived, uncertain)** | 12.74 TFLOPS shader FP16 (1:1) + ~25.5 TFLOPS tensor FP16 dense (reported) | RTX 3060 clearly stronger for tensor workloads; FP16 comparison depends on path |
| INT8 matrix / AI throughput | No official GPU TOPS; NPU path exists via Hexagon (platform AI claims, not public per-SKU TOPS). **미측정 (comparable public TOPS unavailable)** | 101.9 TOPS dense / 203.8 TOPS sparse (Tensor INT8) | RTX 3060 has published, programmable tensor INT8 throughput |
| Memory capacity | 12 GB shared LPDDR5X | 12 GB dedicated GDDR6 | Tie on nominal size; RTX better for isolation/usability |
| Memory bandwidth | 76.8 GB/s (LPDDR5X, 64-bit) | 360 GB/s (GDDR6, 192-bit) | RTX 3060 by ~4.7× |
| Memory latency / locality model | Unified memory with CPU/NPU (potential low-copy) | Discrete VRAM; PCIe transfers needed for host-device copies | Different tradeoff; unified helps small mobile pipelines |
| L2 cache | Not publicly disclosed | 3 MB | **미측정 / incomplete comparison** |
| Compute API maturity for AI | Vulkan/OpenCL available but mobile-driver-fragile; CUDA absent | CUDA + TensorRT + mature libraries | RTX 3060 dominant |
| Tensor/matrix acceleration | NPU (Hexagon) separate from GPU; GPU has no CUDA tensor cores | 112 third-gen Tensor Cores | RTX 3060 dominant for GPU training |
| Sustained power budget | Phone envelope (watts-class sustained, throttles) | 170 W board power | RTX 3060 dominant |
| Thermal behavior under sustained load | Throttles; Flip6 hit ~44.2 °C peak in AA stress context; stability < 50% in some 3DMark stress runs | Stable with desktop cooling (workload/board dependent) | RTX 3060 dominant |
| Energy efficiency (perf/W) | Likely good for low-power inference (mobile SoC design) | Good for desktop class, but much higher absolute power | **미측정 (no common workload measurement)** |

## 3. Matrix Operation Comparison (AI Core Primitive)

Matrix multiplication (GEMM) dominates most training and many inference workloads.

### 3.1 FP32 GEMM

| Aspect | Adreno 750 | RTX 3060 |
|---|---|---|
| Theoretical peak | ~2.77–3.07 TFLOPS (derived) | 12.74 TFLOPS |
| Memory bandwidth feeding GEMM | 76.8 GB/s | 360 GB/s |
| Software libraries | No CUDA/cuBLAS; custom Vulkan/OpenCL kernels or vendor SDK paths | cuBLAS/CUTLASS/cuDNN highly optimized |
| Expected practical outcome | **미측정.** Likely far below peak due bandwidth/dispatch/thermal limits | **미측정.** Much higher and more predictable; still below peak depending on shape |

**Conclusion:** For FP32 matrix math, RTX 3060 has a structural advantage in raw compute, bandwidth, and kernel maturity. Adreno 750 may only be competitive for tiny matrices or latency-tolerant, thermally short workloads.

### 3.2 FP16 GEMM

| Aspect | Adreno 750 | RTX 3060 |
|---|---|---|
| Theoretical peak | Uncertain; 5.5–6.1 TFLOPS only if 2:1 assumption applies | 25.5 TFLOPS tensor dense (reported), 12.74 TFLOPS shader |
| Acceleration path | Vulkan/OpenCL FP16 kernels or NPU delegate workflows | Tensor Cores via CUDA libraries |
| Numerical behavior | Driver/runtime dependent | Well-defined in CUDA/Tensor Core ecosystems |
| Practical training use | Limited/experimental | Common (mixed precision) |

**Conclusion:** RTX 3060 is clearly better for FP16 training/inference. Adreno 750 FP16 is plausible for inference kernels but not a proven training workhorse.

### 3.3 INT8 GEMM / quantized inference

| Aspect | Adreno 750 | RTX 3060 |
|---|---|---|
| Published throughput | No official comparable GPU TOPS; Hexagon NPU is the real INT8 target | 101.9 TOPS dense tensor (203.8 sparse) |
| Typical access path | QNN/NNAPI/LiteRT delegates, or custom GPU kernels | TensorRT/cuDNN/CUDA kernels |
| Portability | Vendor-specific for best results | NVIDIA-specific but standardized in NVIDIA ecosystem |
| Practical role | Best path for mobile inference | Strong path for desktop inference |

**Conclusion:** On Flip6, INT8 performance depends mostly on **NPU delegate quality**; on RTX 3060, INT8 is a first-class GPU tensor path. Direct apples-to-apples TOPS comparison is **미측정**.

## 4. Memory Bandwidth / Capacity / Latency

| Aspect | Adreno 750 / Flip6 | RTX 3060 | Impact |
|---|---|---|---|
| Capacity | 12 GB shared | 12 GB dedicated | Shared memory reduces effective availability on Flip6 |
| Bandwidth | 76.8 GB/s | 360 GB/s | RTX can feed compute units far better |
| Memory type | LPDDR5X | GDDR6 | Different optimization targets (power vs bandwidth) |
| Bus | 64-bit | 192-bit | Fundamental bandwidth gap |
| Host-device copy | Usually unnecessary (unified) | Required over PCIe for host<->GPU transfers | Flip6 advantage for small fused pipelines |
| Contention | High (OS/camera/modem/NPU/GPU/CPU share) | Mostly GPU workload contention | Flip6 unpredictable under real phone use |

### Why bandwidth dominates

For many LLM inference steps (especially token generation), performance is memory-bandwidth-bound rather than pure compute-bound. A 4.7× bandwidth deficit means the mobile GPU starts at a structural disadvantage even before thermal throttling.

## 5. AI Inference Throughput (Estimated / Evidence-Based)

No first-hand inference benchmarks were run in this phase. Public evidence suggests:

- Adreno 750 can run small LLMs via Vulkan/OpenCL/NPU-assisted stacks, but performance is sensitive to driver, quantization, and kernel path.
- RTX 3060 12 GB is widely used for quantized local LLM inference and small-model training/fine-tuning.

| Workload | Flip6 / Adreno 750 | RTX 3060 12 GB | Status |
|---|---|---|---|
| Small quantized LLM inference (e.g., 1B-3B class) | Possibly usable with optimized runtime; token/s **미측정** in this phase | Commonly usable (quantized); token/s **미측정** in this phase | Qualitative |
| 7B-class quantized LLM inference | May be possible but tight on memory/thermals; **미측정** | Usually feasible with quantization; **미측정** | Qualitative |
| Vision model inference (mobile-sized) | Good candidate, especially via NPU delegates | Trivial for GPU | Qualitative |
| Stable-diffusion-class image generation | Experimental on mobile Vulkan; driver issues observed in public projects | Practical at modest settings | Public-project evidence / general ecosystem evidence |

## 6. AI Training Throughput

| Workload | Flip6 / Adreno 750 | RTX 3060 12 GB | Status |
|---|---|---|---|
| Full training of medium model (>=100M params) | Not practical | Limited but possible in some cases with small batch/mixed precision/checkpointing | Qualitative |
| Fine-tuning small model / LoRA-style (tiny) | Experimental only; memory/thermal/runtime constraints severe | Practical entry-level path | Qualitative |
| Micro-batch on-device adaptation | Potentially possible with careful engineering | Easy by comparison | Qualitative |
| Sustained training throughput (tokens/s, images/s) | **미측정** | **미측정** | No first-hand benchmark |

**Conclusion:** RTX 3060 is the only realistic training GPU of the two. Flip6 is at most a research target for constrained on-device adaptation.

## 7. Sustained Performance / Thermals

| Factor | Flip6 / Adreno 750 | RTX 3060 12 GB |
|---|---|---|
| Cooling | Passive phone cooling + vapor chamber | Active desktop heatsink/fans |
| Battery/power limit | 4000 mAh battery, 25 W charging; thermal throttling likely | 170 W TGP, external PSU |
| Sustained stability (public evidence) | 3DMark stress stability around mid-40% to ~60% depending test/run (third-party) | Generally stable under proper cooling |
| Long-run AI training viability | Poor (heat, battery, background limits) | Moderate (power/cooling manageable) |
| Failure mode | Throttle, app kill, thermal shutdown risk, battery drain | Thermal throttling or power-limit downclock |

## 8. Power Efficiency

Power efficiency cannot be honestly concluded without a common workload measurement.

| Aspect | Flip6 / Adreno 750 | RTX 3060 12 GB | Status |
|---|---|---|---|
| Perf/W (inference) | Potentially strong for small INT8 mobile inference | Lower absolute efficiency but much higher absolute throughput | **미측정** |
| Perf/W (training) | Likely poor in sustained regimes due throttling | Better practical throughput per completed training job | **미측정** |
| Absolute power | Very low | High (170 W class) | High confidence |

## 9. Final Comparison Verdict

1. **Compute:** RTX 3060 wins decisively on published/derivable throughput and software maturity.
2. **Memory bandwidth:** RTX 3060 wins decisively (360 vs 76.8 GB/s).
3. **Memory capacity:** Nominal tie (12 GB) but practical win for RTX 3060 due dedicated VRAM.
4. **Inference:** RTX 3060 is the practical local inference machine; Flip6 is viable for small/mobile-optimized inference.
5. **Training:** RTX 3060 is viable for entry-level training; Flip6 is not viable for normal training, only constrained experiments.
6. **Sustained performance:** RTX 3060 wins due power/cooling.
7. **Efficiency for tiny edge tasks:** Flip6 may win in absolute energy per small inference, but this is **미측정** for the target workloads.

## 10. Sources

- Qualcomm Snapdragon 8 Gen 3: https://www.qualcomm.com/smartphones/products/8-series/snapdragon-8-gen-3-mobile-platform
- Samsung Galaxy Z Flip6 specs: https://www.samsung.com/levant/support/model/SM-F741BLBAMEA/
- GSMArena Flip6: https://www.gsmarena.com/samsung_galaxy_z_flip6-13192.php
- NanoReview Snapdragon 8 Gen 3: https://nanoreview.net/en/soc/qualcomm-snapdragon-8-gen-3
- Notebookcheck Adreno 750: https://www.notebookcheck.net/Qualcomm-Adreno-750-GPU-Benchmarks-and-Specs.762136.0.html
- Android Authority Flip6 sustained test: https://www.androidauthority.com/galaxy-z-flip-6-benchmarks-3458862/
- NVIDIA RTX 3060 official spec: https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3060-3060ti/
- TechPowerUp RTX 3060 12 GB: https://www.techpowerup.com/gpu-specs/geforce-rtx-3060-12-gb.c3682
- NVIDIA Ampere architecture whitepaper: https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.pdf
- Adreno Vulkan ML issue evidence (secondary): https://github.com/leehack/llamadart-native/issues/244
- Android NNAPI deprecation (AOSP): https://source.android.com/docs/whatsnew/android-15-release

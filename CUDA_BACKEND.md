# CUDA backend status — Mission 2

## Honest status

An optional low-level CUDA F32 module has been added under `backend/cuda/`:

- Device discovery and runtime-version query.
- `cudaMalloc`/`cudaFree`, free/total VRAM query, asynchronous host↔device copies, stream synchronization, and launch/runtime error propagation.
- Kernels/wrappers for F32 binary/scalar ops, ReLU/sigmoid/tanh/exp/log, sum reduction, basic matrix multiplication, RMSNorm, embedding lookup, stable row softmax, indexed cross entropy, and simple scaled dot-product attention.
- Backend capability registration in CUDA-enabled builds.
- Numerical comparison source: `tests/test_cuda_backend.cu`.
- CUDA device probe: `backend/cuda/cuda_probe.cu`.
- CUDA-event benchmark source: `benchmarks/bench_cuda.cu`.

**This is not a complete CUDA backend.** Core `TensorImpl` storage still owns `std::vector<float>` and rejects non-CPU devices. Autograd backward functions, optimizer updates, gradient accumulation, mixed precision/FP16/BF16, scaler logic and model training do not dispatch to CUDA. CUDA runtime errors are converted to exceptions in low-level wrappers; allocation is caller-managed. There is no allocator pool or asynchronous lifetime/event manager.

Performance kernels are intentionally unoptimized references: matmul is a simple output-element kernel (no tiling/shared memory/Tensor Cores); the attention kernel recomputes scores per output and is for correctness/small benchmarking only. Tensor Core use is explicitly `no`. Device capability reporting is a hardware hint, not proof that these kernels use tensor cores.

## Build/run on an appropriate CUDA host

```sh
bash scripts/gpu_probe.sh
make cuda                 # compile backend/cuda/cuda_kernels.cu
make cuda-probe           # compile and query CUDA device properties/VRAM
make cuda-test            # compile and run CPU-reference parity checks
make cuda-bench           # CUDA-event matmul/attention reference timings
# For live utilization/VRAM while running a benchmark in another terminal:
bash scripts/gpu_monitor.sh 1 20
```

`NVCC=... make cuda` may be used when `nvcc` is not on PATH. The C++ CPU targets do not include CUDA files, so `make all` remains toolkit-independent.

## Validation status in current sandbox

The current environment has no `nvcc`, `nvidia-smi`, `/dev/nvidia*`, or GPU. CUDA sources **have not been compiled, linked, or run here**. No GPU kernel unit test, CPU/CUDA numeric parity, VRAM measurement, utilization, Tensor Core use, RTX 3060 result, or GPU training result is claimed. `make cuda` is expected to fail here with `nvcc: No such file or directory`; the default CPU build/tests are the only executed checks.

## Known limitations before CUDA training

1. Introduce device-aware Tensor storage and RAII ownership; prevent accidental host dereference of device pointers.
2. Build backend operator interface and route forward ops without CPU fallback; handle streams/events and cross-stream dependencies.
3. Implement GPU autograd or a clearly specified graph/tape; add backward parity tests and finite-difference checks.
4. GPU optimizer (fused or reference), clipping, accumulation, mixed precision/scaler, and optimizer state checkpointing.
5. Replace naive matmul/attention with tuned kernels and measure correctness, occupancy, utilization and peak VRAM on supported hardware.
6. Validate error paths, invalid device indices, OOM, async buffer lifetime, and leak behavior with Compute Sanitizer.

Until all above are verified, this module is a low-level CUDA kernel prototype, not an Osmium GPU training engine.

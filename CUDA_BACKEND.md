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

Reproducible compile/probe/parity/microbenchmark pipeline:

```sh
make cuda-validate
# or retain artifacts in an explicit directory:
scripts/cuda_validate.sh build/cuda-validation-my-run
```

The script first compiles the kernel object, device probe, CUDA parity test and microbenchmark. It reports `CUDA_COMPILE=PASS` separately from execution. If compilation succeeds but no runtime device is reported, it records `CUDA_EXECUTION=NOT_RUN_NO_DEVICE` and does not claim a test pass. With a detected GPU, it runs the low-level kernel tests and reference-kernel benchmark, retaining logs and before/after `nvidia-smi` snapshots under the output directory.

For a future actual GPU workload, capture one-second utilization/VRAM samples and logs with:

```sh
scripts/gpu_run_capture.sh build/gpu-run-my-config ./build/bin/<gpu-workload> --config ...
```

That helper refuses to run without `nvidia-smi`. A training binary must itself report data/config fingerprint, loss, updates/tokens, throughput and checkpoint state. Neither helper currently tests Osmium CUDA model training/checkpoint restoration because those paths are not implemented. `scripts/gpu_monitor.sh` remains available for interactive `nvidia-smi dmon` sampling.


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

## CPU references and validation-state matrix

- CPU execution/reference: the default CPU F32 operators, including `ops::matmul`, `ops::rms_norm`, `ops::embedding`, `ops::softmax_last_dim`, `ops::cross_entropy_indices`, elementwise/unary operations and causal attention, are tested by the CPU suite. They are the portable numerical baseline where the CUDA operation semantics match.
- The low-level CUDA parity source also computes direct host-side expected values (including its noncausal `[B,H,S,D]` reference attention, which is not interchangeable with Osmium's causal attention op). It has not been compiled in this environment.
- Current CUDA code status: **CPU reference operators executed and CPU tests passed**; **CUDA compilation not performed (`nvcc` missing)**; **CUDA compile-only validation not performed**; **GPU execution not performed**. The script preserves compile-only vs. GPU-executed status on a host with `nvcc` but no device.
- There is no GPU training graph, Tensor/autograd dispatch, mixed-precision training, model-size VRAM sweep or CUDA checkpoint-resume test yet. The low-level test and benchmark must not be described as model-training validation.

## Known limitations before CUDA training

1. Introduce device-aware Tensor storage and RAII ownership; prevent accidental host dereference of device pointers.
2. Build backend operator interface and route forward ops without CPU fallback; handle streams/events and cross-stream dependencies.
3. Implement GPU autograd or a clearly specified graph/tape; add backward parity tests and finite-difference checks.
4. GPU optimizer (fused or reference), clipping, accumulation, mixed precision/scaler, and optimizer state checkpointing.
5. Replace naive matmul/attention with tuned kernels and measure correctness, occupancy, utilization and peak VRAM on supported hardware.
6. Validate error paths, invalid device indices, OOM, async buffer lifetime, and leak behavior with Compute Sanitizer.

Until all above are verified, this module is a low-level CUDA kernel prototype, not an Osmium GPU training engine.

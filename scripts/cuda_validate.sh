#!/usr/bin/env bash
# Reproducible CUDA smoke pipeline for a host with nvcc; distinguishes compile-only
# from an actual device run. This does not imply Tensor/autograd training support.
set -uo pipefail
ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT_DIR"
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
OUT_DIR=${1:-"build/cuda-validation-${STAMP}"}
mkdir -p "$OUT_DIR"
SUMMARY="$OUT_DIR/status.txt"
printf 'timestamp_utc=%s\n' "$STAMP" > "$SUMMARY"
printf 'host=%s\n' "$(uname -a)" >> "$SUMMARY"
printf 'branch=%s\n' "$(git branch --show-current 2>/dev/null || echo unknown)" >> "$SUMMARY"
printf 'nvcc_path=%s\n' "$(command -v nvcc || echo missing)" >> "$SUMMARY"

if ! command -v nvcc >/dev/null 2>&1; then
  cat <<'EOF' | tee -a "$SUMMARY"
CUDA_COMPILE=BLOCKED
CUDA_EXECUTION=NOT_RUN
reason=nvcc_missing
EOF
  echo "CUDA toolchain missing; no CUDA compile or execution was attempted. Details: $SUMMARY" >&2
  exit 2
fi

nvcc --version > "$OUT_DIR/nvcc-version.txt" 2>&1
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.used,utilization.gpu --format=csv > "$OUT_DIR/gpu-before.csv" 2>&1 || true
else
  echo 'nvidia-smi=missing' > "$OUT_DIR/gpu-before.csv"
fi

if ! make cuda build/bin/cuda_probe build/bin/test_cuda_backend build/bin/bench_cuda > "$OUT_DIR/build.log" 2>&1; then
  echo 'CUDA_COMPILE=FAIL' | tee -a "$SUMMARY"
  echo 'CUDA_EXECUTION=NOT_RUN' | tee -a "$SUMMARY"
  echo "Build failed; inspect $OUT_DIR/build.log" >&2
  exit 1
fi
echo 'CUDA_COMPILE=PASS' | tee -a "$SUMMARY"

"$ROOT_DIR/build/bin/cuda_probe" > "$OUT_DIR/device-probe.log" 2>&1
cat "$OUT_DIR/device-probe.log"
if ! grep -Eq 'cuda_devices=[1-9][0-9]*' "$OUT_DIR/device-probe.log"; then
  echo 'CUDA_EXECUTION=NOT_RUN_NO_DEVICE' | tee -a "$SUMMARY"
  echo "CUDA compiled, but no device was reported; tests and timings were not run. Artifacts: $OUT_DIR"
  exit 0
fi

echo 'CUDA_DEVICE=DETECTED' | tee -a "$SUMMARY"
if ! "$ROOT_DIR/build/bin/test_cuda_backend" > "$OUT_DIR/kernel-tests.log" 2>&1; then
  cat "$OUT_DIR/kernel-tests.log"
  echo 'CUDA_KERNEL_TESTS=FAIL' | tee -a "$SUMMARY"
  exit 1
fi
cat "$OUT_DIR/kernel-tests.log"
echo 'CUDA_KERNEL_TESTS=PASS' | tee -a "$SUMMARY"
if ! "$ROOT_DIR/build/bin/bench_cuda" > "$OUT_DIR/kernel-benchmark.log" 2>&1; then
  cat "$OUT_DIR/kernel-benchmark.log"
  echo 'CUDA_KERNEL_BENCHMARK=FAIL' | tee -a "$SUMMARY"
  exit 1
fi
cat "$OUT_DIR/kernel-benchmark.log"
echo 'CUDA_KERNEL_BENCHMARK=PASS' | tee -a "$SUMMARY"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.used,utilization.gpu --format=csv > "$OUT_DIR/gpu-after.csv" 2>&1 || true
fi
cat <<'EOF' | tee -a "$SUMMARY"
CUDA_TENSOR_AUTOGRAD_TRAINING=NOT_IMPLEMENTED
CUDA_CHECKPOINT_RESUME=NOT_IMPLEMENTED
NOTE=This pipeline tests the low-level kernel prototype only, not model training.
EOF
printf 'Artifacts: %s\n' "$OUT_DIR"

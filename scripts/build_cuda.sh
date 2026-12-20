#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if ! command -v "${NVCC:-nvcc}" >/dev/null 2>&1; then
  echo "ERROR: nvcc not found. Install a CUDA Toolkit compatible with the installed NVIDIA driver." >&2
  exit 2
fi
"${NVCC:-nvcc}" --version
make cuda cuda-probe cuda-test
make -j2 build/bin/bench_cuda
./build/bin/bench_cuda

#!/usr/bin/env bash
set -u
printf '== Osmium GPU/toolchain probe ==\n'
printf 'timestamp_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
printf 'host_arch=%s\n' "$(uname -m)"
for tool in nvidia-smi nvcc clang++ g++; do
  if command -v "$tool" >/dev/null 2>&1; then
    printf '%s=' "$tool"
    case "$tool" in
      nvidia-smi) nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader 2>&1 || true ;;
      nvcc) nvcc --version 2>&1 | tail -1 ;;
      clang++|g++) "$tool" --version 2>&1 | head -1 ;;
    esac
  else
    printf '%s=missing\n' "$tool"
  fi
done
for path in /dev/nvidiactl /dev/nvidia0 /dev/dri; do
  if [ -e "$path" ]; then ls -ld "$path"; else printf '%s=missing\n' "$path"; fi
done
printf 'cuda_backend=not_implemented (CPU tensor storage/operators are host-only)\n'
printf 'vulkan_backend=not_implemented (skeleton only)\n'

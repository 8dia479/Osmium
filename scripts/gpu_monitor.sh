#!/usr/bin/env bash
set -euo pipefail
interval=${1:-1}
count=${2:-10}
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found; GPU utilization/VRAM monitoring unavailable." >&2
  exit 2
fi
printf 'Collecting %s samples at %ss interval. Start the Osmium benchmark/training in another terminal.\n' "$count" "$interval"
nvidia-smi --query-gpu=timestamp,index,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu --format=csv
nvidia-smi dmon -s pucm -d "$interval" -c "$count"

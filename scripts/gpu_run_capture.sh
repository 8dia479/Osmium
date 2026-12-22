#!/usr/bin/env bash
# Capture a future GPU workload's command, environment and 1 Hz utilization/VRAM samples.
# This wrapper does not imply that the command is an Osmium GPU trainer.
set -uo pipefail
if [[ $# -lt 2 ]]; then
  echo "usage: $0 OUTPUT_DIR COMMAND [ARG ...]" >&2
  exit 2
fi
OUT_DIR=$1
shift
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi missing; refusing to label a run as GPU-measured." >&2
  exit 2
fi
mkdir -p "$OUT_DIR"
printf 'timestamp_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$OUT_DIR/run-meta.txt"
printf 'host=%s\n' "$(uname -a)" >> "$OUT_DIR/run-meta.txt"
printf 'command=' >> "$OUT_DIR/run-meta.txt"
printf '%q ' "$@" >> "$OUT_DIR/run-meta.txt"
printf '\n' >> "$OUT_DIR/run-meta.txt"
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv >> "$OUT_DIR/run-meta.txt" 2>&1 || exit 2
printf 'timestamp,index,name,utilization.gpu [%],utilization.memory [%],memory.used [MiB],memory.total [MiB],power.draw [W],temperature.gpu [C]\n' > "$OUT_DIR/gpu_samples.csv"
(
  while :; do
    nvidia-smi --query-gpu=timestamp,index,name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,temperature.gpu --format=csv,noheader >> "$OUT_DIR/gpu_samples.csv" 2>/dev/null || true
    sleep 1
  done
) &
MONITOR_PID=$!
cleanup() {
  kill "$MONITOR_PID" 2>/dev/null || true
  wait "$MONITOR_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM
START=$(date +%s)
"$@" > "$OUT_DIR/workload.log" 2>&1
RC=$?
END=$(date +%s)
cleanup
trap - EXIT INT TERM
cat "$OUT_DIR/workload.log"
printf 'exit_code=%s\nelapsed_wall_seconds=%s\n' "$RC" "$((END-START))" >> "$OUT_DIR/run-meta.txt"
printf 'GPU samples: %s\nWorkload log: %s\nMetadata: %s\n' "$OUT_DIR/gpu_samples.csv" "$OUT_DIR/workload.log" "$OUT_DIR/run-meta.txt"
exit "$RC"

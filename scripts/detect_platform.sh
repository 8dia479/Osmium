#!/usr/bin/env bash
set -euo pipefail
echo "== Osmium platform detect =="
echo "timestamp_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ 2>/dev/null || true)"
echo "uname_s=$(uname -s 2>/dev/null || true)"
echo "uname_m=$(uname -m 2>/dev/null || true)"
echo "uname_a=$(uname -a 2>/dev/null || true)"
IS_TERMUX=0
if [ "${PREFIX:-}" != "" ] && echo "${PREFIX}" | grep -q "com.termux"; then
  IS_TERMUX=1
fi
echo "is_termux=${IS_TERMUX}"
echo "prefix=${PREFIX:-}"
echo "android_release=$(getprop ro.build.version.release 2>/dev/null || true)"
echo "android_sdk=$(getprop ro.build.version.sdk 2>/dev/null || true)"
echo "device=$(getprop ro.product.model 2>/dev/null || true)"
echo "soc=$(getprop ro.soc.model 2>/dev/null || true)"
for c in clang++ g++ cmake ninja python3 make git; do
  if command -v "$c" >/dev/null 2>&1; then
    echo "tool.${c}=present:$($c --version 2>/dev/null | head -1)"
  else
    echo "tool.${c}=missing"
  fi
done

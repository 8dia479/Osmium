#!/usr/bin/env bash
set -euo pipefail

# Osmium native build helper for Termux (AArch64/Android).
# This script does NOT require root. It does not install packages automatically.
# Usage:
#   bash scripts/build_termux.sh            # build tests + default example
#   bash scripts/build_termux.sh test       # build and run tests
#   bash scripts/build_termux.sh bench      # build benchmarks
#   bash scripts/build_termux.sh clean

echo "== Osmium Termux build helper =="
echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ 2>/dev/null || true)"
echo "uname: $(uname -a 2>/dev/null || true)"
echo "arch: $(uname -m 2>/dev/null || true)"

IS_TERMUX=0
if [ "${PREFIX:-}" != "" ] && echo "${PREFIX}" | grep -q "com.termux"; then
  IS_TERMUX=1
fi
echo "termux_detected: ${IS_TERMUX}"

# Prefer clang++ on Termux, g++ otherwise.
if [ -z "${CXX:-}" ]; then
  if command -v clang++ >/dev/null 2>&1; then
    export CXX=clang++
  elif command -v g++ >/dev/null 2>&1; then
    export CXX=g++
  else
    echo "ERROR: no C++ compiler found (need clang++ or g++)." >&2
    echo "Termux packages (expected): pkg install clang make python git" >&2
    exit 2
  fi
fi

export CXXFLAGS="${CXXFLAGS:--std=c++17 -O2 -Wall -Wextra -pedantic -I. -pthread}"
export LDFLAGS="${LDFLAGS:--pthread}"

echo "CXX=${CXX}"
echo "CXXFLAGS=${CXXFLAGS}"
echo "LDFLAGS=${LDFLAGS}"

TARGET="${1:-all}"
case "${TARGET}" in
  all)   make -j"${JOBS:-2}" all ;;
  test)  make -j"${JOBS:-2}" test ;;
  bench) make -j"${JOBS:-2}" benchmarks ;;
  clean) make clean ;;
  *)
    echo "Unknown target: ${TARGET}" >&2
    echo "Supported: all | test | bench | clean" >&2
    exit 2
    ;;
esac

echo "== done =="

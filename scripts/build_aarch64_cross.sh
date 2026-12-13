#!/usr/bin/env bash
set -euo pipefail

# Osmium AArch64 cross-compilation helper (best-effort prototype).
# NOT verified in this sandbox unless an aarch64 cross compiler is present.
# Do not claim device/target execution from cross-compilation alone.

echo "== Osmium AArch64 cross-build helper =="
echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ 2>/dev/null || true)"
echo "host: $(uname -m 2>/dev/null || true)"

# Common cross compiler names.
CANDIDATES=(
  "${CXX:-}"
  "aarch64-linux-gnu-g++"
  "aarch64-linux-android21-clang++"
  "aarch64-linux-android24-clang++"
  "clang++"
)

pick=""
for c in "${CANDIDATES[@]}"; do
  [ -n "$c" ] || continue
  if command -v "$c" >/dev/null 2>&1; then
    pick="$c"
    break
  fi
done

if [ -z "$pick" ]; then
  echo "ERROR: no candidate cross compiler found." >&2
  echo "Install an AArch64 cross toolchain or Android NDK, then rerun." >&2
  echo "Example (Debian): apt install g++-aarch64-linux-gnu" >&2
  exit 2
fi

# If we fell back to host clang++/g++, require explicit target flags.
if [ "$pick" = "clang++" ] || [ "$pick" = "g++" ]; then
  echo "NOTE: selected host compiler '$pick'. For real cross-compile, set CXX to an aarch64 toolchain or provide TARGET flags." >&2
fi

export CXX="$pick"
export CXXFLAGS="${CXXFLAGS:--std=c++17 -O2 -Wall -Wextra -pedantic -I. -pthread}"
export LDFLAGS="${LDFLAGS:--pthread}"

echo "CXX=${CXX}"
echo "CXXFLAGS=${CXXFLAGS}"

TARGET="${1:-all}"
make -j"${JOBS:-2}" "${TARGET}"
echo "== build complete (artifact is not device-verified) =="

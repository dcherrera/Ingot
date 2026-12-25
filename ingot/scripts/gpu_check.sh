#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# gpu_check.sh: Ingot's kernels on one K80 die (sm_37, nvcc 11.4) at a commit.
#
#   ingot/scripts/gpu_check.sh COMMIT OUT
#
# Clones Ingot (INGOT_URL, default GitHub) at COMMIT under OUT/src, builds `make -C ingot CC=gcc
# cuda` there, then runs the GPU tests on the die CUDA_VISIBLE_DEVICES names:
#   shipped PTX: test_ingot_cuda_gpu, and test_ingot_cuda_walk_gpu synthetic layers, tensors,
#                file and small must pass; reverse must fail (its watchdog gives up, no hang)
#   red PTX:     red/ingot_cuda.ptx (test_ingot_cuda_gpu) and red/ingot_cuda_nowait.ptx (the walk,
#                file mode) must fail
# A test "fails" only with exit 1; exit 2 is a setup error and fails the check. Writes
# OUT/result.txt (one line per step), OUT/ptxas.txt (registers, spills), OUT/logs/, and DONE or
# FAILED. Exit 0 only if every step went the expected way.
set -u

if [ $# -ne 2 ]; then
    echo "usage: $0 COMMIT OUT" >&2
    exit 2
fi
COMMIT=$1
OUT=$2
URL=${INGOT_URL:-https://github.com/dcherrera/Ingot.git}
mkdir -p "$OUT/logs" || exit 2
OUT=$(cd "$OUT" && pwd)
rm -f "$OUT/DONE" "$OUT/FAILED" "$OUT/result.txt"
bad=0

line() { echo "$*" | tee -a "$OUT/result.txt"; }
finish() {
    if [ $bad -eq 0 ]; then line "gpu_check: ok"; : > "$OUT/DONE"; exit 0; fi
    line "gpu_check: FAILED ($bad)"; : > "$OUT/FAILED"; exit 1
}

# expect NAME WANT CMD...: run CMD in ingot/, log it, check its exit code (0 = pass, 1 = must fail).
expect() {
    name=$1 want=$2
    shift 2
    (cd "$OUT/src/ingot" && "$@") > "$OUT/logs/$name.txt" 2>&1
    rc=$?
    if [ $rc -eq "$want" ]; then line "ok   $name (exit $rc)"
    else line "BAD  $name (exit $rc, want $want)"; bad=$((bad + 1)); fi
}

line "gpu_check: commit $COMMIT, die ${CUDA_VISIBLE_DEVICES:-unset}, $(date -u +%Y-%m-%dT%H:%M:%SZ)"
rm -rf "$OUT/src"
if ! git clone -q "$URL" "$OUT/src" > "$OUT/logs/clone.txt" 2>&1; then
    line "BAD  clone $URL"; bad=1; finish
fi
if ! git -C "$OUT/src" checkout -q "$COMMIT" 2> /dev/null; then
    git -C "$OUT/src" fetch -q origin "+refs/pull/*/head:refs/remotes/origin/pr/*" >> "$OUT/logs/clone.txt" 2>&1
    git -C "$OUT/src" checkout -q "$COMMIT" >> "$OUT/logs/clone.txt" 2>&1 || { line "BAD  checkout $COMMIT"; bad=1; finish; }
fi
line "head $(git -C "$OUT/src" rev-parse HEAD)"

if ! make -j1 -C "$OUT/src/ingot" CC=gcc cuda cuda-red > "$OUT/logs/build.txt" 2>&1; then
    line "BAD  make cuda cuda-red (see logs/build.txt)"; bad=1; finish
fi
cp "$OUT/src/ingot/build/ingot_cuda.ptxas.txt" "$OUT/ptxas.txt" 2> /dev/null
mkdir -p "$OUT/src/ingot/build/test_data"

P=build/ingot_cuda.ptx
expect gpu 0 ./build/test_ingot_cuda_gpu "$P"
for mode in layers tensors file small; do
    expect "walk_$mode" 0 ./build/test_ingot_cuda_walk_gpu "$P" synthetic "$mode"
done
expect walk_reverse 1 ./build/test_ingot_cuda_walk_gpu "$P" synthetic reverse
expect red_gpu 1 ./build/test_ingot_cuda_gpu build/red/ingot_cuda.ptx
expect red_walk_nowait 1 ./build/test_ingot_cuda_walk_gpu build/red/ingot_cuda_nowait.ptx synthetic file
finish

#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# Fuzz the mode QUANT_GRID payload decoder for a fixed budget (libFuzzer + ASan + UBSan,
# tests/fuzz_ingot_grid.c). Seeds: the grid payloads of the file test_ingot_grid writes
# (`test_ingot_grid seeds DIR`). Any crash leaves a crash-* or oom-* file in ingot/build/fuzz_grid/
# and makes this script fail.
#
# Usage: sh ingot/tests/fuzz_ingot_grid.sh [SECONDS_PER_JOB] [JOBS]    (default 600 s x 4 jobs)
set -u
cd "$(dirname "$0")/.." || exit 2
SECS=${1:-600}
JOBS=${2:-4}
F=build/fuzz_grid
make -s build/fuzz_ingot_grid build/test_ingot_grid || exit 2
mkdir -p "$F/corpus" "$F/seed"
[ -s build/test_data/grid/grid.gguf.ingot ] || ./build/test_ingot_grid > /dev/null || exit 2
./build/test_ingot_grid seeds "$F/seed" > /dev/null || exit 2
echo "fuzz_ingot_grid: $(ls "$F/seed" | wc -l | tr -d ' ') seeds, $JOBS jobs x $SECS s"
(cd "$F" && ../fuzz_ingot_grid corpus seed -jobs="$JOBS" -workers="$JOBS" \
    -max_total_time="$SECS" -max_len=1048576 -timeout=10 -malloc_limit_mb=512 -rss_limit_mb=2048 \
    > fuzz.log 2>&1)
crashes=$(ls "$F" | grep -cE '^(crash|leak|timeout|oom)-')
grep -h "DONE\|ERROR" "$F"/fuzz-*.log | tail -n "$((JOBS * 2))"
echo "fuzz_ingot_grid: $crashes crash/leak/timeout/oom files, corpus $(ls "$F/corpus" | wc -l | tr -d ' ') inputs"
[ "$crashes" -eq 0 ]

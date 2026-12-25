#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
#
# Prove the CI's CPU model has no AVX before trusting a green run on it: build
# scripts/ci/avx_probe.c and run it under the launcher; it must fail (SIGILL).
#
#   scripts/check-no-avx-cpu.sh "qemu-x86_64 -cpu Nehalem" [cc]

set -eu

cd "$(git rev-parse --show-toplevel)"

RUN="$1"
CC="${2:-cc}"
OUT=build/ci
mkdir -p "$OUT"
$CC -std=c11 -O0 -o "$OUT/avx_probe" scripts/ci/avx_probe.c

if $RUN "$OUT/avx_probe"; then
	echo "check-no-avx-cpu: FAIL: an AVX2 instruction ran under '$RUN'" >&2
	exit 1
fi
echo "check-no-avx-cpu: ok: AVX2 faults under '$RUN'"

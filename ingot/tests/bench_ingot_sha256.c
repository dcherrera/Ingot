/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   bench_ingot_sha256.c
 * @brief  SHA-256 speed as the stream decoder uses it: ingot_sha256_update over a MIB-MiB buffer in
 *         1 MiB pieces, REPS times; the best rep is reported. The buffer is the deterministic
 *         pattern of test_ingot_sha256.c, so the digest is the same on every path and build.
 *   Usage: build/bench_ingot_sha256 [MIB (default 256)] [REPS (default 5)]
 *   Out:   one line: bytes, best seconds, MB/s, digest
 */
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "ingot/core/ingot_sha256.h"

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

int main(int argc, char **argv) {
    size_t mib = argc > 1 ? (size_t)strtoul(argv[1], NULL, 10) : 256;
    int reps = argc > 2 ? atoi(argv[2]) : 5;
    size_t n = mib << 20;
    unsigned char *b = malloc(n), d[INGOT_SHA256_BYTES];
    char hex[2 * INGOT_SHA256_BYTES + 1];
    if (!b || !mib || reps < 1)
        return 2;
    for (size_t i = 0; i < n; i++)
        b[i] = (unsigned char)(((uint32_t)i * 2654435761u) >> 13);
    double best = 1e30;
    for (int r = 0; r < reps; r++) {
        ingot_sha256_ctx c;
        double t0 = now();
        ingot_sha256_init(&c);
        for (size_t at = 0; at < n; at += 1u << 20)
            ingot_sha256_update(&c, b + at, 1u << 20);
        ingot_sha256_final(&c, d);
        double s = now() - t0;
        best = s < best ? s : best;
    }
    ingot_sha256_hex(d, hex);
    printf("SHA256 bytes=%zu best_s=%.4f MB_s=%.1f digest=%s\n", n, best, (double)n / 1e6 / best,
           hex);
    free(b);
    return 0;
}

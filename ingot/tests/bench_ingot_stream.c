/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   bench_ingot_stream.c
 * @brief  Whole-file stream decode speed as a network loader runs it: the .ingot is read into
 *         memory first (no disk in the timed part), fed in 64 KiB reads, and rebuilt into one
 *         buffer through write_at / read_back. Checks the rebuilt SHA-256 (the decoder does).
 *   Usage: build/bench_ingot_stream FILE.ingot [THREADS (1) [REPS (1) [view]]]
 *          view: sources used in place (read_view) instead of read back
 *   Out:   one line per rep: threads (view), source MB, seconds, MB/s of rebuilt output, ingot MB/s
 */
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "ingot/container/ingot_stream.h"
#include "ingot/core/ingot_error.h"
#include "ingot/core/ingot_input.h"

typedef struct {
    const uint8_t *data;
    size_t size, at;
} feed;

typedef struct {
    uint8_t *out;
    uint64_t cap;
} sink;

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

static int feed_read(void *ctx, void *buf, size_t n, size_t *got) {
    feed *f = ctx;
    size_t k = f->size - f->at;
    k = k < n ? k : n;
    k = k < 65536 ? k : 65536;
    memcpy(buf, f->data + f->at, k);
    f->at += k;
    *got = k;
    return 0;
}

static int write_at(void *ctx, uint64_t at, const void *buf, size_t n) {
    sink *s = ctx;
    if (at > s->cap || n > s->cap - at)
        return -INGOT_EFORMAT;
    memcpy(s->out + at, buf, n);
    return 0;
}

static int read_back(void *ctx, uint64_t at, void *buf, size_t n) {
    sink *s = ctx;
    if (at > s->cap || n > s->cap - at)
        return -INGOT_EFORMAT;
    memcpy(buf, s->out + at, n);
    return 0;
}

static const void *read_view(void *ctx, uint64_t at, size_t n) {
    sink *s = ctx;
    return at <= s->cap && n <= s->cap - at ? s->out + at : NULL;
}

static int observe(void *ctx, const void *buf, size_t n) {
    (void)ctx;
    (void)buf;
    (void)n;
    return 0;
}

static uint8_t *read_all(const char *path, size_t *size) {
    FILE *f = fopen(path, "rb");
    uint8_t *p = NULL;
    long n = -1;
    if (f && !fseek(f, 0, SEEK_END))
        n = ftell(f);
    if (n > 0 && !fseek(f, 0, SEEK_SET) && (p = malloc((size_t)n)) &&
        fread(p, 1, (size_t)n, f) != (size_t)n) {
        free(p);
        p = NULL;
    }
    if (f)
        fclose(f);
    *size = n > 0 ? (size_t)n : 0;
    return p;
}

/* One decode into s (4 GiB of address space, touched only as far as the output goes). */
static int run(const feed *src, int threads, int view, sink *s, ingot_stream_result *r) {
    feed f = *src;
    ingot_input *in = NULL;
    int rc = ingot_input_open_callback(feed_read, &f, &in);
    if (rc)
        return rc;
    ingot_stream_options o = {.threads = threads, .read_back = read_back, .read_back_ctx = s,
                              .write_at = write_at, .write_at_ctx = s};
    if (view) {
        o.read_view = read_view;
        o.read_view_ctx = s;
    }
    memset(r, 0, sizeof(*r));
    rc = ingot_stream_decode(in, observe, NULL, &o, r);
    ingot_input_close(in);
    return rc;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s FILE.ingot [THREADS [REPS [view]]]\n", argv[0]);
        return 2;
    }
    int threads = argc > 2 ? atoi(argv[2]) : 1, reps = argc > 3 ? atoi(argv[3]) : 1;
    int view = argc > 4 && !strcmp(argv[4], "view");
    feed f = {0};
    f.data = read_all(argv[1], &f.size);
    if (!f.data) {
        fprintf(stderr, "cannot read %s\n", argv[1]);
        return 1;
    }
    sink s = {malloc((size_t)4 << 30), (uint64_t)4 << 30}; /* untouched pages cost nothing */
    if (!s.out)
        return 1;
    for (int k = 0; k < reps; k++) {
        ingot_stream_result r;
        double t0 = now();
        int rc = run(&f, threads, view, &s, &r);
        double t = now() - t0;
        if (rc) {
            fprintf(stderr, "decode failed: %s\n", ingot_error_name(-rc));
            return 1;
        }
        printf("threads %d%s  source %.1f MB  %.2f s  %.1f MB/s rebuilt  %.1f MB/s ingot\n",
               threads, view ? " view" : "", (double)r.source_bytes / 1e6, t,
               (double)r.source_bytes / 1e6 / t, (double)f.size / 1e6 / t);
    }
    return 0;
}

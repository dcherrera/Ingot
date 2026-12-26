/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_ingot_grid.c
 * @brief  Mode QUANT_GRID (Q8_0 from a low-bit source): synthetic NVFP4 experts (one T per
 *         expert), a 2-D NVFP4 tensor, MXFP8 experts, a plain Q8_0 tensor (the NULL: stays mode
 *         QUANT) and an F32 norm, made by the converter's chain and ggml's reference Q8_0.
 *         Checks: the chain against a float reference, the T search, round trips (random access
 *         and streaming, whole-file sha256), sizes against mode QUANT, an off-grid block escaped,
 *         the forced form on plain data (every block escapes, still exact), the mode in a
 *         version 6 file and a version 8 file refused, a bad T refused, a wrong T and one flipped
 *         payload byte caught, and a mutation sweep over every grid payload (no crash; any
 *         accepted decode is exact).
 *         Built with -DINGOT_Q8GRID_RED=1 (the first flag of every row flipped), 2 (T one BF16
 *         step up) or 3 (S / M one step), the same binary decodes the file the normal build wrote
 *         and must fail.
 *         Usage: test_ingot_grid [red | mutate N | seeds DIR]
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "ingot/tests/ingot_test.h"
#include "ingot/codec/ingot_q8.h"
#include "ingot/codec/ingot_q8grid.h"
#include "ingot/codec/ingot_qtensor.h"
#include "ingot/codec/ingot_tensor_codec.h"
#include "ingot/container/ingot_reader.h"
#include "ingot/container/ingot_stream.h"
#include "ingot/container/ingot_writer.h"
#include "ingot/core/ingot_bf16.h"
#include "ingot/core/ingot_error.h"
#include "ingot/core/ingot_ggml.h"
#include "ingot/core/ingot_hash.h"
#include "ingot/core/ingot_input.h"
#include "ingot_test_files.h"
#include "ingot/core/ingot_sha256.h"

#define DIR "build/test_data/grid"
#define SRC DIR "/grid.gguf"
#define SRC_INGOT DIR "/grid.gguf.ingot"
#define V6_INGOT DIR "/grid_v6.gguf.ingot"

enum {
    E = 4,     /* experts (slabs) */
    R = 64,    /* rows per expert */
    C = 512,   /* weights per row */
    NB = E * R * C / 32,
    BYTES = NB * 34,
    R2 = 96,   /* the 2-D NVFP4 tensor's rows */
    BYTES2 = R2 * C / 32 * 34,
};

static float slab_t(int e) { return (float)(1e-4 * (1.0 + 0.37 * e)); }

/* NVFP4 rows (amax-over-6 group scales in e4m3, nearest e2m1), dequantized as the converter
 * (f32(v * S) * T, BF16 round to nearest even), then ggml's reference Q8_0. */
static void nvfp4_rows(float t, size_t rows, uint8_t *q) {
    uint16_t w[C];
    for (size_t r = 0; r < rows; r++) {
        for (int g = 0; g < C / 16; g++) {
            float x[16], amax = 0.0f;
            for (int j = 0; j < 16; j++) {
                x[j] = (float)(0.02 * test_gauss());
                amax = fabsf(x[j]) > amax ? fabsf(x[j]) : amax;
            }
            uint32_t sc = 1;
            while (sc < 126 && ingot_q8grid_e4m3(sc + 1) <= amax / (6.0f * t))
                sc++;
            for (int j = 0; j < 16; j++) {
                float a = fabsf(x[j]) / (ingot_q8grid_e4m3(sc) * t), bd = 1e30f;
                uint32_t m = 0;
                for (uint32_t k = 0; k < 8; k++)
                    if (fabsf(ingot_q8grid_e2m1(k) - a) < bd) {
                        bd = fabsf(ingot_q8grid_e2m1(k) - a);
                        m = k;
                    }
                volatile float p = ingot_q8grid_e2m1(m) * ingot_q8grid_e4m3(sc);
                volatile float v = (x[j] < 0 ? -p : p) * t;
                w[16 * g + j] = ingot_f32_to_bf16(v);
            }
        }
        if (r == 3) /* an all-zero group, then an all-zero block */
            memset(w + 64, 0, 16 * sizeof(*w));
        if (r == 5)
            memset(w + 128, 0, 32 * sizeof(*w));
        test_q8_quantize(w, C, q + r * (C / 32) * 34);
    }
}

/* MXFP8 rows: e4m3 values x 2^k per 32 weights (exact in BF16), then ggml's reference Q8_0. */
static void mxfp8_rows(size_t rows, uint8_t *q) {
    uint16_t w[32];
    for (size_t b = 0; b < rows * C / 32; b++) {
        int k = -12 + (int)(test_next() % 4);
        for (int j = 0; j < 32; j++) {
            float m = ingot_q8grid_e4m3((uint32_t)(test_next() % 127)) *
                      (test_next() & 1 ? -1.0f : 1.0f);
            w[j] = ingot_f32_to_bf16(ldexpf(m, k));
        }
        test_q8_quantize(w, 32, q + b * 34);
    }
}

static uint8_t *g_nv, *g_nv2, *g_mx, *g_plain;

static void make_tensors(void) {
    free(g_nv), free(g_nv2), free(g_mx), free(g_plain); /* a second call rebuilds them */
    test_rng = 31;
    g_nv = malloc(BYTES);
    g_nv2 = malloc(BYTES2);
    g_mx = malloc(BYTES);
    for (int e = 0; e < E; e++)
        nvfp4_rows(slab_t(e), R, g_nv + (size_t)e * R * (C / 32) * 34);
    nvfp4_rows(3e-5f, R2, g_nv2);
    mxfp8_rows(E * R, g_mx);
    g_plain = test_q8_tensor(E * R, C, 0.02);
    g_nv[34 * 7 + 5] ^= 1; /* one off-grid block: escaped, still exact */
}

static void write_source(void) {
    mkdir("build/test_data", 0755);
    mkdir(DIR, 0755);
    make_tensors();
    float norm[C];
    for (int i = 0; i < C; i++)
        norm[i] = (float)(1.0 + 0.1 * test_gauss());
    test_gguf_tensor t[5] = {
        {"blk.0.ffn_gate_exps.weight", INGOT_GGML_Q8_0, 3, {C, R, E}, g_nv, BYTES},
        {"blk.0.ffn_norm.weight", INGOT_GGML_F32, 1, {C}, norm, sizeof(norm)},
        {"blk.0.attn_q.weight", INGOT_GGML_Q8_0, 2, {C, R2}, g_nv2, BYTES2},
        {"blk.1.ffn_gate_exps.weight", INGOT_GGML_Q8_0, 3, {C, R, E}, g_mx, BYTES},
        {"blk.1.attn_q.weight", INGOT_GGML_Q8_0, 3, {C, R, E}, g_plain, BYTES},
    };
    ASSERT_INT_EQ(0, test_write_gguf(SRC, t, 5, 0));
}

static int encode(const char *src, const char *dst, int max_version, ingot_encode_stats *st) {
    ingot_encode_options opt = {.threads = 2, .self_check = 1, .max_version = max_version};
    return ingot_encode_file(src, dst, &opt, st);
}

static int stream_decode(const char *ingot, const char *out) {
    ingot_input *in = NULL;
    int rc = ingot_input_open_path(ingot, &in);
    ingot_stream_options opt = {.threads = 2};
    if (!rc)
        rc = ingot_stream_decode_to_file(in, out, &opt, NULL);
    ingot_input_close(in);
    return rc;
}

/* Decode every entry by random access; 0 if every one decodes and matches its hash. */
static int reader_decode_all(const char *ingot) {
    ingot_reader *r = NULL;
    int rc = ingot_reader_open(ingot, &r);
    for (size_t i = 0; !rc && i < ingot_reader_count(r); i++) {
        const ingot_entry *e = ingot_reader_entry(r, i);
        uint8_t *out = malloc((size_t)e->source_size + 1);
        rc = out ? ingot_reader_decode(r, i, NULL, 2, out) : -INGOT_ENOMEM;
        free(out);
    }
    ingot_reader_close(r);
    return rc;
}

static void file_sha256(const char *path, char hex[65]) {
    FILE *f = fopen(path, "rb");
    ingot_sha256_ctx ctx;
    ingot_sha256_init(&ctx);
    uint8_t buf[1 << 16];
    size_t n = 0;
    while (f && (n = fread(buf, 1, sizeof(buf), f)) > 0)
        ingot_sha256_update(&ctx, buf, n);
    if (f)
        fclose(f);
    unsigned char d[INGOT_SHA256_BYTES];
    ingot_sha256_final(&ctx, d);
    ingot_sha256_hex(d, hex);
}

static double bpw(const ingot_encode_stats *st, ingot_mode m) {
    return st->coded_elements[m] ? 8.0 * (double)st->payload_bytes[m] /
                                       (double)st->coded_elements[m]
                                 : 0.0;
}

/* The chain against a float reference: rebuild equals ggml's quantizer on the BF16 weights. */
static void test_chain_matches_reference(void) {
    ingot_q8grid_lut l;
    ASSERT_INT_EQ(0, ingot_q8grid_lut_build(&l, 1e-4f));
    ASSERT_INT_EQ(-1, ingot_q8grid_lut_build(&l, -1e-4f));
    ASSERT_INT_EQ(-1, ingot_q8grid_lut_build(&l, -0.0f));
    ASSERT_INT_EQ(-1, ingot_q8grid_lut_build(&l, NAN));
    ASSERT_INT_EQ(-1, ingot_q8grid_lut_build(&l, INFINITY));
    ASSERT_INT_EQ(-1, ingot_q8grid_lut_build(&l, 1e36f)); /* 448 * 6 * T overflows BF16 */
    ASSERT_INT_EQ(0, ingot_q8grid_lut_build(&l, 1e-4f));
    test_rng = 9;
    size_t mismatch = 0;
    for (int i = 0; i < 200000; i++) {
        uint8_t s[2], v[32], blk[34], ref[34];
        uint16_t w[32];
        for (int g = 0; g < 2; g++)
            s[g] = (uint8_t)(test_next() % 127);
        for (int j = 0; j < 32; j++) {
            v[j] = (uint8_t)(test_next() % 16);
            float p = ingot_q8grid_e2m1(v[j] & 7u) * ingot_q8grid_e4m3(s[j >> 4]);
            w[j] = ingot_f32_to_bf16(((v[j] & 8u) ? -p : p) * l.t);
        }
        test_q8_quantize(w, 32, ref);
        if (ingot_q8grid_rebuild(&l, s, v, blk) || memcmp(blk, ref, 34))
            mismatch++;
    }
    printf("  rebuild vs ggml reference: %zu of 200000 differ\n", mismatch);
    ASSERT_INT_EQ(0, (int)mismatch);
    /* amax = the smallest BF16 subnormal: 1 / d overflows, the chain has no defined result */
    ASSERT_INT_EQ(0, ingot_q8grid_lut_build(&l, 4e-44f));
    ASSERT_INT_EQ(1, (int)l.w[126][7]);
    uint8_t s1[2] = {126, 0}, v1[32] = {7}, blk1[34];
    ASSERT_INT_EQ(-1, ingot_q8grid_rebuild(&l, s1, v1, blk1));
}

static void test_search_and_detect(void) {
    make_tensors();
    float t = 0.0f;
    ASSERT_INT_EQ(0, ingot_q8grid_find_t(g_nv + 34 * R * (C / 32), R * (C / 32), &t));
    ingot_q8grid_lut l;
    ASSERT_INT_EQ(0, ingot_q8grid_lut_build(&l, t));
    size_t ok = 0;
    uint8_t s[2], v[32];
    for (int b = 0; b < R * (C / 32); b++)
        ok += (size_t)ingot_q8grid_fit_block(&l, g_nv + 34 * (R * (C / 32) + b), s, v);
    printf("  T search: slab 1 T %.9g (release %.9g), %zu of %d blocks fit\n", (double)t,
           (double)slab_t(1), ok, R * (C / 32));
    ASSERT_INT_EQ(R * (C / 32), (int)ok);
    ASSERT_INT_EQ(1 << INGOT_Q8GRID_FORM_NVFP4, (int)ingot_q8grid_detect(g_nv, NB));
    /* MXFP8 codes also fall on few magnitudes: both forms are tried, the smaller kept */
    ASSERT_TRUE(ingot_q8grid_detect(g_mx, NB) & (1u << INGOT_Q8GRID_FORM_MX));
    ASSERT_INT_EQ(0, (int)ingot_q8grid_detect(g_plain, NB));
    float none = 1.0f;
    ASSERT_INT_EQ(-1, ingot_q8grid_find_t(g_plain, NB / E, &none));
}

/* The forms forced on plain Q8_0 (the writer would keep mode QUANT): exact. NVFP4 finds no T, so
 * every nonzero block escapes and the cost over mode 3 is the flags and the unused tables (a
 * fixed ~300 bytes: < 0.03 b/w on this small tensor, ~0 on real ones). MX takes the 1 in 16
 * blocks whose amax has 3 mantissa bits, with tables sized for a real tensor. */
static void test_null_escapes_everything(void) {
    ingot_dtype q8 = (ingot_dtype)(INGOT_DTYPE_GGML + INGOT_GGML_Q8_0);
    uint64_t sizes[3];
    for (int k = 0; k < 3; k++) {
        ingot_qtensor_plan *p = NULL;
        int rc = k ? ingot_qtensor_plan_create_grid(q8, g_plain, E, R, C, (uint32_t)k, 2, &p)
                   : ingot_qtensor_plan_create(INGOT_MODE_QUANT, q8, g_plain, NULL, E * R, C, 2,
                                               &p);
        ASSERT_INT_EQ(0, rc);
        ingot_sink sk = {.fd = INGOT_SINK_MEMORY};
        uint8_t frame[16];
        ingot_store_u64(frame, 16 + ingot_qtensor_plan_prefix_bytes(p));
        ingot_store_u64(frame + 8, ingot_qtensor_plan_blocks(p));
        ASSERT_INT_EQ(0, ingot_sink_write(&sk, frame, 16));
        ASSERT_INT_EQ(0, ingot_qtensor_encode(p, 2, &sk));
        sizes[k] = sk.pos;
        ingot_entry e = {.name = "t", .dtype = q8, .mode = k ? INGOT_MODE_QUANT_GRID
                                                             : INGOT_MODE_QUANT,
                         .ndim = 3, .shape = {E, R, C}, .source_size = BYTES};
        uint8_t *out = malloc(BYTES);
        ASSERT_INT_EQ(0, ingot_tensor_decode_payload(&e, sk.mem, sk.pos, 1, NULL, NULL, 2, out));
        ASSERT_INT_EQ(0, memcmp(out, g_plain, BYTES));
        free(out);
        free(sk.mem);
        ingot_qtensor_plan_free(p);
    }
    printf("  null (plain Q8_0): mode 3 %.4f, NVFP4 form %.4f, MX form %.4f b/w\n",
           8.0 * (double)sizes[0] / (E * R * C), 8.0 * (double)sizes[1] / (E * R * C),
           8.0 * (double)sizes[2] / (E * R * C));
    ASSERT_TRUE(sizes[1] <= sizes[0] + (uint64_t)(E * R * C) * 3 / 8 / 100);
}

static void test_round_trips(void) {
    write_source();
    ingot_encode_stats st, v6;
    ASSERT_INT_EQ(0, encode(SRC, SRC_INGOT, 0, &st));
    ASSERT_INT_EQ(0, encode(SRC, V6_INGOT, 6, &v6));
    uint32_t version = 0;
    ASSERT_INT_EQ(1, ingot_reader_probe(SRC_INGOT, &version));
    ASSERT_INT_EQ(7, (int)version);
    ASSERT_INT_EQ(1, ingot_reader_probe(V6_INGOT, &version));
    ASSERT_TRUE(version <= 6);
    ASSERT_INT_EQ(3, (int)st.tensors[INGOT_MODE_QUANT_GRID]); /* NVFP4 3-D, NVFP4 2-D, MX */
    ASSERT_INT_EQ(1, (int)st.tensors[INGOT_MODE_QUANT]);      /* the plain tensor */
    ASSERT_INT_EQ(0, (int)v6.tensors[INGOT_MODE_QUANT_GRID]);
    double grid = bpw(&st, INGOT_MODE_QUANT_GRID);
    double mode3 = 8.0 * (double)(v6.payload_bytes[INGOT_MODE_QUANT] -
                                  st.payload_bytes[INGOT_MODE_QUANT]) /
                   (double)st.coded_elements[INGOT_MODE_QUANT_GRID];
    printf("  grid tensors: %.4f b/w (mode 3 %.4f); file %llu vs %llu bytes (source %llu)\n",
           grid, mode3, (unsigned long long)st.output_bytes,
           (unsigned long long)v6.output_bytes, (unsigned long long)st.source_bytes);
    ASSERT_TRUE(grid > 0.0 && grid + 1.0 < mode3);
    ASSERT_INT_EQ(0, reader_decode_all(SRC_INGOT));
    remove(DIR "/grid.out");
    ASSERT_INT_EQ(0, stream_decode(SRC_INGOT, DIR "/grid.out"));
    ASSERT_TRUE(test_files_equal(SRC, DIR "/grid.out"));
    char a[65], b[65];
    file_sha256(SRC, a);
    file_sha256(DIR "/grid.out", b);
    printf("  sha256 %s (source) %s (decoded)\n", a, b);
    ASSERT_INT_EQ(0, strcmp(a, b));
}

/* Payload offset and size of the first QUANT_GRID entry of form `form`. */
static int grid_entry(const char *path, uint32_t form, uint64_t *off, uint64_t *size) {
    ingot_reader *r = NULL;
    int found = 0;
    if (ingot_reader_open(path, &r))
        return 0;
    FILE *f = fopen(path, "rb");
    for (size_t i = 0; f && i < ingot_reader_count(r) && !found; i++) {
        const ingot_entry *e = ingot_reader_entry(r, i);
        uint8_t g[4];
        if (e->mode != INGOT_MODE_QUANT_GRID ||
            fseek(f, (long)(e->payload_offset + 16 + 48), SEEK_SET) || fread(g, 1, 4, f) != 4 ||
            ingot_load_u32(g) != form)
            continue;
        *off = e->payload_offset;
        *size = e->payload_size;
        found = 1;
    }
    if (f)
        fclose(f);
    ingot_reader_close(r);
    return found;
}

/* The mode in a version 6 file is refused as unsupported; a future version 8 by its number. */
static void test_versions_refused(void) {
    ingot_reader *r = NULL;
    ASSERT_INT_EQ(0, test_copy_flipped(SRC_INGOT, DIR "/v6.ingot", 4, 0x01, -1)); /* 7 -> 6 */
    ASSERT_INT_EQ(-INGOT_EUNSUPPORTED, ingot_reader_open(DIR "/v6.ingot", &r));
    ASSERT_INT_EQ(-INGOT_EUNSUPPORTED, stream_decode(DIR "/v6.ingot", DIR "/v6.out"));
    ASSERT_INT_EQ(0, test_copy_flipped(SRC_INGOT, DIR "/v8.ingot", 4, 0x0F, -1)); /* 7 -> 8 */
    ASSERT_INT_NE(0, ingot_reader_open(DIR "/v8.ingot", &r));
    ASSERT_INT_NE(0, stream_decode(DIR "/v8.ingot", DIR "/v8.out"));
    ASSERT_TRUE(test_file_size(DIR "/v8.out") < 0);
}

/* A T that builds no table (NaN) is refused; a valid but wrong T (one BF16 step) and one flipped
 * byte of the block area fail the decode. */
static void test_bad_t_and_flipped_byte(void) {
    uint64_t off = 0, size = 0;
    ASSERT_TRUE(grid_entry(SRC_INGOT, INGOT_Q8GRID_FORM_NVFP4, &off, &size));
    long t0 = (long)(off + 16 + 48 + 24); /* the first slab's T */
    FILE *f = fopen(SRC_INGOT, "rb");
    uint8_t tb[4];
    ASSERT_INT_EQ(0, fseek(f, t0, SEEK_SET));
    ASSERT_INT_EQ(4, (int)fread(tb, 1, 4, f));
    fclose(f);
    ASSERT_INT_EQ(0, test_copy_flipped(SRC_INGOT, DIR "/neg.ingot", t0 + 3, 0x80, -1));
    ASSERT_INT_EQ(-INGOT_EFORMAT, reader_decode_all(DIR "/neg.ingot")); /* a negative T */
    ASSERT_INT_EQ(0, test_copy_flipped(SRC_INGOT, DIR "/nan.ingot", t0 + 3, 0x7F ^ tb[3], -1));
    ASSERT_INT_EQ(-INGOT_EFORMAT, reader_decode_all(DIR "/nan.ingot")); /* exponent all ones */
    ASSERT_INT_EQ(0, test_copy_flipped(SRC_INGOT, DIR "/tstep.ingot", t0 + 2, 0x01, -1));
    ASSERT_INT_NE(0, reader_decode_all(DIR "/tstep.ingot"));
    ASSERT_INT_NE(0, stream_decode(DIR "/tstep.ingot", DIR "/tstep.out"));
    ASSERT_TRUE(test_file_size(DIR "/tstep.out") < 0);
    long at = (long)(off + size / 2);
    ASSERT_INT_EQ(0, test_copy_flipped(SRC_INGOT, DIR "/flip.ingot", at, 0x10, -1));
    ASSERT_INT_NE(0, reader_decode_all(DIR "/flip.ingot"));
    ASSERT_INT_NE(0, stream_decode(DIR "/flip.ingot", DIR "/flip.out"));
    ASSERT_INT_EQ(0, test_copy_flipped(SRC_INGOT, DIR "/noflip.ingot", at, 0x00, -1));
    ASSERT_INT_EQ(0, reader_decode_all(DIR "/noflip.ingot"));
}

/* Mutations of every grid payload: n random single-byte flips, each prefix byte flipped, and
 * truncations; each must be refused or decode exactly (no crash; run under ASan + UBSan). */
static void mutate(int n) {
    uint8_t *file = NULL;
    long size = test_file_size(SRC_INGOT);
    FILE *f = fopen(SRC_INGOT, "rb");
    ASSERT_TRUE(size > 0 && f);
    file = malloc((size_t)size);
    ASSERT_INT_EQ((int)size, (int)fread(file, 1, (size_t)size, f));
    fclose(f);
    ingot_reader *r = NULL;
    ASSERT_INT_EQ(0, ingot_reader_open(SRC_INGOT, &r));
    size_t tried = 0, refused = 0, exact = 0;
    test_rng = 99;
    for (size_t i = 0; i < ingot_reader_count(r); i++) {
        const ingot_entry *e = ingot_reader_entry(r, i);
        if (e->mode != INGOT_MODE_QUANT_GRID)
            continue;
        const uint8_t *pl = file + e->payload_offset;
        uint8_t *copy = malloc((size_t)e->payload_size), *out = malloc((size_t)e->source_size);
        uint8_t *want = malloc((size_t)e->source_size);
        ASSERT_INT_EQ(0, ingot_tensor_decode_payload(e, pl, e->payload_size, 1, NULL, NULL, 2,
                                                     want));
        uint64_t prefix = ingot_load_u64(pl);
        for (int k = 0; k < n + (int)prefix + 64; k++) {
            memcpy(copy, pl, (size_t)e->payload_size);
            uint64_t len = e->payload_size;
            if (k < (int)prefix) { /* each prefix byte */
                copy[k] ^= (uint8_t)(1u << (test_next() % 8));
            } else if (k < (int)prefix + 64) { /* truncations */
                len = test_next() % e->payload_size;
            } else {
                int flips = 1 + (int)(test_next() % 3);
                for (int j = 0; j < flips; j++)
                    copy[test_next() % e->payload_size] ^= (uint8_t)(1u << (test_next() % 8));
            }
            int rc = ingot_tensor_decode_payload(e, copy, len, 1, NULL, NULL, 2, out);
            tried++;
            if (rc)
                refused++;
            else if (!memcmp(out, want, (size_t)e->source_size))
                exact++;
            else /* accepted but different: the readers' entry hash must catch it */
                ASSERT_TRUE(ingot_hash64(out, (size_t)e->source_size) != e->hash);
        }
        free(copy);
        free(out);
        free(want);
    }
    ingot_reader_close(r);
    free(file);
    printf("  mutations: %zu tried, %zu refused, %zu decoded exactly, %zu differ (hash-checked)\n",
           tried, refused, exact, tried - refused - exact);
    ASSERT_TRUE(tried > 0);
}

static void test_mutations(void) { mutate(2000); }

/* Fuzz seeds (fuzz_ingot_grid.c): each grid payload with its shape byte (0: 3-D, 1: 2-D). */
static int write_seeds(const char *dir) {
    ingot_reader *r = NULL;
    FILE *in = fopen(SRC_INGOT, "rb");
    int rc = in ? ingot_reader_open(SRC_INGOT, &r) : -1, n = 0;
    for (size_t i = 0; !rc && i < ingot_reader_count(r); i++) {
        const ingot_entry *e = ingot_reader_entry(r, i);
        if (e->mode != INGOT_MODE_QUANT_GRID)
            continue;
        uint8_t *p = malloc((size_t)e->payload_size + 1);
        char path[512];
        snprintf(path, sizeof(path), "%s/grid%zu.bin", dir, i);
        FILE *out = fopen(path, "wb");
        p[0] = (uint8_t)(e->ndim == 3 ? 0 : 1);
        rc = !p || !out || fseek(in, (long)e->payload_offset, SEEK_SET) ||
             fread(p + 1, 1, (size_t)e->payload_size, in) != e->payload_size ||
             fwrite(p, 1, (size_t)e->payload_size + 1, out) != e->payload_size + 1;
        if (out)
            fclose(out);
        free(p);
        n++;
    }
    ingot_reader_close(r);
    if (in)
        fclose(in);
    printf("%d seeds\n", n);
    return rc || !n;
}

/* An NVFP4 grid prefix whose table reads fine but whose shape is refused (33 columns is not a
 * whole number of Q8_0 blocks): the decoder frees the table once. It used to free it twice. */
static void test_refused_shape_frees_once(void) {
    uint8_t p[48 + 24 + 8] = {0};
    p[48] = 1;                                  /* form NVFP4 */
    p[48 + 8] = 4;                              /* slab_rows */
    p[48 + 16] = 1;                             /* slabs */
    p[48 + 24 + 2] = 0x80, p[48 + 24 + 3] = 0x3f; /* t = 1.0f */
    ingot_dtype q8 = (ingot_dtype)(INGOT_DTYPE_GGML + INGOT_GGML_Q8_0);
    ingot_qtensor_decoder *d = NULL;
    uint64_t used = 0;
    ASSERT_INT_EQ(-INGOT_EFORMAT, ingot_qtensor_decoder_open(INGOT_MODE_QUANT_GRID, q8, 4, 33, p,
                                                             sizeof(p), &d, &used));
    ASSERT_TRUE(d == NULL);
}

/* Red build: the decoder alone is broken; decoding the normal build's file must fail. */
static void test_red_fails(void) {
    ASSERT_INT_NE(0, reader_decode_all(SRC_INGOT));
    ASSERT_INT_NE(0, stream_decode(SRC_INGOT, DIR "/red.out"));
    ASSERT_TRUE(test_file_size(DIR "/red.out") < 0);
}

int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "red")) {
        RUN_TEST(red_fails);
    } else if (argc > 2 && !strcmp(argv[1], "seeds")) {
        return write_seeds(argv[2]);
    } else if (argc > 2 && !strcmp(argv[1], "mutate")) {
        mutate(atoi(argv[2]));
    } else {
        RUN_TEST(chain_matches_reference);
        RUN_TEST(search_and_detect);
        RUN_TEST(null_escapes_everything);
        RUN_TEST(round_trips);
        RUN_TEST(versions_refused);
        RUN_TEST(bad_t_and_flipped_byte);
        RUN_TEST(refused_shape_frees_once);
        RUN_TEST(mutations);
    }
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}

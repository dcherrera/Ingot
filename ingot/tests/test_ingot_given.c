/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_ingot_given.c
 * @brief  Mode QUANT_GIVEN (Q8_0 fine-tune given its base): the integer prediction against an
 *         exact reference, round trips of a full tune, a partial tune and a repack (random access
 *         and streaming), sizes against flags-only (mode QUANT_DELTA), and the must-fail checks:
 *         no base, a wrong base, one flipped payload byte, the mode in a version 5 file.
 *         Built with -DINGOT_Q8_GIVEN_RED (the prediction truncates instead of rounding), the
 *         same binary decodes the file the normal build wrote and must fail.
 *         Usage: test_ingot_given [red]
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "ingot/tests/ingot_test.h"
#include "ingot/codec/ingot_block.h"
#include "ingot/codec/ingot_q8.h"
#include "ingot/container/ingot_base.h"
#include "ingot/container/ingot_header.h"
#include "ingot/container/ingot_reader.h"
#include "ingot/container/ingot_stream.h"
#include "ingot/container/ingot_writer.h"
#include "ingot/core/ingot_bf16.h"
#include "ingot/core/ingot_error.h"
#include "ingot/core/ingot_ggml.h"
#include "ingot/core/ingot_input.h"
#include "ingot_test_files.h"

#define DIR "build/test_data/given"
#define BASE DIR "/base.gguf"
#define TUNE DIR "/tune.gguf"
#define OTHER DIR "/other.gguf"
#define TUNE_INGOT DIR "/tune.gguf.ingot"

enum { R = 256, C = 4096, BYTES = R * C / 32 * 34 };

static double f16_value(uint16_t h) {
    int e = (h >> 10) & 0x1F, m = h & 0x3FF;
    double v = e ? ldexp(1024.0 + m, e - 25) : ldexp((double)m, -24);
    return (h & 0x8000) ? -v : v;
}

/* round(qb * db / dt) half away from zero, clamped: in doubles (exact for these magnitudes). */
static int reference_predict(int qb, uint16_t db, uint16_t dt) {
    if (db == dt || !qb)
        return qb;
    if (((db >> 10) & 0x1F) == 0x1F || ((dt >> 10) & 0x1F) == 0x1F)
        return qb;
    double vt = f16_value(dt);
    if (vt == 0.0)
        return 0;
    double x = (double)qb * f16_value(db) / vt;
    double q = floor(fabs(x) + 0.5);
    q = q > 127.0 ? 127.0 : q;
    return x < 0 ? -(int)q : (int)q;
}

static void test_predict_matches_exact_reference(void) {
    uint16_t d = 0x2400; /* 2^-6 */
    ASSERT_INT_EQ(3, ingot_q8_given_predict(3, d, d));
    ASSERT_INT_EQ(2, ingot_q8_given_predict(3, d, (uint16_t)(d + 0x400)));   /* 1.5 -> 2 */
    ASSERT_INT_EQ(-2, ingot_q8_given_predict(-3, d, (uint16_t)(d + 0x400))); /* -1.5 -> -2 */
    ASSERT_INT_EQ(127, ingot_q8_given_predict(100, d, (uint16_t)(d - 0x400)));
    ASSERT_INT_EQ(0, ingot_q8_given_predict(100, d, 0));
    ASSERT_INT_EQ(-127, ingot_q8_given_predict(-1, 0x7BFF, 0x0001)); /* max over min subnormal */
    ASSERT_INT_EQ(0, ingot_q8_given_predict(127, 0x0001, 0x7BFF));
    size_t mismatch = 0, n = 0;
    test_rng = 5;
    for (int i = 0; i < 2000000; i++) {
        int qb = (int)(test_next() % 255) - 127;
        uint16_t db = (uint16_t)(test_next() % 0x7C00), dt = (uint16_t)(test_next() % 0x7C00);
        if (i & 1) /* nearby scales, as in real tunes */
            dt = (uint16_t)(db + (int)(test_next() % 129) - 64);
        if (dt >= 0x7C00)
            continue;
        if (i % 7 == 0)
            dt |= 0x8000; /* sign of the ratio */
        n++;
        mismatch += ingot_q8_given_predict(qb, db, dt) != reference_predict(qb, db, dt);
    }
    printf("  prediction: %zu of %zu (qb, db, dt) differ from the exact reference\n", mismatch,
           n);
    ASSERT_INT_EQ(0, (int)mismatch);
}

/* Q8_0 of BF16 weights w (rows x cols). */
static uint8_t *quantize(const uint16_t *w) {
    uint8_t *q = malloc(BYTES);
    test_q8_quantize(w, (size_t)R * C, q);
    return q;
}

static uint16_t *gauss_weights(double sigma) {
    uint16_t *w = malloc((size_t)R * C * sizeof(*w));
    for (size_t r = 0; r < R; r++) {
        double s = sigma * (0.5 + (double)(test_next() % 1000) / 1000.0);
        for (size_t c = 0; c < C; c++)
            w[r * C + c] = ingot_f32_to_bf16((float)(s * test_gauss()));
    }
    return w;
}

/* w + eps * |w| * noise on rows r with (r % every) == 0, as BF16. */
static uint16_t *tuned(const uint16_t *w, double eps, int every) {
    uint16_t *t = malloc((size_t)R * C * sizeof(*t));
    memcpy(t, w, (size_t)R * C * sizeof(*t));
    for (size_t r = 0; r < R; r += (size_t)every)
        for (size_t c = 0; c < C; c++) {
            float v = ingot_bf16_to_f32(w[r * C + c]);
            t[r * C + c] = ingot_f32_to_bf16(v + (float)(eps * fabs(v) * test_gauss()));
        }
    return t;
}

/* Base: up, down, q (Q8_0) and a norm; tune: up fully tuned, down tuned on 1 row in 4, q a
 * repack (identical); other: another tune of the same base (a wrong base for tune). */
static void write_files(void) {
    mkdir("build/test_data", 0755);
    mkdir(DIR, 0755);
    test_rng = 77;
    uint16_t *wu = gauss_weights(0.02), *wd = gauss_weights(0.03), *wq = gauss_weights(0.01);
    uint16_t *tu = tuned(wu, 0.05, 1), *td = tuned(wd, 0.05, 4), *ou = tuned(wu, 0.05, 1);
    uint8_t *bu = quantize(wu), *bd = quantize(wd), *bq = quantize(wq);
    uint8_t *qu = quantize(tu), *qd = quantize(td), *xu = quantize(ou);
    float norm[C];
    for (int i = 0; i < C; i++)
        norm[i] = (float)(1.0 + 0.1 * test_gauss());
    test_gguf_tensor t[4] = {
        {"blk.0.ffn_up.weight", INGOT_GGML_Q8_0, 2, {C, R}, bu, BYTES},
        {"blk.0.ffn_norm.weight", INGOT_GGML_F32, 1, {C}, norm, sizeof(norm)},
        {"blk.0.ffn_down.weight", INGOT_GGML_Q8_0, 2, {C, R}, bd, BYTES},
        {"blk.0.attn_q.weight", INGOT_GGML_Q8_0, 2, {C, R}, bq, BYTES},
    };
    ASSERT_INT_EQ(0, test_write_gguf(BASE, t, 4, 0));
    t[0].data = qu;
    t[2].data = qd;
    ASSERT_INT_EQ(0, test_write_gguf(TUNE, t, 4, 0));
    t[0].data = xu;
    t[2].data = bd;
    ASSERT_INT_EQ(0, test_write_gguf(OTHER, t, 4, 0));
    free(wu), free(wd), free(wq), free(tu), free(td), free(ou);
    free(bu), free(bd), free(bq), free(qu), free(qd), free(xu);
}

static int encode(const char *src, const char *base, const char *dst, int max_version,
                  ingot_encode_stats *st) {
    ingot_base_set *b = NULL;
    const char *paths[1] = {base};
    int rc = ingot_base_set_open(paths, 1, 2, &b);
    ingot_encode_options opt = {.threads = 2, .base = b, .self_check = 1,
                                .max_version = max_version};
    if (!rc)
        rc = ingot_encode_file(src, dst, &opt, st);
    ingot_base_set_close(b);
    return rc;
}

static int stream_decode(const char *ingot, const char *base, const char *out) {
    ingot_base_set *b = NULL;
    ingot_input *in = NULL;
    const char *paths[1] = {base};
    int rc = base ? ingot_base_set_open(paths, 1, 2, &b) : 0;
    if (!rc)
        rc = ingot_input_open_path(ingot, &in);
    ingot_stream_options opt = {.threads = 2, .base = b, .check_base_sha256 = 1};
    if (!rc)
        rc = ingot_stream_decode_to_file(in, out, &opt, NULL);
    ingot_input_close(in);
    ingot_base_set_close(b);
    return rc;
}

/* Decode every entry by random access; 0 if every one decodes and matches its hash. */
static int reader_decode_all(const char *ingot, const char *base) {
    ingot_reader *r = NULL;
    ingot_base_set *b = NULL;
    const char *paths[1] = {base};
    int rc = ingot_reader_open(ingot, &r);
    if (!rc && base)
        rc = ingot_base_set_open(paths, 1, 2, &b);
    for (size_t i = 0; !rc && i < ingot_reader_count(r); i++) {
        const ingot_entry *e = ingot_reader_entry(r, i);
        uint8_t *out = malloc((size_t)e->source_size + 1);
        rc = out ? ingot_reader_decode(r, i, b, 2, out) : -INGOT_ENOMEM;
        free(out);
    }
    ingot_base_set_close(b);
    ingot_reader_close(r);
    return rc;
}

static double bits_per_weight(const ingot_encode_stats *st, ingot_mode m) {
    return st->coded_elements[m] ? 8.0 * (double)st->payload_bytes[m] /
                                       (double)st->coded_elements[m]
                                 : 0.0;
}

static void test_tune_round_trips(void) {
    write_files();
    ingot_encode_stats st, flags;
    ASSERT_INT_EQ(0, encode(TUNE, BASE, TUNE_INGOT, 0, &st));
    ASSERT_INT_EQ(2, (int)st.tensors[INGOT_MODE_QUANT_GIVEN]); /* up (full), down (partial) */
    ASSERT_INT_EQ(1, (int)st.tensors[INGOT_MODE_QUANT_DELTA]); /* q: a repack */
    uint32_t version = 0;
    ASSERT_INT_EQ(1, ingot_reader_probe(TUNE_INGOT, &version));
    ASSERT_INT_EQ(6, (int)version);
    ASSERT_INT_EQ(0, encode(TUNE, BASE, DIR "/tune_v5.gguf.ingot", 5, &flags));
    ASSERT_INT_EQ(0, (int)flags.tensors[INGOT_MODE_QUANT_GIVEN]);
    ASSERT_INT_EQ(1, ingot_reader_probe(DIR "/tune_v5.gguf.ingot", &version));
    ASSERT_TRUE(version <= 5);
    double given = bits_per_weight(&st, INGOT_MODE_QUANT_GIVEN);
    double flags_only = 8.0 * (double)(flags.payload_bytes[INGOT_MODE_QUANT_DELTA] -
                                       st.payload_bytes[INGOT_MODE_QUANT_DELTA]) /
                        (double)st.coded_elements[INGOT_MODE_QUANT_GIVEN];
    printf("  up + down: given %.4f b/w, flags-only %.4f b/w; file %llu vs %llu bytes "
           "(source %llu)\n", given, flags_only, (unsigned long long)st.output_bytes,
           (unsigned long long)flags.output_bytes, (unsigned long long)st.source_bytes);
    ASSERT_TRUE(given > 0.0 && given + 1.0 < flags_only);
    ASSERT_INT_EQ(0, reader_decode_all(TUNE_INGOT, BASE));
    remove(DIR "/tune.out");
    ASSERT_INT_EQ(0, stream_decode(TUNE_INGOT, BASE, DIR "/tune.out"));
    ASSERT_TRUE(test_files_equal(TUNE, DIR "/tune.out"));
    remove(DIR "/tune.out");
    ASSERT_INT_EQ(0, stream_decode(DIR "/tune_v5.gguf.ingot", BASE, DIR "/tune.out"));
    ASSERT_TRUE(test_files_equal(TUNE, DIR "/tune.out"));
}

static void test_wrong_or_missing_base_refused(void) {
    ASSERT_INT_EQ(-INGOT_EBASE, stream_decode(TUNE_INGOT, NULL, DIR "/w.out"));
    ASSERT_INT_EQ(-INGOT_EBASE, stream_decode(TUNE_INGOT, OTHER, DIR "/w.out"));
    ASSERT_INT_EQ(-INGOT_EBASE, reader_decode_all(TUNE_INGOT, OTHER));
    ASSERT_TRUE(test_file_size(DIR "/w.out") < 0);
}

/* Payload of the first QUANT_GIVEN entry: one byte in the middle of its first block flipped
 * must fail; the file untouched decodes. */
static void test_flipped_payload_byte_fails(void) {
    ingot_reader *r = NULL;
    ASSERT_INT_EQ(0, ingot_reader_open(TUNE_INGOT, &r));
    const ingot_entry *e = NULL;
    for (size_t i = 0; r && i < ingot_reader_count(r) && !e; i++)
        if (ingot_reader_entry(r, i)->mode == INGOT_MODE_QUANT_GIVEN)
            e = ingot_reader_entry(r, i);
    ASSERT_NOT_NULL(e);
    long size = test_file_size(TUNE_INGOT);
    FILE *f = fopen(TUNE_INGOT, "rb");
    uint8_t frame[16];
    ASSERT_INT_EQ(0, fseek(f, (long)e->payload_offset, SEEK_SET));
    ASSERT_INT_EQ(16, (int)fread(frame, 1, 16, f));
    fclose(f);
    uint64_t prefix = ingot_load_u64(frame), blocks = ingot_load_u64(frame + 8);
    long at = (long)(e->payload_offset + prefix + 8 * (blocks + 1) + 1000);
    ingot_reader_close(r);
    ASSERT_TRUE(at < size);
    ASSERT_INT_EQ(0, test_copy_flipped(TUNE_INGOT, DIR "/flip.ingot", at, 0x10, -1));
    ASSERT_INT_NE(0, reader_decode_all(DIR "/flip.ingot", BASE));
    ASSERT_INT_NE(0, stream_decode(DIR "/flip.ingot", BASE, DIR "/flip.out"));
    ASSERT_INT_EQ(0, test_copy_flipped(TUNE_INGOT, DIR "/noflip.ingot", at, 0x00, -1));
    ASSERT_INT_EQ(0, reader_decode_all(DIR "/noflip.ingot", BASE));
}

/* Mode QUANT_GIVEN in a file labelled version 5 is refused as unsupported (and a version 5
 * reader refuses version 6 by its number: test_ingot_container, version 8 there). */
static void test_mode_needs_version_6(void) {
    ASSERT_INT_EQ(0, test_copy_flipped(TUNE_INGOT, DIR "/v5.ingot", 4, 0x03, -1)); /* 6 -> 5 */
    ingot_reader *r = NULL;
    ASSERT_INT_EQ(-INGOT_EUNSUPPORTED, ingot_reader_open(DIR "/v5.ingot", &r));
    ASSERT_INT_EQ(-INGOT_EUNSUPPORTED, stream_decode(DIR "/v5.ingot", BASE, DIR "/v5.out"));
}

/* Red build: the prediction truncates, so the decode of the normal build's file must fail. */
static void test_red_rounding_fails(void) {
    ASSERT_INT_EQ(1, ingot_q8_given_predict(3, 0x2400, 0x2800)); /* the red build is active */
    ASSERT_INT_NE(0, reader_decode_all(TUNE_INGOT, BASE));
    ASSERT_INT_NE(0, stream_decode(TUNE_INGOT, BASE, DIR "/red.out"));
    ASSERT_TRUE(test_file_size(DIR "/red.out") < 0);
}

int main(int argc, char **argv) {
    if (argc > 1 && !strcmp(argv[1], "red")) {
        RUN_TEST(red_rounding_fails);
    } else {
        RUN_TEST(predict_matches_exact_reference);
        RUN_TEST(tune_round_trips);
        RUN_TEST(wrong_or_missing_base_refused);
        RUN_TEST(flipped_payload_byte_fails);
        RUN_TEST(mode_needs_version_6);
    }
    TEST_REPORT();
    return __ft_failed > 0 ? 1 : 0;
}

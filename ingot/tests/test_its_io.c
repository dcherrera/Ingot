/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   test_its_io.c
 * @brief  The its_io hook.  A recording backend (its_io_rec.h) runs create, append, sync, abandon,
 *         reopen after a cut, seal, open and close, and must see each phase's exact calls.  Every
 *         cut of the recorded log (whole, a torn last write, unsynced writes lost) is replayed to a
 *         file that must recover per its_shard_reopen's contract.  One fault at every call of the
 *         run (ENOSPC, EIO, short write, EINTR, ...) is reported as ITS_EIO and never leaves a
 *         shard that opens with wrong data, nor a leaked fd.  Threads share one backend (TSan).
 *
 *   test_its_io WORK_DIR [red]   (red: the ITS_IO_RED_BYPASS build; passes only if a count fails)
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "ingot/ingotts/its_container_internal.h"
#include "ingot/tests/its_io_rec.h"
#include "ingot/tests/its_test_util.h"

#define NB1     6           /* blocks before the reopen */
#define NB      9           /* in all */
#define SYNC_K  3           /* the one block appended with ITS_SYNC_DATA */
#define JUNK    37          /* torn tail written before the reopen */
#define THREADS 4

static uint8_t *blk[NB];
static size_t blen[NB];
static its_enc *enc;
static its_zstd_ctx *dctx;
static const char *work_dir;
static int count_failures;   /* call-count mismatches (what the red build must produce) */
static int red;              /* red mode: a mismatch is expected, printed as "red:" */
static int cuts, cut_reopens;

typedef struct {
    uint32_t acked;     /* blocks whose append returned 0 */
    int      created;   /* its_shard_create returned 0 */
    int      sealed;    /* its_shard_seal returned 0 */
    int      step;      /* the step that failed (-1: none) */
    int      rc;
} outcome;

static void snap(rec_io *r, long out[OP_N])
{
    pthread_mutex_lock(&r->mu);
    memcpy(out, r->count, sizeof(r->count));
    pthread_mutex_unlock(&r->mu);
}

/* The calls since before must be exactly exp (per kind). */
static void want(const char *what, rec_io *r, const long before[OP_N], const int exp[OP_N])
{
    long now[OP_N];

    snap(r, now);
    for (int op = 0; op < OP_N; op++) {
        if (now[op] - before[op] == exp[op])
            continue;
        count_failures++;
        if (red)
            printf("red: %s: %ld %s calls, want %d\n", what, now[op] - before[op],
                   rec_op_name[op], exp[op]);
        else
            CHECK(0, "%s: %ld %s calls, want %d", what, now[op] - before[op], rec_op_name[op],
                  exp[op]);
    }
}

static void set_issued(rec_io *r, uint32_t n)
{
    pthread_mutex_lock(&r->mu);
    r->issued = n;
    pthread_mutex_unlock(&r->mu);
}

/* The lowest free fd: unchanged after a run means the run closed every fd it opened. */
static int free_fd(void)
{
    int fd = open("/dev/null", O_RDONLY);

    if (fd >= 0)
        close(fd);
    return fd;
}

/* Seal w (posix writer), open the result and check it holds exactly blocks 0 .. kept-1. */
static int blocks_ok(const char *p, its_wshard *w, uint32_t kept)
{
    its_shard *s = NULL;
    its_shard_meta m;
    char err[256] = "";
    uint8_t *out = malloc(65536);
    int ok = out != NULL;

    if (w && its_shard_seal(w) != 0)
        ok = 0;
    if (ok && its_shard_open(p, NULL, 0, &s, err, sizeof(err)) != 0)
        ok = 0;
    if (ok) {
        its_shard_info(s, &m);
        ok = m.n_blocks == kept;
        for (uint32_t i = 0; ok && i < kept; i++)
            ok = its_shard_decode(s, dctx, i, out, 65536) == 0 && memcmp(out, blk[i], blen[i]) == 0;
    }
    its_shard_close(s);
    free(out);
    return ok;
}

/* JUNK bytes after the end through io (a crash mid-append); returns the bytes written. */
static size_t junk_tail(const its_io *io, const char *p)
{
    uint8_t junk[JUNK];
    uint64_t size = 0;
    int64_t n = -1;
    int fd = ITS_IO(io, open, p, O_RDWR, 0);

    memset(junk, 0xA5, sizeof(junk));
    if (fd < 0)
        return 0;
    if (ITS_IO(io, fsize, fd, &size) == 0)
        n = ITS_IO(io, pwrite, fd, junk, sizeof(junk), size);
    ITS_IO(io, close, fd);
    return n > 0 ? (size_t)n : 0;
}

static outcome failed(outcome o, int step, int rc)
{
    o.step = step;
    o.rc = rc;
    return o;
}

/* Append blocks [from, to); stops at the first failure (then checks the writer refuses more). */
static int add_blocks(rec_io *r, its_wshard *w, uint32_t from, uint32_t to, outcome *o, int count)
{
    long before[OP_N];

    for (uint32_t k = from; k < to; k++) {
        int sync = k == SYNC_K ? ITS_SYNC_DATA : ITS_SYNC_NONE;
        snap(r, before);
        set_issued(r, k + 1);
        int rc = its_shard_add(w, enc, blk[k], blen[k], ITS_LEVEL_FAST, sync, NULL, NULL);
        if (count)
            want(sync ? "append (sync)" : "append", r, before,
                 (const int[OP_N]){[OP_PWRITE] = 1, [OP_FDATASYNC] = sync ? 1 : 0});
        if (rc) {
            CHECK(its_shard_add(w, enc, blk[k], blen[k], ITS_LEVEL_FAST, 0, NULL, NULL) == ITS_EIO,
                  "a broken writer refuses appends");
            CHECK(its_shard_seal(w) == ITS_EIO, "a broken writer does not seal");
            return rc;
        }
        o->acked = k + 1;
        rec_mark(r, o->acked, 1);
    }
    return 0;
}

/* The whole run through io; with count set, each phase's calls are checked. */
static outcome scenario(rec_io *r, const its_io *io, const char *p, int count)
{
    outcome o = {0, 0, 0, -1, 0};
    its_wshard *w = NULL;
    its_shard *s = NULL;
    its_recovery rep = {0};
    long before[OP_N];
    char err[256];
    int rc = 0;

    remove(p);
    snap(r, before);
    set_issued(r, 0);
    rc = its_shard_create_io(p, ITS_SEP_NONE, NULL, 65536, io, &w);
    if (count)   /* file open + header write + fsync; the directory's open + fsync + close */
        want("create", r, before,
             (const int[OP_N]){[OP_OPEN] = 2, [OP_PWRITE] = 1, [OP_FSYNC] = 2, [OP_CLOSE] = 1});
    if (rc)
        return failed(o, 0, rc);
    o.created = 1;
    rec_mark(r, 0, 1);
    if ((rc = add_blocks(r, w, 0, NB1, &o, count)) != 0)
        return failed(o, 1, rc);
    snap(r, before);
    rc = its_shard_sync(w);
    if (count)
        want("sync", r, before, (const int[OP_N]){[OP_FDATASYNC] = 1});
    if (rc) {
        its_shard_abandon(w);
        return failed(o, 2, rc);
    }
    snap(r, before);
    its_shard_abandon(w);
    if (count)
        want("abandon", r, before, (const int[OP_N]){[OP_CLOSE] = 1});
    size_t junk = junk_tail(io, p);
    snap(r, before);
    rc = its_shard_reopen_io(p, NULL, io, &w, &rep);
    if (count)   /* the scan's map, then truncate the torn tail and fsync */
        want("reopen after a cut", r, before,
             (const int[OP_N]){[OP_OPEN] = 1, [OP_FSIZE] = 1, [OP_MMAP] = 1, [OP_MUNMAP] = 1,
                               [OP_FTRUNCATE] = 1, [OP_FSYNC] = 1});
    if (rc)
        return failed(o, 3, rc);
    CHECK(rep.blocks == o.acked && rep.bytes_dropped == junk, "reopen: %u blocks, %llu dropped",
          rep.blocks, (unsigned long long)rep.bytes_dropped);
    if ((rc = add_blocks(r, w, NB1, NB, &o, count)) != 0)
        return failed(o, 4, rc);
    snap(r, before);
    rc = its_shard_seal(w);
    if (count)
        want("seal", r, before, (const int[OP_N]){[OP_PWRITE] = 1, [OP_FSYNC] = 1, [OP_CLOSE] = 1});
    if (rc)
        return failed(o, 5, rc);
    o.sealed = 1;
    snap(r, before);
    rc = its_shard_open_io(p, NULL, 0, io, &s, err, sizeof(err));
    if (count)
        want("open", r, before,
             (const int[OP_N]){[OP_OPEN] = 1, [OP_FSIZE] = 1, [OP_MMAP] = 1, [OP_CLOSE] = 1});
    if (rc)
        return failed(o, 6, rc);
    uint8_t *out = malloc(65536);
    for (uint32_t i = 0; out && i < NB; i++)
        CHECK(its_shard_decode(s, dctx, i, out, 65536) == 0 && memcmp(out, blk[i], blen[i]) == 0,
              "open: block %u decodes", i);
    free(out);
    snap(r, before);
    its_shard_close(s);
    if (count)
        want("close", r, before, (const int[OP_N]){[OP_MUNMAP] = 1});
    return o;
}

/* ---- crash cuts ---- */

typedef struct {
    uint8_t *buf;
    size_t   len, cap;
    int      exists;
} image;

static void img_write(image *im, uint64_t off, const uint8_t *data, size_t n)
{
    size_t end = (size_t)off + n;

    if (end > im->cap) {
        size_t cap = end * 2;
        uint8_t *grown = realloc(im->buf, cap);
        if (!grown)
            return;
        memset(grown + im->cap, 0, cap - im->cap);
        im->buf = grown;
        im->cap = cap;
    }
    if (off > im->len)
        memset(im->buf + im->len, 0, (size_t)off - im->len);
    if (data)
        memcpy(im->buf + off, data, n);
    else
        memset(im->buf + off, 0, n);
    if (end > im->len)
        im->len = end;
}

/* The file after events [0, p) and, when torn > 0, the first torn bytes of event p's write.
   lost: every write after the last sync reached the file as zeros (its size did change). */
static void replay(const rec_io *r, size_t p, size_t torn, int lost, image *im)
{
    size_t last_sync = 0;
    int synced = 0;

    im->len = 0;
    im->exists = 0;
    for (size_t i = 0; i < p; i++)
        if (r->log[i].kind == EV_SYNC) {
            last_sync = i;
            synced = 1;
        }
    for (size_t i = 0; i <= p && i < r->n; i++) {
        const rec_ev *e = &r->log[i];
        if (i == p && !(torn && e->kind == EV_WRITE))
            break;
        int zero = lost && (!synced || i > last_sync);
        switch (e->kind) {
        case EV_CREATE:
            im->exists = 1;
            im->len = 0;
            break;
        case EV_WRITE:
            img_write(im, e->off, zero ? NULL : e->data, i == p ? torn : (size_t)e->len);
            break;
        case EV_TRUNC:
            if (e->off < im->len)
                im->len = (size_t)e->off;
            else
                img_write(im, im->len, NULL, (size_t)e->off - im->len);
            break;
        case EV_UNLINK:
            im->exists = 0;
            break;
        default:
            break;
        }
    }
}

/* What a cut at p promises: created, blocks acknowledged, blocks synced. */
static void promised(const rec_io *r, size_t p, int *created, uint32_t *acked, uint32_t *synced)
{
    *created = 0;
    *acked = *synced = 0;
    for (size_t i = 0; i < p; i++) {
        if (r->log[i].kind == EV_MARK) {
            *created |= r->log[i].created;
            *acked = r->log[i].blocks;
        } else if (r->log[i].kind == EV_SYNC) {
            *synced = r->log[i].blocks;
        }
    }
}

static void check_cut(const rec_io *r, size_t p, size_t torn, int lost, image *im)
{
    char cp[1024];
    int created = 0;
    uint32_t acked = 0, synced = 0;
    its_wshard *w = NULL;
    its_recovery rep = {0};

    replay(r, p, torn, lost, im);
    promised(r, p, &created, &acked, &synced);
    uint32_t need = lost ? synced : acked;
    cuts++;
    snprintf(cp, sizeof(cp), "%s/io_cut.its", work_dir);
    remove(cp);
    if (!im->exists) {
        CHECK(!created, "cut %zu: the file is gone after create returned", p);
        return;
    }
    static const uint8_t empty[1];   /* fwrite's buffer must not be NULL, even for 0 bytes */
    CHECK(its_test_write(cp, im->len ? im->buf : empty, im->len) == 0, "cut %zu: write %s", p, cp);
    int rc = its_shard_reopen(cp, NULL, &w, &rep);
    cut_reopens++;
    if (rc == ITS_ESEALED) {
        CHECK(blocks_ok(cp, NULL, NB), "cut %zu (torn %zu lost %d): sealed shard reads back", p,
              torn, lost);
    } else if (rc == 0) {
        CHECK(rep.blocks >= need && rep.blocks <= NB,
              "cut %zu (torn %zu lost %d): kept %u, need %u", p, torn, lost, rep.blocks, need);
        CHECK(blocks_ok(cp, w, rep.blocks), "cut %zu (torn %zu lost %d): kept blocks are exact", p,
              torn, lost);
    } else {
        CHECK(rc == ITS_EHEADER && !created, "cut %zu (torn %zu lost %d): reopen %s", p, torn, lost,
              its_error_name(rc));
    }
}

static void test_record_and_cuts(void)
{
    char p[1024];
    rec_io r;
    image im = {0};

    snprintf(p, sizeof(p), "%s/io_rec.its", work_dir);
    rec_init(&r, p);
    its_io io = rec_its_io(&r);
    outcome o = scenario(&r, &io, p, 1);
    CHECK(o.step < 0 && o.sealed && o.acked == NB, "recorded run: step %d rc %s", o.step,
          its_error_name(o.rc));
    CHECK(!r.oom && r.n > 20, "log: %zu events", r.n);
    for (size_t i = 0; i <= r.n; i++) {
        check_cut(&r, i, 0, 0, &im);
        check_cut(&r, i, 0, 1, &im);
        if (i < r.n && r.log[i].kind == EV_WRITE) {
            size_t len = (size_t)r.log[i].len;
            size_t at[3] = {1, len / 2, len - 1};
            for (int t = 0; t < 3; t++)
                if (at[t] > 0 && at[t] < len)
                    check_cut(&r, i, at[t], 0, &im);
        }
    }
    free(im.buf);
    rec_free(&r);
}

/* ---- faults ---- */

/* After a run that hit a fault: the file holds exactly what was acknowledged, or nothing. */
static void check_file(const char *p, const outcome *o, const char *what)
{
    its_wshard *w = NULL;
    its_recovery rep = {0};

    if (!o->created) {
        CHECK(access(p, F_OK) != 0, "%s: a failed create leaves no file", what);
        return;
    }
    int rc = its_shard_reopen(p, NULL, &w, &rep);
    if (rc == ITS_ESEALED) {
        CHECK(o->acked == NB && blocks_ok(p, NULL, NB), "%s: sealed shard reads back", what);
        return;
    }
    CHECK(rc == 0 && rep.blocks == o->acked, "%s: reopen %s, %u blocks, want %u", what,
          its_error_name(rc), rep.blocks, o->acked);
    if (rc == 0)
        CHECK(blocks_ok(p, w, rep.blocks), "%s: kept blocks are exact", what);
}

static void fault_run(rec_io *r, const char *p, const char *what, int want_step)
{
    its_io io = rec_its_io(r);
    int fd0 = free_fd();
    outcome o = scenario(r, &io, p, 0);

    CHECK(r->failed == (r->fail_op >= 0), "%s: fault hit %ld times", what, r->failed);
    if (want_step >= -1)
        CHECK(o.step == want_step, "%s: failed at step %d, want %d", what, o.step, want_step);
    if (o.step >= 0)
        CHECK(o.rc == ITS_EIO, "%s: step %d returned %s, want ITS_EIO", what, o.step,
              its_error_name(o.rc));
    CHECK(free_fd() == fd0, "%s: an fd leaked", what);
    check_file(p, &o, what);
}

static void test_faults(void)
{
    char p[1024], what[128];
    long clean[OP_N];
    rec_io r;
    int runs = 0;

    snprintf(p, sizeof(p), "%s/io_fault.its", work_dir);
    rec_init(&r, NULL);
    fault_run(&r, p, "clean run", -1);
    snap(&r, clean);
    for (int op = 0; op < OP_N; op++)
        for (long nth = 1; nth <= clean[op]; nth++) {
            rec_reset(&r);
            r.fail_op = op;
            r.fail_nth = nth;
            snprintf(what, sizeof(what), "fault %s #%ld", rec_op_name[op], nth);
            fault_run(&r, p, what, -2);
            runs++;
        }
    /* 5 open, 5 close, 12 pwrite, 4 fsync, 2 fdatasync, 1 ftruncate, 3 fsize, 2 mmap, 2 munmap */
    CHECK(runs == 36, "fault sweep: %d runs, want 36", runs);

    /* The named cases.  pwrite #1 is the header, #2.. the blocks; fsync #1-2 create, #3 the
       reopen's truncate, #4 the seal. */
    static const struct {
        const char *what;
        int op, err;
        long nth, short_nth, eintr_nth;
        int step;
    } cases[] = {
        {"ENOSPC on a block write", OP_PWRITE, ENOSPC, 3, 0, 0, 1},
        {"short write, then the rest", -1, 0, 0, 3, 0, -1},
        {"short write, then ENOSPC", OP_PWRITE, ENOSPC, 4, 3, 0, 1},
        {"EINTR, then the write", -1, 0, 0, 0, 3, -1},
        {"EIO on the append's fdatasync", OP_FDATASYNC, EIO, 1, 0, 0, 1},
        {"EIO on its_shard_sync", OP_FDATASYNC, EIO, 2, 0, 0, 2},
        {"ENOSPC on the seal's write", OP_PWRITE, ENOSPC, (long)NB + 3, 0, 0, 5},
        {"EIO on the seal's fsync", OP_FSYNC, EIO, 4, 0, 0, 5},
        {"EIO on the reopen's truncate", OP_FTRUNCATE, EIO, 1, 0, 0, 3},
        {"EIO on the open's map", OP_MMAP, ENOMEM, 2, 0, 0, 6},
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        rec_reset(&r);
        r.fail_op = cases[i].op;
        r.fail_nth = cases[i].nth;
        r.fail_err = cases[i].err;
        r.short_nth = cases[i].short_nth;
        r.eintr_nth = cases[i].eintr_nth;
        fault_run(&r, p, cases[i].what, cases[i].step);
        if (cases[i].op < 0)   /* a short write or EINTR: the shard wrote the rest itself */
            CHECK(r.count[OP_PWRITE] == clean[OP_PWRITE] + 1, "%s: %ld pwrites", cases[i].what,
                  r.count[OP_PWRITE]);
    }
    rec_free(&r);
}

/* ---- the rest ---- */

/* The posix path and the recorder write the same bytes (no format change). */
static void test_same_bytes(void)
{
    char a[1024], b[1024];
    uint8_t ha[32], hb[32];
    size_t la = 0, lb = 0;
    rec_io r;

    snprintf(a, sizeof(a), "%s/io_posix.its", work_dir);
    snprintf(b, sizeof(b), "%s/io_rec2.its", work_dir);
    rec_init(&r, NULL);
    its_io io = rec_its_io(&r);
    for (int pass = 0; pass < 2; pass++) {
        its_wshard *w = NULL;
        const char *p = pass ? b : a;
        remove(p);
        CHECK(its_shard_create_io(p, ITS_SEP_NONE, NULL, 65536, pass ? &io : NULL, &w) == 0,
              "create %s", p);
        for (int k = 0; w && k < NB; k++)
            CHECK(its_shard_add(w, enc, blk[k], blen[k], ITS_LEVEL_FAST, 0, NULL, NULL) == 0,
                  "add %d", k);
        CHECK(w && its_shard_seal(w) == 0, "seal %s", p);
    }
    uint8_t *fa = its_test_read(a, &la), *fb = its_test_read(b, &lb);
    CHECK(fa && fb, "read back");
    if (fa && fb) {
        its_sha256(fa, la, ha);
        its_sha256(fb, lb, hb);
        CHECK(la == lb && memcmp(ha, hb, 32) == 0, "posix and recorder shards are byte-identical");
    }
    free(fa);
    free(fb);
    rec_free(&r);
}

/* An io missing a member is refused (ITS_EARG, *out NULL) by all three _io calls. */
static void test_bad_io(void)
{
    char p[1024];
    rec_io r;
    its_wshard *w = (its_wshard *)&r;
    its_shard *s = (its_shard *)&r;

    snprintf(p, sizeof(p), "%s/io_bad.its", work_dir);
    rec_init(&r, NULL);
    its_io io = rec_its_io(&r);
    io.unlink = NULL;
    remove(p);
    CHECK(its_shard_create_io(p, ITS_SEP_NONE, NULL, 65536, &io, &w) == ITS_EARG && !w,
          "create_io refuses a partial io");
    CHECK(its_shard_reopen_io(p, NULL, &io, &w, NULL) == ITS_EARG && !w,
          "reopen_io refuses a partial io");
    CHECK(its_shard_open_io(p, NULL, 0, &io, &s, NULL, 0) == ITS_EARG && !s,
          "open_io refuses a partial io");
    CHECK(r.count[OP_OPEN] == 0 && access(p, F_OK) != 0, "nothing touched");
    rec_free(&r);
}

typedef struct {
    rec_io *r;
    int     id;
    int     bad;
} thread_arg;

static void *thread_run(void *arg_)
{
    thread_arg *a = arg_;
    its_io io = rec_its_io(a->r);
    its_enc *e = its_enc_new(1, 65536);
    its_zstd_ctx *d = its_zstd_ctx_new();
    uint8_t *out = malloc(65536);
    its_wshard *w = NULL;
    its_shard *s = NULL;
    char p[1024];

    snprintf(p, sizeof(p), "%s/io_thread%d.its", work_dir, a->id);
    remove(p);
    a->bad = !e || !d || !out || its_shard_create_io(p, ITS_SEP_NONE, NULL, 65536, &io, &w) != 0;
    for (int k = 0; !a->bad && k < NB; k++)
        a->bad = its_shard_add(w, e, blk[k], blen[k], ITS_LEVEL_FAST, 0, NULL, NULL) != 0;
    a->bad = a->bad || its_shard_seal(w) != 0 || its_shard_open_io(p, NULL, 0, &io, &s, NULL, 0);
    for (uint32_t i = 0; !a->bad && i < NB; i++)
        a->bad = its_shard_decode(s, d, i, out, 65536) != 0 || memcmp(out, blk[i], blen[i]) != 0;
    its_shard_close(s);
    free(out);
    its_zstd_ctx_free(d);
    its_enc_free(e);
    return NULL;
}

static void test_threads(void)
{
    pthread_t t[THREADS];
    thread_arg a[THREADS];
    long zero[OP_N] = {0};
    rec_io r;

    rec_init(&r, NULL);
    for (int i = 0; i < THREADS; i++) {
        a[i] = (thread_arg){&r, i, 0};
        CHECK(pthread_create(&t[i], NULL, thread_run, &a[i]) == 0, "thread %d starts", i);
    }
    for (int i = 0; i < THREADS; i++) {
        pthread_join(t[i], NULL);
        CHECK(!a[i].bad, "thread %d: create, append, seal, open, decode", i);
    }
    const int T = THREADS;   /* per thread: create 2 open, 1 close, 1 pwrite, 2 fsync; NB appends;
                                seal 1 pwrite, 1 fsync, 1 close; open + close */
    want("threads", &r, zero,
         (const int[OP_N]){[OP_OPEN] = 3 * T, [OP_CLOSE] = 3 * T, [OP_PWRITE] = (NB + 2) * T,
                           [OP_FSYNC] = 3 * T, [OP_FSIZE] = T, [OP_MMAP] = T, [OP_MUNMAP] = T});
    rec_free(&r);
}

int main(int argc, char **argv)
{
    red = argc == 3 && strcmp(argv[2], "red") == 0;

    if (argc != 2 && !red) {
        fprintf(stderr, "usage: test_its_io WORK_DIR [red]\n");
        return 2;
    }
    work_dir = argv[1];
    enc = its_enc_new(1, 65536);
    dctx = its_zstd_ctx_new();
    for (int k = 0; k < NB; k++) {
        blen[k] = 3000 + (size_t)k * 997 % 5000;
        blk[k] = malloc(blen[k]);
        if (blk[k])
            its_test_docs(blk[k], blen[k], (uint64_t)k + 1, ITS_SEP_NONE);
        CHECK(blk[k] != NULL, "block %d", k);
    }
    CHECK(enc && dctx, "contexts");
    if (!failures) {   /* red: only the runs whose call counts it must break */
        test_record_and_cuts();
        if (!red) {
            test_faults();
            test_same_bytes();
            test_bad_io();
        }
        test_threads();
    }
    for (int k = 0; k < NB; k++)
        free(blk[k]);
    its_zstd_ctx_free(dctx);
    its_enc_free(enc);
    if (red) {   /* the bypass build must miss calls, and only that */
        int ok = count_failures > 0 && failures == 0;
        printf("test_its_io red: %s (%d count mismatches, %d other failures)\n",
               ok ? "ok" : "FAIL", count_failures, failures);
        return ok ? 0 : 1;
    }
    printf("test_its_io: %s (%d failures; %d cuts, %d reopened)\n", failures ? "FAIL" : "ok",
           failures, cuts, cut_reopens);
    return failures ? 1 : 0;
}

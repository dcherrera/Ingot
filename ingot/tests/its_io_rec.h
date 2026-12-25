/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   its_io_rec.h
 * @brief  A recording its_io backend for tests/test_its_io.c: forwards every call to
 *         its_io_posix(), counts each kind, injects one fault (the nth call of one kind), a short
 *         pwrite or an EINTR, and logs every change to one named file (create, write with its
 *         bytes, truncate, sync, unlink) for crash-cut replay.  One mutex: any thread may use it.
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#ifndef INGOT_ITS_IO_REC_H
#define INGOT_ITS_IO_REC_H

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ingot/ingotts/ingotts.h"

enum { OP_OPEN, OP_CLOSE, OP_PWRITE, OP_FSYNC, OP_FDATASYNC, OP_FTRUNCATE, OP_FSIZE, OP_MMAP,
       OP_MUNMAP, OP_UNLINK, OP_N };

static const char *const rec_op_name[OP_N] = {"open", "close", "pwrite", "fsync", "fdatasync",
                                              "ftruncate", "fsize", "mmap_ro", "munmap", "unlink"};

/* The error a fault returns by default, per kind.  close and munmap fail after the real call
   (the fd or mapping is gone either way, as with close(2)); the others fail without it. */
static const int rec_op_err[OP_N] = {EACCES, EIO, ENOSPC, EIO, EIO, EIO, EIO, ENOMEM, EINVAL, EIO};

enum { EV_CREATE, EV_WRITE, EV_TRUNC, EV_SYNC, EV_UNLINK, EV_MARK };

typedef struct {
    int      kind;
    uint64_t off, len;      /* EV_WRITE: where and how many; EV_TRUNC: off = the new size */
    uint8_t *data;          /* EV_WRITE's bytes */
    uint32_t blocks;        /* EV_SYNC: blocks written so far; EV_MARK: blocks acknowledged */
    int      created;       /* EV_MARK: its_shard_create has returned 0 */
} rec_ev;

#define REC_FDS 1024

typedef struct {
    pthread_mutex_t mu;
    long            count[OP_N];
    int             fail_op;           /* -1: no fault */
    long            fail_nth;          /* fail the fail_nth call of fail_op (1-based) */
    int             fail_err;          /* 0: rec_op_err */
    long            short_nth;         /* this pwrite writes half (0: none) */
    long            eintr_nth;         /* this pwrite returns -EINTR (0: none) */
    long            failed;            /* faults returned */
    char            path[1024];        /* the logged file */
    unsigned char   logged[REC_FDS];   /* fd -> it is path */
    uint32_t        issued;            /* set by the test: blocks written once this call is done */
    rec_ev         *log;
    size_t          n, cap;
    int             oom;               /* the log could not grow */
} rec_io;

static void rec_init(rec_io *r, const char *path)
{
    memset(r, 0, sizeof(*r));
    pthread_mutex_init(&r->mu, NULL);
    r->fail_op = -1;
    if (path)
        snprintf(r->path, sizeof(r->path), "%s", path);
}

static void rec_free(rec_io *r)
{
    for (size_t i = 0; i < r->n; i++)
        free(r->log[i].data);
    free(r->log);
    pthread_mutex_destroy(&r->mu);
}

/* Faults and counters back to none and zero; the log is kept. */
static void rec_reset(rec_io *r)
{
    pthread_mutex_lock(&r->mu);
    memset(r->count, 0, sizeof(r->count));
    r->fail_op = -1;
    r->fail_nth = r->short_nth = r->eintr_nth = r->failed = 0;
    r->fail_err = 0;
    pthread_mutex_unlock(&r->mu);
}

/* Called with mu held. */
static rec_ev *rec_push(rec_io *r, int kind)
{
    if (r->n == r->cap) {
        size_t cap = r->cap ? 2 * r->cap : 64;
        rec_ev *grown = realloc(r->log, cap * sizeof(*grown));
        if (!grown) {
            r->oom = 1;
            return NULL;
        }
        r->log = grown;
        r->cap = cap;
    }
    rec_ev *e = &r->log[r->n++];
    memset(e, 0, sizeof(*e));
    e->kind = kind;
    return e;
}

static void rec_mark(rec_io *r, uint32_t acked, int created)
{
    pthread_mutex_lock(&r->mu);
    rec_ev *e = rec_push(r, EV_MARK);
    if (e) {
        e->blocks = acked;
        e->created = created;
    }
    pthread_mutex_unlock(&r->mu);
}

static int rec_is_logged(const rec_io *r, int fd)
{
    return fd >= 0 && fd < REC_FDS && r->logged[fd];
}

/* Count one call of op; called with mu held.  Returns the fault (-errno) or 0. */
static int rec_enter(rec_io *r, int op)
{
    long k = ++r->count[op];

    if (op != r->fail_op || k != r->fail_nth)
        return 0;
    r->failed++;
    return -(r->fail_err ? r->fail_err : rec_op_err[op]);
}

#define REC_POSIX(fn, ...) (its_io_posix()->fn(its_io_posix()->ctx, __VA_ARGS__))

static int rec_open(void *ctx, const char *path, int flags, int mode)
{
    rec_io *r = ctx;
    int rc = 0;

    pthread_mutex_lock(&r->mu);
    rc = rec_enter(r, OP_OPEN);
    if (!rc) {
        rc = REC_POSIX(open, path, flags, mode);
        if (rc >= 0 && rc < REC_FDS) {
            r->logged[rc] = r->path[0] && strcmp(path, r->path) == 0;
            if (r->logged[rc] && (flags & O_CREAT))
                rec_push(r, EV_CREATE);
        }
    }
    pthread_mutex_unlock(&r->mu);
    return rc;
}

static int rec_close(void *ctx, int fd)
{
    rec_io *r = ctx;
    int rc = 0, f = 0;

    pthread_mutex_lock(&r->mu);
    f = rec_enter(r, OP_CLOSE);
    if (fd >= 0 && fd < REC_FDS)
        r->logged[fd] = 0;
    rc = REC_POSIX(close, fd);
    pthread_mutex_unlock(&r->mu);
    return f ? f : rc;
}

static int64_t rec_pwrite(void *ctx, int fd, const void *buf, size_t len, uint64_t off)
{
    rec_io *r = ctx;
    int64_t n = 0;

    pthread_mutex_lock(&r->mu);
    n = rec_enter(r, OP_PWRITE);
    if (!n && r->count[OP_PWRITE] == r->eintr_nth) {
        n = -EINTR;
    } else if (!n) {
        size_t want = r->count[OP_PWRITE] == r->short_nth && len > 1 ? len / 2 : len;
        n = REC_POSIX(pwrite, fd, buf, want, off);
        rec_ev *e = n > 0 && rec_is_logged(r, fd) ? rec_push(r, EV_WRITE) : NULL;
        if (e) {
            e->off = off;
            e->len = (uint64_t)n;
            e->data = malloc((size_t)n);
            if (e->data)
                memcpy(e->data, buf, (size_t)n);
            else
                r->oom = 1;
        }
    }
    pthread_mutex_unlock(&r->mu);
    return n;
}

static int rec_sync(rec_io *r, int op, int fd)
{
    int rc = 0;

    pthread_mutex_lock(&r->mu);
    rc = rec_enter(r, op);
    if (!rc)
        rc = op == OP_FSYNC ? REC_POSIX(fsync, fd) : REC_POSIX(fdatasync, fd);
    rec_ev *e = !rc && rec_is_logged(r, fd) ? rec_push(r, EV_SYNC) : NULL;
    if (e)
        e->blocks = r->issued;
    pthread_mutex_unlock(&r->mu);
    return rc;
}

static int rec_fsync(void *ctx, int fd)
{
    return rec_sync(ctx, OP_FSYNC, fd);
}

static int rec_fdatasync(void *ctx, int fd)
{
    return rec_sync(ctx, OP_FDATASYNC, fd);
}

static int rec_ftruncate(void *ctx, int fd, uint64_t len)
{
    rec_io *r = ctx;
    int rc = 0;

    pthread_mutex_lock(&r->mu);
    rc = rec_enter(r, OP_FTRUNCATE);
    if (!rc)
        rc = REC_POSIX(ftruncate, fd, len);
    rec_ev *e = !rc && rec_is_logged(r, fd) ? rec_push(r, EV_TRUNC) : NULL;
    if (e)
        e->off = len;
    pthread_mutex_unlock(&r->mu);
    return rc;
}

static int rec_fsize(void *ctx, int fd, uint64_t *size)
{
    rec_io *r = ctx;
    int rc = 0;

    pthread_mutex_lock(&r->mu);
    rc = rec_enter(r, OP_FSIZE);
    if (!rc)
        rc = REC_POSIX(fsize, fd, size);
    pthread_mutex_unlock(&r->mu);
    return rc;
}

static int rec_mmap_ro(void *ctx, int fd, size_t len, const void **out)
{
    rec_io *r = ctx;
    int rc = 0;

    pthread_mutex_lock(&r->mu);
    rc = rec_enter(r, OP_MMAP);
    if (!rc)
        rc = REC_POSIX(mmap_ro, fd, len, out);
    pthread_mutex_unlock(&r->mu);
    return rc;
}

static int rec_munmap(void *ctx, const void *addr, size_t len)
{
    rec_io *r = ctx;
    int rc = 0, f = 0;

    pthread_mutex_lock(&r->mu);
    f = rec_enter(r, OP_MUNMAP);
    rc = REC_POSIX(munmap, addr, len);
    pthread_mutex_unlock(&r->mu);
    return f ? f : rc;
}

static int rec_unlink(void *ctx, const char *path)
{
    rec_io *r = ctx;
    int rc = 0;

    pthread_mutex_lock(&r->mu);
    rc = rec_enter(r, OP_UNLINK);
    if (!rc)
        rc = REC_POSIX(unlink, path);
    if (!rc && r->path[0] && strcmp(path, r->path) == 0)
        rec_push(r, EV_UNLINK);
    pthread_mutex_unlock(&r->mu);
    return rc;
}

static its_io rec_its_io(rec_io *r)
{
    its_io io = {
        .ctx = r,
        .open = rec_open,
        .close = rec_close,
        .pwrite = rec_pwrite,
        .fsync = rec_fsync,
        .fdatasync = rec_fdatasync,
        .ftruncate = rec_ftruncate,
        .fsize = rec_fsize,
        .mmap_ro = rec_mmap_ro,
        .munmap = rec_munmap,
        .unlink = rec_unlink,
    };
    return io;
}

#endif /* INGOT_ITS_IO_REC_H */

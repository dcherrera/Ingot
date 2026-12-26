/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   its_shard_write.c
 * @brief  IngotTS open shards: create (header), append frames at the end only, seal (index +
 *         footer), and reopen after a crash (walk every frame, truncate at the first torn or
 *         failing one).  No byte before the end is ever rewritten.  Every file call goes through
 *         the writer's its_io.
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#include "ingot/ingotts/its_container_internal.h"

#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>

struct its_wshard {
    const its_io   *io;
    int             fd;
    int             broken;      /* a failed write or sync: no more appends */
    const its_dict *dict;
    its_header      h;
    uint64_t        end;         /* file size: where the next frame goes */
    its_entry      *entries;
    uint32_t        n, cap;
    uint64_t        total, docs;
    uint8_t        *scratch;     /* its_shard_add's frame buffer */
    size_t          scratch_cap;
};

static int write_all(const its_io *io, int fd, const void *buf_, size_t len, uint64_t off)
{
    const uint8_t *buf = buf_;

    while (len) {
        int64_t n = ITS_IO(io, pwrite, fd, buf, len, off);
        if (n == -EINTR)
            continue;
        if (n <= 0 || (uint64_t)n > len)
            return ITS_EIO;
        buf += n;
        len -= (size_t)n;
        off += (uint64_t)n;
    }
    return 0;
}

static int sync_full(const its_io *io, int fd)
{
    return ITS_IO(io, fsync, fd) < 0 ? ITS_EIO : 0;
}

static int sync_data(const its_io *io, int fd)
{
    return ITS_IO(io, fdatasync, fd) < 0 ? ITS_EIO : 0;
}

/* fsync the directory holding path, so a new file's name survives a crash. */
static int sync_dir(const its_io *io, const char *path)
{
    const char *slash = strrchr(path, '/');
    char dir[4096];
    int fd = -1, rc = 0;

    if (!slash) {
        dir[0] = '.';
        dir[1] = 0;
    } else {
        size_t n = slash == path ? 1 : (size_t)(slash - path);
        if (n >= sizeof(dir))
            return ITS_EIO;
        memcpy(dir, path, n);
        dir[n] = 0;
    }
    fd = ITS_IO(io, open, dir, O_RDONLY, 0);
    if (fd < 0)
        return ITS_EIO;
#ifdef ITS_IO_RED_BYPASS
    rc = sync_full(its_io_posix(), fd);   /* red build: this one call skips the caller's io */
#else
    rc = sync_full(io, fd);
#endif
    ITS_IO(io, close, fd);
    return rc;
}

static int push_entry(its_wshard *w, const its_entry *e)
{
    if (w->n == w->cap) {
        uint32_t cap = w->cap ? 2 * w->cap : 256;
        its_entry *grown = realloc(w->entries, (size_t)cap * sizeof(*grown));
        if (!grown)
            return ITS_ENOMEM;
        w->entries = grown;
        w->cap = cap;
    }
    w->entries[w->n++] = *e;
    return 0;
}

int its_shard_create_io(const char *path, int sep, const its_dict *dict, uint32_t block_target,
                        const its_io *io, its_wshard **out)
{
    uint8_t hdr[ITS_V2_HEADER_BYTES];
    its_wshard *w = NULL;
    int rc = 0;

    if (!out)
        return ITS_EARG;
    *out = NULL;
    io = its_io_pick(io);
    if (!path || !io || sep < 0 || sep > ITS_SEP_NONE)
        return ITS_EARG;
    w = calloc(1, sizeof(*w));
    if (!w)
        return ITS_ENOMEM;
    w->io = io;
    w->fd = ITS_IO(io, open, path, O_RDWR | O_CREAT | O_EXCL, 0644);
    if (w->fd < 0) {
        free(w);
        return ITS_EIO;
    }
    its_header_init(&w->h, sep, dict, block_target);
    its_header_encode(&w->h, hdr);
    rc = write_all(io, w->fd, hdr, sizeof(hdr), 0);
    rc = rc ? rc : sync_full(io, w->fd);
    rc = rc ? rc : sync_dir(io, path);
    if (rc) {
        ITS_IO(io, close, w->fd);
        ITS_IO(io, unlink, path);   /* ours, and only a partial header */
        free(w);
        return rc;
    }
    w->dict = dict;
    w->end = ITS_V2_HEADER_BYTES;
    *out = w;
    return 0;
}

int its_shard_create(const char *path, int sep, const its_dict *dict, uint32_t block_target,
                     its_wshard **out)
{
    return its_shard_create_io(path, sep, dict, block_target, NULL, out);
}

int its_shard_append(its_wshard *w, const void *frame, size_t csize, uint32_t usize,
                     uint32_t ndocs, int sync, uint64_t *offset)
{
    its_entry e = {0};
    int rc = 0;

    if (!w || !frame || (sync != ITS_SYNC_NONE && sync != ITS_SYNC_DATA))
        return ITS_EARG;
    if (w->broken)
        return ITS_EIO;
    rc = its_frame_check(frame, csize, usize, w->h.dict_kind, w->h.dict_id);
    if (rc)
        return rc;
    if (w->h.sep == ITS_SEP_NONE && ndocs != 0)
        return ITS_ESEP;
    e.offset = w->end;
    e.csize = (uint32_t)csize;
    e.usize = usize;
    e.ndocs = ndocs;
    if ((rc = push_entry(w, &e)) != 0)
        return rc;
    rc = write_all(w->io, w->fd, frame, csize, w->end);
    if (!rc && sync == ITS_SYNC_DATA)
        rc = sync_data(w->io, w->fd);
    if (rc) {
        w->n--;
        w->broken = 1;
        if (ITS_IO(w->io, ftruncate, w->fd, w->end) < 0)
            return ITS_EIO;   /* the torn frame stays; reopen drops it */
        return rc;
    }
    w->end += csize;
    w->total += usize;
    w->docs += ndocs;
    if (offset)
        *offset = e.offset;
    return 0;
}

int its_shard_add(its_wshard *w, its_enc *e, const void *src, size_t len, int level, int sync,
                  uint64_t *offset, uint32_t *csize)
{
    uint32_t ndocs = 0;
    int64_t n = 0;
    int rc = 0;

    if (!w || !e || (!src && len) || len > ITS_BLOCK_MAX)
        return ITS_EARG;
    if (w->h.sep != ITS_SEP_NONE) {
        ndocs = its_count_sep(src, len, w->h.sep);
        if ((rc = its_block_docs_check(src, len, w->h.sep, ndocs)) != 0)
            return rc;
    }
    size_t need = its_enc_bound(len);
    if (need > w->scratch_cap) {
        uint8_t *grown = realloc(w->scratch, need);
        if (!grown)
            return ITS_ENOMEM;
        w->scratch = grown;
        w->scratch_cap = need;
    }
    n = its_enc_block(e, src, len, w->dict, level, w->scratch, w->scratch_cap);
    if (n < 0)
        return (int)n;
    rc = its_shard_append(w, w->scratch, (size_t)n, (uint32_t)len, ndocs, sync, offset);
    if (!rc && csize)
        *csize = (uint32_t)n;
    return rc;
}

int its_shard_sync(its_wshard *w)
{
    if (!w)
        return ITS_EARG;
    return sync_data(w->io, w->fd);
}

static void wshard_free(its_wshard *w)
{
    free(w->entries);
    free(w->scratch);
    free(w);
}

int its_shard_seal(its_wshard *w)
{
    size_t index_len = 0;
    uint8_t *tail = NULL;
    its_footer f = {0};
    int rc = 0;

    if (!w)
        return ITS_EARG;
    index_len = (size_t)w->n * ITS_INDEX_ENTRY;
    tail = malloc(index_len + ITS_V2_FOOTER_BYTES);
    rc = w->broken ? ITS_EIO : tail ? 0 : ITS_ENOMEM;
    if (!rc) {
        for (uint32_t i = 0; i < w->n; i++)
            its_entry_encode(&w->entries[i], tail + (size_t)i * ITS_INDEX_ENTRY);
        f.index_offset = w->end;
        f.total = w->total;
        f.docs = w->docs;
        f.n_blocks = w->n;
        f.dict_kind = w->h.dict_kind;
        f.dict_id = w->h.dict_id;
        memcpy(f.dict_sha256, w->h.dict_sha256, 32);
        f.index_xxh64 = its_xxh64(tail, index_len, 0);
        its_footer_encode(&f, tail + index_len);
        rc = write_all(w->io, w->fd, tail, index_len + ITS_V2_FOOTER_BYTES, w->end);
        rc = rc ? rc : sync_full(w->io, w->fd);
        if (rc && ITS_IO(w->io, ftruncate, w->fd, w->end) < 0)
            rc = ITS_EIO;   /* a partial seal; reopen drops it */
    }
    if (ITS_IO(w->io, close, w->fd) < 0 && !rc)
        rc = ITS_EIO;
    free(tail);
    wshard_free(w);
    return rc;
}

void its_shard_abandon(its_wshard *w)
{
    if (!w)
        return;
    ITS_IO(w->io, close, w->fd);
    wshard_free(w);
}

static int reopen_dict_check(const its_header *h, const its_dict *dict)
{
    if (h->dict_kind == ITS_DICT_NONE)
        return dict ? ITS_EDICT_WRONG : 0;
    if (!dict)
        return ITS_EDICT_MISSING;
    return its_dict_match(dict, h->dict_kind, h->dict_id, h->dict_sha256);
}

/* Check and walk the mapped file; on success w holds the good frames and *len_out the file size. */
static int reopen_scan(its_wshard *w, const its_dict *dict, size_t *len_out)
{
    its_zstd_ctx *dctx = NULL;
    uint8_t *scratch = NULL;
    const void *mapped = NULL;
    const uint8_t *map = NULL;
    uint64_t size = 0;
    int rc = 0;

    if (ITS_IO(w->io, fsize, w->fd, &size) < 0 || (uint64_t)(size_t)size != size)
        return ITS_EIO;
    if (size == 0)
        return ITS_EHEADER;
    *len_out = (size_t)size;
    if (ITS_IO(w->io, mmap_ro, w->fd, *len_out, &mapped) < 0)
        return ITS_EIO;
    map = mapped;
    rc = its_header_parse(map, *len_out, &w->h);
    if (!rc && w->h.major != 2)
        rc = ITS_EVERSION;   /* v1 shards are sealed, never appended */
    if (!rc && its_is_sealed(map, *len_out))
        rc = ITS_ESEALED;
    if (!rc)
        rc = reopen_dict_check(&w->h, dict);
    if (!rc) {
        dctx = its_zstd_ctx_new();
        scratch = malloc(ITS_BLOCK_MAX);
        rc = dctx && scratch ? its_open_walk(map, *len_out, &w->h, dict, dctx, scratch, &w->entries,
                                             &w->n, &w->end)
                             : ITS_ENOMEM;
    }
    ITS_IO(w->io, munmap, mapped, *len_out);
    its_zstd_ctx_free(dctx);
    free(scratch);
    return rc;
}

int its_shard_reopen_io(const char *path, const its_dict *dict, const its_io *io, its_wshard **out,
                        its_recovery *rep)
{
    its_wshard *w = NULL;
    size_t len = 0;
    int rc = 0;

    if (!out)
        return ITS_EARG;
    *out = NULL;
    io = its_io_pick(io);
    if (!path || !io)
        return ITS_EARG;
    w = calloc(1, sizeof(*w));
    if (!w)
        return ITS_ENOMEM;
    w->io = io;
    w->fd = ITS_IO(io, open, path, O_RDWR, 0);
    rc = w->fd < 0 ? ITS_EIO : reopen_scan(w, dict, &len);
    if (!rc && w->end < len)
        rc = ITS_IO(io, ftruncate, w->fd, w->end) < 0 ? ITS_EIO : sync_full(io, w->fd);
    if (rc) {
        if (w->fd >= 0)
            ITS_IO(io, close, w->fd);
        wshard_free(w);
        return rc;
    }
    w->cap = w->n;
    w->dict = dict;
    for (uint32_t i = 0; i < w->n; i++) {
        w->total += w->entries[i].usize;
        w->docs += w->entries[i].ndocs;
    }
    if (rep) {
        rep->blocks = w->n;
        rep->bytes_kept = w->end;
        rep->bytes_dropped = len - w->end;
    }
    *out = w;
    return 0;
}

int its_shard_reopen(const char *path, const its_dict *dict, its_wshard **out, its_recovery *rep)
{
    return its_shard_reopen_io(path, dict, NULL, out, rep);
}

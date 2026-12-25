/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   its_io.c
 * @brief  The default its_io backend: the POSIX file calls, each returning >= 0 or -errno.  The
 *         only IngotTS file that makes them; the shard code goes through its_io.
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#include "ingot/ingotts/its_container_internal.h"

#include <errno.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static int px_open(void *ctx, const char *path, int flags, int mode)
{
    int fd = 0;

    (void)ctx;
    do
        fd = open(path, flags, (mode_t)mode);
    while (fd < 0 && errno == EINTR);
    return fd >= 0 ? fd : -errno;
}

static int px_close(void *ctx, int fd)
{
    (void)ctx;
    return close(fd) == 0 ? 0 : -errno;   /* never retried: the fd is gone either way */
}

static int64_t px_pwrite(void *ctx, int fd, const void *buf, size_t len, uint64_t off)
{
    ssize_t n = 0;

    (void)ctx;
    if (off > (uint64_t)INT64_MAX)
        return -EFBIG;
    n = pwrite(fd, buf, len, (off_t)off);
    return n >= 0 ? (int64_t)n : -errno;
}

static int px_fsync(void *ctx, int fd)
{
    (void)ctx;
    return fsync(fd) == 0 ? 0 : -errno;
}

static int px_fdatasync(void *ctx, int fd)
{
    (void)ctx;
#if defined(__APPLE__)
    return fsync(fd) == 0 ? 0 : -errno;   /* no fdatasync declared on macOS */
#else
    return fdatasync(fd) == 0 ? 0 : -errno;
#endif
}

static int px_ftruncate(void *ctx, int fd, uint64_t len)
{
    (void)ctx;
    if (len > (uint64_t)INT64_MAX)
        return -EFBIG;
    return ftruncate(fd, (off_t)len) == 0 ? 0 : -errno;
}

static int px_fsize(void *ctx, int fd, uint64_t *size)
{
    struct stat st;

    (void)ctx;
    if (fstat(fd, &st) != 0)
        return -errno;
    *size = st.st_size > 0 ? (uint64_t)st.st_size : 0;
    return 0;
}

static int px_mmap_ro(void *ctx, int fd, size_t len, const void **out)
{
    void *map = mmap(NULL, len, PROT_READ, MAP_SHARED, fd, 0);

    (void)ctx;
    if (map == MAP_FAILED)
        return -errno;
    *out = map;
    return 0;
}

static int px_munmap(void *ctx, const void *addr, size_t len)
{
    (void)ctx;
    return munmap((void *)addr, len) == 0 ? 0 : -errno;
}

static int px_unlink(void *ctx, const char *path)
{
    (void)ctx;
    return unlink(path) == 0 ? 0 : -errno;
}

static const its_io posix_io = {
    .open = px_open,
    .close = px_close,
    .pwrite = px_pwrite,
    .fsync = px_fsync,
    .fdatasync = px_fdatasync,
    .ftruncate = px_ftruncate,
    .fsize = px_fsize,
    .mmap_ro = px_mmap_ro,
    .munmap = px_munmap,
    .unlink = px_unlink,
};

const its_io *its_io_posix(void)
{
    return &posix_io;
}

const its_io *its_io_pick(const its_io *io)
{
    if (!io)
        return &posix_io;
    if (!io->open || !io->close || !io->pwrite || !io->fsync || !io->fdatasync ||
        !io->ftruncate || !io->fsize || !io->mmap_ro || !io->munmap || !io->unlink)
        return NULL;
    return io;
}

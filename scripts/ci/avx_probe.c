/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file avx_probe.c
 * @brief CI self-check: executes one AVX2 instruction. Under the CI's no-AVX CPU model
 *        (qemu-x86_64 -cpu Nehalem) it must die with SIGILL; if it exits 0 the model has AVX and a
 *        green test run there proves nothing about the x86-64-v2 board.
 *
 * @status Active (x86-64 only)
 * @issues None
 * @todo None
 */
#include <stdio.h>

int main(void)
{
#if defined(__x86_64__)
    __asm__ volatile("vpxor %%ymm0, %%ymm0, %%ymm0" ::: "xmm0");
    puts("avx_probe: AVX2 instruction executed");
    return 0;
#else
    puts("avx_probe: not x86-64");
    return 2;
#endif
}

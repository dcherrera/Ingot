#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 David (Corey) Herrera
"""Ingot v7 Q8_0 invariants. Pass the shared library to check the codec too."""

import ctypes as C
import random
import sys
from fractions import Fraction
from functools import lru_cache

# Fraction bits and exponent bias.
BF16 = (7, 127)
FP16 = (10, 15)
F32 = (23, 127)
INF16 = 0x7C00


def check(actual, expected, *case):
    if actual != expected:
        raise AssertionError(f"{case}: got {actual}, expected {expected}")


@lru_cache(maxsize=None)
def power(e):
    return Fraction(2) ** e


@lru_cache(maxsize=65536)
def magnitude(bits, fmt):
    n, bias = fmt
    e, m = divmod(bits, 1 << n)
    return (m + ((1 << n) if e else 0)) * power(max(e, 1) - bias - n)


def encode(x, fmt):
    """Nonnegative rational to IEEE bits. round(Fraction) breaks ties to even."""
    if not x:
        return 0
    n, bias = fmt
    e = x.numerator.bit_length() - x.denominator.bit_length()
    if x < power(e):
        e -= 1
    e = max(e, 1 - bias)
    m = round(x / power(e - n))
    # Adding the implicit bit carries into the exponent, also at binade ties.
    return min(((e + bias - 1) << n) + m, (2 * bias + 1) << n)


def f32(x):
    bits = encode(x, F32)
    return None if bits == 0x7F800000 else magnitude(bits, F32)


def scales(lib):
    first = {}
    zero = subnormal = infinite = 0
    for a in range(0x7F80):
        d = encode(f32(magnitude(a, BF16) / 127), FP16)
        first.setdefault(d, a)
        zero += a != 0 and d == 0
        subnormal += 0 < d < 0x400
        infinite += d == INF16
        if lib:
            check(lib.ingot_q8_scale_of_amax(a), d, "scale", hex(a))
    check((zero, subnormal, infinite), (13950, 1407, 13442), "inputs")
    check((len(first), 0x7F80 - len(first)), (4352, 28288), "image, repeats")
    if lib:
        a = C.c_uint16()
        for d in range(65536):
            rc = lib.ingot_q8_amax_of_scale(d, C.byref(a))
            check(rc, 0 if d in first else -1, "reachable", hex(d))
            if not rc:
                check(a.value, first[d], "first amax", hex(d))
    return first


def given_direct(q, b, t):
    if b == t or max(b & 0x7FFF, t & 0x7FFF) >= INF16:
        return q
    den = magnitude(t & 0x7FFF, FP16)
    if not den:
        return 0
    x = q * magnitude(b & 0x7FFF, FP16) / den
    if (b ^ t) & 0x8000:
        x = -x
    rounded = min(127, int(abs(x) + Fraction(1, 2)))
    return -rounded if x < 0 else rounded


def given_shift(q, b, t):
    eb, mb = divmod(b & 0x7FFF, 1024)
    et, mt = divmod(t & 0x7FFF, 1024)
    if b == t or not q or 31 in (eb, et):
        return q
    num = abs(q) * (mb + (1024 if eb else 0))
    den = mt + (1024 if et else 0)
    shift = max(1, eb) - max(1, et)
    if not num or not den:
        return 0
    if shift > 20:
        result = 127
    else:
        num <<= max(0, shift)
        den <<= max(0, -shift)
        result = min(127, (2 * num + den) // (2 * den))
    return -result if (q < 0) != bool((b ^ t) & 0x8000) else result


def predictions(lib):
    edges = (0, 0x8000, 1, 0x8001, 0x03FF, 0x0400, 0x3555, 0x3C00, 0xBC00,
             0x7BFF, 0x7C00, 0xFC00, 0x7E00, 0x4000, 0x0200, 0x7800, 0x7BF0,
             0x0040, 0x0100, 0x2C00, 0x6C00, 0x0C00, 0x3556, 0xFBFF, 0x0401,
             0x07FF, 0x3BFF)

    def compare(q, b, t):
        p = given_direct(q, b, t)
        check(given_shift(q, b, t), p, "shift", q, hex(b), hex(t))
        if lib:
            check(lib.ingot_q8_given_predict(q, b, t), p, "given", q, hex(b), hex(t))

    check(len(set(edges)), 27, "distinct edge scales")
    for b in edges:
        check(given_direct(-128, b, b), -128, "passthrough", hex(b))
        for t in edges:
            for q in range(-128, 128):
                compare(q, b, t)
    rng = random.Random(777001)
    for _ in range(40000):
        compare(rng.randrange(-128, 128), rng.getrandbits(16), rng.getrandbits(16))


def weight(t, s, m):
    e, frac = divmod(s, 8)
    scale = (frac + (8 if e else 0)) * power(max(1, e) - 10)
    value = Fraction((0, 1, 2, 3, 4, 6, 8, 12)[m], 2)
    return encode(f32(value * scale * magnitude(t, F32)), BF16)


def code(a, inverse):
    return int(f32(magnitude(a, BF16) * inverse) + Fraction(1, 2))


def grid(first, lib):
    # One nonzero lane, v[0] = 7. Adjacent S straddle each boundary.
    for t, s, a, scale, fit in (
        (0x4B000001, 34, 0x4AF0, 0x7B8F, 1),
        (0x4B000001, 35, 0x4B04, INF16, 0),  # fit_fail_collapse
        (0x00800000, 74, 0x02F0, None, None),  # rebuild_none
        (0x00800000, 75, 0x0304, 0, 0),
    ):
        check(weight(t, s, 7), a, "weight", s)
        d = f32(magnitude(a, BF16) / 127)
        inverse = f32(1 / d)
        check(inverse is None, scale is None, "reciprocal overflow", s)
        if inverse is not None:
            check(encode(d, FP16), scale, "grid scale", s)
            check(code(a, inverse), 127, "grid code", s)
            # fit_group searches under the inverse of the canonical amax.
            canonical = first[scale]
            if scale == INF16:
                check(canonical, 0x4AFE, "first infinity")
            inv = f32(1 / f32(magnitude(canonical, BF16) / 127)) if scale else 0
            matches = any(code(weight(t, sc, m), inv) == 127
                          for sc in range(1, 127) for m in range(1, 8))
            check(matches, bool(fit), "canonical code available", s)
        if lib:
            check_grid_codec(lib, t, s, a, scale, fit)


class Lut(C.Structure):
    # ingot_q8grid_lut with the binary32 field carried as raw bits.
    _fields_ = [("t", C.c_uint32), ("w", (C.c_uint16 * 8) * 127)]


def check_grid_codec(lib, t, s, a, scale, fit):
    # Feed the exact table to the C rebuild and fit paths.
    lut = Lut(t)
    for sc, row in enumerate(lut.w):
        for m in range(8):
            row[m] = weight(t, sc, m)
    check(lut.w[s][7], a, "lut entry", s)
    groups = (C.c_uint8 * 2)(s, 0)
    values = (C.c_uint8 * 32)(7)
    block = (C.c_uint8 * 34)()
    rc = lib.ingot_q8grid_rebuild(C.byref(lut), groups, values, block)
    check(rc, -1 if scale is None else 0, "rebuild", s)
    if not rc:
        check(bytes(block), scale.to_bytes(2, "little") + bytes([127]) + bytes(31),
              "rebuilt block", s)
        check(lib.ingot_q8grid_fit_block(C.byref(lut), block, groups, values),
              fit, "fit", s)


if __name__ == "__main__":
    codec = C.CDLL(sys.argv[1]) if len(sys.argv) > 1 else None
    if codec:
        codec.ingot_q8_scale_of_amax.restype = C.c_uint16
    grid(scales(codec), codec)
    predictions(codec)
    print("Ingot v7 exact Q8_0 checks passed", "(with codec)" if codec else "(standalone)")

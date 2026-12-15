/* SPDX-License-Identifier: AGPL-3.0-or-later */
/* Copyright (C) 2026 David (Corey) Herrera */
/**
 * @file   fuzz_ingot_grid.c
 * @brief  libFuzzer harness for the mode QUANT_GRID payload decoder (built with ASan + UBSan by
 *         `make -C ingot grid-fuzz`). Input: one byte choosing the entry shape (the 3-D and the
 *         2-D shape of test_ingot_grid's tensors), then a framed payload, decoded by
 *         ingot_tensor_decode_payload into a buffer of the entry's size. Any crash, leak or
 *         sanitizer report is a finding; a refused payload is not.
 *
 *   sh ingot/tests/fuzz_ingot_grid.sh [SECONDS_PER_JOB] [JOBS]
 *
 * @status Active
 * @issues None
 * @todo   None
 */
#include <stdint.h>
#include <stdlib.h>

#include "ingot/codec/ingot_tensor_codec.h"
#include "ingot/core/ingot_ggml.h"

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size);

static const struct {
    int ndim;
    uint64_t shape[3];
} SHAPES[2] = {{3, {4, 64, 512}}, {2, {96, 512, 0}}};

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (size < 2)
        return 0;
    int k = data[0] % 2;
    ingot_entry e = {.name = "t", .dtype = (ingot_dtype)(INGOT_DTYPE_GGML + INGOT_GGML_Q8_0),
                     .mode = INGOT_MODE_QUANT_GRID, .ndim = SHAPES[k].ndim};
    uint64_t n = 1;
    for (int d = 0; d < e.ndim; d++)
        n *= e.shape[d] = SHAPES[k].shape[d];
    e.source_size = n / 32 * 34;
    uint8_t *out = malloc((size_t)e.source_size);
    if (out)
        (void)ingot_tensor_decode_payload(&e, data + 1, size - 1, 1, NULL, NULL, 1, out);
    free(out);
    return 0;
}

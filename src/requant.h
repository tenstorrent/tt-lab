// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "tensor.h"

#include <cstddef>
#include <cstdint>
#include <functional>

constexpr uint32_t weight_format_bf16_linear = 1;
constexpr uint32_t weight_format_bf16_tensix = 2;
// Formats 3 (BFP4 strips) and 4 (output-row shared exponents) are retired. Format 5 transposes each 16x16 tile:
// exponents[k_tile * 16 + row], data[k_tile * 256 + row * 16 + column].
constexpr uint32_t weight_format_bfp8_strip = 5;

constexpr size_t requant_bfp8_strip_columns = 2880;
constexpr size_t requant_bfp8_strip_rows = 16;
constexpr size_t requant_bfp8_strip_exponent_bytes = requant_bfp8_strip_columns;
constexpr size_t requant_bfp8_strip_data_bytes = requant_bfp8_strip_columns * requant_bfp8_strip_rows;
constexpr size_t requant_bfp8_strip_bytes = requant_bfp8_strip_exponent_bytes + requant_bfp8_strip_data_bytes;

// Sixteen rows of an MXFP4 matrix with 2880 columns (90 blocks of 32 elements). Row r's block b has its E8M0 scale at
// scales[r] + b * scale_stride and its 16 code bytes at codes[r] + b * code_stride, byte i holding elements 2i and
// 2i + 1 (Mxfp4Matrix).
struct Mxfp4StripRows {
    const uint8_t *scales[16];
    const uint8_t *codes[16];
    size_t scale_stride = 0;
    size_t code_stride = 0;
};

// Rows row_base..row_base + 15 of one expert's matrix.
Mxfp4StripRows mxfp4_strip_rows(const Mxfp4Matrix &matrix, size_t expert, size_t row_base);

// Packs sixteen MXFP4 rows into one BFP8 strip, exactly: each 16-value section takes its largest value's exponent.
// Throws for a scale outside 1..252.
void pack_mxfp4_bfp8_strip(const Mxfp4StripRows &rows, uint8_t *strip);

// Payload conversion, shared by every weight source. A sink takes the payload's bytes in order; a row source writes
// one row of BF16 values.
using ByteSink = std::function<void(const void *data, size_t size)>;
using Bf16RowSource = std::function<void(size_t row, uint16_t *values)>;
// rows x columns BF16 values, row-major.
void convert_bf16_linear(size_t rows, size_t columns, const Bf16RowSource &source, const ByteSink &sink);
// rows x columns BF16 values as Tensix 16x16 tiles, 16 rows at a time.
void convert_bf16_tensix(size_t rows, size_t columns, const Bf16RowSource &source, const ByteSink &sink);
// One 2880-column MXFP4 matrix of `rows` rows as BFP8 strips; strip_rows(row_base) gives rows row_base..row_base + 15.
void convert_bfp8_strips(size_t rows, const std::function<Mxfp4StripRows(size_t row_base)> &strip_rows,
                         const ByteSink &sink);

uint16_t fp32_to_bf16(float value);

// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "requant.h"

#include "simd.h"
#include "tensor.h"

#include <bit>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr size_t tile_dim = 16;
constexpr size_t bf16_tile_bytes = 512;
constexpr size_t bfp_section = 16;

} // namespace

uint16_t fp32_to_bf16(float value) {
    uint32_t bits = std::bit_cast<uint32_t>(value);
    const uint32_t lsb = (bits >> 16) & 1;
    bits += 0x7FFF + lsb;
    return uint16_t(bits >> 16);
}

Mxfp4StripRows mxfp4_strip_rows(const Mxfp4Matrix &matrix, size_t expert, size_t row_base) {
    Mxfp4StripRows result;
    for (size_t r = 0; r < tile_dim; ++r) {
        result.scales[r] = matrix.row_scales(expert, row_base + r);
        result.codes[r] = matrix.row_codes(expert, row_base + r);
    }
    result.scale_stride = matrix.scale_stride;
    result.code_stride = matrix.code_stride;
    return result;
}

void convert_bf16_linear(size_t rows, size_t columns, const Bf16RowSource &source, const ByteSink &sink) {
    std::vector<uint16_t> row(columns);
    for (size_t r = 0; r < rows; ++r) {
        source(r, row.data());
        sink(row.data(), columns * sizeof(uint16_t));
    }
}

void convert_bf16_tensix(size_t rows, size_t columns, const Bf16RowSource &source, const ByteSink &sink) {
    if ((columns % tile_dim) != 0 || (rows % tile_dim) != 0) {
        throw std::runtime_error("BF16 Tensix rows and columns must be multiples of 16");
    }
    const size_t k_tiles = columns / tile_dim;
    std::vector<uint16_t> rows_bf16(tile_dim * columns);
    std::vector<uint8_t> tiles(k_tiles * bf16_tile_bytes);
    for (size_t row_base = 0; row_base < rows; row_base += tile_dim) {
        for (size_t row = 0; row < tile_dim; ++row) {
            source(row_base + row, rows_bf16.data() + row * columns);
        }
        for (size_t k = 0; k < k_tiles; ++k) {
            uint16_t *tile = (uint16_t *)(tiles.data() + k * bf16_tile_bytes);
            for (size_t i = 0; i < tile_dim; ++i) {
                uint16_t *dst = tile + (i / 2) * 32 + (i & 1) * tile_dim;
                for (size_t row = 0; row < tile_dim; ++row) {
                    dst[row] = rows_bf16[row * columns + k * tile_dim + i];
                }
            }
        }
        sink(tiles.data(), tiles.size());
    }
}

void convert_bfp8_strips(size_t rows, const std::function<Mxfp4StripRows(size_t row_base)> &strip_rows,
                         const ByteSink &sink) {
    std::vector<uint8_t> strip(requant_bfp8_strip_bytes);
    for (size_t row_base = 0; row_base < rows; row_base += tile_dim) {
        pack_mxfp4_bfp8_strip(strip_rows(row_base), strip.data());
        sink(strip.data(), strip.size());
    }
}

// An MXFP4 value is q 2^(E - 128) for its block's E8M0 scale E and q in {0, 1, 2, 3, 4, 6, 8, 12} (twice E2M1, from
// the code's low three bits). In a 16-value section whose largest q has floor(log2) e = (largest code & 7) >> 1, the
// BFP8 exponent E - 1 + e makes every value the integer q << (6 - e), at most 96, times its step: the section is
// exact. One exponent lower, the largest value would need 128 or more. So each section takes that exponent (0 if
// every value is zero), and its values are one 16-byte table lookup per e. E from 1 to 252 keeps the exponent in
// 0..254.
namespace {

constexpr size_t mxfp4_block_columns = 32;
constexpr uint8_t mxfp4_min_scale = 1;
constexpr uint8_t mxfp4_max_scale = 252;

struct Bfp8Mantissas {
    uint8_t bytes[4][16];
};

// bytes[e][code]: the code's sign, then q << (6 - e)
constexpr Bfp8Mantissas make_bfp8_mantissas() {
    constexpr uint8_t doubled[8] = {0, 1, 2, 3, 4, 6, 8, 12};
    Bfp8Mantissas table = {};
    for (size_t e = 0; e < 4; ++e) {
        for (size_t code = 0; code < 16; ++code) {
            const size_t q = doubled[code & 7];
            table.bytes[e][code] = q ? uint8_t((code & 8) << 4 | q << (6 - e)) : 0;
        }
    }
    return table;
}

constexpr Bfp8Mantissas bfp8_mantissas = make_bfp8_mantissas();

} // namespace

void pack_mxfp4_bfp8_strip(const Mxfp4StripRows &rows, uint8_t *strip) {
    uint8_t *exponents = strip;
    uint8_t *data = strip + requant_bfp8_strip_exponent_bytes;

    for (size_t row = 0; row < requant_bfp8_strip_rows; ++row) {
        for (size_t block = 0; block < requant_bfp8_strip_columns / mxfp4_block_columns; ++block) {
            const uint8_t scale = rows.scales[row][block * rows.scale_stride];
            if (scale < mxfp4_min_scale || scale > mxfp4_max_scale) {
                throw std::runtime_error("MXFP4 scale " + std::to_string(scale) + " is outside " +
                                         std::to_string(mxfp4_min_scale) + ".." + std::to_string(mxfp4_max_scale) +
                                         ", the range BFP8 holds exactly");
            }
            // The block's two sections, one code to a byte.
            vec_u8x16 sections[2];
            mxfp4_block_codes(rows.codes[row] + block * rows.code_stride, sections);
            for (size_t half = 0; half < 2; ++half) {
                // e for the section's 16 codes at once: 3 if a code has bits 2 and 1 set (q 8 or 12), else 2 if one
                // has bit 2, 1 if one has bit 1, 0 otherwise; an all-zero section has none of bits 0..2.
                uint64_t words[2];
                std::memcpy(words, &sections[half], sizeof(words));
                constexpr uint64_t byte_ones = 0x0101010101010101ull;
                const uint64_t bits = words[0] | words[1];
                const uint64_t bits21 = (words[0] >> 2 & words[0] >> 1) | (words[1] >> 2 & words[1] >> 1);
                const uint32_t e = (bits21 & byte_ones)      ? 3
                                   : (bits >> 2 & byte_ones) ? 2
                                   : (bits >> 1 & byte_ones) ? 1
                                                             : 0;
                const size_t column = block * mxfp4_block_columns + half * bfp_section;
                exponents[column + row] = (bits & 7 * byte_ones) ? uint8_t(scale - 1 + e) : 0;
                vec_store(data + column * requant_bfp8_strip_rows + row * bfp_section,
                          __builtin_shuffle(vec_load<vec_u8x16>(bfp8_mantissas.bytes[e]), sections[half]));
            }
        }
    }
}

// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "tensor.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace {

size_t checked_product(const std::vector<uint64_t> &shape, size_t first) {
    size_t result = 1;
    for (size_t i = first; i < shape.size(); ++i) {
        if (shape[i] > SIZE_MAX || result > SIZE_MAX / size_t(shape[i])) {
            throw std::runtime_error("tensor is too large");
        }
        result *= size_t(shape[i]);
    }
    return result;
}

constexpr int8_t mxfp4_values[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

constexpr float make_mxfp4_scale(uint8_t exponent) {
    uint32_t bits;
    if (exponent < 2) {
        bits = 0x00200000u << exponent;
    } else {
        bits = uint32_t(exponent - 1) << 23;
    }
    return std::bit_cast<float>(bits);
}

struct Mxfp4ScaleTable {
    float values[256];
};

constexpr Mxfp4ScaleTable make_mxfp4_scale_table() {
    Mxfp4ScaleTable table{};
    for (size_t scale = 0; scale < 256; ++scale) {
        table.values[scale] = make_mxfp4_scale(uint8_t(scale));
    }
    return table;
}

constexpr Mxfp4ScaleTable mxfp4_scale_table = make_mxfp4_scale_table();

constexpr size_t gpt_oss_mxfp4_rows = 2880;
constexpr size_t gpt_oss_mxfp4_columns = 2880;
constexpr size_t gpt_oss_mxfp4_blocks = gpt_oss_mxfp4_columns / 32;

// Sums run in 16 lanes, the order the results depend on, held as two 8-lane vectors that fit AVX2 registers.
[[gnu::always_inline]]
inline vec_f32x8 fma_f32x8(vec_f32x8 a, vec_f32x8 b, vec_f32x8 c) {
    for (size_t i = 0; i < 8; ++i) {
        c[i] = std::fma(a[i], b[i], c[i]);
    }
    return c;
}

// Elements 8 * part .. 8 * part + 7 of a 16-byte vector, as floats.
[[gnu::always_inline]]
inline vec_f32x8 i8_part_to_f32x8(vec_i8x16 values, size_t part) {
    return __builtin_convertvector(vec_load<vec_i8x8>((const int8_t *)&values + part * 8), vec_f32x8);
}

// The sum of 16 lanes, low half then high half, in lane order.
[[gnu::always_inline]]
inline float reduce_f32x8_pair(vec_f32x8 low, vec_f32x8 high) {
    float sum = 0.0f;
    for (size_t i = 0; i < 8; ++i) {
        sum += low[i];
    }
    for (size_t i = 0; i < 8; ++i) {
        sum += high[i];
    }
    return sum;
}

// The sum of 16 lanes as a tree: halves, then quarters, then pairs (lanes i and i + 8, i and i + 4, ...).
[[gnu::always_inline]]
inline float reduce_f32x8_pair_tree(vec_f32x8 low, vec_f32x8 high) {
    const vec_f32x8 eighths = high + low;
    float quarters[4];
    for (size_t i = 0; i < 4; ++i) {
        quarters[i] = eighths[i + 4] + eighths[i];
    }
    return (quarters[0] + quarters[2]) + (quarters[1] + quarters[3]);
}

// The weights of a BF16 row's 32-column block as floats, in four parts of 8 columns.
[[gnu::always_inline]]
inline void weight_block(const std::byte *row, size_t block, vec_f32x8 weights[4]) {
    typedef uint16_t vec_u16x8 __attribute__((vector_size(16)));
    typedef uint32_t vec_u32x8 __attribute__((vector_size(32)));
    for (size_t part = 0; part < 4; ++part) {
        const vec_u16x8 bits = vec_load<vec_u16x8>(row + block * 64 + part * 16);
        weights[part] = (vec_f32x8)(__builtin_convertvector(bits, vec_u32x8) << 16);
    }
}

// acc[0..1] is elements 0..15 of the block's first half, acc[2..3] the second half, each as in a 16-lane sum.
[[gnu::always_inline]]
inline void vector_fma_block(const std::byte *row, size_t block, const float *input, vec_f32x8 acc[4]) {
    vec_f32x8 weights[4];
    weight_block(row, block, weights);
    for (size_t part = 0; part < 4; ++part) {
        acc[part] += weights[part] * vec_load<vec_f32x8>(input + part * 8);
    }
}

// Lanes are columns 0..15 of the block, then 16..31: acc += value(low) * (x0 * scale), the same for high.
[[gnu::always_inline]]
inline void mxfp4_vector_fma_block(uint8_t scale_bits, const uint8_t *codes, const float *input, vec_f32x8 acc[2]) {
    const vec_i8x16 lut = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    vec_u8x16 sections[2];
    mxfp4_block_codes(codes, sections);
    const vec_i8x16 low = __builtin_shuffle(lut, vec_i8x16(sections[0]));
    const vec_i8x16 high = __builtin_shuffle(lut, vec_i8x16(sections[1]));
    const float scale = mxfp4_scale_table.values[scale_bits];
    for (size_t part = 0; part < 2; ++part) {
        const vec_f32x8 x0 = vec_load<vec_f32x8>(input + part * 8) * scale;
        const vec_f32x8 x1 = vec_load<vec_f32x8>(input + 16 + part * 8) * scale;
        acc[part] = fma_f32x8(i8_part_to_f32x8(low, part), x0, acc[part]);
        acc[part] = fma_f32x8(i8_part_to_f32x8(high, part), x1, acc[part]);
    }
}

} // namespace

size_t tensor_row_bytes(const CpuTensor &tensor) {
    if (tensor.shape.empty() || tensor.shape[0] > SIZE_MAX) {
        throw std::runtime_error("invalid tensor shape");
    }
    const size_t n = size_t(tensor.shape[0]);
    switch (tensor.type) {
        case tensor_f32:
            return n * 4;
        case tensor_bf16:
            return n * 2;
        default:
            throw std::runtime_error("unsupported tensor type " + std::to_string(tensor.type));
    }
}

size_t tensor_bytes(const CpuTensor &tensor) {
    return tensor_row_bytes(tensor) * checked_product(tensor.shape, 1);
}

float fp16_to_fp32(uint16_t half) {
    return float(std::bit_cast<_Float16>(half));
}

float mxfp4_scale(uint8_t exponent) {
    return mxfp4_scale_table.values[exponent];
}

void load_token_embedding(const CpuTensor &tensor, size_t row, float *output) {
    const size_t n = size_t(tensor.shape[0]);
    const std::byte *data = tensor.data + row * tensor_row_bytes(tensor);
    for (size_t block = 0; block < n / 32; ++block) {
        vec_f32x8 weights[4];
        weight_block(data, block, weights);
        std::memcpy(output + block * 32, weights, sizeof(weights));
    }
}

void matvec_add_f32(const CpuTensor &matrix, const CpuTensor &bias, const float *input, float *output) {
    const size_t columns = size_t(matrix.shape[0]);
    const size_t rows = size_t(matrix.shape[1]);

    const float *weights = (const float *)matrix.data;
    const float *bias_values = (const float *)bias.data;
    for (size_t row = 0; row < rows; ++row) {
        float sum = bias_values[row];
        for (size_t column = 0; column < columns; ++column) {
            sum += weights[row * columns + column] * input[column];
        }
        output[row] = sum;
    }
}

namespace {

void matvec_bf16(const CpuTensor &matrix, const float *bias, const float *input, float *output) {
    const size_t columns = size_t(matrix.shape[0]);
    const size_t rows = size_t(matrix.shape[1]);
    const size_t row_bytes = tensor_row_bytes(matrix);

    for (size_t row = 0; row < rows; ++row) {
        const std::byte *data = matrix.data + row * row_bytes;
        vec_f32x8 acc[4] = {};
        for (size_t block = 0; block < columns / 32; ++block) {
            vector_fma_block(data, block, input + block * 32, acc);
        }
        const float sum = reduce_f32x8_pair(acc[0] + acc[2], acc[1] + acc[3]);
        output[row] = bias ? bias[row] + sum : sum;
    }
}

void matvec_any(const CpuTensor &matrix, const float *bias, const float *input, float *output) {
    if (matrix.type == tensor_bf16) {
        matvec_bf16(matrix, bias, input, output);
    } else {
        throw std::runtime_error("matvec of an unsupported tensor type");
    }
}

} // namespace

void matvec(const CpuTensor &matrix, const float *input, float *output) {
    matvec_any(matrix, nullptr, input, output);
}

void matvec_add(const CpuTensor &matrix, const CpuTensor &bias, const float *input, float *output) {
    matvec_any(matrix, (const float *)bias.data, input, output);
}

void matvec_add_mxfp4_2880(const Mxfp4Matrix &matrix, const CpuTensor &bias, const float *input, float *output,
                           size_t expert) {
    const float *bias_values = (const float *)bias.data + expert * gpt_oss_mxfp4_rows;

    for (size_t row = 0; row < gpt_oss_mxfp4_rows; ++row) {
        const uint8_t *scales = matrix.row_scales(expert, row);
        const uint8_t *codes = matrix.row_codes(expert, row);
        vec_f32x8 acc[2] = {};
        for (size_t block = 0; block < gpt_oss_mxfp4_blocks; ++block) {
            mxfp4_vector_fma_block(scales[block * matrix.scale_stride], codes + block * matrix.code_stride,
                                   input + block * 32, acc);
        }
        output[row] = bias_values[row] + reduce_f32x8_pair_tree(acc[0], acc[1]);
    }
}

void transpose_selected(const float *input, const size_t *tokens, size_t selected_count, float *transposed_input) {
    for (size_t s = 0; s < selected_count; ++s) {
        const size_t token = tokens[s];
        for (size_t column = 0; column < gpt_oss_mxfp4_columns; ++column) {
            transposed_input[column * selected_count + s] = input[token * gpt_oss_mxfp4_columns + column];
        }
    }
}

// Sixteen selected tokens of four rows in registers. A partial last group computes junk in its extra lanes from the
// next column's inputs and writes only its own tokens; near the end of the input it reads only its own tokens.
template<bool full>
[[gnu::always_inline]]
inline void mxfp4_matmul_group(const Mxfp4Matrix &matrix, size_t expert, size_t row, const float *bias_values,
                               const float *transposed_input, size_t selected_count, size_t s, float *workspace) {
    const size_t count = full ? 16 : selected_count - s;
    vec_f32x8 acc[4][2];
    for (size_t r = 0; r < 4; ++r) {
        acc[r][0] = acc[r][1] = vec_f32x8{} + bias_values[r];
    }
    for (size_t block = 0; block < gpt_oss_mxfp4_blocks; ++block) {
        float scales[4];
        vec_u8x16 codes[4][2];
        for (size_t r = 0; r < 4; ++r) {
            scales[r] = mxfp4_scale_table.values[matrix.row_scales(expert, row + r)[block * matrix.scale_stride]];
            mxfp4_block_codes(matrix.row_codes(expert, row + r) + block * matrix.code_stride, codes[r]);
        }
        for (size_t i = 0; i < 16; ++i) {
            vec_f32x8 x[2][2] = {};
#pragma GCC unroll 2
            for (size_t half = 0; half < 2; ++half) {
                const float *input = transposed_input + (block * 32 + half * 16 + i) * selected_count + s;
                if (full || input + 16 <= transposed_input + gpt_oss_mxfp4_columns * selected_count) {
                    std::memcpy(x[half], input, sizeof(x[half]));
                } else {
                    for (size_t t = 0; t < count; ++t) {
                        x[half][t / 8][t % 8] = input[t];
                    }
                }
            }
#pragma GCC unroll 4
            for (size_t r = 0; r < 4; ++r) {
                const vec_f32x8 weight0 = vec_f32x8{} + scales[r] * float(mxfp4_values[codes[r][0][i]]);
                const vec_f32x8 weight1 = vec_f32x8{} + scales[r] * float(mxfp4_values[codes[r][1][i]]);
#pragma GCC unroll 2
                for (size_t part = 0; part < 2; ++part) {
                    acc[r][part] = fma_f32x8(weight0, x[0][part], acc[r][part]);
                    acc[r][part] = fma_f32x8(weight1, x[1][part], acc[r][part]);
                }
            }
        }
    }
    for (size_t r = 0; r < 4; ++r) {
        for (size_t t = 0; t < count; ++t) {
            workspace[selected_count * r + s + t] = acc[r][t / 8][t % 8];
        }
    }
}

void matmul_add_mxfp4_selected_transposed(const Mxfp4Matrix &matrix, const CpuTensor &bias,
                                          const float *transposed_input, const size_t *tokens, size_t selected_count,
                                          float *output, float *workspace, size_t expert) {
    const float *bias_values = (const float *)bias.data + expert * gpt_oss_mxfp4_rows;
    for (size_t row = 0; row < gpt_oss_mxfp4_rows; row += 4) {
        size_t s = 0;
        for (; s + 16 <= selected_count; s += 16) {
            mxfp4_matmul_group<true>(matrix, expert, row, bias_values + row, transposed_input, selected_count, s,
                                     workspace);
        }
        if (s < selected_count) {
            mxfp4_matmul_group<false>(matrix, expert, row, bias_values + row, transposed_input, selected_count, s,
                                      workspace);
        }

        for (size_t t = 0; t < selected_count; ++t) {
            for (size_t r = 0; r < 4; ++r) {
                output[tokens[t] * gpt_oss_mxfp4_rows + row + r] = workspace[selected_count * r + t];
            }
        }
    }
}

void matmul_add_f32(const CpuTensor &matrix, const CpuTensor &bias, const float *input, size_t token_count,
                    float *output, float *workspace, float *transposed_input) {
    const size_t columns = size_t(matrix.shape[0]);
    const size_t rows = size_t(matrix.shape[1]);
    const float *bias_values = (const float *)bias.data;

    for (size_t token = 0; token < token_count; ++token) {
        for (size_t column = 0; column < columns; ++column) {
            transposed_input[column * token_count + token] = input[token * columns + column];
        }
    }

    const float *weights = (const float *)matrix.data;
    for (size_t row = 0; row < rows; ++row) {
        const float bias_value = bias_values[row];
        for (size_t token = 0; token < token_count; ++token) {
            workspace[token] = bias_value;
        }
        for (size_t column = 0; column < columns; ++column) {
            const float weight = weights[row * columns + column];
            const float *column_input = transposed_input + column * token_count;
            for (size_t token = 0; token < token_count; ++token) {
                workspace[token] += weight * column_input[token];
            }
        }
        for (size_t token = 0; token < token_count; ++token) {
            output[token * rows + row] = workspace[token];
        }
    }
}

namespace {

void matmul_add_bf16(const CpuTensor &matrix, const float *bias_values, size_t token_count, float *output,
                     float *workspace, const float *transposed_input) {
    const size_t columns = size_t(matrix.shape[0]);
    const size_t rows = size_t(matrix.shape[1]);
    const size_t row_bytes = tensor_row_bytes(matrix);

    for (size_t row = 0; row < rows; ++row) {
        const std::byte *data = matrix.data + row * row_bytes;
        const float bias_value = bias_values[row];
        for (size_t token = 0; token < token_count; ++token) {
            workspace[token] = bias_value;
        }
        for (size_t block = 0; block < columns / 32; ++block) {
            float weights[32];
            vec_f32x8 parts[4];
            weight_block(data, block, parts);
            std::memcpy(weights, parts, sizeof(weights));
            for (size_t i = 0; i < 32; ++i) {
                const float weight = weights[i];
                const float *column_input = transposed_input + (block * 32 + i) * token_count;
                for (size_t token = 0; token < token_count; ++token) {
                    workspace[token] += weight * column_input[token];
                }
            }
        }
        for (size_t token = 0; token < token_count; ++token) {
            output[token * rows + row] = workspace[token];
        }
    }
}

} // namespace

void matmul_add(const CpuTensor &matrix, const CpuTensor &bias, const float *input, size_t token_count, float *output,
                float *workspace, float *transposed_input) {
    const size_t columns = size_t(matrix.shape[0]);
    for (size_t token = 0; token < token_count; ++token) {
        for (size_t column = 0; column < columns; ++column) {
            transposed_input[column * token_count + token] = input[token * columns + column];
        }
    }
    if (matrix.type == tensor_bf16) {
        matmul_add_bf16(matrix, (const float *)bias.data, token_count, output, workspace, transposed_input);
    } else {
        throw std::runtime_error("matmul of an unsupported tensor type");
    }
}

void rms_norm(const float *input, const CpuTensor &weights, float epsilon, float *output) {
    const size_t n = size_t(weights.shape[0]);
    float sum = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        sum += input[i] * input[i];
    }
    const float scale = 1.0f / std::sqrt(sum / float(n) + epsilon);
    const float *weight = (const float *)weights.data;
    for (size_t i = 0; i < n; ++i) {
        output[i] = input[i] * scale * weight[i];
    }
}

size_t first_argmax(const float *values, size_t count) {
    // The first index of the largest value, as a scan that replaces its best only on a strictly greater value: a
    // NaN becomes the best only at index 0 (and then stays), and equal values, -0 and +0 included, keep the first.
    float maximum = values[0];
    if (maximum != maximum) {
        return 0;
    }
    // Lane maxima seeded with values[0], each step a > b ? a : b (a NaN is never taken, an equal value never
    // replaces), are the scan's best values; the answer is then the first index equal to the largest.
    vec_f32x8 lanes[2] = {vec_f32x8{} + maximum, vec_f32x8{} + maximum};
    size_t i = 0;
    for (; i + 16 <= count; i += 16) {
        for (size_t part = 0; part < 2; ++part) {
            const vec_f32x8 value = vec_load<vec_f32x8>(values + i + part * 8);
            lanes[part] = vmax(value, lanes[part]);
        }
    }
    for (const vec_f32x8 &part : lanes) {
        for (size_t lane = 0; lane < 8; ++lane) {
            maximum = part[lane] > maximum ? part[lane] : maximum;
        }
    }
    for (; i < count; ++i) {
        maximum = values[i] > maximum ? values[i] : maximum;
    }
    for (i = 0; i + 8 <= count; i += 8) {
        if (vec_any(vec_load<vec_f32x8>(values + i) == maximum)) {
            break;
        }
    }
    // maximum is one of the values.
    while (values[i] != maximum) {
        ++i;
    }
    return i;
}

// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "simd.h"

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

constexpr uint32_t tensor_f32 = 0;
constexpr uint32_t tensor_bf16 = 30;

// A tensor as the CPU model reads it, in place in the checkpoint or widened to F32 (HfWeights).
struct CpuTensor {
    std::string_view name;
    std::vector<uint64_t> shape; // The contiguous dimension is first.
    uint32_t type = 0;
    const std::byte *data = nullptr;
};

// The matrices used by gpt-oss are stored row by row. shape[0] is the number of inputs and shape[1] is the number of
// outputs. A third dimension, when present, selects an expert.
size_t tensor_row_bytes(const CpuTensor &tensor);
size_t tensor_bytes(const CpuTensor &tensor);

float fp16_to_fp32(uint16_t half);
float mxfp4_scale(uint8_t exponent);

// A stack of 2880 x 2880 MXFP4 expert matrices where they are stored. Row r of expert e is stored row
// e * expert_rows + r * row_step + row_offset; block b of stored row s has its E8M0 scale at
// scales[s * scale_row_bytes + b * scale_stride] and its 16 code bytes at codes[s * code_row_bytes + b * code_stride],
// byte i holding elements 2i (low nibble) and 2i + 1 (high), as Hugging Face's checkpoints store them.
struct Mxfp4Matrix {
    const uint8_t *scales = nullptr;
    const uint8_t *codes = nullptr;
    size_t scale_row_bytes = 0;
    size_t code_row_bytes = 0;
    size_t scale_stride = 0;
    size_t code_stride = 0;
    size_t expert_rows = 2880;
    size_t row_step = 1;
    size_t row_offset = 0;

    const uint8_t *row_scales(size_t expert, size_t row) const {
        return scales + (expert * expert_rows + row * row_step + row_offset) * scale_row_bytes;
    }
    const uint8_t *row_codes(size_t expert, size_t row) const {
        return codes + (expert * expert_rows + row * row_step + row_offset) * code_row_bytes;
    }
};

// A block's 32 codes, one to a byte, in element order: sections[0] holds elements 0..15 and sections[1] 16..31.
inline void mxfp4_block_codes(const uint8_t *codes, vec_u8x16 sections[2]) {
    const vec_u8x16 source = vec_load<vec_u8x16>(codes);
    const vec_u8x16 low = source & 15;
    const vec_u8x16 high = source >> 4;
    sections[0] = __builtin_shufflevector(low, high, 0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
    sections[1] = __builtin_shufflevector(low, high, 8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
}

// The matrix kernels take BF16 matrices; the router's are F32.
void load_token_embedding(const CpuTensor &tensor, size_t row, float *output);
void matvec_add_f32(const CpuTensor &matrix, const CpuTensor &bias, const float *input, float *output);
void matvec(const CpuTensor &matrix, const float *input, float *output);
void matvec_add(const CpuTensor &matrix, const CpuTensor &bias, const float *input, float *output);
void matvec_add_mxfp4_2880(const Mxfp4Matrix &matrix, const CpuTensor &bias, const float *input, float *output,
                           size_t expert);
void matmul_add_f32(const CpuTensor &matrix, const CpuTensor &bias, const float *input, size_t token_count,
                    float *output, float *workspace, float *transposed_input);
void matmul_add(const CpuTensor &matrix, const CpuTensor &bias, const float *input, size_t token_count, float *output,
                float *workspace, float *transposed_input);
// Columns of 2880 inputs.
void transpose_selected(const float *input, const size_t *tokens, size_t selected_count, float *transposed_input);
void matmul_add_mxfp4_selected_transposed(const Mxfp4Matrix &matrix, const CpuTensor &bias,
                                          const float *transposed_input, const size_t *tokens, size_t selected_count,
                                          float *output, float *workspace, size_t expert);
void rms_norm(const float *input, const CpuTensor &weights, float epsilon, float *output);
// The first index of the largest of count >= 1 values, as a scan keeping the first strictly greater one.
size_t first_argmax(const float *values, size_t count);

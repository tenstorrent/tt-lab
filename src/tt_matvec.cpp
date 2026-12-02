// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "tt_matvec.h"
#include "constants.h"
#include "simd.h"

#include <bit>
#include <cstring>

namespace {

// Each lane is one output row, as many rows at a time as vec_u32 has lanes.
constexpr uint32_t lanes = sizeof(vec_u32) / sizeof(uint32_t);

vec_u32 align_man(vec_u32 man, vec_u32 sign, vec_i32 exp_value, vec_i32 exp) {
    const vec_u32 active = vec_u32(exp_value < exp);
    const vec_u32 diff = vec_u32(exp - exp_value);
    const vec_u32 small = vec_u32(diff < 31);
    const vec_u32 shift_m1 = active & small ? diff - 1 : 0;
    const vec_u32 shifted = (man + ((vec_u32{} + 1) << shift_m1) - sign) >> diff;
    return active ? (small ? shifted : 0) : man;
}

vec_u32 normalize_encode_fp32_acc(vec_u32 sign_sop0, vec_i32 exp_sop0, vec_u32 man_sop0, vec_u32 sign_sop1,
                                  vec_i32 exp_sop1, vec_u32 man_sop1, vec_u32 dst_value) {
    vec_u32 sign_dst = dst_value >> 31;
    vec_i32 exp_dst = vec_i32((dst_value >> 23) & 255);
    vec_u32 man_dst = (dst_value & 0x7FFFFF) | 0x800000;
    man_dst = (exp_dst != 0) ? man_dst : 0;

    vec_i32 exp = vmax(vmax(exp_sop0, exp_sop1), exp_dst);
    const vec_u32 exp_positive = vec_u32(exp > 0);
    man_sop0 = align_man(man_sop0, sign_sop0, exp_sop0, exp);
    man_sop1 = align_man(man_sop1, sign_sop1, exp_sop1, exp);
    man_dst = align_man(man_dst, vec_u32{}, exp_dst, exp);

    vec_u32 sign = sign_dst;
    vec_i32 man = vec_i32(man_dst);
    man += (sign_sop0 == sign) ? vec_i32(man_sop0) : -vec_i32(man_sop0);
    man += (sign_sop1 == sign) ? vec_i32(man_sop1) : -vec_i32(man_sop1);
    const vec_u32 negative = vec_u32(man < 0);
    man = negative ? -man : man;
    sign = negative ? sign ^ 1 : sign;

    const vec_u32 nonzero = vec_u32(man != 0) & exp_positive;
    vec_u32 man_u = vec_u32(man);
    vec_i32 shift = vec_i32(vclz<32>(man_u)) - 8;
    exp -= shift;
    const vec_u32 right_mask = vec_u32(shift < 0);
    const vec_u32 right_shift = vec_u32(-shift);
    const vec_u32 right_shift_m1 = right_mask ? right_shift - 1 : 0;
    const vec_u32 right_value = (man_u + ((vec_u32{} + 1) << right_shift_m1)) >> right_shift;
    const vec_u32 left_value = man_u << vec_u32(shift);
    man_u = right_mask ? right_value : left_value;
    exp += vec_i32(vec_u32((man_u & 0x1000000u) != 0) & 1);
    man_u &= 0x7FFFFFu;

    const vec_u32 valid = nonzero & vec_u32(exp > 0);
    const vec_u32 inf = vec_u32(exp >= 255);
    const vec_u32 finite = (sign << 31) | (vec_u32(exp) << 23) | man_u;
    const vec_u32 inf_value = (sign << 31) | (255u << 23);
    return valid ? (inf ? inf_value : finite) : 0;
}

vec_u32 load_dst_values(const uint32_t *dst_internal) {
    vec_u32 values = {};
    for (uint32_t i = 0; i < lanes; ++i) {
        values[i] = dst_decode_fp32_proxy(dst_internal[i]);
    }
    return values;
}

void store_dst_values(uint32_t *dst_internal, vec_u32 result) {
    for (uint32_t i = 0; i < lanes; ++i) {
        dst_internal[i] = dst_encode_fp32_proxy(result[i]);
    }
}

vec_u32 bfp8_tile_k_to_srca(const uint8_t *strip, uint32_t k_column, uint32_t row) {
    // Each packed row shares one exponent across K. The tile's data is transposed, so column K is contiguous.
    const vec_u8_quarter column_bytes =
        vec_load<vec_u8_quarter>(strip + TT_MVMUL_BFP8_TILE_EXP_BYTES + k_column * 16 + row);
    const vec_u32 packed = __builtin_convertvector(column_bytes, vec_u32);
    const vec_u32 shared_exp = __builtin_convertvector(vec_load<vec_u8_quarter>(strip + row), vec_u32);
    const vec_u32 sign = packed >> 7;
    const vec_u32 magnitude = (packed << 1) & 255u;
    // The leading zeros of the 8-bit magnitude, from its float exponent (exact); zero counts as one, and is not used.
    const vec_u32 lz = 134 - (vec_u32(__builtin_convertvector(vec_i32(magnitude | 1), vec_f32)) >> 23);
    const vec_u32 exponent = (shared_exp - lz) & 255u;
    const vec_u32 bf16 = (sign << 15) | (exponent << 7) | ((magnitude << lz) & 0x7Eu);

    // Packed negative zero unpacks as negative infinity, not signed zero.
    return ((magnitude != 0) ? bf16 : sign * 0xFF80u) << 3;
}

vec_u32 bf16_tile_k_to_srca(const uint8_t *tile_bytes, uint32_t k_column, uint32_t row) {
    const uint16_t *tile = (const uint16_t *)tile_bytes;
    const uint16_t *source = tile + (k_column / 2) * 32 + (k_column & 1) * 16 + row;
    return __builtin_convertvector(vec_load<vec_u16_half>(source), vec_u32) << 3;
}

struct MvmulSop {
    vec_u32 sign;
    vec_i32 exp;
    vec_u32 man;
};

template<uint32_t phase, uint32_t srca_format>
MvmulSop mvmul_sop_tile(const uint8_t *tile, const uint32_t *b_values, uint32_t k_base, uint32_t row) {
    static_assert(phase < 2);
    static_assert(srca_format == 5 || srca_format == 6);
    vec_u32 signs[8];
    vec_i32 exps[8];
    vec_u32 mans[8];
    constexpr uint32_t zero_threshold = 0x400u;
    constexpr uint32_t low_mask = 0x3FFFFu;
    constexpr uint32_t exp_mask = 255u;
    constexpr uint32_t man_mask = 0x3FFu;
    constexpr uint32_t hidden_bit = 0x400u;
    constexpr int32_t exp_prod_adj = -127 - (phase ? 5 : 0);

    for (uint32_t i = 0; i < 8; ++i) {
        const uint32_t k_column = k_base + i;
        vec_u32 a;
        if constexpr (srca_format == 6) {
            a = bfp8_tile_k_to_srca(tile, k_column, row);
        } else {
            a = bf16_tile_k_to_srca(tile, k_column, row);
        }
        const vec_u32 b = vec_u32{} + b_values[k_column];
        const vec_u32 zero = vec_u32((a & low_mask) < zero_threshold) | vec_u32((b & low_mask) < zero_threshold);
        const vec_u32 exp_a = (a >> 10) & exp_mask;
        const vec_u32 exp_b = (b >> 10) & exp_mask;
        vec_u32 man_a = (a & man_mask) | hidden_bit;
        vec_u32 man_b = (b & man_mask) | hidden_bit;
        if constexpr (phase & 1) {
            man_a = (man_a >> 1) & 31u;
        } else {
            man_a >>= 6;
        }
        man_b >>= 4;
        signs[i] = ((a >> 18) ^ (b >> 18)) & ~zero;
        exps[i] = vec_i32(~zero) & (vec_i32(exp_a + exp_b) + exp_prod_adj);
        mans[i] = ~zero & (man_a * man_b);
    }

    vec_i32 exp_sop = exps[0];
    for (uint32_t i = 1; i < 8; ++i) {
        exp_sop = vmax(exp_sop, exps[i]);
    }

    vec_i32 man_sop = {};
    const vec_u32 positive = vec_u32(exp_sop > 0);
    for (uint32_t i = 0; i < 8; ++i) {
        vec_u32 exp_diff = vec_u32(exp_sop - exps[i]);
        exp_diff = vmin(exp_diff, vec_u32{} + 30);
        const vec_u32 man_u = mans[i];
        vec_u32 man = ((man_u << 1) + ((vec_u32{} + 1) << exp_diff)) >> (exp_diff + 1u);
        const vec_i32 signed_man = (signs[i] != 0) ? -vec_i32(man) : vec_i32(man);
        man_sop += signed_man & vec_i32(positive);
    }

    const vec_u32 negative = vec_u32(man_sop < 0);
    MvmulSop sop = {};
    sop.sign = negative & 1u;
    sop.man = vec_u32((negative ? -man_sop : man_sop) << 13);
    sop.exp = exp_sop & vec_i32(positive);
    return sop;
}

template<uint32_t phase, uint32_t srca_format>
[[gnu::always_inline]]
inline void mvmul_tile_add(const uint8_t *tile, const uint32_t *b_values, uint32_t *dst_internal) {
    for (uint32_t row = 0; row < TT_MVMUL_TILE_DIM; row += lanes) {
        const MvmulSop sop0 = mvmul_sop_tile<phase, srca_format>(tile, b_values, 0, row);
        const MvmulSop sop1 = mvmul_sop_tile<phase, srca_format>(tile, b_values, 8, row);
        const vec_u32 dst_value = load_dst_values(dst_internal + row);
        const vec_u32 result =
            normalize_encode_fp32_acc(sop0.sign, sop0.exp, sop0.man, sop1.sign, sop1.exp, sop1.man, dst_value);
        store_dst_values(dst_internal + row, result);
    }
}

// One sum of eight products in one fidelity phase, a lane group at once: SrcA a[k_base + i][row + lane] (Src data)
// against SrcB b[k_base + i]. SrcA takes its high 5-bit slice, or in odd phases the next 5 bits; SrcB its high 7-bit
// slice, or in phases 2 and 3 its low 4 bits.
template<uint32_t phase>
MvmulSop mvmul_sop_rows(const uint32_t (*a)[16], const uint32_t *b, uint32_t k_base, uint32_t row) {
    static_assert(phase < 4);
    vec_u32 signs[8];
    vec_i32 exps[8];
    vec_u32 mans[8];
    constexpr uint32_t zero_threshold = 0x400u;
    constexpr uint32_t low_mask = 0x3FFFFu;
    constexpr uint32_t exp_mask = 255u;
    constexpr uint32_t man_mask = 0x3FFu;
    constexpr uint32_t hidden_bit = 0x400u;
    constexpr int32_t exp_prod_adj = -127 - ((phase & 1) ? 5 : 0) - ((phase & 2) ? 7 : 0);

    for (uint32_t i = 0; i < 8; ++i) {
        const vec_u32 av = vec_load<vec_u32>(&a[k_base + i][row]);
        const vec_u32 bv = vec_u32{} + b[k_base + i];
        const vec_u32 zero = vec_u32((av & low_mask) < zero_threshold) | vec_u32((bv & low_mask) < zero_threshold);
        const vec_u32 exp_a = (av >> 10) & exp_mask;
        const vec_u32 exp_b = (bv >> 10) & exp_mask;
        vec_u32 man_a = (av & man_mask) | hidden_bit;
        vec_u32 man_b = (bv & man_mask) | hidden_bit;
        if constexpr (phase & 1) {
            man_a = (man_a >> 1) & 31u;
        } else {
            man_a >>= 6;
        }
        if constexpr (phase & 2) {
            man_b = (man_b & 15u) << 3;
        } else {
            man_b >>= 4;
        }
        signs[i] = ((av >> 18) ^ (bv >> 18)) & ~zero & 1u;
        exps[i] = vec_i32(~zero) & (vec_i32(exp_a + exp_b) + exp_prod_adj);
        mans[i] = ~zero & (man_a * man_b);
    }

    vec_i32 exp_sop = exps[0];
    for (uint32_t i = 1; i < 8; ++i) {
        exp_sop = vmax(exp_sop, exps[i]);
    }

    vec_i32 man_sop = {};
    const vec_u32 positive = vec_u32(exp_sop > 0);
    for (uint32_t i = 0; i < 8; ++i) {
        vec_u32 exp_diff = vec_u32(exp_sop - exps[i]);
        exp_diff = vmin(exp_diff, vec_u32{} + 30);
        const vec_u32 man = ((mans[i] << 1) + ((vec_u32{} + 1) << exp_diff)) >> (exp_diff + 1u);
        const vec_i32 signed_man = (signs[i] != 0) ? -vec_i32(man) : vec_i32(man);
        man_sop += signed_man & vec_i32(positive);
    }

    const vec_u32 negative = vec_u32(man_sop < 0);
    MvmulSop sop = {};
    sop.sign = negative & 1u;
    sop.man = vec_u32((negative ? -man_sop : man_sop) << 13);
    sop.exp = exp_sop & vec_i32(positive);
    return sop;
}

template<uint32_t phase> void mvmul_rows_add(const uint32_t (*a)[16], const uint32_t *b, uint32_t *dst) {
    for (uint32_t row = 0; row < TT_MVMUL_TILE_DIM; row += lanes) {
        const MvmulSop sop0 = mvmul_sop_rows<phase>(a, b, 0, row);
        const MvmulSop sop1 = mvmul_sop_rows<phase>(a, b, 8, row);
        const vec_u32 dst_value = vec_load<vec_u32>(dst + row);
        vec_store(dst + row,
                  normalize_encode_fp32_acc(sop0.sign, sop0.exp, sop0.man, sop1.sign, sop1.exp, sop1.man, dst_value));
    }
}

} // namespace

void tt_mvmul_row_phase(const uint32_t a[16][16], const uint32_t b[16], uint32_t phase, uint32_t dst[16]) {
    switch (phase & 3u) {
        case 0:
            mvmul_rows_add<0>(a, b, dst);
            break;
        case 1:
            mvmul_rows_add<1>(a, b, dst);
            break;
        case 2:
            mvmul_rows_add<2>(a, b, dst);
            break;
        default:
            mvmul_rows_add<3>(a, b, dst);
            break;
    }
}

void tt_matvec_bf16(const uint8_t *tiles, const uint32_t *b_value_rows, size_t k_tiles, uint32_t chains[2][16]) {
    // Each inner64 group runs all four tiles in phase 0, then all four in phase 1.
    for (size_t base = 0; base < k_tiles; base += 4) {
        for (size_t k = base; k < base + 4; ++k) {
            mvmul_tile_add<0, 5>(tiles + k * TT_MVMUL_BF16_A_TILE_BYTES, b_value_rows + k * TT_MVMUL_TILE_DIM,
                                 chains[k % 2]);
        }
        for (size_t k = base; k < base + 4; ++k) {
            mvmul_tile_add<1, 5>(tiles + k * TT_MVMUL_BF16_A_TILE_BYTES, b_value_rows + k * TT_MVMUL_TILE_DIM,
                                 chains[k % 2]);
        }
    }
}

void tt_matvec_bfp8(const uint8_t *strip, const uint32_t *b_value_rows, uint32_t chains[2][16]) {
    uint8_t tile[TT_MVMUL_BFP8_TILE_EXP_BYTES + TT_MVMUL_BFP8_TILE_DATUM_BYTES];

    for (size_t k = 0; k < TT_MVMUL_K_TILES; ++k) {
        std::memcpy(tile, strip + k * TT_MVMUL_BFP8_TILE_EXP_BYTES, TT_MVMUL_BFP8_TILE_EXP_BYTES);
        vec_u8x16 data[16];
        std::memcpy(data, strip + TT_BFP8_STRIP_EXP_BYTES + k * TT_MVMUL_BFP8_TILE_DATUM_BYTES, sizeof(data));
        vec_transpose_16x16_u8(data);
        std::memcpy(tile + TT_MVMUL_BFP8_TILE_EXP_BYTES, data, sizeof(data));
        const uint32_t *b_values = b_value_rows + k * TT_MVMUL_TILE_DIM;

        mvmul_tile_add<0, 6>(tile, b_values, chains[k % 2]);
    }
}

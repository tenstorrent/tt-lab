// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

//! MVMUL as the Tensix FPU computes it, for the device proxy (tt_backend.rs): a 16 x 16 tile of SrcA times 16 SrcB
//! values, accumulated into an FP32 Dst row, in the fidelity phases the firmware uses. Integer arithmetic only, an
//! output row a lane: written for one row and run over a tile's 16, which the compiler turns into vector code; but for
//! a BFP8 tile's unpacking, in x86-64 vector code (mod avx2).

// The portable row functions run on builds without AVX-512 (mvmul_rows).
#![cfg_attr(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512cd"), allow(dead_code))]

pub const TILE_DIM: usize = 16;
const BF16_A_TILE_BYTES: usize = 512;
const BFP8_TILE_EXP_BYTES: usize = 16;
const BFP8_TILE_DATUM_BYTES: usize = 256;
const DIM_ROW_BLOCKS: usize = 2880 / 16;
const BFP8_STRIP_EXP_BYTES: usize = DIM_ROW_BLOCKS * BFP8_TILE_EXP_BYTES;

/// The Dst's internal FP32 encoding (exponent and mantissa swapped in the high half) and back.
fn dst_decode_bf16(x: u32) -> u32 {
    (x & 0x8000) | ((x & 255) << 7) | ((x >> 8) & 127)
}

fn dst_encode_bf16(x: u32) -> u32 {
    (x & 0x8000) | ((x & 127) << 8) | ((x >> 7) & 255)
}

pub fn dst_decode_fp32(x: u32) -> u32 {
    (dst_decode_bf16(x >> 16) << 16) | (x & 0xFFFF)
}

pub fn dst_encode_fp32(x: u32) -> u32 {
    (dst_encode_bf16(x >> 16) << 16) | (x & 0xFFFF)
}

/// A mantissa aligned to exponent `exp` from `exp_value` (rounded, a negative one toward zero), unchanged if not below.
#[inline(always)]
fn align_man(man: u32, sign: u32, exp_value: i32, exp: i32) -> u32 {
    let active = exp_value < exp;
    let diff = exp.wrapping_sub(exp_value) as u32;
    let small = diff < 31;
    let shift_m1 = if active && small { diff - 1 } else { 0 };
    let shifted = man.wrapping_add(1 << shift_m1).wrapping_sub(sign).wrapping_shr(diff);
    if active { if small { shifted } else { 0 } } else { man }
}

/// One sum of products' sign, exponent and mantissa.
#[derive(Clone, Copy)]
struct Sop {
    sign: u32,
    exp: i32,
    man: u32,
}

/// Two sums and the Dst value, added and rounded to FP32 (zero below the normal range, infinity above it).
#[inline(always)]
fn normalize_encode_fp32_acc(sop0: Sop, sop1: Sop, dst_value: u32) -> u32 {
    let sign_dst = dst_value >> 31;
    let exp_dst = ((dst_value >> 23) & 255) as i32;
    let man_dst = if exp_dst != 0 { (dst_value & 0x7F_FFFF) | 0x80_0000 } else { 0 };

    let mut exp = sop0.exp.max(sop1.exp).max(exp_dst);
    let exp_positive = exp > 0;
    let man_sop0 = align_man(sop0.man, sop0.sign, sop0.exp, exp);
    let man_sop1 = align_man(sop1.man, sop1.sign, sop1.exp, exp);
    let man_dst = align_man(man_dst, 0, exp_dst, exp);

    let mut sign = sign_dst;
    let mut man = man_dst as i32;
    man = man.wrapping_add(if sop0.sign == sign { man_sop0 as i32 } else { (man_sop0 as i32).wrapping_neg() });
    man = man.wrapping_add(if sop1.sign == sign { man_sop1 as i32 } else { (man_sop1 as i32).wrapping_neg() });
    let negative = man < 0;
    if negative {
        man = man.wrapping_neg();
        sign ^= 1;
    }

    let nonzero = man != 0 && exp_positive;
    let mut man_u = man as u32;
    let shift = man_u.leading_zeros() as i32 - 8;
    exp -= shift;
    let right = shift < 0;
    let right_shift = shift.wrapping_neg() as u32;
    let right_shift_m1 = if right { right_shift.wrapping_sub(1) } else { 0 };
    let right_value = man_u.wrapping_add(1u32.wrapping_shl(right_shift_m1)).wrapping_shr(right_shift);
    let left_value = man_u.wrapping_shl(shift as u32);
    man_u = if right { right_value } else { left_value };
    exp += ((man_u & 0x100_0000) != 0) as i32;
    man_u &= 0x7F_FFFF;

    let valid = nonzero && exp > 0;
    let finite = (sign << 31) | ((exp as u32) << 23) | man_u;
    let inf_value = (sign << 31) | (255 << 23);
    if valid { if exp >= 255 { inf_value } else { finite } } else { 0 }
}

/// One sum of eight products in fidelity phase PHASE: SrcA a(i) (Src data) against SrcB b[i], i < 8. SrcA takes its
/// high 5-bit slice, or in odd phases the next 5 bits; SrcB its high 7-bit slice, or in phases 2 and 3 its low 4 bits.
#[inline(always)]
fn mvmul_sop<const PHASE: u32>(a: impl Fn(usize) -> u32, b: &[u32]) -> Sop {
    let exp_prod_adj = -127 - if PHASE & 1 != 0 { 5 } else { 0 } - if PHASE & 2 != 0 { 7 } else { 0 };
    let mut signs = [0u32; 8];
    let mut exps = [0i32; 8];
    let mut mans = [0u32; 8];
    for i in 0..8 {
        let (av, bv) = (a(i), b[i]);
        let zero = (av & 0x3FFFF) < 0x400 || (bv & 0x3FFFF) < 0x400;
        let (exp_a, exp_b) = ((av >> 10) & 255, (bv >> 10) & 255);
        let (man_a, man_b) = ((av & 0x3FF) | 0x400, (bv & 0x3FF) | 0x400);
        let man_a = if PHASE & 1 != 0 { (man_a >> 1) & 31 } else { man_a >> 6 };
        let man_b = if PHASE & 2 != 0 { (man_b & 15) << 3 } else { man_b >> 4 };
        signs[i] = if zero { 0 } else { ((av >> 18) ^ (bv >> 18)) & 1 };
        exps[i] = if zero { 0 } else { (exp_a + exp_b) as i32 + exp_prod_adj };
        mans[i] = if zero { 0 } else { man_a * man_b };
    }

    let mut exp_sop = exps[0];
    for &exp in &exps[1..] {
        exp_sop = exp_sop.max(exp);
    }
    let positive = exp_sop > 0;
    let mut man_sop = 0i32;
    for i in 0..8 {
        let exp_diff = (exp_sop.wrapping_sub(exps[i]) as u32).min(30);
        let man = ((mans[i] << 1).wrapping_add(1 << exp_diff)) >> (exp_diff + 1);
        let signed_man = if signs[i] != 0 { (man as i32).wrapping_neg() } else { man as i32 };
        man_sop = man_sop.wrapping_add(if positive { signed_man } else { 0 });
    }
    let negative = man_sop < 0;
    Sop {
        sign: negative as u32,
        man: (if negative { man_sop.wrapping_neg() } else { man_sop }).wrapping_shl(13) as u32,
        exp: if positive { exp_sop } else { 0 },
    }
}

/// A tile of SrcA: its Src values by column (a[k][row]), or a BFP8 tile as stored (its rows' shared exponents and its
/// rows of 16 data), unpacked where it is used.
enum Tile<'a> {
    Columns(&'a [[u32; 16]; 16]),
    Bfp8(&'a [u8; 16], &'a [u8; BFP8_TILE_DATUM_BYTES]),
}

/// dst[row] (FP32 bits) plus the sum over k < 16 of a[k][row] * b[k], for the tile's 16 rows. On x86-64 with AVX-512
/// (x86-64-v4 builds) in its vector code: LLVM's from the portable loop uses 256-bit vectors there, 1.6 to 2.3 times
/// this code's time, unless tuned for one CPU, which makes other code slower (rustc's tuning is for the whole crate).
#[inline(always)]
fn mvmul_rows<const PHASE: u32>(a: Tile, b: &[u32; 16], dst: &mut [u32; 16]) {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512cd"))]
    #[allow(unsafe_code)]
    {
        // SAFETY: the build's target has AVX-512 F and CD (the cfg).
        unsafe { avx512::mvmul_rows::<PHASE>(a, b, dst) }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512cd")))]
    {
        let unpacked;
        let a = match a {
            Tile::Columns(a) => a,
            Tile::Bfp8(exps, data) => {
                unpacked = bfp8_tile(exps, data);
                &unpacked
            }
        };
        for (row, dst) in dst.iter_mut().enumerate() {
            let sop0 = mvmul_sop::<PHASE>(|k| a[k][row], &b[..8]);
            let sop1 = mvmul_sop::<PHASE>(|k| a[8 + k][row], &b[8..16]);
            *dst = normalize_encode_fp32_acc(sop0, sop1, *dst);
        }
    }
}

/// A BF16 tile's Src values by column (a[k][row]): the tile holds column pairs of 16 rows (k / 2, then k & 1).
#[inline(always)]
fn bf16_tile(tile: &[u8; BF16_A_TILE_BYTES]) -> [[u32; 16]; 16] {
    let mut a = [[0; 16]; 16];
    for (k, column) in a.iter_mut().enumerate() {
        for (row, value) in column.iter_mut().enumerate() {
            let i = (k / 2) * 32 + (k & 1) * 16 + row;
            *value = (u16::from_le_bytes([tile[2 * i], tile[2 * i + 1]]) as u32) << 3;
        }
    }
    a
}

/// A BFP8 datum's Src value: its row's shared exponent, a sign and 7-bit magnitude. Packed negative zero unpacks as
/// negative infinity, not signed zero.
#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
#[inline(always)]
fn bfp8_src(shared_exp: u8, packed: u8) -> u32 {
    let packed = packed as u32;
    let (sign, magnitude) = (packed >> 7, (packed << 1) & 255);
    let lz = (magnitude | 1).leading_zeros() - 24;
    let exponent = (shared_exp as u32).wrapping_sub(lz) & 255;
    let bf16 = (sign << 15) | (exponent << 7) | ((magnitude << lz) & 0x7E);
    (if magnitude != 0 { bf16 } else { sign * 0xFF80 }) << 3
}

/// One output row group in Dst's internal encoding: decoded, the tile's MVMUL added, encoded again.
#[inline(always)]
fn tile_add<const PHASE: u32>(a: Tile, b: &[u32], chain: &mut [u32; 16]) {
    let mut dst = [0; TILE_DIM];
    for (dst, &value) in dst.iter_mut().zip(&*chain) {
        *dst = dst_decode_fp32(value);
    }
    mvmul_rows::<PHASE>(a, b[..TILE_DIM].try_into().unwrap(), &mut dst);
    for (value, &dst) in chain.iter_mut().zip(&dst) {
        *value = dst_encode_fp32(dst);
    }
}

/// BF16 tiles (k_tiles, a multiple of 4) against SrcB rows of 16 values, accumulated into two chains (tile k into
/// chain k % 2) in Dst's internal encoding: each group of four tiles in phase 0, then in phase 1.
pub fn matvec_bf16(tiles: &[u8], b_value_rows: &[u32], k_tiles: usize, chains: &mut [[u32; 16]; 2]) {
    assert!(k_tiles % 4 == 0);
    for base in (0..k_tiles).step_by(4) {
        for k in base..base + 4 {
            let a = bf16_tile(tiles[k * BF16_A_TILE_BYTES..][..BF16_A_TILE_BYTES].try_into().unwrap());
            tile_add::<0>(Tile::Columns(&a), &b_value_rows[k * TILE_DIM..], &mut chains[k % 2]);
        }
        for k in base..base + 4 {
            let a = bf16_tile(tiles[k * BF16_A_TILE_BYTES..][..BF16_A_TILE_BYTES].try_into().unwrap());
            tile_add::<1>(Tile::Columns(&a), &b_value_rows[k * TILE_DIM..], &mut chains[k % 2]);
        }
    }
}

/// A BFP8 strip (the residual's 180 tiles: their exponents, then their data) against SrcB rows, in phase 0.
pub fn matvec_bfp8(strip: &[u8], b_value_rows: &[u32], chains: &mut [[u32; 16]; 2]) {
    for k in 0..DIM_ROW_BLOCKS {
        let exps: &[u8; 16] = strip[k * BFP8_TILE_EXP_BYTES..][..16].try_into().unwrap();
        let data = &strip[BFP8_STRIP_EXP_BYTES + k * BFP8_TILE_DATUM_BYTES..][..BFP8_TILE_DATUM_BYTES];
        let tile = Tile::Bfp8(exps, data.try_into().unwrap());
        tile_add::<0>(tile, &b_value_rows[k * TILE_DIM..], &mut chains[k % 2]);
    }
}

/// One MVMUL output row of 16 lanes in fidelity phase `phase`: dst[lane] (FP32 bits) plus the sum over k < 16 of
/// a[k][lane] * b[k], SrcA and SrcB as 19-bit Src data.
pub fn mvmul_row_phase(a: &[[u32; 16]; 16], b: &[u32; 16], phase: u32, dst: &mut [u32; 16]) {
    match phase & 3 {
        0 => mvmul_rows::<0>(Tile::Columns(a), b, dst),
        1 => mvmul_rows::<1>(Tile::Columns(a), b, dst),
        2 => mvmul_rows::<2>(Tile::Columns(a), b, dst),
        _ => mvmul_rows::<3>(Tile::Columns(a), b, dst),
    }
}

/// A BFP8 tile's Src values by column (a[k][row]): `exps` the rows' shared exponents, `data` its rows of 16 data. On x86-64 with AVX2 (every build's baseline) in vector code, a
/// byte transpose and 8 lanes at a time; LLVM's code from the portable loops was scalar, three to seven times slower
/// for the whole MVMUL.
#[inline(always)]
fn bfp8_tile(exps: &[u8; 16], data: &[u8; BFP8_TILE_DATUM_BYTES]) -> [[u32; 16]; 16] {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[allow(unsafe_code)]
    {
        // SAFETY: the build's target has AVX2 (the cfg).
        unsafe { avx2::bfp8_tile(exps, data) }
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        core::array::from_fn(|k| core::array::from_fn(|row| bfp8_src(exps[row], data[row * 16 + k])))
    }
}

/// The tile's unpacking in AVX2: a byte transpose, then 8 lanes at a time (the leading zeros of a
/// magnitude from its float exponent: AVX2 has no per-lane count).
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[allow(unsafe_code)]
mod avx2 {
    use super::BFP8_TILE_DATUM_BYTES;
    use core::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    pub fn bfp8_tile(exps: &[u8; 16], data: &[u8; BFP8_TILE_DATUM_BYTES]) -> [[u32; 16]; 16] {
        // The rows transposed: four rounds of byte interleaves rotate the 8-bit (row, column) index by four.
        let mut rows: [__m128i; 16] = [_mm_setzero_si128(); 16];
        for (r, row) in rows.iter_mut().enumerate() {
            let bytes: &[u8; 16] = data[16 * r..16 * r + 16].try_into().unwrap();
            // SAFETY: 16 bytes.
            *row = unsafe { _mm_loadu_si128(bytes.as_ptr() as *const __m128i) };
        }
        for _ in 0..4 {
            let mut next = rows;
            for i in 0..8 {
                next[2 * i] = _mm_unpacklo_epi8(rows[i], rows[i + 8]);
                next[2 * i + 1] = _mm_unpackhi_epi8(rows[i], rows[i + 8]);
            }
            rows = next;
        }
        // SAFETY: 16 bytes.
        let shared = unsafe { _mm_loadu_si128(exps.as_ptr() as *const __m128i) };
        let shared = [_mm256_cvtepu8_epi32(shared), _mm256_cvtepu8_epi32(_mm_srli_si128(shared, 8))];
        let mut src = [[0u32; 16]; 16];
        for (k, column) in rows.iter().enumerate() {
            for half in 0..2 {
                let bytes = if half == 0 { *column } else { _mm_srli_si128(*column, 8) };
                let packed = _mm256_cvtepu8_epi32(bytes);
                let sign = _mm256_srli_epi32(packed, 7);
                let magnitude = _mm256_and_si256(_mm256_slli_epi32(packed, 1), _mm256_set1_epi32(255));
                // The magnitude's leading zeros in 8 bits from its float exponent (exact; zero counts as one).
                let float = _mm256_cvtepi32_ps(_mm256_or_si256(magnitude, _mm256_set1_epi32(1)));
                let lz = _mm256_sub_epi32(_mm256_set1_epi32(134), _mm256_srli_epi32(_mm256_castps_si256(float), 23));
                let exponent = _mm256_and_si256(_mm256_sub_epi32(shared[half], lz), _mm256_set1_epi32(255));
                let man = _mm256_and_si256(_mm256_sllv_epi32(magnitude, lz), _mm256_set1_epi32(0x7E));
                let bf16 =
                    _mm256_or_si256(_mm256_or_si256(_mm256_slli_epi32(sign, 15), _mm256_slli_epi32(exponent, 7)), man);
                // Packed negative zero unpacks as negative infinity, not signed zero.
                let zero = _mm256_cmpeq_epi32(magnitude, _mm256_setzero_si256());
                let special =
                    _mm256_and_si256(_mm256_sub_epi32(_mm256_setzero_si256(), sign), _mm256_set1_epi32(0xFF80));
                let value = _mm256_slli_epi32(_mm256_blendv_epi8(bf16, special, zero), 3);
                let out: &mut [u32; 8] = (&mut src[k][8 * half..][..8]).try_into().unwrap();
                // SAFETY: 8 values.
                unsafe { _mm256_storeu_si256(out.as_mut_ptr() as *mut __m256i, value) };
            }
        }
        src
    }
}

/// mvmul_rows in AVX-512 vector code, a lane a row, line for line the portable functions above (masks for their
/// selects; a variable shift by 32 or more gives 0 here, where the portable code's lanes don't use the result).
#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512cd"))]
#[allow(unsafe_code)]
mod avx512 {
    use super::{BFP8_TILE_DATUM_BYTES, Tile};
    use core::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx512f")]
    fn splat(x: i32) -> __m512i {
        _mm512_set1_epi32(x)
    }

    struct Sop {
        sign: __m512i,
        exp: __m512i,
        man: __m512i,
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    fn align_man(man: __m512i, sign: __m512i, exp_value: __m512i, exp: __m512i) -> __m512i {
        let active = _mm512_cmplt_epi32_mask(exp_value, exp);
        let diff = _mm512_sub_epi32(exp, exp_value);
        let small = _mm512_cmplt_epu32_mask(diff, splat(31));
        let shift_m1 = _mm512_maskz_sub_epi32(active & small, diff, splat(1));
        let rounded = _mm512_sub_epi32(_mm512_add_epi32(man, _mm512_sllv_epi32(splat(1), shift_m1)), sign);
        _mm512_mask_mov_epi32(man, active, _mm512_maskz_mov_epi32(small, _mm512_srlv_epi32(rounded, diff)))
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    fn mvmul_sop<const PHASE: u32>(a: &[__m512i], b: &[u32]) -> Sop {
        let exp_prod_adj = -127 - if PHASE & 1 != 0 { 5 } else { 0 } - if PHASE & 2 != 0 { 7 } else { 0 };
        let (zero_vec, one) = (splat(0), splat(1));
        let mut signs = [zero_vec; 8];
        let mut exps = [zero_vec; 8];
        let mut mans = [zero_vec; 8];
        for i in 0..8 {
            let (av, bv) = (a[i], splat(b[i] as i32));
            let (low, threshold) = (splat(0x3FFFF), splat(0x400));
            let zero = _mm512_cmplt_epu32_mask(_mm512_and_si512(av, low), threshold)
                | _mm512_cmplt_epu32_mask(_mm512_and_si512(bv, low), threshold);
            let exp_a = _mm512_and_si512(_mm512_srli_epi32::<10>(av), splat(255));
            let exp_b = _mm512_and_si512(_mm512_srli_epi32::<10>(bv), splat(255));
            let man_a = _mm512_or_si512(_mm512_and_si512(av, splat(0x3FF)), splat(0x400));
            let man_b = _mm512_or_si512(_mm512_and_si512(bv, splat(0x3FF)), splat(0x400));
            let man_a = if PHASE & 1 != 0 {
                _mm512_and_si512(_mm512_srli_epi32::<1>(man_a), splat(31))
            } else {
                _mm512_srli_epi32::<6>(man_a)
            };
            let man_b = if PHASE & 2 != 0 {
                _mm512_slli_epi32::<3>(_mm512_and_si512(man_b, splat(15)))
            } else {
                _mm512_srli_epi32::<4>(man_b)
            };
            let signs_xor = _mm512_xor_si512(_mm512_srli_epi32::<18>(av), _mm512_srli_epi32::<18>(bv));
            signs[i] = _mm512_maskz_and_epi32(!zero, signs_xor, one);
            exps[i] = _mm512_maskz_add_epi32(!zero, _mm512_add_epi32(exp_a, exp_b), splat(exp_prod_adj));
            mans[i] = _mm512_maskz_mullo_epi32(!zero, man_a, man_b);
        }
        let mut exp_sop = exps[0];
        for &exp in &exps[1..] {
            exp_sop = _mm512_max_epi32(exp_sop, exp);
        }
        let positive = _mm512_cmpgt_epi32_mask(exp_sop, zero_vec);
        let mut man_sop = zero_vec;
        for i in 0..8 {
            let exp_diff = _mm512_min_epu32(_mm512_sub_epi32(exp_sop, exps[i]), splat(30));
            let rounded = _mm512_add_epi32(_mm512_slli_epi32::<1>(mans[i]), _mm512_sllv_epi32(one, exp_diff));
            let man = _mm512_srlv_epi32(rounded, _mm512_add_epi32(exp_diff, one));
            let signed_man = _mm512_mask_sub_epi32(man, _mm512_cmpneq_epi32_mask(signs[i], zero_vec), zero_vec, man);
            man_sop = _mm512_mask_add_epi32(man_sop, positive, man_sop, signed_man);
        }
        let negative = _mm512_cmplt_epi32_mask(man_sop, zero_vec);
        Sop {
            sign: _mm512_maskz_mov_epi32(negative, one),
            man: _mm512_slli_epi32::<13>(_mm512_mask_sub_epi32(man_sop, negative, zero_vec, man_sop)),
            exp: _mm512_maskz_mov_epi32(positive, exp_sop),
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512cd")]
    fn normalize_encode_fp32_acc(sop0: Sop, sop1: Sop, dst_value: __m512i) -> __m512i {
        let (zero, one) = (splat(0), splat(1));
        let sign_dst = _mm512_srli_epi32::<31>(dst_value);
        let exp_dst = _mm512_and_si512(_mm512_srli_epi32::<23>(dst_value), splat(255));
        let man_dst = _mm512_or_si512(_mm512_and_si512(dst_value, splat(0x7F_FFFF)), splat(0x80_0000));
        let man_dst = _mm512_maskz_mov_epi32(_mm512_cmpneq_epi32_mask(exp_dst, zero), man_dst);

        let mut exp = _mm512_max_epi32(_mm512_max_epi32(sop0.exp, sop1.exp), exp_dst);
        let exp_positive = _mm512_cmpgt_epi32_mask(exp, zero);
        let man_sop0 = align_man(sop0.man, sop0.sign, sop0.exp, exp);
        let man_sop1 = align_man(sop1.man, sop1.sign, sop1.exp, exp);
        let man_dst = align_man(man_dst, zero, exp_dst, exp);

        let differs0 = _mm512_cmpneq_epi32_mask(sop0.sign, sign_dst);
        let differs1 = _mm512_cmpneq_epi32_mask(sop1.sign, sign_dst);
        let mut man = _mm512_add_epi32(man_dst, _mm512_mask_sub_epi32(man_sop0, differs0, zero, man_sop0));
        man = _mm512_add_epi32(man, _mm512_mask_sub_epi32(man_sop1, differs1, zero, man_sop1));
        let negative = _mm512_cmplt_epi32_mask(man, zero);
        man = _mm512_mask_sub_epi32(man, negative, zero, man);
        let sign = _mm512_mask_xor_epi32(sign_dst, negative, sign_dst, one);

        let nonzero = _mm512_cmpneq_epi32_mask(man, zero) & exp_positive;
        let shift = _mm512_sub_epi32(_mm512_lzcnt_epi32(man), splat(8));
        exp = _mm512_sub_epi32(exp, shift);
        let right = _mm512_cmplt_epi32_mask(shift, zero);
        let right_shift = _mm512_sub_epi32(zero, shift);
        let right_shift_m1 = _mm512_maskz_sub_epi32(right, right_shift, one);
        let right_value = _mm512_srlv_epi32(_mm512_add_epi32(man, _mm512_sllv_epi32(one, right_shift_m1)), right_shift);
        let mut man_u = _mm512_mask_mov_epi32(_mm512_sllv_epi32(man, shift), right, right_value);
        exp = _mm512_add_epi32(exp, _mm512_and_si512(_mm512_srli_epi32::<24>(man_u), one));
        man_u = _mm512_and_si512(man_u, splat(0x7F_FFFF));

        let valid = nonzero & _mm512_cmpgt_epi32_mask(exp, zero);
        let inf = _mm512_cmpge_epi32_mask(exp, splat(255));
        let sign = _mm512_slli_epi32::<31>(sign);
        let finite = _mm512_or_si512(_mm512_or_si512(sign, _mm512_slli_epi32::<23>(exp)), man_u);
        let inf_value = _mm512_or_si512(sign, splat(255 << 23));
        _mm512_maskz_mov_epi32(valid, _mm512_mask_mov_epi32(finite, inf, inf_value))
    }

    #[target_feature(enable = "avx512f,avx512cd")]
    pub fn mvmul_rows<const PHASE: u32>(a: Tile, b: &[u32; 16], dst: &mut [u32; 16]) {
        let mut columns = [splat(0); 16];
        match a {
            Tile::Columns(a) => {
                for (column, a) in columns.iter_mut().zip(a) {
                    // SAFETY: 16 values.
                    *column = unsafe { _mm512_loadu_si512(a.as_ptr() as *const __m512i) };
                }
            }
            Tile::Bfp8(exps, data) => bfp8_columns(exps, data, &mut columns),
        }
        let sop0 = mvmul_sop::<PHASE>(&columns[..8], &b[..8]);
        let sop1 = mvmul_sop::<PHASE>(&columns[8..], &b[8..]);
        // SAFETY: 16 values.
        let value = unsafe { _mm512_loadu_si512(dst.as_ptr() as *const __m512i) };
        // SAFETY: 16 values.
        unsafe { _mm512_storeu_si512(dst.as_mut_ptr() as *mut __m512i, normalize_encode_fp32_acc(sop0, sop1, value)) };
    }

    /// A BFP8 tile's Src values by column (super::bfp8_src a lane): its rows of bytes transposed (four rounds of byte
    /// interleaves rotate the 8-bit (row, column) index by four), then a column a vector.
    #[inline]
    #[target_feature(enable = "avx512f,avx512cd")]
    fn bfp8_columns(exps: &[u8; 16], data: &[u8; BFP8_TILE_DATUM_BYTES], columns: &mut [__m512i; 16]) {
        let mut rows = [_mm_setzero_si128(); 16];
        for (r, row) in rows.iter_mut().enumerate() {
            let bytes: &[u8; 16] = data[16 * r..16 * r + 16].try_into().unwrap();
            // SAFETY: 16 bytes.
            *row = unsafe { _mm_loadu_si128(bytes.as_ptr() as *const __m128i) };
        }
        for _ in 0..4 {
            let mut next = rows;
            for i in 0..8 {
                next[2 * i] = _mm_unpacklo_epi8(rows[i], rows[i + 8]);
                next[2 * i + 1] = _mm_unpackhi_epi8(rows[i], rows[i + 8]);
            }
            rows = next;
        }
        // SAFETY: 16 bytes.
        let shared = _mm512_cvtepu8_epi32(unsafe { _mm_loadu_si128(exps.as_ptr() as *const __m128i) });
        for (column, bytes) in columns.iter_mut().zip(rows) {
            let packed = _mm512_cvtepu8_epi32(bytes);
            let sign = _mm512_srli_epi32::<7>(packed);
            let magnitude = _mm512_and_si512(_mm512_slli_epi32::<1>(packed), splat(255));
            let lz = _mm512_sub_epi32(_mm512_lzcnt_epi32(_mm512_or_si512(magnitude, splat(1))), splat(24));
            let exponent = _mm512_and_si512(_mm512_sub_epi32(shared, lz), splat(255));
            let man = _mm512_and_si512(_mm512_sllv_epi32(magnitude, lz), splat(0x7E));
            let bf16 =
                _mm512_or_si512(_mm512_or_si512(_mm512_slli_epi32::<15>(sign), _mm512_slli_epi32::<7>(exponent)), man);
            let zero = _mm512_cmpeq_epi32_mask(magnitude, splat(0));
            let special = _mm512_and_si512(_mm512_sub_epi32(splat(0), sign), splat(0xFF80));
            *column = _mm512_slli_epi32::<3>(_mm512_mask_mov_epi32(bf16, zero, special));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The results' digest is the same on every host.
    #[test]
    fn digest() {
        let mut bf16 = vec![0u8; DIM_ROW_BLOCKS * BF16_A_TILE_BYTES];
        let mut bfp8 = vec![0u8; BFP8_STRIP_EXP_BYTES + DIM_ROW_BLOCKS * BFP8_TILE_DATUM_BYTES];
        let mut b = vec![0u32; DIM_ROW_BLOCKS * TILE_DIM];
        let mut random = 1u32;
        let mut next = || {
            random ^= random << 13;
            random ^= random >> 17;
            random ^= random << 5;
            random
        };
        let mut digest = 0u32;
        for sample in 0..16 {
            bf16.iter_mut().chain(&mut bfp8).for_each(|value| *value = next() as u8);
            b.iter_mut().for_each(|value| *value = (next() & 0xffff) << 3);
            // Zeros, normal values, and signed and exceptional encodings besides random data.
            if sample < 4 {
                bf16.iter_mut().chain(&mut bfp8).for_each(|value| *value = [0, 0x80, 0x3f, 0xff][sample]);
            }
            let mut chains = [[0u32; 16]; 2];
            matvec_bf16(&bf16, &b, if sample % 2 == 1 { DIM_ROW_BLOCKS } else { 4 }, &mut chains);
            let mut fold = |chains: &[[u32; 16]; 2]| {
                chains.as_flattened().iter().for_each(|&v| digest = digest.wrapping_mul(31).wrapping_add(v))
            };
            fold(&chains);
            chains = [[0; 16]; 2];
            matvec_bfp8(&bfp8, &b, &mut chains);
            fold(&chains);
        }
        assert_eq!(digest, 0xac18c694);
    }
}

// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

//! The weights' conversion for the device: an MXFP4 expert matrix's rows packed exactly into BFP8 strips. In main.rs's
//! crate beside tensor.rs, whose Mxfp4 matrices it reads; on x86-64 a block's codes are split and a section's values
//! looked up in vector code (mod x86).
//!
//! An MXFP4 value is q 2^(E - 128) for its block's E8M0 scale E and q in {0, 1, 2, 3, 4, 6, 8, 12} (twice E2M1, from
//! the code's low three bits). In a 16-value section whose largest q has floor(log2) e, the BFP8 exponent E - 1 + e
//! makes every value the integer q << (6 - e), at most 96, times its step: the section is exact. One exponent lower,
//! the largest value would need 128 or more. So each section takes that exponent (0 if every value is zero). E from 1
//! to 252 keeps the exponent in 0..254.

use crate::constants::TT_BFP8_STRIP_BYTES;
use crate::tensor::Mxfp4;

/// A BFP8 strip: 16 rows of 2880 columns, the sections' exponents (one per row and 16 columns), then the values,
/// section by section and row by row.
pub const STRIP_COLUMNS: usize = 2880;
pub const STRIP_ROWS: usize = 16;
pub const STRIP_BYTES: usize = STRIP_COLUMNS + STRIP_COLUMNS * STRIP_ROWS;
const _: () = assert!(STRIP_BYTES == TT_BFP8_STRIP_BYTES as usize, "the firmware's BFP8 strip size");

/// BFP8_MANTISSAS[e][code]: the code's sign, then q << (6 - e).
static BFP8_MANTISSAS: [[u8; 16]; 4] = {
    let doubled = [0u8, 1, 2, 3, 4, 6, 8, 12];
    let mut table = [[0; 16]; 4];
    let mut i = 0;
    while i < 64 {
        let (e, code) = (i / 16, i % 16);
        let q = doubled[code & 7];
        table[e][code] = if q == 0 { 0 } else { ((code & 8) << 4) as u8 | q << (6 - e) };
        i += 1;
    }
    table
};

/// Rows `row_base` to `row_base` + 15 of the expert's matrix as a BFP8 strip; a block scale outside 1..252 (the range
/// BFP8 holds exactly) is refused.
pub fn pack_bfp8_strip(
    matrix: &Mxfp4,
    expert: usize,
    row_base: usize,
    strip: &mut [u8; STRIP_BYTES],
) -> Result<(), u8> {
    let (exponents, data) = strip.split_at_mut(STRIP_COLUMNS);
    for row in 0..STRIP_ROWS {
        let stored = expert * matrix.expert_rows + (row_base + row) * matrix.row_step + matrix.row_offset;
        for block in 0..STRIP_COLUMNS / 32 {
            let scale = matrix.scales[stored * matrix.scale_row_bytes + block * matrix.scale_stride];
            if !(1..=252).contains(&scale) {
                return Err(scale);
            }
            let codes = &matrix.codes[stored * matrix.code_row_bytes + block * matrix.code_stride..][..16];
            for (half, section) in sections(codes.try_into().unwrap()).iter().enumerate() {
                // e for the section's 16 codes at once: 3 if a code has bits 2 and 1 set (q 8 or 12), else 2 if one
                // has bit 2, 1 if one has bit 1, 0 otherwise; an all-zero section has none of bits 0..2.
                const BYTE_ONES: u64 = 0x0101_0101_0101_0101;
                let words = [0, 8].map(|i| u64::from_le_bytes(section[i..i + 8].try_into().unwrap()));
                let bits = words[0] | words[1];
                let bits21 = (words[0] >> 2 & words[0] >> 1) | (words[1] >> 2 & words[1] >> 1);
                let e = if bits21 & BYTE_ONES != 0 {
                    3
                } else if bits >> 2 & BYTE_ONES != 0 {
                    2
                } else if bits >> 1 & BYTE_ONES != 0 {
                    1
                } else {
                    0
                };
                let column = block * 32 + half * 16;
                exponents[column + row] = if bits & 7 * BYTE_ONES != 0 { scale - 1 + e } else { 0 };
                let values: &mut [u8; 16] = (&mut data[(column + row) * 16..][..16]).try_into().unwrap();
                *values = lookup(&BFP8_MANTISSAS[e as usize], section);
            }
        }
    }
    Ok(())
}

/// A block's two sections, one code to a byte: byte i of its codes holds elements 2i (low nibble) and 2i + 1.
#[cfg(not(target_arch = "x86_64"))]
fn sections(codes: &[u8; 16]) -> [[u8; 16]; 2] {
    core::array::from_fn(|half| core::array::from_fn(|i| codes[half * 8 + i / 2] >> (4 * (i % 2)) & 15))
}

/// table[index] for each of 16 indices below 16.
#[cfg(not(all(target_arch = "x86_64", target_feature = "ssse3")))]
fn lookup(table: &[u8; 16], indices: &[u8; 16]) -> [u8; 16] {
    core::array::from_fn(|i| table[indices[i] as usize])
}

/// sections and lookup in x86-64 vector code: SSE2 (the baseline) and SSSE3's byte shuffle.
#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
mod x86 {
    use core::arch::x86_64::*;
    use core::mem::transmute;

    #[inline(always)]
    pub fn sections(codes: &[u8; 16]) -> [[u8; 16]; 2] {
        // SAFETY: SSE2 is the x86-64 baseline; the load is of 16 bytes; __m128i and [u8; 16] are the same size.
        unsafe {
            let codes = _mm_loadu_si128(codes.as_ptr().cast());
            let low = _mm_and_si128(codes, _mm_set1_epi8(15));
            let high = _mm_and_si128(_mm_srli_epi16::<4>(codes), _mm_set1_epi8(15));
            [transmute(_mm_unpacklo_epi8(low, high)), transmute(_mm_unpackhi_epi8(low, high))]
        }
    }

    #[cfg(target_feature = "ssse3")]
    #[inline(always)]
    pub fn lookup(table: &[u8; 16], indices: &[u8; 16]) -> [u8; 16] {
        // SAFETY: the build's target has SSSE3 (the cfg); the loads are of 16 bytes; the types are the same size.
        unsafe {
            let (table, indices) = (_mm_loadu_si128(table.as_ptr().cast()), _mm_loadu_si128(indices.as_ptr().cast()));
            transmute(_mm_shuffle_epi8(table, indices))
        }
    }
}
#[cfg(all(target_arch = "x86_64", target_feature = "ssse3"))]
use x86::lookup;
#[cfg(target_arch = "x86_64")]
use x86::sections;

#[cfg(test)]
mod tests {
    use super::*;

    /// A BFP8 value's float.
    fn unpack_bfp8(bits: u8, exponent: u8) -> f32 {
        let value = (f64::from(bits & 0x7f) * 2f64.powi(i32::from(exponent) - 127 - 6)) as f32;
        if bits & 0x80 != 0 { -value } else { value }
    }

    /// 16 rows of MXFP4 blocks, `scale_row` and `code_row` bytes apart.
    fn rows<'a>(scales: &'a [u8], codes: &'a [u8], scale_row: usize, code_row: usize) -> Mxfp4<'a> {
        Mxfp4 {
            scales,
            codes,
            scale_row_bytes: scale_row,
            code_row_bytes: code_row,
            scale_stride: 1,
            code_stride: 16,
            expert_rows: 16,
            row_step: 1,
            row_offset: 0,
        }
    }

    /// MXFP4 strips pack exactly: every BFP8 value is its MXFP4 value, zeros are +0, and each section's exponent is the
    /// largest that holds it (its largest magnitude is 64 or more; 0 for an all-zero section). Random rows, rows of
    /// one code byte and the end scales, at every source offset mod 64. Scales outside 1..252 are refused.
    #[test]
    fn bfp8_strip() {
        const DOUBLED: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
        const BLOCKS: usize = STRIP_COLUMNS / 32;
        assert_eq!(STRIP_BYTES, 48960);
        let mut scales = vec![0u8; 16 * (BLOCKS + 1) + 64];
        let mut codes = vec![0u8; 16 * (BLOCKS * 16 + 1) + 64];
        let mut strip = [0u8; STRIP_BYTES];
        let mut random = 7u32;
        for sample in 0..64 {
            for value in scales.iter_mut().chain(&mut codes) {
                random ^= random << 13;
                random ^= random >> 17;
                random ^= random << 5;
                *value = random as u8;
            }
            let (scale_row, code_row) = (BLOCKS + sample % 2, BLOCKS * 16 + sample % 2);
            for row in 0..16 {
                for block in 0..BLOCKS {
                    let scale = &mut scales[sample + row * scale_row + block];
                    *scale =
                        if sample < 16 { [1, 2, 3, 251, 252][(sample + row + block) % 5] } else { 1 + *scale % 252 };
                    if sample < 8 {
                        let fill = [0x00, 0x88, 0x77, 0xff, 0x11, 0x99, 0x07, 0x70][sample];
                        codes[sample + row * code_row + block * 16..][..16].fill(fill);
                    }
                }
            }
            pack_bfp8_strip(&rows(&scales[sample..], &codes[sample..], scale_row, code_row), 0, 0, &mut strip).unwrap();
            for row in 0..16 {
                for section in (0..STRIP_COLUMNS).step_by(16) {
                    let exponent = strip[section + row];
                    let packed = &strip[STRIP_COLUMNS + (section + row) * 16..][..16];
                    for (i, &bits) in packed.iter().enumerate() {
                        let (block, element) = ((section + i) / 32, (section + i) % 32);
                        let byte = codes[sample + row * code_row + block * 16 + element / 2];
                        let scale = scales[sample + row * scale_row + block];
                        let value = DOUBLED[(byte >> (4 * (element % 2)) & 15) as usize];
                        let expected = (2f64.powi(i32::from(scale) - 128) * f64::from(value)) as f32;
                        assert!(unpack_bfp8(bits, exponent) == expected && bits != 0x80, "a value differs");
                    }
                    let largest = packed.iter().map(|&bits| bits & 0x7f).max().unwrap();
                    assert!(if largest != 0 { largest >= 64 } else { exponent == 0 }, "a section's exponent");
                }
            }
            for refused in [0, 253, 255] {
                scales[sample + sample % 16 * scale_row + sample % BLOCKS] = refused;
                let matrix = rows(&scales[sample..], &codes[sample..], scale_row, code_row);
                assert_eq!(pack_bfp8_strip(&matrix, 0, 0, &mut strip), Err(refused));
            }
        }
    }
}

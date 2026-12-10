// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// leading_zeros/count_ones/trailing_zeros/abs/checked_div/checked_rem of signed or narrow types. Was: mismatch (by inspection, then confirmed here).
// rustc: 9187623602416524544;
mod p {

pub fn fuzz_main() -> u64 {
    let a: i32 = -8;
    let b: u8 = 0;
    (a.leading_zeros() as u64) ^ ((a.count_ones() as u64) << 8) ^ ((b.trailing_zeros() as u64) << 16)
        ^ ((i32::MIN.abs() as u64) << 24) ^ (((-7i32).checked_div(2).unwrap_or(0) as u64) << 32)
        ^ ((i32::MIN.checked_div(-1).is_none() as u64) << 40) ^ (((-7i32).checked_rem(2).unwrap_or(0) as u64) << 48)
        ^ ((i8::MIN.abs() as u64) << 56)
}
}

// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// An integer local without a type (let mut v = -7;) is i32 unless a use says otherwise; the checker treated it as u32 (unsigned division of a negative). Was: mismatch.
// rustc: 18446744067565679880;
mod p {

pub fn fuzz_main() -> u64 {
    let mut v = -1360068810;
    v /= 7;
    let mut n = 0;
    n += 3000000000u64;
    let mut k = 0;
    k -= 1;
    k += 1u8;
    (v as u64) ^ n.rotate_left(1) ^ ((k as u64) << 40)
}
}

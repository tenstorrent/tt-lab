// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// A signed /= and %= divided as unsigned (Python floor division of a negative). Was: mismatch.
// rustc: 253;
mod p {

pub fn fuzz_main() -> u64 {
    let mut a: i32 = -7;
    a /= 2;
    let mut b: i64 = -7;
    b %= 3;
    (a as u64) ^ ((b as u64) << 8)
}
}

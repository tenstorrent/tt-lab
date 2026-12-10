// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Exclusive range patterns (a..b) didn't parse. Was: refused.
// rustc: 2;
mod p {

pub fn fuzz_main() -> u64 {
    let x = 5u32;
    let y = match x { 0..5 => 1u64, 5..9 => 2, _ => 3 };
    y
}
}

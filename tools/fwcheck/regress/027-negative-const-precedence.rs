// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// A negative constant inlined bare: K.pow(0) with K = -2^31 compiled to -2147483648 ** 0 = -1. Was: mismatch.
// rustc: 15906614094783781820; checker: ('ok', '2540129978934158403')
// from seed 49 program 6 (625 tries)
mod p6 {
const K4: i32 = (-2147483648i32);
fn mix(h: u64, v: u64) -> u64 {
    (h ^ v).wrapping_mul(0x9E3779B97F4A7C15).rotate_left(23)
}
pub fn fuzz_main() -> u64 {
    let mut h: u64 = 0;
    h = mix(h, ((K4).pow(0) % (K4)) as u64);
    h
}
}

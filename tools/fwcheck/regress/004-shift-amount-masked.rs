// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// A shift amount past the width (or negative) is taken modulo the width, as rustc does without overflow checks. Was: 0 / ValueError.
// rustc: 20496379688964032;
mod p {
fn sh(x: u32, n: u32, m: i8) -> u64 {
    ((x << n) as u64) ^ (((x >> (n + 1)) as u64) << 32) ^ ((x << m) as u64).rotate_left(7)
}
pub fn fuzz_main() -> u64 {
    let mut v: u64 = 3;
    v <<= 70u32;
    sh(0x1234_5678, 37, -3) ^ v
}
}

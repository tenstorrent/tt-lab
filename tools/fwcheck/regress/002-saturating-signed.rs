// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// saturating_add on a signed type clamped to the unsigned maximum (9i8.saturating_add(127) gave 136). Was: mismatch.
// rustc: 6901164428846249819; checker: ('ok', '4930201332038411425')
// from seed 1 program 7 (557 tries)
mod p7 {
const C2: u8 = 29u8.wrapping_sub(36u8);
struct St3 { f0: u8, f1: i8, f2: u8 }
fn mix(h: u64, v: u64) -> u64 {
    (h ^ v).wrapping_mul(0x9E3779B97F4A7C15).rotate_left(23)
}
impl St3 {
    fn new(a1: i8) -> Self {
        St3 { f0: 0, f1: ((9i8).saturating_add(a1) | a1), f2: C2 }
    }
}
pub fn fuzz_main() -> u64 { let o159 = { let a158 = (0 | i8::MAX); St3::new(a158) }; let mut s: u64 = 11; s = mix(s, 0 as u64); s = mix(s, (o159.f1) as u64); s = mix(s, 0 as u64); s }
}

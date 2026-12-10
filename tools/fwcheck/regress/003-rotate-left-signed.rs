// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// rotate_left of a negative value: the result was left as its unsigned bits, not sign-extended. Was: mismatch.
// rustc: 7312766800441983491; checker: ('ok', '3296734716336572801')
// from seed 3 program 2 (215 tries)
mod p2 {
fn mix(h: u64, v: u64) -> u64 {
    (h ^ v).wrapping_mul(0x9E3779B97F4A7C15).rotate_left(23)
}
pub fn fuzz_main() -> u64 {
    let mut h: u64 = 0;
    h = mix(h, ((-548272671i32).rotate_left(2278543298u32)) as u64);
    h
}
}

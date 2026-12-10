// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// A call inside an argument reset the outer call's argument types, so map_or lost its closure's return type. Was: mismatch.
// rustc: 533945664178370645; checker: ('ok', '1290550401580785043')
// from seed 3 program 9 (397 tries)
mod p9 {
fn mix(h: u64, v: u64) -> u64 {
    (h ^ v).wrapping_mul(0x9E3779B97F4A7C15).rotate_left(23)
}
pub fn fuzz_main() -> u64 {
    let mut h: u64 = 0;
    let v72 = ((2i32 as i32).checked_div(i32::MIN).map_or(0.clamp(0, 665799752i32), |z73| i32::MIN)).wrapping_sub(-13i32);
    h = mix(h, (v72 * 5) as u64);
    h
}
}

// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// f32 arithmetic ran in double without rounding; / by zero raised; int as f32 wasn't rounded; f32::min with NaN; f32 as int of inf. Was: mismatch, panic-ck.
// rustc: 14934055110519134565;
mod p {
fn ob(x: f32) -> u64 { if x != x { 1 } else { x.to_bits() as u64 } }
pub fn fuzz_main() -> u64 {
    let a = 0.1f32;
    let b = a * 3.0f32 + 1e-8f32;
    let z = 0.0f32;
    let c = 1.0f32 / z;
    let d = 16777217u32 as f32;
    let e = (z / z).min(2.5f32);
    let f = (c as i32) as f32;
    ob(b) ^ ob(c).rotate_left(8) ^ ob(d).rotate_left(16) ^ ob(e).rotate_left(24) ^ ob(f).rotate_left(32) ^ ob(-c * 0.5f32).rotate_left(40)
}
}

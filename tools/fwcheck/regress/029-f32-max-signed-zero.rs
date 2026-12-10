// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// f32 max/min of -0.0 and +0.0: Python's max kept its first argument; RISC-V's fmax.s orders -0 < +0. Was: mismatch.
// rustc: 9259541571362095232;
mod p {
fn ob(x: f32) -> u64 { x.to_bits() as u64 }
fn g(z: f32) -> u64 {
    let m = (z * (-525.0f32)).max(z + z);
    let n = (z + z).min(z * (-2.0f32));
    ob(m) ^ ob(n).rotate_left(32) ^ ob(m / (-0.001f32)).rotate_left(16)
}
pub fn fuzz_main() -> u64 {
    g(0.0f32) ^ g(-0.0f32).rotate_left(8)
}
}

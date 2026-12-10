// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// A runtime assert! (outside a constant) was ignored; it stops the tile when it fails, as a panic would. Was: panic-rs.
// rustc: PANIC;
mod p {
fn xf(x: u32) -> u32 {
    assert!(x < 2);
    x
}
pub fn fuzz_main() -> u64 {
    xf(3) as u64
}
}

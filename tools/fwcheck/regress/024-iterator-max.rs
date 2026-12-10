// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Iterator max()/min() with no argument crashed the compiler (IndexError). Now refused. Was: crash.
// expect: refused 8
mod p {
fn xf(a: [u32; 3]) -> u32 {
    *a.iter().max().unwrap() // OUT
}
pub fn fuzz_main() -> u64 {
    xf([1, 7, 3]) as u64
}
}

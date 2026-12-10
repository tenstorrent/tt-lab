// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// A pure function using a closure adapter (any, map, from_fn, Option::map_or) compiled to a generator; its caller got a generator object. Was: crash.
// rustc: 14;
mod p {
fn f(a: [u32; 3]) -> u32 {
    let b: [u32; 3] = core::array::from_fn(|i| a[i] * 2);
    let s: u32 = b.iter().map(|&x| x + 1).sum();
    if b.iter().any(|&x| x > 5) { Some(s).map_or(0, |v| v ^ 1) } else { s }
}
pub fn fuzz_main() -> u64 {
    f([1, 2, 3]) as u64
}
}

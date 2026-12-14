// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// An iterator's map is lazy: `.take(1)` runs its closure once, but the replay mapped every element first, so the
// closure's effects ran four times (likewise before any/all, zip, rev, skip and a for loop's break). Now refused
// unless .sum() or .count() takes every element. Was: 401 (rustc: 101).
// expect: refused 15
mod p {
fn bump(n: &mut [u32; 1], i: u32) -> u32 {
    n[0] += 1;
    i
}
pub fn fuzz_main() -> u64 {
    let mut n = [0u32; 1];
    let c = (0..4u32).map(|i| bump(&mut n, i)).take(1).count();
    (n[0] as u64) * 100 + c as u64
}
}

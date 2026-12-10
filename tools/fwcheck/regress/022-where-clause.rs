// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// where clauses were skipped, so a generic T: Add was computed as u32. Now refused. Was: accepted-diff.
// expect: refused 7
mod p {
fn xf<T>(a: T, b: T) -> T where T: core::ops::Add<Output = T> { // OUT
    a + b
}
pub fn fuzz_main() -> u64 {
    xf::<u64>(5000000000, 7)
}
}

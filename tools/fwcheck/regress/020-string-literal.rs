// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// String literals: "abc".len() was 5 (the quotes counted). Now refused. Was: accepted-diff.
// expect: refused 8
mod p {
fn xf() -> usize {
    let s = "abc"; // OUT
    s.len()
}
pub fn fuzz_main() -> u64 {
    xf() as u64
}
}

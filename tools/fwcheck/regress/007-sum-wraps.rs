// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// iter().sum() wraps (overflow checks off); the checker's sum was unbounded. Was: mismatch.
// rustc: 884763263182;
mod p {

pub fn fuzz_main() -> u64 {
    let a = [u8::MAX, 200u8, 7u8];
    let s: u8 = a.iter().copied().sum();
    let t: u32 = a.iter().map(|&x| (x as u32) << 24).sum();
    (s as u64) ^ ((t as u64) << 8)
}
}

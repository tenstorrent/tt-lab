// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// A const generic inferred from an array argument (sum(a) for sum<const N>) was refused. Was: refused.
// rustc: 2;
mod p {
fn gsum<const N: usize>(a: [u32; N]) -> u32 {
    let mut s = 0u32;
    let mut i = 0;
    while i < N {
        s = s.wrapping_add(a[i]);
        i += 1;
    }
    s
}
pub fn fuzz_main() -> u64 {
    gsum([1, 2, u32::MAX]) as u64
}
}

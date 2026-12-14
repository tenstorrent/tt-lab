// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// An array repeat whose count is a const generic parameter (`[0u32; N]` in `fn f<const N: usize>`), line!(), and
// .fill() on a local array. Was: refused (each).
// rustc: 2703312;
mod p {

fn sum_n<const N: usize>(base: u32) -> u64 {
    let mut v = [0u32; N];
    for i in 0..N {
        v[i] = base + i as u32;
    }
    let mut s = 0u64;
    for x in v.iter() {
        s += *x as u64;
    }
    s
}
pub fn fuzz_main() -> u64 {
    let mut a = [7u32; 4];
    a.fill(3);
    let mut s = 0u64;
    for x in a.iter() {
        s += *x as u64;
    }
    s + sum_n::<3>(10) * 100 + (line!() as u64) * 100000
}
}

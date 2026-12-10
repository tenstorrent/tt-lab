// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Untyped closure parameters (|&x| in map/any, |i| in from_fn) had no type, so ! on one crashed. Was: crash.
// rustc: 72057593953911025;
mod p {

pub fn fuzz_main() -> u64 {
    let a = [3u16, 9, 0xff00];
    let s: u16 = a.iter().map(|&x| !x).sum();
    let b: [u8; 2] = core::array::from_fn(|i| !(i as u8));
    let c = Some(5u32).map(|v| !v).unwrap_or(0);
    (s as u64) ^ ((b[1] as u64) << 16) ^ ((c as u64) << 24)
}
}

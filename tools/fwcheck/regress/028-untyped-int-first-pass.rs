// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// An untyped integer local defaulted to i32 already in the inference pass, so an assignment's value was compiled
// expecting i32 and its i8 type was read back as i32. Was: mismatch.
// rustc: 18446744073709524429;
mod p {
pub fn fuzz_main() -> u64 {
    let mut v80 = (-17);
    if true {
        v80 %= (({ let mut c = 0u32; loop { c += 1; if c > 2 { break (-9i8); } } }) & 0x3f | 2);
    }
    v80 *= 3i8;
    (v80 as u64) ^ ((v80 * 9) as u64).rotate_left(9)
}
}

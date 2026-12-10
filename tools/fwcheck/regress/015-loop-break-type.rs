// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// A loop's break value had no type (! of the loop's value crashed). Was: crash.
// rustc: 65529;
mod p {

pub fn fuzz_main() -> u64 {
    let mut c = 0u32;
    let v = !(loop { c += 1; if c > 2 { break 6u16; } });
    v as u64
}
}

// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// A block-bodied match arm followed by an arm whose pattern starts with - parsed as a subtraction. Was: refused.
// rustc: 2;
mod p {

pub fn fuzz_main() -> u64 {
    let x: i32 = -5;
    let mut y = 0u64;
    match x {
        3 => {
            y = 1;
        }
        -5 => {
            y = 2;
        }
        _ => {}
    }
    y
}
}

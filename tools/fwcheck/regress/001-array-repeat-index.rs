// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// An array repeat indexed: `[x; 4][2]` compiled to Python `[x] * 4[2]` (precedence). Was: crash.
// rustc: 7; (fuzz seed 0 program 1, batch 10)
mod p1 {
type Al1 = u16;
const C2: Al1 = 7u16.rotate_left(0u32);
pub fn fuzz_main() -> u64 {
    let mut h: u64 = 0;
    if true {
        let v265: [u16; 1] = [[C2; 4][2]];
        h = v265[0] as u64;
    }
    h
}
}

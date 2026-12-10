// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// A closure assigning a captured variable (c += 2) failed in Python (UnboundLocalError), or silently left it unchanged. Now refused. Was: crash.
// expect: refused 9
mod p {
fn xf(x: u32) -> u32 {
    let mut c = x;
    let mut inc = || c += 2; // OUT
    inc();
    c
}
pub fn fuzz_main() -> u64 {
    xf(3) as u64
}
}

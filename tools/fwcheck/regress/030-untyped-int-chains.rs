// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Untyped integer locals typed only through another local or a later pass, a shadowing `let` of the same name, and
// `let b = a;` (one type for both): the inference missed them (i32 where rustc has u32/usize), which the type
// checks then refused. Was: refused (firmware groups.rs/layout.rs shapes) and a mismatch.
// rustc: 4194303998961704;
mod p {
fn take(x: usize) -> u64 { x as u64 }
fn f(k_tiles: u32) -> u64 {
    let mut k = 0;
    let mut n = 0u64;
    while k + 8 < k_tiles {
        k += 4;
        n += 1;
    }
    let mut row = 0;
    while row < 3u8 { row += 1; }
    let mut row = 0;
    while row < k_tiles { row += 5; }
    let a = 4000000000 - 1;
    let b = a;
    n ^ (k as u64) ^ ((row as u64) << 8) ^ take(b).rotate_left(20)
}
pub fn fuzz_main() -> u64 {
    f(37)
}
}

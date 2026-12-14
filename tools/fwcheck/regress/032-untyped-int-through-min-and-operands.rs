// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// An untyped integer local takes its type from `.min(x)` on it (`n.min(m)`: n is m's type) and from a later local
// computed from it (`let k = n % 2;` then a u32 use of k: n is u32 too), as rustc infers. Was: refused (i32 == u32).
// rustc: 4294967295;
mod p {

fn wait(k: u32) -> u64 { k as u64 }
pub fn fuzz_main() -> u64 {
    let (zl, hrl) = (3u32, 0u32);
    let npc = if zl > 0 { 2 } else { 1 };
    let navail = npc.min(hrl + 1);
    let mut acc = 0u64;
    for q in 0..npc {
        if q == hrl || q < navail {
            acc += 1 << q;
        }
    }
    let mut staged = 0;
    for _ in 0..5 {
        let k = staged % 2;
        acc += wait(k) * 100;
        staged += 1;
    }
    let w = staged - 6;
    acc + wait(w) - 201
}
}

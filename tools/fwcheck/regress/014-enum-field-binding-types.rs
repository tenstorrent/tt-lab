// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Fields bound by an enum variant pattern had no type (! crashed). Was: crash.
// rustc: 65531;
mod p {
#[derive(Clone, Copy)]
enum Ev { A { x: u16, y: i8 }, B }
pub fn fuzz_main() -> u64 {
    let e = Ev::A { x: 5, y: -2 };
    match e {
        Ev::A { x: a, y: b } => ((!a) as u64) ^ ((!b) as u64),
        Ev::B => 0,
    }
}
}

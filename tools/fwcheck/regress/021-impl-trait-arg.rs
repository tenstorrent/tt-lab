// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// impl Trait parameter types were accepted with the closure's result mis-typed, then refused. A closure parameter
// (`impl Fn(..)`) is accepted again, its calls typed from the declared signature. Was: accepted-diff.
// rustc: 63;
mod p {
fn xf(f: impl Fn(u32) -> u32) -> u32 {
    f(3)
}
pub fn fuzz_main() -> u64 {
    xf(|x| x + 60) as u64
}
}

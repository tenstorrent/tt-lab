// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// A false #[cfg(..)] on an impl block, a method, a `use` or a type alias was ignored, so the checker kept code rustc
// drops. Was: 3790.
// rustc: 1548;
mod p {
pub fn five() -> u64 { 5 }
pub fn seven() -> u64 { 7 }
#[cfg(not(any()))]
use self::five as pick;
#[cfg(any())]
use self::seven as pick;
#[cfg(not(any()))]
type W = u8;
#[cfg(any())]
type W = u32;
struct S;
#[cfg(not(any()))]
impl S { fn a(&self) -> u64 { 1 } }
#[cfg(any())]
impl S { fn a(&self) -> u64 { 3 } }
impl S {
    #[cfg(not(any()))]
    fn b(&self) -> u64 { 4 }
    #[cfg(any())]
    fn b(&self) -> u64 { 6 }
}
pub fn fuzz_main() -> u64 {
    let w: W = 200;
    S.a() * 1000 + pick() * 100 + S.b() * 10 + (w.wrapping_add(100) as u64 % 10) + (w.wrapping_add(100) as u64 / 10)
}
}

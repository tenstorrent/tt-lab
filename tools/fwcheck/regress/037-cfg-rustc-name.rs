// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// A cfg name rustc sets from the build (debug_assertions) was taken as unset, whatever the build did. Now refused, as
// are a cfg_attr applying a cfg and a cfg on a field, variant, parameter or as an inner attribute. Was: 7.
// expect: refused 9
mod p {

#[cfg(debug_assertions)]
fn f() -> u64 { 5 }
#[cfg(not(debug_assertions))]
fn f() -> u64 { 7 }
pub fn fuzz_main() -> u64 {
    f()
}
}

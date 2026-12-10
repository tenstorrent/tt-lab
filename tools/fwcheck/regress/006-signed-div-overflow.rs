// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// MIN / -1 panics in Rust whatever the overflow checks; it gave 2^31. Was: panic-rs.
// rustc: PANIC;
mod p {
fn d(a: i32, b: i32) -> i32 { a / b }
pub fn fuzz_main() -> u64 {
    d(i32::MIN, -1) as u64
}
}

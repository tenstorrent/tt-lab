// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// T::MIN / T::MAX / T::BITS for every integer type (only five were in a table). Was: refused.
// rustc: 18446744069414649740;
mod p {

pub fn fuzz_main() -> u64 {
    (i8::MIN as u64) ^ (u16::MAX as u64) ^ (i64::MIN as u64).rotate_left(3) ^ (u8::BITS as u64) ^ (usize::MAX as u64)
}
}

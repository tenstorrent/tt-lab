// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// array.map / Option::map results had no element type (a later ! crashed). Was: crash.
// rustc: 18446744065119616775;
mod p {

pub fn fuzz_main() -> u64 {
    let [x, y] = [7u32, 9].map(|k| k.count_ones() as u32);
    let o = Some(3u8).map(|v| v + 1);
    ((!x) as u64) ^ ((!y as u64) << 32) ^ (!o.unwrap_or(0)) as u64
}
}

// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// An `if` used as a statement whose blocks end in a call without a semicolon (`if a { f() } else { g() }`): the
// calls were dropped (their unit values unused), so the firmware's waits and writes written that way didn't run in
// the replay. Was: 0.
// rustc: 11;
mod p {

fn bump(n: &mut [u64; 1]) { n[0] += 1; }
fn other(n: &mut [u64; 1]) { n[0] += 10; }
pub fn fuzz_main() -> u64 {
    let mut n = [0u64; 1];
    let a = n[0] == 0;
    if a { bump(&mut n) } else { other(&mut n) }
    if !a { bump(&mut n) } else if a { other(&mut n) } else { bump(&mut n) }
    n[0]
}
}

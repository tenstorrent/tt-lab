// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// A #[cfg(..)] on a statement inside a function (a `let`, a block statement): a false one drops the statement, as
// rustc does. Was: 116 (every statement ran, whatever its cfg).
// rustc: 101;
mod p {

pub fn fuzz_main() -> u64 {
    let mut n = 1u64;
    #[cfg(any())]
    {
        n += 10;
    }
    #[cfg(not(any()))]
    {
        n += 100;
    }
    #[cfg(any())]
    let n = n + 5;
    n
}
}

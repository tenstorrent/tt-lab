// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

//! BRISC firmware for gpt-oss on Blackhole (entry.rs: `_start`, then `brisc_main`).
#![no_std]
#![deny(unsafe_code)] // allowed only in hw.rs (and where entry.rs and layout.rs give the linker code and symbols)

#[macro_use]
mod hw;
mod constants;
mod isa;
#[macro_use]
mod tensix;
#[path = "../../_out/fw/gen/sfpu.rs"]
mod sfpu;

mod attention;
mod entry;
mod gpt_oss;
mod groups;
mod layout;
mod matvec;
mod mesh;
mod moe;
mod noc;
mod norm;
mod passes;
mod prefill;
mod vocab;

mod profile {
    //! Stage cycles for --profile, in a PROFILE=1 build (the `profile` feature) only: elsewhere these are empty.
    use crate::constants::{TT_L1_PROFILE_MARK_ADDR, TT_L1_PROFILE_STAGE_ADDR, TT_PROFILE_STAGES};
    use crate::hw::{rd32, wall_clock, wr32};

    /// Zero every stage's count and start the clock.
    pub fn begin() {
        if !cfg!(feature = "profile") {
            return;
        }
        for stage in 0..TT_PROFILE_STAGES {
            wr32(TT_L1_PROFILE_STAGE_ADDR + stage * 4, 0);
        }
        wr32(TT_L1_PROFILE_MARK_ADDR, wall_clock());
    }

    /// Charge the cycles since the last mark to `stage`.
    #[inline(never)]
    pub fn stage(stage: u32) {
        if !cfg!(feature = "profile") {
            return;
        }
        let now = wall_clock();
        let slot = TT_L1_PROFILE_STAGE_ADDR + stage * 4;
        wr32(slot, rd32(slot).wrapping_add(now.wrapping_sub(rd32(TT_L1_PROFILE_MARK_ADDR))));
        wr32(TT_L1_PROFILE_MARK_ADDR, now);
    }
}

// A panic stops this tile: it loops. The images have no panic path (scripts check for core::panicking symbols).
#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {}
}

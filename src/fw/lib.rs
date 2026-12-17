// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

//! BRISC firmware for gpt-oss on Blackhole (`entry` below: `_start`, then `brisc_main`).
#![no_std]
#![deny(unsafe_code)] // allowed only in hw.rs (and where `entry` and layout.rs give the linker code and symbols)

#[macro_use]
mod hw;
mod constants;
mod isa;
#[macro_use]
mod tensix;
#[path = "../../_out/fw/gen/sfpu.rs"]
#[rustfmt::skip]
mod sfpu;

mod attention;
mod entry {
    //! The firmware's entry: `_start` (brisc.ld puts it at 0) zeroes .bss and calls `brisc_main`, the one-time setup,
    //! then the host's commands.
    use crate::attention;
    use crate::constants::*;
    use crate::gpt_oss;
    use crate::gpt_oss::norm::{SCALE_WEIGHT_REPLAY, SQUARES_REPLAY};
    use crate::hw::{fence, rd32, wr32};
    use crate::mesh;
    use crate::mesh::noc::{self, ATOMIC, NOC1_PEER, NOC1_WRITE, READ, WRITE, id};
    use crate::profile;
    use crate::sfpu;
    use crate::tensix::Tensix;

    /// Run once before the first command, from the matvec input's L1 (brisc.ld's .once), so it takes no image room.
    #[allow(unsafe_code)] // placed by the linker script, not called before .once is loaded
    #[unsafe(link_section = ".once")]
    #[inline(never)]
    fn hw_init() {
        let mut t = Tensix::init();
        // Resident replay bodies, recorded without executing or touching LRegs or Dst.
        t.record_replay::<SQUARES_REPLAY, { sfpu::SFPU_SQUARES_BODY_INSTRUCTION_COUNT }>();
        sfpu::sfpu_squares_body();
        t.record_replay::<SCALE_WEIGHT_REPLAY, { sfpu::SFPU_SCALE_WEIGHT_BODY_INSTRUCTION_COUNT }>();
        sfpu::sfpu_scale_weight_body();

        // Each command buffer keeps what doesn't change between its commands.
        let me = noc::own_coord();
        noc::enable_cmd_fifos(0);
        READ.wr(noc::TARG_ADDR_MID, 0);
        READ.wr(noc::RET_ADDR_MID, 0);
        READ.wr(noc::RET_ADDR_HI, me);
        READ.wr(noc::PACKET_TAG, 0);
        READ.wr(noc::CTRL, noc::CTRL_RD_NONPOSTED);
        WRITE.wr(noc::TARG_ADDR_MID, 0);
        WRITE.wr(noc::TARG_ADDR_HI, me);
        WRITE.wr(noc::RET_ADDR_MID, 0);
        WRITE.wr(noc::PACKET_TAG, 0);
        WRITE.wr(noc::CTRL, noc::CTRL_WR_NONPOSTED);
        // NoC 1's write buffer: only an expert pass's exchange post, on transaction ID 6.
        noc::enable_cmd_fifos(1);
        NOC1_WRITE.wr(noc::TARG_ADDR_MID, 0);
        NOC1_WRITE.wr(noc::TARG_ADDR_HI, noc::own_coord_on(1));
        NOC1_WRITE.wr(noc::PACKET_TAG, id::tag(id::EXCHANGE));
        NOC1_WRITE.wr(noc::CTRL, noc::CTRL_WR_NONPOSTED);
        // And its peer buffer, on ID 0: prefill's peer writes north, and the strip chain on one chip.
        NOC1_PEER.wr(noc::TARG_ADDR_MID, 0);
        NOC1_PEER.wr(noc::TARG_ADDR_HI, noc::own_coord_on(1));
        NOC1_PEER.wr(noc::RET_ADDR_MID, 0);
        NOC1_PEER.wr(noc::PACKET_TAG, 0);
        NOC1_PEER.wr(noc::CTRL, noc::CTRL_WR_NONPOSTED);
        // The atomic buffer: this tile's arrival at a peer (mesh's barriers retarget only the tile).
        ATOMIC.wr(noc::TARG_ADDR_MID, 0);
        ATOMIC.wr(noc::RET_ADDR_LO, TT_L1_ATOMIC_RESULT_ADDR);
        ATOMIC.wr(noc::RET_ADDR_MID, 0);
        ATOMIC.wr(noc::RET_ADDR_HI, me);
        ATOMIC.wr(noc::PACKET_TAG, 0);
        ATOMIC.wr(noc::CTRL, noc::CTRL_AT_POSTED);
        ATOMIC.wr(noc::AT_DATA, 1);
        let arrival = TT_L1_ALLGATHER_ARRIVE_ADDR + mesh::peer_index() * 4;
        ATOMIC.wr(noc::TARG_ADDR_LO, arrival);
        ATOMIC.wr(noc::AT_LEN_BE, noc::AT_INCR_GET | ((arrival >> 2) & 3));
        noc::reg_wr(0, noc::COUNTER_CLEAR, 0xFFFF);
    }

    // The boot jump at 0 (brisc.ld keeps .text.boot first and asserts it is one jump); the TRISCs released into the
    // park loop below rather than held in reset (a TRISC in reset never clock-gates, and keeps the instruction thread's
    // clock running too); then the stack and .bss: a firmware load writes only text and data, so static variables
    // would otherwise start with whatever the previous image left in L1. A tile no shard uses gets only the bytes below
    // TT_PARK_END and a zero word there: its BRISC parks the TRISCs, then waits (silicon) or holds itself in reset
    // (ttsim: TT_BOOT_SOFT_RESET_ADDR).
    #[allow(unsafe_code)]
    mod boot {
        core::arch::global_asm!(
            ".section .text.boot, \"ax\"",
            ".global _start",
            "_start:",
            "    j 3f",
            ".section .text.park, \"ax\"",
            "3:",
            "    li t0, 0xFFB12000",
            "    la t1, 5f",
            "    sw t1, 0x228(t0)", // TRISC0_RESET_PC
            "    sw t1, 0x22C(t0)", // TRISC1_RESET_PC
            "    sw t1, 0x230(t0)", // TRISC2_RESET_PC
            "    li t1, 7",
            "    sw t1, 0x234(t0)", // TRISC_RESET_PC_OVERRIDE
            "    lw t1, {boot_soft_reset}(zero)",
            "    sw t1, 0x1B0(t0)", // SOFT_RESET_0: NCRISC held (TT_BOOT_SOFT_RESET_ADDR)
            "    lw t1, {park_end}(zero)",
            "    bnez t1, 6f",
            "4:",
            "    j 4b",
            // Blocks forever on a read of this TRISC's PC buffer, which nothing writes. The clock gates only once
            // the icache is idle, which takes a non-branch instruction after the load.
            "5:",
            "    lui t0, 0xFFE80",
            "    lw t0, 0(t0)",
            "    nop",
            "7:",
            "    j 7b",
            ".section .text.start, \"ax\"",
            "6:",
            "    li sp, 0xFFB02000",
            "    la t0, __bss_start",
            "    la t1, __bss_end",
            "1:",
            "    bgeu t0, t1, 2f",
            "    sw zero, 0(t0)",
            "    addi t0, t0, 4",
            "    j 1b",
            "2:",
            "    call brisc_main",
            "4:",
            "    j 4b",
            park_end = const crate::constants::TT_PARK_END,
            boot_soft_reset = const crate::constants::TT_BOOT_SOFT_RESET_ADDR,
        );
    }

    #[allow(unsafe_code)] // the name _start calls
    #[unsafe(no_mangle)]
    pub extern "C" fn brisc_main() -> ! {
        hw_init();
        // A helper tile serves its shard and stays out of the shards' barriers. It writes no tile's matvec input: only
        // its shard's partial save and done word, after a task the shard sends once past this barrier.
        if mesh::shard_index() >= TT_MAX_GLOBAL_SHARDS {
            attention::helper();
        }
        // Peers gather into the matvec input, where hw_init's code is: none starts a command before every one left it.
        mesh::barrier();
        loop {
            while rd32(TT_L1_GO_ADDR) == 0 {
                fence();
            }
            let command = rd32(TT_L1_COMMAND_ADDR);
            if command != TT_COMMAND_TOKEN && command != TT_COMMAND_PREFILL {
                wr32(TT_L1_GO_ADDR, 0);
                wr32(TT_L1_SENTINEL_ADDR, 0xBAD0_0000 | command);
                continue;
            }
            let position = rd32(TT_L1_LAYER_POSITION_ADDR);
            let layer_count = rd32(TT_L1_LAYER_COUNT_ADDR);
            let flags = rd32(TT_L1_TOKEN_FLAGS_ADDR);
            profile::begin();
            if command == TT_COMMAND_TOKEN {
                gpt_oss::token(rd32(TT_L1_TOKEN_INDEX_ADDR), position, layer_count, flags);
            } else {
                gpt_oss::prefill(position, rd32(TT_L1_PREFILL_COUNT_ADDR), layer_count, flags);
            }
            // Clear before the barrier: the host can post the next command as soon as shard 0 reports completion,
            // while another shard is still leaving it.
            wr32(TT_L1_GO_ADDR, 0);
            fence();
            mesh::barrier();
            mesh::exchange_across_chips(0, 0, 0, 0, 1);
            profile::stage(TT_PROFILE_COMPLETION);
            if mesh::shard_index() == 0 {
                wr32(TT_L1_SENTINEL_ADDR, TT_SENTINEL_TOKEN);
            }
        }
    }
}
mod gpt_oss;
mod layout;
mod matvec;
mod mesh;
mod moe;
mod prefill;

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

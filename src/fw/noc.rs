// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

//! The NoC's command buffers, from this tile's BRISC: reads into L1, writes from it, atomic increments, and the
//! waits on each. NoC 0 does every read; NoC 1 carries local peer writes and the exchange's posts.
use crate::hw::{NOC0_BASE, NOC_INSTANCE_OFFSET, rd32, wr32};

pub const TARG_ADDR_LO: u32 = 0x000;
pub const TARG_ADDR_MID: u32 = 0x004;
pub const TARG_ADDR_HI: u32 = 0x008;
pub const RET_ADDR_LO: u32 = 0x00C;
pub const RET_ADDR_MID: u32 = 0x010;
pub const RET_ADDR_HI: u32 = 0x014;
pub const PACKET_TAG: u32 = 0x018;
pub const CTRL: u32 = 0x01C;
pub const AT_LEN_BE: u32 = 0x020;
pub const AT_DATA: u32 = 0x028;
pub const CMD_CTRL: u32 = 0x040;
pub const CMD_BUF_AVAIL: u32 = 0x064;
pub const ID_LOGICAL: u32 = 0x148;
pub const NIU_CFG_0: u32 = 0x100;
pub const COUNTER_CLEAR: u32 = 0x060;
pub const COUNTER_BASE: u32 = 0x200;
pub const MST_REQS_OUTSTANDING_ID0: u32 = 16;
const CMD_BUF_OFFSET: u32 = 0x800;

pub const CTRL_RD_NONPOSTED: u32 = 0x2090; // static VC 1
pub const CTRL_WR_NONPOSTED: u32 = 0x12;
pub const CTRL_AT_POSTED: u32 = 0x01;
pub const AT_INCR_GET: u32 = 0x107C; // NOC_AT_WRAP(31) | NOC_AT_INS_INCR_GET
/// CMD_BUF_AVAIL when every command buffer's FIFO is empty: 16 free entries in each.
pub const FIFOS_EMPTY: u32 = 0x1010_1010;

/// A tile's NoC coordinate: its column (x) in bits 0-5, its row (y) in bits 6-11.
pub const fn coord(x: u32, y: u32) -> u32 {
    x | y << 6
}

pub const fn column(coord: u32) -> u32 {
    coord & 63
}

pub const fn row(coord: u32) -> u32 {
    coord >> 6
}

/// The tile in column `x` of `coord`'s row.
pub const fn in_column(coord: u32, x: u32) -> u32 {
    coord & !63 | x
}

/// The PCIe tile's NoC coordinate: reads of host memory go to it.
pub const PCIE_COORD: u32 = coord(19, 24);

/// A command buffer of one NoC: reads use 0 on NoC 0, writes 1, atomics 2; NoC 1's peer writes use its 0.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct CmdBuf {
    pub noc: u32,
    pub buf: u32,
}

pub const READ: CmdBuf = CmdBuf { noc: 0, buf: 0 };
pub const WRITE: CmdBuf = CmdBuf { noc: 0, buf: 1 };
pub const ATOMIC: CmdBuf = CmdBuf { noc: 0, buf: 2 };
pub const NOC1_PEER: CmdBuf = CmdBuf { noc: 1, buf: 0 };
pub const NOC1_WRITE: CmdBuf = CmdBuf { noc: 1, buf: 1 };

/// Transaction ID roles: each wait waits on exactly one role's transactions.
pub mod id {
    pub const BLOCKING: u32 = 0;
    pub const SECOND: u32 = 1;
    pub const AHEAD: u32 = 2;
    pub const PASS_INPUTS: u32 = 4;
    pub const EXCHANGE: u32 = 6;

    /// PACKET_TAG's value for a command under transaction ID `id`.
    pub const fn tag(id: u32) -> u32 {
        id << 10
    }
}

#[inline(always)]
pub fn reg_wr(noc: u32, offset: u32, value: u32) {
    wr32(NOC0_BASE + noc * NOC_INSTANCE_OFFSET + offset, value);
}

#[inline(always)]
pub fn reg_rd(noc: u32, offset: u32) -> u32 {
    rd32(NOC0_BASE + noc * NOC_INSTANCE_OFFSET + offset)
}

impl CmdBuf {
    #[inline(always)]
    pub fn wr(self, reg: u32, value: u32) {
        reg_wr(self.noc, self.buf * CMD_BUF_OFFSET + reg, value);
    }

    /// Start the programmed command, once its FIFO has room (a trigger into a full FIFO is dropped).
    #[inline(always)]
    pub fn trigger(self) {
        while (reg_rd(self.noc, CMD_BUF_AVAIL) >> (8 * self.buf)) & 0xFF == 0 {}
        self.wr(CMD_CTRL, 1);
    }

    /// The buffer has handed its command to the NoC (its registers may be reprogrammed; the source may not yet be
    /// read).
    #[inline(always)]
    pub fn wait_accepted(self) {
        while reg_rd(self.noc, self.buf * CMD_BUF_OFFSET + CMD_CTRL) != 0 {}
    }
}

/// Turn on `noc`'s command buffer FIFOs (once, before the first command).
#[inline(always)]
pub fn enable_cmd_fifos(noc: u32) {
    reg_wr(noc, NIU_CFG_0, reg_rd(noc, NIU_CFG_0) | 1 << 16);
}

/// This tile's NoC coordinate (on NoC 0).
#[inline(always)]
pub fn own_coord() -> u32 {
    own_coord_on(0)
}

/// This tile's coordinate as NoC `noc` numbers it (NoC 1 numbers the grid from the other corner).
#[inline(always)]
pub fn own_coord_on(noc: u32) -> u32 {
    reg_rd(noc, ID_LOGICAL) & 0xFFF
}

/// Every transaction issued under `id` on `noc` has completed.
#[inline(always)]
pub fn wait_id(id: u32, noc: u32) {
    // Every command buffer's FIFO empty first: a command still queued there isn't counted yet.
    while reg_rd(noc, CMD_BUF_AVAIL) != FIFOS_EMPTY {}
    while reg_rd(noc, COUNTER_BASE + (MST_REQS_OUTSTANDING_ID0 + id) * 4) & 0xFF != 0 {}
}

/// Read `size` bytes at (`src_coord`, `src_addr`) into this tile's L1 at `dst_addr` under transaction `id`.
#[inline(always)]
pub fn read_async(id: u32, src_coord: u32, src_addr: u32, dst_addr: u32, size: u32) {
    READ.wr(TARG_ADDR_LO, src_addr);
    READ.wr(TARG_ADDR_HI, src_coord);
    READ.wr(RET_ADDR_LO, dst_addr);
    READ.wr(PACKET_TAG, id::tag(id));
    READ.wr(AT_LEN_BE, size);
    READ.trigger();
}

/// Write `size` bytes from this tile's L1 at `src_addr` to (`dst_coord`, `dst_addr`). Unless `queued`, wait until
/// the command buffer has accepted it.
#[inline(always)]
pub fn write_async(dst_coord: u32, dst_addr: u32, src_addr: u32, size: u32, queued: bool) {
    WRITE.wr(TARG_ADDR_LO, src_addr);
    WRITE.wr(RET_ADDR_LO, dst_addr);
    WRITE.wr(RET_ADDR_HI, dst_coord);
    WRITE.wr(AT_LEN_BE, size);
    WRITE.trigger();
    if !queued {
        WRITE.wait_accepted();
    }
}

/// A write to a 64-bit address (host memory or a peer's BAR). MID goes back to zero after acceptance: other writes
/// assume it.
#[inline(never)]
pub fn write_wide_async(dst_coord: u32, dst_addr: u64, src_addr: u32, size: u32) {
    WRITE.wr(RET_ADDR_MID, (dst_addr >> 32) as u32);
    write_async(dst_coord, dst_addr as u32, src_addr, size, false);
    WRITE.wr(RET_ADDR_MID, 0);
}

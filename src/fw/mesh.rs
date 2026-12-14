// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

//! The shards of a mapping and what they do together: barriers, gathers among a chip's peers, and the exchange
//! across chips through each chip's couriers. Every shard of a chip runs the same collectives in the same order.
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};

use crate::constants::*;
use crate::hw::{Vol, at, fence, fence_l1, rd32, wait_reached, wr32};
use crate::mesh::noc::{NOC1_PEER, NOC1_WRITE, WRITE, id};

/// Shards in this image's mapping, local peers (shards on one chip) and chips.
pub const SHARDS: u32 = if cfg!(feature = "shards32") { 32 } else { 8 };
pub const PEERS: u32 = if SHARDS < TT_MAX_SHARDS { SHARDS } else { TT_MAX_SHARDS };
const CHIPS: u32 = SHARDS / PEERS;
const _: () = assert!(TT_MAX_SHARDS - 1 <= 16); // a batch of arrivals fits a 16-entry command FIFO

/// This tile's index among all shards (a helper tile's is past TT_MAX_GLOBAL_SHARDS).
pub fn shard_index() -> u32 {
    rd32(TT_L1_SHARD_INDEX_ADDR)
}

/// This tile's index among its chip's peers.
pub fn peer_index() -> u32 {
    rd32(TT_L1_PEER_INDEX_ADDR)
}

/// A local peer's NoC coordinate.
pub fn peer_coord(peer: u32) -> u32 {
    rd32(TT_L1_SHARD_COORD_ADDR + peer * 4)
}

/// During a prefill command across chips, gathers and fan-outs among all peers send half their writes north on NoC 1
/// (the shorter way round the column); set by prefill, cleared once every peer write is waited for.
pub static PEER_NORTH: AtomicBool = AtomicBool::new(false);

/// Which exchange this is, in the span's top byte: an expert pass's expert + 1 (set by its caller), else 0.
pub static EXCHANGE_TAG: AtomicU32 = AtomicU32::new(0);

fn peer_north() -> bool {
    SHARDS > PEERS && PEER_NORTH.load(Relaxed)
}

/// One arrival at `dst_coord`'s slot for this tile (its own slot: an early next arrival can't stand in for a late
/// peer). The atomic command buffer keeps everything but the target from the last setup.
fn arrive(dst_coord: u32) {
    noc::ATOMIC.wr(noc::TARG_ADDR_HI, dst_coord);
    noc::ATOMIC.trigger();
}

/// Each peer in first..first + count but this one has arrived once more. Targets advance independently of observed
/// arrivals and persist across commands.
fn wait_arrivals(first: u32, count: u32) {
    noc::ATOMIC.wait_accepted();
    let me = peer_index();
    for peer in first..first + count {
        if peer != me {
            let at = TT_L1_ALLGATHER_TARGET_ADDR + peer * 4;
            let target = rd32(at).wrapping_add(1);
            wr32(at, target);
            wait_reached(TT_L1_ALLGATHER_ARRIVE_ADDR + peer * 4, target);
        }
    }
}

/// North on NoC 1 if that is the shorter way to `coord` (more than half the column's rows south, counting around
/// the NoC's ring).
#[inline(never)]
fn peer_write_north(coord: u32, addr: u32, src: u32, size: u32) -> bool {
    const COLUMN_ROWS: i32 = 12;
    let mut dy = noc::row(coord) as i32 - noc::row(noc::own_coord()) as i32;
    if dy < 0 {
        dy += COLUMN_ROWS;
    }
    if dy <= COLUMN_ROWS / 2 {
        return false;
    }
    NOC1_PEER.wr(noc::TARG_ADDR_LO, src);
    NOC1_PEER.wr(noc::RET_ADDR_LO, addr);
    NOC1_PEER.wr(noc::RET_ADDR_HI, coord);
    NOC1_PEER.wr(noc::AT_LEN_BE, size);
    NOC1_PEER.trigger();
    true
}

/// A queued write to a local peer, from `src` to `addr` there; `all`: part of a gather or fan-out among every peer
/// (the only writes that may go north). `peer_writes_wait` covers it.
fn peer_write(coord: u32, addr: u32, src: u32, size: u32, all: bool) {
    if !(peer_north() && all && peer_write_north(coord, addr, src, size)) {
        noc::write_async(coord, addr, src, size, true);
    }
}

/// Every peer write so far has landed.
pub fn peer_writes_wait() {
    WRITE.wait_accepted();
    noc::wait_id(id::BLOCKING, 0);
    if peer_north() {
        noc::wait_noc1();
    }
}

/// [offset, offset + bytes) of the buffer at `base` to the other peers in first..first + count, unwaited.
#[inline(never)]
pub fn group_send(base: u32, offset: u32, bytes: u32, first: u32, count: u32) {
    let me = peer_index();
    for peer in first..first + count {
        let mut done = 0;
        while done < bytes && peer != me {
            let at = base + offset + done;
            let size = (bytes - done).min(TT_NOC_MAX_BULK_BYTES);
            peer_write(peer_coord(peer), at, at, size, count == PEERS);
            done += TT_NOC_MAX_BULK_BYTES;
        }
    }
}

/// This shard's range (if any) to peers first..first + count, then a barrier among them: every local peer, or the
/// four shards of a shared KV head.
#[inline(never)]
pub fn group_range(base: u32, offset: u32, bytes: u32, first: u32, count: u32) {
    if bytes != 0 {
        group_send(base, offset, bytes, first, count);
        peer_writes_wait();
    }
    let me = peer_index();
    for peer in first..first + count {
        if peer != me {
            arrive(peer_coord(peer));
        }
    }
    wait_arrivals(first, count);
}

/// The writes in flight landed, then a barrier among peers first..first + count.
#[inline(never)]
pub fn group_barrier(first: u32, count: u32) {
    peer_writes_wait();
    group_range(0, 0, 0, first, count);
}

/// Every local peer has reached this barrier.
#[inline(never)]
pub fn barrier() {
    group_range(0, 0, 0, 0, PEERS);
}

/// This shard's [offset, offset + bytes) of the buffer at `base`, gathered on every peer.
#[inline(never)]
pub fn allgather(base: u32, offset: u32, bytes: u32) {
    group_range(base, offset, bytes, 0, PEERS);
}

/// Pieces at base + piece * stride + offset[piece], bytes[piece] long, to local peers 0..targets; then the barrier
/// among all of them.
#[inline(never)]
pub fn allgather_strided(base: u32, stride: u32, offset: &[u32], bytes: &[u32], targets: u32) {
    let me = peer_index();
    for peer in 0..targets {
        if peer != me {
            let coord = peer_coord(peer);
            for (piece, (&off, &size)) in offset.iter().zip(bytes).enumerate() {
                let at = base + piece as u32 * stride + off;
                peer_write(coord, at, at, size, targets == PEERS);
            }
        }
    }
    peer_writes_wait();
    barrier();
}

/// The PCIe exchange block (the host's configure_mesh sets it up): courier p of a chip sends to chip c + p + 1 and
/// receives from c - p - 1, modulo the chip count.
#[repr(C)]
pub struct PcieExchange {
    send_lo: Vol<u32>,
    send_hi: Vol<u32>,
    source_lo: Vol<u32>,
    source_hi: Vol<u32>,
    coord: Vol<u32>,
    sequence: Vol<u32>,
    tag: Vol<u32>,
    reserved: Vol<u32>,
    in_offset: Vol<u32>,
    in_bytes: Vol<u32>,
    in_sequence: Vol<u32>,
    ready: Vol<u32>,
    out_offset: Vol<u32>,
    out_bytes: Vol<u32>,
    out_sequence: Vol<u32>,
    out_ready: Vol<u32>,
}
const _: () = assert!(size_of::<PcieExchange>() == 64);

impl PcieExchange {
    fn get() -> &'static PcieExchange {
        at(TT_PCIE_EXCHANGE_ADDR)
    }

    /// The peer chip's view of this block: its address through the PCIe window.
    fn send(&self) -> u64 {
        ((self.send_hi.get() as u64) << 32) | self.send_lo.get() as u64
    }

    fn source(&self) -> u64 {
        ((self.source_hi.get() as u64) << 32) | self.source_lo.get() as u64
    }

    /// The same word of the block on the far chip.
    fn far(window: u64, word: &Vol<u32>) -> u64 {
        window + word.addr() as u64
    }
}

/// Prefill's expert passes send each piece to its owner tile on every peer instead of to the peer.
#[repr(C)]
pub struct ExchangeOwners {
    pub column: [u32; TT_PREFILL_PASS_GROUPS_MAX as usize], // the owner's column on every peer (0: the peer itself)
    pub base: [u32; TT_PREFILL_PASS_GROUPS_MAX as usize],   // where the piece goes there
}

/// NoC 1's queued write of a post (its write buffer: the exchange's own, nothing else uses it).
fn post_noc1(dst_coord: u32, dst_addr: u64, src_addr: u32, size: u32) {
    NOC1_WRITE.wr(noc::TARG_ADDR_LO, src_addr);
    NOC1_WRITE.wr(noc::RET_ADDR_LO, dst_addr as u32);
    NOC1_WRITE.wr(noc::RET_ADDR_MID, (dst_addr >> 32) as u32);
    NOC1_WRITE.wr(noc::RET_ADDR_HI, dst_coord);
    NOC1_WRITE.wr(noc::AT_LEN_BE, size);
    NOC1_WRITE.trigger();
}

fn is_courier() -> bool {
    peer_index() + 1 < CHIPS
}

/// An exchange's first half: a courier posts the chip's pieces (base + piece * stride + offset, bytes each) to its
/// peer chip's stage and their span, on ID 6 (nothing else waits on it), without waiting. Prefill's expert passes
/// post on NoC 1 (`noc` 1), queued, to their own stage.
pub fn exchange_send(base: u32, offset: u32, bytes: u32, stride: u32, pieces: u32, stage: u32, noc: u32) {
    if CHIPS == 1 {
        return;
    }
    let state = PcieExchange::get();
    let seq = state.sequence.get().wrapping_add(1);
    state.sequence.set(seq);
    if !is_courier() {
        return;
    }
    let send = state.send();
    wait_reached(state.ready.addr(), seq.wrapping_sub(1));
    let tag = if bytes != 0 { EXCHANGE_TAG.load(Relaxed) } else { 0xFF };
    state.tag.set(tag);
    state.out_offset.set(offset);
    state.out_bytes.set(tag << 24 | bytes);
    fence_l1();
    let span = PcieExchange::far(send, &state.in_offset);
    let out = state.out_offset.addr();
    let count = if bytes != 0 { pieces } else { 0 };
    if noc != 0 {
        for piece in 0..count {
            post_noc1(state.coord.get(), send + (stage + piece * bytes) as u64, base + piece * stride + offset, bytes);
        }
        post_noc1(state.coord.get(), span, out, 8);
        return;
    }
    WRITE.wr(noc::PACKET_TAG, id::tag(id::EXCHANGE));
    for piece in 0..count {
        noc::write_wide_async(
            state.coord.get(),
            send + (stage + piece * bytes) as u64,
            base + piece * stride + offset,
            bytes,
        );
    }
    noc::write_wide_async(state.coord.get(), span, out, 8);
    WRITE.wr(noc::PACKET_TAG, 0);
}

/// An exchange's second half: a courier publishes its posts once they've drained, waits for the other chip's,
/// checks they are the same exchange, fans them out to the peers (or, with `owners`, piece p to peer p % 8 only, at
/// base + p / 8 * stride; with `tiles`, to each piece's owner tile), releases its stage, and every peer ends with the
/// barrier.
pub fn exchange_finish(
    base: u32,
    stride: u32,
    pieces: u32,
    owners: bool,
    stage: u32,
    tiles: Option<&ExchangeOwners>,
    noc: u32,
) {
    if CHIPS == 1 {
        return;
    }
    let state = PcieExchange::get();
    let seq = state.sequence.get();
    let courier = is_courier();
    if courier {
        let send = state.send();
        // Drain payload and span before publishing the sequence to the same PCIe peer.
        noc::wait_id(id::EXCHANGE, noc);
        let fence_addr = PcieExchange::far(send, &state.in_offset);
        noc::READ.wr(noc::TARG_ADDR_MID, (fence_addr >> 32) as u32);
        noc::read_async(id::BLOCKING, state.coord.get(), fence_addr as u32, state.out_offset.addr(), 4);
        noc::wait_id(id::BLOCKING, 0);
        noc::READ.wr(noc::TARG_ADDR_MID, 0);
        state.out_sequence.set(seq);
        fence_l1();
        noc::write_wide_async(
            state.coord.get(),
            PcieExchange::far(send, &state.in_sequence),
            state.out_sequence.addr(),
            4,
        );
        wait_reached(state.in_sequence.addr(), seq);
        fence();
        let in_offset = state.in_offset.get();
        let in_bytes = state.in_bytes.get() & 0xFF_FFFF;
        if state.in_bytes.get() >> 24 != state.tag.get() {
            wr32(TT_L1_SENTINEL_ADDR, 0xBADE_0000 | (state.in_bytes.get() >> 24) << 8 | state.tag.get());
            #[allow(clippy::empty_loop)]
            loop {}
        }
        if in_bytes != 0 {
            for peer in 0..PEERS {
                let coord = peer_coord(peer);
                if let Some(tiles) = tiles {
                    for (piece, (&column, &dst)) in (0..pieces).zip(tiles.column.iter().zip(&tiles.base)) {
                        let tile = if column != 0 { noc::in_column(coord, column) } else { coord };
                        noc::write_async(tile, dst + in_offset, stage + piece * in_bytes, in_bytes, false);
                    }
                    continue;
                }
                for piece in 0..pieces {
                    if !owners || piece % PEERS == peer {
                        let slot = if owners { piece / PEERS } else { piece };
                        peer_write(
                            coord,
                            base + slot * stride + in_offset,
                            stage + piece * in_bytes,
                            in_bytes,
                            !owners,
                        );
                    }
                }
            }
        }
        peer_writes_wait();
        state.out_ready.set(seq);
        fence_l1();
        noc::write_wide_async(
            state.coord.get(),
            PcieExchange::far(state.source(), &state.ready),
            state.out_ready.addr(),
            4,
        );
    }
    // All remote contributions are visible before any peer leaves. Ready delivery overlaps this barrier, but its
    // source word must be drained before the next exchange can reuse it.
    barrier();
    if courier {
        noc::wait_id(id::BLOCKING, 0);
    }
}

/// Both halves of an exchange at once, through the PCIe stage: pieces at base + piece * stride + offset, `bytes`
/// each, to every chip's peers (with no bytes, a barrier across chips).
#[inline(never)]
pub fn exchange_across_chips(base: u32, offset: u32, bytes: u32, stride: u32, pieces: u32) {
    exchange_send(base, offset, bytes, stride, pieces, TT_PCIE_STAGE_ADDR, 0);
    exchange_finish(base, stride, pieces, false, TT_PCIE_STAGE_ADDR, None, 0);
}

// How the model's vectors and matrices split across shards (the host's are tt_backend.rs's).
/// Gate/up rows: single row blocks (22 or 23 a shard); SwiGLU handles partial groups.
#[inline(always)]
pub const fn hidden_block_bound(index: u32, shards: u32) -> u32 {
    TT_DIM_ROW_BLOCKS * index / shards
}

/// The residual's blocks: whole SFPU groups (four blocks) on one chip; 32-way stripes need single row blocks for
/// balance.
#[inline(always)]
pub const fn residual_block_bound(index: u32, shards: u32) -> u32 {
    if shards > TT_MAX_SHARDS {
        return hidden_block_bound(index, shards);
    }
    (TT_DIM_ROW_BLOCKS / 4) * index / shards * 4
}

/// The first residual element shard `shard` of `shards` owns, and how many.
#[inline(always)]
pub const fn residual_first(shard: u32, shards: u32) -> u32 {
    residual_block_bound(shard, shards) * TT_MVMUL_TILE_DIM
}

#[inline(always)]
pub const fn residual_elements(shard: u32, shards: u32) -> u32 {
    (residual_block_bound(shard + 1, shards) - residual_block_bound(shard, shards)) * TT_MVMUL_TILE_DIM
}

pub mod noc {
    //! The NoC's command buffers, from this tile's BRISC: reads into L1, writes from it, atomic increments, and the
    //! waits on each. NoC 0 does every read; NoC 1 carries local peer writes and the exchange's posts.
    use crate::hw::{NOC_INSTANCE_OFFSET, NOC0_BASE, rd32, wr32};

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
        pub const BIAS: u32 = 5;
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

    /// Write `size` bytes from this tile's L1 at `src_addr` to (`dst_coord`, `dst_addr`) on NoC 1 (NOC1_PEER, ID 0),
    /// queued. `wait_noc1` covers it.
    #[inline(always)]
    pub fn write_noc1(dst_coord: u32, dst_addr: u32, src_addr: u32, size: u32) {
        NOC1_PEER.wr(TARG_ADDR_LO, src_addr);
        NOC1_PEER.wr(RET_ADDR_LO, dst_addr);
        NOC1_PEER.wr(RET_ADDR_HI, dst_coord);
        NOC1_PEER.wr(AT_LEN_BE, size);
        NOC1_PEER.trigger();
    }

    /// Every NOC1_PEER write so far has completed (not the exchange's posts, which NOC1_WRITE queues on ID 6).
    #[inline(never)]
    pub fn wait_noc1() {
        while reg_rd(1, NOC1_PEER.buf * CMD_BUF_OFFSET + CMD_CTRL) != 0 || reg_rd(1, CMD_BUF_AVAIL) & 0xFF != 0x10 {}
        while reg_rd(1, COUNTER_BASE + (MST_REQS_OUTSTANDING_ID0 + id::BLOCKING) * 4) & 0xFF != 0 {}
    }

    /// A write to a 64-bit address (host memory or a peer's BAR). MID goes back to zero after acceptance: other writes
    /// assume it.
    #[inline(never)]
    pub fn write_wide_async(dst_coord: u32, dst_addr: u64, src_addr: u32, size: u32) {
        WRITE.wr(RET_ADDR_MID, (dst_addr >> 32) as u32);
        write_async(dst_coord, dst_addr as u32, src_addr, size, false);
        WRITE.wr(RET_ADDR_MID, 0);
    }
}

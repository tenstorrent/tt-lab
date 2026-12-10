// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

//! Token groups: one weight strip against up to TT_MVMUL_ROWS_MAX (32 in an expert pass) tokens' inputs, eight a
//! group. A group's inputs are BF16 rows interleaved by token: row k of slot s at k * TT_MVMUL_GROUP_ROW_BYTES + s *
//! 32, so that four K rows of all eight tokens unpack into one SrcB bank and each MVMUL multiplies eight tokens at
//! once (decode's matvec multiplies one, broadcast). Group g is at input_base + g * columns * TT_MVMUL_GROUP_ROW_BYTES
//! / 16; token t's outputs go where decode's would, from outputs[t]. Each token's products, their order and the
//! replica fold are decode's, so its outputs are bit-identical to running it alone. A slot past the token count holds
//! stale values, which only its own (never packed) outputs read.
//!
//! Strip chains (prefill expert passes on three or more tiles of a shard's group): BFP8 strips come from the tile
//! before in the chain (TT_L1_CHAIN_UP_ADDR; the shard reads them from DRAM) and, unless this tile is the last, go on
//! to the tile after (TT_L1_CHAIN_DOWN_ADDR). Each link counts the strips it carried and, beside the count, the
//! receiver's buffer its next strip goes into, each strip the next of the three. The buffer isn't the count % 3:
//! 2^32 isn't a multiple of 3, so across the count's wrap the two ends would pick different buffers. A strip is sent
//! on once the tile after has consumed the strip three before (TT_L1_CHAIN_CONSUMED_ADDR); its arrival count
//! (TT_L1_CHAIN_ARRIVED_ADDR there) follows once the write is acked (ID 0; the shard's chained strip reads use IDs 2
//! and 3, so these waits don't wait for them), after this tile's own use of it.
use core::sync::atomic::{AtomicU32, Ordering::Relaxed};

use crate::constants::*;
use crate::hw::{At, cfg, push, rd32, wait_reached, wr32};
use crate::isa::*;
use crate::matvec::{Ahead, Dram, read_strip};
use crate::noc::{self, id};
use crate::tensix::{self, *};

/// A matvec's tokens: their inputs' token groups, and each one's output (a pack base).
pub struct Tokens<'a> {
    pub input_base: u32,
    pub outputs: &'a [u32],
    /// BFP8 weights: four output blocks a tile this far apart (128: contiguous).
    pub bfp8_tile_bytes: u32,
}

impl Tokens<'_> {
    fn count(&self) -> u32 {
        self.outputs.len() as u32
    }

    /// The bytes between consecutive tokens' outputs when they are evenly spaced (and fit the packer's destination Y
    /// stride), else 0. A token's output is then packed one L1 row on from the one before, with no base change
    /// between.
    fn output_stride(&self) -> u32 {
        let o = self.outputs;
        let stride = if o.len() > 1 { o.at(1).wrapping_sub(*o.at(0)) } else { 16 };
        if stride == 0 || stride >= 0x1_0000 || stride % 16 != 0 {
            return 0;
        }
        let mut later = o.iter().skip(1).zip(o.iter().skip(2));
        if later.any(|(&a, &b)| b.wrapping_sub(a) != stride) { 0 } else { stride }
    }
}

/// Where a BFP8 matvec's strips come from and go (an expert pass on three or more tiles of a group).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Chain {
    /// From DRAM, read by this tile.
    Off,
    /// From the tile before (or DRAM, on the shard), on to the tile after.
    On,
    /// From the tile before; this tile ends the chain.
    Last,
}

/// The chain's links' counts and their receivers' next buffers: up (what this tile received) and down (what it sent
/// on). They carry over from pass to pass.
static UP: AtomicU32 = AtomicU32::new(0);
static UP_SLOT: AtomicU32 = AtomicU32::new(0);
static DOWN: AtomicU32 = AtomicU32::new(0);
static DOWN_SLOT: AtomicU32 = AtomicU32::new(0);

/// A word to the next or previous tile of the chain, from its own source word, once this tile's writes are acked.
fn chain_signal(coord: u32, addr: u32, src: u32, value: u32) {
    noc::wait_id(id::BLOCKING, 0);
    wr32(src, value);
    while rd32(src) != value {}
    noc::write_async(coord, addr, src, 4, false);
}

/// Blocks first_block.. (block_count of them) of a matvec over `weight` (`columns` wide) for every token: BFP8
/// outputs into SwiGLU-layout tiles (tokens.bfp8_tile_bytes apart), BF16 ones output_block_bytes apart. `ahead`: the
/// first strips already read under ID 2 on (into staging buffers ahead.buffer.., as the loop would read them), the
/// bias with the first (passes::expert_ahead). `chain`: BFP8 strips along the pass's strip chain.
#[allow(clippy::too_many_arguments)]
pub fn dram(m: &mut Matvec<'_>, weight: Dram, columns: u32, first_block: u32, block_count: u32, tokens: &Tokens,
            output_block_bytes: u32, ahead: Ahead, chain: Chain) {
    let bfp8 = m.weights() == Format::Bfp8;
    let (bytes, stage_base) =
        if bfp8 { (TT_BFP8_STRIP_BYTES, TT_BFP8_STAGE_L1_ADDR) } else { (columns * 32, TT_BF16_STAGE_L1_ADDR) };
    let chained = bfp8 && chain != Chain::Off;
    // The neighbors' coordinates (0: none; the shard has no tile before).
    let up = if chained { rd32(TT_L1_CHAIN_UP_ADDR) } else { 0 };
    let down = if chained && chain != Chain::Last { rd32(TT_L1_CHAIN_DOWN_ADDR) } else { 0 };
    let first_up = UP.load(Relaxed);
    let first_down = DOWN.load(Relaxed);
    let mut buffer = if up != 0 { UP_SLOT.load(Relaxed) } else { ahead.buffer };
    let mut down_slot = DOWN_SLOT.load(Relaxed);
    let stride = tokens.output_stride();
    let mut groups = m.token_groups(tokens.input_base, columns, output_block_bytes, stride, tokens.count());
    // A chain's shard reads its strips under IDs 2 and 3, so the chain's waits for its writes (ID 0) don't wait for
    // them; the bias reads (ID 0) are waited for before the first strip, as ID 0's first wait does otherwise. Strips
    // read ahead continue under the IDs they started on.
    let read_ids = if down != 0 || ahead.count != 0 { id::AHEAD } else { id::BLOCKING };
    let slot = |n: u32| if buffer + n < 3 { buffer + n } else { buffer + n - 3 };
    let mut block = ahead.count;
    while up == 0 && block < 2 && block < block_count {
        read_strip(weight, block * bytes, bytes, stage_base + slot(block) * bytes, read_ids + block);
        block += 1;
    }
    for block in 0..block_count {
        let read_id = read_ids + (block & 1);
        let strip = first_up.wrapping_add(block);
        let sent = first_down.wrapping_add(block);
        if up != 0 {
            wait_reached(TT_L1_CHAIN_ARRIVED_ADDR, strip.wrapping_add(1));
        } else {
            noc::wait_id(read_id, 0);
        }
        if chained && block == 0 && ahead.count == 0 {
            noc::wait_id(id::BLOCKING, 0);
        }
        let spare = if buffer + 2 >= 3 { buffer + 2 - 3 } else { buffer + 2 };
        if down != 0 {
            wait_reached(TT_L1_CHAIN_CONSUMED_ADDR, sent.wrapping_sub(2));
            let src = stage_base + buffer * bytes;
            let dst = stage_base + down_slot * bytes;
            let mut done = 0;
            while done < bytes {
                noc::write_async(down, dst + done, src + done, (bytes - done).min(TT_NOC_MAX_BULK_BYTES), false);
                done += TT_NOC_MAX_BULK_BYTES;
            }
        }
        if up == 0 && block + 2 < block_count {
            read_strip(weight, (block + 2) * bytes, bytes, stage_base + spare * bytes, read_id);
        }
        let row = first_block + block;
        let output = if bfp8 { (row / 4) * tokens.bfp8_tile_bytes + (row & 3) * 32 } else { block * output_block_bytes };
        // Done before BRISC reuses the staging buffer.
        groups.block(stage_base + buffer * bytes, tokens.outputs, output).wait();
        if down != 0 {
            chain_signal(down, TT_L1_CHAIN_ARRIVED_ADDR, TT_L1_CHAIN_ARRIVED_SRC_ADDR, sent.wrapping_add(1));
        }
        if up != 0 {
            chain_signal(up, TT_L1_CHAIN_CONSUMED_ADDR, TT_L1_CHAIN_CONSUMED_SRC_ADDR, strip.wrapping_add(1));
        }
        buffer = if buffer == 2 { 0 } else { buffer + 1 };
        down_slot = if down_slot == 2 { 0 } else { down_slot + 1 };
    }
    if up != 0 {
        UP.store(first_up.wrapping_add(block_count), Relaxed);
        UP_SLOT.store(buffer, Relaxed);
    }
    if down != 0 {
        DOWN.store(first_down.wrapping_add(block_count), Relaxed);
        DOWN_SLOT.store(down_slot, Relaxed);
    }
    groups.end();
}

/// A BF16 vector of `rows` 16-value rows (at most 256) into slot `slot` of a token group, through Dst: an unpack of
/// the whole vector, then one pack per row, each starting a new L1 row.
#[inline(never)]
pub fn store_slot(src: u32, rows: u32, group_base: u32, slot: u32) {
    math_pack_config(Format::Bf16, Format::Bf16, Format::Bf16, false);
    pack_config(false, false, false);
    unpack0_config(Format::Bf16, 64, 1, 0, false, true);
    unpack0_destination(64);
    set_base(Base::Unpack0, src);
    set_base(Base::Pack, group_base + slot * 32);
    pack_source_y_stride(32);
    cfg(14, TT_MVMUL_GROUP_ROW_BYTES << 16); // packer destination Y stride: one group row
    push(SetAdc { adcs: ADC_UNPACK0, channel: Channel::Ch1, dim: Dim::X, value: rows * TT_MVMUL_TILE_DIM - 1 });
    tti!(SetAdc { adcs: ADC_UNPACK0, channel: Channel::Ch0, dim: Dim::Z, value: 0 });
    tti!(SetAdc { adcs: ADC_UNPACK0, channel: Channel::Ch1, dim: Dim::Y, value: 0 });
    tti!(Unpacr::A);
    tti!(StallWait { stall: STALL_PACK, wait: WAIT_UNPACK0 });
    for _ in 0..rows {
        tti!(Pacr { addr_mod: 3, rows: 1, last: true, ..Pacr::ALL }); // next Dst row, next L1 row
    }
    tti!(SetAdcXy { adcs: ADC_PACK, ch1_y: 0, ch1_x: 0, ch0_y: 0, ch0_x: 0, set: CH0_Y | CH1_Y });
    tensix::wait(WAIT_PACK);
    cfg(14, 0);
    unpack0_destination(16); // as the matvecs leave it, which SwiGLU's unpacks rely on
    tti!(SetAdcXx { adcs: ADC_UNPACK0, x_end: 63, x_start: 0 });
}

/// Rows first..first + count of the BF16 vectors at `src` into slots 0.. of a token group, the pack continuing at
/// its current L1 row: each vector into Dst in 8-row chunks, slot s of chunk c at Dst row c * 64 + (s / 4) * 32 +
/// (s % 4) * 8, then per group row two PACRs that each read that row of four slots, their read interfaces 8 Dst rows
/// apart.
fn gather_rows(src: &[u32], first: u32, count: u32) {
    const CHUNK_ROWS: u32 = 64;
    let chunks = count.div_ceil(8);
    tti!(StallWait { stall: STALL_UNPACK, wait: WAIT_PACK }); // the previous rows' packs have read Dst
    for (s, &vector) in (0..).zip(src) {
        // Each vector from its own base (the source ADCs count 256-byte units in 8 bits), once the previous one's
        // unpacks are done with it.
        tti!(StallWait { stall: STALL_THCON, wait: WAIT_UNPACK0 });
        set_base_pipelined(Base::Unpack0, vector + first * 32);
        tti!(SetAdc { adcs: ADC_UNPACK0, channel: Channel::Ch0, dim: Dim::Y, value: 0 });
        push(SetAdc { adcs: ADC_UNPACK0, channel: Channel::Ch1, dim: Dim::Y, value: 2 * ((s / 4) * 32 + (s % 4) * 8) });
        tti!(SetAdc { adcs: ADC_UNPACK0, channel: Channel::Ch1, dim: Dim::Z, value: 0 });
        for _ in 0..chunks {
            tti!(Unpacr { ch0_y: 1, ch1_z: 1, ..Unpacr::A }); // source Y +1 chunk, destination Z +1
        }
    }
    tti!(StallWait { stall: STALL_PACK, wait: WAIT_UNPACK0 });
    for c in 0..chunks {
        let n = (count - c * 8).min(8);
        push(SetAdc { adcs: ADC_PACK, channel: Channel::Ch0, dim: Dim::Y, value: c * CHUNK_ROWS });
        for j in 0..n {
            // The row's first four slots, then (Dst rows 32 on) its last four, one group row.
            tti!(Pacr { strided: true, rows: 15, ..Pacr::ALL });
            push(SetAdc { adcs: ADC_PACK, channel: Channel::Ch0, dim: Dim::Y, value: c * CHUNK_ROWS + 32 + j });
            tti!(Pacr { addr_mod: 3, strided: true, rows: 15, last: true });
            push(SetAdc { adcs: ADC_PACK, channel: Channel::Ch0, dim: Dim::Y, value: c * CHUNK_ROWS + j + 1 });
        }
    }
}

/// The BF16 vectors at `src` (2 or more) of `columns` values into slots 0.. of a token group at group_base, all at
/// once (gather_rows), up to 96 rows at a time (Dst holds 768 rows of them). A slot past them gets stale Dst rows,
/// which only its own (unused) outputs read.
pub fn store_gather(src: &[u32], group_base: u32, columns: u32) {
    let rows = columns / TT_MVMUL_TILE_DIM;
    math_pack_config(Format::Bf16, Format::Bf16, Format::Bf16, false);
    pack_config(false, false, false);
    unpack0_config(Format::Bf16, 128, 1, 0, false, true);
    unpack0_destination(128);
    set_base(Base::Pack, group_base);
    pack_source_y_stride(32);
    cfg(14, TT_MVMUL_GROUP_ROW_BYTES << 16); // packer destination Y stride: one group row
    cfg(57, 64 * 32); // unpack0 destination Z stride: one chunk of Dst rows
    tti!(SetAdcXx { adcs: ADC_UNPACK0, x_end: 127, x_start: 0 });
    tti!(SetAdc { adcs: ADC_PACK, channel: Channel::Ch1, dim: Dim::Y, value: 0 });
    let mut first = 0;
    while first < rows {
        gather_rows(src, first, (rows - first).min(96));
        first += 96;
    }
    tti!(SetAdcXy { adcs: ADC_PACK, ch1_y: 0, ch1_x: 0, ch0_y: 0, ch0_x: 0, set: CH0_Y | CH1_Y });
    tti!(SetAdc { adcs: ADC_UNPACK0, channel: Channel::Ch0, dim: Dim::Y, value: 0 });
    tti!(SetAdc { adcs: ADC_UNPACK0, channel: Channel::Ch1, dim: Dim::Z, value: 0 });
    tti!(SetAdc { adcs: ADC_UNPACK0, channel: Channel::Ch1, dim: Dim::Y, value: 0 });
    tensix::wait(WAIT_PACK);
    cfg(14, 0);
    cfg(57, 0);
    unpack0_destination(16); // as the matvecs leave it, which SwiGLU's unpacks rely on
    tti!(SetAdcXx { adcs: ADC_UNPACK0, x_end: 63, x_start: 0 });
}

// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

//! Attention: Q, K and V for a token, RoPE, the cache row write, and online softmax over the cache on the Tensix
//! (scores on the Matrix Unit, maxima, exponentials and sums on the SFPU, P.V on the Matrix Unit; the softmax state
//! stays in Dst for a pass). Across chips a full-attention layer's cache is spread over its KV head group (a quarter
//! a shard), and a decode shard's helper tile attends the second half of its quarter; the quarters' results are
//! combined per head.
use core::sync::atomic::{AtomicU32, Ordering::Relaxed};

use crate::constants::*;
use crate::gpt_oss::norm;
use crate::hw::{
    At, Rows, bf16_to_f32, cfg, div, exp_approx, fence, fence_l1, fma, push, rd16, rd32, rd32_at, rdf, recip_approx,
    rem, wait_equal, wait_reached, wr32, wr32_at, wrf,
};
use crate::isa::*;
use crate::layout::LayerDesc;
use crate::layout::task::Kind;
use crate::matvec::{self, Ahead, Dram, Next};
use crate::mesh::noc::{self, id};
use crate::mesh::{self, PEERS, SHARDS, residual_block_bound};
use crate::profile;
use crate::sfpu;
use crate::tensix::{self, *};

/// A full-attention layer's cache holds every position; a sliding-window layer's is a ring of
/// TT_GPT_OSS_SLIDING_WINDOW rows (position p in row p & mask). Either way a token attends rows 0..count in order.
pub const FULL_CACHE_MASK: u32 = !0;
pub const RING_CACHE_MASK: u32 = TT_GPT_OSS_SLIDING_WINDOW - 1;
const GROUP: u32 = TT_GPT_OSS_QUERY_GROUP; // query heads a KV head; rows go through the Matrix Unit eight at a time
pub const KEY_TILES: u32 = TT_GPT_OSS_HEAD_SIZE / TT_MVMUL_TILE_DIM;
pub const CHUNK_BLOCKS: u32 = TT_ATTENTION_SCORE_CHUNK_TOKENS / TT_ATTENTION_BLOCK_TOKENS;
/// One block's FP32 values for eight rows (scores, or a statistics block).
const BLOCK_VALUES: u32 = GROUP * TT_ATTENTION_BLOCK_TOKENS;
/// A spread cache's quarter q holds piece q's positions, in runs of this many.
const QUARTER_RUN: u32 = TT_KV_SPREAD_BLOCKS * TT_ATTENTION_BLOCK_TOKENS;
// Dst rows: a second group's scores, the output after two groups' scores (per 16 dimensions, one row a head), then
// the softmax state: the maxima the exp reads, the corrections, the even columns' sums of P, and each eight rows'
// statistics block (maxima and denominators) for the whole pass.
const PAIR_ROW: u32 = CHUNK_BLOCKS * GROUP;
const OUTPUT_ROW: u32 = 2 * PAIR_ROW;
const MAXIMUM_ROW: u32 = OUTPUT_ROW + KEY_TILES * GROUP;
const ALPHA_ROW: u32 = MAXIMUM_ROW + GROUP;
const LANES_ROW: u32 = ALPHA_ROW + GROUP;
const STATS_ROW: u32 = LANES_ROW + GROUP;
const OUTPUT_ROWS: u32 = KEY_TILES * GROUP;
/// A pass's running output in L1 between chunks (and a quarter's result: then eight rows' maxima and denominators
/// follow).
const PARTIAL_OUTPUT_BYTES: u32 = OUTPUT_ROWS * TT_MVMUL_TILE_DIM * 4;
const ROWS_MAX: usize = TT_ATTENTION_ROWS_MAX as usize;

const _: () = {
    assert!(TT_GPT_OSS_SLIDING_WINDOW & RING_CACHE_MASK == 0);
    assert!(TT_GPT_OSS_SLIDING_WINDOW <= TT_ATTENTION_SCORE_CHUNK_TOKENS);
    assert!(TT_GPT_OSS_SLIDING_WINDOW % TT_ATTENTION_BLOCK_TOKENS == 0);
    assert!(TT_ATTENTION_SCORE_CHUNK_TOKENS % TT_ATTENTION_BLOCK_TOKENS == 0);
    assert!(KEY_TILES == 4 && GROUP == 8 && TT_GPT_OSS_HEAD_SIZE == 64);
    assert!(TT_ATTENTION_BLOCK_TOKENS * TT_ATTENTION_SCORE_STRIDE_BYTES == BLOCK_VALUES * 4);
    assert!(STATS_ROW + TT_ATTENTION_ROWS_MAX <= 512);
    assert!(TT_ATTENTION_PARTIAL_BYTES == PARTIAL_OUTPUT_BYTES + 2 * GROUP * 4);
    assert!(CHUNK_BLOCKS < 128);
};

/// Attention blocks (TT_ATTENTION_BLOCK_TOKENS positions each) covering `tokens` positions.
pub fn block_count(tokens: u32) -> u32 {
    tokens.div_ceil(TT_ATTENTION_BLOCK_TOKENS)
}

/// Where a layer keeps its keys and values: each piece holds its blocks' keys, then their values value_offset bytes
/// on. Cache block b is in piece (b / TT_KV_SPREAD_BLOCKS) % pieces.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct KvCache {
    pub piece: [Dram; TT_KV_MAX_PIECES as usize],
    pub value_offset: u32,
    pub pieces: u32,
}

impl KvCache {
    #[inline(never)]
    pub fn of(desc: &LayerDesc) -> KvCache {
        let pieces = desc.cache_pieces.get();
        let mut piece = [Dram { coord: 0, addr: 0 }; TT_KV_MAX_PIECES as usize];
        for (p, words) in piece.iter_mut().zip(&desc.cache).take(pieces as usize) {
            *p = words.get();
        }
        KvCache { piece, value_offset: desc.cache_value_offset.get(), pieces }
    }

    /// Cache block `block`'s piece, its index there, and how many blocks from it on are consecutive in the piece.
    pub fn block(&self, block: u32) -> (u32, u32, u32) {
        if self.pieces == 1 {
            return (0, block, !0);
        }
        let offset = block % TT_KV_SPREAD_BLOCKS;
        let piece = rem(block / TT_KV_SPREAD_BLOCKS, self.pieces);
        (
            piece,
            div(block, TT_KV_SPREAD_BLOCKS * self.pieces) * TT_KV_SPREAD_BLOCKS + offset,
            TT_KV_SPREAD_BLOCKS - offset,
        )
    }
}

/// Quarter `quarter`'s positions among positions 0..count (all of them with one piece).
fn quarter_rows(count: u32, quarter: u32, quarters: u32) -> u32 {
    if quarters == 1 {
        return count;
    }
    let round = QUARTER_RUN * quarters;
    let rest = rem(count, round);
    let first = quarter * QUARTER_RUN;
    let tail = rest.saturating_sub(first);
    div(count, round) * QUARTER_RUN + tail.min(QUARTER_RUN)
}

/// A decode shard's helper takes part of its quarter only past this many runs (8 by default: 512 positions; below,
/// the hand-off and the larger combine cost more than the helper saves).
fn helper_runs() -> u32 {
    rd32(TT_L1_HELPER_RUNS_ADDR)
}

/// The shard's half of a quarter's `rows` positions: the first ceil(runs / 2) runs once the helper takes part.
fn first_half_rows(rows: u32) -> u32 {
    if rows <= helper_runs() * QUARTER_RUN {
        return rows;
    }
    rows.div_ceil(2 * QUARTER_RUN) * QUARTER_RUN
}

/// Quarter `quarter`'s blocks first_block.. of the keys (values = 0) or values (values = cache.value_offset) to
/// `dst`, under transaction `read_id` (the caller waits). A quarter's blocks are consecutive in its piece.
#[inline(never)]
pub fn load_blocks(cache: &KvCache, values: u32, quarter: u32, first_block: u32, blocks: u32, dst: u32, read_id: u32) {
    matvec::read_strip(
        *cache.piece.at(quarter),
        values + first_block * TT_ATTENTION_KEY_BLOCK_BYTES,
        blocks * TT_ATTENTION_KEY_BLOCK_BYTES,
        dst,
        read_id,
    );
}

/// Rows go through the Matrix Unit eight at a time; each eight rows have their own query faces.
pub const fn faces(row: u32) -> u32 {
    TT_ATTENTION_QUERY_FACE_L1_ADDR + row / GROUP * TT_ATTENTION_QUERY_FACE_BYTES
}

/// SrcB of the scores: per 16 dimensions, eight queries (scaled by RoPE), one row each; `heads` consecutive query
/// heads of the BF16 queries at `query` go to rows first.. Each 16-dimension slice is loaded whole before it is
/// stored, so the loads overlap.
pub fn stage_query_faces(query: u32, faces: u32, first: u32, heads: u32) {
    const ROW_PAIRS: u32 = TT_MVMUL_TILE_DIM / 2;
    fence(); // BRISC reads queries the packer and NoC wrote
    for head in 0..heads {
        for tile in 0..KEY_TILES {
            let slice = query + (head * (TT_GPT_OSS_HEAD_SIZE / 2) + tile * ROW_PAIRS) * 4;
            let row = faces + ((tile * GROUP + first + head) * ROW_PAIRS) * 4;
            const { assert!(ROW_PAIRS == 8) };
            let mut pairs = [0u32; 8];
            unroll8!(I => { pairs[I as usize] = rd32_at(slice, I); });
            unroll8!(I => { wr32_at(row, I, pairs[I as usize]); });
        }
    }
    fence_l1(); // the unpacker reads the staged queries
}

/// The scores' setup for one group of eight rows, or two (`groups`: the second's staged query faces right after the
/// first's, so one unpack puts both in a SrcB bank, rows 0-31 and 32-63).
/// A prefill batch's query faces staged by the Tensix, as stage_query_faces stages them (faces_begin, faces_row for
/// each row, faces_end): each piece's row of queries (its heads' 16-value slices in order) unpacked into Dst rows
/// head * KEY_TILES + slice, then one single-row pack per head and slice to face row slice * GROUP + head (the pack's
/// destination Y steps a slice's face rows, Z a head). BRISC copying them was 800 cycles a row.
pub fn faces_begin() {
    tensix::wait(WAIT_UNPACK0 | WAIT_FPU | WAIT_SFPU | WAIT_PACK); // the configuration changes under no work
    math_pack_config(Format::Bf16, Format::Bf16, Format::Bf16, false);
    pack_config(false, false, false);
    unpack0_config(Format::Bf16, 128, 1, 0, false, true);
    unpack0_destination(128);
    pack_source_y_stride(32);
    cfg(14, (GROUP * TT_MVMUL_TILE_DIM * 2) << 16); // packer destination Y stride: a slice's face rows
    cfg(15, TT_MVMUL_TILE_DIM * 2); // packer destination Z stride: one face row, the next head
    cfg(57, 8 * TT_MVMUL_TILE_DIM * 2); // unpack0 destination Z stride: a 128-value unpack's 8 Dst rows
    tti!(SetAdcXx { adcs: ADC_UNPACK0, x_end: 127, x_start: 0 });
}

/// A row's faces at `faces` from its pieces' queries at query + piece * stride, `piece_heads` heads each.
pub fn faces_row(query: u32, stride: u32, pieces: u32, piece_heads: u32, faces: u32) {
    const { assert!(TT_GPT_OSS_HEAD_SIZE == 128 / 2) }; // two heads a 128-value unpack
    tti!(StallWait { stall: STALL_UNPACK, wait: WAIT_PACK }); // the previous row's packs have read Dst
    for p in 0..pieces {
        tti!(StallWait { stall: STALL_THCON, wait: WAIT_UNPACK0 });
        set_base_pipelined(Base::Unpack0, query + p * stride);
        tti!(SetAdc { adcs: ADC_UNPACK0, channel: Channel::Ch0, dim: Dim::Y, value: 0 });
        push(SetAdc { adcs: ADC_UNPACK0, channel: Channel::Ch1, dim: Dim::Y, value: 2 * p * piece_heads * KEY_TILES });
        tti!(SetAdc { adcs: ADC_UNPACK0, channel: Channel::Ch1, dim: Dim::Z, value: 0 });
        for _ in 0..piece_heads / 2 {
            tti!(Unpacr { ch0_y: 1, ch1_z: 1, ..Unpacr::A }); // source +256 bytes, destination +8 Dst rows
        }
    }
    tti!(StallWait { stall: STALL_THCON, wait: WAIT_PACK });
    set_base_pipelined(Base::Pack, faces);
    tti!(StallWait { stall: STALL_PACK, wait: WAIT_UNPACK0 });
    tti!(SetAdc { adcs: ADC_PACK, channel: Channel::Ch0, dim: Dim::Y, value: 0 });
    for head in 0..pieces * piece_heads {
        push(SetAdc { adcs: ADC_PACK, channel: Channel::Ch1, dim: Dim::Z, value: head });
        tti!(SetAdc { adcs: ADC_PACK, channel: Channel::Ch1, dim: Dim::Y, value: 0 });
        for _ in 0..KEY_TILES {
            tti!(Pacr { addr_mod: 3, rows: 1, last: true, ..Pacr::ALL }); // next Dst row, next slice
        }
    }
}

/// The faces are in L1 for the passes, and the configuration as the matvecs leave it.
pub fn faces_end() {
    tensix::wait(WAIT_PACK);
    tti!(SetAdcXy { adcs: ADC_PACK, ch1_y: 0, ch1_x: 0, ch0_y: 0, ch0_x: 0, set: CH0_Y | CH1_Y });
    tti!(SetAdc { adcs: ADC_PACK, channel: Channel::Ch1, dim: Dim::Z, value: 0 });
    tti!(SetAdc { adcs: ADC_UNPACK0, channel: Channel::Ch0, dim: Dim::Y, value: 0 });
    tti!(SetAdc { adcs: ADC_UNPACK0, channel: Channel::Ch1, dim: Dim::Z, value: 0 });
    tti!(SetAdc { adcs: ADC_UNPACK0, channel: Channel::Ch1, dim: Dim::Y, value: 0 });
    tensix::wait(WAIT_UNPACK0 | WAIT_PACK);
    cfg(14, 0);
    cfg(15, 0);
    cfg(57, 0);
    unpack0_destination(16); // as the matvecs leave it, which SwiGLU's unpacks rely on
    tti!(SetAdcXx { adcs: ADC_UNPACK0, x_end: 63, x_start: 0 });
}

fn scores_setup(faces: u32, groups: u32) {
    math_pack_config(Format::Bf16, Format::Bf16, Format::Fp32, true);
    pack_config(true, true, false);
    pack_source_y_stride(64);
    unpack0_config(Format::Bf16, 16, 16, CHUNK_BLOCKS * KEY_TILES, true, false);
    unpack0_destination(16);
    unpack1_descriptor(Format::Bf16, groups * KEY_TILES * GROUP * TT_MVMUL_TILE_DIM);
    set_base(Base::Unpack0, TT_ATTENTION_KEY_CHUNK_L1_ADDR);
    set_base(Base::Unpack1, faces);
    set_base(Base::Pack, TT_ATTENTION_SCORE_L1_ADDR);
    tti!(SetAdcXx { adcs: ADC_UNPACK0, x_end: KEY_TILES * TT_ATTENTION_KEY_FACE_BYTES / 2 - 1, x_start: 0 });
    push(SetAdcXx { adcs: ADC_UNPACK1, x_end: groups * KEY_TILES * GROUP * TT_MVMUL_TILE_DIM - 1, x_start: 0 });
}

/// Puts back hw_init's unpacker 1 descriptor and X bounds, and the counters the SFPU passes use.
fn matrix_end() {
    unpack1_descriptor(Format::Bf16, 4 * TT_MVMUL_B_STRIDE_BYTES / 2);
    tti!(SetAdcXx { adcs: ADC_UNPACK1, x_end: 63, x_start: 0 });
    tensix::reset_state();
}

/// One fidelity phase of a block's scores: per 16 dimensions (SrcA rows 16 apart, SrcB rows 8 apart; AddrMod 3),
/// the block's 16 positions against the group's 8 queries, into the block's 8 Dst rows. The last MVMUL rewinds SrcA
/// and SrcB and steps the phase (AddrMod 4) or, after phase 3, releases both banks, clears the phase and moves Dst on
/// to the next block (AddrMod 6).
#[inline(always)]
fn scores_phase<const PHASE: u32>() {
    const { assert!(PHASE <= 3) };
    tti!(MvMul { flip: FLIP_NONE, broadcast_srcb_row: false, addr_mod: 3, dst_row: 0 });
    tti!(MvMul { flip: FLIP_NONE, broadcast_srcb_row: false, addr_mod: 3, dst_row: 0 });
    tti!(MvMul { flip: FLIP_NONE, broadcast_srcb_row: false, addr_mod: 3, dst_row: 0 });
    if PHASE < 3 {
        tti!(MvMul { flip: FLIP_NONE, broadcast_srcb_row: false, addr_mod: 4, dst_row: 0 });
    } else {
        tti!(MvMul { flip: FLIP_SRCA | FLIP_SRCB, broadcast_srcb_row: false, addr_mod: 6, dst_row: 0 });
    }
}

/// The same phase for two groups from one SrcB bank, their MVMULs alternating over two Dst row sets: the first
/// group's (Dst 8 b) step SrcB on to the second's same 16 dimensions (AddrMod 0, borrowed: SrcB +32), the second's
/// (Dst PAIR_ROW + 8 b) to the next SrcA rows and the first's next 16 dimensions (AddrMod 5, borrowed: SrcA +16,
/// SrcB +40, wrapping). Each Dst row gets one group's products in scores_phase's order.
#[inline(always)]
fn scores_phase_pair<const PHASE: u32>() {
    const { assert!(PHASE <= 3) };
    tti!(MvMul { flip: FLIP_NONE, broadcast_srcb_row: false, addr_mod: 0, dst_row: 0 });
    tti!(MvMul { flip: FLIP_NONE, broadcast_srcb_row: false, addr_mod: 5, dst_row: PAIR_ROW });
    tti!(MvMul { flip: FLIP_NONE, broadcast_srcb_row: false, addr_mod: 0, dst_row: 0 });
    tti!(MvMul { flip: FLIP_NONE, broadcast_srcb_row: false, addr_mod: 5, dst_row: PAIR_ROW });
    tti!(MvMul { flip: FLIP_NONE, broadcast_srcb_row: false, addr_mod: 0, dst_row: 0 });
    tti!(MvMul { flip: FLIP_NONE, broadcast_srcb_row: false, addr_mod: 5, dst_row: PAIR_ROW });
    tti!(MvMul { flip: FLIP_NONE, broadcast_srcb_row: false, addr_mod: 0, dst_row: 0 });
    if PHASE < 3 {
        tti!(MvMul { flip: FLIP_NONE, broadcast_srcb_row: false, addr_mod: 4, dst_row: PAIR_ROW });
    } else {
        tti!(MvMul { flip: FLIP_SRCA | FLIP_SRCB, broadcast_srcb_row: false, addr_mod: 6, dst_row: PAIR_ROW });
    }
}

/// Scores of a chunk's blocks into Dst rows 8 b.. for one group, or two (`PAIR`: the second's from PAIR_ROW, each
/// block's keys unpacked once for both); four phases make every BF16 x BF16 product exact.
fn scores_chunk<const PAIR: bool>(blocks: u32) {
    tensix::wait(WAIT_SFPU); // the previous chunk's SFPU work is done with Dst and the counters
    tensix::reset_state();
    // Clear only the score rows, 16 at a time: the running output rows hold earlier chunks' P.V.
    let mut face = 0;
    while face * 16 < blocks * GROUP {
        push(ZeroAcc { mode: ZeroMode::Face, dst_32b: true, revert: false, addr_mod: 0, index: face });
        if PAIR {
            push(ZeroAcc {
                mode: ZeroMode::Face,
                dst_32b: true,
                revert: false,
                addr_mod: 0,
                index: PAIR_ROW / 16 + face,
            });
        }
        face += 1;
    }
    if PAIR {
        set_addr_mod!(0, AddrMod { srcb_incr: 32, ..AddrMod::NONE });
        set_addr_mod!(5, AddrMod { srca_incr: 16, srcb_incr: 40, ..AddrMod::NONE });
    }
    for _ in 0..blocks {
        tti!(Unpacr { flip_src: true, ..Unpacr::A });
        tti!(IncAdcZw { adcs: ADC_UNPACK0, ch1_w: 0, ch1_z: 0, ch0_w: 0, ch0_z: KEY_TILES });
        tti!(Unpacr { flip_src: true, ..Unpacr::B });
        if PAIR {
            scores_phase_pair::<0>();
            scores_phase_pair::<1>();
            scores_phase_pair::<2>();
            scores_phase_pair::<3>();
        } else {
            scores_phase::<0>();
            scores_phase::<1>();
            scores_phase::<2>();
            scores_phase::<3>();
        }
    }
    if PAIR {
        set_addr_mod!(0, AddrMod::NONE);
        set_addr_mod!(5, AddrMod { srca_incr: 16, ..AddrMod::NONE });
    }
}

/// Once the Matrix Unit is done, the maxima take in the first `full_blocks` of a group's scores from Dst row `base`.
/// A chunk with blocks past those (a pass's last) also goes to L1, one FP32 row of 16 positions a head, for
/// scores_partial. A second group's pack follows the first group's P.V, so it sets the packer up again.
fn scores_maxima(base: u32, full_blocks: u32, blocks: u32) {
    if full_blocks < blocks {
        if base != 0 {
            math_pack_config(Format::Bf16, Format::Bf16, Format::Fp32, true);
            pack_config(true, true, false);
            pack_source_y_stride(64);
            set_base(Base::Pack, TT_ATTENTION_SCORE_L1_ADDR);
            push(SetAdc { adcs: ADC_PACK, channel: Channel::Ch0, dim: Dim::Y, value: base });
        }
        tti!(StallWait { stall: STALL_PACK, wait: WAIT_FPU });
        pack_row_groups(blocks * GROUP / 4, true);
    } else {
        tti!(StallWait { stall: STALL_SFPU, wait: WAIT_FPU });
    }
    tti!(RESET_DST_RWC); // the Matrix Unit is done; Dst RWC back to row 0 for the SFPU
    for block in 0..full_blocks {
        sfpu::sfpu_attention_max_block(base + block * GROUP);
    }
}

/// Blocks first_block..blocks of the scores from Dst row `base`, past what the maxima took in: each row's positions
/// past its `remaining` get the lowest score (so softmax gives them P = 0), and the scores go back to Dst (BRISC
/// masks the packer's copy, the unpacker reads it back) for the maxima.
#[inline(never)]
fn scores_partial(remaining: &[u32; GROUP as usize], first_block: u32, blocks: u32, base: u32) {
    fence(); // BRISC writes over what the packer wrote
    for block in first_block..blocks {
        let block_scores = TT_ATTENTION_SCORE_L1_ADDR + block * BLOCK_VALUES * 4;
        let first = block * TT_ATTENTION_BLOCK_TOKENS;
        for (row, &count) in remaining.iter().enumerate() {
            let lanes = block_scores + row as u32 * TT_ATTENTION_BLOCK_TOKENS * 4;
            for lane in count.saturating_sub(first)..TT_ATTENTION_BLOCK_TOKENS {
                wrf(lanes + lane * 4, -f32::MAX);
            }
        }
    }
    fence_l1();
    setup_f32_sfpu(Format::Fp32);
    set_base(Base::Unpack0, TT_ATTENTION_SCORE_L1_ADDR);
    tti!(SetAdcXx { adcs: ADC_UNPACK0, x_end: BLOCK_VALUES - 1, x_start: 0 });
    for block in first_block..blocks {
        unpack_f32_to_dst_block(2 * block, base + block * GROUP); // 64-value units
    }
    tti!(StallWait { stall: STALL_SFPU, wait: WAIT_UNPACK0 });
    for block in first_block..blocks {
        sfpu::sfpu_attention_max_block(base + block * GROUP);
    }
}

/// One fidelity phase of a block's P.V: per 16 dimensions (SrcA rows 16 apart; AddrMod 5), the eight heads' weights
/// in SrcB against the block's 16 positions of V, into that tile's 8 output rows. The last MVMUL rewinds SrcA and
/// steps the phase (AddrMod 4) or, after phase 1, releases both banks and clears the phase (AddrMod 7).
#[inline(always)]
fn values_phase<const PHASE: u32>() {
    const { assert!(PHASE <= 1) };
    tti!(MvMul { flip: FLIP_NONE, broadcast_srcb_row: false, addr_mod: 5, dst_row: OUTPUT_ROW });
    tti!(MvMul { flip: FLIP_NONE, broadcast_srcb_row: false, addr_mod: 5, dst_row: OUTPUT_ROW + 8 });
    tti!(MvMul { flip: FLIP_NONE, broadcast_srcb_row: false, addr_mod: 5, dst_row: OUTPUT_ROW + 16 });
    if PHASE == 0 {
        tti!(MvMul { flip: FLIP_NONE, broadcast_srcb_row: false, addr_mod: 4, dst_row: OUTPUT_ROW + 24 });
    } else {
        tti!(MvMul { flip: FLIP_SRCA | FLIP_SRCB, broadcast_srcb_row: false, addr_mod: 7, dst_row: OUTPUT_ROW + 24 });
    }
}

/// P.V of a chunk's blocks into the output rows. Two phases take V's BF16 values exactly and P's top 7 bits.
fn values_chunk(blocks: u32) {
    math_pack_config(Format::Bf16, Format::Bf16, Format::Fp32, true);
    unpack0_config(Format::Bf16, 16, 16, CHUNK_BLOCKS * KEY_TILES, false, false);
    unpack0_destination(16);
    unpack1_descriptor(Format::Bf16, BLOCK_VALUES);
    set_base(Base::Unpack0, TT_ATTENTION_VALUE_CHUNK_L1_ADDR);
    set_base(Base::Unpack1, TT_ATTENTION_P_L1_ADDR);
    tti!(SetAdcXx { adcs: ADC_UNPACK0, x_end: KEY_TILES * TT_ATTENTION_KEY_FACE_BYTES / 2 - 1, x_start: 0 });
    tti!(SetAdcXx { adcs: ADC_UNPACK1, x_end: BLOCK_VALUES - 1, x_start: 0 });
    tensix::reset_state();
    for _ in 0..blocks {
        tti!(Unpacr { flip_src: true, ..Unpacr::A });
        tti!(IncAdcZw { adcs: ADC_UNPACK0, ch1_w: 0, ch1_z: 0, ch0_w: 0, ch0_z: KEY_TILES });
        tti!(Unpacr { ch0_y: 1, flip_src: true, ..Unpacr::B });
        values_phase::<0>();
        values_phase::<1>();
    }
}

/// The running output times each head's correction exp(old maximum - new maximum), before a chunk's P.V adds to it.
#[inline(never)]
fn rescale_output(alpha: &[f32; GROUP as usize]) {
    let a = alpha.map(f32::to_bits);
    tti!(StallWait { stall: STALL_SFPU, wait: WAIT_FPU });
    sfpu::sfpu_attention_rescale_body::<OUTPUT_ROW>(a[0], a[1], a[2], a[3]);
    sfpu::sfpu_attention_rescale_body::<{ OUTPUT_ROW + 2 }>(a[0], a[1], a[2], a[3]);
    sfpu::sfpu_attention_rescale_body::<{ OUTPUT_ROW + 4 }>(a[4], a[5], a[6], a[7]);
    sfpu::sfpu_attention_rescale_body::<{ OUTPUT_ROW + 6 }>(a[4], a[5], a[6], a[7]);
}

/// The running output times the corrections sfpu_attention_running left, before a chunk's P.V adds to it.
fn rescale_running() {
    tti!(StallWait { stall: STALL_SFPU, wait: WAIT_FPU });
    sfpu::sfpu_attention_rescale::<OUTPUT_ROW, ALPHA_ROW>();
    tti!(StallWait { stall: STALL_MATH, wait: WAIT_SFPU }); // the P.V's MVMULs accumulate into the rows the SFPU rescales
}

/// Normalizes the output and turns its rows of four heads a tile into rows of four tiles a head (SFPTRANSP), so each
/// head's 64 dimensions are four consecutive rows from row 0; then packs `heads` from head_first as BF16.
fn output(output_base: u32, reciprocal: &[f32; GROUP as usize], heads: u32, head_first: u32) {
    let r = reciprocal.map(f32::to_bits);
    setup_f32_sfpu(Format::Bf16);
    tti!(StallWait { stall: STALL_SFPU, wait: WAIT_FPU });
    sfpu::sfpu_attention_output_body::<OUTPUT_ROW, 0>(r[0], r[1], r[2], r[3]);
    sfpu::sfpu_attention_output_body::<{ OUTPUT_ROW + 2 }, 2>(r[0], r[1], r[2], r[3]);
    sfpu::sfpu_attention_output_body::<{ OUTPUT_ROW + 4 }, 16>(r[4], r[5], r[6], r[7]);
    sfpu::sfpu_attention_output_body::<{ OUTPUT_ROW + 6 }, 18>(r[4], r[5], r[6], r[7]);
    set_base(Base::Pack, output_base);
    pack_source_y_stride(32);
    push(SetAdc { adcs: ADC_PACK, channel: Channel::Ch0, dim: Dim::Y, value: head_first * 4 });
    tti!(StallWait { stall: STALL_PACK, wait: WAIT_SFPU });
    pack_row_groups(heads, true);
}

fn score_chunk_count(start: u32, count: u32) -> u32 {
    (count - start).min(TT_ATTENTION_SCORE_CHUNK_TOKENS)
}

/// Dst RWC on to a second group's scores (PAIR_ROW) for the SFPU: an SFPLOAD whose AddrMod (2, borrowed and put
/// back) steps it.
fn rwc_second_group() {
    set_addr_mod!(2, AddrMod { dst_incr: PAIR_ROW, ..AddrMod::NONE });
    tti!(SfpLoad { lreg: 7, format: SfpFormat::Fp32, addr_mod: 2, dst_addr: 0 });
    set_addr_mod!(2, AddrMod { srca_incr: 16, srcb_incr: 1, ..AddrMod::NONE });
}

/// One chunk's softmax for the eight rows whose statistics are at Dst row `stats` and whose scores start at row 0,
/// or at PAIR_ROW with `second`: the running maxima take in the chunk's, the denominators and corrections follow, P
/// = exp(score - maximum) in Dst with each column's sum of P joining the denominators in column order, and P packed
/// as BF16 for P.V.
fn softmax(stats: u32, tokens: u32, second: bool) {
    // Softmax borrows the SwiGLU clamp registers: the corrections' exp takes 1/6 from the first, then P's exp its
    // cubic coefficient, with its lower bound, -88, in the second.
    load_bits32_to_lreg::<0>(0x3E2A_AAAB);
    tti!(SfpConfig { imm: 0, dest: 11, mode: CONFIG_FROM_LREG0 });
    tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: 0xC2B0 });
    tti!(SfpConfig { imm: 0, dest: 12, mode: CONFIG_FROM_LREG0 });
    let blocks = block_count(tokens);
    let base = if second { PAIR_ROW } else { 0 };
    let maximum_row = MAXIMUM_ROW - base; // exp_pair's maximum offset is relative to the RWC, at the scores
    sfpu::sfpu_attention_running::<MAXIMUM_ROW, ALPHA_ROW>(stats);
    load_bits32_to_lreg::<0>(0x3E2A_97C9);
    tti!(SfpConfig { imm: 0, dest: 11, mode: CONFIG_FROM_LREG0 });
    sfpu::sfpu_attention_sum_start();
    // Rows base + 8 b + h hold head h; its maximum is row MAXIMUM_ROW + h. The even columns, then the odd ones, so
    // each column's sum of P runs over the blocks in order (each call steps Dst RWC by eight rows).
    if second {
        rwc_second_group();
    }
    for row in (0..blocks * GROUP).step_by(GROUP as usize) {
        sfpu::sfpu_attention_exp_pair::<0, 1>(maximum_row, row);
    }
    tti!(RESET_DST_RWC);
    sfpu::sfpu_attention_sum_park(LANES_ROW);
    if second {
        rwc_second_group();
    }
    for row in (0..blocks * GROUP).step_by(GROUP as usize) {
        sfpu::sfpu_attention_exp_pair::<2, 1>(maximum_row, row);
    }
    tti!(RESET_DST_RWC);
    sfpu::sfpu_attention_sum_store::<LANES_ROW>(stats);
    // P as BF16 for P.V, once the SFPU is done (the configuration changes under it otherwise).
    tensix::wait(WAIT_SFPU);
    math_pack_config(Format::Bf16, Format::Bf16, Format::Bf16, true);
    pack_config(true, false, false);
    pack_source_y_stride(32);
    set_base(Base::Pack, TT_ATTENTION_P_L1_ADDR);
    if second {
        tti!(SetAdc { adcs: ADC_PACK, channel: Channel::Ch0, dim: Dim::Y, value: PAIR_ROW });
    }
    pack_row_groups(blocks * GROUP / 4, true);
    tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: 0x40E0 });
    tti!(SfpConfig { imm: 0, dest: 11, mode: CONFIG_FROM_LREG0 });
    tti!(SfpLoadI { lreg: 0, format: ImmFormat::Bf16, imm: 0xC0E0 });
    tti!(SfpConfig { imm: 0, dest: 12, mode: CONFIG_FROM_LREG0 });
    tti!(SetAdcXx { adcs: ADC_UNPACK0, x_end: 63, x_start: 0 });
}

/// RoPE of `rows` rows of `heads` heads, FP32 at src_base (rows src_stride bytes apart), into BF16 at dst_base
/// (dst_stride apart), row r with the tables at table + r * TT_PREFILL_ROPE_BYTES (cosines, then sines). Queries
/// (`query`) come out scaled by the scores' 1/sqrt(64), exactly, so staging them is a copy. Each row after the first
/// waits in the Tensix for the previous row's pack; BRISC waits for the last.
#[allow(clippy::too_many_arguments)]
pub fn rope(
    src_base: u32,
    dst_base: u32,
    heads: u32,
    query: bool,
    rows: u32,
    table: u32,
    src_stride: u32,
    dst_stride: u32,
) {
    const { assert!(TT_GPT_OSS_QUERY_HEADS <= 64 && TT_GPT_OSS_KV_HEADS <= 64) };
    setup_f32_sfpu(Format::Bf16);
    for row in 0..rows {
        let cos = table + row * TT_PREFILL_ROPE_BYTES;
        if row != 0 {
            tti!(StallWait { stall: STALL_THCON, wait: WAIT_PACK });
            set_base_pipelined(Base::Unpack0, cos);
        } else {
            set_base(Base::Unpack0, cos);
        }
        tti!(SetAdcXx { adcs: ADC_UNPACK0, x_end: 63, x_start: 0 });
        unpack_f32_to_dst_block(0, 256);
        set_base_pipelined(Base::Unpack0, cos + TT_PREFILL_ROPE_BYTES / 2);
        unpack_f32_to_dst_block(0, 260);
        tti!(StallWait { stall: STALL_SFPU, wait: WAIT_UNPACK0 });
        sfpu::sfpu_rope_coefficients_body();
        if query {
            sfpu::sfpu_rope_query_scale_body();
        }
        // Keep the coefficients in LRegs before reusing their Dst rows for swapped inputs.
        tti!(StallWait { stall: STALL_THCON, wait: WAIT_SFPU });
        set_base_pipelined(Base::Unpack0, src_base + row * src_stride);
        if row != 0 {
            set_base_pipelined(Base::Pack, dst_base + row * dst_stride);
        } else {
            set_base(Base::Pack, dst_base);
        }
        unpack_f32_to_dst_blocks(0, heads, 0);
        // Originals in rows 0..255; the two half-unpacks build rows 256..511.
        tti!(SetAdcXx { adcs: ADC_UNPACK0, x_end: 63, x_start: 32 });
        for head in 0..heads {
            unpack_f32_to_dst_block(head, 256 + head * 4);
        }
        tti!(SetAdcXx { adcs: ADC_UNPACK0, x_end: 31, x_start: 0 });
        for head in 0..heads {
            unpack_f32_to_dst_block(head, 258 + head * 4);
        }
        tti!(StallWait { stall: STALL_SFPU, wait: WAIT_UNPACK0 });
        for _ in 0..heads {
            sfpu::sfpu_rope_body();
        }
        if row == 0 {
            pack_source_y_stride(32);
        }
        tti!(StallWait { stall: STALL_PACK, wait: WAIT_SFPU });
        pack_row_groups(heads, row + 1 == rows);
        tti!(RESET_DST_RWC);
        tti!(SetAdcXx { adcs: ADC_UNPACK0, x_end: 63, x_start: 0 });
        tti!(SetAdc { adcs: ADC_UNPACK0, channel: Channel::Ch0, dim: Dim::Z, value: 0 });
    }
}

/// Eight rows' save: row group `group`'s of `groups`, part `part`'s (a quarter, or with halves 2 quarter + half);
/// a part's saves are consecutive.
const fn save_addr(group: u32, part: u32, groups: u32) -> u32 {
    TT_ATTENTION_OUTPUT_SAVE_L1_ADDR + (part * groups + group) * TT_ATTENTION_PARTIAL_BYTES
}

#[inline(never)]
fn save_output(addr: u32, accumulate: bool) {
    math_pack_config(Format::Bf16, Format::Bf16, Format::Fp32, true);
    pack_config(true, true, accumulate);
    pack_source_y_stride(64);
    set_base(Base::Pack, addr);
    tti!(SetAdc { adcs: ADC_PACK, channel: Channel::Ch0, dim: Dim::Y, value: OUTPUT_ROW });
    tti!(StallWait { stall: STALL_PACK, wait: WAIT_FPU | WAIT_SFPU });
    pack_row_groups(OUTPUT_ROWS / 4, true);
}

#[inline(never)]
fn load_output(addr: u32) {
    setup_f32_sfpu(Format::Fp32);
    set_base(Base::Unpack0, addr);
    tti!(SetAdcXx { adcs: ADC_UNPACK0, x_end: OUTPUT_ROWS * TT_MVMUL_TILE_DIM - 1, x_start: 0 });
    unpack_f32_to_dst_block(0, OUTPUT_ROW);
    tensix::wait(WAIT_UNPACK0); // before the SFPU rescales the rows and P.V reconfigures the unpacker
}

/// The pattern stats_load unpacks for a pass's rows: each row's maximum in the even columns and its denominator in the
/// odd ones.
#[inline(never)]
pub fn stats_store(maximum: &[f32], denominator: &[f32], groups: u32) {
    let rows = (groups * GROUP) as usize;
    for (row, (&m, &d)) in maximum.iter().zip(denominator).take(rows).enumerate() {
        let lanes = TT_ATTENTION_STATS_L1_ADDR + row as u32 * TT_ATTENTION_BLOCK_TOKENS * 4;
        const { assert!(TT_ATTENTION_BLOCK_TOKENS == 16) };
        unroll8!(PAIR => {
            wrf(lanes + PAIR * 8, m);
            wrf(lanes + PAIR * 8 + 4, d);
        });
    }
    fence_l1();
}

/// The pass's rows' softmax state (stats_store's pattern) into Dst, a statistics block per eight rows, STATS_ROW on.
fn stats_load(groups: u32) {
    setup_f32_sfpu(Format::Fp32);
    set_base(Base::Unpack0, TT_ATTENTION_STATS_L1_ADDR);
    tti!(SetAdcXx { adcs: ADC_UNPACK0, x_end: BLOCK_VALUES - 1, x_start: 0 });
    for group in 0..groups {
        unpack_f32_to_dst_block(2 * group, STATS_ROW + group * GROUP); // 64-value units
    }
    tensix::wait(WAIT_UNPACK0); // before the scores reconfigure the unpacker
}

/// Eight rows' maxima and denominators from their statistics block at Dst row `stats`, through the packer.
#[inline(never)]
fn stats_read(stats: u32, maximum: &mut [f32], denominator: &mut [f32]) {
    math_pack_config(Format::Bf16, Format::Bf16, Format::Fp32, true);
    pack_config(true, true, false);
    pack_source_y_stride(64);
    set_base(Base::Pack, TT_ATTENTION_DOT_L1_ADDR);
    push(SetAdc { adcs: ADC_PACK, channel: Channel::Ch0, dim: Dim::Y, value: stats });
    tti!(StallWait { stall: STALL_PACK, wait: WAIT_SFPU });
    pack_row_groups(2, true);
    fence();
    for (row, (m, d)) in maximum.iter_mut().zip(denominator.iter_mut()).take(GROUP as usize).enumerate() {
        let lanes = TT_ATTENTION_DOT_L1_ADDR + row as u32 * TT_ATTENTION_BLOCK_TOKENS * 4;
        *m = rdf(lanes);
        *d = rdf(lanes + 4);
    }
}

/// A quarter's result for eight rows: the output from Dst, then the rows' maxima and denominators. A peer's copy
/// reads the stores next, so the last is read back (a fence alone doesn't drain a BRISC store).
#[inline(never)]
fn store_partial_stats(addr: u32, maximum: &[f32], denominator: &[f32]) {
    let stats = addr + PARTIAL_OUTPUT_BYTES;
    for (row, (&m, &d)) in maximum.iter().zip(denominator).take(GROUP as usize).enumerate() {
        wrf(stats + row as u32 * 4, m);
        wrf(stats + (GROUP + row as u32) * 4, d);
    }
    fence();
    let last = denominator.at(GROUP - 1).to_bits();
    while rd32(stats + (2 * GROUP - 1) * 4) != last {}
}

fn store_partial(addr: u32, maximum: &[f32], denominator: &[f32]) {
    save_output(addr, false);
    store_partial_stats(addr, maximum, denominator);
}

/// A token's quarter results (row group `group` of `groups`: its eight heads, each quarter's from a shard of the KV
/// head group) as one, for heads head_first..head_first + heads: the maximum over the quarters that hold any of its
/// `count` positions, each such quarter's correction exp(its maximum - maximum), the denominator (on BRISC) and the
/// output (each quarter's times its correction on the SFPU, then FP32 L1 accumulation into the first's save) as the
/// corrected ones added in quarter order; then normalized and packed to output_base. With `halves`, each quarter is
/// in two halves, the shard's and its helper's (parts 2 q and 2 q + 1), combined in part order.
#[allow(clippy::too_many_arguments)]
pub fn combine(
    group: u32,
    groups: u32,
    count: u32,
    quarters: u32,
    halves: u32,
    head_first: u32,
    heads: u32,
    output_base: u32,
) {
    // Quarters fill a run of positions at a time, in order: quarter q holds any once count passes q runs, and more
    // than helper_runs() (so its helper ran) once count passes helper_runs() x quarters + q runs.
    let helper_runs = if halves != 0 { helper_runs() } else { 0 };
    let mut save = [0u32; 2 * TT_KV_MAX_PIECES as usize];
    let mut used = 0;
    for part in 0..quarters << halves {
        let runs = (part >> halves) + if part & halves != 0 { helper_runs * quarters } else { 0 };
        if count > runs * QUARTER_RUN {
            *save.at_mut(used) = save_addr(group, part, groups);
            used += 1;
        }
    }
    combine_saves(save.upto(used), head_first, heads, output_base, Combined::Output);
}

/// What combine_saves leaves: the heads normalized and packed to the output, or (a quarter's spans) all eight heads
/// unnormalized in the first save as one result (its output, maxima and denominators), for a later combine.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Combined {
    Output,
    Partial,
}

/// The saves combined as combine does.
fn combine_saves(saves: &[u32], head_first: u32, heads: u32, output_base: u32, combined: Combined) {
    let (head_first, heads) = if combined == Combined::Partial { (0, GROUP) } else { (head_first, heads) };
    let mut correction = [[0f32; GROUP as usize]; TT_ATTENTION_SPANS_MAX as usize];
    let mut maxima = [0f32; GROUP as usize];
    let mut denominators = [0f32; GROUP as usize];
    let mut reciprocal = [0f32; GROUP as usize];
    fence(); // BRISC reads the statistics
    for head in 0..GROUP {
        let owned = head >= head_first && head < head_first + heads;
        let stats = |save: u32, word: u32| rdf(save + PARTIAL_OUTPUT_BYTES + word * 4);
        let mut maximum = -f32::MAX;
        if owned {
            for &s in saves {
                maximum = maximum.max(stats(s, head));
            }
        }
        let mut denominator = 0.0;
        for (i, &s) in saves.iter().enumerate() {
            let c = if owned { exp_approx(stats(s, head) - maximum) } else { 0.0 };
            *correction.at_mut(i as u32).at_mut(head) = c;
            denominator = fma(stats(s, GROUP + head), c, denominator);
        }
        *maxima.at_mut(head) = maximum;
        *denominators.at_mut(head) = denominator;
        *reciprocal.at_mut(head) = if owned { recip_approx(denominator) } else { 0.0 };
    }
    let first = *saves.at(0);
    for (i, (&s, c)) in saves.iter().zip(&correction).enumerate() {
        load_output(s);
        rescale_output(c);
        save_output(first, i != 0);
    }
    if combined == Combined::Partial {
        store_partial_stats(first, &maxima, &denominators);
        return;
    }
    load_output(first);
    output(output_base, &reciprocal, heads, head_first);
}

/// A prefill batch's span split (TT_ATTENTION_SPANS_MAX): span `span` of `spans` of `rows` positions (a quarter's, at
/// the batch's last token) starts at the returned position, whole runs of QUARTER_RUN positions apart.
fn span_first(rows: u32, span: u32, spans: u32) -> u32 {
    let runs = rows.div_ceil(QUARTER_RUN);
    let per = if spans != 0 { div(runs + spans - 1, spans) } else { 0 };
    runs.min(span * per) * QUARTER_RUN
}

/// The spans a group of `tiles` splits a quarter's `rows` positions into: the largest power of two up to 8 whose
/// square times TT_ATTENTION_SPAN_RUNS runs `rows` reaches (below that the spans' combines cost more than the K and V
/// reads they save).
pub fn spans(rows: u32, tiles: u32) -> u32 {
    let runs = rows.div_ceil(QUARTER_RUN);
    let most = tiles.min(TT_ATTENTION_SPANS_MAX);
    if most >= 8 && runs >= 64 * TT_ATTENTION_SPAN_RUNS {
        8
    } else if most >= 4 && runs >= 16 * TT_ATTENTION_SPAN_RUNS {
        4
    } else if most >= 2 && runs >= 4 * TT_ATTENTION_SPAN_RUNS {
        2
    } else {
        1
    }
}

/// A batch's span saves (a quarter's positions split over a group of tiles): token `index` of a token group's
/// `tokens` read here (spans_read), its span 0 in the quarter's save and span s in the saves past the quarters'.
fn span_save(span: u32, index: u32, tokens: u32) -> u32 {
    save_addr((span - 1) * tokens + index, TT_KV_MAX_PIECES, TT_MVMUL_ROWS_MAX)
}

/// Token `group` of `groups`' spans (its quarter's save, then span_save's), those holding any of its `count`
/// positions (`split_count` the batch's last token's): on one chip combined as combine combines quarters; across
/// chips, when more than one does, into the quarter's save.
#[allow(clippy::too_many_arguments)]
fn combine_spans(
    group: u32,
    groups: u32,
    count: u32,
    split_count: u32,
    quarter: u32,
    quarters: u32,
    spans: u32,
    head_first: u32,
    heads: u32,
    output_base: u32,
    index: u32,
    tokens: u32,
) {
    let rows = quarter_rows(count, quarter, quarters);
    let split_rows = quarter_rows(split_count, quarter, quarters);
    let mut used = 1;
    for span in 1..spans {
        if span_first(split_rows, span, spans) < rows {
            used = span + 1;
        }
    }
    let mut save = [0u32; TT_ATTENTION_SPANS_MAX as usize];
    save[0] = save_addr(group, quarter, groups);
    for span in 1..used {
        *save.at_mut(span) = span_save(span, index, tokens);
    }
    if quarters == 1 {
        combine_saves(save.upto(used), head_first, heads, output_base, Combined::Output);
    } else if used > 1 {
        combine_saves(save.upto(used), head_first, heads, output_base, Combined::Partial);
    }
}

/// What an attention pass attends, past the decode default (one quarter of the positions with a spread cache).
#[derive(Clone, Copy, Default)]
pub struct PassScope {
    /// The quarter (with a spread cache).
    pub quarter: u32,
    /// The first row's staged query faces (faces()).
    pub face_row: u32,
    /// The chunk's keys and values are already in L1 (one chunk).
    pub preloaded: bool,
    /// The rows' softmax state is already in L1 at TT_ATTENTION_STATS_L1_ADDR (stats_store).
    pub stats_stored: bool,
    /// One token, a spread cache: only the quarter's first half (1, the shard's) or second half (2, its helper's;
    /// `cache`'s piece then starts at the half's first block); saves as part 2 quarter + half - 1.
    pub half: u32,
    /// A prefill batch split between a shard and its helpers: the saves are laid out for this many groups of eight
    /// rows, these rows' from face_row's group on.
    pub save_groups: u32,
    /// A prefill batch's quarter split over a group of tiles into `spans` spans (0: no split): only span `span` of
    /// the quarter's positions at `split_count` (the batch's last token's count; span_first), the sink's term only in
    /// span 0, and each eight rows' result left in their save, as with a spread cache.
    pub span: u32,
    pub spans: u32,
    pub split_count: u32,
}

/// Online softmax over chunks of TT_ATTENTION_SCORE_CHUNK_TOKENS positions: each chunk's scores, its maxima, the
/// running denominator and output scaled to the new maxima before the chunk's weights and P.V add to them. The sink
/// starts the maximum and the denominator. The pass's rows are `tokens` consecutive positions of `heads` query heads
/// each, all of one KV head (row r is token r / heads, query head sink_first + r % heads); the first token attends
/// `first_count` cache rows, each next one a row more. Eight rows at a time, their queries staged by
/// stage_query_faces, go through the Matrix Unit; each chunk's keys and values are read once for all of them. Each
/// token's output heads go to output_base. With a spread cache this attends only quarter `scope.quarter`, whose
/// maximum starts at the sink and whose denominator has the sink's term only for part 0, and leaves each eight rows'
/// result (output, maxima, denominators) in their save for combine.
#[allow(clippy::too_many_arguments)]
pub fn pass(
    cache: &KvCache,
    sink_first: u32,
    heads: u32,
    tokens: u32,
    first_count: u32,
    output_base: u32,
    scope: PassScope,
) {
    let PassScope { quarter, face_row, preloaded, stats_stored, half, save_groups, span, spans, split_count } = scope;
    let quarters = cache.pieces;
    // Only 32 shards spread a cache (the 8-shard image has no split code).
    let split = SHARDS > TT_GPT_OSS_KV_HEADS && quarters > 1;
    let total = tokens * heads;
    let groups = total.div_ceil(8);
    let save_first = if save_groups != 0 { face_row / GROUP } else { 0 };
    let save_stride = if save_groups != 0 { save_groups } else { groups };
    // With one set of eight rows, the output stays in Dst from chunk to chunk.
    let resident = total <= GROUP;
    let mut count = Rows::<u32, ROWS_MAX>::new();
    let mut maximum = Rows::<f32, ROWS_MAX>::new();
    let mut denominator = Rows::<f32, ROWS_MAX>::new();
    let mut remaining = [0u32; GROUP as usize];
    let mut reciprocal = [0f32; GROUP as usize];
    let part = if half != 0 { 2 * quarter + half - 1 } else { quarter };
    // The shard's half's positions (whole runs); the helper's are the rest.
    let first_half = if half != 0 { first_half_rows(quarter_rows(first_count, quarter, quarters)) } else { 0 };
    // The span's positions of the quarter, and whether the result is a save (not an output).
    let split_rows = if split { quarter_rows(split_count, quarter, quarters) } else { split_count };
    let span_start = if spans != 0 { span_first(split_rows, span, spans) } else { 0 };
    let span_end = if spans != 0 { span_first(split_rows, span + 1, spans) } else { 0 };
    let span_block = span_start / TT_ATTENTION_BLOCK_TOKENS;
    let partial = split || spans != 0;

    // Rows past the pass's get a maximum no score reaches, so their P is zero.
    for row in 0..groups * 8 {
        let used = row < total;
        let positions = first_count + div(row, heads);
        let mut rows = if split { quarter_rows(positions, quarter, quarters) } else { positions };
        if half != 0 {
            rows = if half == 1 { first_half } else { rows - first_half };
        }
        if spans != 0 {
            rows = if rows > span_start { rows.min(span_end) - span_start } else { 0 };
        }
        count.push(if used { rows } else { 0 });
        maximum.push(if used {
            bf16_to_f32(rd16(TT_ATTENTION_SINK_L1_ADDR + (sink_first + rem(row, heads)) * 2))
        } else {
            f32::MAX
        });
        denominator.push(if used && part == 0 && span == 0 { 1.0 } else { 0.0 }); // the sink's own term, exp(0)
    }
    let last_count = *count.at(total - 1);
    if !stats_stored {
        stats_store(&maximum, &denominator, groups);
    }
    stats_load(groups);
    let mut chunk = 0;
    while chunk < last_count {
        let chunk_blocks = block_count(score_chunk_count(chunk, last_count));
        let mut loaded = preloaded;
        if chunk != 0 {
            // The previous chunk's P.V has read its weights and V before they're overwritten.
            tensix::wait(WAIT_FPU | WAIT_UNPACK0);
        }
        let mut second = false; // this group's scores came with the previous group's, from PAIR_ROW
        let mut first = 0;
        while first < total {
            let group_first = first;
            first += GROUP;
            let rows = (total - group_first).min(GROUP);
            let rows_count = *count.at(group_first + rows - 1);
            let save = save_addr(save_first + group_first / GROUP, part, save_stride);
            let stats = STATS_ROW + group_first;
            if rows_count <= chunk {
                continue;
            }
            let chunk_count = score_chunk_count(chunk, rows_count);
            let blocks = block_count(chunk_count);
            for (row, r) in remaining.iter_mut().enumerate() {
                *r = count.at(group_first + row as u32).saturating_sub(chunk);
            }
            // With a next group (whose rows end later, so it has this chunk's positions too), both groups' scores
            // at once, over the next group's blocks.
            let pair = !second && group_first + GROUP < total;
            let pair_last = (group_first + 2 * GROUP).min(total);
            if !second {
                scores_setup(faces(face_row + group_first), if pair { 2 } else { 1 });
            }
            sfpu::sfpu_attention_max_start();
            if chunk == 0 {
                // The output rows accumulate from zero.
                push(ZeroAcc {
                    mode: ZeroMode::Face,
                    dst_32b: true,
                    revert: false,
                    addr_mod: 0,
                    index: OUTPUT_ROW / 16,
                });
                push(ZeroAcc {
                    mode: ZeroMode::Face,
                    dst_32b: true,
                    revert: false,
                    addr_mod: 0,
                    index: OUTPUT_ROW / 16 + 1,
                });
            }
            if !loaded {
                // V's read (ID 1) runs behind K's (ID 0) during the scores; the chunk-start wait freed its buffer.
                // After the first chunk, K's read was issued when the previous chunk's scores were done.
                if chunk == 0 {
                    load_blocks(
                        cache,
                        0,
                        quarter,
                        span_block,
                        chunk_blocks,
                        TT_ATTENTION_KEY_CHUNK_L1_ADDR,
                        id::BLOCKING,
                    );
                }
                load_blocks(
                    cache,
                    cache.value_offset,
                    quarter,
                    span_block + chunk / TT_ATTENTION_BLOCK_TOKENS,
                    chunk_blocks,
                    TT_ATTENTION_VALUE_CHUNK_L1_ADDR,
                    id::SECOND,
                );
                noc::wait_id(id::BLOCKING, 0);
            }
            // Rows end in order, so the first row's full blocks are every row's.
            let full_blocks = remaining[0].min(chunk_count) / TT_ATTENTION_BLOCK_TOKENS;
            if pair {
                scores_chunk::<true>(block_count(score_chunk_count(chunk, *count.at(pair_last - 1))));
            } else if !second {
                scores_chunk::<false>(blocks);
            }
            let base = if second { PAIR_ROW } else { 0 };
            scores_maxima(base, full_blocks, blocks);
            if full_blocks < blocks {
                scores_partial(&remaining, full_blocks, blocks, base);
            }
            let next = chunk + TT_ATTENTION_SCORE_CHUNK_TOKENS;
            if !second && (if pair { pair_last } else { group_first + GROUP }) >= total && next < last_count {
                // The chunk's last scores are done with its keys: the next chunk's (ID 0) arrive during the softmax
                // and P.V.
                tensix::wait(WAIT_UNPACK0);
                load_blocks(
                    cache,
                    0,
                    quarter,
                    span_block + next / TT_ATTENTION_BLOCK_TOKENS,
                    block_count(score_chunk_count(next, last_count)),
                    TT_ATTENTION_KEY_CHUNK_L1_ADDR,
                    id::BLOCKING,
                );
            }
            softmax(stats, chunk_count, second);
            second = pair;
            if chunk != 0 {
                if !resident {
                    load_output(save);
                }
                rescale_running();
            }
            if !loaded {
                noc::wait_id(id::SECOND, 0);
                loaded = true;
            }
            values_chunk(blocks);
            if resident {
                continue;
            }
            if chunk + TT_ATTENTION_SCORE_CHUNK_TOKENS < rows_count {
                save_output(save, false);
                continue;
            }
            stats_read(stats, maximum.from_mut(group_first), denominator.from_mut(group_first));
            if partial {
                store_partial(save, maximum.from(group_first), denominator.from(group_first));
                continue;
            }
            for (row, r) in reciprocal.iter_mut().enumerate() {
                *r = if (row as u32) < rows { recip_approx(*denominator.at(group_first + row as u32)) } else { 0.0 };
            }
            tensix::wait(WAIT_FPU | WAIT_UNPACK0); // the P.V is done with the unpackers before they're reconfigured
            matrix_end();
            output(output_base + group_first * TT_GPT_OSS_HEAD_SIZE * 2, &reciprocal, rows, 0);
        }
        chunk += TT_ATTENTION_SCORE_CHUNK_TOKENS;
    }
    if resident {
        stats_read(STATS_ROW, &mut maximum, &mut denominator);
    }
    if partial {
        tensix::wait(WAIT_FPU | WAIT_UNPACK0); // the last P.V is done with the unpackers before they're reused
        matrix_end();
        if resident && last_count != 0 {
            store_partial(save_addr(save_first, part, save_stride), &maximum, &denominator);
        }
    } else if resident {
        for (row, r) in reciprocal.iter_mut().enumerate() {
            *r = if (row as u32) < total { recip_approx(*denominator.at(row as u32)) } else { 0.0 };
        }
        tensix::wait(WAIT_FPU | WAIT_UNPACK0); // the last P.V is done with the unpackers before they're reconfigured
        matrix_end();
        output(output_base, &reciprocal, total, 0);
    }
}

/// A K or V row into its block's four faces, one 16-dimension slice each, in the piece's keys (values = 0) or values
/// (values = cache.value_offset); write_cache_slice writes a slice from anywhere. The caller waits for the writes
/// (ID 0).
/// One 16-value slice (`tile`) of row `row`'s key or value (`values` bytes into the piece) from L1 at `l1` into its
/// cache piece in DRAM.
pub fn write_cache_slice(piece: Dram, values: u32, piece_block: u32, row: u32, tile: u32, l1: u32) {
    const SLICE_BYTES: u32 = TT_MVMUL_TILE_DIM * 2;
    noc::write_async(
        piece.coord,
        piece.addr
            + values
            + piece_block * TT_ATTENTION_KEY_BLOCK_BYTES
            + tile * TT_ATTENTION_KEY_FACE_BYTES
            + row % TT_ATTENTION_BLOCK_TOKENS * SLICE_BYTES,
        l1,
        SLICE_BYTES,
        true,
    );
}

/// Row `row`'s whole key or value head (its four slices, contiguous at `l1_base`) into its cache piece.
#[inline(never)]
pub fn write_cache_vector(piece: Dram, values: u32, piece_block: u32, row: u32, l1_base: u32) {
    for tile in 0..KEY_TILES {
        write_cache_slice(piece, values, piece_block, row, tile, l1_base + tile * TT_MVMUL_TILE_DIM * 2);
    }
}

/// This shard's slice of the residual-length projection outputs: its first block and how many.
fn projection_blocks(shard: u32) -> (u32, u32) {
    let first = residual_block_bound(shard, SHARDS);
    (first, residual_block_bound(shard + 1, SHARDS) - first)
}

/// The output projection's bias and first strips, read during attention's output gather.
fn output_read_ahead(desc: &LayerDesc, shard: u32) -> Ahead {
    let (first_block, block_count) = projection_blocks(shard);
    let offset = first_block * TT_MVMUL_TILE_DIM * 4;
    matvec::bf16_bias_read_ahead(
        Format::Fp32,
        desc.attention_output_bias.get().offset(offset),
        block_count,
        TT_MOE_PROJECTED_L1_ADDR + offset,
    );
    matvec::bf16_read_ahead(
        &Next { weight: desc.attention_output_weight.get(), blocks: block_count },
        TT_GPT_OSS_QUERY_WIDTH,
    )
}

/// This shard's blocks of the output projection over the gathered attention output, onto its bias (FP32, the
/// residual's slice); `ahead`: its strips output_read_ahead started.
pub fn output_projection(weight: Dram, bias: Dram, shard: u32, ahead: Ahead) {
    let (first_block, block_count) = projection_blocks(shard);
    let offset = first_block * TT_MVMUL_TILE_DIM * 4;
    let _ = matvec::bf16_bias_dram(
        Format::Fp32,
        weight,
        bias.offset(offset),
        TT_GPT_OSS_QUERY_WIDTH,
        block_count,
        TT_MOE_PROJECTED_L1_ADDR + offset,
        TT_ATTENTION_OUT_L1_ADDR,
        ahead,
        None,
    );
}

/// This shard's part of attention: `query_heads` query heads from query_head_first (all of one KV head), and its
/// piece of the kv_group shards that share that KV head, peers group_first...
#[repr(C)]
#[derive(Clone, Copy)]
pub struct AttentionShard {
    pub shard: u32,
    pub shard_count: u32,
    pub q_start: u32,
    pub q_end: u32,
    pub kv_start: u32,
    pub kv_end: u32,
    pub query_head_first: u32,
    pub query_heads: u32,
    pub kv_group: u32,
    pub piece: u32,
    pub group_first: u32,
}

/// Q and K/V row blocks divide evenly for every supported shard count.
const fn attention_block_bound(blocks: u32, shard: u32, shards: u32) -> u32 {
    (blocks / shards) * shard
}

impl AttentionShard {
    pub fn get() -> AttentionShard {
        let shard = mesh::shard_index();
        let q_start = attention_block_bound(TT_QUERY_ROW_BLOCKS, shard, SHARDS);
        let q_end = attention_block_bound(TT_QUERY_ROW_BLOCKS, shard + 1, SHARDS);
        let kv_group = if SHARDS > TT_GPT_OSS_KV_HEADS { SHARDS / TT_GPT_OSS_KV_HEADS } else { 1 };
        AttentionShard {
            shard,
            shard_count: SHARDS,
            q_start,
            q_end,
            kv_start: attention_block_bound(TT_KV_ROW_BLOCKS, shard, SHARDS),
            kv_end: attention_block_bound(TT_KV_ROW_BLOCKS, shard + 1, SHARDS),
            query_head_first: q_start * TT_MVMUL_TILE_DIM / TT_GPT_OSS_HEAD_SIZE,
            query_heads: (q_end - q_start) * TT_MVMUL_TILE_DIM / TT_GPT_OSS_HEAD_SIZE,
            kv_group,
            piece: shard % kv_group,
            group_first: (mesh::peer_index() / kv_group) * kv_group,
        }
    }

    pub fn query_slice(&self) -> u32 {
        self.query_heads * TT_GPT_OSS_HEAD_SIZE * 2
    }
}

/// A token's queries, roped at TT_ATTENTION_QUERY_L1_ADDR (this shard's heads, or the KV head group's, gathered, when
/// the cache is spread over the group), and its key and value, gathered from the KV head group and roped, into the
/// cache rows at `position`.
fn inputs(desc: &LayerDesc, cache_mask: u32, position: u32, a: &AttentionShard, q_ahead: Ahead) {
    let cache = KvCache::of(desc);
    let query_slice = a.query_slice();
    let (k_weight, v_weight) = (desc.key_weight.get(), desc.value_weight.get());
    let q_bias = desc.query_bias.get().offset(a.q_start * TT_MVMUL_TILE_DIM * 4);
    let k_bias = desc.key_bias.get().offset(a.kv_start * TT_MVMUL_TILE_DIM * 4);
    let v_bias = desc.value_bias.get().offset(a.kv_start * TT_MVMUL_TILE_DIM * 2);
    let kv_blocks = a.kv_end - a.kv_start;

    // Q reads K's first strips as it finishes, and K V's (their biases were read with Q's: norm()).
    let k_next = Next { weight: k_weight, blocks: kv_blocks };
    let v_next = Next { weight: v_weight, blocks: kv_blocks };
    let ahead = matvec::bf16_bias_dram(
        Format::Fp32,
        desc.query_weight.get(),
        q_bias,
        TT_GPT_OSS_DIM,
        a.q_end - a.q_start,
        TT_ATTENTION_QUERY_F32_L1_ADDR,
        TT_MVMUL_B_L1_ADDR,
        q_ahead,
        if q_ahead.count != 0 { Some(&k_next) } else { None },
    );
    profile::stage(TT_PROFILE_QKV);
    rope(
        TT_ATTENTION_QUERY_F32_L1_ADDR,
        TT_ATTENTION_QUERY_L1_ADDR + a.piece * query_slice,
        a.query_heads,
        true,
        1,
        TT_ROPE_COS_L1_ADDR,
        0,
        0,
    );
    profile::stage(TT_PROFILE_ROPE);
    let key_piece = TT_ATTENTION_KEY_F32_L1_ADDR + a.piece * TT_MVMUL_TILE_DIM * 4;
    let value_piece = TT_ATTENTION_VALUE_L1_ADDR + a.piece * TT_MVMUL_TILE_DIM * 2;
    let ahead = matvec::bf16_bias_dram(
        Format::Fp32,
        k_weight,
        k_bias,
        TT_GPT_OSS_DIM,
        kv_blocks,
        key_piece,
        TT_MVMUL_B_L1_ADDR,
        ahead,
        if ahead.count != 0 { Some(&v_next) } else { None },
    );
    profile::stage(TT_PROFILE_QKV);
    let _ = matvec::bf16_bias_dram(
        Format::Bf16,
        v_weight,
        v_bias,
        TT_GPT_OSS_DIM,
        kv_blocks,
        value_piece,
        TT_MVMUL_B_L1_ADDR,
        ahead,
        None,
    );
    profile::stage(TT_PROFILE_QKV);
    if a.kv_group > 1 {
        // The pieces, then one barrier.
        if cache.pieces > 1 {
            mesh::group_send(TT_ATTENTION_QUERY_L1_ADDR, a.piece * query_slice, query_slice, a.group_first, a.kv_group);
        }
        mesh::group_send(
            TT_ATTENTION_KEY_F32_L1_ADDR,
            a.piece * TT_MVMUL_TILE_DIM * 4,
            TT_MVMUL_TILE_DIM * 4,
            a.group_first,
            a.kv_group,
        );
        mesh::group_range(
            TT_ATTENTION_VALUE_L1_ADDR,
            a.piece * TT_MVMUL_TILE_DIM * 2,
            TT_MVMUL_TILE_DIM * 2,
            a.group_first,
            a.kv_group,
        );
    }
    rope(TT_ATTENTION_KEY_F32_L1_ADDR, TT_ATTENTION_KEY_L1_ADDR, 1, false, 1, TT_ROPE_COS_L1_ADDR, 0, 0);
    profile::stage(TT_PROFILE_ROPE);
    // The shard whose piece holds the row writes it (piece 0's when the cache is one piece).
    let row = position & cache_mask;
    let (piece, piece_block, _) = cache.block(row / TT_ATTENTION_BLOCK_TOKENS);
    if a.piece == piece {
        // Every peer finished reading the row this overwrites (position - window) before the previous token's
        // attention output gather completed.
        let dram = *cache.piece.at(piece);
        write_cache_vector(dram, 0, piece_block, row, TT_ATTENTION_KEY_L1_ADDR);
        write_cache_vector(dram, cache.value_offset, piece_block, row, TT_ATTENTION_VALUE_L1_ADDR);
        noc::wait_id(id::BLOCKING, 0);
    }
}

/// The token's owned queries (with `spread`, all eight of the group's) into rows 0.. of an attention pass, then the
/// group barrier after which the token's cache row (written by one of the group) can be read, and a peer may gather
/// the next token's queries, key and value into this shard's buffers.
fn stage_token(a: &AttentionShard, spread: bool) {
    let (heads, head) = if spread { (GROUP, 0) } else { (a.query_heads, a.query_head_first % GROUP) };
    stage_query_faces(TT_ATTENTION_QUERY_L1_ADDR + head * TT_GPT_OSS_HEAD_SIZE * 2, faces(0), 0, heads);
    if a.kv_group > 1 {
        mesh::group_range(0, 0, 0, a.group_first, a.kv_group);
    }
}

/// The layer's attention sinks (BF16, one a query head) on their way into L1 (ID 1); the stage that attends waits.
#[must_use]
pub struct Sinks(());

impl Sinks {
    pub fn read(desc: &LayerDesc) -> Sinks {
        let sinks = desc.attention_sinks.get();
        noc::read_async(id::SECOND, sinks.coord, sinks.addr, TT_ATTENTION_SINK_L1_ADDR, TT_GPT_OSS_QUERY_HEADS * 2);
        Sinks(())
    }

    /// The sinks are in L1 and BRISC may read them.
    pub fn wait(self) {
        noc::wait_id(id::SECOND, 0);
        fence();
    }
}

/// A decode token's second half of this shard's quarter to its helper (helper()): the staged query faces and the
/// task (the layer, the position count, the first sink), then its sequence number. The shard's group barrier after
/// its cache row write came first, so the helper reads only finished rows. Returns the sequence number the helper
/// reports back once its result is in this shard's save for part 2 quarter + 1.
fn helper_start(desc: u32, count: u32, sink_first: u32) -> u32 {
    let task = TT_L1_HELPER_TASK_ADDR;
    let helper = rd32(TT_L1_PARTNER_COORD_ADDR);
    let sequence = rd32(TT_L1_HELPER_SEQUENCE_ADDR).wrapping_add(1);
    wr32(TT_L1_HELPER_SEQUENCE_ADDR, sequence);
    wr32(task, desc);
    wr32(task + 4, count);
    wr32(task + 8, sink_first);
    wr32(task + 12, sequence);
    fence();
    // The NoC reads the stores: the last (after the staged faces') is read back.
    while rd32(task + 12) != sequence {}
    noc::write_async(helper, faces(0), faces(0), TT_ATTENTION_QUERY_FACE_BYTES, false);
    noc::write_async(helper, task, task, 12, false);
    noc::wait_id(id::BLOCKING, 0);
    noc::write_async(helper, task + 12, task + 12, 4, false);
    sequence
}

/// Prefill tasks to a shard's helper tiles (the partner is helper 0), one at a time a helper: the words, from the
/// sequence number (sent last), the kind (0 or 1 an expert pass's inputs or down projections, with flags from bit 8;
/// 2 attention; 3 K and V; 4 attention's combines; 5 a span split's combines), the layer descriptor, then the kind's
/// words.
pub mod prefill_word {
    pub const SEQUENCE: u32 = 0;
    pub const KIND: u32 = 1;
    pub const DESC: u32 = 2;
    pub mod attention {
        // kind 2
        pub const TOKENS: u32 = 3;
        pub const FIRST: u32 = 4;
        pub const FIRST_COUNT: u32 = 5;
        pub const SINK_FIRST: u32 = 6;
        pub const END: u32 = 7;
        pub const SPAN: u32 = 8;
        pub const SPANS: u32 = 9;
        pub const SPLIT_COUNT: u32 = 10;
    }
    pub mod combine {
        // kinds 4 and 5; 5 adds the group's first tile and each of the group's tiles' coordinates
        pub const TOKENS: u32 = 3;
        pub const FIRST: u32 = 4;
        pub const FIRST_COUNT: u32 = 5;
        pub const HEAD_FIRST: u32 = 6;
        pub const HEADS: u32 = 7;
        pub const OUTPUT: u32 = 8;
        pub const END: u32 = 9;
        pub const SPANS: u32 = 10;
        pub const TILE: u32 = 11;
        pub const COORDS: u32 = 12;
    }
}
const _: () = assert!(prefill_word::combine::COORDS + TT_ATTENTION_SPANS_MAX <= TT_PREFILL_TASK_WORDS);

/// The helper tiles a shard has (the partner is helper 0).
/// How many helper tiles this shard has in prefill (the host's count).
pub fn prefill_helpers() -> u32 {
    rd32(TT_L1_HELPER_COUNT_ADDR)
}

/// Helper `helper`'s NoC coordinate (on its shard).
pub fn helper_coord(helper: u32) -> u32 {
    rd32(TT_L1_HELPER_COORD_ADDR + helper * 4)
}

/// Each helper's last task's sequence number (on a shard).
static PREFILL_HELPER_SEQUENCE: [AtomicU32; TT_MAX_HELPERS as usize] =
    [const { AtomicU32::new(0) }; TT_MAX_HELPERS as usize];

/// The word on the shard where helper `helper` writes each finished task's sequence number.
pub const fn prefill_helper_done(helper: u32) -> u32 {
    TT_L1_PREFILL_PARTNER_DONE_ADDR + helper * 4
}

const TASK: u32 = TT_L1_PREFILL_TASK_ADDR;

fn task_word(word: u32, value: u32) {
    wr32(TASK + word * 4, value);
}

/// Waits for helper `helper` to finish its last task; the task words are this shard's own task block, filled from
/// word 1 on.
pub fn prefill_partner_words(helper: u32) {
    wait_equal(prefill_helper_done(helper), PREFILL_HELPER_SEQUENCE.at(helper).load(Relaxed));
}

/// Sends the task words up to word `last` (= `value`, read back first: the NoC reads the stores, and a fence alone
/// doesn't drain a BRISC store) and `bytes` at `addr` to the same address, then the task's sequence number, which it
/// returns. The words are free again once it returns.
#[inline(never)]
pub fn prefill_partner_send(last: u32, value: u32, addr: u32, bytes: u32, helper: u32) -> u32 {
    let partner = helper_coord(helper);
    while rd32(TASK + last * 4) != value {}
    let mut done = 0;
    while done < bytes {
        noc::write_async(partner, addr + done, addr + done, (bytes - done).min(TT_NOC_MAX_BULK_BYTES), false);
        done += TT_NOC_MAX_BULK_BYTES;
    }
    // The words (and bytes) land before the sequence number does.
    noc::write_async(partner, TASK + 4, TASK + 4, last * 4, false);
    noc::wait_id(id::BLOCKING, 0);
    let slot = PREFILL_HELPER_SEQUENCE.at(helper);
    let sequence = slot.load(Relaxed).wrapping_add(1);
    slot.store(sequence, Relaxed);
    task_word(prefill_word::SEQUENCE, sequence);
    while rd32(TASK) != sequence {}
    noc::write_async(partner, TASK, TASK, 4, false);
    noc::wait_id(id::BLOCKING, 0);
    sequence
}

/// Helper `helper`'s last task's sequence number.
pub fn prefill_helper_last(helper: u32) -> u32 {
    PREFILL_HELPER_SEQUENCE.at(helper).load(Relaxed)
}

/// Waits for helper `helper` to finish its task `sequence`.
pub fn prefill_partner_wait(sequence: u32, helper: u32) {
    wait_reached(prefill_helper_done(helper), sequence);
}

/// A prefill batch's tokens first..end of a full-attention pass to helper `helper` (partner_attention): their staged
/// query faces, then the task (with a span split, the helper's span and split_count, pass's). The shard's group
/// barrier after the batch's cache rows came first.
#[allow(clippy::too_many_arguments)]
#[cold]
fn partner_attention_post(
    desc: u32,
    tokens: u32,
    first: u32,
    end: u32,
    first_count: u32,
    sink_first: u32,
    helper: u32,
    span: u32,
    spans: u32,
    split_count: u32,
) -> u32 {
    use prefill_word::attention as w;
    prefill_partner_words(helper);
    task_word(prefill_word::KIND, Kind::Attention as u32);
    task_word(prefill_word::DESC, desc);
    task_word(w::TOKENS, tokens);
    task_word(w::FIRST, first);
    task_word(w::FIRST_COUNT, first_count);
    task_word(w::SINK_FIRST, sink_first);
    task_word(w::END, end);
    task_word(w::SPAN, span);
    task_word(w::SPANS, spans);
    task_word(w::SPLIT_COUNT, split_count);
    prefill_partner_send(
        w::SPLIT_COUNT,
        split_count,
        faces(first * GROUP),
        (end - first) * TT_ATTENTION_QUERY_FACE_BYTES,
        helper,
    )
}

/// On a helper: the task's tokens first..end for its shard's quarter (the shard's piece), their saves into the
/// shard's at the batch's layout; on one chip (a whole KV head's cache) their outputs into the shard's prefill
/// attention output. With spans, the helper's span's saves stay here, for the group's combines to read (spans_read).
#[cold]
pub fn partner_attention(task: u32, worker: u32) {
    use prefill_word::attention as w;
    let word = |i: u32| rd32(task + i * 4);
    let desc = LayerDesc::at(word(prefill_word::DESC));
    let tokens = word(w::TOKENS);
    let kept = word(w::FIRST);
    let end = word(w::END);
    let cache = KvCache::of(desc);
    let quarter = if cache.pieces > 1 { mesh::shard_index() % (SHARDS / TT_GPT_OSS_KV_HEADS).max(1) } else { 0 };
    Sinks::read(desc).wait();
    let row_bytes = GROUP * TT_GPT_OSS_HEAD_SIZE * 2;
    let output = if SHARDS <= TT_GPT_OSS_KV_HEADS { TT_PREFILL_ATTENTION_OUT_L1_ADDR + kept * row_bytes } else { 0 };
    pass(
        &cache,
        word(w::SINK_FIRST),
        GROUP,
        end - kept,
        word(w::FIRST_COUNT) + kept,
        output,
        PassScope {
            quarter,
            face_row: kept * GROUP,
            save_groups: tokens,
            span: word(w::SPAN),
            spans: word(w::SPANS),
            split_count: word(w::SPLIT_COUNT),
            ..PassScope::default()
        },
    );
    if word(w::SPANS) != 0 {
        return;
    }
    if output != 0 {
        noc::write_async(worker, output, output, (end - kept) * row_bytes, false);
        return;
    }
    let save = save_addr(kept, quarter, tokens);
    let bytes = (end - kept) * TT_ATTENTION_PARTIAL_BYTES;
    let mut done = 0;
    while done < bytes {
        noc::write_async(worker, save + done, save + done, (bytes - done).min(TT_NOC_MAX_BULK_BYTES), false);
        done += TT_NOC_MAX_BULK_BYTES;
    }
}

/// A prefill batch's tokens first..end of a full-attention pass to helper `helper` to combine (the same tokens it
/// attended), once the KV head group's quarters are in the shard's saves. With `spans` (a span split's combines)
/// the tokens' spans instead, those of the token group whose first tile is `tile` (partner_combine_spans), with the
/// group's tiles' coordinates (0 for this shard).
#[allow(clippy::too_many_arguments)]
#[cold]
fn partner_combine_post(
    desc: u32,
    tokens: u32,
    first: u32,
    end: u32,
    first_count: u32,
    head_first: u32,
    heads: u32,
    output: u32,
    helper: u32,
    spans: u32,
    tile: u32,
) -> u32 {
    use prefill_word::combine as w;
    prefill_partner_words(helper);
    task_word(prefill_word::KIND, if spans != 0 { Kind::CombineSpans } else { Kind::Combine } as u32);
    task_word(prefill_word::DESC, desc);
    task_word(w::TOKENS, tokens);
    task_word(w::FIRST, first);
    task_word(w::FIRST_COUNT, first_count);
    task_word(w::HEAD_FIRST, head_first);
    task_word(w::HEADS, heads);
    task_word(w::OUTPUT, output);
    task_word(w::END, end);
    if spans == 0 {
        return prefill_partner_send(w::END, end, 0, 0, helper);
    }
    task_word(w::SPANS, spans);
    task_word(w::TILE, tile);
    for span in 0..spans {
        let coord = if tile + span != 0 { helper_coord(tile + span - 1) } else { 0 };
        task_word(w::COORDS + span, coord);
    }
    let last = w::COORDS + spans - 1;
    prefill_partner_send(last, rd32(TASK + last * 4), 0, 0, helper)
}

/// On a helper: the task's tokens' saves of every quarter read from the shard's, combined (as the shard would) and
/// their outputs (the shard's heads) written into the shard's.
#[cold]
pub fn partner_combine(task: u32, worker: u32) {
    use prefill_word::combine as w;
    let word = |i: u32| rd32(task + i * 4);
    let tokens = word(w::TOKENS);
    let first = word(w::FIRST);
    let end = word(w::END);
    let heads = word(w::HEADS);
    let row_bytes = heads * TT_GPT_OSS_HEAD_SIZE * 2;
    let quarters = LayerDesc::at(word(prefill_word::DESC)).cache_pieces.get();
    // The quarters that hold any of the last token's positions (combine's).
    let last_count = word(w::FIRST_COUNT) + end - 1;
    let mut quarter = 0;
    while quarter < quarters && last_count > quarter * QUARTER_RUN {
        let save = save_addr(first, quarter, tokens);
        let bytes = (end - first) * TT_ATTENTION_PARTIAL_BYTES;
        let mut done = 0;
        while done < bytes {
            noc::read_async(id::BLOCKING, worker, save + done, save + done, (bytes - done).min(TT_NOC_MAX_BULK_BYTES));
            done += TT_NOC_MAX_BULK_BYTES;
        }
        quarter += 1;
    }
    noc::wait_id(id::BLOCKING, 0);
    for token in first..end {
        combine(
            token,
            tokens,
            word(w::FIRST_COUNT) + token,
            quarters,
            0,
            word(w::HEAD_FIRST),
            heads,
            word(w::OUTPUT) + token * row_bytes,
        );
    }
    let output = word(w::OUTPUT) + first * row_bytes;
    noc::write_async(worker, output, output, (end - first) * row_bytes, false);
}

/// A token group's span saves (its quarter's positions split over its tiles: tiles `tile`.. hold spans 0..) for its
/// tokens first..end, of the batch's `tokens`, into this tile's saves: span 0's into the quarter's, span s's past
/// the quarters' (span_save), each from the tile holding it (coordinates at `table`, one a span; 0 means `worker`).
/// This tile's own span moves first, so span 0's read can't overwrite it.
#[allow(clippy::too_many_arguments)]
fn spans_read(
    first: u32,
    end: u32,
    tokens: u32,
    first_count: u32,
    quarter: u32,
    quarters: u32,
    spans: u32,
    tile: u32,
    own: u32,
    table: u32,
    worker: u32,
) {
    let split_rows = quarter_rows(first_count + tokens - 1, quarter, quarters);
    let rows = quarter_rows(first_count + end - 1, quarter, quarters);
    let bytes = (end - first) * TT_ATTENTION_PARTIAL_BYTES;
    let save = save_addr(first, quarter, tokens);
    for moved in 0..2 {
        let mut span = 0;
        while span < spans && span_first(split_rows, span, spans) < rows {
            let into = if span != 0 { span_save(span, 0, end - first) } else { save };
            let mine = tile + span == own;
            if mine == (moved == 0) && (span != 0 || !mine) {
                let source = if mine { noc::own_coord() } else { rd32(table + span * 4) };
                let source = if source != 0 { source } else { worker };
                let mut done = 0;
                while done < bytes {
                    noc::read_async(
                        id::BLOCKING,
                        source,
                        save + done,
                        into + done,
                        (bytes - done).min(TT_NOC_MAX_BULK_BYTES),
                    );
                    done += TT_NOC_MAX_BULK_BYTES;
                }
            }
            span += 1;
        }
        noc::wait_id(id::BLOCKING, 0);
    }
    fence(); // BRISC reads the statistics the NoC wrote
}

/// On a helper: a span split's combines (partner_combine_post with spans) for the task's tokens, then their quarter
/// saves (across chips) or outputs (one chip) into the shard's.
#[cold]
pub fn partner_combine_spans(task: u32, worker: u32) {
    use prefill_word::combine as w;
    let word = |i: u32| rd32(task + i * 4);
    let tokens = word(w::TOKENS);
    let first = word(w::FIRST);
    let end = word(w::END);
    let quarters = KvCache::of(LayerDesc::at(word(prefill_word::DESC))).pieces;
    let quarter = if quarters > 1 { mesh::shard_index() % (SHARDS / TT_GPT_OSS_KV_HEADS).max(1) } else { 0 };
    spans_read(
        first,
        end,
        tokens,
        word(w::FIRST_COUNT),
        quarter,
        quarters,
        word(w::SPANS),
        word(w::TILE),
        mesh::shard_index() / TT_MAX_GLOBAL_SHARDS,
        TT_L1_PREFILL_TASK_ADDR + w::COORDS * 4,
        worker,
    );
    let row_bytes = word(w::HEADS) * TT_GPT_OSS_HEAD_SIZE * 2;
    for token in first..end {
        combine_spans(
            token,
            tokens,
            word(w::FIRST_COUNT) + token,
            word(w::FIRST_COUNT) + tokens - 1,
            quarter,
            quarters,
            word(w::SPANS),
            word(w::HEAD_FIRST),
            word(w::HEADS),
            word(w::OUTPUT) + token * row_bytes,
            token - first,
            end - first,
        );
    }
    if quarters > 1 {
        let save = save_addr(first, quarter, tokens);
        let bytes = (end - first) * TT_ATTENTION_PARTIAL_BYTES;
        let mut done = 0;
        while done < bytes {
            noc::write_async(worker, save + done, save + done, (bytes - done).min(TT_NOC_MAX_BULK_BYTES), false);
            done += TT_NOC_MAX_BULK_BYTES;
        }
    } else {
        let output = word(w::OUTPUT) + first * row_bytes;
        noc::write_async(worker, output, output, (end - first) * row_bytes, false);
    }
}

/// A span split's combines (tokens): token group g's tokens split over its tiles g x spans.., each tile combining its
/// share's spans; this shard its share of group 0's, the helpers theirs (partner_combine_spans).
#[allow(clippy::too_many_arguments)]
fn tokens_spans(
    desc: u32,
    pieces: u32,
    tokens: u32,
    first_count: u32,
    output_base: u32,
    a: &AttentionShard,
    spans: u32,
    groups: u32,
) {
    let mut upper = [0u32; TT_MAX_HELPERS as usize];
    let quarter = if pieces > 1 { a.piece } else { 0 };
    let head_first = a.query_head_first % GROUP;
    for helper in 0..prefill_helpers() {
        let tile = 1 + helper;
        let g = div(tile, spans);
        let group_first = div(g * tokens + groups - 1, groups);
        let size = div((g + 1) * tokens + groups - 1, groups) - group_first;
        let first = group_first + div(rem(tile, spans) * size + spans - 1, spans);
        let end = group_first + div((rem(tile, spans) + 1) * size + spans - 1, spans);
        *upper.at_mut(helper) = if g < groups && first < end {
            partner_combine_post(
                desc,
                tokens,
                first,
                end,
                first_count,
                head_first,
                a.query_heads,
                output_base,
                helper,
                spans,
                g * spans,
            )
        } else {
            0
        };
    }
    let mine = div(div(tokens + groups - 1, groups) + spans - 1, spans);
    spans_read(0, mine, tokens, first_count, quarter, pieces, spans, 0, 0, TT_L1_HELPER_COORD_ADDR - 4, 0);
    for token in 0..mine {
        combine_spans(
            token,
            tokens,
            first_count + token,
            first_count + tokens - 1,
            quarter,
            pieces,
            spans,
            head_first,
            a.query_heads,
            output_base + token * a.query_slice(),
            token,
            mine,
        );
    }
    for helper in 0..prefill_helpers() {
        prefill_partner_wait(*upper.at(helper), helper);
    }
}

/// Attention for `tokens` positions from first_count - 1 whose keys and values are in the cache and queries staged
/// (`sinks` waited for here); each token's output heads (this shard's slice) to output_base, a slice apart. With a
/// spread cache this shard attends its piece's quarter of the positions for all eight of the group's heads, the
/// group exchanges the quarters' results, and each shard combines them for its own heads. With `helped` (decode) the
/// quarter's second half goes to this shard's helper, whose result the shard sends beside its own; otherwise
/// (prefill) its helpers attend the batch's later tokens (an even split over the group, the shard first), whose
/// results the shard sends with its own. On one chip (one piece) the helpers write their tokens' outputs. Once the
/// batch's quarter holds enough runs (spans), prefill splits the quarter's positions instead: the tiles become token
/// groups of `spans` tiles, each tile attends its group's tokens over its span, and the group's tiles then combine the
/// spans of their share of its tokens (tokens_spans), as the quarter's results across chips.
pub fn tokens(
    desc: &LayerDesc,
    sinks: Sinks,
    tokens: u32,
    first_count: u32,
    output_base: u32,
    a: &AttentionShard,
    helped: bool,
) {
    let desc_addr = desc.addr();
    let cache = KvCache::of(desc);
    let tiles = if helped { 1 } else { 1 + prefill_helpers() };
    let mut upper = [0u32; TT_MAX_HELPERS as usize];
    sinks.wait();
    profile::stage(TT_PROFILE_KVCACHE);
    // Across chips one piece is a decode token's sliding layer, which keeps its tokens.
    let one = SHARDS <= TT_GPT_OSS_KV_HEADS || cache.pieces == 1;
    let helpers = if SHARDS <= TT_GPT_OSS_KV_HEADS || !one { tiles - 1 } else { 0 };
    let head_first = a.query_head_first % GROUP;
    let sink_first = a.query_head_first - head_first;
    let halves = helped as u32;
    // The batch's split: `spans` spans of the quarter's positions, `groups` token groups of that many tiles.
    let split_count = first_count + tokens - 1;
    let split_rows = if helpers != 0 {
        quarter_rows(split_count, if cache.pieces > 1 { a.piece } else { 0 }, cache.pieces)
    } else {
        0
    };
    let spans = if helpers != 0 { spans(split_rows, tiles) } else { 1 };
    let groups = div(tiles, spans);
    let split = if spans > 1 { spans } else { 0 };
    let kept = if helpers != 0 { div(tokens + groups - 1, groups) } else { tokens };
    // A decode token's helper runs once the quarter holds more than helper_runs() runs (first_half_rows); only with
    // a spread cache.
    let helper = !one && helped && first_count > (helper_runs() * cache.pieces + a.piece) * QUARTER_RUN;
    let sequence = if helper { helper_start(desc_addr, first_count, sink_first) } else { 0 };
    for h in 0..helpers {
        let g = div(1 + h, spans);
        let first = div(g * tokens + groups - 1, groups);
        let end = div((g + 1) * tokens + groups - 1, groups);
        let span = rem(1 + h, spans);
        let busy = g < groups && first < end && (split == 0 || span_first(split_rows, span, spans) < split_rows);
        *upper.at_mut(h) = if busy {
            partner_attention_post(desc_addr, tokens, first, end, first_count, sink_first, h, span, split, split_count)
        } else {
            0
        };
    }
    if one {
        pass(
            &cache,
            a.query_head_first,
            a.query_heads,
            kept,
            first_count,
            output_base,
            PassScope { save_groups: tokens, spans: split, split_count, ..PassScope::default() },
        );
    } else {
        pass(
            &cache,
            sink_first,
            GROUP,
            kept,
            first_count,
            0,
            PassScope {
                quarter: a.piece,
                half: halves,
                save_groups: tokens,
                spans: split,
                split_count,
                ..PassScope::default()
            },
        );
    }
    if helper {
        wait_equal(TT_L1_HELPER_DONE_ADDR, sequence);
    }
    for h in 0..helpers {
        prefill_partner_wait(*upper.at(h), h);
    }
    if split != 0 {
        tokens_spans(desc_addr, cache.pieces, tokens, first_count, output_base, a, spans, groups);
    }
    if one {
        return;
    }
    // Each result is stored and read back before its arrival increments, and this shard combines only after every
    // arrival. A peer's next results can't come early: every peer first waits at an output gather for this shard's
    // outputs, each packed after the combine read the results. Nor can the helper's: its next task follows the next
    // combine.
    mesh::group_range(
        TT_ATTENTION_OUTPUT_SAVE_L1_ADDR,
        (a.piece << halves) * tokens * TT_ATTENTION_PARTIAL_BYTES,
        if helper { 2 } else { 1 } * tokens * TT_ATTENTION_PARTIAL_BYTES,
        a.group_first,
        a.kv_group,
    );
    // Each helper combines an even share of the tokens, this shard the first.
    let share = |tile: u32| div(tile * tokens + tiles - 1, tiles);
    for h in 0..tiles - 1 {
        let (first, end) = (share(1 + h), share(2 + h));
        *upper.at_mut(h) = if first < end {
            partner_combine_post(
                desc_addr,
                tokens,
                first,
                end,
                first_count,
                head_first,
                a.query_heads,
                output_base,
                h,
                0,
                0,
            )
        } else {
            0
        };
    }
    for token in 0..share(1) {
        let output = output_base + token * a.query_slice();
        combine(token, tokens, first_count + token, cache.pieces, halves, head_first, a.query_heads, output);
    }
    for h in 0..tiles - 1 {
        prefill_partner_wait(*upper.at(h), h);
    }
}

/// A helper tile's loop: each decode task from its shard (helper_start, 32 shards) attends the second half of the
/// shard's quarter, stores the result in the shard's save for part 2 quarter + 1, then reports the task's sequence
/// number in the shard's TT_L1_HELPER_DONE_ADDR; each prefill task goes to the prefill dispatch. A helper never
/// joins the shards' barriers or exchanges.
#[inline(never)]
pub fn helper() -> ! {
    let task = TT_L1_HELPER_TASK_ADDR;
    let quarter = (mesh::shard_index() - TT_MAX_GLOBAL_SHARDS) % (SHARDS / TT_GPT_OSS_KV_HEADS).max(1);
    let shard = rd32(TT_L1_PARTNER_COORD_ADDR);
    let save = save_addr(0, 2 * quarter + 1, 1);
    let mut done = 0; // the host zeroed the task; a shard's first may already have arrived
    let mut prefill_done = 0; // likewise
    loop {
        while rd32(task + 12) == done && rd32(TASK) == prefill_done {
            fence();
        }
        if rd32(TASK) != prefill_done {
            prefill_done = rd32(TASK);
            fence(); // the task's other words arrived before its sequence number
            crate::prefill::passes::partner_task();
            continue;
        }
        done = rd32(task + 12);
        fence(); // the task's other words and the query faces arrived before its sequence number
        let desc = LayerDesc::at(rd32(task));
        Sinks::read(desc).wait();
        // The quarter's blocks from the helper's half on: the shard's half is whole runs, which are consecutive in
        // the quarter's piece.
        let mut cache = KvCache::of(desc);
        let count = rd32(task + 4);
        cache.piece.at_mut(quarter).addr += first_half_rows(quarter_rows(count, quarter, cache.pieces))
            / TT_ATTENTION_BLOCK_TOKENS
            * TT_ATTENTION_KEY_BLOCK_BYTES;
        pass(&cache, rd32(task + 8), GROUP, 1, count, 0, PassScope { quarter, half: 2, ..PassScope::default() });
        noc::write_async(shard, save, save, TT_ATTENTION_PARTIAL_BYTES, false);
        noc::wait_id(id::BLOCKING, 0);
        wr32(TT_L1_HELPER_DONE_ADDR, done);
        fence();
        while rd32(TT_L1_HELPER_DONE_ADDR) != done {}
        noc::write_async(shard, TT_L1_HELPER_DONE_ADDR, TT_L1_HELPER_DONE_ADDR, 4, false);
        noc::wait_id(id::BLOCKING, 0);
    }
}

/// The shard's slice of a token's attention output to every shard.
pub fn gather_output(output_base: u32, a: &AttentionShard) {
    let slice = a.query_slice();
    let chip_first = a.shard - a.shard % PEERS;
    mesh::allgather(output_base, a.shard * slice, slice);
    mesh::exchange_across_chips(output_base, chip_first * slice, PEERS * slice, 0, 1);
    profile::stage(TT_PROFILE_ATTENTION);
}

/// A decode token's attention (`count` positions, the newest at `position`); reads the output projection's first
/// strips during the output gather and returns them.
pub fn phase(desc: &LayerDesc, cache_mask: u32, position: u32, count: u32, q_ahead: Ahead) -> Ahead {
    let a = AttentionShard::get();
    let output_base = TT_ATTENTION_OUT_L1_ADDR;
    let sinks = Sinks::read(desc);
    inputs(desc, cache_mask, position, &a, q_ahead);
    stage_token(&a, cache_mask == FULL_CACHE_MASK && a.kv_group > 1);
    tokens(desc, sinks, 1, count, output_base + a.shard * a.query_slice(), &a, true);
    let o_ahead = output_read_ahead(desc, a.shard);
    gather_output(output_base, &a);
    o_ahead
}

/// The attention norm, reading Q's, K's and V's biases and Q's first strips meanwhile.
pub fn norm(desc: &LayerDesc) -> Ahead {
    let a = AttentionShard::get();
    let q = Next { weight: desc.query_weight.get(), blocks: a.q_end - a.q_start };
    matvec::bf16_bias_read_ahead(
        Format::Fp32,
        desc.query_bias.get().offset(a.q_start * TT_MVMUL_TILE_DIM * 4),
        a.q_end - a.q_start,
        TT_ATTENTION_QUERY_F32_L1_ADDR,
    );
    matvec::bf16_bias_read_ahead(
        Format::Fp32,
        desc.key_bias.get().offset(a.kv_start * TT_MVMUL_TILE_DIM * 4),
        a.kv_end - a.kv_start,
        TT_ATTENTION_KEY_F32_L1_ADDR + a.piece * TT_MVMUL_TILE_DIM * 4,
    );
    matvec::bf16_bias_read_ahead(
        Format::Bf16,
        desc.value_bias.get().offset(a.kv_start * TT_MVMUL_TILE_DIM * 2),
        a.kv_end - a.kv_start,
        TT_ATTENTION_VALUE_L1_ADDR + a.piece * TT_MVMUL_TILE_DIM * 2,
    );
    norm::rms_norm_to_bf16(
        TT_MOE_RESIDUAL_L1_ADDR,
        desc.attention_norm.get(),
        TT_MVMUL_B_L1_ADDR,
        TT_RMS_SCALAR_L1_ADDR,
        Some(&q),
        false,
        TT_RMS_WEIGHT_L1_ADDR,
    )
}

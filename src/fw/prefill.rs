// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

//! A prefill command: layer by layer over the prompt's tokens, the attention half in batches of up to
//! TT_MVMUL_ROWS_MAX rows (their norms, Q, K and V for all of them through token groups, their attention, the output
//! projection), then the MoE half for all of them (`passes` below). The order changes, not the arithmetic: token t of a
//! layer reads the cache rows the tokens before it wrote in that layer, as it would in order, and each row's values
//! are exactly decode's for its token.
use crate::attention::{
    self, AttentionShard, FULL_CACHE_MASK, KEY_TILES, KvCache, PassScope, RING_CACHE_MASK, Sinks, prefill_partner_send,
    prefill_partner_wait, prefill_partner_words,
};
use crate::constants::*;
use crate::gpt_oss::{first_token, is_sliding};
use crate::hw::{At, Rows, bf16_to_f32, div, fence, rd16, rd32, rem};
use crate::matvec::groups::{self, Chain, Tokens};

const ROWS_MAX: usize = BATCH_ROWS as usize; // a batch's rows (an attention pass's: TT_MVMUL_ROWS_MAX)
use crate::gpt_oss::norm::rms_norm_to_bf16;
use crate::isa::*;
use crate::layout::task::{self, Kind, KvTask, SlidingTask};
use crate::layout::{
    self, BATCH_ROWS, GROUPS, INPUT_BYTES, KEY_ROW_BYTES, KV_BLOCKS, LayerDesc, OUTPUT_GROUPS, PIECE_HEADS, PIECES,
    PREFILL, QUERY_ROW_BYTES, VALUE_ROW_BYTES, key_f32, kv, moe_input, norm, row_output, value, value_row,
};
use crate::matvec::{self, Ahead, Dram, read_strip};
use crate::mesh::noc::{self, id};
use crate::mesh::{self, PEERS, SHARDS, residual_block_bound, residual_elements, residual_first};
use crate::moe::add_f32_range;
use crate::profile;
use crate::sfpu;
use crate::tensix::{self, *};

/// This shard's prefill staging in DRAM, `offset` bytes in: each prompt token's post-attention norm output, then each
/// one's four down projection slices, then each one's owned residual slice (between layers).
pub fn stage(offset: u32) -> Dram {
    Dram { coord: rd32(TT_L1_PREFILL_STAGE_COORD_ADDR), addr: rd32(TT_L1_PREFILL_STAGE_SRC_ADDR) + offset }
}

/// This shard's residual slice.
#[inline(never)]
pub fn slot_bytes() -> u32 {
    residual_elements(mesh::shard_index(), SHARDS) * 4
}

/// Token `token`'s residual slot in the prefill staging in DRAM, past the norm outputs and the down slices.
#[inline(never)]
pub fn residual_stage(token: u32) -> Dram {
    stage(TT_PREFILL_MAX_TOKENS * (INPUT_BYTES + 4 * PREFILL.down_bytes) + token * slot_bytes())
}

/// A batch's residual slots in L1: row `row`'s owned slice.
pub fn residual_slot(row: u32) -> u32 {
    PREFILL.residual + row * slot_bytes()
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Move {
    Load,
    Save,
}

/// Tokens first..first + count's residual slots between DRAM and the batch's (rows 0..), in commands of at most
/// TT_NOC_MAX_BULK_BYTES under ID 0, once the caller has waited for the slots' earlier traffic. A load is complete
/// (with everything else under ID 0) when it returns.
pub fn residuals(first: u32, count: u32, direction: Move) {
    let stage = residual_stage(first);
    let bytes = count * slot_bytes();
    let mut done = 0;
    while done < bytes {
        let size = (bytes - done).min(TT_NOC_MAX_BULK_BYTES);
        match direction {
            Move::Save => noc::write_async(stage.coord, stage.addr + done, PREFILL.residual + done, size, false),
            Move::Load => noc::read_async(id::BLOCKING, stage.coord, stage.addr + done, PREFILL.residual + done, size),
        }
        done += TT_NOC_MAX_BULK_BYTES;
    }
    if direction == Move::Load {
        noc::wait_id(id::BLOCKING, 0);
    }
}

/// A batch's `rows` rows: each one's residual slice (in the batch's slots, or from `token` on, read from the rows'
/// saved residuals in DRAM into this tile's own slices) sent to the row's owner (local peer row % 8) and into every
/// courier's chip stage, and the chip stage posted to the other chips (norms() finishes it; on one chip the owners
/// have the whole rows once the barrier is past). Returns whether it posted (otherwise it copies nothing, and each
/// row is normalized by every peer).
fn norm_post(rows: u32, token: Option<u32>) -> bool {
    let shard = mesh::shard_index();
    let couriers = SHARDS / PEERS - 1;
    let bytes = slot_bytes();
    if rows < 2 {
        return false;
    }
    if let Some(token) = token {
        for i in 0..rows {
            let slot = residual_stage(token + i);
            noc::read_async(id::BLOCKING, slot.coord, slot.addr, norm::own(i), bytes);
        }
        noc::wait_id(id::BLOCKING, 0);
    }
    let owned = residual_first(shard, SHARDS) * 4;
    let chip_offset = residual_first(shard - shard % PEERS, SHARDS) * 4;
    for i in 0..rows {
        let source = if token.is_none() { residual_slot(i) } else { norm::own(i) };
        noc::write_async(mesh::peer_coord(i % PEERS), norm::input(i) + owned, source, bytes, true);
        for courier in 0..couriers {
            noc::write_async(
                mesh::peer_coord(courier),
                norm::STAGE + i * norm::CHIP_BYTES + owned - chip_offset,
                source,
                bytes,
                true,
            );
        }
    }
    noc::WRITE.wait_accepted();
    noc::wait_id(id::BLOCKING, 0);
    mesh::barrier();
    if couriers == 0 {
        return true;
    }
    // The chip stage's slices go out as the pieces at `chip_offset` of a row: each lands at its owner's row input.
    mesh::exchange_send(
        norm::STAGE - chip_offset,
        chip_offset,
        norm::CHIP_BYTES,
        norm::CHIP_BYTES,
        rows,
        TT_PCIE_STAGE_ADDR,
        1,
    );
    true
}

/// The norms of slots first..end (BF16, into moe_input). Posted, each row is normalized by its owner alone, which
/// then sends the output to the other local peers unwaited; with `barrier` (the batch's last group) every peer's
/// sends have landed once it passes; otherwise every peer takes part in every row's.
fn norm_group(weight: Dram, first: u32, end: u32, posted: bool, barrier: bool) {
    if !posted {
        let owned = residual_first(mesh::shard_index(), SHARDS) * 4;
        for row in first..end {
            noc::write_async(noc::own_coord(), norm::input(row) + owned, residual_slot(row), slot_bytes(), false);
            noc::wait_id(id::BLOCKING, 0);
            let _ = rms_norm_to_bf16(
                norm::input(row),
                weight,
                moe_input(row),
                norm::scalars(row),
                None,
                false,
                norm::weight(row),
            );
        }
        return;
    }
    let row = first + mesh::peer_index();
    let owner = row < end;
    if owner {
        let _ = rms_norm_to_bf16(
            norm::input(row),
            weight,
            moe_input(row),
            norm::scalars(row),
            None,
            true,
            norm::weight(row),
        );
    }
    if owner {
        mesh::group_send(moe_input(row), 0, INPUT_BYTES, 0, PEERS);
    }
    if barrier {
        mesh::group_barrier(0, PEERS);
    }
}

/// The next batch's norms (the first of tokens first..first + count), posted from their saved residuals while the
/// current batch still computes: across chips, its gather and exchange are then in flight under that work, and the
/// batch's norms() finishes them. Only between exchanges, and while nothing else uses the norm buffers. Returns
/// whether it posted (norms()' `posted`).
pub fn norms_ahead(first: u32, count: u32) -> bool {
    SHARDS > PEERS && norm_post(count.min(PREFILL.rows), Some(first))
}

/// The norms of a batch's `count` rows (their residual slices in the batch's slots; BF16 into moe_input): the rows'
/// gather and exchange (one for the batch), then eight rows a group. `posted`: norms_ahead posted them.
pub fn norms(weight: Dram, count: u32, posted: bool) {
    let gathered = posted || norm_post(count, None);
    if gathered && SHARDS > PEERS {
        mesh::exchange_finish(norm::input(0), norm::SET, count, true, TT_PCIE_STAGE_ADDR, None, 1);
    }
    let mut group = 0;
    while group < count {
        let end = (group + norm::ROWS).min(count);
        norm_group(weight, group, end, gathered, end == count);
        group += norm::ROWS;
    }
}

/// A token's BF16 vector of `columns` values into its slot of a token group set.
fn group_store(groups: u32, row: u32, src: u32, columns: u32) {
    groups::store_slot(
        src,
        columns / TT_MVMUL_TILE_DIM,
        groups + (row / 8) * columns * TT_MVMUL_GROUP_ROW_BYTES / TT_MVMUL_TILE_DIM,
        row % 8,
    );
}

/// The first `rows` moe_input slots into the token groups, eight rows a group: a gather, or a lone row's store.
pub fn inputs_to_groups(rows: u32) {
    let mut first = 0;
    while first < rows {
        let group_rows = (rows - first).min(8);
        let src: [u32; 8] = core::array::from_fn(|i| moe_input(first + i as u32));
        if group_rows > 1 {
            groups::store_gather(src.upto(group_rows), GROUPS + first / 8 * TT_PREFILL_DIM_GROUP_BYTES, TT_GPT_OSS_DIM);
        } else {
            group_store(GROUPS, first, src[0], TT_GPT_OSS_DIM);
        }
        first += 8;
    }
}

/// A BF16 matvec (`output` FP32 or BF16) for every row from the token groups at `groups`, each row's output at its
/// `outputs` entry onto the same bias, which the pack accumulates onto. `ahead`: the bias and first strips read ahead
/// (rows_read_ahead).
#[allow(clippy::too_many_arguments)]
pub fn rows_matvec(
    output: Format,
    weight: Dram,
    bias: Dram,
    columns: u32,
    blocks: u32,
    outputs: &[u32],
    groups: u32,
    ahead: Ahead,
) {
    let block_bytes = TT_MVMUL_TILE_DIM * if output == Format::Fp32 { 4 } else { 2 };
    if ahead.count == 0 {
        for &o in outputs {
            noc::read_async(id::BLOCKING, bias.coord, bias.addr, o, blocks * block_bytes);
        }
    }
    let tokens = Tokens { input_base: groups, outputs, bfp8_tile_bytes: TT_SWIGLU_TILE_BYTES };
    let mut t = Tensix::assume_idle();
    groups::dram(&mut t.bf16_matvec(output, true), weight, columns, 0, blocks, &tokens, block_bytes, ahead, Chain::Off);
}

/// A rows_matvec's bias (under each of `outputs`) and first two strips (into staging buffers `buffer` and the next;
/// `buffer` 0 or 1), read under IDs 2 and 3 while the tile does something else, which must leave them alone: the
/// matvec then starts from them instead of from a cold read.
#[inline(never)]
fn rows_read_ahead(
    output: Format,
    weight: Dram,
    bias: Dram,
    columns: u32,
    blocks: u32,
    outputs: &[u32],
    buffer: u32,
) -> Ahead {
    for &o in outputs {
        matvec::bf16_bias_read_ahead(output, bias, blocks, o);
    }
    let bytes = columns * 32;
    let mut ahead = Ahead { buffer, count: 0 };
    while ahead.count < 2 && ahead.count < blocks {
        read_strip(
            weight,
            ahead.count * bytes,
            bytes,
            TT_BF16_STAGE_L1_ADDR + (buffer + ahead.count) * bytes,
            id::AHEAD + ahead.count,
        );
        ahead.count += 1;
    }
    ahead
}

/// K's and V's weights and biases (this shard's rows).
#[derive(Clone, Copy)]
struct KvWeights {
    k_weight: Dram,
    k_bias: Dram,
    v_weight: Dram,
    v_bias: Dram,
}

/// A batch's K and V (this shard's blocks; FP32 and BF16) for its rows from the batch's token groups, into `key` and
/// `value` (one entry a row).
fn kv_matvecs(w: KvWeights, key: &[u32], value: &[u32]) {
    rows_matvec(Format::Fp32, w.k_weight, w.k_bias, TT_GPT_OSS_DIM, KV_BLOCKS, key, GROUPS, Ahead::default());
    rows_matvec(Format::Bf16, w.v_weight, w.v_bias, TT_GPT_OSS_DIM, KV_BLOCKS, value, GROUPS, Ahead::default());
}

/// A batch's K and V to this shard's first helper (partner_kv; the rows, the weights and biases, the first rows'
/// outputs). Returns the task's sequence number.
#[cold]
fn partner_kv_post(count: u32, w: KvWeights, key: u32, value: u32) -> u32 {
    prefill_partner_words(0);
    let t: &KvTask = task::block();
    t.head.kind.set(Kind::Kv as u32);
    t.count.set(count);
    t.k_weight.set(w.k_weight);
    t.k_bias.set(w.k_bias);
    t.v_weight.set(w.v_weight);
    t.v_bias.set(w.v_bias);
    t.key.set(key);
    t.value.set(value);
    prefill_partner_send(task::KV_LAST, value, 0, 0, 0)
}

/// On a helper: a batch's K and V (partner_kv_post) from the shard's token groups, read into its own, and each row's
/// outputs written back into the shard's rows.
#[cold]
pub fn partner_kv(worker: u32) {
    let t: &KvTask = task::block();
    let count = t.count.get();
    let bytes = count.div_ceil(8) * TT_PREFILL_DIM_GROUP_BYTES;
    let mut done = 0;
    while done < bytes {
        noc::read_async(id::BLOCKING, worker, GROUPS + done, GROUPS + done, (bytes - done).min(TT_NOC_MAX_BULK_BYTES));
        done += TT_NOC_MAX_BULK_BYTES;
    }
    let (key0, value0) = (t.key.get(), t.value.get());
    let mut key = Rows::<u32, ROWS_MAX>::new();
    key.fill(count, |row| key0 + row * KEY_ROW_BYTES);
    let mut value = Rows::<u32, ROWS_MAX>::new();
    value.fill(count, |row| value0 + row * VALUE_ROW_BYTES);
    noc::wait_id(id::BLOCKING, 0);
    let w = KvWeights {
        k_weight: t.k_weight.get(),
        k_bias: t.k_bias.get(),
        v_weight: t.v_weight.get(),
        v_bias: t.v_bias.get(),
    };
    kv_matvecs(w, key.upto(count), value.upto(count));
    // The piece's rows are together: one write of the keys, one of the values (the first row's to the last's).
    noc::write_async(worker, key0, key0, count * KEY_ROW_BYTES, false);
    noc::write_async(worker, value0, value0, (count - 1) * VALUE_ROW_BYTES + KV_BLOCKS * TT_MVMUL_TILE_DIM * 2, false);
}

/// An attention pass's keys roped as attention::rope ropes a head, from their FP32 pieces (the batch's rows from
/// `base`) into each row's roped key (kv): slice s of row r (block s % KV_BLOCKS of row base + r of piece s / KV_BLOCKS)
/// into Dst row s, and into its half-swapped row of the upper half. BRISC waits for the last pack.
fn key_rope(count: u32, base: u32) {
    const { assert!(TT_GPT_OSS_HEAD_SIZE == 64) }; // sfpu_rope_body's four tiles a head
    setup_f32_sfpu(Format::Bf16);
    pack_source_y_stride(32);
    for row in 0..count {
        set_base_pipelined(Base::Unpack0, TT_PREFILL_ROPE_L1_ADDR + row * TT_PREFILL_ROPE_BYTES);
        tti!(SetAdcXx { adcs: ADC_UNPACK0, x_end: 63, x_start: 0 });
        tti!(StallWait { stall: STALL_UNPACK, wait: WAIT_SFPU }); // the row before's sfpu_rope_body reads the upper half
        unpack_f32_to_dst_block(0, 256);
        unpack_f32_to_dst_block(1, 260);
        tti!(StallWait { stall: STALL_SFPU, wait: WAIT_UNPACK0 });
        sfpu::sfpu_rope_coefficients_body();
        tti!(StallWait { stall: STALL_THCON, wait: WAIT_PACK }); // the row before's pack
        set_base_pipelined(Base::Pack, kv(row));
        tti!(SetAdcXx { adcs: ADC_UNPACK0, x_end: 15, x_start: 0 });
        tti!(StallWait { stall: STALL_UNPACK, wait: WAIT_SFPU }); // the coefficients are in LRegs before their Dst rows are reused
        for slice in 0..KEY_TILES {
            set_base_pipelined(
                Base::Unpack0,
                key_f32(slice / KV_BLOCKS, base + row) + slice % KV_BLOCKS * TT_MVMUL_TILE_DIM * 4,
            );
            unpack_f32_to_dst_block(0, slice);
            unpack_f32_to_dst_block(0, 256 + (slice + 2) % KEY_TILES);
        }
        tti!(StallWait { stall: STALL_SFPU, wait: WAIT_UNPACK0 });
        sfpu::sfpu_rope_body();
        tti!(StallWait { stall: STALL_PACK, wait: WAIT_SFPU });
        tti!(Pacr { addr_mod: 2, last: true, ..Pacr::ALL });
        tti!(RESET_DST_RWC);
    }
    tensix::wait(WAIT_PACK);
    tti!(SetAdcXx { adcs: ADC_UNPACK0, x_end: 63, x_start: 0 });
    tti!(SetAdc { adcs: ADC_UNPACK0, channel: Channel::Ch0, dim: Dim::Z, value: 0 });
}

/// An attention pass's inputs, `count` rows from `position` (the batch's from row `base`): the rows' queries (FP32,
/// this shard's heads, at `query`, a row output apart) roped with their RoPE tables into this shard's piece of the queries, its key and value
/// pieces (already in their rows); this shard's pieces sent to the KV head group, a send each, and one barrier; the
/// keys roped; each row's key and value into the cache (by one shard of the group: the piece holding the row, or row %
/// kv_group when the cache is one piece), and its eight heads' queries staged for its pass (a sliding layer's only on
/// the shard attending it, row % kv_group). The gather's barrier is the first after the batch's ring reads
/// (sliding_attention).
fn attention_inputs(
    desc: &LayerDesc,
    cache_mask: u32,
    position: u32,
    count: u32,
    base: u32,
    query: u32,
    a: &AttentionShard,
    sliding: bool,
) {
    let cache = KvCache::of(desc);
    let first = a.piece * TT_MVMUL_ROWS_MAX; // this shard's piece's first row of queries
    let kv_first = a.piece * BATCH_ROWS + base; // and of keys and values
    // A value piece's rows sit as far into their 64-byte lines as the piece's bias.
    let value_at = if KV_BLOCKS % 2 != 0 { a.kv_start % 2 * TT_MVMUL_TILE_DIM * 2 } else { 0 };

    attention::rope(
        query,
        layout::query(a.piece, 0),
        a.query_heads,
        true,
        count,
        TT_PREFILL_ROPE_L1_ADDR,
        PREFILL.row_output_bytes,
        QUERY_ROW_BYTES,
    );
    if a.kv_group > 1 {
        mesh::group_send(
            TT_PREFILL_QUERY_L1_ADDR,
            first * QUERY_ROW_BYTES,
            count * QUERY_ROW_BYTES,
            a.group_first,
            a.kv_group,
        );
        mesh::group_send(
            TT_PREFILL_KEY_F32_L1_ADDR,
            kv_first * KEY_ROW_BYTES,
            count * KEY_ROW_BYTES,
            a.group_first,
            a.kv_group,
        );
        mesh::group_send(
            TT_PREFILL_VALUE_L1_ADDR,
            kv_first * VALUE_ROW_BYTES + value_at,
            (count - 1) * VALUE_ROW_BYTES + KV_BLOCKS * TT_MVMUL_TILE_DIM * 2,
            a.group_first,
            a.kv_group,
        );
        mesh::peer_writes_wait();
        mesh::group_range(0, 0, 0, a.group_first, a.kv_group);
    }
    key_rope(count, base);
    attention::faces_begin();
    for row in 0..count {
        let cache_row = (position + row) & cache_mask;
        let (piece, piece_block, _) = cache.block(cache_row / TT_ATTENTION_BLOCK_TOKENS);
        let writer = if cache.pieces == 1 { rem(row, a.kv_group) } else { piece };
        if writer == a.piece {
            let dram = *cache.piece.at(piece);
            attention::write_cache_vector(dram, 0, piece_block, cache_row, kv(row));
            for tile in 0..KEY_TILES {
                attention::write_cache_slice(
                    dram,
                    cache.value_offset,
                    piece_block,
                    cache_row,
                    tile,
                    value(base + row, tile),
                );
            }
        }
        if !sliding || rem(row, a.kv_group) == a.piece {
            attention::faces_row(
                layout::query(0, row),
                layout::query(1, 0) - layout::query(0, 0),
                PIECES,
                PIECE_HEADS,
                attention::faces(row * TT_GPT_OSS_QUERY_GROUP),
            );
        }
    }
    attention::faces_end();
    noc::wait_id(id::BLOCKING, 0);
    // A full layer's pass reads rows of the cache other shards of the group wrote.
    if !sliding && a.kv_group > 1 {
        mesh::group_range(0, 0, 0, a.group_first, a.kv_group);
    }
}

/// A sliding pass's second copy of the ring, past the first in the chunk buffers.
const RING_COPY: u32 = TT_GPT_OSS_SLIDING_WINDOW * TT_ATTENTION_CACHE_ROW_BYTES;
const _: () = assert!(2 * RING_COPY <= TT_ATTENTION_SCORE_CHUNK_TOKENS * TT_ATTENTION_CACHE_ROW_BYTES);

/// Attention in a sliding-window layer for an attention pass's `count` rows at positions `first`.. (the batch's from
/// row `base`; their inputs as for attention_inputs); each row's output slice (this shard's heads) to its slot at
/// TT_PREFILL_ATTENTION_OUT_L1_ADDR (the pass's rows from slot 0). Row r is attended by shard r % kv_group; its rows
/// are split over it and its helpers (sliding_rows), the shard first.
#[inline(never)]
fn sliding_attention(desc: &LayerDesc, sinks: Sinks, layer: u32, first: u32, count: u32, base: u32, query: u32) {
    let a = AttentionShard::get();
    let rows = div(count + a.kv_group - 1 - a.piece, a.kv_group);
    let tiles = 1 + TT_HELPERS;
    let share = |tile: u32| div(tile * rows + tiles - 1, tiles);
    // The ring is read into L1 once, before any of the rows' writes (the inputs' gather waits for the whole KV head
    // group), and when helpers get rows, again past it (RING_COPY on), for them to copy.
    let cache = KvCache::of(desc);
    let ring_blocks = TT_GPT_OSS_SLIDING_WINDOW / TT_ATTENTION_BLOCK_TOKENS;
    let copies: u32 = if share(1) < rows { 2 } else { 1 };
    for copy in 0..copies {
        let keys = TT_ATTENTION_KEY_CHUNK_L1_ADDR + copy * RING_COPY;
        attention::load_blocks(&cache, 0, 0, 0, ring_blocks, keys, id::BLOCKING);
        let values = TT_ATTENTION_VALUE_CHUNK_L1_ADDR + copy * RING_COPY;
        attention::load_blocks(&cache, cache.value_offset, 0, 0, ring_blocks, values, id::SECOND);
    }
    noc::wait_id(id::BLOCKING, 0);
    sinks.wait(); // and the ring's values, read under the same ID
    attention_inputs(desc, RING_CACHE_MASK, first, count, base, query, &a, true);
    fence(); // BRISC reads the sinks in the pass
    let mut upper = [0u32; TT_HELPERS as usize];
    for (helper, sequence) in (0..TT_HELPERS).zip(&mut upper) {
        *sequence = partner_sliding_post(desc, layer, first, base, share(1 + helper), share(2 + helper), helper);
    }
    sliding_rows(desc, layer, first, base, 0, share(1), noc::column(noc::own_coord()));
    for helper in 0..TT_HELPERS {
        prefill_partner_wait(*upper.at(helper), helper);
    }
    if a.kv_group > 1 {
        mesh::group_range(0, 0, 0, a.group_first, a.kv_group);
    }
    profile::stage(TT_PROFILE_ATTENTION);
}

/// A sliding-window pass's rows start..end of the shard's to helper `helper` (partner_sliding). Returns the task's
/// sequence number, 0 with no rows.
#[cold]
fn partner_sliding_post(desc: &LayerDesc, layer: u32, first: u32, base: u32, start: u32, end: u32, helper: u32) -> u32 {
    if start == end {
        return 0;
    }
    prefill_partner_words(helper);
    let t: &SlidingTask = task::block();
    t.head.kind.set(Kind::Sliding as u32);
    t.head.desc.set(desc.addr());
    t.layer.set(layer);
    t.first.set(first);
    t.base.set(base);
    t.start.set(start);
    t.end.set(end);
    prefill_partner_send(task::SLIDING_LAST, end, 0, 0, helper)
}

/// A tile's share of a sliding-window pass's rows (sliding_attention): its shard's rows start..end (row piece + i *
/// kv_group for i in start..end), each attended after the ring's L1 copy is brought up to it from the rows' keys and
/// values (kv), as the ring is when the row attends it token by token, and its output slices sent to the KV head
/// group's shards (in `column`, its shard's).
fn sliding_rows(desc: &LayerDesc, layer: u32, first: u32, base: u32, start: u32, end: u32, column: u32) {
    let a = AttentionShard::get();
    let attended = a.query_slice();
    let cache = KvCache::of(desc);
    let ring = Dram { coord: noc::own_coord(), addr: TT_ATTENTION_KEY_CHUNK_L1_ADDR };
    let ring_values = TT_ATTENTION_VALUE_CHUNK_L1_ADDR - TT_ATTENTION_KEY_CHUNK_L1_ADDR;
    // Every row's pass starts from the same state: each head's maximum its sink, its denominator the sink's term.
    let sink_first = a.query_head_first - a.query_head_first % TT_GPT_OSS_QUERY_GROUP;
    let maximum: [f32; TT_GPT_OSS_QUERY_GROUP as usize] =
        core::array::from_fn(|h| bf16_to_f32(rd16(TT_ATTENTION_SINK_L1_ADDR + (sink_first + h as u32) * 2)));
    attention::stats_store(&maximum, &[1.0; TT_GPT_OSS_QUERY_GROUP as usize], 1);
    let mut ring_rows = 0;
    for i in start..end {
        let row = a.piece + i * a.kv_group;
        let position = first + row;
        while ring_rows <= row {
            let ring_row = (first + ring_rows) & RING_CACHE_MASK;
            attention::write_cache_vector(ring, 0, ring_row / TT_ATTENTION_BLOCK_TOKENS, ring_row, kv(ring_rows));
            for tile in 0..KEY_TILES {
                attention::write_cache_slice(
                    ring,
                    ring_values,
                    ring_row / TT_ATTENTION_BLOCK_TOKENS,
                    ring_row,
                    tile,
                    value(base + ring_rows, tile),
                );
            }
            ring_rows += 1;
        }
        noc::wait_id(id::BLOCKING, 0);
        attention::pass(
            &cache,
            sink_first,
            TT_GPT_OSS_QUERY_GROUP,
            1,
            position + 1 - first_token(layer, position),
            TT_ATTENTION_OUT_L1_ADDR,
            PassScope {
                face_row: row * TT_GPT_OSS_QUERY_GROUP,
                preloaded: true,
                stats_stored: true,
                ..PassScope::default()
            },
        );
        // Each shard of the group its heads' slice.
        for peer in 0..a.kv_group {
            noc::write_async(
                noc::in_column(mesh::peer_coord(a.group_first + peer), column),
                TT_PREFILL_ATTENTION_OUT_L1_ADDR + row * attended,
                TT_ATTENTION_OUT_L1_ADDR + peer * attended,
                attended,
                false,
            );
        }
        noc::wait_id(id::BLOCKING, 0);
    }
}

/// On a helper: its share of a sliding-window pass's rows (sliding_attention), from the shard's second copy of the ring
/// as read, the pass's keys and values and the share's staged queries.
#[cold]
pub fn partner_sliding(worker: u32) {
    let t: &SlidingTask = task::block();
    let desc = LayerDesc::at(t.head.desc.get());
    let a = AttentionShard::get();
    let (start, end) = (t.start.get(), t.end.get());
    let last = a.piece + (end - 1) * a.kv_group;
    let (keys, values) = (TT_ATTENTION_KEY_CHUNK_L1_ADDR, TT_ATTENTION_VALUE_CHUNK_L1_ADDR);
    noc::read_async(id::BLOCKING, worker, keys + RING_COPY, keys, RING_COPY);
    noc::read_async(id::BLOCKING, worker, values + RING_COPY, values, RING_COPY);
    // The pass's keys and the batch's values, which follow them.
    let values_end = TT_PREFILL_VALUE_L1_ADDR + PIECES * BATCH_ROWS * VALUE_ROW_BYTES;
    noc::read_async(id::BLOCKING, worker, kv(0), kv(0), values_end - kv(0));
    let faces = attention::faces((a.piece + start * a.kv_group) * TT_GPT_OSS_QUERY_GROUP);
    let faces_end = attention::faces(last * TT_GPT_OSS_QUERY_GROUP) + TT_ATTENTION_QUERY_FACE_BYTES;
    noc::read_async(id::BLOCKING, worker, faces, faces, faces_end - faces);
    Sinks::read(desc).wait();
    noc::wait_id(id::BLOCKING, 0);
    fence(); // BRISC reads the sinks
    sliding_rows(desc, t.layer.get(), t.first.get(), t.base.get(), start, end, noc::column(worker));
}

/// This shard's Q weight and bias (its rows' blocks).
fn query_weights(desc: &LayerDesc, a: &AttentionShard) -> (Dram, Dram) {
    (desc.query_weight.get(), desc.query_bias.get().offset(a.q_start * TT_MVMUL_TILE_DIM * 4))
}

const Q_BLOCKS: u32 = TT_QUERY_ROW_BLOCKS / SHARDS;

/// Q's bias (into a batch's `count` rows' outputs) and first strips (into staging buffers `buffer` and the next), read
/// ahead while the batch's norms run, or, across chips, while the batch before's outputs are gathered.
fn query_read_ahead(desc: &LayerDesc, a: &AttentionShard, count: u32, buffer: u32) -> Ahead {
    let (weight, bias) = query_weights(desc, a);
    let mut query = Rows::<u32, ROWS_MAX>::new();
    query.fill(count, row_output);
    rows_read_ahead(Format::Fp32, weight, bias, TT_GPT_OSS_DIM, Q_BLOCKS, query.upto(count), buffer)
}

/// Q, K and V for a batch's `count` rows from its token groups: Q into the rows' outputs, K and V into their rows.
/// `q_ahead`: Q's bias and first strips read ahead (query_read_ahead).
#[inline(never)]
fn qkv(desc: &LayerDesc, count: u32, q_ahead: Ahead) {
    const F32_BLOCK: u32 = TT_MVMUL_TILE_DIM * 4;
    const BF16_BLOCK: u32 = TT_MVMUL_TILE_DIM * 2;
    let a = AttentionShard::get();
    let mut query = Rows::<u32, ROWS_MAX>::new();
    query.fill(count, row_output);
    // The key and value pieces straight into this shard's piece rows (each as far into a 64-byte line as the shard's
    // bias, which the pack accumulates onto: a read keeps them).
    let value_at = if KV_BLOCKS % 2 != 0 { a.kv_start % 2 * BF16_BLOCK } else { 0 };
    let key_of = |row: u32| key_f32(a.piece, row);
    let value_of = |row: u32| value_row(a.piece, row) + value_at;
    let (q_weight, q_bias) = query_weights(desc, &a);
    let w = KvWeights {
        k_weight: desc.key_weight.get(),
        k_bias: desc.key_bias.get().offset(a.kv_start * F32_BLOCK),
        v_weight: desc.value_weight.get(),
        v_bias: desc.value_bias.get().offset(a.kv_start * BF16_BLOCK),
    };
    // K and V on the first helper (partner_kv) while this shard computes Q.
    let kv_task = partner_kv_post(count, w, key_of(0), value_of(0));
    rows_matvec(Format::Fp32, q_weight, q_bias, TT_GPT_OSS_DIM, Q_BLOCKS, query.upto(count), GROUPS, q_ahead);
    prefill_partner_wait(kv_task, 0);
}

/// A batch's output projection: this shard's blocks of the attention output's projection for each row, onto the
/// bias, into `outputs` from the token groups at `groups`.
struct Projection<'a> {
    weight: Dram,
    bias: Dram,
    blocks: u32,
    outputs: &'a [u32],
    groups: u32,
}

impl Projection<'_> {
    /// Its bias and first strips (staging buffers 1 and 2: buffer 0 holds the attention outputs until they are
    /// gathered), read while the outputs are gathered.
    fn read_ahead(&self) -> Ahead {
        rows_read_ahead(Format::Fp32, self.weight, self.bias, TT_GPT_OSS_QUERY_WIDTH, self.blocks, self.outputs, 1)
    }

    fn run(&self, ahead: Ahead) {
        rows_matvec(
            Format::Fp32,
            self.weight,
            self.bias,
            TT_GPT_OSS_QUERY_WIDTH,
            self.blocks,
            self.outputs,
            self.groups,
            ahead,
        );
    }
}

/// Row `row`'s attention output slot (its slice at TT_PREFILL_ATTENTION_OUT_L1_ADDR + slot * the slice) in a batch of
/// `count` rows: each attention pass's outputs start at slot 0, so with two passes the first's sit a pass up.
fn slot(count: u32, row: u32) -> u32 {
    if count <= TT_MVMUL_ROWS_MAX {
        row
    } else if row < TT_MVMUL_ROWS_MAX {
        row + TT_MVMUL_ROWS_MAX
    } else {
        row - TT_MVMUL_ROWS_MAX
    }
}

/// A batch's attention outputs (each shard its heads' slice of each row) gathered whole on every shard as the output
/// projection's token groups (OUTPUT_GROUPS): once every local peer has combined (the barrier), each shard puts its
/// slices into its group rows, then one local gather and, across chips, one exchange posted on NoC 1, of a piece a
/// group. With `next_qkv`, the next batch's rows' Q, K and V (their norms are done) are computed while the
/// exchange is in flight, Q from its bias and first strips read under the gather. The projection's bias and first
/// strips are read before the exchange's wait (after the next Q, K and V, which use the staging buffers and the token
/// groups the bias goes into); returns them.
#[inline(never)]
fn attention_outputs(count: u32, a: &AttentionShard, next_qkv: Option<(&LayerDesc, u32)>, o: &Projection) -> Ahead {
    const MAX_GROUPS: usize = ROWS_MAX / 8;
    let slice = a.query_slice();
    let bytes = a.query_heads * TT_GPT_OSS_HEAD_SIZE * TT_MVMUL_GROUP_ROW_BYTES / TT_MVMUL_TILE_DIM;
    let groups = count.div_ceil(8);
    // Read now, under the gather: on one chip the projection's bias and first strips, across chips the next batch's
    // Q's.
    let early = if SHARDS == PEERS { Some(o.read_ahead()) } else { None };
    let q_ahead = next_qkv.map_or(Ahead::default(), |(desc, next)| query_read_ahead(desc, a, next, 1));
    let mut offsets = [0u32; MAX_GROUPS];
    let mut sizes = [0u32; MAX_GROUPS];
    mesh::barrier();
    // Eight rows a group: a gather, or a lone row's store.
    for group in 0..groups {
        let group_rows = (count - group * 8).min(8);
        let base = OUTPUT_GROUPS + group * TT_PREFILL_GROUP_BYTES + a.shard * bytes;
        let src: [u32; 8] =
            core::array::from_fn(|i| TT_PREFILL_ATTENTION_OUT_L1_ADDR + slot(count, group * 8 + i as u32) * slice);
        if group_rows > 1 {
            groups::store_gather(src.upto(group_rows), base, slice / 2);
        } else {
            groups::store_slot(src[0], slice / 2 / TT_MVMUL_TILE_DIM, base, 0);
        }
        *offsets.at_mut(group) = a.shard * bytes;
        *sizes.at_mut(group) = bytes;
    }
    mesh::allgather_strided(OUTPUT_GROUPS, TT_PREFILL_GROUP_BYTES, offsets.upto(groups), sizes.upto(groups), PEERS);
    if let Some(ahead) = early {
        profile::stage(TT_PROFILE_ATTENTION);
        return ahead;
    }
    mesh::exchange_send(
        OUTPUT_GROUPS,
        (a.shard - a.shard % PEERS) * bytes,
        PEERS * bytes,
        TT_PREFILL_GROUP_BYTES,
        groups,
        TT_PCIE_STAGE_ADDR,
        1,
    );
    if let Some((desc, next)) = next_qkv {
        profile::stage(TT_PROFILE_ATTENTION);
        qkv(desc, next, q_ahead);
        profile::stage(TT_PROFILE_QKV);
    }
    let ahead = o.read_ahead();
    mesh::exchange_finish(OUTPUT_GROUPS, TT_PREFILL_GROUP_BYTES, groups, false, TT_PCIE_STAGE_ADDR, None, 1);
    profile::stage(TT_PROFILE_ATTENTION);
    ahead
}

/// attention_half's state between a layer's batches (across chips).
#[derive(Clone, Copy, Default)]
pub struct Batches {
    /// The next norms to finish were posted (norms_ahead).
    posted: bool,
    /// This batch's norms and Q, K and V were done in the batch before.
    ready: bool,
}

/// An attention pass's RoPE tables, `rows` positions from `position`, read under ID 0.
fn rope_tables(position: u32, rows: u32) {
    noc::read_async(
        id::BLOCKING,
        rd32(TT_L1_ROPE_COORD_ADDR),
        rd32(TT_L1_ROPE_SRC_ADDR) + position * TT_PREFILL_ROPE_BYTES,
        TT_PREFILL_ROPE_L1_ADDR,
        rows * TT_PREFILL_ROPE_BYTES,
    );
}

/// One layer's attention half for a batch of `count` prompt tokens from `first_token`: their norms, then Q, K and V
/// for all of them (each weight strip read once), their attention (a token a pass in a sliding-window layer, one
/// pass in a full one), then the output projection for all of them. Across chips the batch after (`next` rows) has
/// its norms posted ahead, under this batch's Q, K and V or output projection; once they are, its norms are finished
/// after this batch's attention and its Q, K and V computed under this batch's output exchange.
#[inline(never)]
pub fn attention_half(
    desc: &LayerDesc,
    layer: u32,
    first_position: u32,
    first_token: u32,
    count: u32,
    next: u32,
    mut state: Batches,
) -> Batches {
    const F32_BLOCK: u32 = TT_MVMUL_TILE_DIM * 4;
    const { assert!(TT_MVMUL_ROWS_MAX * TT_PREFILL_ROPE_BYTES <= TT_NOC_MAX_BULK_BYTES) };
    let shard = mesh::shard_index();
    let me = noc::own_coord();
    let a = AttentionShard::get();
    let norm = desc.attention_norm.get();
    let position = first_position + first_token;

    // The first attention pass's RoPE tables and the rows' residual slots, under ID 0, once the last batch's slots
    // are saved.
    noc::wait_id(id::BLOCKING, 0);
    rope_tables(position, count.min(TT_MVMUL_ROWS_MAX));
    residuals(first_token, count, Move::Load);
    if !state.ready {
        let q_ahead = query_read_ahead(desc, &a, count, 0);
        norms(norm, count, state.posted);
        inputs_to_groups(count);
        state = Batches { posted: next != 0 && norms_ahead(first_token + count, next), ready: false };
        profile::stage(TT_PROFILE_NORM);
        qkv(desc, count, q_ahead);
        profile::stage(TT_PROFILE_QKV);
    }
    let ahead = next.min(PREFILL.rows);
    let pipelined = state.posted;

    // The projections overwrite the rows' Q, K and V, which their attention consumed; across chips they go into the
    // token groups instead, which Q, K and V are done with (the rows' outputs may hold the batch after's Q), and read
    // the gathered groups.
    let mut output = Rows::<u32, ROWS_MAX>::new();
    output.fill(count, |row| if SHARDS > PEERS { GROUPS + row * TT_PREFILL_VECTOR_BYTES } else { row_output(row) });
    let first_block = residual_block_bound(shard, SHARDS);
    let o = Projection {
        weight: desc.attention_output_weight.get(),
        bias: desc.attention_output_bias.get().offset(first_block * F32_BLOCK),
        blocks: residual_block_bound(shard + 1, SHARDS) - first_block,
        outputs: output.upto(count),
        groups: OUTPUT_GROUPS,
    };

    // Each row's attention output slice (this shard's heads) goes to its slot of the pass output, then the rows'
    // outputs are gathered all at once (attention_outputs).
    let attended = a.query_slice();
    // Attention TT_MVMUL_ROWS_MAX rows a pass (its queries, roped keys, faces and scratch are a pass's), each pass's
    // output slices from slot 0 (a helper's go there too): the first pass's move up a pass before the second's.
    let mut base = 0;
    while base < count {
        let rows = (count - base).min(TT_MVMUL_ROWS_MAX);
        if base != 0 {
            rope_tables(position + base, rows); // the pass before is done with its tables
            noc::write_async(
                me,
                TT_PREFILL_ATTENTION_OUT_L1_ADDR + TT_MVMUL_ROWS_MAX * attended,
                TT_PREFILL_ATTENTION_OUT_L1_ADDR,
                TT_MVMUL_ROWS_MAX * attended,
                false,
            );
            noc::wait_id(id::BLOCKING, 0);
        }
        let sinks = Sinks::read(desc); // a pass's attention consumes them
        if is_sliding(layer) {
            sliding_attention(desc, sinks, layer, position + base, rows, base, row_output(base));
        } else {
            // Full attention: every token's key and value go into the cache first, then one pass attends for all of
            // them, each token to its own position.
            attention_inputs(desc, FULL_CACHE_MASK, position + base, rows, base, row_output(base), &a, false);
            attention::tokens(desc, sinks, rows, position + base + 1, TT_PREFILL_ATTENTION_OUT_L1_ADDR, &a, false);
        }
        base += TT_MVMUL_ROWS_MAX;
    }
    // The batch after's norms, if posted, into its token groups (this batch's Q, K and V are done with them): their
    // exchange had this batch's attention to finish under.
    if pipelined {
        profile::stage(TT_PROFILE_ATTENTION);
        norms(norm, ahead, true);
        inputs_to_groups(ahead);
        profile::stage(TT_PROFILE_NORM);
    }
    let o_ahead = attention_outputs(count, &a, if pipelined { Some((desc, ahead)) } else { None }, &o);
    let after = if pipelined { next - ahead } else { next };
    let state =
        Batches { ready: pipelined, posted: after != 0 && norms_ahead(first_token + count + next - after, after) };
    o.run(o_ahead);
    profile::stage(TT_PROFILE_PROJECT);
    // Each row's residual in its slot, before the next batch's Q, K and V overwrite the projections.
    for (row, &o) in (0..count).zip(&output) {
        add_f32_range(residual_slot(row), o, residual_elements(shard, SHARDS));
    }
    residuals(first_token, count, Move::Save);
    profile::stage(TT_PROFILE_RESIDUAL);
    state
}

pub mod passes {
    //! Prefill's MoE half: the post-attention norms and the router a batch of rows at a time (each norm output into
    //! DRAM too), then expert by expert the rows routed to it in passes (each expert's weights read once a pass of up
    //! to PASS_ROWS rows, the inputs read back from DRAM a pass ahead), split over the shard's helper tiles by token
    //! group (along a strip chain once three or more tiles have rows), then each row's reduction over its four experts
    //! in order. Each row's values are exactly decode's MoE block's for its token.
    use core::sync::atomic::Ordering::Relaxed;

    use crate::attention::{
        self, helper_coord, prefill_helper_done, prefill_helper_last, prefill_partner_send, prefill_partner_wait,
        prefill_partner_words,
    };
    use crate::constants::*;
    use crate::hw::{At, Rows, Vol, at, cfg, div, fence, fence_l1, rd32, rem, wr32};
    use crate::layout::task::{self, Head, Kind, PassFlags, PassTask};
    use crate::layout::{
        CHIP_STRIDE, DOWN_ROWS, GROUPS, INPUT_BYTES, LayerDesc, PASS_ROWS, PASS_TILE_ROWS, PREFILL, TILE_ROWS,
        down_slice, moe_input, pass_set,
    };
    use crate::matvec::groups::{self, Chain, Tokens};
    use crate::matvec::{self, Ahead, Dram, read_strip};
    use crate::mesh::noc::{self, id};
    use crate::mesh::{self, ExchangeOwners, PEERS, SHARDS, hidden_block_bound, residual_block_bound, residual_first};
    use crate::moe::{self, DownOutputs, EXPERTS, ExpertSlice, expert_hidden_slice};
    use crate::prefill::{
        self, Move, inputs_to_groups, norms, norms_ahead, residual_slot, residuals, rows_matvec, stage,
    };
    use crate::profile;
    use crate::tensix::{Format, Tensix};

    /// A residual reduction's rows (moe::reduce_blocks, one Tensix job): their scales are on BRISC's stack.
    const REDUCE_ROWS: usize = 8;

    /// Where row `row`'s rank `rank` down projection slice goes in the prefill staging in DRAM.
    fn down_stage(row: u32, rank: u32) -> u32 {
        TT_PREFILL_MAX_TOKENS * INPUT_BYTES + (row * 4 + rank) * PREFILL.down_bytes
    }

    /// A MoE row's four experts, then their scales (as bits), in L1.
    #[repr(C)]
    struct Route {
        expert: [Vol<u32>; 4],
        scale_bits: [Vol<u32>; 4],
    }
    const _: () = assert!(size_of::<Route>() == TT_PREFILL_ROUTE_BYTES as usize);

    fn route(row: u32) -> &'static Route {
        at(TT_PREFILL_ROUTES_L1_ADDR + row * TT_PREFILL_ROUTE_BYTES)
    }

    /// An entry of the routed order (TT_PREFILL_ORDER_L1_ADDR): expert << 13 | row << 2 | rank, each expert's in row
    /// and rank order.
    #[derive(Clone, Copy)]
    struct Entry(u32);

    impl Entry {
        fn new(expert: u32, routed: Routed) -> Entry {
            Entry(expert << 13 | routed.word())
        }

        fn at(i: u32) -> Entry {
            Entry(rd32(TT_PREFILL_ORDER_L1_ADDR + i * 4))
        }

        fn expert(self) -> u32 {
            self.0 >> 13
        }

        fn routed(self) -> Routed {
            Routed { row: self.0 >> 2 & 0x7FF, rank: self.0 & 3 }
        }
    }

    /// A row of a pass and which of its four experts the pass's is.
    #[derive(Clone, Copy, Default)]
    struct Routed {
        row: u32,
        rank: u32,
    }

    impl Routed {
        fn word(self) -> u32 {
            self.row << 2 | self.rank
        }

        fn of(word: u32) -> Routed {
            Routed { row: word >> 2, rank: word & 3 }
        }
    }

    /// An expert pass: up to PASS_ROWS rows routed to one expert, and the down projection input groups its hidden
    /// vectors go to.
    struct Pass {
        expert: u32,
        count: u32,
        /// The rows this tile computes (the first): count, or fewer when its helpers take the rest.
        keep: u32,
        group: u32,
        /// Its strips along the group's chain (three or more tiles have rows).
        chain: Chain,
        hidden: ExpertSlice,
        rows: [Routed; PASS_ROWS as usize],
    }

    impl Pass {
        const EMPTY: Pass = Pass {
            expert: 0,
            count: 0,
            keep: 0,
            group: 0,
            chain: Chain::Off,
            hidden: ExpertSlice { first: 0, count: 0, offset: 0 },
            rows: [Routed { row: 0, rank: 0 }; PASS_ROWS as usize],
        };
    }

    /// An expert's BFP8 matvec for a pass's rows: its weight strips, its bias (read under each row's output, tile_bytes
    /// apart per four blocks), its blocks and each row's output.
    struct ExpertMatvec<'a> {
        weight: Dram,
        bias: Dram,
        first_block: u32,
        block_count: u32,
        tile_bytes: u32,
        output: &'a [u32],
    }

    /// Each row's output address (hidden_matvec, down_matvec fill it; a caller's local, so the matvec record is small).
    type Outputs = Rows<u32, { TILE_ROWS as usize }>;

    /// The first `count` outputs' bias under `id`. From four outputs on, the matvec's blocks (contiguous in the bias
    /// tensor) are read once from the tile that holds the tensor into TT_PREFILL_BIAS_STAGE_L1_ADDR, at the same offset
    /// in a 64-byte line, and each output's from there: every group tile of the chip reading each output's bias from
    /// that one tile was the passes' slowest wait. Fewer outputs read theirs directly (the stage's wait would cost
    /// more).
    fn expert_bias(m: &ExpertMatvec, count: u32, id: u32) {
        if count < 4 {
            for &output in m.output.upto(count) {
                matvec::bfp8_bias_read(m.bias, output, m.first_block, m.block_count, id, m.tile_bytes);
            }
            return;
        }
        let stage = TT_PREFILL_BIAS_STAGE_L1_ADDR + m.first_block % 2 * 32;
        noc::read_async(id::BIAS, m.bias.coord, m.bias.addr + m.first_block * 32, stage, m.block_count * 32);
        noc::wait_id(id::BIAS, 0);
        let local = Dram { coord: noc::own_coord(), addr: stage - m.first_block * 32 };
        for &output in m.output.upto(count) {
            matvec::bfp8_bias_read(local, output, m.first_block, m.block_count, id, m.tile_bytes);
        }
    }

    /// The matvec for a pass's `count` rows in its token groups at `group`. `ahead`: its first strips and its bias read
    /// ahead (expert_ahead).
    fn expert_matvec(m: &ExpertMatvec, group: u32, count: u32, chain: Chain, ahead: u32) {
        let outputs = m.output.upto(count);
        if ahead == 0 {
            expert_bias(m, count, id::BLOCKING);
        }
        let tokens = Tokens { input_base: group, outputs, bfp8_tile_bytes: m.tile_bytes };
        let mut t = Tensix::assume_idle();
        groups::dram(
            &mut t.bfp8_matvec(),
            m.weight,
            TT_GPT_OSS_DIM,
            m.first_block,
            m.block_count,
            &tokens,
            32,
            Ahead { buffer: 0, count: ahead },
            chain,
        );
    }

    fn chip_stage(set: u32) -> u32 {
        if SHARDS > TT_MAX_SHARDS { set + TT_PREFILL_DIM_GROUP_BYTES } else { set }
    }

    /// Row `row`'s norm output from DRAM into input slot `slot`, under ID 4, which nothing else waits on.
    fn read_input(row: u32, slot: u32) {
        let input = stage(row * INPUT_BYTES);
        noc::read_async(id::PASS_INPUTS, input.coord, input.addr, moe_input(slot), INPUT_BYTES);
    }

    /// With helper tiles a pass's token groups are split over the shard's group, in order: group tile t (0 the shard, 1
    /// + h helper h) computes rows split(count, t) to split(count, t + 1), the first tiles one group more than the rest
    /// where they don't divide evenly (so the tiles with rows are the first ones, tiles(count) of them).
    fn split(count: u32, tile: u32) -> u32 {
        let tiles = 1 + TT_HELPERS;
        let groups = count.div_ceil(8);
        let rest = rem(groups, tiles);
        ((tile * div(groups, tiles) + tile.min(rest)) * 8).min(count)
    }

    fn tiles(count: u32) -> u32 {
        count.div_ceil(8).min(1 + TT_HELPERS)
    }

    /// The group tile computing group g of a pass of `count` rows: its column (0: the shard), and where the group is in
    /// its set at `set`.
    fn owner(count: u32, set: u32, g: u32) -> (u32, u32) {
        let mut tile = 0;
        while split(count, tile + 1) <= g * 8 {
            tile += 1;
        }
        let base = set + (g * 8 - split(count, tile)) / 8 * TT_PREFILL_DIM_GROUP_BYTES;
        (if tile != 0 { noc::column(helper_coord(tile - 1)) } else { 0 }, base)
    }

    /// A pass's gate and up arrays: a part for each two rows, holding only the tiles of this shard's blocks, a part's
    /// tile t (of the expert's) at its base + t * tile bytes.
    fn gate_part(hidden: &ExpertSlice) -> u32 {
        ((hidden.first + hidden.count - 1) / 4 + 1 - hidden.first / 4) * TT_SWIGLU_TILE_BYTES
    }

    fn gate_base(hidden: &ExpertSlice) -> u32 {
        TT_SWIGLU_GATE_L1_ADDR - hidden.first / 4 * TT_SWIGLU_TILE_BYTES
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Hidden {
        Up,
        Gate,
    }

    /// A pass's gate or up matvec (to the first two quarters of a part of the gate or up array for each two rows).
    #[inline(never)]
    fn hidden_matvec<'a>(desc: &LayerDesc, pass: &Pass, which: Hidden, output: &'a mut Outputs) -> ExpertMatvec<'a> {
        let hidden = &pass.hidden;
        let (weight, bias, array) = match which {
            Hidden::Gate => (&desc.gate_weight, &desc.gate_bias, gate_base(hidden)),
            Hidden::Up => (&desc.up_weight, &desc.up_bias, gate_base(hidden) + TT_SWIGLU_EXPERT_BYTES),
        };
        output.fill(pass.keep, |i| array + i / 2 * gate_part(hidden) + i % 2 * 128);
        ExpertMatvec {
            weight: weight.get().offset(hidden.offset * TT_BFP8_STRIP_BYTES),
            bias: bias.get().offset(pass.expert * TT_GPT_OSS_DIM * 2),
            first_block: hidden.first,
            block_count: hidden.count,
            tile_bytes: TT_SWIGLU_TILE_BYTES,
            output,
        }
    }

    /// A pass's down matvec: each routed row's slice, contiguous BF16 from the shard's first block on, into the down
    /// area.
    #[inline(never)]
    fn down_matvec<'a>(desc: &LayerDesc, pass: &Pass, output: &'a mut Outputs) -> ExpertMatvec<'a> {
        let shard = mesh::shard_index() % TT_MAX_GLOBAL_SHARDS; // a helper's: its shard's
        let first = residual_block_bound(shard, SHARDS);
        let count = residual_block_bound(shard + 1, SHARDS) - first;
        output.fill(pass.keep, |i| down_slice(i, first) - first * 32);
        ExpertMatvec {
            weight: desc.down_weight.get().offset(pass.expert * count * TT_BFP8_STRIP_BYTES),
            bias: desc.down_bias.get().offset(pass.expert * TT_GPT_OSS_DIM * 2),
            first_block: first,
            block_count: count,
            tile_bytes: 128,
            output,
        }
    }

    /// A chained pass's next matvec on the shard (the chain's head): its bias and its first two strips read now, under
    /// the IDs its loop reads those strips with (groups::dram), while the shard does work that neither uses their
    /// buffers nor waits on those IDs. Otherwise every matvec of a pass starts by waiting for its first strip's whole
    /// read, and then for its bias. Returns the strips read (none when the pass isn't chained: its strips use IDs 0 and
    /// 1, which that work waits on).
    #[must_use]
    fn expert_ahead(pass: &Pass, m: &ExpertMatvec) -> u32 {
        if pass.chain == Chain::Off {
            return 0;
        }
        expert_bias(m, pass.keep, id::AHEAD);
        let mut count = 0;
        while count < 2 && count < m.block_count {
            read_strip(
                m.weight,
                count * TT_BFP8_STRIP_BYTES,
                TT_BFP8_STRIP_BYTES,
                TT_BFP8_STAGE_L1_ADDR + count * TT_BFP8_STRIP_BYTES,
                id::AHEAD + count,
            );
            count += 1;
        }
        count
    }

    /// A pass: an expert's next rows from entry `first` of the routed order, up to PASS_TILE_ROWS a group tile (at least
    /// 32 rows, at most PASS_ROWS), and this tile's rows' norm outputs from DRAM into input slots 0.. Returns the entry
    /// after the pass.
    fn read(total: u32, first: u32) -> u32 {
        let tiles_rows = PASS_TILE_ROWS * (1 + TT_HELPERS);
        let cap = tiles_rows.max(32).min(PASS_ROWS);
        let expert = Entry::at(first).expert();
        let mut end = first;
        while end < total && end < first + cap && Entry::at(end).expert() == expert {
            end += 1;
        }
        for i in 0..split(end - first, 1) {
            read_input(Entry::at(first + i).routed().row, i);
        }
        end
    }

    /// A pass's inputs (read's) into its token groups, where the router's consumed groups were.
    fn inputs(pass: &Pass) {
        noc::wait_id(id::PASS_INPUTS, 0);
        inputs_to_groups(pass.keep);
    }

    /// A pass's up and gate over its inputs (to the first two quarters of a part of the up and gate arrays for each two
    /// rows, a part holding only the tiles of this shard's blocks), and this shard's slice of their SwiGLU outputs into
    /// the pass's down input groups. `ahead`: the first matvec's strips and bias read ahead (expert_ahead).
    fn hidden(desc: &LayerDesc, pass: &Pass, ahead: u32) {
        let hidden = &pass.hidden;
        let gate_part = gate_part(hidden);
        let gate_base = gate_base(hidden);
        // A shard's blocks span at most seven tiles (23 blocks at 8 shards).
        const { assert!(TILE_ROWS / 2 * 7 * TT_SWIGLU_TILE_BYTES <= TT_SWIGLU_EXPERT_BYTES) };

        expert_matvec(
            &hidden_matvec(desc, pass, Hidden::Up, &mut Outputs::new()),
            GROUPS,
            pass.keep,
            pass.chain,
            ahead,
        );
        expert_matvec(&hidden_matvec(desc, pass, Hidden::Gate, &mut Outputs::new()), GROUPS, pass.keep, pass.chain, 0);
        profile::stage(TT_PROFILE_EXPERT);
        // Two rows a part: both quarters from one unpack, packed straight into their slots of the down input groups.
        const ROW_BYTES: u32 = TT_MVMUL_GROUP_ROW_BYTES;
        cfg(14, ROW_BYTES << 16);
        let mut i = 0;
        while i < pass.keep {
            moe::swiglu_blocks(
                pass.group + i / 8 * TT_PREFILL_DIM_GROUP_BYTES + i % 8 * 32,
                hidden.first,
                hidden.count,
                gate_base + i / 2 * gate_part,
                if pass.keep - i > 1 { 2 } else { 1 },
                ROW_BYTES,
            );
            i += 2;
        }
        cfg(14, 0);
        profile::stage(TT_PROFILE_SWIGLU);
    }

    /// This chip's part of a pass's hidden vectors in every local peer's chip stage (one gather; this tile's slices of
    /// its own groups copied in first, the helpers' already there), then posted to the other chips (exchange_send, to
    /// the pass stage, on NoC 1) and to each group's owner tile (its own column already there). The post goes on NoC 1
    /// because the PCIe tile takes it only as fast as its link drains: on NoC 0 these copies and the next pass's writes
    /// would wait behind it. On one chip the chip stage is the set and the gather is of this tile's own groups only:
    /// each helper gathers its own with the same helper of every peer (partner_task). The groups alternate between two
    /// sets by pass, so the next pass's gate, up and SwiGLU run while this exchange is in flight, and this gather's
    /// barrier finds every peer, and every peer's helpers, done with the set's last pass (two passes back).
    fn send(pass: &Pass) {
        const MAX_GROUPS: usize = (PASS_ROWS / 8) as usize;
        let shard = mesh::shard_index();
        let chip_first = shard - shard % PEERS;
        let chip_begin = hidden_block_bound(chip_first, SHARDS);
        let chip_end = hidden_block_bound(chip_first + PEERS, SHARDS);
        let groups = pass.count.div_ceil(8);
        let stage = chip_stage(pass.group);
        let staged = stage != pass.group;
        let me = noc::own_coord();
        let begin = chip_begin * TT_MVMUL_GROUP_ROW_BYTES;
        let bytes = (chip_end - chip_begin) * TT_MVMUL_GROUP_ROW_BYTES;
        let offset = pass.hidden.first * TT_MVMUL_GROUP_ROW_BYTES - begin;
        let size = pass.hidden.count * TT_MVMUL_GROUP_ROW_BYTES;
        let offsets = [offset; MAX_GROUPS];
        let sizes = [size; MAX_GROUPS];

        for g in 0..groups {
            if staged && g * 8 < pass.keep {
                noc::write_async(
                    me,
                    stage + g * CHIP_STRIDE + offset,
                    pass.group + g * TT_PREFILL_DIM_GROUP_BYTES + offset + begin,
                    size,
                    false,
                );
            }
        }
        noc::wait_id(id::BLOCKING, 0);
        let pieces = if staged { groups } else { pass.keep.div_ceil(8) };
        mesh::allgather_strided(stage, CHIP_STRIDE, offsets.upto(pieces), sizes.upto(pieces), PEERS);
        mesh::EXCHANGE_TAG.store(1 + pass.expert, Relaxed);
        mesh::exchange_send(stage - begin, begin, bytes, CHIP_STRIDE, groups, TT_PREFILL_PASS_STAGE_L1_ADDR, 1);
        mesh::EXCHANGE_TAG.store(0, Relaxed);
        for g in 0..if staged { groups } else { 0 } {
            let (column, base) = owner(pass.count, pass.group, g);
            noc::write_async(
                if column != 0 { noc::in_column(me, column) } else { me },
                base + begin,
                stage + g * CHIP_STRIDE,
                bytes,
                false,
            );
        }
    }

    /// A pass's exchange finished (its hidden vectors from every shard), then its down projections: each routed row's
    /// slice (down_matvec), then to its place in DRAM. `ahead`: its strips and bias read ahead, the previous pass's
    /// slices already out of the down area (down()).
    fn down_rows(desc: &LayerDesc, pass: &Pass, ahead: u32) {
        noc::wait_id(id::BLOCKING, 0); // the previous pass's slices are out of the down area
        expert_matvec(&down_matvec(desc, pass, &mut Outputs::new()), pass.group, pass.keep, pass.chain, ahead);
        for (i, r) in (0..pass.keep).zip(&pass.rows) {
            let down = stage(down_stage(r.row, r.rank));
            noc::write_async(down.coord, down.addr, PREFILL.down + i * PREFILL.down_bytes, PREFILL.down_bytes, false);
        }
    }

    /// Helper h's token groups of a pass (split's rows for group tile 1 + h) to it (partner_task): `kind` PassInputs
    /// their inputs, gate, up and SwiGLU into its own set (the pass's) and, across chips, its slices into the shard's
    /// chip stage; PassDown their down projections once the set holds their whole inputs (on one chip, once the helper
    /// has gathered them with the same helper of every local peer). One task at a time a helper: waits for the helper
    /// to finish its last. Returns the task's sequence number, or 0 when the helper has no rows in the pass.
    #[cold]
    fn partner_post(desc: &LayerDesc, kind: Kind, pass: &Pass, helper: u32) -> u32 {
        let first = split(pass.count, 1 + helper);
        let end = split(pass.count, 2 + helper);
        if first == end {
            return 0;
        }
        prefill_partner_words(helper);
        let t: &PassTask = task::block();
        let flags = PassFlags {
            chained: pass.chain != Chain::Off,
            last: 2 + helper == tiles(pass.count),
            second_set: pass.group != PREFILL.down_input,
        };
        t.head.kind.set(flags.word(kind));
        t.head.desc.set(desc.addr());
        t.expert.set(pass.expert);
        t.count.set(end - first);
        t.stage.set(chip_stage(pass.group) + first / 8 * CHIP_STRIDE);
        t.stage_coord.set(rd32(TT_L1_PREFILL_STAGE_COORD_ADDR));
        t.stage_src.set(rd32(TT_L1_PREFILL_STAGE_SRC_ADDR));
        for i in first..end {
            t.rows.at(i - first).set(pass.rows.at(i).word());
        }
        prefill_partner_send(task::PASS_ROWS - 1 + end - first, pass.rows.at(end - 1).word(), 0, 0, helper)
    }

    /// A pass's exchange finished, then its down projections: this shard's rows here, the other groups' on the helpers.
    fn down(desc: &LayerDesc, pass: &Pass) {
        let groups = pass.count.div_ceil(8);
        // The down matvec's bias and first strips under the exchange's finish, once the previous pass's slices are out
        // of the down area.
        noc::wait_id(id::BLOCKING, 0);
        let ahead = expert_ahead(pass, &down_matvec(desc, pass, &mut Outputs::new()));
        let mut tiles = ExchangeOwners {
            column: [0; TT_PREFILL_PASS_GROUPS_MAX as usize],
            base: [0; TT_PREFILL_PASS_GROUPS_MAX as usize],
        };
        for (g, (column, base)) in (0..groups).zip(tiles.column.iter_mut().zip(tiles.base.iter_mut())) {
            (*column, *base) = owner(pass.count, pass.group, g);
        }
        mesh::exchange_finish(
            pass.group,
            TT_PREFILL_DIM_GROUP_BYTES,
            groups,
            false,
            TT_PREFILL_PASS_STAGE_L1_ADDR,
            Some(&tiles),
            1,
        );
        noc::wait_id(id::BLOCKING, 0); // this chip's columns are at their owners
        profile::stage(TT_PROFILE_SWIGLU);
        let mut helper = 0;
        while pass.keep < pass.count && helper < TT_HELPERS {
            partner_post(desc, Kind::PassDown, pass, helper);
            helper += 1;
        }
        down_rows(desc, pass, ahead);
        profile::stage(TT_PROFILE_EXPERT);
    }

    /// A helper's finished task: once its writes are acked, its sequence number to its word of the shard's
    /// TT_L1_PREFILL_PARTNER_DONE_ADDR (read back before the NoC reads it).
    fn partner_done(worker: u32) {
        noc::wait_id(id::BLOCKING, 0);
        let sequence = task::block::<Head>().sequence.get();
        let done = prefill_helper_done(mesh::shard_index() / TT_MAX_GLOBAL_SHARDS - 1);
        wr32(done, sequence);
        while rd32(done) != sequence {}
        noc::write_async(worker, done, done, 4, false);
        noc::wait_id(id::BLOCKING, 0);
    }

    /// A helper tile's prefill task from its shard, in its own L1 at the shard's addresses (none in use on a helper
    /// during prefill); then its sequence number to its word of the shard's TT_L1_PREFILL_PARTNER_DONE_ADDR.
    #[cold]
    #[inline(never)]
    pub fn partner_task() {
        let shard = mesh::shard_index() % TT_MAX_GLOBAL_SHARDS;
        let worker = rd32(TT_L1_PARTNER_COORD_ADDR);
        let head: &Head = task::block();
        let kind_word = head.kind.get();
        let kind = Kind::of(kind_word);
        match kind {
            Kind::Attention => attention::partner_attention(TT_L1_PREFILL_TASK_ADDR, worker),
            Kind::Kv => prefill::partner_kv(worker),
            Kind::Sliding => prefill::partner_sliding(worker),
            // Posted only with a spread cache.
            Kind::Combine if SHARDS > TT_GPT_OSS_KV_HEADS => {
                attention::partner_combine(TT_L1_PREFILL_TASK_ADDR, worker)
            }
            Kind::Combine => {}
            Kind::CombineSpans => attention::partner_combine_spans(TT_L1_PREFILL_TASK_ADDR, worker),
            Kind::PassInputs | Kind::PassDown => pass_task(kind, shard, worker),
        }
        partner_done(worker);
    }

    /// On a helper: its token groups of an expert pass (partner_post).
    fn pass_task(kind: Kind, shard: u32, worker: u32) {
        let t: &PassTask = task::block();
        let desc = LayerDesc::at(t.head.desc.get());
        let flags = PassFlags::of(t.head.kind.get());
        wr32(TT_L1_PREFILL_STAGE_COORD_ADDR, t.stage_coord.get());
        wr32(TT_L1_PREFILL_STAGE_SRC_ADDR, t.stage_src.get());
        let mut pass = Pass::EMPTY;
        pass.expert = t.expert.get();
        pass.count = t.count.get();
        pass.keep = pass.count;
        pass.group = pass_set(flags.second_set as u32);
        pass.chain = flags.chain();
        pass.hidden = expert_hidden_slice(pass.expert, shard, SHARDS, PEERS);
        for (r, word) in pass.rows.iter_mut().zip(&t.rows).take(pass.count as usize) {
            *r = Routed::of(word.get());
        }
        let groups = pass.count.div_ceil(8);
        if kind == Kind::PassInputs {
            for (i, r) in (0..pass.count).zip(&pass.rows) {
                read_input(r.row, i);
            }
            inputs(&pass);
            hidden(desc, &pass, 0);
            let offset = pass.hidden.first * TT_MVMUL_GROUP_ROW_BYTES;
            // Its columns of the chip stage: from the chip's first block on.
            let stage =
                t.stage.get() + offset - hidden_block_bound(shard - shard % PEERS, SHARDS) * TT_MVMUL_GROUP_ROW_BYTES;
            for g in 0..if SHARDS > PEERS { groups } else { 0 } {
                noc::write_async(
                    worker,
                    stage + g * CHIP_STRIDE,
                    pass.group + g * TT_PREFILL_DIM_GROUP_BYTES + offset,
                    pass.hidden.count * TT_MVMUL_GROUP_ROW_BYTES,
                    false,
                );
            }
        } else {
            if SHARDS == PEERS {
                const MAX_GROUPS: usize = (PASS_ROWS / 8) as usize;
                let offsets = [pass.hidden.first * TT_MVMUL_GROUP_ROW_BYTES; MAX_GROUPS];
                let sizes = [pass.hidden.count * TT_MVMUL_GROUP_ROW_BYTES; MAX_GROUPS];
                mesh::allgather_strided(
                    pass.group,
                    TT_PREFILL_DIM_GROUP_BYTES,
                    offsets.upto(groups),
                    sizes.upto(groups),
                    PEERS,
                );
            }
            down_rows(desc, &pass, 0);
        }
    }

    /// One layer's MoE half for a prefill command's `count` tokens, after their attention halves.
    #[inline(never)]
    pub fn moe(desc: &LayerDesc, count: u32) {
        let shard = mesh::shard_index();
        let residual_offset = residual_first(shard, SHARDS) * 4;
        let stage = stage(0);

        let router = moe::router_slice();
        let peer = mesh::peer_index();
        let router_bias = desc.router_bias.get().offset(router.offset);
        let mut posted = false;
        let mut base = 0;
        while base < count {
            let rows = (count - base).min(PREFILL.rows);
            let batch_end = base + rows;
            // Once the attention half's last slots are saved; the load also waits for the previous batch's norm outputs
            // to leave their slots.
            noc::wait_id(id::BLOCKING, 0);
            residuals(base, rows, Move::Load);
            norms(desc.post_attention_norm.get(), rows, posted);
            // The next batch's first norm group, under these rows' copies, token groups and router.
            posted = batch_end < count && norms_ahead(batch_end, count - batch_end);
            for row in base..batch_end {
                noc::write_async(
                    stage.coord,
                    stage.addr + row * INPUT_BYTES,
                    moe_input(row - base),
                    INPUT_BYTES,
                    false,
                );
            }
            profile::stage(TT_PROFILE_NORM);
            // These rows' norm outputs into the router's groups.
            inputs_to_groups(rows);
            profile::stage(TT_PROFILE_NORM);
            let mut output = Rows::<u32, { TT_MVMUL_ROWS_MAX as usize }>::new();
            output.fill(rows, |row| PREFILL.router + row * TT_GPT_OSS_MAX_EXPERTS * 4 + router.offset);
            rows_matvec(
                Format::Fp32,
                desc.router_weight.get(),
                router_bias,
                TT_GPT_OSS_DIM,
                router.rows / TT_MVMUL_TILE_DIM,
                output.upto(rows),
                GROUPS,
                Ahead::default(),
            );
            // Every local peer picks the top fours of `per` rows, in order: each of its rows' logits from its router
            // group, one barrier, then this peer's rows' top fours, sent on to every peer; routes are read only after
            // the batches.
            let per = div(rows + PEERS - 1, PEERS);
            let own_first = (peer * per).min(rows);
            let own_end = (own_first + per).min(rows);
            if router.parts > 1 {
                for (row, &logits) in (0..rows).zip(&output) {
                    let picker = div(row, per);
                    if picker >= router.first && picker < router.first + router.parts {
                        mesh::group_send(logits, 0, router.rows * 4, picker, 1);
                    }
                }
                mesh::group_barrier(router.first, router.parts);
                fence(); // top four reads logits written by chip-local peers
            }
            for row in own_first..own_end {
                let (expert, scale_bits) = moe::top4(output.at(row) - router.offset);
                let r = route(base + row);
                for (word, e) in r.expert.iter().zip(expert) {
                    word.set(e);
                }
                for (word, s) in r.scale_bits.iter().zip(scale_bits) {
                    word.set(s);
                }
            }
            if own_first < own_end {
                fence_l1(); // the routes are in L1 before the NoC reads them
                mesh::group_send(
                    TT_PREFILL_ROUTES_L1_ADDR,
                    (base + own_first) * TT_PREFILL_ROUTE_BYTES,
                    (own_end - own_first) * TT_PREFILL_ROUTE_BYTES,
                    0,
                    PEERS,
                );
            }
            profile::stage(TT_PROFILE_ROUTER);
            base += PREFILL.rows;
        }

        mesh::group_barrier(0, PEERS); // every row's route is here
        fence(); // the routes peers wrote

        // The routed rows in expert order, each expert's in row and rank order: a counting sort through each expert's
        // end in the order.
        let mut ends = [0u32; EXPERTS as usize];
        for row in 0..count {
            for word in &route(row).expert {
                *ends.at_mut(word.get()) += 1;
            }
        }
        let mut total = 0;
        for end in &mut ends {
            total += *end;
            *end = total;
        }
        for row in (0..count).rev() {
            for (rank, word) in (0..4).zip(&route(row).expert).rev() {
                let expert = word.get();
                let end = ends.at_mut(expert);
                *end -= 1;
                wr32(TT_PREFILL_ORDER_L1_ADDR + *end * 4, Entry::new(expert, Routed { row, rank }).0);
            }
        }

        let down_first = residual_block_bound(shard, SHARDS);
        let down_count = residual_block_bound(shard + 1, SHARDS) - down_first;
        // Pass n's down input groups in set n % 2; each pass's down projections run after the next pass's gate, up and
        // SwiGLU, with its exchange in flight between.
        let mut passes = [Pass::EMPTY, Pass::EMPTY];
        noc::wait_id(id::BLOCKING, 0); // the norm outputs are in DRAM, and out of the slots the passes read into
        let mut end = read(total, 0);
        let mut n = 0;
        let mut first = 0;
        while first < total {
            let pass = passes.at_mut(n & 1);
            pass.group = pass_set(n);
            pass.expert = Entry::at(first).expert();
            pass.count = end - first;
            pass.keep = split(pass.count, 1);
            // Two tiles read their strips themselves: the shard's channel feeds two readers, and a chain only adds its
            // lag.
            pass.chain = if tiles(pass.count) > 2 { Chain::On } else { Chain::Off };
            pass.hidden = expert_hidden_slice(pass.expert, shard, SHARDS, PEERS);
            for (i, r) in (0..pass.count).zip(&mut pass.rows) {
                *r = Entry::at(first + i).routed();
            }
            let [even, odd] = &passes;
            let (pass, previous) = if n & 1 == 0 { (even, odd) } else { (odd, even) };
            // The first matvec's bias and first strips under the pass's inputs and posts.
            let ahead = expert_ahead(pass, &hidden_matvec(desc, pass, Hidden::Up, &mut Outputs::new()));
            inputs(pass);
            let mut upper = [0u32; TT_HELPERS as usize];
            for (helper, sequence) in (0..TT_HELPERS).zip(&mut upper) {
                *sequence = partner_post(desc, Kind::PassInputs, pass, helper);
            }
            first = end;
            if first < total {
                end = read(total, first);
            }
            hidden(desc, pass, ahead);
            if n != 0 {
                down(desc, previous);
            }
            for (helper, &sequence) in (0..TT_HELPERS).zip(&upper) {
                prefill_partner_wait(sequence, helper); // the helpers' groups' SwiGLU outputs are in
            }
            send(pass);
            n += 1;
        }
        down(desc, passes.at((n + 1) & 1));
        for helper in 0..TT_HELPERS {
            prefill_partner_wait(prefill_helper_last(helper), helper); // the helpers' down slices are in DRAM
        }
        // The passes' down input sets overlap the norm scratch, which the peers' next norms write: every local peer is
        // done with its last pass first.
        mesh::barrier();

        let mut row = 0;
        while row < count {
            let chunk_row = row % DOWN_ROWS;
            let rows = (count - (row - chunk_row)).min(DOWN_ROWS);
            if chunk_row == 0 {
                // The next rows' slices and residual slots back from DRAM, once the passes' writes (and the last rows'
                // copies and slots) are done.
                noc::wait_id(id::BLOCKING, 0);
                read_strip(stage, down_stage(row, 0), rows * 4 * PREFILL.down_bytes, PREFILL.down, id::BLOCKING);
                residuals(row, rows, Move::Load);
            }
            // Up to REDUCE_ROWS rows' four slices each, read where they are (the loads above were waited for).
            let n = (rows - chunk_row).min(REDUCE_ROWS as u32);
            let mut scale_bits = Rows::<[u32; 4], REDUCE_ROWS>::new();
            scale_bits.fill(n, |r| {
                let scales: [u32; 4] = core::array::from_fn(|i| route(row + r).scale_bits.at(i as u32).get());
                scales // fwcheck takes from_fn with its array type only
            });
            moe::reduce_blocks(
                &scale_bits,
                down_first,
                down_count,
                residual_slot(chunk_row) - residual_offset,
                prefill::slot_bytes(),
                DownOutputs::Slices { base: down_slice(chunk_row * 4, down_first), slice_bytes: PREFILL.down_bytes },
            );
            if chunk_row + n == rows {
                residuals(row - chunk_row, rows, Move::Save);
            }
            row += n;
        }
        profile::stage(TT_PROFILE_RESIDUAL);
    }
}

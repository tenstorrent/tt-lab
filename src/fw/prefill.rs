// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

//! A prefill command: layer by layer over the prompt's tokens, the attention half in batches of up to
//! TT_MVMUL_ROWS_MAX rows (their norms, Q, K and V for all of them through token groups, their attention, the output
//! projection), then the MoE half for all of them (passes.rs). The order changes, not the arithmetic: token t of a
//! layer reads the cache rows the tokens before it wrote in that layer, as it would in order, and each row's values
//! are exactly decode's for its token.
use crate::attention::{self, AttentionShard, FULL_CACHE_MASK, KEY_TILES, KvCache, PassScope, RING_CACHE_MASK, Sinks,
                       prefill_helpers, prefill_partner_send, prefill_partner_wait, prefill_partner_words};
use crate::constants::*;
use crate::gpt_oss::{first_token, is_sliding};
use crate::groups::{self, Chain, Tokens};
use crate::hw::{At, Rows, fence, rd32, rem};

const ROWS_MAX: usize = TT_MVMUL_ROWS_MAX as usize;
use crate::isa::*;
use crate::layout::task::{self, Kind, KvTask};
use crate::layout::{self, GROUPS, INPUT_BYTES, KEY_ROW_BYTES, KV_BLOCKS, LayerDesc, OUTPUT_GROUPS, PIECE_HEADS, PIECES,
                    PREFILL, QUERY_ROW_BYTES, VALUE_ROW_BYTES, key_f32, kv, moe_input, norm, row_output, value,
                    value_row, vector};
use crate::matvec::{self, Ahead, Dram, read_strip};
use crate::mesh::{self, PEERS, SHARDS, residual_block_bound, residual_elements, residual_first};
use crate::moe::add_f32_range;
use crate::noc::{self, id};
use crate::norm::rms_norm_to_bf16;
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
/// courier's chip stage, and the chip stage posted to the other chips (norms() finishes it). Returns whether it
/// posted (otherwise it copies nothing, and each row is normalized by every peer).
fn norm_post(rows: u32, token: Option<u32>) -> bool {
    let shard = mesh::shard_index();
    let couriers = SHARDS / PEERS - 1;
    let bytes = slot_bytes();
    if couriers == 0 || rows < 2 {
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
            noc::write_async(mesh::peer_coord(courier), norm::STAGE + i * norm::CHIP_BYTES + owned - chip_offset, source,
                             bytes, true);
        }
    }
    noc::WRITE.wait_accepted();
    noc::wait_id(id::BLOCKING, 0);
    mesh::barrier();
    // The chip stage's slices go out as the pieces at `chip_offset` of a row: each lands at its owner's row input.
    mesh::exchange_send(norm::STAGE - chip_offset, chip_offset, norm::CHIP_BYTES, norm::CHIP_BYTES, rows,
                        TT_PCIE_STAGE_ADDR, 1);
    true
}

/// The norms of slots first..end (BF16, into moe_input). Posted, each row is normalized by its owner alone, which
/// then sends the output to the other local peers, and with `barrier` (the batch's last group) waits for theirs
/// (without, its sends are acked before the last group's barrier); otherwise every peer takes part in every row's.
fn norm_group(weight: Dram, first: u32, end: u32, posted: bool, barrier: bool) {
    if !posted {
        let owned = residual_first(mesh::shard_index(), SHARDS) * 4;
        for row in first..end {
            noc::write_async(noc::own_coord(), norm::input(row) + owned, residual_slot(row), slot_bytes(), false);
            noc::wait_id(id::BLOCKING, 0);
            let _ = rms_norm_to_bf16(norm::input(row), weight, moe_input(row), norm::scalars(row), None, false,
                                     norm::weight(row));
        }
        return;
    }
    let row = first + mesh::peer_index();
    let owner = row < end;
    if owner {
        let _ = rms_norm_to_bf16(norm::input(row), weight, moe_input(row), norm::scalars(row), None, true,
                                 norm::weight(row));
    }
    if barrier {
        mesh::group_range(moe_input(row), 0, if owner { INPUT_BYTES } else { 0 }, 0, PEERS);
    } else if owner {
        mesh::group_send(moe_input(row), 0, INPUT_BYTES, 0, PEERS);
        mesh::peer_writes_wait();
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
    if gathered {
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
    groups::store_slot(src, columns / TT_MVMUL_TILE_DIM,
                       groups + (row / 8) * columns * TT_MVMUL_GROUP_ROW_BYTES / TT_MVMUL_TILE_DIM, row % 8);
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
pub fn rows_matvec(output: Format, weight: Dram, bias: Dram, columns: u32, blocks: u32, outputs: &[u32], groups: u32,
                   ahead: Ahead) {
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
fn rows_read_ahead(output: Format, weight: Dram, bias: Dram, columns: u32, blocks: u32, outputs: &[u32],
                   buffer: u32) -> Ahead {
    for &o in outputs {
        matvec::bf16_bias_read_ahead(output, bias, blocks, o);
    }
    let bytes = columns * 32;
    let mut ahead = Ahead { buffer, count: 0 };
    while ahead.count < 2 && ahead.count < blocks {
        read_strip(weight, ahead.count * bytes, bytes, TT_BF16_STAGE_L1_ADDR + (buffer + ahead.count) * bytes,
                   id::AHEAD + ahead.count);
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
    let w = KvWeights { k_weight: t.k_weight.get(), k_bias: t.k_bias.get(), v_weight: t.v_weight.get(),
                        v_bias: t.v_bias.get() };
    kv_matvecs(w, key.upto(count), value.upto(count));
    // The piece's rows are together: one write of the keys, one of the values (the first row's to the last's).
    noc::write_async(worker, key0, key0, count * KEY_ROW_BYTES, false);
    noc::write_async(worker, value0, value0, (count - 1) * VALUE_ROW_BYTES + KV_BLOCKS * TT_MVMUL_TILE_DIM * 2, false);
}

/// The batch's keys roped as attention::rope ropes a head, from their FP32 pieces into each row's roped key (kv):
/// slice s of row r (block s % KV_BLOCKS of row r of piece s / KV_BLOCKS) into Dst row s, and into its half-swapped
/// row of the upper half. BRISC waits for the last pack.
fn key_rope(count: u32) {
    const { assert!(TT_GPT_OSS_HEAD_SIZE == 64) }; // sfpu_rope_body's four tiles a head
    setup_f32_sfpu(Format::Bf16);
    pack_source_y_stride(32);
    for row in 0..count {
        set_base_pipelined(Base::Unpack0, TT_PREFILL_ROPE_L1_ADDR + row * TT_PREFILL_ROPE_BYTES);
        tti!(SetAdcXx { adcs: ADC_UNPACK0, x_end: 63, x_start: 0 });
        tti!(StallWait {
            stall: STALL_UNPACK, wait: WAIT_SFPU,
        }); // the row before's sfpu_rope_body reads the upper half
        unpack_f32_to_dst_block(0, 256);
        unpack_f32_to_dst_block(1, 260);
        tti!(StallWait { stall: STALL_SFPU, wait: WAIT_UNPACK0 });
        sfpu::sfpu_rope_coefficients_body();
        tti!(StallWait { stall: STALL_THCON, wait: WAIT_PACK }); // the row before's pack
        set_base_pipelined(Base::Pack, kv(row));
        tti!(SetAdcXx { adcs: ADC_UNPACK0, x_end: 15, x_start: 0 });
        tti!(StallWait {
            stall: STALL_UNPACK, wait: WAIT_SFPU,
        }); // the coefficients are in LRegs before their Dst rows are reused
        for slice in 0..KEY_TILES {
            set_base_pipelined(Base::Unpack0,
                               key_f32(slice / KV_BLOCKS, row) + slice % KV_BLOCKS * TT_MVMUL_TILE_DIM * 4);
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

/// A batch's inputs to attention, `count` rows from `position`: the rows' queries (FP32, this shard's heads, at
/// `query`, a row output apart) roped with their RoPE tables into this shard's piece of the queries, its key and value
/// pieces (already in their rows); this shard's pieces sent to the KV head group, a send each, and one barrier; the
/// keys roped; each row's key and value into the cache (by one shard of the group: the piece holding the row, or row %
/// kv_group when the cache is one piece), and its eight heads' queries staged for its pass (a sliding layer's only on
/// the shard attending it, row % kv_group). The gather's barrier is the first after the batch's ring reads
/// (sliding_attention).
fn attention_inputs(desc: &LayerDesc, cache_mask: u32, position: u32, count: u32, query: u32, a: &AttentionShard,
                    sliding: bool) {
    let cache = KvCache::of(desc);
    let first = a.piece * TT_MVMUL_ROWS_MAX; // this shard's piece's first row
    // A value piece's rows sit as far into their 64-byte lines as the piece's bias.
    let value_at = if KV_BLOCKS % 2 != 0 { a.kv_start % 2 * TT_MVMUL_TILE_DIM * 2 } else { 0 };

    attention::rope(query, layout::query(a.piece, 0), a.query_heads, true, count, TT_PREFILL_ROPE_L1_ADDR,
                    PREFILL.row_output_bytes, QUERY_ROW_BYTES);
    if a.kv_group > 1 {
        mesh::group_send(TT_PREFILL_QUERY_L1_ADDR, first * QUERY_ROW_BYTES, count * QUERY_ROW_BYTES, a.group_first,
                         a.kv_group);
        mesh::group_send(TT_PREFILL_KEY_F32_L1_ADDR, first * KEY_ROW_BYTES, count * KEY_ROW_BYTES, a.group_first,
                         a.kv_group);
        mesh::group_send(TT_PREFILL_VALUE_L1_ADDR, first * VALUE_ROW_BYTES + value_at,
                         (count - 1) * VALUE_ROW_BYTES + KV_BLOCKS * TT_MVMUL_TILE_DIM * 2, a.group_first, a.kv_group);
        mesh::peer_writes_wait();
        mesh::group_range(0, 0, 0, a.group_first, a.kv_group);
    }
    key_rope(count);
    for row in 0..count {
        let cache_row = (position + row) & cache_mask;
        let (piece, piece_block, _) = cache.block(cache_row / TT_ATTENTION_BLOCK_TOKENS);
        let writer = if cache.pieces == 1 { rem(row, a.kv_group) } else { piece };
        if writer == a.piece {
            let dram = *cache.piece.at(piece);
            attention::write_cache_vector(dram, 0, piece_block, cache_row, kv(row));
            for tile in 0..KEY_TILES {
                attention::write_cache_slice(dram, cache.value_offset, piece_block, cache_row, tile, value(row, tile));
            }
        }
        if !sliding || rem(row, a.kv_group) == a.piece {
            for p in 0..PIECES {
                attention::stage_query_faces(layout::query(p, row), attention::faces(row * TT_GPT_OSS_QUERY_GROUP),
                                             p * PIECE_HEADS, PIECE_HEADS);
            }
        }
    }
    noc::wait_id(id::BLOCKING, 0);
    // A full layer's pass reads rows of the cache other shards of the group wrote.
    if !sliding && a.kv_group > 1 {
        mesh::group_range(0, 0, 0, a.group_first, a.kv_group);
    }
}

/// Attention in a sliding-window layer for `count` rows at positions `first`.. (their inputs as for
/// attention_inputs); each row's output slice (this shard's heads) to its slot at TT_PREFILL_ATTENTION_OUT_L1_ADDR.
#[inline(never)]
fn sliding_attention(desc: &LayerDesc, sinks: Sinks, layer: u32, first: u32, count: u32, query: u32) {
    let a = AttentionShard::get();
    let attended = a.query_slice();
    // The ring is read into L1 once, before any of the rows' writes (the inputs' gather waits for the whole KV head
    // group). Row r is attended by shard r % kv_group, which brings the ring's copy up to row r from the rows' keys
    // and values (kv), as the ring is when the row attends it token by token.
    let cache = KvCache::of(desc);
    let ring_blocks = TT_GPT_OSS_SLIDING_WINDOW / TT_ATTENTION_BLOCK_TOKENS;
    let ring = Dram { coord: noc::own_coord(), addr: TT_ATTENTION_KEY_CHUNK_L1_ADDR };
    let ring_values = TT_ATTENTION_VALUE_CHUNK_L1_ADDR - TT_ATTENTION_KEY_CHUNK_L1_ADDR;
    attention::load_blocks(&cache, 0, 0, 0, ring_blocks, TT_ATTENTION_KEY_CHUNK_L1_ADDR, id::BLOCKING);
    attention::load_blocks(&cache, cache.value_offset, 0, 0, ring_blocks, TT_ATTENTION_VALUE_CHUNK_L1_ADDR, id::SECOND);
    noc::wait_id(id::BLOCKING, 0);
    sinks.wait(); // and the ring's values, read under the same ID
    attention_inputs(desc, RING_CACHE_MASK, first, count, query, &a, true);
    fence(); // BRISC reads the sinks in the pass
    let mut ring_rows = 0;
    let mut row = a.piece;
    while row < count {
        let position = first + row;
        while ring_rows <= row {
            let ring_row = (first + ring_rows) & RING_CACHE_MASK;
            attention::write_cache_vector(ring, 0, ring_row / TT_ATTENTION_BLOCK_TOKENS, ring_row, kv(ring_rows));
            for tile in 0..KEY_TILES {
                attention::write_cache_slice(ring, ring_values, ring_row / TT_ATTENTION_BLOCK_TOKENS, ring_row, tile,
                                             value(ring_rows, tile));
            }
            ring_rows += 1;
        }
        noc::wait_id(id::BLOCKING, 0);
        attention::pass(&cache, a.query_head_first - a.query_head_first % TT_GPT_OSS_QUERY_GROUP,
                        TT_GPT_OSS_QUERY_GROUP, 1, position + 1 - first_token(layer, position),
                        TT_ATTENTION_OUT_L1_ADDR,
                        PassScope { face_row: row * TT_GPT_OSS_QUERY_GROUP, preloaded: true, ..PassScope::default() });
        // Each shard of the group its heads' slice.
        for peer in 0..a.kv_group {
            noc::write_async(mesh::peer_coord(a.group_first + peer), TT_PREFILL_ATTENTION_OUT_L1_ADDR + row * attended,
                             TT_ATTENTION_OUT_L1_ADDR + peer * attended, attended, false);
        }
        noc::wait_id(id::BLOCKING, 0);
        row += a.kv_group;
    }
    if a.kv_group > 1 {
        mesh::group_range(0, 0, 0, a.group_first, a.kv_group);
    }
    profile::stage(TT_PROFILE_ATTENTION);
}

/// This shard's Q weight and bias (its rows' blocks).
fn query_weights(desc: &LayerDesc, a: &AttentionShard) -> (Dram, Dram) {
    (desc.query_weight.get(), desc.query_bias.get().offset(a.q_start * TT_MVMUL_TILE_DIM * 4))
}

const Q_BLOCKS: u32 = TT_QUERY_ROW_BLOCKS / SHARDS;

/// Q's bias (into a batch's `count` rows' outputs) and first strips, read ahead while the batch's norms run.
fn query_read_ahead(desc: &LayerDesc, a: &AttentionShard, count: u32) -> Ahead {
    let (weight, bias) = query_weights(desc, a);
    let mut query = Rows::<u32, ROWS_MAX>::new();
    query.fill(count, row_output);
    rows_read_ahead(Format::Fp32, weight, bias, TT_GPT_OSS_DIM, Q_BLOCKS, query.upto(count), 0)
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
    // With helpers, K and V on the first (partner_kv) while this shard computes Q.
    let kv_task = if prefill_helpers() != 0 { partner_kv_post(count, w, key_of(0), value_of(0)) } else { 0 };
    rows_matvec(Format::Fp32, q_weight, q_bias, TT_GPT_OSS_DIM, Q_BLOCKS, query.upto(count), GROUPS, q_ahead);
    if kv_task != 0 {
        prefill_partner_wait(kv_task, 0);
    } else {
        let (mut key, mut value) = (Rows::<u32, ROWS_MAX>::new(), Rows::<u32, ROWS_MAX>::new());
        key.fill(count, key_of);
        value.fill(count, value_of);
        kv_matvecs(w, &key, &value);
    }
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
        rows_matvec(Format::Fp32, self.weight, self.bias, TT_GPT_OSS_QUERY_WIDTH, self.blocks, self.outputs,
                    self.groups, ahead);
    }
}

/// Across chips, a batch's attention outputs (each shard its heads' slice of each row) gathered whole on every shard
/// as the output projection's token groups (OUTPUT_GROUPS): once every local peer has combined (the barrier), each
/// shard puts its slices into its group rows, then one local gather and one exchange across chips, posted on NoC 1, of
/// a piece a group. With `next_qkv`, the next batch's rows' Q, K and V (their norms are done) are computed while the
/// exchange is in flight. The projection's bias and first strips are read before the exchange's wait (after the next
/// Q, K and V, which use the staging buffers and the token groups the bias goes into); returns them.
#[inline(never)]
fn attention_outputs(count: u32, a: &AttentionShard, next_qkv: Option<(&LayerDesc, u32)>, o: &Projection) -> Ahead {
    const MAX_GROUPS: usize = (TT_MVMUL_ROWS_MAX / 8) as usize;
    let slice = a.query_slice();
    let bytes = a.query_heads * TT_GPT_OSS_HEAD_SIZE * TT_MVMUL_GROUP_ROW_BYTES / TT_MVMUL_TILE_DIM;
    let groups = count.div_ceil(8);
    let mut offsets = [0u32; MAX_GROUPS];
    let mut sizes = [0u32; MAX_GROUPS];
    mesh::barrier();
    // Eight rows a group: a gather, or a lone row's store.
    for group in 0..groups {
        let group_rows = (count - group * 8).min(8);
        let base = OUTPUT_GROUPS + group * TT_PREFILL_GROUP_BYTES + a.shard * bytes;
        let src: [u32; 8] = core::array::from_fn(|i| TT_PREFILL_ATTENTION_OUT_L1_ADDR + (group * 8 + i as u32) * slice);
        if group_rows > 1 {
            groups::store_gather(src.upto(group_rows), base, slice / 2);
        } else {
            groups::store_slot(src[0], slice / 2 / TT_MVMUL_TILE_DIM, base, 0);
        }
        *offsets.at_mut(group) = a.shard * bytes;
        *sizes.at_mut(group) = bytes;
    }
    mesh::allgather_strided(OUTPUT_GROUPS, TT_PREFILL_GROUP_BYTES, offsets.upto(groups), sizes.upto(groups), PEERS);
    mesh::exchange_send(OUTPUT_GROUPS, (a.shard - a.shard % PEERS) * bytes, PEERS * bytes, TT_PREFILL_GROUP_BYTES, groups,
                        TT_PCIE_STAGE_ADDR, 1);
    if let Some((desc, next)) = next_qkv {
        profile::stage(TT_PROFILE_ATTENTION);
        qkv(desc, next, Ahead::default());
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

/// One layer's attention half for a batch of `count` prompt tokens from `first_token`: their norms, then Q, K and V
/// for all of them (each weight strip read once), their attention (a token a pass in a sliding-window layer, one
/// pass in a full one), then the output projection for all of them. Across chips the batch after (`next` rows) has
/// its norms posted ahead, under this batch's Q, K and V or output projection; once they are, its norms are finished
/// before this batch's attention and its Q, K and V computed under this batch's output exchange.
#[inline(never)]
pub fn attention_half(desc: &LayerDesc, layer: u32, first_position: u32, first_token: u32, count: u32, next: u32,
                  mut state: Batches) -> Batches {
    const F32_BLOCK: u32 = TT_MVMUL_TILE_DIM * 4;
    const { assert!(TT_MVMUL_ROWS_MAX * TT_PREFILL_ROPE_BYTES <= TT_NOC_MAX_BULK_BYTES) };
    let shard = mesh::shard_index();
    let me = noc::own_coord();
    let a = AttentionShard::get();
    let norm = desc.attention_norm.get();
    let position = first_position + first_token;

    // The rows' RoPE tables and residual slots, under ID 0, once the last batch's slots are saved.
    noc::wait_id(id::BLOCKING, 0);
    noc::read_async(id::BLOCKING, rd32(TT_L1_ROPE_COORD_ADDR), rd32(TT_L1_ROPE_SRC_ADDR) + position * TT_PREFILL_ROPE_BYTES,
                    TT_PREFILL_ROPE_L1_ADDR, count * TT_PREFILL_ROPE_BYTES);
    residuals(first_token, count, Move::Load);
    if !state.ready {
        let q_ahead = query_read_ahead(desc, &a, count);
        norms(norm, count, state.posted);
        inputs_to_groups(count);
        state = Batches { posted: next != 0 && norms_ahead(first_token + count, next), ready: false };
        profile::stage(TT_PROFILE_NORM);
        qkv(desc, count, q_ahead);
        profile::stage(TT_PROFILE_QKV);
    }
    // The batch after's norms, if posted, into its token groups (this batch's Q, K and V are done with them).
    let ahead = next.min(PREFILL.rows);
    let pipelined = state.posted;
    if pipelined {
        norms(norm, ahead, true);
        inputs_to_groups(ahead);
        profile::stage(TT_PROFILE_NORM);
    }

    // The projections overwrite the rows' Q, K and V, which their attention consumed; across chips they go into the
    // token groups instead, which Q, K and V are done with (the rows' outputs may hold the batch after's Q), and read
    // the gathered groups.
    let mut output = Rows::<u32, ROWS_MAX>::new();
    output.fill(count, |row| {
        if SHARDS > PEERS { GROUPS + row * TT_PREFILL_VECTOR_BYTES } else { row_output(row) }
    });
    let first_block = residual_block_bound(shard, SHARDS);
    let o = Projection {
        weight: desc.attention_output_weight.get(),
        bias: desc.attention_output_bias.get().offset(first_block * F32_BLOCK),
        blocks: residual_block_bound(shard + 1, SHARDS) - first_block,
        outputs: output.upto(count),
        groups: if SHARDS > PEERS { OUTPUT_GROUPS } else { GROUPS },
    };

    // Each row's attention output slice (this shard's heads) goes to its slot of the pass output, then the rows'
    // outputs are gathered: across chips all at once (attention_outputs), on one chip a row at a time.
    let attended = a.query_slice();
    let sinks = Sinks::read(desc);
    if is_sliding(layer) {
        sliding_attention(desc, sinks, layer, position, count, row_output(0));
    } else {
        // Full attention: every token's key and value go into the cache first, then one pass attends for all of
        // them, each token to its own position.
        attention_inputs(desc, FULL_CACHE_MASK, position, count, row_output(0), &a, false);
        attention::tokens(desc, sinks, count, position + 1, TT_PREFILL_ATTENTION_OUT_L1_ADDR, &a, false);
    }
    let o_ahead = if SHARDS > PEERS {
        attention_outputs(count, &a, if pipelined { Some((desc, ahead)) } else { None }, &o)
    } else {
        let o_ahead = o.read_ahead();
        for row in 0..count {
            noc::write_async(me, vector(row) + a.shard * attended, TT_PREFILL_ATTENTION_OUT_L1_ADDR + row * attended,
                             attended, false);
            noc::wait_id(id::BLOCKING, 0);
            attention::gather_output(vector(row), &a);
            group_store(GROUPS, row, vector(row), TT_GPT_OSS_QUERY_WIDTH);
        }
        o_ahead
    };
    let after = if pipelined { next - ahead } else { next };
    let state = Batches {
        ready: pipelined,
        posted: after != 0 && norms_ahead(first_token + count + next - after, after),
    };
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

// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

//! L1 layout: prefill's buffers (prefill_layout, as this image's mapping has them), and every
//! stage's buffers as lists that the build checks (below); and the records kept in L1: the host's layer descriptors
//! and a prefill task's words (`task`).
use crate::constants::*;
use crate::hw::{Vol, at};
use crate::matvec::Dram;
use crate::mesh::{PEERS, SHARDS, residual_block_bound};
use crate::moe::EXPERTS;

/// The most residual blocks any shard of `shards` owns.
const fn residual_blocks_max(shards: u32) -> u32 {
    let mut largest = 0;
    let mut shard = 0;
    while shard < shards {
        let blocks = residual_block_bound(shard + 1, shards) - residual_block_bound(shard, shards);
        if blocks > largest {
            largest = blocks;
        }
        shard += 1;
    }
    largest
}

/// An expert pass's token groups: four (32 rows) at 32 shards, two at 8, where L1 has room for their inputs and
/// down projection inputs.
const fn pass_groups(shards: u32) -> u32 {
    if shards > TT_MAX_SHARDS { 4 } else { 2 }
}

/// An attention half's batch: 32 rows on one chip (each Q, K, V and output projection strip read once for 32 rows),
/// 16 across chips, where L1 has no room for 32; its attention runs TT_MVMUL_ROWS_MAX rows a pass. The MoE half's
/// router batches stay TT_MVMUL_ROWS_MAX rows.
const fn batch_rows(shards: u32) -> u32 {
    if shards > TT_MAX_SHARDS { TT_MVMUL_ROWS_MAX } else { 2 * TT_MVMUL_ROWS_MAX }
}

/// A prefill batch's buffers (for its 16-row router batches): two alternating BF16
/// vectors, the token groups of matvec inputs, each row's outputs (in the MoE half its router logits, later an expert
/// pass's down slices, later still a quarter as many rows' four, read back for their reduction), an expert pass's
/// down input groups and the batch's residual slots (the MoE half's `rows` of them below `end`, an attention half's
/// `batch` below `batch_end`: the rest lie over the MoE half's routed order, idle in the attention half).
pub struct PrefillLayout {
    pub rows: u32,
    pub batch: u32,
    pub row_output: u32,
    pub row_output_bytes: u32,
    pub down_input: u32,
    pub router: u32,
    pub down: u32,
    pub down_bytes: u32,
    pub residual: u32,
    pub end: u32,
    pub batch_end: u32,
}

const fn max(a: u32, b: u32) -> u32 {
    if a > b { a } else { b }
}

/// A prefill row's second buffer: its Q, K and V slices (FP32, FP32, BF16), later its projected residual slice.
const fn row_output_bytes(shards: u32) -> u32 {
    const F32_BLOCK: u32 = TT_MVMUL_TILE_DIM * 4;
    let kv_blocks = TT_KV_ROW_BLOCKS / shards;
    let qkv = TT_QUERY_ROW_BLOCKS / shards * F32_BLOCK + kv_blocks * F32_BLOCK + 32 + kv_blocks * F32_BLOCK / 2;
    max(qkv, residual_blocks_max(shards) * F32_BLOCK).next_multiple_of(64)
}

const fn prefill_layout(shards: u32) -> PrefillLayout {
    let rows = TT_MVMUL_ROWS_MAX;
    let batch = batch_rows(shards);
    let groups = pass_groups(shards) * TT_PREFILL_DIM_GROUP_BYTES;
    // The token groups: an expert pass's, a batch's Q, K and V inputs, and across chips the output projection's
    // outputs (a vector apart; on one chip its inputs are OUTPUT_GROUPS).
    let inputs = max(groups, batch / 8 * TT_PREFILL_DIM_GROUP_BYTES);
    let row_output = TT_PREFILL_STAGE_L1_ADDR
        + 2 * TT_PREFILL_VECTOR_BYTES
        + if shards > TT_MAX_SHARDS { max(inputs, batch * TT_PREFILL_VECTOR_BYTES) } else { inputs };
    let row_output_bytes = row_output_bytes(shards);
    let down_input = row_output + batch * row_output_bytes;
    // In 128-byte steps: the reduction unpacks a row's four slices as one array of four-block steps.
    let down_bytes = (residual_blocks_max(shards) * TT_MVMUL_TILE_DIM * 2 + 32).next_multiple_of(128);
    let residual = down_input + groups;
    let slot = residual_blocks_max(shards) * TT_MVMUL_TILE_DIM * 4;
    let moe = 8 * pass_groups(shards) * down_bytes;
    let end = if rows * TT_GPT_OSS_MAX_EXPERTS * 4 > rows * row_output_bytes || moe > rows * row_output_bytes {
        !0 // the MoE half's outputs don't fit the rows' outputs
    } else {
        residual + rows * slot
    };
    PrefillLayout {
        rows,
        batch,
        row_output,
        row_output_bytes,
        down_input,
        router: row_output,
        down: row_output,
        down_bytes,
        residual,
        end,
        batch_end: residual + batch * slot,
    }
}

/// This image's.
pub const PREFILL: PrefillLayout = prefill_layout(SHARDS);
const _: () = assert!(
    prefill_layout(8).end <= TT_PREFILL_BIAS_STAGE_L1_ADDR
        && prefill_layout(32).end <= TT_PREFILL_BIAS_STAGE_L1_ADDR
        && prefill_layout(8).batch_end <= TT_PREFILL_ROUTES_L1_ADDR
        && prefill_layout(32).batch_end <= TT_PREFILL_ROUTES_L1_ADDR
);

/// This image's attention batch.
pub const BATCH_ROWS: u32 = PREFILL.batch;

/// Two BF16 vectors, alternating between consecutive tokens (a peer may already be gathering into the next one's).
pub const fn vector(row: u32) -> u32 {
    TT_PREFILL_STAGE_L1_ADDR + (row & 1) * TT_PREFILL_VECTOR_BYTES
}

/// The batch's token groups of matvec inputs, after the two vectors.
pub const GROUPS: u32 = TT_PREFILL_STAGE_L1_ADDR + 2 * TT_PREFILL_VECTOR_BYTES;

pub const fn row_output(row: u32) -> u32 {
    PREFILL.row_output + row * PREFILL.row_output_bytes
}

/// A batch's norm output (BF16), or an expert pass's input, in slot `slot`.
pub const INPUT_BYTES: u32 = TT_GPT_OSS_DIM * 2;

pub const fn moe_input(slot: u32) -> u32 {
    TT_PREFILL_MOE_INPUT_L1_ADDR + slot * INPUT_BYTES
}

/// A prefill batch's attention inputs by piece: the KV head group's pieces (one each of its shards; the whole row on
/// one chip), piece p's rows from row p * TT_MVMUL_ROWS_MAX (its queries, an attention pass's) or p * BATCH_ROWS (its
/// keys and values, the batch's), so each shard sends its pieces to the group once a pass.
/// A row's piece of its queries (roped; the piece's query heads), of its key (FP32, before RoPE) and of its value
/// (BF16; 64 bytes a piece of one block, else the piece's blocks).
pub const KV_BLOCKS: u32 = TT_KV_ROW_BLOCKS / SHARDS;
pub const PIECE_HEADS: u32 = TT_GPT_OSS_QUERY_HEADS / SHARDS;
pub const PIECES: u32 = TT_GPT_OSS_QUERY_GROUP / PIECE_HEADS;
pub const QUERY_ROW_BYTES: u32 = PIECE_HEADS * TT_GPT_OSS_HEAD_SIZE * 2;
pub const KEY_ROW_BYTES: u32 = KV_BLOCKS * TT_MVMUL_TILE_DIM * 4;
pub const VALUE_ROW_BYTES: u32 = (KV_BLOCKS * TT_MVMUL_TILE_DIM).div_ceil(32) * 64;
const _: () = assert!(
    PIECES * KV_BLOCKS * TT_MVMUL_TILE_DIM == TT_GPT_OSS_HEAD_SIZE
        && TT_PREFILL_VALUE_L1_ADDR + PIECES * BATCH_ROWS * VALUE_ROW_BYTES <= TT_ROPE_COS_L1_ADDR
        && TT_PREFILL_KEY_F32_L1_ADDR + PIECES * BATCH_ROWS * KEY_ROW_BYTES <= TT_ATTENTION_KEY_F32_L1_ADDR
);

pub const fn query(piece: u32, row: u32) -> u32 {
    TT_PREFILL_QUERY_L1_ADDR + (piece * TT_MVMUL_ROWS_MAX + row) * QUERY_ROW_BYTES
}

pub const fn key_f32(piece: u32, row: u32) -> u32 {
    TT_PREFILL_KEY_F32_L1_ADDR + (piece * BATCH_ROWS + row) * KEY_ROW_BYTES
}

pub const fn value_row(piece: u32, row: u32) -> u32 {
    TT_PREFILL_VALUE_L1_ADDR + (piece * BATCH_ROWS + row) * VALUE_ROW_BYTES
}

/// A prefill row's roped key, as the cache rows hold it.
pub const fn kv(row: u32) -> u32 {
    TT_PREFILL_KV_L1_ADDR + row * TT_ATTENTION_CACHE_ROW_BYTES
}

/// A prefill row's value slice `tile` (16 dimensions): in its piece's row, as far into a 64-byte line as the piece's
/// bias (an odd block's a half line on).
pub const fn value(row: u32, tile: u32) -> u32 {
    let piece = tile / KV_BLOCKS;
    value_row(piece, row) + (piece * KV_BLOCKS % 2 + tile % KV_BLOCKS) * TT_MVMUL_TILE_DIM * 2
}

/// Prefill's norms, eight rows a group (one a local peer: its owner), a batch's groups in a set of buffers each
/// (on one chip four, over decode's residual, idle in an attention half; across chips two):
/// the owner's row input (the whole row, FP32) and the norm weights (the weights' unpack counts from the input, at
/// most 256 rows of 64 values on). Across chips the batch's rows go in one exchange: past decode's residual (which
/// the token embeddings use), the couriers' chip stage (every row's chip slices, a slice apart), then each tile's own
/// slices of the rows. Their scalars alternate as the vectors do.
pub mod norm {
    use super::*;

    pub const ROWS: u32 = 8;
    pub const SET: u32 = 0x6000;
    pub const SETS: u32 = BATCH_ROWS / ROWS;
    pub const WEIGHT_OFFSET: u32 = 0x3000;
    pub const STAGE_OFFSET: u32 = 0x12000;
    pub const OWN_OFFSET: u32 = 0x1D400;
    /// A shard's residual slice, rounded up to 512 bytes.
    pub const OWN_BYTES: u32 = (residual_blocks_max(SHARDS) * TT_MVMUL_TILE_DIM * 4).next_multiple_of(512);
    pub const CHIP_BYTES: u32 = TT_GPT_OSS_DIM * 4 / (SHARDS / PEERS);
    pub const STAGE: u32 = TT_PREFILL_NORM_INPUT_L1_ADDR + STAGE_OFFSET;

    const _: () = {
        assert!(TT_PREFILL_NORM_INPUT_L1_ADDR >= TT_RMS_SCALAR_L1_ADDR + 2 * TT_MAX_SHARDS * 4);
        assert!(
            SHARDS == PEERS
                || TT_PREFILL_NORM_INPUT_L1_ADDR + OWN_OFFSET + TT_MVMUL_ROWS_MAX * OWN_BYTES
                    <= TT_PREFILL_MOE_INPUT_L1_ADDR
        );
        assert!(if SHARDS > PEERS {
            TT_PREFILL_NORM_INPUT_L1_ADDR + SETS * SET <= TT_MOE_RESIDUAL_L1_ADDR
                && TT_MOE_RESIDUAL_L1_ADDR + RESIDUAL.bytes <= STAGE
        } else {
            TT_PREFILL_NORM_INPUT_L1_ADDR + SETS * SET <= TT_PREFILL_MOE_INPUT_L1_ADDR
        });
        assert!(TT_GPT_OSS_DIM * 4 <= WEIGHT_OFFSET && WEIGHT_OFFSET + TT_GPT_OSS_DIM * 4 <= SET);
        assert!(SHARDS == PEERS || STAGE_OFFSET + TT_MVMUL_ROWS_MAX * CHIP_BYTES <= OWN_OFFSET);
        assert!(WEIGHT_OFFSET / (64 * 4) + TT_GPT_OSS_DIM.div_ceil(64) <= 256);
        assert!(BATCH_ROWS <= SETS * ROWS && ROWS <= PEERS && TT_MVMUL_ROWS_MAX * 2880 <= TT_PCIE_STAGE_BYTES);
    };

    pub const fn input(row: u32) -> u32 {
        TT_PREFILL_NORM_INPUT_L1_ADDR + row / ROWS % SETS * SET
    }

    pub const fn weight(row: u32) -> u32 {
        input(row) + WEIGHT_OFFSET
    }

    pub const fn own(row: u32) -> u32 {
        TT_PREFILL_NORM_INPUT_L1_ADDR + OWN_OFFSET + row * OWN_BYTES
    }

    pub const fn scalars(row: u32) -> u32 {
        TT_RMS_SCALAR_L1_ADDR + (row & 1) * TT_MAX_SHARDS * 4
    }
}

/// A batch's gathered attention outputs: the output projection's token groups. Across chips over the MoE half's
/// inputs (idle from the next batch's norm groups to the norm groups after): a shard's heads are a group's 8 group
/// rows on from the shard's first (2 KB), a chip's (its shards' in order) one write a group, which a command and the
/// stage hold. On one chip just below the PCIe stage, over the norm outputs and the attention scratch (both idle from
/// the attention outputs' gather to the projection's end).
pub const OUTPUT_GROUPS: u32 = if SHARDS > PEERS {
    TT_PREFILL_MOE_INPUT_L1_ADDR
} else {
    TT_PCIE_STAGE_ADDR - BATCH_ROWS / 8 * TT_PREFILL_GROUP_BYTES
};
const _: () = assert!(
    SHARDS == PEERS
        || (TT_PREFILL_GROUP_BYTES / (SHARDS / PEERS) <= TT_NOC_MAX_BULK_BYTES
            && TT_MVMUL_ROWS_MAX / 8 * TT_PREFILL_GROUP_BYTES / (SHARDS / PEERS) <= TT_PCIE_STAGE_BYTES)
);

/// An expert pass's most rows and a group tile's share of them: across chips TT_PREFILL_PASS_GROUPS_MAX token groups,
/// 8 rows a group tile (a shard's down input set holds one group beside its chip stage); on one chip 16 a group tile
/// (its input slots and its set's two groups), 192 for a shard and eleven helpers. The reduction reads back DOWN_ROWS
/// rows' slices at a time. A tile computes up to TILE_ROWS of a pass's rows (the token-group kernel takes up to four
/// groups).
const PASS_GROUPS: u32 = pass_groups(SHARDS);
pub const PASS_TILE_ROWS: u32 = if SHARDS > TT_MAX_SHARDS { 8 } else { 16 };
pub const PASS_ROWS: u32 = if SHARDS > TT_MAX_SHARDS { 8 * TT_PREFILL_PASS_GROUPS_MAX } else { 12 * PASS_TILE_ROWS };
pub const DOWN_ROWS: u32 = 2 * PASS_GROUPS;
pub const TILE_ROWS: u32 = 32;
// The reduction unpacks a row's slices (moe::reduce_blocks) in 128-byte Z steps, the next slice down_bytes on.
const _: () = assert!((3 * PREFILL.down_bytes + residual_blocks_max(SHARDS) * 32) / 128 <= 256);

/// Slot `slot` of the L1 down area: a down projection output, BF16 from block `first` on, as far into a 64-byte line
/// as that block's bias (a NoC read keeps the address bits below 64).
pub const fn down_slice(slot: u32, first: u32) -> u32 {
    PREFILL.down + slot * PREFILL.down_bytes + first * 32 % 64
}

/// Pass n's down input set (n % 2): each group tile's own groups from its base; on a shard, its chip stage.
pub const fn pass_set(n: u32) -> u32 {
    if n & 1 != 0 { TT_PREFILL_DOWN_INPUT2_L1_ADDR } else { PREFILL.down_input }
}

pub const CHIP_STRIDE: u32 =
    if SHARDS > TT_MAX_SHARDS { TT_PREFILL_CHIP_GROUP_BYTES } else { TT_PREFILL_DIM_GROUP_BYTES };

/// A buffer: its address, size and alignment.
#[derive(Clone, Copy)]
pub struct Region {
    pub addr: u32,
    pub bytes: u32,
    pub align: u32,
}

const fn region(addr: u32, bytes: u32) -> Region {
    Region { addr, bytes, align: 16 }
}

/// A stage's buffers, built in a loop (row by row).
pub struct Regions {
    r: [Region; 128],
    n: u32,
}

impl Regions {
    const fn new() -> Regions {
        Regions { r: [Region { addr: 0, bytes: 0, align: 0 }; 128], n: 0 }
    }

    const fn add(&mut self, region: Region) {
        self.r[self.n as usize] = region; // compile time: a 129th fails the build
        self.n += 1;
    }

    const fn add_all(&mut self, regions: &[Region]) {
        let mut i = 0;
        while i < regions.len() {
            self.add(regions[i]);
            i += 1;
        }
    }

    const fn of(regions: &[Region]) -> Regions {
        let mut list = Regions::new();
        list.add_all(regions);
        list
    }

    /// The first misaligned buffer, or one sharing bytes with an earlier one: its position from 1 (0: none).
    const fn bad(&self) -> u32 {
        let mut i = 0;
        while i < self.n as usize {
            let a = self.r[i];
            if a.addr % a.align != 0 {
                return i as u32 + 1;
            }
            let mut j = 0;
            while j < i {
                let b = self.r[j];
                if a.addr < b.addr + b.bytes && b.addr < a.addr + a.bytes {
                    return i as u32 + 1;
                }
                j += 1;
            }
            i += 1;
        }
        0
    }
}

// Decode's fixed buffers, stage by stage: each list holds the buffers live together during its stage (one whose
// bytes a stage reads, writes or keeps for a later one). Through a whole token: the layer descriptors, the residual
// (with the trailing group a residual addition packs), the position's RoPE tables and the PCIe stage peers'
// exchanges arrive in.
const LAYER_DESCS: Region = region(TT_LAYER_DESC_L1_ADDR, TT_GPT_OSS_MAX_LAYERS * TT_LAYER_DESC_BYTES);
const RESIDUAL: Region = region(TT_MOE_RESIDUAL_L1_ADDR, (TT_GPT_OSS_DIM + 63) * 4);
const ROPE_TABLES: Region = Region { addr: TT_ROPE_COS_L1_ADDR, bytes: TT_PREFILL_ROPE_BYTES, align: 64 };
const PCIE_STAGE: Region = region(TT_PCIE_STAGE_ADDR, TT_PCIE_STAGE_BYTES + 64); // and the exchange block
// A norm's own: the weights, the scalars (two sets), the BF16 output (the next matvec's input), the SFPU partials.
const NORM_WEIGHT: Region = region(TT_RMS_WEIGHT_L1_ADDR, TT_GPT_OSS_DIM * 4);
const NORM_SCALARS: Region = region(TT_RMS_SCALAR_L1_ADDR, 2 * TT_MAX_SHARDS * 4);
const NORM_OUTPUT: Region = region(TT_MVMUL_B_L1_ADDR, TT_GPT_OSS_DIM * 2);
const NORM_PARTIALS: Region = region(TT_RMS_PARTIAL_L1_ADDR, TT_RMS_PARTIALS * 4);
/// A BF16 matvec's strips in flight: `columns` wide, up to three.
const fn bf16_strips(columns: u32, strips: u32) -> Region {
    region(TT_BF16_STAGE_L1_ADDR, strips * columns * 32)
}
const DECODE_Q_BYTES: u32 = TT_QUERY_ROW_BLOCKS / SHARDS * TT_MVMUL_TILE_DIM * 4;
const DECODE_GROUP_QUERY_BYTES: u32 = TT_GPT_OSS_QUERY_GROUP * TT_GPT_OSS_HEAD_SIZE * 2;
// With a spread cache (32 shards), each part's eight rows' save, two halves a quarter; otherwise none.
const DECODE_SAVE_BYTES: u32 =
    if SHARDS > TT_GPT_OSS_KV_HEADS { 2 * TT_KV_MAX_PIECES * TT_ATTENTION_PARTIAL_BYTES } else { 0 };
const KEY: Region = region(TT_ATTENTION_KEY_F32_L1_ADDR, TT_GPT_OSS_HEAD_SIZE * 4);
const VALUE: Region = region(TT_ATTENTION_VALUE_L1_ADDR, TT_GPT_OSS_HEAD_SIZE * 2);
const ATTENTION_OUT: Region = region(TT_ATTENTION_OUT_L1_ADDR, TT_GPT_OSS_QUERY_WIDTH * 2);

/// The token's embedding row (BF16), widened into the residual.
const EMBEDDING: [Region; 5] =
    [LAYER_DESCS, RESIDUAL, ROPE_TABLES, PCIE_STAGE, region(TT_RMS_WEIGHT_L1_ADDR, TT_GPT_OSS_DIM * 2)];
/// The attention norm, with Q's, K's and V's biases and Q's first two strips read meanwhile.
const ATTENTION_NORM: [Region; 12] = [
    LAYER_DESCS,
    RESIDUAL,
    ROPE_TABLES,
    PCIE_STAGE,
    NORM_WEIGHT,
    NORM_SCALARS,
    NORM_OUTPUT,
    NORM_PARTIALS,
    region(TT_ATTENTION_QUERY_F32_L1_ADDR, DECODE_Q_BYTES),
    KEY,
    VALUE,
    bf16_strips(TT_GPT_OSS_DIM, 2),
];
/// Q, K and V (FP32 Q and K, BF16 V; with a spread cache the KV head group's pieces gathered), roped into the BF16
/// query and key.
const ATTENTION_INPUTS: [Region; 11] = [
    LAYER_DESCS,
    RESIDUAL,
    ROPE_TABLES,
    PCIE_STAGE,
    NORM_OUTPUT,
    bf16_strips(TT_GPT_OSS_DIM, 3),
    region(TT_ATTENTION_QUERY_F32_L1_ADDR, DECODE_Q_BYTES),
    region(TT_ATTENTION_QUERY_L1_ADDR, DECODE_GROUP_QUERY_BYTES),
    KEY,
    region(TT_ATTENTION_KEY_L1_ADDR, TT_GPT_OSS_HEAD_SIZE * 2),
    VALUE,
];
// An attention pass's own (decode's and prefill's): the sinks, a chunk's keys and values, the scores' packed blocks,
// their softmax weights, the scores and the statistics pattern.
const PASS_SCRATCH: [Region; 7] = [
    region(TT_ATTENTION_SINK_L1_ADDR, TT_GPT_OSS_QUERY_HEADS * 2),
    region(TT_ATTENTION_KEY_CHUNK_L1_ADDR, TT_ATTENTION_SCORE_CHUNK_TOKENS * TT_ATTENTION_CACHE_ROW_BYTES),
    region(TT_ATTENTION_VALUE_CHUNK_L1_ADDR, TT_ATTENTION_SCORE_CHUNK_TOKENS * TT_ATTENTION_CACHE_ROW_BYTES),
    region(TT_ATTENTION_DOT_L1_ADDR, TT_GPT_OSS_QUERY_GROUP * TT_ATTENTION_BLOCK_TOKENS * 4),
    region(TT_ATTENTION_P_L1_ADDR, TT_ATTENTION_SCORE_CHUNK_TOKENS * TT_GPT_OSS_QUERY_GROUP * 2),
    region(TT_ATTENTION_SCORE_L1_ADDR, TT_ATTENTION_SCORE_CHUNK_TOKENS * TT_GPT_OSS_QUERY_GROUP * 4),
    region(TT_ATTENTION_STATS_L1_ADDR, TT_ATTENTION_ROWS_MAX * TT_ATTENTION_BLOCK_TOKENS * 4),
];
/// A token's attention pass: its query faces, the pass's scratch, the saves (spread caches) and the gathered output.
const fn attention() -> Regions {
    let mut list = Regions::of(&[
        LAYER_DESCS,
        RESIDUAL,
        ROPE_TABLES,
        PCIE_STAGE,
        region(TT_ATTENTION_QUERY_L1_ADDR, DECODE_GROUP_QUERY_BYTES),
        region(TT_ATTENTION_QUERY_FACE_L1_ADDR, TT_ATTENTION_QUERY_FACE_BYTES),
    ]);
    list.add_all(&PASS_SCRATCH);
    list.add(region(TT_ATTENTION_OUTPUT_SAVE_L1_ADDR, DECODE_SAVE_BYTES));
    list.add(ATTENTION_OUT);
    list
}
/// The output gather with the projection's bias and first strips read meanwhile, then the projection.
const OUTPUT_PROJECTION: [Region; 7] = [
    LAYER_DESCS,
    RESIDUAL,
    ROPE_TABLES,
    PCIE_STAGE,
    ATTENTION_OUT,
    region(TT_MOE_PROJECTED_L1_ADDR, (TT_GPT_OSS_DIM + 63) * 4),
    bf16_strips(TT_GPT_OSS_QUERY_WIDTH, 3),
];
/// The post-attention norm, with the router's bias and first strips read meanwhile, then the router.
const ROUTER: [Region; 10] = [
    LAYER_DESCS,
    RESIDUAL,
    ROPE_TABLES,
    PCIE_STAGE,
    NORM_WEIGHT,
    NORM_SCALARS,
    NORM_OUTPUT,
    NORM_PARTIALS,
    region(TT_BF16_MVMUL_OUT_L1_ADDR, EXPERTS * 4),
    bf16_strips(TT_GPT_OSS_DIM, 3),
];
/// The experts: each one's gate and up (the down biases already in their outputs), SwiGLU into the hidden vectors,
/// the down projections.
const EXPERT: [Region; 10] = [
    LAYER_DESCS,
    RESIDUAL,
    ROPE_TABLES,
    PCIE_STAGE,
    NORM_OUTPUT,
    region(TT_SWIGLU_GATE_L1_ADDR, TT_SWIGLU_EXPERT_BYTES),
    region(TT_SWIGLU_UP_L1_ADDR, TT_SWIGLU_EXPERT_BYTES),
    region(TT_BFP8_STAGE_L1_ADDR, 3 * TT_BFP8_STRIP_BYTES),
    region(TT_MOE_HIDDEN_L1_ADDR, 4 * TT_SWIGLU_OUTPUT_BYTES),
    region(TT_MOE_DOWN4_L1_ADDR, 4 * TT_MOE_DOWN4_EXPERT_BYTES),
];
/// The output norm and the LM head, a chunk of logits at a time.
const FINAL_LOGITS: [Region; 9] = [
    LAYER_DESCS,
    RESIDUAL,
    PCIE_STAGE,
    NORM_WEIGHT,
    NORM_SCALARS,
    NORM_OUTPUT,
    NORM_PARTIALS,
    region(TT_BF16_MVMUL_OUT_L1_ADDR, TT_SWIGLU_GATE_L1_ADDR - TT_BF16_MVMUL_OUT_L1_ADDR),
    bf16_strips(TT_GPT_OSS_DIM, 3),
];

// Prefill's buffers live together, stage by stage, as for decode: an attention batch's BATCH_ROWS rows' buffers (a
// router batch's TT_MVMUL_ROWS_MAX) row by row, an attention pass's TT_MVMUL_ROWS_MAX. Through the whole command:
// the layer descriptors and the PCIe stage; through a batch's attention half, its RoPE tables and residual slots.
const ROWS: u32 = BATCH_ROWS;
const SLOTS: Region = region(PREFILL.residual, PREFILL.batch_end - PREFILL.residual);
const MOE_SLOTS: Region = region(PREFILL.residual, PREFILL.end - PREFILL.residual);

const fn command(list: &mut Regions) {
    list.add(LAYER_DESCS);
    list.add(PCIE_STAGE);
}

const fn batch(list: &mut Regions) {
    command(list);
    list.add(Region { addr: TT_PREFILL_ROPE_L1_ADDR, bytes: TT_MVMUL_ROWS_MAX * TT_PREFILL_ROPE_BYTES, align: 64 });
    list.add(SLOTS);
}

/// A batch's norms: both sets, each row's BF16 output, and across chips the chip stage and each row's own slice;
/// without `outputs`, only what posting them ahead writes.
const fn norms(list: &mut Regions, outputs: bool, rows: u32) {
    if outputs {
        list.add(NORM_SCALARS);
        list.add(NORM_PARTIALS);
    }
    let mut row = 0;
    while row < rows {
        list.add(region(norm::input(row), TT_GPT_OSS_DIM * 4));
        list.add(region(norm::weight(row), TT_GPT_OSS_DIM * 4));
        row += norm::ROWS;
    }
    if SHARDS > PEERS {
        list.add(region(norm::STAGE, rows * norm::CHIP_BYTES));
    }
    let mut row = 0;
    while row < rows {
        if SHARDS > PEERS {
            list.add(region(norm::own(row), residual_blocks_max(SHARDS) * TT_MVMUL_TILE_DIM * 4));
        }
        if outputs {
            list.add(region(moe_input(row), INPUT_BYTES));
        }
        row += 1;
    }
}

/// A batch's gathered attention outputs.
const fn output_groups(list: &mut Regions) {
    list.add(region(OUTPUT_GROUPS, ROWS / 8 * TT_PREFILL_GROUP_BYTES));
}

const fn groups(list: &mut Regions) {
    list.add(region(GROUPS, PREFILL.row_output - GROUPS));
}

const fn row_outputs(list: &mut Regions) {
    let mut row = 0;
    while row < ROWS {
        list.add(region(row_output(row), PREFILL.row_output_bytes));
        row += 1;
    }
}

/// The rows' key pieces (FP32, before RoPE), roped keys and value pieces.
const fn kvs(list: &mut Regions) {
    list.add(region(key_f32(0, 0), key_f32(PIECES, 0) - key_f32(0, 0)));
    list.add(region(kv(0), kv(TT_MVMUL_ROWS_MAX) - kv(0)));
    list.add(region(value_row(0, 0), value_row(PIECES, 0) - value_row(0, 0)));
}

/// The command's embeddings: the prompt's tokens (written by the host), each token's embedding row widened into
/// decode's residual and its owned slice saved to the staging in DRAM.
const fn prefill_embeddings() -> Regions {
    let mut list = Regions::of(&EMBEDDING);
    list.add(region(TT_PREFILL_TOKENS_L1_ADDR, TT_PREFILL_MAX_TOKENS * 4));
    list
}

/// The attention half's norms, with Q's first strips read ahead (its bias into the rows' outputs); `after`: across
/// chips, the batch after's, finished after this batch's attention (its output slices kept, no strips read).
const fn prefill_attention_norm(after: bool) -> Regions {
    let mut list = Regions::new();
    batch(&mut list);
    norms(&mut list, true, ROWS);
    groups(&mut list);
    row_outputs(&mut list);
    kvs(&mut list);
    list.add(if after { ATTENTION_OUT_ROWS } else { bf16_strips(TT_GPT_OSS_DIM, 2) });
    list
}

/// Q into the rows' outputs, K and V into their rows (across chips, the batch after's, with the batch's output
/// exchange in flight, or with the batch after's norms posted).
const fn prefill_qkv() -> Regions {
    let mut list = Regions::new();
    batch(&mut list);
    groups(&mut list);
    row_outputs(&mut list);
    kvs(&mut list);
    if SHARDS > PEERS {
        output_groups(&mut list);
    }
    norms(&mut list, false, ROWS);
    list.add(bf16_strips(TT_GPT_OSS_DIM, 3));
    list
}

/// The output projection, into the gathered rows (across chips, with the batch after's Q, K and V in their rows and
/// the norms after posted) or the rows' outputs.
const fn prefill_output_projection() -> Regions {
    let mut list = Regions::new();
    batch(&mut list);
    groups(&mut list);
    output_groups(&mut list);
    row_outputs(&mut list);
    if SHARDS > PEERS {
        kvs(&mut list);
        norms(&mut list, false, ROWS);
    }
    list.add(bf16_strips(TT_GPT_OSS_QUERY_WIDTH, 3));
    list
}

const QUARTERS: u32 = if SHARDS > TT_GPT_OSS_KV_HEADS { SHARDS / TT_GPT_OSS_KV_HEADS } else { 1 };
const OWNED_HEADS: u32 = TT_GPT_OSS_QUERY_HEADS / SHARDS;
const ATTENTION_OUT_ROWS: Region =
    region(TT_PREFILL_ATTENTION_OUT_L1_ADDR, ROWS * OWNED_HEADS * TT_GPT_OSS_HEAD_SIZE * 2);

/// The rows' attention: their roped queries and staged faces, keys and values, decode's pass scratch, the saves and
/// the rows' output slices (tt_prefill_attention_fits' sizes), and a sliding layer's one-token output.
const fn prefill_attention() -> Regions {
    let faces = (TT_MVMUL_ROWS_MAX * OWNED_HEADS * QUARTERS).div_ceil(TT_GPT_OSS_QUERY_GROUP);
    let mut list = Regions::new();
    batch(&mut list);
    groups(&mut list);
    row_outputs(&mut list);
    kvs(&mut list);
    list.add(region(query(0, 0), query(PIECES, 0) - query(0, 0)));
    list.add(region(TT_ATTENTION_QUERY_FACE_L1_ADDR, faces * TT_ATTENTION_QUERY_FACE_BYTES));
    list.add_all(&PASS_SCRATCH);
    list.add(region(TT_ATTENTION_OUTPUT_SAVE_L1_ADDR, TT_ATTENTION_SAVE_SLOTS * TT_ATTENTION_PARTIAL_BYTES));
    list.add(ATTENTION_OUT_ROWS);
    list.add(region(TT_ATTENTION_OUT_L1_ADDR, DECODE_GROUP_QUERY_BYTES));
    if SHARDS > PEERS {
        norms(&mut list, false, ROWS); // the batch after's, posted
    }
    list
}

/// The rows' outputs gathered: across chips as token groups, on one chip through the two vectors into the
/// projection's token groups; meanwhile two strips are read into staging buffers 1 and 2 (on one chip the
/// projection's, across chips the next batch's Q's; the projection's are then listed with its stage), their bias into
/// the rows' outputs.
const fn prefill_attention_outputs() -> Regions {
    let strip = if SHARDS > PEERS { TT_GPT_OSS_DIM } else { TT_GPT_OSS_QUERY_WIDTH } * 32;
    let mut list = Regions::new();
    batch(&mut list);
    groups(&mut list);
    output_groups(&mut list);
    list.add(ATTENTION_OUT_ROWS);
    list.add(region(vector(0), TT_PREFILL_VECTOR_BYTES));
    list.add(region(vector(1), TT_PREFILL_VECTOR_BYTES));
    list.add(region(TT_BF16_STAGE_L1_ADDR + strip, 2 * strip));
    row_outputs(&mut list);
    list
}

const ROUTES: Region = region(TT_PREFILL_ROUTES_L1_ADDR, TT_PREFILL_MAX_TOKENS * TT_PREFILL_ROUTE_BYTES);

/// The MoE half's norms and the router (each row's logits; its top four through decode's logits buffer), with the
/// next batch's first norm group posted under it.
const fn prefill_router() -> Regions {
    let mut list = Regions::new();
    command(&mut list);
    list.add(MOE_SLOTS);
    norms(&mut list, true, TT_MVMUL_ROWS_MAX);
    groups(&mut list);
    list.add(region(PREFILL.router, TT_MVMUL_ROWS_MAX * TT_GPT_OSS_MAX_EXPERTS * 4));
    list.add(bf16_strips(TT_GPT_OSS_DIM, 3));
    list.add(region(TT_BF16_MVMUL_OUT_L1_ADDR, EXPERTS * 4));
    list.add(ROUTES);
    list
}

/// The expert passes: the routed order, a pass's inputs read ahead and its token groups, gate and up, the two down
/// input sets, the down area and (across chips) the pass stage.
const fn prefill_passes() -> Regions {
    let mut list = Regions::new();
    command(&mut list);
    list.add(ROUTES);
    list.add(region(TT_PREFILL_ORDER_L1_ADDR, TT_PREFILL_MAX_TOKENS * 4 * 4));
    list.add(region(TT_PREFILL_BIAS_STAGE_L1_ADDR, TT_PREFILL_BIAS_STAGE_BYTES));
    let mut slot = 0;
    while slot < TT_MVMUL_ROWS_MAX {
        list.add(region(moe_input(slot), INPUT_BYTES));
        slot += 1;
    }
    groups(&mut list);
    list.add(region(TT_SWIGLU_GATE_L1_ADDR, 2 * TT_SWIGLU_EXPERT_BYTES));
    list.add(region(TT_BFP8_STAGE_L1_ADDR, 3 * TT_BFP8_STRIP_BYTES));
    list.add(region(pass_set(0), PASS_GROUPS * TT_PREFILL_DIM_GROUP_BYTES));
    list.add(region(pass_set(1), PASS_GROUPS * TT_PREFILL_DIM_GROUP_BYTES));
    list.add(region(down_slice(0, 0), TILE_ROWS * PREFILL.down_bytes));
    if SHARDS > PEERS {
        list.add(region(TT_PREFILL_PASS_STAGE_L1_ADDR, TT_PREFILL_PASS_GROUPS_MAX * TT_PREFILL_CHIP_GROUP_BYTES));
    }
    list
}

// An expert matvec's bias blocks fit the bias stage at any offset in a 64-byte line (passes::expert_bias).
const _: () = assert!((max(TT_MOE_BLOCKS.div_ceil(8), residual_blocks_max(8)) + 1) * 32 <= TT_PREFILL_BIAS_STAGE_BYTES);

/// The reduction: rows' four down slices read back and the residual slots.
const fn prefill_reduction() -> Regions {
    let mut list = Regions::new();
    command(&mut list);
    list.add(ROUTES);
    list.add(region(down_slice(0, 0), DOWN_ROWS * 4 * PREFILL.down_bytes));
    list.add(MOE_SLOTS);
    list
}

/// Every stage's buffers, decode's then prefill's.
const L1_MAP: [Regions; 18] = [
    Regions::of(&EMBEDDING),
    Regions::of(&ATTENTION_NORM),
    Regions::of(&ATTENTION_INPUTS),
    attention(),
    Regions::of(&OUTPUT_PROJECTION),
    Regions::of(&ROUTER),
    Regions::of(&EXPERT),
    Regions::of(&FINAL_LOGITS),
    prefill_embeddings(),
    prefill_attention_norm(false),
    prefill_attention_norm(true),
    prefill_qkv(),
    prefill_attention(),
    prefill_attention_outputs(),
    prefill_output_projection(),
    prefill_router(),
    prefill_passes(),
    prefill_reduction(),
];

// The image's limits, as symbols brisc.ld reads: the boot code ends at TT_PARK_END, the image (with .bss) below the
// matvec input, and the run-once code, loaded at the matvec input, below the control block.
#[allow(unsafe_code)] // symbols for the linker script, no code
mod limits {
    core::arch::global_asm!(
        ".globl TT_PARK_END",
        ".set TT_PARK_END, {park}",
        ".globl TT_IMAGE_END",
        ".set TT_IMAGE_END, {image}",
        ".globl TT_ONCE_END",
        ".set TT_ONCE_END, {once}",
        park = const crate::constants::TT_PARK_END,
        image = const crate::constants::TT_MVMUL_B_L1_ADDR,
        once = const crate::constants::TT_L1_SENTINEL_ADDR,
    );
}

// The control block (constants.rs's TT_L1_* words, which the host and the firmware share): every word, at its size.
const fn word(addr: u32) -> Region {
    Region { addr, bytes: 4, align: 4 }
}

const fn words(addr: u32, count: u32) -> Region {
    Region { addr, bytes: count * 4, align: 4 }
}

const CONTROL: [Region; 43] = [
    word(TT_L1_SENTINEL_ADDR),
    word(TT_L1_GO_ADDR),
    word(TT_L1_COMMAND_ADDR),
    word(TT_L1_TOKEN_FLAGS_ADDR),
    word(TT_L1_TOKEN_INDEX_ADDR),
    word(TT_L1_LAYER_POSITION_ADDR),
    word(TT_L1_LAYER_COUNT_ADDR),
    word(TT_L1_PREFILL_COUNT_ADDR),
    word(TT_L1_PEER_INDEX_ADDR),
    word(TT_L1_TOKEN_OUTPUT_NORM_COORD_ADDR),
    word(TT_L1_TOKEN_OUTPUT_NORM_SRC_ADDR),
    word(TT_L1_TOKEN_OUTPUT_WEIGHT_COORD_ADDR),
    word(TT_L1_TOKEN_OUTPUT_WEIGHT_SRC_ADDR),
    word(TT_L1_TOKEN_LOGITS_COORD_ADDR),
    word(TT_L1_TOKEN_LOGITS_SRC_ADDR),
    word(TT_L1_SHARD_INDEX_ADDR),
    words(TT_L1_SHARD_COORD_ADDR, TT_MAX_SHARDS),
    words(TT_L1_EMBEDDING_STRIPE_ADDR, 2 * TT_MAX_SHARDS),
    word(TT_L1_PROFILE_MARK_ADDR),
    words(TT_L1_PROFILE_STAGE_ADDR, TT_PROFILE_STAGES),
    word(TT_L1_ATOMIC_RESULT_ADDR),
    word(TT_L1_TOKEN_LOGITS_MID_ADDR),
    words(TT_L1_ALLGATHER_ARRIVE_ADDR, TT_MAX_SHARDS),
    words(TT_L1_ALLGATHER_TARGET_ADDR, TT_MAX_SHARDS),
    words(TT_L1_EMBEDDING_DMA_ADDR, 2),
    word(TT_L1_ROPE_COORD_ADDR),
    word(TT_L1_ROPE_SRC_ADDR),
    word(TT_L1_PREFILL_STAGE_COORD_ADDR),
    word(TT_L1_PREFILL_STAGE_SRC_ADDR),
    word(TT_L1_PARTNER_COORD_ADDR),
    word(TT_L1_HELPER_SEQUENCE_ADDR),
    word(TT_L1_HELPER_DONE_ADDR),
    words(TT_L1_HELPER_TASK_ADDR, TT_HELPER_TASK_WORDS),
    word(TT_L1_HELPER_RUNS_ADDR),
    words(TT_L1_PREFILL_TASK_ADDR, TT_PREFILL_TASK_WORDS),
    words(TT_L1_PREFILL_PARTNER_DONE_ADDR, TT_MAX_HELPERS),
    words(TT_L1_HELPER_COORD_ADDR, TT_MAX_HELPERS),
    word(TT_L1_CHAIN_UP_ADDR),
    word(TT_L1_CHAIN_DOWN_ADDR),
    word(TT_L1_CHAIN_ARRIVED_ADDR),
    word(TT_L1_CHAIN_CONSUMED_ADDR),
    word(TT_L1_CHAIN_ARRIVED_SRC_ADDR),
    word(TT_L1_CHAIN_CONSUMED_SRC_ADDR),
];

// constants.rs's other L1 addresses: each names a buffer, so each lies in a buffer of some stage (and across chips,
// TT_PREFILL_PASS_STAGE_L1_ADDR too).
const ADDRESSES: [u32; 48] = [
    TT_PCIE_STAGE_ADDR,
    TT_PCIE_EXCHANGE_ADDR,
    TT_LAYER_DESC_L1_ADDR,
    TT_MVMUL_B_L1_ADDR,
    TT_MOE_HIDDEN_L1_ADDR,
    TT_BF16_MVMUL_OUT_L1_ADDR,
    TT_SWIGLU_GATE_L1_ADDR,
    TT_SWIGLU_UP_L1_ADDR,
    TT_SWIGLU_OUT_L1_ADDR,
    TT_BFP8_STAGE_L1_ADDR,
    TT_BF16_STAGE_L1_ADDR,
    TT_PREFILL_ATTENTION_OUT_L1_ADDR,
    TT_ATTENTION_OUTPUT_SAVE_L1_ADDR,
    TT_ATTENTION_QUERY_F32_L1_ADDR,
    TT_ATTENTION_QUERY_L1_ADDR,
    TT_ATTENTION_KEY_F32_L1_ADDR,
    TT_ATTENTION_KEY_L1_ADDR,
    TT_ATTENTION_VALUE_L1_ADDR,
    TT_ATTENTION_OUT_L1_ADDR,
    TT_PREFILL_QUERY_L1_ADDR,
    TT_PREFILL_KEY_F32_L1_ADDR,
    TT_PREFILL_KV_L1_ADDR,
    TT_PREFILL_VALUE_L1_ADDR,
    TT_ROPE_COS_L1_ADDR,
    TT_ROPE_SIN_L1_ADDR,
    TT_RMS_PARTIAL_L1_ADDR,
    TT_RMS_SCALAR_L1_ADDR,
    TT_PREFILL_NORM_INPUT_L1_ADDR,
    TT_MOE_RESIDUAL_L1_ADDR,
    TT_MOE_PROJECTED_L1_ADDR,
    TT_RMS_WEIGHT_L1_ADDR,
    TT_MOE_DOWN4_L1_ADDR,
    TT_ATTENTION_SINK_L1_ADDR,
    TT_ATTENTION_DOT_L1_ADDR,
    TT_ATTENTION_P_L1_ADDR,
    TT_ATTENTION_SCORE_L1_ADDR,
    TT_ATTENTION_STATS_L1_ADDR,
    TT_ATTENTION_QUERY_FACE_L1_ADDR,
    TT_ATTENTION_KEY_CHUNK_L1_ADDR,
    TT_ATTENTION_VALUE_CHUNK_L1_ADDR,
    TT_PREFILL_TOKENS_L1_ADDR,
    TT_PREFILL_ROPE_L1_ADDR,
    TT_PREFILL_STAGE_L1_ADDR,
    TT_PREFILL_MOE_INPUT_L1_ADDR,
    TT_PREFILL_DOWN_INPUT2_L1_ADDR,
    TT_PREFILL_ROUTES_L1_ADDR,
    TT_PREFILL_ORDER_L1_ADDR,
    TT_PREFILL_BIAS_STAGE_L1_ADDR,
];

const fn mapped(addr: u32) -> bool {
    let mut stage = 0;
    while stage < L1_MAP.len() {
        let list = &L1_MAP[stage];
        let mut i = 0;
        while i < list.n as usize {
            if list.r[i].addr <= addr && addr < list.r[i].addr + list.r[i].bytes {
                return true;
            }
            i += 1;
        }
        stage += 1;
    }
    false
}

// The build checks the map: within each stage no two buffers share bytes and each is aligned; no buffer lies in
// what is live at all times (the image, below the matvec input, and the control block); the control block's words
// lie in it and share no bytes; and every other address constant names a buffer.
const _: () = {
    let mut stage = 0;
    while stage < L1_MAP.len() {
        let list = &L1_MAP[stage];
        assert!(list.bad() == 0, "a stage's buffers overlap or are misaligned");
        let mut i = 0;
        while i < list.n as usize {
            let r = list.r[i];
            assert!(r.bytes == 0 || r.addr >= TT_MVMUL_B_L1_ADDR, "a stage's buffer overlaps the image");
            assert!(
                r.addr + r.bytes <= TT_L1_SENTINEL_ADDR || r.addr >= TT_LAYER_DESC_L1_ADDR,
                "a stage's buffer overlaps the control block"
            );
            i += 1;
        }
        stage += 1;
    }
    let control = Regions::of(&CONTROL);
    assert!(control.bad() == 0, "two control block words overlap (or one is misaligned)");
    let mut i = 0;
    while i < CONTROL.len() {
        assert!(
            TT_L1_SENTINEL_ADDR <= CONTROL[i].addr && CONTROL[i].addr + CONTROL[i].bytes <= TT_LAYER_DESC_L1_ADDR,
            "a control block word lies outside the block"
        );
        i += 1;
    }
    let mut i = 0;
    while i < ADDRESSES.len() {
        assert!(mapped(ADDRESSES[i]), "an L1 address constant lies in no stage's buffer");
        i += 1;
    }
    assert!(
        SHARDS == PEERS || mapped(TT_PREFILL_PASS_STAGE_L1_ADDR),
        "an L1 address constant lies in no stage's buffer"
    );
};

// The host's layer descriptor in L1 (constants.rs's TT_LAYER_REF_* and TT_LAYER_WORD_* layout): where each of a
// layer's tensors is in DRAM, and its KV cache's pieces.
/// A tensor's (coordinate, address) pair as the host wrote it.
#[repr(C)]
pub struct DramWords {
    coord: Vol<u32>,
    addr: Vol<u32>,
}

impl DramWords {
    #[inline(always)]
    pub fn get(&self) -> Dram {
        Dram { coord: self.coord.get(), addr: self.addr.get() }
    }

    /// Coordinate, then address.
    #[inline(always)]
    pub fn set(&self, value: Dram) {
        self.coord.set(value.coord);
        self.addr.set(value.addr);
    }
}

#[repr(C)]
pub struct LayerDesc {
    pub attention_norm: DramWords,
    pub post_attention_norm: DramWords,
    pub query_weight: DramWords,
    pub query_bias: DramWords,
    pub key_weight: DramWords,
    pub key_bias: DramWords,
    pub value_weight: DramWords,
    pub value_bias: DramWords,
    pub attention_output_weight: DramWords,
    pub attention_output_bias: DramWords,
    pub attention_sinks: DramWords,
    pub router_weight: DramWords,
    pub router_bias: DramWords,
    pub gate_weight: DramWords,
    pub gate_bias: DramWords,
    pub up_weight: DramWords,
    pub up_bias: DramWords,
    pub down_weight: DramWords,
    pub down_bias: DramWords,
    /// The KV cache, one piece a ref (keys; values `cache_value_offset` bytes on).
    pub cache: [DramWords; TT_KV_MAX_PIECES as usize],
    pub cache_value_offset: Vol<u32>,
    pub cache_pieces: Vol<u32>,
    reserved: [Vol<u32>; (TT_LAYER_DESC_WORDS - TT_LAYER_WORD_CACHE_PIECES - 1) as usize],
}

const _: () = {
    assert!(size_of::<LayerDesc>() == TT_LAYER_DESC_BYTES as usize);
    assert!(core::mem::offset_of!(LayerDesc, router_weight) == TT_LAYER_REF_ROUTER_WEIGHT as usize * 8);
    assert!(core::mem::offset_of!(LayerDesc, down_bias) == TT_LAYER_REF_DOWN_BIAS as usize * 8);
    assert!(core::mem::offset_of!(LayerDesc, cache) == TT_LAYER_REF_ATTENTION_CACHE as usize * 8);
    assert!(core::mem::offset_of!(LayerDesc, cache_value_offset) == TT_LAYER_WORD_CACHE_VALUE_OFFSET as usize * 4);
    assert!(core::mem::offset_of!(LayerDesc, cache_pieces) == TT_LAYER_WORD_CACHE_PIECES as usize * 4);
};

impl LayerDesc {
    /// The descriptor the host wrote at `addr`.
    pub fn at(addr: u32) -> &'static LayerDesc {
        at(addr)
    }

    /// Its L1 address, the inverse of `at` (a helper's task names its layer by it).
    pub fn addr(&self) -> u32 {
        self as *const LayerDesc as usize as u32
    }
}

pub mod task {
    //! A prefill task's words (TT_L1_PREFILL_TASK_ADDR: the shard's staging, and the helper's copy at the same address):
    //! the sequence number (sent last), the kind, the layer descriptor, then the kind's words. attention.rs posts
    //! (prefill_partner_words, prefill_partner_send) and its attention and combine tasks name their words by index
    //! (prefill_word); K and V and the expert passes' tasks are records.
    use crate::constants::*;
    use crate::hw::{Vol, at};
    use crate::layout::DramWords;
    use crate::matvec::groups::Chain;

    #[repr(C)]
    pub struct Head {
        pub sequence: Vol<u32>,
        pub kind: Vol<u32>,
        pub desc: Vol<u32>,
    }

    /// What a task asks of a helper (the kind word's low byte; an expert pass's flags above it, `PassFlags`).
    #[derive(Clone, Copy, PartialEq, Eq)]
    #[repr(u32)]
    pub enum Kind {
        /// An expert pass's inputs, gate, up and SwiGLU.
        PassInputs = 0,
        /// An expert pass's down projections.
        PassDown = 1,
        Attention = 2,
        Kv = 3,
        Combine = 4,
        /// A span split's combines.
        CombineSpans = 5,
        /// A sliding-window pass's rows.
        Sliding = 6,
    }

    impl Kind {
        pub fn of(word: u32) -> Kind {
            match word {
                2 => Kind::Attention,
                3 => Kind::Kv,
                4 => Kind::Combine,
                5 => Kind::CombineSpans,
                6 => Kind::Sliding,
                _ if word & 0xFF == 0 => Kind::PassInputs,
                _ => Kind::PassDown,
            }
        }
    }

    /// An expert pass's flags in its kind word: bit 8 its strips go along the group's strip chain, bit 9 this helper is
    /// the last tile with rows (it ends the chain, if any), bit 10 its down input set is the second.
    #[derive(Clone, Copy)]
    pub struct PassFlags {
        pub chained: bool,
        pub last: bool,
        pub second_set: bool,
    }

    impl PassFlags {
        pub fn word(self, kind: Kind) -> u32 {
            kind as u32 | (self.chained as u32) << 8 | (self.last as u32) << 9 | (self.second_set as u32) << 10
        }

        pub fn of(word: u32) -> PassFlags {
            PassFlags { chained: word >> 8 & 1 != 0, last: word >> 9 & 1 != 0, second_set: word >> 10 & 1 != 0 }
        }

        pub fn chain(self) -> Chain {
            match (self.chained, self.last) {
                (false, _) => Chain::Off,
                (true, false) => Chain::On,
                (true, true) => Chain::Last,
            }
        }
    }

    /// A batch's K and V on the shard's first helper.
    #[repr(C)]
    pub struct KvTask {
        pub head: Head,
        pub count: Vol<u32>,
        pub k_weight: DramWords,
        pub k_bias: DramWords,
        pub v_weight: DramWords,
        pub v_bias: DramWords,
        /// The first rows' outputs (later rows' a row apart).
        pub key: Vol<u32>,
        pub value: Vol<u32>,
    }

    /// A sliding-window pass's rows on a helper: the layer, the pass's first position and batch row, and the share of
    /// the shard's rows.
    #[repr(C)]
    pub struct SlidingTask {
        pub head: Head,
        pub layer: Vol<u32>,
        pub first: Vol<u32>,
        pub base: Vol<u32>,
        pub start: Vol<u32>,
        pub end: Vol<u32>,
    }

    /// An expert pass's token groups on one helper: the expert, the rows, where its slices go in the shard's chip stage,
    /// the shard's prefill staging in DRAM, and each row's row << 2 | rank.
    #[repr(C)]
    pub struct PassTask {
        pub head: Head,
        pub expert: Vol<u32>,
        pub count: Vol<u32>,
        pub stage: Vol<u32>,
        pub stage_coord: Vol<u32>,
        pub stage_src: Vol<u32>,
        pub rows: [Vol<u32>; (TT_PREFILL_TASK_WORDS - 8) as usize],
    }

    /// The word indices prefill_partner_send reads back (the last word filled).
    pub const KV_LAST: u32 = (core::mem::offset_of!(KvTask, value) / 4) as u32;
    pub const PASS_ROWS: u32 = (core::mem::offset_of!(PassTask, rows) / 4) as u32;
    pub const SLIDING_LAST: u32 = (core::mem::offset_of!(SlidingTask, end) / 4) as u32;

    const _: () = {
        assert!(size_of::<Head>() == 12 && core::mem::offset_of!(KvTask, k_bias) == 6 * 4);
        assert!(KV_LAST == 13 && KV_LAST < TT_PREFILL_TASK_WORDS);
        assert!(SLIDING_LAST < TT_PREFILL_TASK_WORDS);
        assert!(PASS_ROWS == 8 && size_of::<PassTask>() == TT_PREFILL_TASK_WORDS as usize * 4);
    };

    /// The task block in this tile's L1, as `T`.
    pub fn block<T>() -> &'static T {
        at(TT_L1_PREFILL_TASK_ADDR)
    }
}

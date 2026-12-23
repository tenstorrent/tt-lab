// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

//! What the firmware and the host share: L1 addresses (the control block the host writes, the buffers), sizes
//! and the model's shapes. This file is their source: the host includes it (src/host/main.rs), and fwcheck
//! reads it, by path.
#![allow(dead_code)] // the host's constants too

// The ARC firmware writes its throttle state here on every Tensix, at any time; the image leaves it alone.
pub const TT_L1_ARC_FW_SCRATCH_ADDR: u32 = 0x10;
pub const TT_L1_ARC_FW_SCRATCH_SIZE: u32 = 0x10;
// What BRISC's boot code stores to its tile's SOFT_RESET_0 once the TRISCs' reset PCs are set (the host writes it after
// the image): 0x40000 on silicon, NCRISC held and the TRISCs parked; under ttsim, which doesn't model the park's power
// and refuses a BRISC push to a running TRISC's thread, a firmware tile's TRISCs stay held (0x47000) and an idle
// tile's BRISC holds itself (0x40800), so the simulator doesn't run it.
pub const TT_BOOT_SOFT_RESET_ADDR: u32 = 8;
// The image's boot code ends here: a tile no shard uses gets only the bytes below, its TRISCs parked.
pub const TT_PARK_END: u32 = 0x80;
// The control block and layer descriptors, above the matvec input (TT_MVMUL_B_L1_ADDR), which the firmware image
// ends below.
pub const TT_L1_SENTINEL_ADDR: u32 = 0x12000;
pub const TT_L1_GO_ADDR: u32 = 0x12004;
pub const TT_L1_COMMAND_ADDR: u32 = 0x12008;
pub const TT_L1_TOKEN_FLAGS_ADDR: u32 = 0x1200C;
pub const TT_L1_TOKEN_INDEX_ADDR: u32 = 0x12010;
pub const TT_L1_LAYER_POSITION_ADDR: u32 = 0x12014;
pub const TT_L1_LAYER_COUNT_ADDR: u32 = 0x12018;
pub const TT_L1_PEER_INDEX_ADDR: u32 = 0x12024;
pub const TT_PCIE_STAGE_ADDR: u32 = 0xF0000;
pub const TT_PCIE_STAGE_BYTES: u32 = 49152;
pub const TT_PCIE_EXCHANGE_ADDR: u32 = TT_PCIE_STAGE_ADDR + TT_PCIE_STAGE_BYTES;

pub const TT_L1_SHARD_INDEX_ADDR: u32 = 0x12044;
pub const TT_MAX_GLOBAL_SHARDS: u32 = 32;
pub const TT_MAX_SHARDS: u32 = 8; // Chip-local peers; global shard identity is separate.
pub const TT_L1_SHARD_COORD_ADDR: u32 = 0x12050; // TT_MAX_SHARDS words
pub const TT_L1_EMBEDDING_STRIPE_ADDR: u32 = 0x12080; // TT_MAX_SHARDS coordinate/address pairs
pub const TT_L1_PROFILE_MARK_ADDR: u32 = 0x120C8;
pub const TT_L1_PROFILE_STAGE_ADDR: u32 = 0x120CC;
pub const TT_PROFILE_STAGES: u32 = 13;
pub const TT_PROFILE_EMBED: u32 = 0;
pub const TT_PROFILE_NORM: u32 = 1;
pub const TT_PROFILE_QKV: u32 = 2;
pub const TT_PROFILE_ROPE: u32 = 3;
pub const TT_PROFILE_KVCACHE: u32 = 4;
pub const TT_PROFILE_ATTENTION: u32 = 5;
pub const TT_PROFILE_PROJECT: u32 = 6;
pub const TT_PROFILE_ROUTER: u32 = 7;
pub const TT_PROFILE_EXPERT: u32 = 8;
pub const TT_PROFILE_SWIGLU: u32 = 9;
pub const TT_PROFILE_RESIDUAL: u32 = 10;
pub const TT_PROFILE_LOGITS: u32 = 11;
pub const TT_PROFILE_COMPLETION: u32 = 12;
pub const TT_L1_ATOMIC_RESULT_ADDR: u32 = 0x1214C;
pub const TT_L1_EMBEDDING_DMA_ADDR: u32 = 0x121A0; // 64-bit host address, used with multiple chips
pub const TT_L1_ROPE_COORD_ADDR: u32 = 0x121A8; // every position's RoPE tables in DRAM, TT_PREFILL_ROPE_BYTES apart
pub const TT_L1_ROPE_SRC_ADDR: u32 = 0x121AC;
// This shard's prefill staging in DRAM: each prompt token's post-attention norm output (BF16), then each one's four
// down projection slices (tt_prefill_layout's down_bytes each).
pub const TT_L1_PREFILL_STAGE_COORD_ADDR: u32 = 0x121B0;
pub const TT_L1_PREFILL_STAGE_SRC_ADDR: u32 = 0x121B4;
pub const TT_L1_ALLGATHER_ARRIVE_ADDR: u32 = 0x12160; // TT_MAX_SHARDS words, indexed by sender
// Each shard has a partner tile (shard index TT_MAX_GLOBAL_SHARDS + the shard's); each holds the other's coordinate.
// In decode at 32 shards the partner is the shard's attention helper, which attends the second half of the shard's
// quarter. On the shard: the last hand-off's sequence number and the helper's last finished one; on the helper: the
// hand-off it is given (its sequence number last). The host zeroes the words from TT_L1_HELPER_SEQUENCE_ADDR to the
// task's end before starting a tile.
pub const TT_L1_PARTNER_COORD_ADDR: u32 = 0x121B8;
pub const TT_L1_HELPER_SEQUENCE_ADDR: u32 = 0x121BC;
pub const TT_L1_HELPER_DONE_ADDR: u32 = 0x121C0;
pub const TT_L1_HELPER_TASK_ADDR: u32 = 0x121C4; // layer descriptor address, position count, sink_first, sequence number
pub const TT_HELPER_TASK_WORDS: u32 = 4;
// The helpers' threshold (shards and partners): a helper takes part of its shard's quarter only when the quarter holds
// more than this many runs of 64 positions (8 by default; tt-lab's TTLAB_HELPER_RUNS overrides it, e.g. 1 so a short
// --check exercises the helpers).
pub const TT_L1_HELPER_RUNS_ADDR: u32 = 0x121D4;
pub const TT_HELPER_RUNS_DEFAULT: u32 = 8;
// In prefill each shard has a group of helper tiles (the partner first, then more on the shard's row, shard index
// (1 + helper) * TT_MAX_GLOBAL_SHARDS + the shard's), which take token groups of each expert pass: a helper's task
// from its shard (prefill_partner_post: the sequence number, written last, then kind, layer descriptor, expert, rows,
// the shard's down input group address, the shard's staging reference and the rows (row << 2 | rank)); on the shard,
// each helper's last finished sequence number and the helpers' coordinates. The host zeroes the task and done words
// with the helper words.
pub const TT_L1_PREFILL_TASK_ADDR: u32 = 0x121D8;
pub const TT_PREFILL_TASK_WORDS: u32 = 24;
// Helper tiles a shard: 11 on one chip (eight shards: 96 tiles a chip), 10 on four (88 tiles a chip in 11 columns, so a
// chip with one column more harvested by TTLAB_EXTRA_HARVEST still holds them). The host, which runs both, takes the
// count from helpers(); the L1 words are sized for the most on every image.
pub const TT_MAX_HELPERS: u32 = 11;
pub const fn helpers(shards: u32) -> u32 {
    if shards > TT_MAX_SHARDS { 10 } else { TT_MAX_HELPERS }
}
// The firmware image's count (on the host, which has no shards32 feature, it always reads 11).
pub const TT_HELPERS: u32 = helpers(if cfg!(feature = "shards32") { TT_MAX_GLOBAL_SHARDS } else { TT_MAX_SHARDS });
// TT_MAX_HELPERS words
pub const TT_L1_PREFILL_PARTNER_DONE_ADDR: u32 = TT_L1_PREFILL_TASK_ADDR + TT_PREFILL_TASK_WORDS * 4;
pub const TT_L1_HELPER_COORD_ADDR: u32 = TT_L1_PREFILL_PARTNER_DONE_ADDR + TT_MAX_HELPERS * 4; // TT_MAX_HELPERS words
// A shard's group passes each weight strip of a pass all of its tiles compute along a chain (shard, helper 0, helper
// 1, ...): on every tile its neighbours' coordinates (0: none), then counts of the chained strips so far, each written
// by a neighbour: those that arrived here (by the tile before) and those the tile after has consumed, then (16 bytes
// on, as a NoC write's source and destination must be aligned alike) the words this tile writes them from. The host
// zeroes the counts.
pub const TT_L1_CHAIN_UP_ADDR: u32 = TT_L1_HELPER_COORD_ADDR + TT_MAX_HELPERS * 4;
pub const TT_L1_CHAIN_DOWN_ADDR: u32 = TT_L1_CHAIN_UP_ADDR + 4;
pub const TT_L1_CHAIN_ARRIVED_ADDR: u32 = TT_L1_CHAIN_DOWN_ADDR + 4;
pub const TT_L1_CHAIN_CONSUMED_ADDR: u32 = TT_L1_CHAIN_ARRIVED_ADDR + 4;
pub const TT_L1_CHAIN_ARRIVED_SRC_ADDR: u32 = TT_L1_CHAIN_ARRIVED_ADDR + 16;
pub const TT_L1_CHAIN_CONSUMED_SRC_ADDR: u32 = TT_L1_CHAIN_CONSUMED_ADDR + 16;
pub const TT_L1_ALLGATHER_TARGET_ADDR: u32 = 0x12180; // TT_MAX_SHARDS words, indexed by sender

pub const TT_COMMAND_TOKEN: u32 = 19;
// Prefill runs TT_L1_PREFILL_COUNT_ADDR prompt tokens from TT_L1_LAYER_POSITION_ADDR on, layer by layer.
pub const TT_COMMAND_PREFILL: u32 = 20;
pub const TT_L1_PREFILL_COUNT_ADDR: u32 = 0x1201C;

pub const TT_SENTINEL_TOKEN: u32 = 0x544F4B4E;

pub const TT_L1_TOKEN_OUTPUT_NORM_COORD_ADDR: u32 = 0x1202C;
pub const TT_L1_TOKEN_OUTPUT_NORM_SRC_ADDR: u32 = 0x12030;
pub const TT_L1_TOKEN_OUTPUT_WEIGHT_COORD_ADDR: u32 = 0x12034;
pub const TT_L1_TOKEN_OUTPUT_WEIGHT_SRC_ADDR: u32 = 0x12038;
pub const TT_L1_TOKEN_LOGITS_COORD_ADDR: u32 = 0x1203C;
pub const TT_L1_TOKEN_LOGITS_SRC_ADDR: u32 = 0x12040;
pub const TT_L1_TOKEN_LOGITS_MID_ADDR: u32 = 0x12158;
pub const TT_TOKEN_FLAG_LOGITS: u32 = 1;

pub const TT_LAYER_REF_ATTENTION_NORM: u32 = 0;
pub const TT_LAYER_REF_POST_ATTENTION_NORM: u32 = 1;
pub const TT_LAYER_REF_QUERY_WEIGHT: u32 = 2;
pub const TT_LAYER_REF_QUERY_BIAS: u32 = 3;
pub const TT_LAYER_REF_KEY_WEIGHT: u32 = 4;
pub const TT_LAYER_REF_KEY_BIAS: u32 = 5;
pub const TT_LAYER_REF_VALUE_WEIGHT: u32 = 6;
pub const TT_LAYER_REF_VALUE_BIAS: u32 = 7;
pub const TT_LAYER_REF_ATTENTION_OUTPUT_WEIGHT: u32 = 8;
pub const TT_LAYER_REF_ATTENTION_OUTPUT_BIAS: u32 = 9;
pub const TT_LAYER_REF_ATTENTION_SINKS: u32 = 10;
pub const TT_LAYER_REF_ROUTER_WEIGHT: u32 = 11;
pub const TT_LAYER_REF_ROUTER_BIAS: u32 = 12;
pub const TT_LAYER_REF_GATE_WEIGHT: u32 = 13;
pub const TT_LAYER_REF_GATE_BIAS: u32 = 14;
pub const TT_LAYER_REF_UP_WEIGHT: u32 = 15;
pub const TT_LAYER_REF_UP_BIAS: u32 = 16;
pub const TT_LAYER_REF_DOWN_WEIGHT: u32 = 17;
pub const TT_LAYER_REF_DOWN_BIAS: u32 = 18;
// A layer's KV cache: one ref per piece (keys, then values TT_LAYER_WORD_CACHE_VALUE_OFFSET bytes on) and how many
// pieces it has. At 32 shards a full-attention layer's cache is spread over its KV head group's channels, a piece on
// each, TT_KV_SPREAD_BLOCKS blocks of TT_ATTENTION_BLOCK_TOKENS positions at a time; otherwise it is one piece.
pub const TT_LAYER_REF_ATTENTION_CACHE: u32 = 19;
pub const TT_KV_MAX_PIECES: u32 = 4;
pub const TT_KV_SPREAD_BLOCKS: u32 = 4;
pub const TT_LAYER_WORD_CACHE_VALUE_OFFSET: u32 = (TT_LAYER_REF_ATTENTION_CACHE + TT_KV_MAX_PIECES) * 2;
pub const TT_LAYER_WORD_CACHE_PIECES: u32 = TT_LAYER_WORD_CACHE_VALUE_OFFSET + 1;

pub const TT_LAYER_DESC_L1_ADDR: u32 = 0x12300;

// Scratch buffers, ordered by address. Some ranges are reused by disjoint stages.
pub const TT_MVMUL_B_L1_ADDR: u32 = 0x10000;
pub const TT_MOE_HIDDEN_L1_ADDR: u32 = 0x18000;
pub const TT_BF16_MVMUL_OUT_L1_ADDR: u32 = 0x1E000;
pub const TT_SWIGLU_GATE_L1_ADDR: u32 = 0x20000;
pub const TT_SWIGLU_UP_L1_ADDR: u32 = TT_SWIGLU_GATE_L1_ADDR + TT_SWIGLU_EXPERT_BYTES;
pub const TT_SWIGLU_OUT_L1_ADDR: u32 = TT_SWIGLU_UP_L1_ADDR + TT_SWIGLU_EXPERT_BYTES;
pub const TT_BFP8_STAGE_L1_ADDR: u32 = TT_SWIGLU_OUT_L1_ADDR + TT_SWIGLU_OUTPUT_BYTES;
// BF16 matvecs run outside expert evaluation; their larger staging area reuses SwiGLU scratch.
pub const TT_BF16_STAGE_L1_ADDR: u32 = TT_SWIGLU_GATE_L1_ADDR;
// So does a prefill attention pass's output, copied out before the output projection's matvecs.
pub const TT_PREFILL_ATTENTION_OUT_L1_ADDR: u32 = TT_SWIGLU_GATE_L1_ADDR;
// And its running outputs between chunks, eight rows' FP32 Dst rows at a time, each followed by the rows' maxima and
// denominators; with a spread cache, one per quarter of the positions (a decode token's four too, for the exchange).
pub const TT_ATTENTION_OUTPUT_SAVE_L1_ADDR: u32 = TT_SWIGLU_GATE_L1_ADDR + 0x8000;
// Each save is a query group's head outputs, then the heads' maxima and denominators, all FP32.
pub const TT_ATTENTION_PARTIAL_BYTES: u32 = (TT_GPT_OSS_HEAD_SIZE + 2) * TT_GPT_OSS_QUERY_GROUP * 4;
// A prefill batch's full-attention pass may split each quarter's positions (the whole cache's on one chip) into spans
// over the shard's group of tiles: each tile keeps its span's saves as the quarter's, and the tile combining a token
// reads the token's other spans into saves of their own past the quarters' (attention_spans_read).
pub const TT_ATTENTION_SPANS_MAX: u32 = 8;
// A batch splits a quarter into S spans only when it holds S x S times this many runs of 64 positions
// (tt_attention_spans): the spans' combines cost more than their saved K/V reads below that.
pub const TT_ATTENTION_SPAN_RUNS: u32 = 16;
// A prefill batch's full-attention pass runs on at most this many of the shard's group of tiles: each token group reads
// its quarter's whole K and V, and past this many tiles the extra groups' reads cost more than the split of the tokens
// saves.
pub const TT_ATTENTION_PASS_TILES_MAX: u32 = 8;
pub const TT_ATTENTION_SAVE_SLOTS: u32 = (TT_KV_MAX_PIECES + 1) * TT_MVMUL_ROWS_MAX;
pub const TT_ATTENTION_ROWS_MAX: u32 = TT_MVMUL_ROWS_MAX * TT_GPT_OSS_QUERY_GROUP;
pub const TT_ATTENTION_QUERY_F32_L1_ADDR: u32 = 0x88000;
pub const TT_ATTENTION_QUERY_L1_ADDR: u32 = 0x8C000;
pub const TT_ATTENTION_KEY_F32_L1_ADDR: u32 = 0x8E000;
pub const TT_ATTENTION_KEY_L1_ADDR: u32 = 0x8E800;
pub const TT_ATTENTION_VALUE_L1_ADDR: u32 = 0x8F000;
pub const TT_ATTENTION_OUT_L1_ADDR: u32 = 0x90000;
// A prefill batch's rows' inputs to attention: their eight heads' queries and keys (FP32) where decode's unroped
// queries go, then (after a token's eight heads' output) their roped keys and values.
pub const TT_PREFILL_QUERY_L1_ADDR: u32 = TT_ATTENTION_QUERY_F32_L1_ADDR;
pub const TT_PREFILL_KEY_F32_L1_ADDR: u32 = TT_ATTENTION_QUERY_L1_ADDR;
pub const TT_PREFILL_KV_L1_ADDR: u32 = TT_ATTENTION_OUT_L1_ADDR + 0x400;
pub const TT_PREFILL_VALUE_L1_ADDR: u32 = TT_ATTENTION_OUT_L1_ADDR + 0xC00;
pub const TT_ROPE_TABLE_ENTRIES: u32 = TT_GPT_OSS_HEAD_SIZE;
pub const TT_ROPE_COS_L1_ADDR: u32 = 0x93000;
pub const TT_ROPE_SIN_L1_ADDR: u32 = TT_ROPE_COS_L1_ADDR + TT_ROPE_TABLE_ENTRIES * size_of::<f32>() as u32;
// Norm partials and scalars (two sets, which prefill alternates), clear of the scratch from TT_MOE_DOWN4_L1_ADDR on.
pub const TT_RMS_PARTIAL_L1_ADDR: u32 = 0x93200;
pub const TT_RMS_SCALAR_L1_ADDR: u32 = 0x93300;
// Prefill's norm inputs: two sets of four rows' residual-length FP32 vectors 12 KB apart, each followed by a copy of
// the norm weights (clear of the norm scalars above; through TT_RMS_WEIGHT_L1_ADDR's and on).
pub const TT_PREFILL_NORM_INPUT_L1_ADDR: u32 = 0x94000;
pub const TT_MOE_RESIDUAL_L1_ADDR: u32 = 0xA3000;
pub const TT_MOE_PROJECTED_L1_ADDR: u32 = 0xA6000;
pub const TT_RMS_WEIGHT_L1_ADDR: u32 = 0xAC000;
pub const TT_MOE_DOWN4_L1_ADDR: u32 = 0xB5000;
pub const TT_ATTENTION_SINK_L1_ADDR: u32 = 0xCD000;
pub const TT_ATTENTION_DOT_L1_ADDR: u32 = 0xCE000;
pub const TT_ATTENTION_P_L1_ADDR: u32 = 0xCF000;
pub const TT_ATTENTION_SCORE_L1_ADDR: u32 = 0xD0000;
pub const TT_ATTENTION_STATS_L1_ADDR: u32 = 0xD2000;
pub const TT_ATTENTION_QUERY_FACE_L1_ADDR: u32 = 0xD9000;
// One query face set: eight rows of 64 BF16 dimensions.
pub const TT_ATTENTION_QUERY_FACE_BYTES: u32 = TT_GPT_OSS_QUERY_GROUP * TT_GPT_OSS_HEAD_SIZE * 2;

pub const TT_MVMUL_TILE_DIM: u32 = 16;
pub const TT_MVMUL_ROWS_MAX: u32 = 16;
// A token group's BF16 input row: 16 values for each of eight tokens.
pub const TT_MVMUL_GROUP_ROW_BYTES: u32 = 8 * TT_MVMUL_TILE_DIM * 2;
pub const TT_MVMUL_BF16_A_TILE_BYTES: u32 = 512;
pub const TT_MVMUL_B_STRIDE_BYTES: u32 = TT_MVMUL_TILE_DIM * size_of::<u16>() as u32;
pub const TT_NOC_MAX_BULK_BYTES: u32 = 16384;
pub const TT_SWIGLU_TILE_BYTES: u32 = 512;
pub const TT_ATTENTION_SCORE_STRIDE_BYTES: u32 = 32;
pub const TT_ATTENTION_SCORE_CHUNK_TOKENS: u32 = 256;
pub const TT_ATTENTION_CACHE_ROW_BYTES: u32 = TT_GPT_OSS_HEAD_SIZE * size_of::<u16>() as u32;
// The key cache, per KV head, is blocks of 16 positions: four 16 x 16 BF16 faces, one per 16 dimensions.
pub const TT_ATTENTION_BLOCK_TOKENS: u32 = 16;
pub const TT_ATTENTION_KEY_FACE_BYTES: u32 = TT_ATTENTION_BLOCK_TOKENS * TT_MVMUL_TILE_DIM * size_of::<u16>() as u32;
pub const TT_ATTENTION_KEY_BLOCK_BYTES: u32 = TT_ATTENTION_BLOCK_TOKENS * TT_ATTENTION_CACHE_ROW_BYTES;
pub const TT_ATTENTION_KEY_CHUNK_L1_ADDR: u32 = 0xE0000;
pub const TT_ATTENTION_VALUE_CHUNK_L1_ADDR: u32 = 0xE8000;
// A prefill command's tokens and an attention batch's RoPE tables (cosines then sines, as at TT_ROPE_COS_L1_ADDR).
// Each token's owned residual slice waits in DRAM between layers (the prefill staging), a batch's in L1.
pub const TT_L1_BYTES: u32 = 0x180000;
pub const TT_PREFILL_MAX_TOKENS: u32 = 2048;
pub const TT_PREFILL_TOKENS_L1_ADDR: u32 = 0x100000;
pub const TT_PREFILL_ROPE_BYTES: u32 = 2 * TT_ROPE_TABLE_ENTRIES * size_of::<f32>() as u32;
pub const TT_PREFILL_ROPE_L1_ADDR: u32 = TT_PREFILL_TOKENS_L1_ADDR + TT_PREFILL_MAX_TOKENS * size_of::<u32>() as u32;
// A batch of prefill tokens' buffers (tt_prefill_layout) from here.
pub const TT_PREFILL_STAGE_L1_ADDR: u32 = TT_PREFILL_ROPE_L1_ADDR + TT_MVMUL_ROWS_MAX * TT_PREFILL_ROPE_BYTES;
pub const TT_PREFILL_VECTOR_BYTES: u32 = TT_GPT_OSS_QUERY_WIDTH * 2;
// Prefill's MoE half, over the reduction's down outputs, the attention scratch and its key and value chunks (all idle
// from the command's last attention half to its reduction): a router batch's post-attention norm outputs (BF16; an
// attention batch's norm outputs too, the down outputs being idle outside the reduction), later an expert pass's inputs
// read back from DRAM. At the top of L1, the MoE half's: a count per expert, the command's routed rows in expert order
// and each row's four experts and their scales.
pub const TT_PREFILL_MOE_INPUT_L1_ADDR: u32 = TT_MOE_DOWN4_L1_ADDR;
// An expert pass's second set of down projection input groups (passes alternate between it and the layout's), over the
// attention and norm scratch from TT_ATTENTION_QUERY_F32_L1_ADDR, idle during the passes.
pub const TT_PREFILL_DOWN_INPUT2_L1_ADDR: u32 = TT_ATTENTION_QUERY_F32_L1_ADDR;
// With helper tiles (32 shards), a pass of up to TT_PREFILL_PASS_GROUPS_MAX token groups (8 rows a group tile): each
// down input set holds its tile's own groups, then (on a shard) the chip's columns of every group of the pass (its
// chip stage, TT_PREFILL_CHIP_GROUP_BYTES a group), which the exchange sends; the pass exchanges arrive in their own
// PCIe stage, over attention scratch idle in the MoE half, past the router batch's inputs.
pub const TT_PREFILL_PASS_GROUPS_MAX: u32 = 11;
pub const TT_PREFILL_CHIP_GROUP_BYTES: u32 =
    (TT_DIM_ROW_BLOCKS * TT_MAX_SHARDS + TT_MAX_GLOBAL_SHARDS - 1) / TT_MAX_GLOBAL_SHARDS * TT_MVMUL_GROUP_ROW_BYTES;
pub const TT_PREFILL_PASS_STAGE_L1_ADDR: u32 = 0xCC000;
pub const TT_PREFILL_ROUTE_BYTES: u32 = 32;
pub const TT_PREFILL_ROUTES_L1_ADDR: u32 = TT_L1_BYTES - TT_PREFILL_MAX_TOKENS * TT_PREFILL_ROUTE_BYTES;
pub const TT_PREFILL_ORDER_L1_ADDR: u32 = TT_PREFILL_ROUTES_L1_ADDR - TT_PREFILL_MAX_TOKENS * 4 * 4;
// An expert pass matvec's bias blocks, read once from the tile holding the bias tensor (each output's then from here).
pub const TT_PREFILL_BIAS_STAGE_BYTES: u32 = 1024;
pub const TT_PREFILL_BIAS_STAGE_L1_ADDR: u32 = TT_PREFILL_ORDER_L1_ADDR - TT_PREFILL_BIAS_STAGE_BYTES;
pub const TT_PREFILL_GROUP_BYTES: u32 = TT_GPT_OSS_QUERY_WIDTH * TT_MVMUL_GROUP_ROW_BYTES / TT_MVMUL_TILE_DIM;
pub const TT_PREFILL_DIM_GROUP_BYTES: u32 = TT_GPT_OSS_DIM * TT_MVMUL_GROUP_ROW_BYTES / TT_MVMUL_TILE_DIM;
pub const TT_RMS_PARTIALS: u32 = 64;
pub const TT_MOE_BLOCK_ELEMENTS: u32 = 64;
pub const TT_MOE_BLOCKS: u32 = TT_GPT_OSS_DIM / TT_MOE_BLOCK_ELEMENTS;
pub const TT_MOE_DOWN4_EXPERT_BYTES: u32 = TT_MOE_BLOCKS * TT_SWIGLU_TILE_BYTES;

pub const TT_GPT_OSS_20B_LAYERS: u32 = 24;
pub const TT_GPT_OSS_20B_EXPERTS: u32 = 32;
pub const TT_GPT_OSS_120B_LAYERS: u32 = 36;
pub const TT_GPT_OSS_120B_EXPERTS: u32 = 128;
pub const TT_GPT_OSS_MAX_LAYERS: u32 = TT_GPT_OSS_120B_LAYERS;
pub const TT_GPT_OSS_MAX_EXPERTS: u32 = TT_GPT_OSS_120B_EXPERTS;
pub const TT_GPT_OSS_VOCAB: u32 = 201088;
pub const TT_GPT_OSS_DIM: u32 = 2880;
pub const TT_GPT_OSS_QUERY_HEADS: u32 = 64;
pub const TT_GPT_OSS_KV_HEADS: u32 = 8;
pub const TT_GPT_OSS_HEAD_SIZE: u32 = 64;
pub const TT_GPT_OSS_QUERY_GROUP: u32 = TT_GPT_OSS_QUERY_HEADS / TT_GPT_OSS_KV_HEADS;
// Even layers attend to the newest 128 positions; their KV cache is a ring of that many rows.
pub const TT_GPT_OSS_SLIDING_WINDOW: u32 = 128;
pub const TT_GPT_OSS_QUERY_WIDTH: u32 = TT_GPT_OSS_QUERY_HEADS * TT_GPT_OSS_HEAD_SIZE;
pub const TT_GPT_OSS_KV_WIDTH: u32 = TT_GPT_OSS_KV_HEADS * TT_GPT_OSS_HEAD_SIZE;
pub const TT_QUERY_ROW_BLOCKS: u32 = TT_GPT_OSS_QUERY_WIDTH / TT_MVMUL_TILE_DIM;
pub const TT_KV_ROW_BLOCKS: u32 = TT_GPT_OSS_KV_WIDTH / TT_MVMUL_TILE_DIM;
pub const TT_DIM_ROW_BLOCKS: u32 = TT_GPT_OSS_DIM / TT_MVMUL_TILE_DIM;
pub const TT_LOGITS_ROW_BLOCKS: u32 = TT_GPT_OSS_VOCAB / TT_MVMUL_TILE_DIM;
pub const TT_SWIGLU_EXPERT_BYTES: u32 = TT_DIM_ROW_BLOCKS * TT_SWIGLU_TILE_BYTES;
pub const TT_SWIGLU_OUTPUT_BYTES: u32 = TT_MOE_BLOCKS * 128;
pub const TT_MVMUL_BFP8_TILE_EXP_BYTES: u32 = 16;
pub const TT_MVMUL_BFP8_TILE_DATUM_BYTES: u32 = TT_MVMUL_TILE_DIM * TT_MVMUL_TILE_DIM;
pub const TT_BFP8_STRIP_EXP_BYTES: u32 = TT_DIM_ROW_BLOCKS * TT_MVMUL_BFP8_TILE_EXP_BYTES;
pub const TT_BFP8_STRIP_DATUM_BYTES: u32 = TT_DIM_ROW_BLOCKS * TT_MVMUL_BFP8_TILE_DATUM_BYTES;
pub const TT_BFP8_STRIP_BYTES: u32 = TT_BFP8_STRIP_EXP_BYTES + TT_BFP8_STRIP_DATUM_BYTES;
pub const TT_LAYER_DESC_WORDS: u32 = 48;
pub const TT_LAYER_DESC_BYTES: u32 = TT_LAYER_DESC_WORDS * 4;

// What the constants must satisfy (each buffer ends before the next, the model's dimensions divide as the shards
// need; layout.rs checks the control block's words): a violation fails the build.
const _: () = {
    assert!(TT_LAYER_WORD_CACHE_PIECES < TT_LAYER_DESC_WORDS);
    assert!(TT_GPT_OSS_120B_EXPERTS % (TT_MAX_SHARDS * TT_MVMUL_TILE_DIM) == 0);
    assert!(TT_QUERY_ROW_BLOCKS % TT_MAX_GLOBAL_SHARDS == 0);
    assert!(TT_KV_ROW_BLOCKS % TT_MAX_GLOBAL_SHARDS == 0);
    assert!(TT_GPT_OSS_VOCAB % TT_MAX_GLOBAL_SHARDS == 0);
    assert!(TT_DIM_ROW_BLOCKS % 4 == 0, "residual must contain whole SFPU groups");
    assert!((TT_GPT_OSS_DIM % TT_MAX_SHARDS) == 0, "max sharding must evenly divide the model dimension");
    assert!((TT_QUERY_ROW_BLOCKS % TT_MAX_SHARDS) == 0, "max sharding must evenly divide query row blocks");
    assert!((TT_KV_ROW_BLOCKS % TT_MAX_SHARDS) == 0, "max sharding must evenly divide KV row blocks");
    assert!((TT_GPT_OSS_VOCAB % TT_MVMUL_TILE_DIM) == 0, "vocab must evenly divide into matvec row blocks");
    assert!((TT_LOGITS_ROW_BLOCKS % TT_MAX_SHARDS) == 0, "max sharding must evenly divide logits row blocks");
    assert!((TT_GPT_OSS_VOCAB % TT_MAX_SHARDS) == 0, "max sharding must evenly divide embedding rows");
    assert!(TT_L1_HELPER_DONE_ADDR == TT_L1_HELPER_SEQUENCE_ADDR + 4);
    assert!(TT_L1_HELPER_TASK_ADDR == TT_L1_HELPER_DONE_ADDR + 4);
    assert!(TT_RMS_PARTIAL_L1_ADDR + TT_RMS_PARTIALS * size_of::<f32>() as u32 <= TT_RMS_SCALAR_L1_ADDR);
    assert!(TT_ROPE_SIN_L1_ADDR + TT_ROPE_TABLE_ENTRIES * size_of::<f32>() as u32 <= TT_RMS_PARTIAL_L1_ADDR);
    assert!(
        TT_ATTENTION_DOT_L1_ADDR + TT_GPT_OSS_QUERY_GROUP * TT_ATTENTION_BLOCK_TOKENS * size_of::<f32>() as u32
            <= TT_ATTENTION_P_L1_ADDR
    );
    assert!(
        TT_ATTENTION_P_L1_ADDR + TT_ATTENTION_SCORE_CHUNK_TOKENS * TT_GPT_OSS_QUERY_GROUP * size_of::<u16>() as u32
            <= TT_ATTENTION_SCORE_L1_ADDR
    );
    assert!(
        TT_ATTENTION_SCORE_L1_ADDR + TT_ATTENTION_SCORE_CHUNK_TOKENS * TT_GPT_OSS_QUERY_GROUP * size_of::<f32>() as u32
            <= TT_ATTENTION_STATS_L1_ADDR
    );
    assert!(
        TT_ATTENTION_STATS_L1_ADDR + TT_ATTENTION_ROWS_MAX * TT_ATTENTION_BLOCK_TOKENS * size_of::<f32>() as u32
            <= TT_ATTENTION_QUERY_FACE_L1_ADDR
    );
    assert!(
        TT_ATTENTION_QUERY_FACE_L1_ADDR + TT_GPT_OSS_KV_HEADS * TT_ATTENTION_QUERY_FACE_BYTES
            <= TT_ATTENTION_KEY_CHUNK_L1_ADDR
    );
    assert!(
        TT_LAYER_DESC_L1_ADDR + TT_GPT_OSS_MAX_LAYERS * TT_LAYER_DESC_BYTES <= TT_MOE_HIDDEN_L1_ADDR,
        "layer descriptors overlap gathered SwiGLU outputs"
    );
    assert!(TT_ROPE_SIN_L1_ADDR == TT_ROPE_COS_L1_ADDR + TT_PREFILL_ROPE_BYTES / 2);
    assert!(TT_PREFILL_ROPE_L1_ADDR % 64 == 0);
    assert!(TT_PREFILL_STAGE_L1_ADDR % 64 == 0);
    assert!(TT_GPT_OSS_QUERY_WIDTH >= TT_GPT_OSS_DIM);
    assert!(TT_PREFILL_QUERY_L1_ADDR + TT_MVMUL_ROWS_MAX * TT_ATTENTION_QUERY_FACE_BYTES <= TT_PREFILL_KEY_F32_L1_ADDR);
    assert!(
        TT_PREFILL_KEY_F32_L1_ADDR + TT_MVMUL_ROWS_MAX * TT_GPT_OSS_HEAD_SIZE * size_of::<f32>() as u32
            <= TT_ATTENTION_KEY_F32_L1_ADDR
    );
    assert!(TT_PREFILL_KV_L1_ADDR + TT_MVMUL_ROWS_MAX * TT_ATTENTION_CACHE_ROW_BYTES <= TT_PREFILL_VALUE_L1_ADDR);
    // The value pieces: a row 64 bytes a piece (two at most), from piece 0's.
    assert!(TT_PREFILL_VALUE_L1_ADDR % 64 == 0);
    assert!(TT_PREFILL_VALUE_L1_ADDR + TT_MVMUL_ROWS_MAX * 2 * TT_ATTENTION_CACHE_ROW_BYTES <= TT_ROPE_COS_L1_ADDR);
    assert!(
        TT_ATTENTION_VALUE_CHUNK_L1_ADDR + TT_ATTENTION_SCORE_CHUNK_TOKENS * TT_ATTENTION_CACHE_ROW_BYTES
            <= TT_PCIE_STAGE_ADDR,
        "attention scratch overlaps PCIe staging"
    );
    assert!(TT_PREFILL_MOE_INPUT_L1_ADDR > TT_RMS_SCALAR_L1_ADDR);
    assert!(TT_PREFILL_MOE_INPUT_L1_ADDR % 64 == 0);
    assert!(TT_PREFILL_PASS_STAGE_L1_ADDR >= TT_PREFILL_MOE_INPUT_L1_ADDR + TT_MVMUL_ROWS_MAX * TT_GPT_OSS_DIM * 2);
    assert!(
        TT_PREFILL_PASS_STAGE_L1_ADDR + TT_PREFILL_PASS_GROUPS_MAX * TT_PREFILL_CHIP_GROUP_BYTES <= TT_PCIE_STAGE_ADDR
    );
};

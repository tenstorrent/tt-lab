// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stddef.h>
#include <stdint.h>

// The ARC firmware writes its throttle state here on every Tensix, at any time; the image leaves it alone.
#define TT_L1_ARC_FW_SCRATCH_ADDR 0x10u
#define TT_L1_ARC_FW_SCRATCH_SIZE 0x10u
// The control block and layer descriptors, above the matvec input (TT_MVMUL_B_L1_ADDR), which the firmware image
// ends below.
#define TT_L1_SENTINEL_ADDR 0xE000u
#define TT_L1_GO_ADDR 0xE004u
#define TT_L1_COMMAND_ADDR 0xE008u
#define TT_L1_TOKEN_FLAGS_ADDR 0xE00Cu
#define TT_L1_TOKEN_INDEX_ADDR 0xE010u
#define TT_L1_LAYER_POSITION_ADDR 0xE014u
#define TT_L1_LAYER_COUNT_ADDR 0xE018u
#define TT_L1_PEER_INDEX_ADDR 0xE024u
#define TT_PCIE_STAGE_ADDR 0xF0000u
#define TT_PCIE_STAGE_BYTES 49152u
#define TT_PCIE_EXCHANGE_ADDR (TT_PCIE_STAGE_ADDR + TT_PCIE_STAGE_BYTES)

// Courier p sends to chip c+p+1 and receives from c-p-1, modulo chip count.
// Incoming payload is separate from live compute buffers until locally rebroadcast.
struct TtPcieExchange {
    uint32_t send_lo, send_hi;
    uint32_t source_lo, source_hi;
    uint32_t coord, sequence;
    uint32_t tag, reserved; // tag: this tile's current exchange (brisc.cpp, exchange_send)
    uint32_t in_offset, in_bytes, in_sequence, ready;
    uint32_t out_offset, out_bytes, out_sequence, out_ready;
};
static_assert(sizeof(TtPcieExchange) == 64u);
static_assert(offsetof(TtPcieExchange, out_offset) - offsetof(TtPcieExchange, in_offset) == 16u);
static_assert(offsetof(TtPcieExchange, out_sequence) - offsetof(TtPcieExchange, in_sequence) == 16u);
static_assert(offsetof(TtPcieExchange, out_ready) - offsetof(TtPcieExchange, ready) == 16u);
static_assert(TT_PCIE_EXCHANGE_ADDR + sizeof(TtPcieExchange) <= 1024u * 1024u);
#define TT_L1_SHARD_INDEX_ADDR 0xE044u
#define TT_L1_WAYPOINT_ADDR 0xE048u
#define TT_MAX_GLOBAL_SHARDS 32u
#define TT_MAX_SHARDS 8u                    // Chip-local peers; global shard identity is separate.
#define TT_L1_SHARD_COORD_ADDR 0xE050u      // TT_MAX_SHARDS words
#define TT_L1_EMBEDDING_STRIPE_ADDR 0xE080u // TT_MAX_SHARDS coordinate/address pairs
#define TT_L1_PROFILE_MARK_ADDR 0xE0C8u
#define TT_L1_PROFILE_STAGE_ADDR 0xE0CCu
#define TT_PROFILE_STAGES 13u
#define TT_PROFILE_EMBED 0u
#define TT_PROFILE_NORM 1u
#define TT_PROFILE_QKV 2u
#define TT_PROFILE_ROPE 3u
#define TT_PROFILE_KVCACHE 4u
#define TT_PROFILE_ATTENTION 5u
#define TT_PROFILE_PROJECT 6u
#define TT_PROFILE_ROUTER 7u
#define TT_PROFILE_EXPERT 8u
#define TT_PROFILE_SWIGLU 9u
#define TT_PROFILE_RESIDUAL 10u
#define TT_PROFILE_LOGITS 11u
#define TT_PROFILE_COMPLETION 12u
#define TT_L1_ATOMIC_RESULT_ADDR 0xE14Cu
#define TT_L1_EMBEDDING_DMA_ADDR 0xE1A0u // 64-bit host address, used with multiple chips
#define TT_L1_ROPE_COORD_ADDR 0xE1A8u    // every position's RoPE tables in DRAM, TT_PREFILL_ROPE_BYTES apart
#define TT_L1_ROPE_SRC_ADDR 0xE1ACu
// This shard's prefill staging in DRAM: each prompt token's post-attention norm output (BF16), then each one's four
// down projection slices (tt_prefill_layout's down_bytes each).
#define TT_L1_PREFILL_STAGE_COORD_ADDR 0xE1B0u
#define TT_L1_PREFILL_STAGE_SRC_ADDR 0xE1B4u
#define TT_L1_ALLGATHER_ARRIVE_ADDR 0xE160u // TT_MAX_SHARDS words, indexed by sender
// At 32 shards each shard has a partner tile (shard index TT_MAX_GLOBAL_SHARDS + the shard's); each holds the other's
// coordinate. In decode the partner is the shard's attention helper, which attends the second half of the shard's
// quarter. On the shard: the last hand-off's sequence number and the helper's last finished one; on the helper: the
// hand-off it is given (its sequence number last). The host zeroes the words from TT_L1_HELPER_SEQUENCE_ADDR to the
// task's end before starting a tile.
#define TT_L1_PARTNER_COORD_ADDR 0xE1B8u
#define TT_L1_HELPER_SEQUENCE_ADDR 0xE1BCu
#define TT_L1_HELPER_DONE_ADDR 0xE1C0u
#define TT_L1_HELPER_TASK_ADDR 0xE1C4u // layer descriptor address, position count, sink_first, sequence number
#define TT_HELPER_TASK_WORDS 4u
// The helpers' threshold (shards and partners): a helper takes part of its shard's quarter only when the quarter holds
// more than this many runs of 64 positions (8 by default; tt-lab's TTLAB_HELPER_RUNS overrides it, e.g. 1 so a short
// --check exercises the helpers).
#define TT_L1_HELPER_RUNS_ADDR 0xE1D4u
#define TT_HELPER_RUNS_DEFAULT 8u
// In prefill each shard has a group of helper tiles (the partner first, then more on the shard's row, shard index
// (1 + helper) * TT_MAX_GLOBAL_SHARDS + the shard's), which take token groups of each expert pass: a helper's task
// from its shard (prefill_partner_post: the sequence number, written last, then kind, layer descriptor, expert, rows,
// the shard's down input group address, the shard's staging reference and the rows (row << 2 | rank)); on the shard,
// each helper's last finished sequence number, the helper count and the helpers' coordinates. The host zeroes the task
// and done words with the helper words.
#define TT_L1_PREFILL_TASK_ADDR 0xE1D8u
#define TT_PREFILL_TASK_WORDS 24u
#define TT_MAX_HELPERS 15u
#define TT_L1_PREFILL_PARTNER_DONE_ADDR (TT_L1_PREFILL_TASK_ADDR + TT_PREFILL_TASK_WORDS * 4u) // TT_MAX_HELPERS words
#define TT_L1_HELPER_COUNT_ADDR (TT_L1_PREFILL_PARTNER_DONE_ADDR + TT_MAX_HELPERS * 4u)
#define TT_L1_HELPER_COORD_ADDR (TT_L1_HELPER_COUNT_ADDR + 4u) // TT_MAX_HELPERS words
// A shard's group passes each weight strip of a pass all of its tiles compute along a chain (shard, helper 0, helper
// 1, ...): on every tile its neighbours' coordinates (0: none), then counts of the chained strips so far, each written
// by a neighbour: those that arrived here (by the tile before) and those the tile after has consumed, then (16 bytes
// on, as a NoC write's source and destination must be aligned alike) the words this tile writes them from. The host
// zeroes the counts.
#define TT_L1_CHAIN_UP_ADDR (TT_L1_HELPER_COORD_ADDR + TT_MAX_HELPERS * 4u)
#define TT_L1_CHAIN_DOWN_ADDR (TT_L1_CHAIN_UP_ADDR + 4u)
#define TT_L1_CHAIN_ARRIVED_ADDR (TT_L1_CHAIN_DOWN_ADDR + 4u)
#define TT_L1_CHAIN_CONSUMED_ADDR (TT_L1_CHAIN_ARRIVED_ADDR + 4u)
#define TT_L1_CHAIN_ARRIVED_SRC_ADDR (TT_L1_CHAIN_ARRIVED_ADDR + 16u)
#define TT_L1_CHAIN_CONSUMED_SRC_ADDR (TT_L1_CHAIN_CONSUMED_ADDR + 16u)
#define TT_L1_ALLGATHER_TARGET_ADDR 0xE180u // TT_MAX_SHARDS words, indexed by sender

#define TT_COMMAND_TOKEN 19u
// Prefill runs TT_L1_PREFILL_COUNT_ADDR prompt tokens from TT_L1_LAYER_POSITION_ADDR on, layer by layer.
#define TT_COMMAND_PREFILL 20u
#define TT_L1_PREFILL_COUNT_ADDR 0xE01Cu

#define TT_SENTINEL_TOKEN 0x544F4B4Eu

#define TT_L1_TOKEN_OUTPUT_NORM_COORD_ADDR 0xE02Cu
#define TT_L1_TOKEN_OUTPUT_NORM_SRC_ADDR 0xE030u
#define TT_L1_TOKEN_OUTPUT_WEIGHT_COORD_ADDR 0xE034u
#define TT_L1_TOKEN_OUTPUT_WEIGHT_SRC_ADDR 0xE038u
#define TT_L1_TOKEN_LOGITS_COORD_ADDR 0xE03Cu
#define TT_L1_TOKEN_LOGITS_SRC_ADDR 0xE040u
#define TT_L1_TOKEN_LOGITS_MID_ADDR 0xE158u
#define TT_TOKEN_FLAG_LOGITS 1u
#define TT_TOKEN_FLAG_PROFILE 2u

#define TT_LAYER_REF_ATTENTION_NORM 0u
#define TT_LAYER_REF_POST_ATTENTION_NORM 1u
#define TT_LAYER_REF_QUERY_WEIGHT 2u
#define TT_LAYER_REF_QUERY_BIAS 3u
#define TT_LAYER_REF_KEY_WEIGHT 4u
#define TT_LAYER_REF_KEY_BIAS 5u
#define TT_LAYER_REF_VALUE_WEIGHT 6u
#define TT_LAYER_REF_VALUE_BIAS 7u
#define TT_LAYER_REF_ATTENTION_OUTPUT_WEIGHT 8u
#define TT_LAYER_REF_ATTENTION_OUTPUT_BIAS 9u
#define TT_LAYER_REF_ATTENTION_SINKS 10u
#define TT_LAYER_REF_ROUTER_WEIGHT 11u
#define TT_LAYER_REF_ROUTER_BIAS 12u
#define TT_LAYER_REF_GATE_WEIGHT 13u
#define TT_LAYER_REF_GATE_BIAS 14u
#define TT_LAYER_REF_UP_WEIGHT 15u
#define TT_LAYER_REF_UP_BIAS 16u
#define TT_LAYER_REF_DOWN_WEIGHT 17u
#define TT_LAYER_REF_DOWN_BIAS 18u
// A layer's KV cache: one ref per piece (keys, then values TT_LAYER_WORD_CACHE_VALUE_OFFSET bytes on) and how many
// pieces it has. At 32 shards a full-attention layer's cache is spread over its KV head group's channels, a piece on
// each, TT_KV_SPREAD_BLOCKS blocks of TT_ATTENTION_BLOCK_TOKENS positions at a time; otherwise it is one piece.
#define TT_LAYER_REF_ATTENTION_CACHE 19u
#define TT_KV_MAX_PIECES 4u
#define TT_KV_SPREAD_BLOCKS 4u
#define TT_LAYER_WORD_CACHE_VALUE_OFFSET ((TT_LAYER_REF_ATTENTION_CACHE + TT_KV_MAX_PIECES) * 2u)
#define TT_LAYER_WORD_CACHE_PIECES (TT_LAYER_WORD_CACHE_VALUE_OFFSET + 1u)

#define TT_LAYER_DESC_L1_ADDR 0xE300u

// Scratch buffers, ordered by address. Some ranges are reused by disjoint stages.
#define TT_MVMUL_B_L1_ADDR 0xC000u
#define TT_MOE_HIDDEN_L1_ADDR 0x18000u
#define TT_BF16_MVMUL_OUT_L1_ADDR 0x1E000u
#define TT_SWIGLU_GATE_L1_ADDR 0x20000u
#define TT_SWIGLU_UP_L1_ADDR (TT_SWIGLU_GATE_L1_ADDR + TT_SWIGLU_EXPERT_BYTES)
#define TT_SWIGLU_OUT_L1_ADDR (TT_SWIGLU_UP_L1_ADDR + TT_SWIGLU_EXPERT_BYTES)
#define TT_BFP8_STAGE_L1_ADDR (TT_SWIGLU_OUT_L1_ADDR + TT_SWIGLU_OUTPUT_BYTES)
// BF16 matvecs run outside expert evaluation; their larger staging area reuses SwiGLU scratch.
#define TT_BF16_STAGE_L1_ADDR TT_SWIGLU_GATE_L1_ADDR
// So does a prefill attention pass's output, copied out before the output projection's matvecs.
#define TT_PREFILL_ATTENTION_OUT_L1_ADDR TT_SWIGLU_GATE_L1_ADDR
// And its running outputs between chunks, eight rows' FP32 Dst rows at a time, each followed by the rows' maxima and
// denominators; with a spread cache, one per quarter of the positions (a decode token's four too, for the exchange).
#define TT_ATTENTION_OUTPUT_SAVE_L1_ADDR (TT_SWIGLU_GATE_L1_ADDR + 0x8000u)
#define TT_ATTENTION_PARTIAL_BYTES 2112u
#define TT_ATTENTION_ROWS_MAX (TT_MVMUL_ROWS_MAX * TT_GPT_OSS_QUERY_GROUP)
#define TT_ATTENTION_QUERY_F32_L1_ADDR 0x88000u
#define TT_ATTENTION_QUERY_L1_ADDR 0x8C000u
#define TT_ATTENTION_KEY_F32_L1_ADDR 0x8E000u
#define TT_ATTENTION_KEY_L1_ADDR 0x8E800u
#define TT_ATTENTION_VALUE_L1_ADDR 0x8F000u
#define TT_ATTENTION_OUT_L1_ADDR 0x90000u
// A prefill batch's rows' inputs to attention: their eight heads' queries and keys (FP32) where decode's unroped
// queries go, then (after a token's eight heads' output) their roped keys and values.
#define TT_PREFILL_QUERY_L1_ADDR TT_ATTENTION_QUERY_F32_L1_ADDR
#define TT_PREFILL_KEY_F32_L1_ADDR TT_ATTENTION_QUERY_L1_ADDR
#define TT_PREFILL_KV_L1_ADDR (TT_ATTENTION_OUT_L1_ADDR + 0x400u)
#define TT_ROPE_TABLE_ENTRIES TT_GPT_OSS_HEAD_SIZE
#define TT_ROPE_COS_L1_ADDR 0x93000u
#define TT_ROPE_SIN_L1_ADDR (TT_ROPE_COS_L1_ADDR + TT_ROPE_TABLE_ENTRIES * sizeof(float))
// Norm partials and scalars (two sets, which prefill alternates), clear of the scratch from TT_MOE_DOWN4_L1_ADDR on.
#define TT_RMS_PARTIAL_L1_ADDR 0x93200u
#define TT_RMS_SCALAR_L1_ADDR 0x93300u
// Prefill's norm inputs: two sets of four rows' residual-length FP32 vectors 12 KB apart, each followed by a copy of
// the norm weights (clear of the norm scalars above; through TT_RMS_WEIGHT_L1_ADDR's and on).
#define TT_PREFILL_NORM_INPUT_L1_ADDR 0x94000u
#define TT_MOE_OUT_L1_ADDR 0xA0000u
#define TT_MOE_RESIDUAL_L1_ADDR 0xA3000u
#define TT_MOE_PROJECTED_L1_ADDR 0xA6000u
#define TT_RMS_WEIGHT_L1_ADDR 0xAC000u
#define TT_MOE_DOWN4_L1_ADDR 0xB5000u
#define TT_ATTENTION_SINK_L1_ADDR 0xCD000u
#define TT_ATTENTION_DOT_L1_ADDR 0xCE000u
#define TT_ATTENTION_P_L1_ADDR 0xCF000u
#define TT_ATTENTION_SCORE_L1_ADDR 0xD0000u
#define TT_ATTENTION_STATS_L1_ADDR 0xD2000u
#define TT_ATTENTION_QUERY_FACE_L1_ADDR 0xD9000u
// One query face set: eight rows of 64 BF16 dimensions.
#define TT_ATTENTION_QUERY_FACE_BYTES (TT_GPT_OSS_QUERY_GROUP * TT_GPT_OSS_HEAD_SIZE * 2u)

#define TT_MVMUL_TILE_DIM 16u
#define TT_MVMUL_ROWS_MAX 16u
// A token group's BF16 input row: 16 values for each of eight tokens.
#define TT_MVMUL_GROUP_ROW_BYTES (8u * TT_MVMUL_TILE_DIM * 2u)
#define TT_MVMUL_BF16_A_TILE_BYTES 512u
#define TT_MVMUL_B_STRIDE_BYTES (TT_MVMUL_TILE_DIM * sizeof(uint16_t))
#define TT_NOC_MAX_BULK_BYTES 16384u
#define TT_SWIGLU_TILE_BYTES 512u
#define TT_ATTENTION_SCORE_STRIDE_BYTES 32u
#define TT_ATTENTION_SCORE_CHUNK_TOKENS 256u
#define TT_ATTENTION_CACHE_ROW_BYTES (TT_GPT_OSS_HEAD_SIZE * sizeof(uint16_t))
// The key cache, per KV head, is blocks of 16 positions: four 16 x 16 BF16 faces, one per 16 dimensions.
#define TT_ATTENTION_BLOCK_TOKENS 16u
#define TT_ATTENTION_KEY_FACE_BYTES (TT_ATTENTION_BLOCK_TOKENS * TT_MVMUL_TILE_DIM * sizeof(uint16_t))
#define TT_ATTENTION_KEY_BLOCK_BYTES (TT_ATTENTION_BLOCK_TOKENS * TT_ATTENTION_CACHE_ROW_BYTES)
#define TT_ATTENTION_KEY_CHUNK_L1_ADDR 0xE0000u
#define TT_ATTENTION_VALUE_CHUNK_L1_ADDR 0xE8000u
// A prefill command's tokens and an attention batch's RoPE tables (cosines then sines, as at TT_ROPE_COS_L1_ADDR).
// Each token's owned residual slice waits in DRAM between layers (the prefill staging), a batch's in L1.
#define TT_L1_BYTES 0x180000u
#define TT_PREFILL_MAX_TOKENS 2048u
#define TT_PREFILL_TOKENS_L1_ADDR 0x100000u
#define TT_PREFILL_ROPE_BYTES (2u * TT_ROPE_TABLE_ENTRIES * sizeof(float))
#define TT_PREFILL_ROPE_L1_ADDR (TT_PREFILL_TOKENS_L1_ADDR + TT_PREFILL_MAX_TOKENS * sizeof(uint32_t))
// A batch of prefill tokens' buffers (tt_prefill_layout) from here.
#define TT_PREFILL_STAGE_L1_ADDR (TT_PREFILL_ROPE_L1_ADDR + TT_MVMUL_ROWS_MAX * TT_PREFILL_ROPE_BYTES)
#define TT_PREFILL_VECTOR_BYTES (TT_GPT_OSS_QUERY_WIDTH * 2u)
// Prefill's MoE half, over the reduction's down outputs, the attention scratch and its key and value chunks (all idle
// from the command's last attention half to its reduction): a router batch's post-attention norm outputs (BF16; an
// attention batch's norm outputs too, the down outputs being idle outside the reduction), later an expert pass's inputs
// read back from DRAM. At the top of L1, the MoE half's: a count per expert, the command's routed rows in expert order
// and each row's four experts and their scales.
#define TT_PREFILL_MOE_INPUT_L1_ADDR TT_MOE_DOWN4_L1_ADDR
// An expert pass's second set of down projection input groups (passes alternate between it and the layout's), over the
// attention and norm scratch from TT_ATTENTION_QUERY_F32_L1_ADDR, idle during the passes.
#define TT_PREFILL_DOWN_INPUT2_L1_ADDR TT_ATTENTION_QUERY_F32_L1_ADDR
// With helper tiles (32 shards), a pass of up to TT_PREFILL_PASS_GROUPS_MAX token groups (8 rows a group tile): each
// down input set holds its tile's own groups, then (on a shard) the chip's columns of every group of the pass (its
// chip stage, TT_PREFILL_CHIP_GROUP_BYTES a group), which the exchange sends; the pass exchanges arrive in their own
// PCIe stage, over attention scratch idle in the MoE half, past the router batch's inputs.
#define TT_PREFILL_PASS_GROUPS_MAX 11u
#define TT_PREFILL_CHIP_GROUP_BYTES                                                                                    \
    ((TT_DIM_ROW_BLOCKS * TT_MAX_SHARDS + TT_MAX_GLOBAL_SHARDS - 1u) / TT_MAX_GLOBAL_SHARDS * TT_MVMUL_GROUP_ROW_BYTES)
#define TT_PREFILL_PASS_STAGE_L1_ADDR 0xCC000u
#define TT_PREFILL_ROUTE_BYTES 32u
#define TT_PREFILL_ROUTES_L1_ADDR (TT_L1_BYTES - TT_PREFILL_MAX_TOKENS * TT_PREFILL_ROUTE_BYTES)
#define TT_PREFILL_ORDER_L1_ADDR (TT_PREFILL_ROUTES_L1_ADDR - TT_PREFILL_MAX_TOKENS * 4u * 4u)
#define TT_PREFILL_EXPERT_END_L1_ADDR (TT_PREFILL_ORDER_L1_ADDR - TT_GPT_OSS_MAX_EXPERTS * 4u)
#define TT_PREFILL_GROUP_BYTES (TT_GPT_OSS_QUERY_WIDTH * TT_MVMUL_GROUP_ROW_BYTES / TT_MVMUL_TILE_DIM)
#define TT_PREFILL_DIM_GROUP_BYTES (TT_GPT_OSS_DIM * TT_MVMUL_GROUP_ROW_BYTES / TT_MVMUL_TILE_DIM)
#define TT_RMS_PARTIALS 64u
#define TT_MOE_BLOCK_ELEMENTS 64u
#define TT_MOE_BLOCKS (TT_GPT_OSS_DIM / TT_MOE_BLOCK_ELEMENTS)
#define TT_MOE_DOWN4_EXPERT_BYTES (TT_MOE_BLOCKS * TT_SWIGLU_TILE_BYTES)

#define TT_GPT_OSS_20B_LAYERS 24u
#define TT_GPT_OSS_20B_EXPERTS 32u
#define TT_GPT_OSS_120B_LAYERS 36u
#define TT_GPT_OSS_120B_EXPERTS 128u
#define TT_GPT_OSS_MAX_LAYERS TT_GPT_OSS_120B_LAYERS
#define TT_GPT_OSS_MAX_EXPERTS TT_GPT_OSS_120B_EXPERTS
#define TT_GPT_OSS_VOCAB 201088u
#define TT_GPT_OSS_DIM 2880u
#define TT_GPT_OSS_QUERY_HEADS 64u
#define TT_GPT_OSS_KV_HEADS 8u
#define TT_GPT_OSS_HEAD_SIZE 64u
#define TT_GPT_OSS_QUERY_GROUP (TT_GPT_OSS_QUERY_HEADS / TT_GPT_OSS_KV_HEADS)
// Even layers attend to the newest 128 positions; their KV cache is a ring of that many rows.
#define TT_GPT_OSS_SLIDING_WINDOW 128u
#define TT_GPT_OSS_QUERY_WIDTH (TT_GPT_OSS_QUERY_HEADS * TT_GPT_OSS_HEAD_SIZE)
#define TT_GPT_OSS_KV_WIDTH (TT_GPT_OSS_KV_HEADS * TT_GPT_OSS_HEAD_SIZE)
#define TT_MVMUL_K_TILES (TT_GPT_OSS_DIM / TT_MVMUL_TILE_DIM)
#define TT_QUERY_ROW_BLOCKS (TT_GPT_OSS_QUERY_WIDTH / TT_MVMUL_TILE_DIM)
#define TT_KV_ROW_BLOCKS (TT_GPT_OSS_KV_WIDTH / TT_MVMUL_TILE_DIM)
#define TT_DIM_ROW_BLOCKS (TT_GPT_OSS_DIM / TT_MVMUL_TILE_DIM)
#define TT_LOGITS_ROW_BLOCKS (TT_GPT_OSS_VOCAB / TT_MVMUL_TILE_DIM)
#define TT_SWIGLU_EXPERT_BYTES (TT_MVMUL_K_TILES * TT_SWIGLU_TILE_BYTES)
#define TT_SWIGLU_OUTPUT_BYTES (TT_MOE_BLOCKS * 128u)
#define TT_MVMUL_BFP8_TILE_EXP_BYTES 16u
#define TT_MVMUL_BFP8_TILE_DATUM_BYTES (TT_MVMUL_TILE_DIM * TT_MVMUL_TILE_DIM)
#define TT_BFP8_STRIP_EXP_BYTES (TT_MVMUL_K_TILES * TT_MVMUL_BFP8_TILE_EXP_BYTES)
#define TT_BFP8_STRIP_DATUM_BYTES (TT_MVMUL_K_TILES * TT_MVMUL_BFP8_TILE_DATUM_BYTES)
#define TT_BFP8_STRIP_BYTES (TT_BFP8_STRIP_EXP_BYTES + TT_BFP8_STRIP_DATUM_BYTES)
#define TT_LAYER_DESC_WORDS 48u
#define TT_LAYER_DESC_BYTES (TT_LAYER_DESC_WORDS * 4u)
static_assert(TT_LAYER_WORD_CACHE_PIECES < TT_LAYER_DESC_WORDS);

constexpr uint32_t tt_router_shards(uint32_t experts, uint32_t peers) {
    return experts == TT_GPT_OSS_120B_EXPERTS ? peers : 1u;
}

// Q and K/V row blocks divide evenly for every supported shard count.
constexpr uint32_t tt_attention_block_bound(uint32_t blocks, uint32_t shard, uint32_t shards) {
    return (blocks / shards) * shard;
}

constexpr uint32_t tt_logits_block_bound(uint32_t shard, uint32_t shards) {
    return TT_LOGITS_ROW_BLOCKS * shard / shards;
}
static_assert(TT_GPT_OSS_120B_EXPERTS % (TT_MAX_SHARDS * TT_MVMUL_TILE_DIM) == 0u);
static_assert(TT_L1_ATOMIC_RESULT_ADDR + sizeof(uint32_t) <= TT_L1_TOKEN_LOGITS_MID_ADDR);

// Gate/up use single row blocks (22/23 per shard); SwiGLU handles partial groups.
constexpr uint32_t tt_hidden_block_bound(uint32_t index, uint32_t shard_count) {
    return TT_DIM_ROW_BLOCKS * index / shard_count;
}

// Keep whole SFPU groups on one chip; 32-way stripes need single row blocks for balance.
constexpr uint32_t tt_residual_block_bound(uint32_t index, uint32_t shard_count) {
    if (shard_count > TT_MAX_SHARDS) {
        return tt_hidden_block_bound(index, shard_count);
    }
    return ((TT_DIM_ROW_BLOCKS / 4u) * index / shard_count) * 4u;
}

// An expert's gate or up rows on one shard: its first row block, its blocks, and the blocks of the shard's lower
// experts before them in its DRAM stripe.
struct TtExpertSlice {
    uint32_t first;
    uint32_t count;
    uint32_t offset;
};

// The bounds give some shards one more row block than others. Gate and up rotate their rows among a chip's shards
// from expert to expert, so every shard's stripe holds the same number of blocks: expert e on local shard l has the
// rows tt_hidden_block_bound gives local shard (l + e) % peers. (Down can't: its rows are the residual's.)
constexpr TtExpertSlice tt_expert_hidden_slice(uint32_t expert, uint32_t shard, uint32_t shard_count, uint32_t peers) {
    const uint32_t local = shard % peers;
    const uint32_t chip_first = shard - local;
    const uint32_t chip_blocks =
        tt_hidden_block_bound(chip_first + peers, shard_count) - tt_hidden_block_bound(chip_first, shard_count);
    // Blocks of the chip's first n slots, counted around the chip as many times as n goes.
    const auto slots = [&](uint32_t n) {
        return n / peers * chip_blocks + tt_hidden_block_bound(chip_first + n % peers, shard_count);
    };
    const uint32_t slot = chip_first + (local + expert) % peers;
    const uint32_t first = tt_hidden_block_bound(slot, shard_count);
    return {first, tt_hidden_block_bound(slot + 1u, shard_count) - first, slots(local + expert) - slots(local)};
}

static_assert(TT_QUERY_ROW_BLOCKS % TT_MAX_GLOBAL_SHARDS == 0u);
static_assert(TT_KV_ROW_BLOCKS % TT_MAX_GLOBAL_SHARDS == 0u);
static_assert(TT_GPT_OSS_VOCAB % TT_MAX_GLOBAL_SHARDS == 0u);

static_assert(TT_DIM_ROW_BLOCKS % 4u == 0u, "residual must contain whole SFPU groups");
static_assert((TT_GPT_OSS_DIM % TT_MAX_SHARDS) == 0u, "max sharding must evenly divide the model dimension");
static_assert((TT_QUERY_ROW_BLOCKS % TT_MAX_SHARDS) == 0u, "max sharding must evenly divide query row blocks");
static_assert((TT_KV_ROW_BLOCKS % TT_MAX_SHARDS) == 0u, "max sharding must evenly divide KV row blocks");
static_assert((TT_GPT_OSS_VOCAB % TT_MVMUL_TILE_DIM) == 0u, "vocab must evenly divide into matvec row blocks");
static_assert((TT_LOGITS_ROW_BLOCKS % TT_MAX_SHARDS) == 0u, "max sharding must evenly divide logits row blocks");
static_assert((TT_GPT_OSS_VOCAB % TT_MAX_SHARDS) == 0u, "max sharding must evenly divide embedding rows");
static_assert(TT_L1_TOKEN_LOGITS_MID_ADDR + sizeof(uint32_t) <= TT_L1_ALLGATHER_ARRIVE_ADDR);
static_assert(TT_L1_ALLGATHER_ARRIVE_ADDR + TT_MAX_SHARDS * sizeof(uint32_t) <= TT_L1_ALLGATHER_TARGET_ADDR);
static_assert(TT_L1_ALLGATHER_TARGET_ADDR + TT_MAX_SHARDS * sizeof(uint32_t) <= TT_LAYER_DESC_L1_ADDR);
static_assert(TT_L1_ALLGATHER_TARGET_ADDR + TT_MAX_SHARDS * sizeof(uint32_t) <= TT_L1_EMBEDDING_DMA_ADDR);
static_assert(TT_L1_EMBEDDING_DMA_ADDR + sizeof(uint64_t) <= TT_L1_ROPE_COORD_ADDR);
static_assert(TT_L1_ROPE_SRC_ADDR + sizeof(uint32_t) <= TT_L1_PREFILL_STAGE_COORD_ADDR);
static_assert(TT_L1_PREFILL_STAGE_SRC_ADDR + sizeof(uint32_t) <= TT_LAYER_DESC_L1_ADDR);
static_assert(TT_L1_PREFILL_STAGE_SRC_ADDR + sizeof(uint32_t) <= TT_L1_PARTNER_COORD_ADDR);
static_assert(TT_L1_HELPER_DONE_ADDR == TT_L1_HELPER_SEQUENCE_ADDR + 4u &&
              TT_L1_HELPER_TASK_ADDR == TT_L1_HELPER_DONE_ADDR + 4u);
static_assert(TT_L1_HELPER_TASK_ADDR + TT_HELPER_TASK_WORDS * sizeof(uint32_t) <= TT_L1_HELPER_RUNS_ADDR);
static_assert(TT_L1_HELPER_RUNS_ADDR + sizeof(uint32_t) <= TT_L1_PREFILL_TASK_ADDR &&
              TT_L1_CHAIN_CONSUMED_SRC_ADDR + sizeof(uint32_t) <= TT_LAYER_DESC_L1_ADDR);
static_assert(TT_RMS_PARTIAL_L1_ADDR + TT_RMS_PARTIALS * sizeof(float) <= TT_RMS_SCALAR_L1_ADDR);
static_assert(TT_ROPE_SIN_L1_ADDR + TT_ROPE_TABLE_ENTRIES * sizeof(float) <= TT_RMS_PARTIAL_L1_ADDR);
static_assert(TT_RMS_SCALAR_L1_ADDR + 2u * TT_MAX_SHARDS * sizeof(float) <= TT_MOE_OUT_L1_ADDR);
static_assert(TT_ATTENTION_DOT_L1_ADDR + TT_GPT_OSS_QUERY_GROUP * TT_ATTENTION_BLOCK_TOKENS * sizeof(float) <=
              TT_ATTENTION_P_L1_ADDR);
static_assert(TT_ATTENTION_P_L1_ADDR + TT_ATTENTION_SCORE_CHUNK_TOKENS * TT_GPT_OSS_QUERY_GROUP * sizeof(uint16_t) <=
              TT_ATTENTION_SCORE_L1_ADDR);
static_assert(TT_ATTENTION_SCORE_L1_ADDR + TT_ATTENTION_SCORE_CHUNK_TOKENS * TT_GPT_OSS_QUERY_GROUP * sizeof(float) <=
              TT_ATTENTION_STATS_L1_ADDR);
static_assert(TT_ATTENTION_STATS_L1_ADDR + TT_ATTENTION_ROWS_MAX * TT_ATTENTION_BLOCK_TOKENS * sizeof(float) <=
              TT_ATTENTION_QUERY_FACE_L1_ADDR);
static_assert(TT_ATTENTION_QUERY_FACE_L1_ADDR + TT_GPT_OSS_KV_HEADS * TT_ATTENTION_QUERY_FACE_BYTES <=
              TT_ATTENTION_KEY_CHUNK_L1_ADDR);
static_assert(TT_LAYER_DESC_L1_ADDR + TT_GPT_OSS_MAX_LAYERS * TT_LAYER_DESC_BYTES <= TT_MOE_HIDDEN_L1_ADDR,
              "layer descriptors overlap gathered SwiGLU outputs");
static_assert(TT_L1_SHARD_COORD_ADDR + TT_MAX_SHARDS * 4u <= TT_L1_EMBEDDING_STRIPE_ADDR,
              "shard coordinates overlap embedding references");
static_assert(TT_L1_EMBEDDING_STRIPE_ADDR + TT_MAX_SHARDS * 8u <= TT_L1_PROFILE_MARK_ADDR);
static_assert(TT_L1_PROFILE_MARK_ADDR + sizeof(uint32_t) <= TT_L1_PROFILE_STAGE_ADDR);
static_assert(TT_L1_PROFILE_STAGE_ADDR + TT_PROFILE_STAGES * sizeof(uint32_t) <= TT_L1_ATOMIC_RESULT_ADDR);
static_assert(TT_ROPE_SIN_L1_ADDR + TT_ROPE_TABLE_ENTRIES * sizeof(float) <= TT_MOE_OUT_L1_ADDR,
              "RoPE tables overlap attention scratch");
static_assert(TT_ROPE_SIN_L1_ADDR == TT_ROPE_COS_L1_ADDR + TT_PREFILL_ROPE_BYTES / 2u);
static_assert(TT_PCIE_EXCHANGE_ADDR + sizeof(TtPcieExchange) <= TT_PREFILL_TOKENS_L1_ADDR);
static_assert(TT_PREFILL_ROPE_L1_ADDR % 64u == 0u && TT_PREFILL_STAGE_L1_ADDR % 64u == 0u);
static_assert(TT_GPT_OSS_QUERY_WIDTH >= TT_GPT_OSS_DIM);
static_assert(TT_PREFILL_QUERY_L1_ADDR + TT_MVMUL_ROWS_MAX * TT_ATTENTION_QUERY_FACE_BYTES <=
              TT_PREFILL_KEY_F32_L1_ADDR);
static_assert(TT_PREFILL_KEY_F32_L1_ADDR + TT_MVMUL_ROWS_MAX * TT_GPT_OSS_HEAD_SIZE * sizeof(float) <=
              TT_ATTENTION_KEY_F32_L1_ADDR);
static_assert(TT_PREFILL_KV_L1_ADDR + TT_MVMUL_ROWS_MAX * 2u * TT_ATTENTION_CACHE_ROW_BYTES <= TT_ROPE_COS_L1_ADDR);
static_assert(TT_ATTENTION_VALUE_CHUNK_L1_ADDR + TT_ATTENTION_SCORE_CHUNK_TOKENS * TT_ATTENTION_CACHE_ROW_BYTES <=
                  TT_PCIE_STAGE_ADDR,
              "attention scratch overlaps PCIe staging");

constexpr uint32_t tt_residual_blocks_max(uint32_t shard_count) {
    uint32_t largest = 0u;
    for (uint32_t shard = 0; shard < shard_count; ++shard) {
        const uint32_t blocks =
            tt_residual_block_bound(shard + 1u, shard_count) - tt_residual_block_bound(shard, shard_count);
        largest = blocks > largest ? blocks : largest;
    }
    return largest;
}

// A prefill row's second buffer: its Q, K and V slices (FP32, FP32, BF16), later its projected residual slice.
constexpr uint32_t tt_prefill_row_output_bytes(uint32_t shard_count) {
    constexpr uint32_t f32_block = TT_MVMUL_TILE_DIM * 4u;
    const uint32_t kv_blocks = TT_KV_ROW_BLOCKS / shard_count;
    const uint32_t qkv =
        TT_QUERY_ROW_BLOCKS / shard_count * f32_block + kv_blocks * f32_block + 32u + kv_blocks * f32_block / 2u;
    const uint32_t projected = tt_residual_blocks_max(shard_count) * f32_block;
    return ((qkv > projected ? qkv : projected) + 63u) & ~63u;
}

// A prefill batch's buffers, as addresses: two alternating BF16 vectors, the token groups of matvec inputs (the
// attention half's two; then the MoE half's post-norm groups, then an expert pass's), each row's outputs (in the MoE
// half, each row's router logits, later an expert pass's down projection slices, and later still a quarter as many
// rows' four, read back for their reduction), an expert pass's down projection input groups and a batch's residual
// slots. Attention and the router run `rows` at a time, the expert passes over the whole command.
struct TtPrefillLayout {
    uint32_t rows;
    uint32_t row_output;
    uint32_t row_output_bytes;
    uint32_t down_input;
    uint32_t router;
    uint32_t down;
    uint32_t down_bytes;
    uint32_t residual;
    uint32_t end;
};

// An expert pass's token groups: four (32 rows) at 32 shards, two at 8, where L1 has room for their inputs and down
// projection inputs.
constexpr uint32_t tt_prefill_pass_groups(uint32_t shard_count) {
    return shard_count > TT_MAX_SHARDS ? 4u : 2u;
}

// A prefill batch's buffers: TT_MVMUL_ROWS_MAX rows (two groups of eight) at every shard count.
constexpr TtPrefillLayout tt_prefill_layout(uint32_t shard_count) {
    const uint32_t rows = TT_MVMUL_ROWS_MAX;
    TtPrefillLayout layout = {};
    layout.rows = rows;
    const uint32_t groups = tt_prefill_pass_groups(shard_count) * TT_PREFILL_DIM_GROUP_BYTES;
    layout.row_output = TT_PREFILL_STAGE_L1_ADDR + 2u * TT_PREFILL_VECTOR_BYTES +
                        (groups > 2u * TT_PREFILL_GROUP_BYTES ? groups : 2u * TT_PREFILL_GROUP_BYTES);
    layout.row_output_bytes = tt_prefill_row_output_bytes(shard_count);
    layout.down_input = layout.row_output + rows * layout.row_output_bytes;
    layout.router = layout.row_output;
    layout.down = layout.row_output;
    layout.down_bytes = (tt_residual_blocks_max(shard_count) * TT_MVMUL_TILE_DIM * 2u + 32u + 63u) & ~63u;
    layout.residual = layout.down_input + groups;
    layout.end = layout.residual + TT_MVMUL_ROWS_MAX * tt_residual_blocks_max(shard_count) * TT_MVMUL_TILE_DIM * 4u;
    const uint32_t moe = 8u * tt_prefill_pass_groups(shard_count) * layout.down_bytes;
    if (rows * TT_GPT_OSS_MAX_EXPERTS * 4u > rows * layout.row_output_bytes || moe > rows * layout.row_output_bytes) {
        layout.end = ~0u; // the MoE half's outputs don't fit the rows' outputs
    }
    return layout;
}

// A prefill batch's full-attention pass: each token's query faces, its slice of the attention output, and each eight
// rows' running output between chunks. With the cache spread over a KV head group's quarters each shard attends the
// group's eight heads, and keeps every quarter's results.
constexpr bool tt_prefill_attention_fits(uint32_t shard_count, uint32_t rows) {
    const uint32_t quarters = shard_count > TT_GPT_OSS_KV_HEADS ? shard_count / TT_GPT_OSS_KV_HEADS : 1u;
    const uint32_t owned = TT_GPT_OSS_QUERY_HEADS / shard_count;
    const uint32_t heads = owned * quarters;
    const uint32_t faces = (rows * heads + TT_GPT_OSS_QUERY_GROUP - 1u) / TT_GPT_OSS_QUERY_GROUP;
    const uint32_t output = rows * owned * TT_GPT_OSS_HEAD_SIZE * 2u;
    const uint32_t saves = faces * quarters * TT_ATTENTION_PARTIAL_BYTES;
    return TT_ATTENTION_QUERY_FACE_L1_ADDR + faces * TT_ATTENTION_QUERY_FACE_BYTES <= TT_ATTENTION_KEY_CHUNK_L1_ADDR &&
           TT_PREFILL_ATTENTION_OUT_L1_ADDR + output <= TT_ATTENTION_OUTPUT_SAVE_L1_ADDR &&
           TT_ATTENTION_OUTPUT_SAVE_L1_ADDR + saves <= TT_ATTENTION_QUERY_F32_L1_ADDR &&
           rows * heads <= TT_ATTENTION_ROWS_MAX;
}
static_assert(tt_prefill_attention_fits(8u, TT_MVMUL_ROWS_MAX) && tt_prefill_attention_fits(32u, TT_MVMUL_ROWS_MAX));
static_assert(tt_prefill_layout(8u).end <= TT_PREFILL_EXPERT_END_L1_ADDR &&
              tt_prefill_layout(32u).end <= TT_PREFILL_EXPERT_END_L1_ADDR);
static_assert(TT_PREFILL_MOE_INPUT_L1_ADDR > TT_RMS_SCALAR_L1_ADDR && TT_PREFILL_MOE_INPUT_L1_ADDR % 64u == 0u);
static_assert(2u * tt_prefill_pass_groups(32u) <= TT_MVMUL_ROWS_MAX, "a reduction's rows fit a batch's residual slots");
static_assert(TT_PREFILL_DOWN_INPUT2_L1_ADDR + tt_prefill_pass_groups(32u) * TT_PREFILL_DIM_GROUP_BYTES <=
              TT_PREFILL_MOE_INPUT_L1_ADDR);
// A down input set at 32 shards: two groups of a tile's own and four groups' chip stage (up to three tiles a group),
// or one and TT_PREFILL_PASS_GROUPS_MAX (four or more).
static_assert(2u * TT_PREFILL_DIM_GROUP_BYTES + 4u * TT_PREFILL_CHIP_GROUP_BYTES <=
                  tt_prefill_pass_groups(32u) * TT_PREFILL_DIM_GROUP_BYTES &&
              TT_PREFILL_DIM_GROUP_BYTES + TT_PREFILL_PASS_GROUPS_MAX * TT_PREFILL_CHIP_GROUP_BYTES <=
                  tt_prefill_pass_groups(32u) * TT_PREFILL_DIM_GROUP_BYTES);
static_assert(TT_PREFILL_PASS_STAGE_L1_ADDR >= TT_PREFILL_MOE_INPUT_L1_ADDR + TT_MVMUL_ROWS_MAX * TT_GPT_OSS_DIM * 2u &&
              TT_PREFILL_PASS_STAGE_L1_ADDR + TT_PREFILL_PASS_GROUPS_MAX * TT_PREFILL_CHIP_GROUP_BYTES <=
                  TT_PCIE_STAGE_ADDR);
static_assert(TT_PREFILL_MOE_INPUT_L1_ADDR + 8u * tt_prefill_pass_groups(32u) * TT_GPT_OSS_DIM * 2u <=
              TT_PCIE_STAGE_ADDR);

// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stddef.h>
#include <stdint.h>

// The constants the firmware and the host share, written from src/fw/constants.rs (their source) by
// tools/constants_h.py; below, the host's own records and layout functions over them.
#include "fw/constants.h"

// Courier p sends to chip c+p+1 and receives from c-p-1, modulo chip count.
// Incoming payload is separate from live compute buffers until locally rebroadcast.
struct TtPcieExchange {
    uint32_t send_lo, send_hi;
    uint32_t source_lo, source_hi;
    uint32_t coord, sequence;
    uint32_t tag, reserved; // tag: this tile's current exchange (mesh.rs, exchange_send)
    uint32_t in_offset, in_bytes, in_sequence, ready;
    uint32_t out_offset, out_bytes, out_sequence, out_ready;
};
static_assert(sizeof(TtPcieExchange) == 64u);
static_assert(offsetof(TtPcieExchange, out_offset) - offsetof(TtPcieExchange, in_offset) == 16u);
static_assert(offsetof(TtPcieExchange, out_sequence) - offsetof(TtPcieExchange, in_sequence) == 16u);
static_assert(offsetof(TtPcieExchange, out_ready) - offsetof(TtPcieExchange, ready) == 16u);
static_assert(TT_PCIE_EXCHANGE_ADDR + sizeof(TtPcieExchange) <= 1024u * 1024u);

// The local peers the router's rows are split over: one or more blocks of 16 experts each.
constexpr uint32_t tt_router_shards(uint32_t experts, uint32_t peers) {
    return experts / TT_MVMUL_TILE_DIM < peers ? experts / TT_MVMUL_TILE_DIM : peers;
}

// Q and K/V row blocks divide evenly for every supported shard count.
constexpr uint32_t tt_attention_block_bound(uint32_t blocks, uint32_t shard, uint32_t shards) {
    return (blocks / shards) * shard;
}

constexpr uint32_t tt_logits_block_bound(uint32_t shard, uint32_t shards) {
    return TT_LOGITS_ROW_BLOCKS * shard / shards;
}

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

static_assert(TT_PCIE_EXCHANGE_ADDR + sizeof(TtPcieExchange) <= TT_PREFILL_TOKENS_L1_ADDR);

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
    // In 128-byte steps: the reduction unpacks a row's four slices as one array of four-block steps.
    layout.down_bytes = (tt_residual_blocks_max(shard_count) * TT_MVMUL_TILE_DIM * 2u + 32u + 127u) & ~127u;
    layout.residual = layout.down_input + groups;
    layout.end = layout.residual + TT_MVMUL_ROWS_MAX * tt_residual_blocks_max(shard_count) * TT_MVMUL_TILE_DIM * 4u;
    const uint32_t moe = 8u * tt_prefill_pass_groups(shard_count) * layout.down_bytes;
    if (rows * TT_GPT_OSS_MAX_EXPERTS * 4u > rows * layout.row_output_bytes || moe > rows * layout.row_output_bytes) {
        layout.end = ~0u; // the MoE half's outputs don't fit the rows' outputs
    }
    return layout;
}

// A prefill batch's span split (TT_ATTENTION_SPANS_MAX): span `span` of `spans` of `rows` positions (a quarter's, at
// the batch's last token) starts at the returned position, whole runs of TT_KV_SPREAD_BLOCKS blocks apart; a group of
// `tiles` splits into the largest power of two of spans up to 8 whose square times TT_ATTENTION_SPAN_RUNS runs `rows`
// reaches.
constexpr uint32_t tt_attention_span_first(uint32_t rows, uint32_t span, uint32_t spans) {
    const uint32_t run = TT_KV_SPREAD_BLOCKS * TT_ATTENTION_BLOCK_TOKENS;
    const uint32_t runs = (rows + run - 1u) / run;
    const uint32_t per = spans ? (runs + spans - 1u) / spans : 0u;
    return (runs < span * per ? runs : span * per) * run;
}

constexpr uint32_t tt_attention_spans(uint32_t rows, uint32_t tiles) {
    const uint32_t run = TT_KV_SPREAD_BLOCKS * TT_ATTENTION_BLOCK_TOKENS;
    const uint32_t runs = (rows + run - 1u) / run;
    const uint32_t most = tiles < TT_ATTENTION_SPANS_MAX ? tiles : TT_ATTENTION_SPANS_MAX;
    return most >= 8u && runs >= 64u * TT_ATTENTION_SPAN_RUNS   ? 8u
           : most >= 4u && runs >= 16u * TT_ATTENTION_SPAN_RUNS ? 4u
           : most >= 2u && runs >= 4u * TT_ATTENTION_SPAN_RUNS  ? 2u
                                                                : 1u;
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
    const uint32_t saves = TT_ATTENTION_SAVE_SLOTS * TT_ATTENTION_PARTIAL_BYTES;
    return TT_ATTENTION_QUERY_FACE_L1_ADDR + faces * TT_ATTENTION_QUERY_FACE_BYTES <= TT_ATTENTION_KEY_CHUNK_L1_ADDR &&
           TT_PREFILL_ATTENTION_OUT_L1_ADDR + output <= TT_ATTENTION_OUTPUT_SAVE_L1_ADDR &&
           TT_ATTENTION_OUTPUT_SAVE_L1_ADDR + saves <= TT_ATTENTION_QUERY_F32_L1_ADDR &&
           rows * heads <= TT_ATTENTION_ROWS_MAX;
}
static_assert(tt_prefill_attention_fits(8u, TT_MVMUL_ROWS_MAX) && tt_prefill_attention_fits(32u, TT_MVMUL_ROWS_MAX));
static_assert(tt_prefill_layout(8u).end <= TT_PREFILL_EXPERT_END_L1_ADDR &&
              tt_prefill_layout(32u).end <= TT_PREFILL_EXPERT_END_L1_ADDR);
static_assert(2u * tt_prefill_pass_groups(32u) <= TT_MVMUL_ROWS_MAX, "a reduction's rows fit a batch's residual slots");
static_assert(TT_PREFILL_DOWN_INPUT2_L1_ADDR + tt_prefill_pass_groups(32u) * TT_PREFILL_DIM_GROUP_BYTES <=
              TT_PREFILL_MOE_INPUT_L1_ADDR);
// A down input set at 32 shards: two groups of a tile's own and four groups' chip stage (up to three tiles a group),
// or one and TT_PREFILL_PASS_GROUPS_MAX (four or more).
static_assert(2u * TT_PREFILL_DIM_GROUP_BYTES + 4u * TT_PREFILL_CHIP_GROUP_BYTES <=
                  tt_prefill_pass_groups(32u) * TT_PREFILL_DIM_GROUP_BYTES &&
              TT_PREFILL_DIM_GROUP_BYTES + TT_PREFILL_PASS_GROUPS_MAX * TT_PREFILL_CHIP_GROUP_BYTES <=
                  tt_prefill_pass_groups(32u) * TT_PREFILL_DIM_GROUP_BYTES);
static_assert(TT_PREFILL_MOE_INPUT_L1_ADDR + 8u * tt_prefill_pass_groups(32u) * TT_GPT_OSS_DIM * 2u <=
              TT_PCIE_STAGE_ADDR);

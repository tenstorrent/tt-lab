// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

//! gpt-oss, top down: what the firmware computes for the host's two commands, a decode step (one token) and a
//! prefill (a batch of prompt tokens), in order. Every layer is attention, then the mixture of experts (MoE), each
//! with its norm first and its output added to the residual; after the last layer, the output norm and the logits.
//! The stages themselves are in attention.rs, moe.rs and norm.rs (prefill's batched halves in prefill.rs and
//! passes.rs); a shard computes its slice of each and the shards gather what the next stage needs (mesh.rs).
use core::sync::atomic::Ordering::Relaxed;

use crate::attention::{self, FULL_CACHE_MASK, RING_CACHE_MASK};
use crate::constants::*;
use crate::hw::rd32;
use crate::layout::{LayerDesc, PREFILL};
use crate::mesh::{self, PEERS, SHARDS, residual_first};
use crate::moe;
use crate::noc::{self, id};
use crate::passes;
use crate::prefill::{self, Batches, residual_stage, slot_bytes};
use crate::profile;
use crate::vocab::{final_logits_shard, host_ref, load_token_embedding};

/// A decode step: token `token_index` at `position` through `layer_count` layers; with TT_TOKEN_FLAG_LOGITS, its
/// logits.
pub fn token(token_index: u32, position: u32, layer_count: u32, flags: u32) {
    let rope = host_ref(TT_L1_ROPE_COORD_ADDR, TT_L1_ROPE_SRC_ADDR);
    // The position's RoPE tables, read under the embedding's ID: its wait covers both.
    noc::read_async(id::BLOCKING, rope.coord, rope.addr + position * TT_PREFILL_ROPE_BYTES, TT_ROPE_COS_L1_ADDR,
                    TT_PREFILL_ROPE_BYTES);
    load_token_embedding(token_index);
    profile::stage(TT_PROFILE_EMBED);
    layers(position, layer_count);
    if flags & TT_TOKEN_FLAG_LOGITS != 0 {
        final_logits_shard();
        profile::stage(TT_PROFILE_LOGITS);
    }
}

/// Every layer for the token at `position`; even layers attend only the newest positions (the sliding window).
fn layers(position: u32, count: u32) {
    for i in 0..count {
        let mask = if is_sliding(i) { RING_CACHE_MASK } else { FULL_CACHE_MASK };
        layer(layer_desc(i), mask, position, position + 1 - first_token(i, position));
    }
}

/// One layer for one token: attention (its norm; Q, K and V; attention over `attention_count` cached positions; the
/// output projection, added to the residual), then the MoE block (its norm, the router, the four chosen experts, their
/// sum added to the residual).
fn layer(desc: &LayerDesc, cache_mask: u32, position: u32, attention_count: u32) {
    let shard = mesh::shard_index();
    let q_ahead = attention::norm(desc);
    profile::stage(TT_PROFILE_NORM);
    let o_ahead = attention::phase(desc, cache_mask, position, attention_count, q_ahead);
    attention::output_projection(desc.attention_output_weight.get(), desc.attention_output_bias.get(), shard, o_ahead);
    profile::stage(TT_PROFILE_PROJECT);
    moe::moe(desc.post_attention_norm.get(), desc);
}

/// A prefill command: `count` prompt tokens (TT_PREFILL_TOKENS_L1_ADDR) from position `first_position`, through
/// `layer_count` layers; with TT_TOKEN_FLAG_LOGITS, the last token's logits.
pub fn prefill(first_position: u32, count: u32, layer_count: u32, flags: u32) {
    let batch = PREFILL.rows;
    mesh::PEER_NORTH.store(true, Relaxed);

    // Each token's embedding (this shard's slice of it) into its residual slot in DRAM, where it waits between layers.
    let owned = TT_MOE_RESIDUAL_L1_ADDR + residual_first(mesh::shard_index(), SHARDS) * 4;
    for t in 0..count {
        let slot = residual_stage(t);
        load_token_embedding(rd32(TT_PREFILL_TOKENS_L1_ADDR + t * 4));
        noc::write_async(slot.coord, slot.addr, owned, slot_bytes(), false);
        noc::wait_id(id::BLOCKING, 0);
    }
    // Across chips the norms' chip stage lies over the embeddings' buffers: every peer is done with them first.
    if SHARDS > PEERS {
        mesh::barrier();
    }
    profile::stage(TT_PROFILE_EMBED);
    // Every layer: attention for the tokens a batch of PREFILL.rows at a time, then the MoE half for all of them.
    for i in 0..layer_count {
        let desc = layer_desc(i);
        let mut state = Batches::default();
        let mut first = 0;
        while first < count {
            let rows = (count - first).min(batch);
            state = prefill::attention_half(desc, i, first_position, first, rows, count - first - rows, state);
            first += batch;
        }
        passes::moe(desc, count);
    }
    mesh::PEER_NORTH.store(false, Relaxed); // every peer write was waited for (peer_writes_wait)
    // The last token's logits: its residual slice back from its slot, then the output norm and the LM head.
    if flags & TT_TOKEN_FLAG_LOGITS != 0 {
        let slot = residual_stage(count - 1);
        noc::wait_id(id::BLOCKING, 0); // the last row's slot is saved
        noc::read_async(id::BLOCKING, slot.coord, slot.addr, owned, slot_bytes());
        noc::wait_id(id::BLOCKING, 0);
        final_logits_shard();
        profile::stage(TT_PROFILE_LOGITS);
    }
}

/// Even layers attend a sliding window, odd ones every position so far.
pub const fn is_sliding(layer: u32) -> bool {
    layer & 1 == 0
}

/// The first position layer `layer` attends at `position`.
pub const fn first_token(layer: u32, position: u32) -> u32 {
    if is_sliding(layer) && position + 1 > TT_GPT_OSS_SLIDING_WINDOW {
        position + 1 - TT_GPT_OSS_SLIDING_WINDOW
    } else {
        0
    }
}

/// Layer `index`'s descriptor (the host wrote them all).
fn layer_desc(index: u32) -> &'static LayerDesc {
    LayerDesc::at(TT_LAYER_DESC_L1_ADDR + index * TT_LAYER_DESC_BYTES)
}

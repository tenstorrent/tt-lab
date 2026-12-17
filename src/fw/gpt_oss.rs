// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

//! gpt-oss, top down: what the firmware computes for the host's two commands, a decode step (one token) and a
//! prefill (a batch of prompt tokens), in order. Every layer is attention, then the mixture of experts (MoE), each
//! with its norm first and its output added to the residual; after the last layer, the output norm and the logits.
//! The stages themselves are in attention.rs, moe.rs and `norm` below (prefill's batched halves in prefill.rs); a
//! shard computes its slice of each and the shards gather what the next stage needs (mesh.rs).
use core::sync::atomic::Ordering::Relaxed;

use crate::attention::{self, FULL_CACHE_MASK, RING_CACHE_MASK};
use crate::constants::*;
use crate::gpt_oss::vocab::{final_logits_shard, host_ref, load_token_embedding};
use crate::hw::rd32;
use crate::layout::{BATCH_ROWS, LayerDesc};
use crate::mesh::noc::{self, id};
use crate::mesh::{self, PEERS, SHARDS, residual_first};
use crate::moe;
use crate::prefill::passes;
use crate::prefill::{self, Batches, residual_stage, slot_bytes};
use crate::profile;

/// A decode step: token `token_index` at `position` through `layer_count` layers; with TT_TOKEN_FLAG_LOGITS, its
/// logits.
pub fn token(token_index: u32, position: u32, layer_count: u32, flags: u32) {
    let rope = host_ref(TT_L1_ROPE_COORD_ADDR, TT_L1_ROPE_SRC_ADDR);
    // The position's RoPE tables, read under the embedding's ID: its wait covers both.
    noc::read_async(
        id::BLOCKING,
        rope.coord,
        rope.addr + position * TT_PREFILL_ROPE_BYTES,
        TT_ROPE_COS_L1_ADDR,
        TT_PREFILL_ROPE_BYTES,
    );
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
    let batch = BATCH_ROWS;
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
    // Every layer: attention for the tokens a batch of BATCH_ROWS at a time, then the MoE half for all of them.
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
    // The last token's residual slice back from its slot, where the host's --check reads it (as after a token command),
    // then with TT_TOKEN_FLAG_LOGITS the output norm and the LM head.
    let slot = residual_stage(count - 1);
    noc::wait_id(id::BLOCKING, 0); // the last row's slot is saved
    noc::read_async(id::BLOCKING, slot.coord, slot.addr, owned, slot_bytes());
    noc::wait_id(id::BLOCKING, 0);
    if flags & TT_TOKEN_FLAG_LOGITS != 0 {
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

pub mod vocab {
    //! The vocabulary's two ends: a token's embedding row into the residual, and the output norm and the LM head's
    //! logits.
    use crate::constants::*;
    use crate::gpt_oss::norm;
    use crate::hw::{fence, fence_l1, rd32, wr32};
    use crate::matvec::{self, Dram, Next};
    use crate::mesh::noc::{self, id};
    use crate::mesh::{self, SHARDS, residual_elements, residual_first};
    use crate::tensix::{Format, Tensix};

    /// A tensor the host named by a pair of L1 words.
    pub fn host_ref(coord_addr: u32, src_addr: u32) -> Dram {
        Dram { coord: rd32(coord_addr), addr: rd32(src_addr) }
    }

    /// The output norm and this shard's rows of the LM head (an equal run of its row blocks: BF16 weights, FP32
    /// logits), a chunk of logits at a time to the host; each chunk's first strips are read during the norm or the
    /// chunk before it.
    pub fn final_logits_shard() {
        let shard = mesh::shard_index();
        let first_block = TT_LOGITS_ROW_BLOCKS * shard / SHARDS;
        let block_count = TT_LOGITS_ROW_BLOCKS * (shard + 1) / SHARDS - first_block;
        let output_norm = host_ref(TT_L1_TOKEN_OUTPUT_NORM_COORD_ADDR, TT_L1_TOKEN_OUTPUT_NORM_SRC_ADDR);
        let output_weight = host_ref(TT_L1_TOKEN_OUTPUT_WEIGHT_COORD_ADDR, TT_L1_TOKEN_OUTPUT_WEIGHT_SRC_ADDR);
        let logits = host_ref(TT_L1_TOKEN_LOGITS_COORD_ADDR, TT_L1_TOKEN_LOGITS_SRC_ADDR);
        let logits_addr = ((rd32(TT_L1_TOKEN_LOGITS_MID_ADDR) as u64) << 32) | logits.addr as u64;
        const CHUNK_BLOCKS: u32 = (TT_SWIGLU_GATE_L1_ADDR - TT_BF16_MVMUL_OUT_L1_ADDR) / 4 / TT_MVMUL_TILE_DIM;
        const BLOCK_BYTES: u32 = TT_GPT_OSS_DIM / TT_MVMUL_TILE_DIM * TT_MVMUL_BF16_A_TILE_BYTES;
        let end_block = first_block + block_count;
        let mut next = Next { weight: output_weight, blocks: block_count.min(CHUNK_BLOCKS) };
        let mut ahead = norm::rms_norm_to_bf16(
            TT_MOE_RESIDUAL_L1_ADDR,
            output_norm,
            TT_MVMUL_B_L1_ADDR,
            TT_RMS_SCALAR_L1_ADDR,
            Some(&next),
            false,
            TT_RMS_WEIGHT_L1_ADDR,
        );
        let mut t = Tensix::assume_idle();
        let mut m = t.bf16_matvec(Format::Fp32, false);
        let mut block = first_block;
        while block < end_block {
            let (weight, blocks) = (next.weight, next.blocks);
            let next_block = block + blocks;
            next.weight = next.weight.offset(blocks * BLOCK_BYTES);
            next.blocks = (end_block - next_block).min(CHUNK_BLOCKS);
            ahead = matvec::blocks_dram(
                &mut m,
                weight,
                TT_BF16_MVMUL_OUT_L1_ADDR,
                TT_GPT_OSS_DIM,
                0,
                blocks,
                TT_MVMUL_B_L1_ADDR,
                TT_MVMUL_TILE_DIM * 4,
                ahead,
                if next.blocks != 0 { Some(&next) } else { None },
            );
            noc::write_wide_async(
                logits.coord,
                logits_addr + (block * TT_MVMUL_TILE_DIM * 4) as u64,
                TT_BF16_MVMUL_OUT_L1_ADDR,
                blocks * TT_MVMUL_TILE_DIM * 4,
            );
            noc::wait_id(id::BLOCKING, 0);
            block += CHUNK_BLOCKS;
        }
    }

    /// Elements first..first + elements of the token's BF16 embedding row into L1 (complete when it returns): from host
    /// memory across chips, else from this mapping's DRAM stripes.
    fn embedding_read(token: u32, first: u32, elements: u32) {
        let dst = TT_RMS_WEIGHT_L1_ADDR + first * 2;
        if SHARDS > TT_MAX_SHARDS {
            let base = rd32(TT_L1_EMBEDDING_DMA_ADDR) as u64 | ((rd32(TT_L1_EMBEDDING_DMA_ADDR + 4) as u64) << 32);
            let address = base + (token as u64 * TT_GPT_OSS_DIM as u64 + first as u64) * 2;
            noc::READ.wr(noc::TARG_ADDR_MID, (address >> 32) as u32);
            noc::read_async(id::BLOCKING, noc::PCIE_COORD, address as u32, dst, elements * 2);
            noc::wait_id(id::BLOCKING, 0);
            noc::READ.wr(noc::TARG_ADDR_MID, 0);
        } else {
            const ROWS_PER_STRIPE: u32 = TT_GPT_OSS_VOCAB / SHARDS;
            let stripe = TT_L1_EMBEDDING_STRIPE_ADDR + token / ROWS_PER_STRIPE * 8;
            let embeddings = host_ref(stripe, stripe + 4);
            let offset = (token % ROWS_PER_STRIPE) * TT_GPT_OSS_DIM * 2;
            noc::read_async(id::BLOCKING, embeddings.coord, embeddings.addr + offset + first * 2, dst, elements * 2);
            noc::wait_id(id::BLOCKING, 0);
        }
    }

    /// This shard's slice of the token's embedding, widened into the FP32 residual, which the layers read and update.
    pub fn load_token_embedding(token: u32) {
        let shard = mesh::shard_index();
        let first = residual_first(shard, SHARDS);
        let elements = residual_elements(shard, SHARDS);
        embedding_read(token, first, elements);
        fence();
        // Two values a word: a BF16 is its FP32's high half, and a slice is whole blocks. Pointer-style (one compare on
        // the source address): an index would stay a third induction variable beside the two addresses.
        let (mut input, end, mut residual) = (
            TT_RMS_WEIGHT_L1_ADDR + first * 2,
            TT_RMS_WEIGHT_L1_ADDR + (first + elements) * 2,
            TT_MOE_RESIDUAL_L1_ADDR + first * 4,
        );
        while input != end {
            let pair = rd32(input);
            wr32(residual, pair << 16);
            wr32(residual + 4, pair & 0xFFFF_0000);
            input += 4;
            residual += 8;
        }
        fence_l1(); // prefill's slot write (NoC) and decode's norm (unpacker) read the residual
    }
}

pub mod norm {
    //! RMS norm to a BF16 vector: the SFPU sums the squares of this shard's slice (64 lane partials, then one), the
    //! shards share their sums, and the SFPU scales each element by its weight and 1/rms. Within one chip each shard
    //! normalizes its own slice and the slices are gathered; across chips each shard normalizes the whole vector (one
    //! exchange of the input instead of a second exchange of the output). A one-chip prefill row gathered whole on its
    //! owner is normalized there alone, the sums taken slice by slice in the peers' order, so its bits are decode's.
    use crate::constants::*;
    use crate::hw::{fence, fence_l1, fma, rsqrt_approx};
    use crate::matvec::{self, Ahead, Dram, Next};
    use crate::mesh::noc::{self, id};
    use crate::mesh::{self, PEERS, SHARDS, residual_elements, residual_first};
    use crate::sfpu;
    use crate::tensix::{Arena, Bf16, Buf, DstHigh, DstLow, Fp32, Tensix, View, ViewMut};

    /// Replay slots the setup records (hw_init): the squares body, then the weight scaling body.
    pub const SQUARES_REPLAY: u32 = 0;
    pub const SCALE_WEIGHT_REPLAY: u32 = SQUARES_REPLAY + sfpu::SFPU_SQUARES_BODY_INSTRUCTION_COUNT;

    /// The norm's L1: its input (decode's residual, or a prefill row), the DRAM weight's copy, its output, where the
    /// peers' sums gather, and the SFPU's partial sum.
    pub struct NormL1<'p> {
        input: Buf<'p, Fp32>,
        weight: Buf<'p, Fp32>,
        output: Buf<'p, Bf16>,
        scalars: Buf<'p, Fp32>,
        partials: Buf<'p, Fp32>,
    }

    impl<'p> NormL1<'p> {
        pub fn at(arena: &'p mut Arena, input: u32, weight: u32, output: u32, scalars: u32) -> Self {
            let l1 = arena.enter();
            NormL1 {
                input: l1.fp32(input, TT_GPT_OSS_DIM),
                weight: l1.fp32(weight, TT_GPT_OSS_DIM),
                output: l1.bf16(output, TT_GPT_OSS_DIM),
                scalars: l1.fp32(scalars, PEERS),
                partials: l1.fp32(TT_RMS_PARTIAL_L1_ADDR, TT_RMS_PARTIALS),
            }
        }
    }

    /// The sum of `x`'s squares.
    fn sum_of_squares(t: &mut Tensix, x: View<'_, Fp32>, partials: &mut Buf<'_, Fp32>) -> f32 {
        const { assert!(TT_RMS_PARTIALS == 64 && TT_GPT_OSS_DIM.div_ceil(64) <= 64) };
        let whole_blocks = x.len() / TT_RMS_PARTIALS;
        let tail = x.len() % TT_RMS_PARTIALS;
        let mut s = t.sfpu::<Fp32>();
        let rows = s.unpack(x, DstLow);
        let sums = s.sfpu_on(rows);
        sfpu::sfpu_squares_zero_body();
        for _ in 0..whole_blocks {
            s.replay::<SQUARES_REPLAY, { sfpu::SFPU_SQUARES_BODY_INSTRUCTION_COUNT }>();
        }
        if tail != 0 {
            s.tail_test(tail);
            sfpu::sfpu_squares_tail_body();
        }
        sfpu::sfpu_squares_reduce_body();
        s.pack_block(sums, partials.all_mut()).wait_fenced();
        partials.get(0)
    }

    /// `x` times `weight` times `scale`, as BF16 in `out`.
    fn scale_to_bf16(t: &mut Tensix, x: View<'_, Fp32>, weight: View<'_, Fp32>, out: ViewMut<'_, Bf16>, scale: f32) {
        const {
            assert!((TT_RMS_WEIGHT_L1_ADDR - TT_MOE_RESIDUAL_L1_ADDR) % (64 * 4) == 0);
            assert!((TT_RMS_WEIGHT_L1_ADDR - TT_MOE_RESIDUAL_L1_ADDR) / (64 * 4) + TT_GPT_OSS_DIM.div_ceil(64) <= 256);
            assert!(TT_GPT_OSS_DIM.div_ceil(64) <= 64); // each array fits in half of FP32 Dst
            assert!(TT_DIM_ROW_BLOCKS / TT_MAX_GLOBAL_SHARDS >= 4); // every shard owns at least 64 values
        };
        let blocks = x.len().div_ceil(64);
        let mut s = t.sfpu::<Bf16>();
        let x_rows = s.unpack(x, DstLow);
        let weight_rows = s.unpack(weight, DstHigh);
        sfpu::sfpu_scale_weight_setup(scale.to_bits());
        let scaled = s.sfpu_on_both(x_rows, weight_rows);
        for _ in 0..blocks {
            s.replay::<SCALE_WEIGHT_REPLAY, { sfpu::SFPU_SCALE_WEIGHT_BODY_INSTRUCTION_COUNT }>();
        }
        s.pack_vector(scaled, out).wait();
        s.rewind_dst();
    }

    /// The norm of `l1.input` with the DRAM weight `weight`, as BF16 in `l1.output`. `l1.scalars`: where the peers'
    /// sums gather (back-to-back norms alternate two arrays: a peer can be one norm ahead, not two). `next`: a BF16
    /// matvec over the result, whose first strips are read during the gathers. `gathered`: the caller gathered the
    /// whole input here already (across chips, or a one-chip prefill row on its owner). Returns `next`'s strips in
    /// flight.
    fn rms_norm(t: &mut Tensix, l1: &mut NormL1<'_>, weight: Dram, next: Option<&Next>, gathered: bool) -> Ahead {
        let shard = mesh::shard_index();
        let local = mesh::peer_index();
        let multichip = SHARDS > PEERS;
        // Gathered on one chip: this tile holds the whole row and takes each peer's sum itself, in the peers' order.
        let whole = multichip || gathered;
        let (first, elements) =
            if whole { (0, TT_GPT_OSS_DIM) } else { (residual_first(local, PEERS), residual_elements(local, PEERS)) };
        const { assert!(TT_GPT_OSS_DIM * 4 <= TT_PCIE_STAGE_BYTES) };
        // The weight read stays out of the gathers' ID 0 waits.
        noc::read_async(id::SECOND, weight.coord, weight.addr + first * 4, l1.weight.addr() + first * 4, elements * 4);
        let ahead = next.map_or(Ahead::default(), |next| matvec::bf16_read_ahead(next, TT_GPT_OSS_DIM));
        if multichip && !gathered {
            let chip_first = shard - local;
            let chip_begin = residual_first(chip_first, SHARDS);
            let chip_end = residual_first(chip_first + PEERS, SHARDS);
            mesh::allgather(l1.input.addr(), residual_first(shard, SHARDS) * 4, residual_elements(shard, SHARDS) * 4);
            mesh::exchange_across_chips(l1.input.addr(), chip_begin * 4, (chip_end - chip_begin) * 4, 0, 1);
        }
        let mut sum = if whole && !multichip {
            let mut sum = 0.0;
            for peer in 0..PEERS {
                let x = l1.input.at(residual_first(peer, PEERS), residual_elements(peer, PEERS));
                sum += sum_of_squares(t, x, &mut l1.partials);
            }
            sum
        } else {
            sum_of_squares(t, l1.input.at(first, elements), &mut l1.partials)
        };
        if !whole {
            l1.scalars.set(local, sum);
            fence_l1();
            mesh::allgather(l1.scalars.addr(), local * 4, 4);
            fence();
            sum = 0.0;
            for peer in 0..PEERS {
                sum += l1.scalars.get(peer);
            }
        }
        const INV_DIM: f32 = 1.0 / TT_GPT_OSS_DIM as f32;
        let scale = rsqrt_approx(fma(sum, INV_DIM, 1.0e-5)); // mean + epsilon, rounded once
        noc::wait_id(id::SECOND, 0);
        let out = l1.output.at_mut(first, elements);
        scale_to_bf16(t, l1.input.at(first, elements), l1.weight.at(first, elements), out, scale);
        if !whole {
            mesh::allgather(l1.output.addr(), first * 2, elements * 2);
        }
        ahead
    }

    /// rms_norm at the callers' addresses (`weight_l1`: where the weight is read to), until they hold the buffers and
    /// the Tensix as values.
    pub fn rms_norm_to_bf16(
        input: u32,
        weight: Dram,
        output: u32,
        scalars: u32,
        next: Option<&Next>,
        gathered: bool,
        weight_l1: u32,
    ) -> Ahead {
        let mut arena = Arena::assume();
        let mut l1 = NormL1::at(&mut arena, input, weight_l1, output, scalars);
        rms_norm(&mut Tensix::assume_idle(), &mut l1, weight, next, gathered)
    }
}

// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

//! The vocabulary's two ends: a token's embedding row into the residual, and the output norm and the LM head's logits.
use crate::constants::*;
use crate::hw::{bf16_to_f32, fence, fence_l1, rd16, rd32, wrf};
use crate::matvec::{self, Dram, Next};
use crate::mesh::{self, SHARDS, residual_elements, residual_first};
use crate::noc::{self, id};
use crate::norm;
use crate::tensix::{Format, Tensix};

/// A tensor the host named by a pair of L1 words.
pub fn host_ref(coord_addr: u32, src_addr: u32) -> Dram {
    Dram { coord: rd32(coord_addr), addr: rd32(src_addr) }
}

/// The output norm and this shard's rows of the LM head (an equal run of its row blocks: BF16 weights, FP32 logits),
/// a chunk of logits at a time to the host; each chunk's first strips are read during the norm or the chunk before
/// it.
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
    let mut ahead = norm::rms_norm_to_bf16(TT_MOE_RESIDUAL_L1_ADDR, output_norm, TT_MVMUL_B_L1_ADDR,
                                           TT_RMS_SCALAR_L1_ADDR, Some(&next), false, TT_RMS_WEIGHT_L1_ADDR);
    let mut t = Tensix::assume_idle();
    let mut m = t.bf16_matvec(Format::Fp32, false);
    let mut block = first_block;
    while block < end_block {
        let (weight, blocks) = (next.weight, next.blocks);
        let next_block = block + blocks;
        next.weight = next.weight.offset(blocks * BLOCK_BYTES);
        next.blocks = (end_block - next_block).min(CHUNK_BLOCKS);
        ahead = matvec::blocks_dram(&mut m, weight, TT_BF16_MVMUL_OUT_L1_ADDR, TT_GPT_OSS_DIM, 0, blocks,
                                    TT_MVMUL_B_L1_ADDR, TT_MVMUL_TILE_DIM * 4, ahead,
                                    if next.blocks != 0 { Some(&next) } else { None });
        noc::write_wide_async(logits.coord, logits_addr + (block * TT_MVMUL_TILE_DIM * 4) as u64,
                              TT_BF16_MVMUL_OUT_L1_ADDR, blocks * TT_MVMUL_TILE_DIM * 4);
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
    // Pointer-style (one compare on the source address): an index would stay a third induction variable beside the
    // two addresses.
    let (mut input, end, mut residual) =
        (TT_RMS_WEIGHT_L1_ADDR + first * 2, TT_RMS_WEIGHT_L1_ADDR + (first + elements) * 2, TT_MOE_RESIDUAL_L1_ADDR + first * 4);
    while input != end {
        wrf(residual, bf16_to_f32(rd16(input)));
        input += 2;
        residual += 4;
    }
    fence_l1(); // prefill's slot write (NoC) and decode's norm (unpacker) read the residual
}


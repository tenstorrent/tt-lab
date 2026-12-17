// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

//! The MoE block in decode: the residual add, the post-attention norm, the router and its top four, each selected
//! expert's gate and up matvecs and SwiGLU on this shard's slice of the hidden dimension, the hidden vectors gathered,
//! each expert's down rows of this shard's residual slice, and their weighted sum added onto the residual.
use crate::constants::*;
use crate::gpt_oss::norm;
use crate::hw::{exp_approx, fence, recip_approx};
use crate::isa::*;
use crate::layout::LayerDesc;
use crate::matvec::{self, Ahead, Dram, Next};
use crate::mesh::noc::id;
use crate::mesh::{self, PEERS, SHARDS, hidden_block_bound, residual_block_bound, residual_elements, residual_first};
use crate::profile;
use crate::sfpu;
use crate::tensix::*;

pub const EXPERTS: u32 = if cfg!(feature = "experts128") { 128 } else { 32 };
const _: () = assert!(EXPERTS < 0xFF); // an exchange's tag is an expert + 1

/// SwiGLU over this shard's blocks first_block.. of the gate (at `gate_base`) and up arrays: elementwise, so no
/// gather. Boundary groups compute stale values outside the slice; the packer writes only the owned rows, block b's
/// at output_base + b * row_bytes (unless row_bytes is 32, the caller sets the packer's destination Y stride, cfg 14,
/// to it). Prefill's gate and up may hold two rows' values (rows 0..3 of each tile the first's, 4..7 the second's):
/// with `quarters` 2 the second's output goes 32 bytes after the first's.
pub fn swiglu_blocks(
    output_base: u32,
    first_block: u32,
    block_count: u32,
    gate_base: u32,
    quarters: u32,
    row_bytes: u32,
) {
    const UP_Z: u32 = (TT_SWIGLU_UP_L1_ADDR - TT_SWIGLU_GATE_L1_ADDR) / TT_SWIGLU_TILE_BYTES;
    const { assert!((TT_SWIGLU_UP_L1_ADDR - TT_SWIGLU_GATE_L1_ADDR) % TT_SWIGLU_TILE_BYTES == 0) };
    const { assert!(UP_Z + TT_MOE_BLOCKS <= 256 && TT_SWIGLU_TILE_BYTES == 16 * 16 * 2) };
    let end_block = first_block + block_count;
    let mut t = Tensix::assume_idle();
    let mut j = t.swiglu_tiles(gate_base);
    let mut group = first_block / 4;
    while group * 4 < end_block {
        let group_first = group * 4;
        let owned_first = group_first.max(first_block);
        let owned_end = (group_first + 4).min(end_block);
        let rows = owned_end - owned_first;
        let output = output_base + owned_first * row_bytes;
        j.pack_at(output, owned_first - group_first);
        j.zero_dst();
        // Gate above up/output in Dst; the exponential needs all eight LRegs.
        let gate = j.unpack(group);
        let up = j.unpack(UP_Z + group);
        let gate = j.to_dst(gate, DstRow::<16>);
        let up = j.to_dst(up, DstRow::<0>);
        let out = j.sfpu_on_both(up, gate);
        sfpu::sfpu_swiglu_body::<0>();
        sfpu::sfpu_swiglu_body::<2>();
        if quarters > 1 {
            sfpu::sfpu_swiglu_body::<4>();
            sfpu::sfpu_swiglu_body::<6>();
        }
        let out = if row_bytes == 32 { j.pack_rows(out, rows) } else { j.pack_rows_strided(out, rows) };
        if quarters > 1 {
            j.pack_at(output + 32, 4 + owned_first - group_first);
            let _ = if row_bytes == 32 { j.pack_rows(out, rows) } else { j.pack_rows_strided(out, rows) };
        }
        group += 1;
    }
    j.end().wait();
}

/// Where the four experts' down outputs are: decode's tiles at TT_MOE_DOWN4_L1_ADDR (an expert's block b in row b % 4
/// of its tile b / 4), or prefill's BF16 blocks from first_block on, contiguous, the next expert `slice_bytes` on.
#[derive(Clone, Copy)]
pub enum DownOutputs {
    Tiles,
    Slices { base: u32, slice_bytes: u32 },
}

type Sums = InDst<'static, BySfpu, DstRow<0>>;

/// One more expert's tile, weighted by `scale_bits`, onto the SFPU's sums, once the SFPU is done with Dst.
#[inline(always)]
fn add_expert(j: &mut TileJob<'_, Fp32>, tile: InSrcA, sums: Sums, scale_bits: u32) -> Sums {
    let moved = j.to_dst_over(tile, sums);
    let sums = j.sfpu_on(moved);
    sfpu::sfpu_moe_reduce_next_body::<0>(scale_bits);
    sums
}

/// Each row's four experts' down outputs, weighted by its `scale_bits`, added onto blocks first_block.. of its FP32
/// residual (the first row's at `residual`, the next `residual_stride` on) by the packer's FP32 accumulation, in one
/// Tensix job.
pub fn reduce_blocks(
    scale_bits: &[[u32; 4]],
    first_block: u32,
    block_count: u32,
    residual: u32,
    residual_stride: u32,
    outputs: DownOutputs,
) {
    const { assert!(TT_MOE_DOWN4_EXPERT_BYTES == TT_MOE_BLOCKS * TT_SWIGLU_TILE_BYTES && 4 * TT_MOE_BLOCKS <= 256) };
    let end = first_block + block_count;
    let (slices, base, step, row_bytes) = match outputs {
        DownOutputs::Tiles => (false, TT_MOE_DOWN4_L1_ADDR, TT_MOE_BLOCKS, 0),
        DownOutputs::Slices { base, slice_bytes } => (true, base, slice_bytes / 128, 4 * slice_bytes),
    };
    let mut t = Tensix::assume_idle();
    let mut j = t.expert_sum_tiles(base, if slices { 4 } else { 16 });
    for (row, scale_bits) in (0..).zip(scale_bits) {
        if row != 0 {
            j.rebase(base + row * row_bytes); // the row's slices, four slices on
        }
        let residual = residual + row * residual_stride;
        let mut first = first_block;
        while first < end {
            let group = if slices { (first - first_block) / 4 } else { first / 4 };
            let group_first = if slices { first } else { group * 4 };
            let last = (group_first + 4).min(end);
            let rows = last - first;
            if slices {
                j.tile_values(rows * TT_MVMUL_TILE_DIM); // only the slices' blocks
            }
            j.pack_at(residual + first * TT_MVMUL_TILE_DIM * 4, first - group_first);
            j.zero_dst();
            // Each expert's tile through Dst rows 0-7 into the SFPU's sums (LRegs 4 and 5), the next one unpacked while
            // the last is summed.
            let e0 = j.unpack(group);
            let e1 = j.unpack(step + group);
            let moved = j.to_dst(e0, DstRow::<0>);
            let mut sums = j.sfpu_on(moved);
            sfpu::sfpu_moe_reduce_first_body::<0>(scale_bits[0]);
            let e2 = j.unpack(2 * step + group);
            sums = add_expert(&mut j, e1, sums, scale_bits[1]);
            let e3 = j.unpack(3 * step + group);
            sums = add_expert(&mut j, e2, sums, scale_bits[2]);
            sums = add_expert(&mut j, e3, sums, scale_bits[3]);
            sfpu::sfpu_moe_reduce_store_body();
            let _ = j.pack_rows(sums, rows);
            first = last;
        }
    }
    j.end().wait();
}

/// `elements` FP32 values at `src` added onto those at `dst` (the packer's FP32 L1 accumulation).
pub fn add_f32_range(dst: u32, src: u32, elements: u32) {
    const { assert!(TT_GPT_OSS_DIM.div_ceil(64) * 4 <= 256) }; // each unpack within the FP32 input address limit
    let mut arena = Arena::assume();
    let l1 = arena.enter();
    let (mut sum, x) = (l1.fp32(dst, elements), l1.fp32(src, elements));
    let mut t = Tensix::assume_idle();
    let mut a = t.add_f32();
    let rows = a.unpack(x.at(0, elements), DstLow);
    a.add_onto(rows, sum.all_mut()).wait();
}

#[inline(always)]
fn router_swap<const A: u32, const B: u32, const MODE: u32>() {
    tti!(SfpSwap { a: A, b: B, mode: MODE });
    tti!(SfpNop); // two cycles with an explicit NOP, three with the automatic stall
}

#[inline(always)]
fn router_merge4<const MODE: u32>() {
    router_swap::<0, 2, MODE>();
    router_swap::<1, 3, MODE>();
    router_swap::<0, 1, MODE>();
    router_swap::<2, 3, MODE>();
}

/// The top four of EXPERTS FP32 logits at `logits`: the SFPU sorts each column's candidates (values with their
/// indices), then BRISC merges the eight sorted lists of four. Returns (expert, logit) in rank order.
fn router_top4_sfpu(logits: u32) -> ([u32; 4], [f32; 4]) {
    let mut arena = Arena::assume();
    let l1 = arena.enter();
    let (logits, mut sorted) = (l1.fp32(logits, EXPERTS), l1.fp32(TT_SWIGLU_GATE_L1_ADDR, 64));
    let mut t = Tensix::assume_idle();
    let mut s = t.sfpu::<Fp32>();
    let rows = s.unpack_values(logits.at(0, EXPERTS), DstLow);
    let rows = s.sfpu_on(rows);
    tti!(SfpLoad { lreg: 0, format: SfpFormat::Fp32, addr_mod: 0, dst_addr: 0 });
    tti!(SfpLoad { lreg: 1, format: SfpFormat::Fp32, addr_mod: 0, dst_addr: 2 });
    if EXPERTS == 128 {
        tti!(SfpLoad { lreg: 2, format: SfpFormat::Fp32, addr_mod: 0, dst_addr: 4 });
        tti!(SfpLoad { lreg: 3, format: SfpFormat::Fp32, addr_mod: 0, dst_addr: 6 });
    }
    tti!(SfpIAdd { imm: 0, src: 15, dest: 4, mode: IADD_IMM | IADD_CC_NONE });
    tti!(SfpIAdd { imm: 1, src: 4, dest: 5, mode: IADD_IMM | IADD_CC_NONE });
    if EXPERTS == 128 {
        tti!(SfpIAdd { imm: 64, src: 4, dest: 6, mode: IADD_IMM | IADD_CC_NONE });
        tti!(SfpIAdd { imm: 65, src: 4, dest: 7, mode: IADD_IMM | IADD_CC_NONE });
    }
    tti!(SfpConfig { imm: 4, dest: 15, mode: CONFIG_IMM }); // paired value/index swaps; no ordinary index writes until disabled
    if EXPERTS == 128 {
        // Keep and sort four of each sixteen inputs per column; the discarded can't be top four.
        router_swap::<0, 1, SWAP_MIN02_MAX13>();
        router_swap::<2, 3, SWAP_MIN02_MAX13>();
        router_swap::<0, 2, SWAP_MIN02_MAX13>();
        router_swap::<1, 3, SWAP_MIN02_MAX13>();
        router_swap::<1, 2, SWAP_MIN02_MAX13>();
        tti!(SfpTransp);
        router_swap::<0, 1, SWAP_MIN_MAX>();
        router_swap::<2, 3, SWAP_MIN_MAX>();
        tti!(SfpTransp);
        router_merge4::<SWAP_MIN01_MAX23>();
        tti!(SfpTransp);
        router_swap::<0, 2, SWAP_MIN_MAX>();
        tti!(SfpTransp);
        router_merge4::<SWAP_MIN_MAX>();
        tti!(SfpTransp); // 32 candidates into LReg0/4
    } else {
        router_swap::<0, 1, SWAP_MIN02_MAX13>();
        tti!(SfpTransp);
        router_swap::<0, 1, SWAP_MIN_MAX>();
        tti!(SfpTransp);
        router_swap::<0, 1, SWAP_MIN_MAX>();
    }
    tti!(SfpConfig { imm: 0, dest: 15, mode: CONFIG_IMM });
    // INT32 stores keep raw bits (small integer indices too); FP32 packing is an identity.
    tti!(SfpStore { lreg: 0, format: SfpFormat::Int32, addr_mod: 0, dst_addr: 0 });
    if EXPERTS == 128 {
        tti!(SfpStore { lreg: 4, format: SfpFormat::Int32, addr_mod: 0, dst_addr: 2 });
    } else {
        tti!(SfpStore { lreg: 1, format: SfpFormat::Int32, addr_mod: 0, dst_addr: 2 });
        tti!(SfpStore { lreg: 4, format: SfpFormat::Int32, addr_mod: 0, dst_addr: 4 });
        tti!(SfpStore { lreg: 5, format: SfpFormat::Int32, addr_mod: 0, dst_addr: 6 });
    }
    if EXPERTS == 128 {
        s.pack_block(rows, sorted.all_mut()).wait_fenced();
    } else {
        s.pack_pairs(rows, sorted.all_mut()).wait_fenced(); // only the valid halves, values followed by indices
    }
    drop(s);

    // Merge eight sorted four-element lists, replenishing only the winning head.
    let mut position = [0u32; 8];
    let mut head = [0f32; 8];
    unroll8!(C => {
        position[C as usize] = 2 * C;
        head[C as usize] = sorted.get(2 * C);
    });
    let mut expert = [0u32; 4];
    let mut selected = [0f32; 4];
    for rank in 0..4 {
        let mut best = 0;
        let mut value = head[0];
        unroll8!(C => {
            if C != 0 && head[C as usize] > value {
                value = head[C as usize];
                best = C as usize;
            }
        });
        let pos = position[best];
        selected[rank] = value;
        expert[rank] = sorted.bits(pos + if EXPERTS == 128 { 1 } else { 32 });
        if rank != 3 {
            position[best] += if EXPERTS == 128 {
                16
            } else if pos & 1 != 0 {
                15
            } else {
                1
            };
            head[best] = sorted.get(position[best]);
        }
    }
    (expert, selected)
}

/// The top four experts of the logits at `logits` and their softmax weights (as bits, for the SFPU).
pub fn top4(logits: u32) -> ([u32; 4], [u32; 4]) {
    let (expert, selected) = router_top4_sfpu(logits);
    let weights: [f32; 4] = core::array::from_fn(|i| exp_approx(selected[i] - selected[0]));
    let mut sum = 0.0;
    for w in weights {
        sum += w;
    }
    let reciprocal = recip_approx(sum);
    (expert, weights.map(|w| (w * reciprocal).to_bits()))
}

/// Expert e's gate or up rows on one shard: its first row block, its blocks, and the blocks of the shard's lower
/// experts before them in its DRAM stripe. Gate and up rotate their rows among a chip's shards from expert to expert
/// (expert e on local shard l has the rows hidden_block_bound gives local shard (l + e) % peers), so every shard's
/// stripe holds the same number of blocks. (Down can't: its rows are the residual's.)
#[derive(Clone, Copy)]
pub struct ExpertSlice {
    pub first: u32,
    pub count: u32,
    pub offset: u32,
}

/// Shard `shard`'s slice of expert `expert`'s gate or up rows (ExpertSlice, above).
pub const fn expert_hidden_slice(expert: u32, shard: u32, shards: u32, peers: u32) -> ExpertSlice {
    let local = shard % peers;
    let chip_first = shard - local;
    let chip_blocks = hidden_block_bound(chip_first + peers, shards) - hidden_block_bound(chip_first, shards);
    // Blocks of the chip's first n slots, counted around the chip as many times as n goes.
    const fn slots(n: u32, peers: u32, chip_first: u32, chip_blocks: u32, shards: u32) -> u32 {
        n / peers * chip_blocks + hidden_block_bound(chip_first + n % peers, shards)
    }
    let slot = chip_first + (local + expert) % peers;
    let first = hidden_block_bound(slot, shards);
    ExpertSlice {
        first,
        count: hidden_block_bound(slot + 1, shards) - first,
        offset: slots(local + expert, peers, chip_first, chip_blocks, shards)
            - slots(local, peers, chip_first, chip_blocks, shards),
    }
}

/// Each expert's gate and up matvecs and SwiGLU; each reads the next one's first strips while it computes its last
/// (gate, up, the next expert's gate; the last up the first down, across SwiGLU and the hidden gather), so DRAM
/// doesn't idle between them.
fn hidden(desc: &LayerDesc, expert: &[u32; 4], shard: u32) -> Ahead {
    let (gate_weight, gate_bias) = (desc.gate_weight.get(), desc.gate_bias.get());
    let (up_weight, up_bias) = (desc.up_weight.get(), desc.up_bias.get());
    let (down_weight, down_bias) = (desc.down_weight.get(), desc.down_bias.get());
    let down_first = residual_block_bound(shard, SHARDS);
    let down_count = residual_block_bound(shard + 1, SHARDS) - down_first;
    let slice = expert.map(|e| expert_hidden_slice(e, shard, SHARDS, PEERS));
    let gather_offset = slice.map(|s| s.first * TT_MVMUL_TILE_DIM * 2);
    let gather_bytes = slice.map(|s| s.count * TT_MVMUL_TILE_DIM * 2);
    let mut ahead = Ahead::default();

    // Every down bias goes in its own expert's output now (the last layer's reduction has read them); the first up
    // matvec's first strip wait (ID 2) completes them.
    for (i, &e) in expert.iter().enumerate() {
        matvec::bfp8_bias_read(
            down_bias.offset(e * TT_GPT_OSS_DIM * 2),
            TT_MOE_DOWN4_L1_ADDR + i as u32 * TT_MOE_DOWN4_EXPERT_BYTES,
            down_first,
            down_count,
            id::AHEAD,
            TT_SWIGLU_TILE_BYTES,
        );
    }
    for selected in 0..4 {
        let s = slice[selected];
        let weight_offset = s.offset * TT_BFP8_STRIP_BYTES;
        let bias_offset = expert[selected] * TT_GPT_OSS_DIM * 2;
        let up = up_weight.offset(weight_offset);
        let mut t = Tensix::assume_idle();
        let mut m = t.bfp8_matvec();
        // The previous expert's SwiGLU has read the gate array, so its bias goes in now, behind any strips read ahead.
        matvec::bfp8_bias_read(
            gate_bias.offset(bias_offset),
            TT_SWIGLU_GATE_L1_ADDR,
            s.first,
            s.count,
            id::BLOCKING,
            TT_SWIGLU_TILE_BYTES,
        );
        // Up's bias completes with its first strip read ahead (ID 2).
        matvec::bfp8_bias_read(
            up_bias.offset(bias_offset),
            TT_SWIGLU_UP_L1_ADDR,
            s.first,
            s.count,
            id::AHEAD,
            TT_SWIGLU_TILE_BYTES,
        );
        ahead = matvec::blocks_dram(
            &mut m,
            gate_weight.offset(weight_offset),
            TT_SWIGLU_GATE_L1_ADDR,
            TT_GPT_OSS_DIM,
            s.first,
            s.count,
            TT_MVMUL_B_L1_ADDR,
            32,
            ahead,
            Some(&Next { weight: up, blocks: s.count }),
        );
        let next = if selected < 3 {
            let n = slice[selected + 1];
            Next { weight: gate_weight.offset(n.offset * TT_BFP8_STRIP_BYTES), blocks: n.count }
        } else {
            Next { weight: down_weight.offset(expert[0] * down_count * TT_BFP8_STRIP_BYTES), blocks: down_count }
        };
        ahead = matvec::blocks_dram(
            &mut m,
            up,
            TT_SWIGLU_UP_L1_ADDR,
            TT_GPT_OSS_DIM,
            s.first,
            s.count,
            TT_MVMUL_B_L1_ADDR,
            32,
            ahead,
            Some(&next),
        );
        profile::stage(TT_PROFILE_EXPERT);
        swiglu_blocks(
            TT_MOE_HIDDEN_L1_ADDR + selected as u32 * TT_SWIGLU_OUTPUT_BYTES,
            s.first,
            s.count,
            TT_SWIGLU_GATE_L1_ADDR,
            1,
            32,
        );
        profile::stage(TT_PROFILE_SWIGLU);
    }
    mesh::allgather_strided(TT_MOE_HIDDEN_L1_ADDR, TT_SWIGLU_OUTPUT_BYTES, &gather_offset, &gather_bytes, PEERS);
    let chip_first = shard - shard % PEERS;
    let begin = hidden_block_bound(chip_first, SHARDS);
    let end = hidden_block_bound(chip_first + PEERS, SHARDS);
    mesh::exchange_across_chips(
        TT_MOE_HIDDEN_L1_ADDR,
        begin * TT_MVMUL_TILE_DIM * 2,
        (end - begin) * TT_MVMUL_TILE_DIM * 2,
        TT_SWIGLU_OUTPUT_BYTES,
        4,
    );
    ahead
}

/// Each expert's down rows for this shard's residual slice, then their weighted sum onto the residual.
fn down(desc: &LayerDesc, expert: &[u32; 4], scale_bits: &[u32; 4], shard: u32, mut ahead: Ahead) {
    let down_weight = desc.down_weight.get();
    let first_block = residual_block_bound(shard, SHARDS);
    let block_count = residual_block_bound(shard + 1, SHARDS) - first_block;
    let expert_stride = block_count * TT_BFP8_STRIP_BYTES;
    let mut t = Tensix::assume_idle();
    let mut m = t.bfp8_matvec();
    for selected in 0..4 {
        let next = Next {
            weight: if selected < 3 { down_weight.offset(expert[selected + 1] * expert_stride) } else { down_weight },
            blocks: block_count,
        };
        ahead = matvec::blocks_dram(
            &mut m,
            down_weight.offset(expert[selected] * expert_stride),
            TT_MOE_DOWN4_L1_ADDR + selected as u32 * TT_MOE_DOWN4_EXPERT_BYTES,
            TT_GPT_OSS_DIM,
            first_block,
            block_count,
            TT_MOE_HIDDEN_L1_ADDR + selected as u32 * TT_SWIGLU_OUTPUT_BYTES,
            32,
            ahead,
            if selected < 3 { Some(&next) } else { None },
        );
    }
    profile::stage(TT_PROFILE_EXPERT);
    reduce_blocks(&[*scale_bits], first_block, block_count, TT_MOE_RESIDUAL_L1_ADDR, 0, DownOutputs::Tiles);
    profile::stage(TT_PROFILE_RESIDUAL);
}

/// The local peers the router's rows split over (blocks of 16 experts), and this shard's: `rows` logits from byte
/// `offset`, computed by one of `parts` consecutive peers from `first` that gather the logits among them.
pub struct RouterSlice {
    pub rows: u32,
    pub offset: u32,
    pub first: u32,
    pub parts: u32,
}

/// This shard's router slice.
pub fn router_slice() -> RouterSlice {
    let parts = (EXPERTS / TT_MVMUL_TILE_DIM).min(PEERS);
    let rows = EXPERTS / parts;
    let peer = mesh::peer_index();
    RouterSlice { rows, offset: (peer % parts) * rows * 4, first: peer - peer % parts, parts }
}

/// The MoE block of a decode layer, after attention's projection (at TT_MOE_PROJECTED_L1_ADDR).
pub fn moe(post_norm: Dram, desc: &LayerDesc) {
    let shard = mesh::shard_index();
    // This shard's slice of the projection onto the residual.
    let offset = residual_first(shard, SHARDS) * 4;
    let elements = residual_elements(shard, SHARDS);
    add_f32_range(TT_MOE_RESIDUAL_L1_ADDR + offset, TT_MOE_PROJECTED_L1_ADDR + offset, elements);
    profile::stage(TT_PROFILE_RESIDUAL);
    // The router's bias and first strips are read during the norm.
    let router_weight = desc.router_weight.get();
    let slice = router_slice();
    let bias = desc.router_bias.get().offset(slice.offset);
    let output = TT_BF16_MVMUL_OUT_L1_ADDR + slice.offset;
    matvec::bf16_bias_read_ahead(Format::Fp32, bias, slice.rows / TT_MVMUL_TILE_DIM, output);
    let router = Next { weight: router_weight, blocks: slice.rows / TT_MVMUL_TILE_DIM };
    let router_ahead = norm::rms_norm_to_bf16(
        TT_MOE_RESIDUAL_L1_ADDR,
        post_norm,
        TT_MVMUL_B_L1_ADDR,
        TT_RMS_SCALAR_L1_ADDR,
        Some(&router),
        false,
        TT_RMS_WEIGHT_L1_ADDR,
    );
    profile::stage(TT_PROFILE_NORM);
    let _ = matvec::bf16_bias_dram(
        Format::Fp32,
        router_weight,
        bias,
        TT_GPT_OSS_DIM,
        slice.rows / TT_MVMUL_TILE_DIM,
        output,
        TT_MVMUL_B_L1_ADDR,
        router_ahead,
        None,
    );
    if slice.parts > 1 {
        mesh::group_range(TT_BF16_MVMUL_OUT_L1_ADDR, slice.offset, slice.rows * 4, slice.first, slice.parts);
        fence(); // top four reads logits peers wrote
    }
    let (expert, scale_bits) = top4(TT_BF16_MVMUL_OUT_L1_ADDR);
    profile::stage(TT_PROFILE_ROUTER);
    let ahead = hidden(desc, &expert, shard);
    down(desc, &expert, &scale_bits, shard, ahead);
}

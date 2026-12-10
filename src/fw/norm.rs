// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

//! RMS norm to a BF16 vector: the SFPU sums the squares of this shard's slice (64 lane partials, then one), the
//! shards share their sums, and the SFPU scales each element by its weight and 1/rms. Within one chip each shard
//! normalizes its own slice and the slices are gathered; across chips each shard normalizes the whole vector (one
//! exchange of the input instead of a second exchange of the output).
use crate::constants::*;
use crate::hw::{fence, fence_l1, fma, rsqrt_approx};
use crate::matvec::{self, Ahead, Dram, Next};
use crate::mesh::{self, PEERS, SHARDS, residual_elements, residual_first};
use crate::noc::{self, id};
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

/// The norm of `l1.input` with the DRAM weight `weight`, as BF16 in `l1.output`. `l1.scalars`: where the peers' sums
/// gather (back-to-back norms alternate two arrays: a peer can be one norm ahead, not two). `next`: a BF16 matvec over
/// the result, whose first strips are read during the gathers. `gathered`: across chips, the caller gathered the input
/// already. Returns `next`'s strips in flight.
fn rms_norm(t: &mut Tensix, l1: &mut NormL1<'_>, weight: Dram, next: Option<&Next>, gathered: bool) -> Ahead {
    let shard = mesh::shard_index();
    let local = mesh::peer_index();
    let multichip = SHARDS > PEERS;
    let (first, elements) = if multichip {
        (0, TT_GPT_OSS_DIM)
    } else {
        (residual_first(local, PEERS), residual_elements(local, PEERS))
    };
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
    let mut sum = sum_of_squares(t, l1.input.at(first, elements), &mut l1.partials);
    if !multichip {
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
    if !multichip {
        mesh::allgather(l1.output.addr(), first * 2, elements * 2);
    }
    ahead
}

/// rms_norm at the callers' addresses (`weight_l1`: where the weight is read to), until they hold the buffers and the
/// Tensix as values.
pub fn rms_norm_to_bf16(input: u32, weight: Dram, output: u32, scalars: u32, next: Option<&Next>, gathered: bool,
                        weight_l1: u32) -> Ahead {
    let mut arena = Arena::assume();
    let mut l1 = NormL1::at(&mut arena, input, weight_l1, output, scalars);
    rms_norm(&mut Tensix::assume_idle(), &mut l1, weight, next, gathered)
}

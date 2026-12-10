// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

//! Decode's matvecs: one vector against a weight matrix streamed from DRAM a strip (one 16-row block) at a time,
//! through three staging buffers: two strips are in flight while the third is computed. A matvec can start the next
//! one's first two reads (`Ahead`) into its buffers as they come free.
use crate::constants::*;
use crate::noc::{self, id};
use crate::tensix::{Format, Matvec, Tensix};

/// A tensor in a DRAM bank (or any tile's L1): its NoC coordinate and address.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Dram {
    pub coord: u32,
    pub addr: u32,
}

impl Dram {
    pub const fn offset(self, bytes: u32) -> Dram {
        Dram { coord: self.coord, addr: self.addr + bytes }
    }
}

/// Strips read ahead of their matvec, during the matvec before it: up to two, the first in staging buffer `buffer`
/// and the second in the buffer after it, under IDs 2 and 3, so that waits on IDs 0 and 1 in between don't wait for
/// them. A bias read issued with ID 2 before them completes with the first.
#[repr(C)]
#[derive(Clone, Copy, Default)]
#[must_use = "strips read ahead are the next matvec's: pass them to it"]
pub struct Ahead {
    pub buffer: u32,
    pub count: u32,
}

/// The next matvec's weight (same format and width), whose first strips a matvec reads into its staging buffers as
/// they come free after its own last strip.
#[repr(C)]
pub struct Next {
    pub weight: Dram,
    pub blocks: u32,
}

/// `bytes` from `offset` bytes into `weight` to L1 at `stage`, under transaction `id`, in commands of at most
/// TT_NOC_MAX_BULK_BYTES.
#[inline(always)]
pub fn read_strip(weight: Dram, offset: u32, bytes: u32, stage: u32, id: u32) {
    let mut done = 0;
    while done < bytes {
        let count = (bytes - done).min(TT_NOC_MAX_BULK_BYTES);
        noc::read_async(id, weight.coord, weight.addr + offset + done, stage + done, count);
        done += TT_NOC_MAX_BULK_BYTES;
    }
}

/// Blocks first_block.. (block_count of them) of the matvec `m` over `weight` (`columns` wide), the vector at
/// `b_base`. BFP8 outputs go into SwiGLU-layout tiles at `output_base`; BF16 ones `output_block_bytes` apart. Returns
/// the next matvec's strips this one started.
#[allow(clippy::too_many_arguments)]
pub fn blocks_dram(m: &mut Matvec<'_>, weight: Dram, output_base: u32, columns: u32, first_block: u32,
                   block_count: u32, b_base: u32, output_block_bytes: u32, ahead: Ahead, next: Option<&Next>) -> Ahead {
    let weights = m.weights();
    let (bytes, stage_base) = if weights == Format::Bfp8 {
        (TT_BFP8_STRIP_BYTES, TT_BFP8_STAGE_L1_ADDR)
    } else {
        (columns * 32, TT_BF16_STAGE_L1_ADDR)
    };
    let mut buffer = ahead.buffer;
    let mut after = Ahead::default();
    m.begin(b_base);
    // Two strips can be outstanding; the third buffer belongs to compute.
    let mut block = ahead.count;
    while block < 2 && block < block_count {
        let slot = if buffer + block < 3 { buffer + block } else { buffer + block - 3 };
        read_strip(weight, block * bytes, bytes, stage_base + slot * bytes, id::BLOCKING + block);
        block += 1;
    }
    for block in 0..block_count {
        let read_id = id::BLOCKING + (block & 1);
        // The first wait on ID 0 also completes the bias prefetch (and ID 2 a bias read ahead with the strips).
        if block < ahead.count {
            noc::wait_id(id::AHEAD + block, 0);
        }
        if block >= ahead.count || block == 0 {
            noc::wait_id(if block < ahead.count { id::BLOCKING } else { read_id }, 0);
        }
        let spare = if buffer + 2 >= 3 { buffer + 2 - 3 } else { buffer + 2 };
        if block + 2 < block_count {
            read_strip(weight, (block + 2) * bytes, bytes, stage_base + spare * bytes, read_id);
        } else if let Some(next) = next
            && after.count < next.blocks
            && after.count < 2
        {
            if after.count == 0 {
                after.buffer = spare;
            }
            read_strip(next.weight, after.count * bytes, bytes, stage_base + spare * bytes, id::AHEAD + after.count);
            after.count += 1;
        }
        let row = first_block + block;
        let output = if weights == Format::Bfp8 {
            output_base + (row / 4) * TT_SWIGLU_TILE_BYTES + (row & 3) * 32
        } else {
            output_base + block * output_block_bytes
        };
        // Done before BRISC reuses the staging buffer or changes configuration.
        m.block(stage_base + buffer * bytes, output, columns / TT_MVMUL_TILE_DIM).wait();
        buffer += 1;
        if buffer == 3 {
            buffer = 0;
        }
    }
    m.end();
    after
}

/// A BFP8 matvec's bias, into the output tiles its packer accumulates onto (four contiguous blocks a tile, tiles
/// `tile_bytes` apart).
pub fn bfp8_bias_read(bias: Dram, output_base: u32, first_block: u32, block_count: u32, read_id: u32,
                      tile_bytes: u32) {
    let end_block = first_block + block_count;
    let mut block = first_block;
    while block < end_block {
        let run_end = ((block / 4 + 1) * 4).min(end_block);
        let output = output_base + (block / 4) * tile_bytes + (block & 3) * 32;
        noc::read_async(read_id, bias.coord, bias.addr + block * 32, output, (run_end - block) * 32);
        block = run_end;
    }
}

/// A BF16 matvec's first strips (`columns` wide) into staging buffers 0 and 1, while the tile waits on something
/// that doesn't use DRAM (a norm's gathers, attention's output gather).
#[inline(never)]
pub fn bf16_read_ahead(next: &Next, columns: u32) -> Ahead {
    let mut ahead = Ahead::default();
    while ahead.count < 2 && ahead.count < next.blocks {
        read_strip(next.weight, ahead.count * columns * 32, columns * 32,
                   TT_BF16_STAGE_L1_ADDR + ahead.count * columns * 32, id::AHEAD + ahead.count);
        ahead.count += 1;
    }
    ahead
}

const fn output_bytes(output: Format) -> u32 {
    if let Format::Fp32 = output { 4 } else { 2 }
}

/// A BF16 matvec onto its bias (`output` FP32 or BF16). With strips read ahead, the caller read the bias before
/// them, under ID 2.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub fn bf16_bias_dram(output: Format, weight: Dram, bias: Dram, columns: u32, row_blocks: u32, output_base: u32,
                      b_base: u32, ahead: Ahead, next: Option<&Next>) -> Ahead {
    let mut t = Tensix::assume_idle();
    let mut m = t.bf16_matvec(output, true);
    if ahead.count == 0 {
        // The first strip's wait on ID 0 also completes this bias read before packing.
        noc::read_async(id::BLOCKING, bias.coord, bias.addr, output_base,
                        row_blocks * TT_MVMUL_TILE_DIM * output_bytes(output));
    }
    blocks_dram(&mut m, weight, output_base, columns, 0, row_blocks, b_base,
                TT_MVMUL_TILE_DIM * output_bytes(output), ahead, next)
}

#[inline(never)]
pub fn bf16_bias_read_ahead(output: Format, bias: Dram, row_blocks: u32, output_base: u32) {
    noc::read_async(id::AHEAD, bias.coord, bias.addr, output_base, row_blocks * TT_MVMUL_TILE_DIM * output_bytes(output));
}

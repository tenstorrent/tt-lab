// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

//! Decode's matvecs: one vector against a weight matrix streamed from DRAM a strip (one 16-row block) at a time,
//! through three staging buffers: two strips are in flight while the third is computed. A matvec can start the next
//! one's first two reads (`Ahead`) into its buffers as they come free.
use crate::constants::*;
use crate::mesh::noc::{self, id};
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
pub fn blocks_dram(
    m: &mut Matvec<'_>,
    weight: Dram,
    output_base: u32,
    columns: u32,
    first_block: u32,
    block_count: u32,
    b_base: u32,
    output_block_bytes: u32,
    ahead: Ahead,
    next: Option<&Next>,
) -> Ahead {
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
pub fn bfp8_bias_read(bias: Dram, output_base: u32, first_block: u32, block_count: u32, read_id: u32, tile_bytes: u32) {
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
        read_strip(
            next.weight,
            ahead.count * columns * 32,
            columns * 32,
            TT_BF16_STAGE_L1_ADDR + ahead.count * columns * 32,
            id::AHEAD + ahead.count,
        );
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
pub fn bf16_bias_dram(
    output: Format,
    weight: Dram,
    bias: Dram,
    columns: u32,
    row_blocks: u32,
    output_base: u32,
    b_base: u32,
    ahead: Ahead,
    next: Option<&Next>,
) -> Ahead {
    let mut t = Tensix::assume_idle();
    let mut m = t.bf16_matvec(output, true);
    if ahead.count == 0 {
        // The first strip's wait on ID 0 also completes this bias read before packing.
        noc::read_async(
            id::BLOCKING,
            bias.coord,
            bias.addr,
            output_base,
            row_blocks * TT_MVMUL_TILE_DIM * output_bytes(output),
        );
    }
    blocks_dram(
        &mut m,
        weight,
        output_base,
        columns,
        0,
        row_blocks,
        b_base,
        TT_MVMUL_TILE_DIM * output_bytes(output),
        ahead,
        next,
    )
}

#[inline(never)]
pub fn bf16_bias_read_ahead(output: Format, bias: Dram, row_blocks: u32, output_base: u32) {
    noc::read_async(
        id::AHEAD,
        bias.coord,
        bias.addr,
        output_base,
        row_blocks * TT_MVMUL_TILE_DIM * output_bytes(output),
    );
}

pub mod groups {
    //! Token groups: one weight strip against up to TT_MVMUL_ROWS_MAX (32 in an expert pass) tokens' inputs, eight a
    //! group. A group's inputs are BF16 rows interleaved by token: row k of slot s at k * TT_MVMUL_GROUP_ROW_BYTES + s
    //! * 32, so that four K rows of all eight tokens unpack into one SrcB bank and each MVMUL multiplies eight tokens
    //! at once (decode's matvec multiplies one, broadcast). Group g is at input_base + g * columns *
    //! TT_MVMUL_GROUP_ROW_BYTES / 16; token t's outputs go where decode's would, from outputs[t]. Each token's
    //! products, their order and the replica fold are decode's, so its outputs are bit-identical to running it alone. A
    //! slot past the token count holds stale values, which only its own (never packed) outputs read.
    //!
    //! Strip chains (prefill expert passes on three or more tiles of a shard's group): BFP8 strips come from the tile
    //! before in the chain (TT_L1_CHAIN_UP_ADDR; the shard reads them from DRAM) and, unless this tile is the last, go
    //! on to the tile after (TT_L1_CHAIN_DOWN_ADDR). Each link counts the strips it carried and, beside the count, the
    //! receiver's buffer its next strip goes into, each strip the next of the three. The buffer isn't the count % 3:
    //! 2^32 isn't a multiple of 3, so across the count's wrap the two ends would pick different buffers. A strip is
    //! sent on once the tile after has consumed the strip three before (TT_L1_CHAIN_CONSUMED_ADDR); its arrival count
    //! (TT_L1_CHAIN_ARRIVED_ADDR there) follows once the write is acked (ID 0; the shard's chained strip reads use IDs
    //! 2 and 3, so these waits don't wait for them), after this tile's own use of it. On one chip the strips and their
    //! arrival counts go on NoC 1 (CHAIN_NOC1), whose westward hops (the host chains the tiles in that order) share no
    //! link with the DRAM reads on NoC 0 along the row; across chips NoC 1 carries the exchange's posts, and the chain
    //! stays on NoC 0. The consumed counts go back on NoC 0.
    use core::sync::atomic::{AtomicU32, Ordering::Relaxed};

    use crate::constants::*;
    use crate::hw::{At, cfg, push, rd32, wait_reached, wr32};
    use crate::isa::*;
    use crate::matvec::{Ahead, Dram, read_strip};
    use crate::mesh::noc::{self, id};
    use crate::mesh::{PEERS, SHARDS};
    use crate::tensix::{self, *};

    /// A matvec's tokens: their inputs' token groups, and each one's output (a pack base).
    pub struct Tokens<'a> {
        pub input_base: u32,
        pub outputs: &'a [u32],
        /// BFP8 weights: four output blocks a tile this far apart (128: contiguous).
        pub bfp8_tile_bytes: u32,
    }

    impl Tokens<'_> {
        fn count(&self) -> u32 {
            self.outputs.len() as u32
        }

        /// The bytes between consecutive tokens' outputs when they are evenly spaced (and fit the packer's destination
        /// Y stride), else 0. A token's output is then packed one L1 row on from the one before, with no base change
        /// between.
        fn output_stride(&self) -> u32 {
            let o = self.outputs;
            let stride = if o.len() > 1 { o.at(1).wrapping_sub(*o.at(0)) } else { 16 };
            if stride == 0 || stride >= 0x1_0000 || stride % 16 != 0 {
                return 0;
            }
            let mut later = o.iter().skip(1).zip(o.iter().skip(2));
            if later.any(|(&a, &b)| b.wrapping_sub(a) != stride) { 0 } else { stride }
        }
    }

    /// Where a BFP8 matvec's strips come from and go (an expert pass on three or more tiles of a group).
    #[derive(Clone, Copy, PartialEq, Eq)]
    pub enum Chain {
        /// From DRAM, read by this tile.
        Off,
        /// From the tile before (or DRAM, on the shard), on to the tile after.
        On,
        /// From the tile before; this tile ends the chain.
        Last,
    }

    /// The chain's links' counts and their receivers' next buffers: up (what this tile received) and down (what it sent
    /// on). They carry over from pass to pass.
    static UP: AtomicU32 = AtomicU32::new(0);
    static UP_SLOT: AtomicU32 = AtomicU32::new(0);
    static DOWN: AtomicU32 = AtomicU32::new(0);
    static DOWN_SLOT: AtomicU32 = AtomicU32::new(0);

    /// The chain's strips and arrival counts on NoC 1 (one chip).
    const CHAIN_NOC1: bool = SHARDS == PEERS;

    /// A queued write along the chain to the next tile (chain_signal waits for it).
    fn chain_write(coord: u32, addr: u32, src: u32, size: u32) {
        if CHAIN_NOC1 {
            noc::write_noc1(coord, addr, src, size);
        } else {
            noc::write_async(coord, addr, src, size, true);
        }
    }

    /// A word to the next tile of the chain (`next`) or the previous one, from its own source word, once this tile's
    /// writes that way are acked.
    fn chain_signal(next: bool, coord: u32, addr: u32, src: u32, value: u32) {
        if next && CHAIN_NOC1 {
            noc::wait_noc1();
        } else {
            noc::wait_id(id::BLOCKING, 0);
        }
        wr32(src, value);
        while rd32(src) != value {}
        if next {
            chain_write(coord, addr, src, 4);
        } else {
            noc::write_async(coord, addr, src, 4, false);
        }
    }

    /// Blocks first_block.. (block_count of them) of a matvec over `weight` (`columns` wide) for every token: BFP8
    /// outputs into SwiGLU-layout tiles (tokens.bfp8_tile_bytes apart), BF16 ones output_block_bytes apart. `ahead`:
    /// the first strips already read under ID 2 on (into staging buffers ahead.buffer.., as the loop would read them),
    /// the bias with the first (passes::expert_ahead). `chain`: BFP8 strips along the pass's strip chain.
    #[allow(clippy::too_many_arguments)]
    pub fn dram(
        m: &mut Matvec<'_>,
        weight: Dram,
        columns: u32,
        first_block: u32,
        block_count: u32,
        tokens: &Tokens,
        output_block_bytes: u32,
        ahead: Ahead,
        chain: Chain,
    ) {
        let bfp8 = m.weights() == Format::Bfp8;
        let (bytes, stage_base) =
            if bfp8 { (TT_BFP8_STRIP_BYTES, TT_BFP8_STAGE_L1_ADDR) } else { (columns * 32, TT_BF16_STAGE_L1_ADDR) };
        let chained = bfp8 && chain != Chain::Off;
        // The neighbors' coordinates (0: none; the shard has no tile before).
        let up = if chained { rd32(TT_L1_CHAIN_UP_ADDR) } else { 0 };
        let down = if chained && chain != Chain::Last { rd32(TT_L1_CHAIN_DOWN_ADDR) } else { 0 };
        let first_up = UP.load(Relaxed);
        let first_down = DOWN.load(Relaxed);
        let mut buffer = if up != 0 { UP_SLOT.load(Relaxed) } else { ahead.buffer };
        let mut down_slot = DOWN_SLOT.load(Relaxed);
        let stride = tokens.output_stride();
        let mut groups = m.token_groups(tokens.input_base, columns, output_block_bytes, stride, tokens.count());
        // A chain's shard reads its strips under IDs 2 and 3, so the chain's waits for its writes (ID 0) don't wait for
        // them; the bias reads (ID 0) are waited for before the first strip, as ID 0's first wait does otherwise.
        // Strips read ahead continue under the IDs they started on.
        let read_ids = if down != 0 || ahead.count != 0 { id::AHEAD } else { id::BLOCKING };
        let slot = |n: u32| if buffer + n < 3 { buffer + n } else { buffer + n - 3 };
        let mut block = ahead.count;
        while up == 0 && block < 2 && block < block_count {
            read_strip(weight, block * bytes, bytes, stage_base + slot(block) * bytes, read_ids + block);
            block += 1;
        }
        for block in 0..block_count {
            let read_id = read_ids + (block & 1);
            let strip = first_up.wrapping_add(block);
            let sent = first_down.wrapping_add(block);
            if up != 0 {
                wait_reached(TT_L1_CHAIN_ARRIVED_ADDR, strip.wrapping_add(1));
            } else {
                noc::wait_id(read_id, 0);
            }
            if chained && block == 0 && ahead.count == 0 {
                noc::wait_id(id::BLOCKING, 0);
            }
            let spare = if buffer + 2 >= 3 { buffer + 2 - 3 } else { buffer + 2 };
            if down != 0 {
                wait_reached(TT_L1_CHAIN_CONSUMED_ADDR, sent.wrapping_sub(2));
                let src = stage_base + buffer * bytes;
                let dst = stage_base + down_slot * bytes;
                let mut done = 0;
                while done < bytes {
                    chain_write(down, dst + done, src + done, (bytes - done).min(TT_NOC_MAX_BULK_BYTES));
                    done += TT_NOC_MAX_BULK_BYTES;
                }
            }
            if up == 0 && block + 2 < block_count {
                read_strip(weight, (block + 2) * bytes, bytes, stage_base + spare * bytes, read_id);
            }
            let row = first_block + block;
            let output =
                if bfp8 { (row / 4) * tokens.bfp8_tile_bytes + (row & 3) * 32 } else { block * output_block_bytes };
            // Done before BRISC reuses the staging buffer.
            groups.block(stage_base + buffer * bytes, tokens.outputs, output).wait();
            if down != 0 {
                chain_signal(true, down, TT_L1_CHAIN_ARRIVED_ADDR, TT_L1_CHAIN_ARRIVED_SRC_ADDR, sent.wrapping_add(1));
            }
            if up != 0 {
                chain_signal(
                    false,
                    up,
                    TT_L1_CHAIN_CONSUMED_ADDR,
                    TT_L1_CHAIN_CONSUMED_SRC_ADDR,
                    strip.wrapping_add(1),
                );
            }
            buffer = if buffer == 2 { 0 } else { buffer + 1 };
            down_slot = if down_slot == 2 { 0 } else { down_slot + 1 };
        }
        if up != 0 {
            UP.store(first_up.wrapping_add(block_count), Relaxed);
            UP_SLOT.store(buffer, Relaxed);
        }
        if down != 0 {
            DOWN.store(first_down.wrapping_add(block_count), Relaxed);
            DOWN_SLOT.store(down_slot, Relaxed);
        }
        groups.end();
    }

    /// A BF16 vector of `rows` 16-value rows (at most 256) into slot `slot` of a token group, through Dst: an unpack of
    /// the whole vector, then one pack per row, each starting a new L1 row.
    #[inline(never)]
    pub fn store_slot(src: u32, rows: u32, group_base: u32, slot: u32) {
        math_pack_config(Format::Bf16, Format::Bf16, Format::Bf16, false);
        pack_config(false, false, false);
        unpack0_config(Format::Bf16, 64, 1, 0, false, true);
        unpack0_destination(64);
        set_base(Base::Unpack0, src);
        set_base(Base::Pack, group_base + slot * 32);
        pack_source_y_stride(32);
        cfg(14, TT_MVMUL_GROUP_ROW_BYTES << 16); // packer destination Y stride: one group row
        push(SetAdc { adcs: ADC_UNPACK0, channel: Channel::Ch1, dim: Dim::X, value: rows * TT_MVMUL_TILE_DIM - 1 });
        tti!(SetAdc { adcs: ADC_UNPACK0, channel: Channel::Ch0, dim: Dim::Z, value: 0 });
        tti!(SetAdc { adcs: ADC_UNPACK0, channel: Channel::Ch1, dim: Dim::Y, value: 0 });
        tti!(Unpacr::A);
        tti!(StallWait { stall: STALL_PACK, wait: WAIT_UNPACK0 });
        for _ in 0..rows {
            tti!(Pacr { addr_mod: 3, rows: 1, last: true, ..Pacr::ALL }); // next Dst row, next L1 row
        }
        tti!(SetAdcXy { adcs: ADC_PACK, ch1_y: 0, ch1_x: 0, ch0_y: 0, ch0_x: 0, set: CH0_Y | CH1_Y });
        tensix::wait(WAIT_PACK);
        cfg(14, 0);
        unpack0_destination(16); // as the matvecs leave it, which SwiGLU's unpacks rely on
        tti!(SetAdcXx { adcs: ADC_UNPACK0, x_end: 63, x_start: 0 });
    }

    /// Rows first..first + count of the BF16 vectors at `src` into slots 0.. of a token group, the pack continuing at
    /// its current L1 row: each vector into Dst in 8-row chunks, slot s of chunk c at Dst row c * 64 + (s / 4) * 32 +
    /// (s % 4) * 8, then per group row two PACRs that each read that row of four slots, their read interfaces 8 Dst
    /// rows apart.
    fn gather_rows(src: &[u32], first: u32, count: u32) {
        const CHUNK_ROWS: u32 = 64;
        let chunks = count.div_ceil(8);
        tti!(StallWait { stall: STALL_UNPACK, wait: WAIT_PACK }); // the previous rows' packs have read Dst
        for (s, &vector) in (0..).zip(src) {
            // Each vector from its own base (the source ADCs count 256-byte units in 8 bits), once the previous one's
            // unpacks are done with it.
            tti!(StallWait { stall: STALL_THCON, wait: WAIT_UNPACK0 });
            set_base_pipelined(Base::Unpack0, vector + first * 32);
            tti!(SetAdc { adcs: ADC_UNPACK0, channel: Channel::Ch0, dim: Dim::Y, value: 0 });
            push(SetAdc {
                adcs: ADC_UNPACK0,
                channel: Channel::Ch1,
                dim: Dim::Y,
                value: 2 * ((s / 4) * 32 + (s % 4) * 8),
            });
            tti!(SetAdc { adcs: ADC_UNPACK0, channel: Channel::Ch1, dim: Dim::Z, value: 0 });
            for _ in 0..chunks {
                tti!(Unpacr { ch0_y: 1, ch1_z: 1, ..Unpacr::A }); // source Y +1 chunk, destination Z +1
            }
        }
        tti!(StallWait { stall: STALL_PACK, wait: WAIT_UNPACK0 });
        for c in 0..chunks {
            let n = (count - c * 8).min(8);
            push(SetAdc { adcs: ADC_PACK, channel: Channel::Ch0, dim: Dim::Y, value: c * CHUNK_ROWS });
            for j in 0..n {
                // The row's first four slots, then (Dst rows 32 on) its last four, one group row.
                tti!(Pacr { strided: true, rows: 15, ..Pacr::ALL });
                push(SetAdc { adcs: ADC_PACK, channel: Channel::Ch0, dim: Dim::Y, value: c * CHUNK_ROWS + 32 + j });
                tti!(Pacr { addr_mod: 3, strided: true, rows: 15, last: true });
                push(SetAdc { adcs: ADC_PACK, channel: Channel::Ch0, dim: Dim::Y, value: c * CHUNK_ROWS + j + 1 });
            }
        }
    }

    /// The BF16 vectors at `src` (2 or more) of `columns` values into slots 0.. of a token group at group_base, all at
    /// once (gather_rows), up to 96 rows at a time (Dst holds 768 rows of them). A slot past them gets stale Dst rows,
    /// which only its own (unused) outputs read.
    pub fn store_gather(src: &[u32], group_base: u32, columns: u32) {
        let rows = columns / TT_MVMUL_TILE_DIM;
        math_pack_config(Format::Bf16, Format::Bf16, Format::Bf16, false);
        pack_config(false, false, false);
        unpack0_config(Format::Bf16, 128, 1, 0, false, true);
        unpack0_destination(128);
        set_base(Base::Pack, group_base);
        pack_source_y_stride(32);
        cfg(14, TT_MVMUL_GROUP_ROW_BYTES << 16); // packer destination Y stride: one group row
        cfg(57, 64 * 32); // unpack0 destination Z stride: one chunk of Dst rows
        tti!(SetAdcXx { adcs: ADC_UNPACK0, x_end: 127, x_start: 0 });
        tti!(SetAdc { adcs: ADC_PACK, channel: Channel::Ch1, dim: Dim::Y, value: 0 });
        let mut first = 0;
        while first < rows {
            gather_rows(src, first, (rows - first).min(96));
            first += 96;
        }
        tti!(SetAdcXy { adcs: ADC_PACK, ch1_y: 0, ch1_x: 0, ch0_y: 0, ch0_x: 0, set: CH0_Y | CH1_Y });
        tti!(SetAdc { adcs: ADC_UNPACK0, channel: Channel::Ch0, dim: Dim::Y, value: 0 });
        tti!(SetAdc { adcs: ADC_UNPACK0, channel: Channel::Ch1, dim: Dim::Z, value: 0 });
        tti!(SetAdc { adcs: ADC_UNPACK0, channel: Channel::Ch1, dim: Dim::Y, value: 0 });
        tensix::wait(WAIT_PACK);
        cfg(14, 0);
        cfg(57, 0);
        unpack0_destination(16); // as the matvecs leave it, which SwiGLU's unpacks rely on
        tti!(SetAdcXx { adcs: ADC_UNPACK0, x_end: 63, x_start: 0 });
    }
}

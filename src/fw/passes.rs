// SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

//! Prefill's MoE half: the post-attention norms and the router a batch of rows at a time (each norm output into
//! DRAM too), then expert by expert the rows routed to it in passes (each expert's weights read once a pass of up to
//! PASS_ROWS rows, the inputs read back from DRAM a pass ahead), split over the shard's helper tiles by token group
//! (along a strip chain once three or more tiles have rows), then each row's reduction over its four experts in
//! order. Each row's values are exactly decode's MoE block's for its token.
use core::sync::atomic::Ordering::Relaxed;

use crate::attention::{self, helper_coord, prefill_helper_done, prefill_helper_last, prefill_helpers,
                       prefill_partner_send, prefill_partner_wait, prefill_partner_words};
use crate::constants::*;
use crate::groups::{self, Chain, Tokens};
use crate::hw::{At, Rows, Vol, at, cfg, fence, fence_l1, rd32, wr32, div, rem};
use crate::layout::task::{self, Head, Kind, PassFlags, PassTask};
use crate::layout::{CHIP_STRIDE, DOWN_ROWS, GROUPS, INPUT_BYTES, LayerDesc, PASS_ROWS, PREFILL, TILE_ROWS, down_slice,
                    moe_input, pass_set};
use crate::matvec::{self, Ahead, Dram, read_strip};
use crate::mesh::{self, ExchangeOwners, PEERS, SHARDS, hidden_block_bound, residual_block_bound, residual_first};
use crate::moe::{self, DownOutputs, EXPERTS, ExpertSlice, expert_hidden_slice};
use crate::noc::{self, id};
use crate::prefill::{self, Move, inputs_to_groups, norms, norms_ahead, residual_slot, residuals, rows_matvec, stage};
use crate::profile;
use crate::tensix::{Format, Tensix};

/// Where row `row`'s rank `rank` down projection slice goes in the prefill staging in DRAM.
fn down_stage(row: u32, rank: u32) -> u32 {
    TT_PREFILL_MAX_TOKENS * INPUT_BYTES + (row * 4 + rank) * PREFILL.down_bytes
}

/// A MoE row's four experts, then their scales (as bits), in L1.
#[repr(C)]
struct Route {
    expert: [Vol<u32>; 4],
    scale_bits: [Vol<u32>; 4],
}
const _: () = assert!(size_of::<Route>() == TT_PREFILL_ROUTE_BYTES as usize);

fn route(row: u32) -> &'static Route {
    at(TT_PREFILL_ROUTES_L1_ADDR + row * TT_PREFILL_ROUTE_BYTES)
}

/// An entry of the routed order (TT_PREFILL_ORDER_L1_ADDR): expert << 13 | row << 2 | rank, each expert's in row
/// and rank order.
#[derive(Clone, Copy)]
struct Entry(u32);

impl Entry {
    fn new(expert: u32, routed: Routed) -> Entry {
        Entry(expert << 13 | routed.word())
    }

    fn at(i: u32) -> Entry {
        Entry(rd32(TT_PREFILL_ORDER_L1_ADDR + i * 4))
    }

    fn expert(self) -> u32 {
        self.0 >> 13
    }

    fn routed(self) -> Routed {
        Routed { row: self.0 >> 2 & 0x7FF, rank: self.0 & 3 }
    }
}

/// A row of a pass and which of its four experts the pass's is.
#[derive(Clone, Copy, Default)]
struct Routed {
    row: u32,
    rank: u32,
}

impl Routed {
    fn word(self) -> u32 {
        self.row << 2 | self.rank
    }

    fn of(word: u32) -> Routed {
        Routed { row: word >> 2, rank: word & 3 }
    }
}

/// An expert pass: up to PASS_ROWS rows routed to one expert, and the down projection input groups its hidden vectors
/// go to.
struct Pass {
    expert: u32,
    count: u32,
    /// The rows this tile computes (the first): count, or fewer when its helpers take the rest.
    keep: u32,
    group: u32,
    /// Its strips along the group's chain (three or more tiles have rows).
    chain: Chain,
    hidden: ExpertSlice,
    rows: [Routed; PASS_ROWS as usize],
}

impl Pass {
    const EMPTY: Pass = Pass {
        expert: 0,
        count: 0,
        keep: 0,
        group: 0,
        chain: Chain::Off,
        hidden: ExpertSlice { first: 0, count: 0, offset: 0 },
        rows: [Routed { row: 0, rank: 0 }; PASS_ROWS as usize],
    };
}

/// An expert's BFP8 matvec for a pass's rows: its weight strips, its bias (read under each row's output, tile_bytes
/// apart per four blocks), its blocks and each row's output.
struct ExpertMatvec<'a> {
    weight: Dram,
    bias: Dram,
    first_block: u32,
    block_count: u32,
    tile_bytes: u32,
    output: &'a [u32],
}

/// Each row's output address (hidden_matvec, down_matvec fill it; a caller's local, so the matvec record is small).
type Outputs = Rows<u32, { TILE_ROWS as usize }>;

/// The matvec for a pass's `count` rows in its token groups at `group`. `ahead`: its first strips and its bias read
/// ahead (expert_ahead).
fn expert_matvec(m: &ExpertMatvec, group: u32, count: u32, chain: Chain, ahead: u32) {
    let outputs = m.output.upto(count);
    if ahead == 0 {
        for &output in outputs {
            matvec::bfp8_bias_read(m.bias, output, m.first_block, m.block_count, id::BLOCKING, m.tile_bytes);
        }
    }
    let tokens = Tokens { input_base: group, outputs, bfp8_tile_bytes: m.tile_bytes };
    let mut t = Tensix::assume_idle();
    groups::dram(&mut t.bfp8_matvec(), m.weight, TT_GPT_OSS_DIM, m.first_block, m.block_count, &tokens, 32,
                 Ahead { buffer: 0, count: ahead }, chain);
}

fn chip_stage(set: u32) -> u32 {
    if SHARDS > TT_MAX_SHARDS { set + (if prefill_helpers() < 3 { 2 } else { 1 }) * TT_PREFILL_DIM_GROUP_BYTES } else { set }
}

/// Row `row`'s norm output from DRAM into input slot `slot`, under ID 4, which nothing else waits on.
fn read_input(row: u32, slot: u32) {
    let input = stage(row * INPUT_BYTES);
    noc::read_async(id::PASS_INPUTS, input.coord, input.addr, moe_input(slot), INPUT_BYTES);
}

/// With helper tiles a pass's token groups are split over the shard's group, in order: group tile t (0 the shard,
/// 1 + h helper h) computes rows split(count, t) to split(count, t + 1), the first tiles one group more than the rest
/// where they don't divide evenly (so the tiles with rows are the first ones, tiles(count) of them).
fn split(count: u32, tile: u32) -> u32 {
    let tiles = 1 + prefill_helpers();
    let groups = count.div_ceil(8);
    let rest = rem(groups, tiles);
    ((tile * div(groups, tiles) + tile.min(rest)) * 8).min(count)
}

fn tiles(count: u32) -> u32 {
    count.div_ceil(8).min(1 + prefill_helpers())
}

/// The group tile computing group g of a pass of `count` rows: its column (0: the shard), and where the group is in
/// its set at `set`.
fn owner(count: u32, set: u32, g: u32) -> (u32, u32) {
    let mut tile = 0;
    while split(count, tile + 1) <= g * 8 {
        tile += 1;
    }
    let base = set + (g * 8 - split(count, tile)) / 8 * TT_PREFILL_DIM_GROUP_BYTES;
    (if tile != 0 { noc::column(helper_coord(tile - 1)) } else { 0 }, base)
}

/// A pass's gate and up arrays: a part for each two rows, holding only the tiles of this shard's blocks, a part's
/// tile t (of the expert's) at its base + t * tile bytes.
fn gate_part(hidden: &ExpertSlice) -> u32 {
    ((hidden.first + hidden.count - 1) / 4 + 1 - hidden.first / 4) * TT_SWIGLU_TILE_BYTES
}

fn gate_base(hidden: &ExpertSlice) -> u32 {
    TT_SWIGLU_GATE_L1_ADDR - hidden.first / 4 * TT_SWIGLU_TILE_BYTES
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Hidden {
    Up,
    Gate,
}

/// A pass's gate or up matvec (to the first two quarters of a part of the gate or up array for each two rows).
#[inline(never)]
fn hidden_matvec<'a>(desc: &LayerDesc, pass: &Pass, which: Hidden, output: &'a mut Outputs) -> ExpertMatvec<'a> {
    let hidden = &pass.hidden;
    let (weight, bias, array) = match which {
        Hidden::Gate => (&desc.gate_weight, &desc.gate_bias, gate_base(hidden)),
        Hidden::Up => (&desc.up_weight, &desc.up_bias, gate_base(hidden) + TT_SWIGLU_EXPERT_BYTES),
    };
    output.fill(pass.keep, |i| array + i / 2 * gate_part(hidden) + i % 2 * 128);
    ExpertMatvec {
        weight: weight.get().offset(hidden.offset * TT_BFP8_STRIP_BYTES),
        bias: bias.get().offset(pass.expert * TT_GPT_OSS_DIM * 2),
        first_block: hidden.first,
        block_count: hidden.count,
        tile_bytes: TT_SWIGLU_TILE_BYTES,
        output,
    }
}

/// A pass's down matvec: each routed row's slice, contiguous BF16 from the shard's first block on, into the down
/// area.
#[inline(never)]
fn down_matvec<'a>(desc: &LayerDesc, pass: &Pass, output: &'a mut Outputs) -> ExpertMatvec<'a> {
    let shard = mesh::shard_index() % TT_MAX_GLOBAL_SHARDS; // a helper's: its shard's
    let first = residual_block_bound(shard, SHARDS);
    let count = residual_block_bound(shard + 1, SHARDS) - first;
    output.fill(pass.keep, |i| down_slice(i, first) - first * 32);
    ExpertMatvec {
        weight: desc.down_weight.get().offset(pass.expert * count * TT_BFP8_STRIP_BYTES),
        bias: desc.down_bias.get().offset(pass.expert * TT_GPT_OSS_DIM * 2),
        first_block: first,
        block_count: count,
        tile_bytes: 128,
        output,
    }
}

/// A chained pass's next matvec on the shard (the chain's head): its bias and its first two strips read now, under
/// the IDs its loop reads those strips with (groups::dram), while the shard does work that neither uses their buffers
/// nor waits on those IDs. Otherwise every matvec of a pass starts by waiting for its first strip's whole read, and
/// then for its bias. Returns the strips read (none when the pass isn't chained: its strips use IDs 0 and 1, which
/// that work waits on).
#[must_use]
fn expert_ahead(pass: &Pass, m: &ExpertMatvec) -> u32 {
    if pass.chain == Chain::Off {
        return 0;
    }
    for &output in m.output.upto(pass.keep) {
        matvec::bfp8_bias_read(m.bias, output, m.first_block, m.block_count, id::AHEAD, m.tile_bytes);
    }
    let mut count = 0;
    while count < 2 && count < m.block_count {
        read_strip(m.weight, count * TT_BFP8_STRIP_BYTES, TT_BFP8_STRIP_BYTES,
                   TT_BFP8_STAGE_L1_ADDR + count * TT_BFP8_STRIP_BYTES, id::AHEAD + count);
        count += 1;
    }
    count
}

/// A pass: an expert's next rows from entry `first` of the routed order, up to 8 rows a group tile (at least 32
/// rows, at most PASS_ROWS), and this tile's rows' norm outputs from DRAM into input slots 0.. Returns the entry after
/// the pass.
fn read(total: u32, first: u32) -> u32 {
    let tiles_rows = 8 * (1 + prefill_helpers());
    let cap = tiles_rows.max(32).min(PASS_ROWS);
    let expert = Entry::at(first).expert();
    let mut end = first;
    while end < total && end < first + cap && Entry::at(end).expert() == expert {
        end += 1;
    }
    for i in 0..split(end - first, 1) {
        read_input(Entry::at(first + i).routed().row, i);
    }
    end
}

/// A pass's inputs (read's) into its token groups, where the router's consumed groups were.
fn inputs(pass: &Pass) {
    noc::wait_id(id::PASS_INPUTS, 0);
    inputs_to_groups(pass.keep);
}

/// A pass's up and gate over its inputs (to the first two quarters of a part of the up and gate arrays for each two
/// rows, a part holding only the tiles of this shard's blocks), and this shard's slice of their SwiGLU outputs into
/// the pass's down input groups. `ahead`: the first matvec's strips and bias read ahead (expert_ahead).
fn hidden(desc: &LayerDesc, pass: &Pass, ahead: u32) {
    let hidden = &pass.hidden;
    let gate_part = gate_part(hidden);
    let gate_base = gate_base(hidden);
    // A shard's blocks span at most seven tiles (23 blocks at 8 shards).
    const { assert!(TILE_ROWS / 2 * 7 * TT_SWIGLU_TILE_BYTES <= TT_SWIGLU_EXPERT_BYTES) };

    expert_matvec(&hidden_matvec(desc, pass, Hidden::Up, &mut Outputs::new()), GROUPS, pass.keep, pass.chain, ahead);
    expert_matvec(&hidden_matvec(desc, pass, Hidden::Gate, &mut Outputs::new()), GROUPS, pass.keep, pass.chain, 0);
    profile::stage(TT_PROFILE_EXPERT);
    // Two rows a part: both quarters from one unpack, packed straight into their slots of the down input groups.
    const ROW_BYTES: u32 = TT_MVMUL_GROUP_ROW_BYTES;
    cfg(14, ROW_BYTES << 16);
    let mut i = 0;
    while i < pass.keep {
        moe::swiglu_blocks(pass.group + i / 8 * TT_PREFILL_DIM_GROUP_BYTES + i % 8 * 32, hidden.first, hidden.count,
                           gate_base + i / 2 * gate_part, if pass.keep - i > 1 { 2 } else { 1 }, ROW_BYTES);
        i += 2;
    }
    cfg(14, 0);
    profile::stage(TT_PROFILE_SWIGLU);
}

/// This chip's part of a pass's hidden vectors in every local peer's chip stage (one gather; this tile's slices of
/// its own groups copied in first, the helpers' already there), then posted to the other chips (exchange_send, to the
/// pass stage, on NoC 1) and to each group's owner tile (its own column already there). The post goes on NoC 1
/// because the PCIe tile takes it only as fast as its link drains: on NoC 0 these copies and the next pass's writes
/// would wait behind it. On one chip the chip stage is the set and the gather is of this tile's own groups only:
/// each helper gathers its own with the same helper of every peer (partner_task). The groups alternate between two
/// sets by pass, so the next pass's gate, up and SwiGLU run while this exchange is in flight, and this gather's
/// barrier finds every peer, and every peer's helpers, done with the set's last pass (two passes back).
fn send(pass: &Pass) {
    const MAX_GROUPS: usize = (PASS_ROWS / 8) as usize;
    let shard = mesh::shard_index();
    let chip_first = shard - shard % PEERS;
    let chip_begin = hidden_block_bound(chip_first, SHARDS);
    let chip_end = hidden_block_bound(chip_first + PEERS, SHARDS);
    let groups = pass.count.div_ceil(8);
    let stage = chip_stage(pass.group);
    let staged = stage != pass.group;
    let me = noc::own_coord();
    let begin = chip_begin * TT_MVMUL_GROUP_ROW_BYTES;
    let bytes = (chip_end - chip_begin) * TT_MVMUL_GROUP_ROW_BYTES;
    let offset = pass.hidden.first * TT_MVMUL_GROUP_ROW_BYTES - begin;
    let size = pass.hidden.count * TT_MVMUL_GROUP_ROW_BYTES;
    let offsets = [offset; MAX_GROUPS];
    let sizes = [size; MAX_GROUPS];

    for g in 0..groups {
        if staged && g * 8 < pass.keep {
            noc::write_async(me, stage + g * CHIP_STRIDE + offset, pass.group + g * TT_PREFILL_DIM_GROUP_BYTES + offset + begin,
                             size, false);
        }
    }
    noc::wait_id(id::BLOCKING, 0);
    let pieces = if staged { groups } else { pass.keep.div_ceil(8) };
    mesh::allgather_strided(stage, CHIP_STRIDE, offsets.upto(pieces), sizes.upto(pieces), PEERS);
    mesh::EXCHANGE_TAG.store(1 + pass.expert, Relaxed);
    mesh::exchange_send(stage - begin, begin, bytes, CHIP_STRIDE, groups, TT_PREFILL_PASS_STAGE_L1_ADDR, 1);
    mesh::EXCHANGE_TAG.store(0, Relaxed);
    for g in 0..if staged { groups } else { 0 } {
        let (column, base) = owner(pass.count, pass.group, g);
        noc::write_async(if column != 0 { noc::in_column(me, column) } else { me }, base + begin, stage + g * CHIP_STRIDE, bytes,
                         false);
    }
}

/// A pass's exchange finished (its hidden vectors from every shard), then its down projections: each routed row's
/// slice (down_matvec), then to its place in DRAM. `ahead`: its strips and bias read ahead, the previous pass's
/// slices already out of the down area (down()).
fn down_rows(desc: &LayerDesc, pass: &Pass, ahead: u32) {
    noc::wait_id(id::BLOCKING, 0); // the previous pass's slices are out of the down area
    expert_matvec(&down_matvec(desc, pass, &mut Outputs::new()), pass.group, pass.keep, pass.chain, ahead);
    for (i, r) in (0..pass.keep).zip(&pass.rows) {
        let down = stage(down_stage(r.row, r.rank));
        noc::write_async(down.coord, down.addr, PREFILL.down + i * PREFILL.down_bytes, PREFILL.down_bytes, false);
    }
}

/// Helper h's token groups of a pass (split's rows for group tile 1 + h) to it (partner_task): `kind` PassInputs
/// their inputs, gate, up and SwiGLU into its own set (the pass's) and, across chips, its slices into the shard's chip
/// stage; PassDown their down projections once the set holds their whole inputs (on one chip, once the helper has
/// gathered them with the same helper of every local peer). One task at a time a helper: waits for the helper to
/// finish its last. Returns the task's sequence number, or 0 when the helper has no rows in the pass.
#[cold]
fn partner_post(desc: &LayerDesc, kind: Kind, pass: &Pass, helper: u32) -> u32 {
    let first = split(pass.count, 1 + helper);
    let end = split(pass.count, 2 + helper);
    if first == end {
        return 0;
    }
    prefill_partner_words(helper);
    let t: &PassTask = task::block();
    let flags = PassFlags {
        chained: pass.chain != Chain::Off,
        last: 2 + helper == tiles(pass.count),
        second_set: pass.group != PREFILL.down_input,
    };
    t.head.kind.set(flags.word(kind));
    t.head.desc.set(desc.addr());
    t.expert.set(pass.expert);
    t.count.set(end - first);
    t.stage.set(chip_stage(pass.group) + first / 8 * CHIP_STRIDE);
    t.stage_coord.set(rd32(TT_L1_PREFILL_STAGE_COORD_ADDR));
    t.stage_src.set(rd32(TT_L1_PREFILL_STAGE_SRC_ADDR));
    for i in first..end {
        t.rows.at(i - first).set(pass.rows.at(i).word());
    }
    prefill_partner_send(task::PASS_ROWS - 1 + end - first, pass.rows.at(end - 1).word(), 0, 0, helper)
}

/// A pass's exchange finished, then its down projections: this shard's rows here, the other groups' on the helpers.
fn down(desc: &LayerDesc, pass: &Pass) {
    let groups = pass.count.div_ceil(8);
    // The down matvec's bias and first strips under the exchange's finish, once the previous pass's slices are out of
    // the down area.
    noc::wait_id(id::BLOCKING, 0);
    let ahead = expert_ahead(pass, &down_matvec(desc, pass, &mut Outputs::new()));
    let mut tiles = ExchangeOwners { column: [0; TT_PREFILL_PASS_GROUPS_MAX as usize], base: [0; TT_PREFILL_PASS_GROUPS_MAX as usize] };
    for (g, (column, base)) in (0..groups).zip(tiles.column.iter_mut().zip(tiles.base.iter_mut())) {
        (*column, *base) = owner(pass.count, pass.group, g);
    }
    mesh::exchange_finish(pass.group, TT_PREFILL_DIM_GROUP_BYTES, groups, false, TT_PREFILL_PASS_STAGE_L1_ADDR,
                          Some(&tiles), 1);
    noc::wait_id(id::BLOCKING, 0); // this chip's columns are at their owners
    profile::stage(TT_PROFILE_SWIGLU);
    let mut helper = 0;
    while pass.keep < pass.count && helper < prefill_helpers() {
        partner_post(desc, Kind::PassDown, pass, helper);
        helper += 1;
    }
    down_rows(desc, pass, ahead);
    profile::stage(TT_PROFILE_EXPERT);
}

/// A helper's finished task: once its writes are acked, its sequence number to its word of the shard's
/// TT_L1_PREFILL_PARTNER_DONE_ADDR (read back before the NoC reads it).
fn partner_done(worker: u32) {
    noc::wait_id(id::BLOCKING, 0);
    let sequence = task::block::<Head>().sequence.get();
    let done = prefill_helper_done(mesh::shard_index() / TT_MAX_GLOBAL_SHARDS - 1);
    wr32(done, sequence);
    while rd32(done) != sequence {}
    noc::write_async(worker, done, done, 4, false);
    noc::wait_id(id::BLOCKING, 0);
}

/// A helper tile's prefill task from its shard, in its own L1 at the shard's addresses (none in use on a helper
/// during prefill); then its sequence number to its word of the shard's TT_L1_PREFILL_PARTNER_DONE_ADDR.
#[cold]
#[inline(never)]
pub fn partner_task() {
    let shard = mesh::shard_index() % TT_MAX_GLOBAL_SHARDS;
    let worker = rd32(TT_L1_PARTNER_COORD_ADDR);
    let head: &Head = task::block();
    let kind_word = head.kind.get();
    let kind = Kind::of(kind_word);
    match kind {
        Kind::Attention => attention::partner_attention(TT_L1_PREFILL_TASK_ADDR, worker),
        Kind::Kv => prefill::partner_kv(worker),
        // Posted only with a spread cache.
        Kind::Combine if SHARDS > TT_GPT_OSS_KV_HEADS => attention::partner_combine(TT_L1_PREFILL_TASK_ADDR, worker),
        Kind::Combine => {}
        Kind::CombineSpans => attention::partner_combine_spans(TT_L1_PREFILL_TASK_ADDR, worker),
        Kind::PassInputs | Kind::PassDown => pass_task(kind, shard, worker),
    }
    partner_done(worker);
}

/// On a helper: its token groups of an expert pass (partner_post).
fn pass_task(kind: Kind, shard: u32, worker: u32) {
    let t: &PassTask = task::block();
    let desc = LayerDesc::at(t.head.desc.get());
    let flags = PassFlags::of(t.head.kind.get());
    wr32(TT_L1_PREFILL_STAGE_COORD_ADDR, t.stage_coord.get());
    wr32(TT_L1_PREFILL_STAGE_SRC_ADDR, t.stage_src.get());
    let mut pass = Pass::EMPTY;
    pass.expert = t.expert.get();
    pass.count = t.count.get();
    pass.keep = pass.count;
    pass.group = pass_set(flags.second_set as u32);
    pass.chain = flags.chain();
    pass.hidden = expert_hidden_slice(pass.expert, shard, SHARDS, PEERS);
    for (r, word) in pass.rows.iter_mut().zip(&t.rows).take(pass.count as usize) {
        *r = Routed::of(word.get());
    }
    let groups = pass.count.div_ceil(8);
    if kind == Kind::PassInputs {
        for (i, r) in (0..pass.count).zip(&pass.rows) {
            read_input(r.row, i);
        }
        inputs(&pass);
        hidden(desc, &pass, 0);
        let offset = pass.hidden.first * TT_MVMUL_GROUP_ROW_BYTES;
        // Its columns of the chip stage: from the chip's first block on.
        let stage = t.stage.get() + offset - hidden_block_bound(shard - shard % PEERS, SHARDS) * TT_MVMUL_GROUP_ROW_BYTES;
        for g in 0..if SHARDS > PEERS { groups } else { 0 } {
            noc::write_async(worker, stage + g * CHIP_STRIDE, pass.group + g * TT_PREFILL_DIM_GROUP_BYTES + offset,
                             pass.hidden.count * TT_MVMUL_GROUP_ROW_BYTES, false);
        }
    } else {
        if SHARDS == PEERS {
            const MAX_GROUPS: usize = (PASS_ROWS / 8) as usize;
            let offsets = [pass.hidden.first * TT_MVMUL_GROUP_ROW_BYTES; MAX_GROUPS];
            let sizes = [pass.hidden.count * TT_MVMUL_GROUP_ROW_BYTES; MAX_GROUPS];
            mesh::allgather_strided(pass.group, TT_PREFILL_DIM_GROUP_BYTES, offsets.upto(groups), sizes.upto(groups), PEERS);
        }
        down_rows(desc, &pass, 0);
    }
}

/// One layer's MoE half for a prefill command's `count` tokens, after their attention halves.
#[inline(never)]
pub fn moe(desc: &LayerDesc, count: u32) {
    let shard = mesh::shard_index();
    let residual_offset = residual_first(shard, SHARDS) * 4;
    let stage = stage(0);

    let router = moe::router_slice();
    let peer = mesh::peer_index();
    let router_bias = desc.router_bias.get().offset(router.offset);
    let mut posted = false;
    let mut base = 0;
    while base < count {
        let rows = (count - base).min(PREFILL.rows);
        let batch_end = base + rows;
        // Once the attention half's last slots are saved; the load also waits for the previous batch's norm outputs
        // to leave their slots.
        noc::wait_id(id::BLOCKING, 0);
        residuals(base, rows, Move::Load);
        norms(desc.post_attention_norm.get(), rows, posted);
        for row in base..batch_end {
            noc::write_async(stage.coord, stage.addr + row * INPUT_BYTES, moe_input(row - base), INPUT_BYTES, false);
        }
        profile::stage(TT_PROFILE_NORM);
        // These rows' norm outputs into the router's groups.
        inputs_to_groups(rows);
        profile::stage(TT_PROFILE_NORM);
        let mut output = Rows::<u32, { TT_MVMUL_ROWS_MAX as usize }>::new();
        output.fill(rows, |row| PREFILL.router + row * TT_GPT_OSS_MAX_EXPERTS * 4 + router.offset);
        // The next batch's first norm group, under the router.
        posted = batch_end < count && norms_ahead(batch_end, count - batch_end);
        rows_matvec(Format::Fp32, desc.router_weight.get(), router_bias, TT_GPT_OSS_DIM, router.rows / TT_MVMUL_TILE_DIM,
                    output.upto(rows), GROUPS, Ahead::default());
        // Each row's logits to the router group's member that picks its top four (`per` rows each, in order), one
        // barrier, then this member's rows' top fours, sent on to the group; routes are read only after the batches.
        let per = div(rows + router.parts - 1, router.parts);
        let own_first = ((peer - router.first) * per).min(rows);
        let own_end = (own_first + per).min(rows);
        if router.parts > 1 {
            for (row, &logits) in (0..rows).zip(&output) {
                mesh::group_send(logits, 0, router.rows * 4, router.first + div(row, per), 1);
            }
            mesh::group_barrier(router.first, router.parts);
            fence(); // top four reads logits written by chip-local peers
        }
        for row in own_first..own_end {
            let (expert, scale_bits) = moe::top4(output.at(row) - router.offset);
            let r = route(base + row);
            for (word, e) in r.expert.iter().zip(expert) {
                word.set(e);
            }
            for (word, s) in r.scale_bits.iter().zip(scale_bits) {
                word.set(s);
            }
        }
        if router.parts > 1 && own_first < own_end {
            fence_l1(); // the routes are in L1 before the NoC reads them
            mesh::group_send(TT_PREFILL_ROUTES_L1_ADDR, (base + own_first) * TT_PREFILL_ROUTE_BYTES,
                             (own_end - own_first) * TT_PREFILL_ROUTE_BYTES, router.first, router.parts);
        }
        profile::stage(TT_PROFILE_ROUTER);
        base += PREFILL.rows;
    }

    if router.parts > 1 {
        mesh::group_barrier(router.first, router.parts); // every row's route is here
    }

    // The routed rows in expert order, each expert's in row and rank order: a counting sort through each expert's
    // end in the order.
    let expert_end = |expert: u32| TT_PREFILL_EXPERT_END_L1_ADDR + expert * 4;
    for expert in 0..EXPERTS {
        wr32(expert_end(expert), 0);
    }
    for row in 0..count {
        for word in &route(row).expert {
            let end = expert_end(word.get());
            wr32(end, rd32(end) + 1);
        }
    }
    let mut total = 0;
    for expert in 0..EXPERTS {
        total += rd32(expert_end(expert));
        wr32(expert_end(expert), total);
    }
    for row in (0..count).rev() {
        for (rank, word) in (0..4).zip(&route(row).expert).rev() {
            let expert = word.get();
            let end = rd32(expert_end(expert)) - 1;
            wr32(expert_end(expert), end);
            wr32(TT_PREFILL_ORDER_L1_ADDR + end * 4, Entry::new(expert, Routed { row, rank }).0);
        }
    }

    let down_first = residual_block_bound(shard, SHARDS);
    let down_count = residual_block_bound(shard + 1, SHARDS) - down_first;
    // Pass n's down input groups in set n % 2; each pass's down projections run after the next pass's gate, up and
    // SwiGLU, with its exchange in flight between.
    let mut passes = [Pass::EMPTY, Pass::EMPTY];
    noc::wait_id(id::BLOCKING, 0); // the norm outputs are in DRAM, and out of the slots the passes read into
    let mut end = read(total, 0);
    let mut n = 0;
    let mut first = 0;
    while first < total {
        let pass = passes.at_mut(n & 1);
        pass.group = pass_set(n);
        pass.expert = Entry::at(first).expert();
        pass.count = end - first;
        pass.keep = split(pass.count, 1);
        // Two tiles read their strips themselves: the shard's channel feeds two readers, and a chain only adds its lag.
        pass.chain = if tiles(pass.count) > 2 { Chain::On } else { Chain::Off };
        pass.hidden = expert_hidden_slice(pass.expert, shard, SHARDS, PEERS);
        for (i, r) in (0..pass.count).zip(&mut pass.rows) {
            *r = Entry::at(first + i).routed();
        }
        let [even, odd] = &passes;
        let (pass, previous) = if n & 1 == 0 { (even, odd) } else { (odd, even) };
        // The first matvec's bias and first strips under the pass's inputs and posts.
        let ahead = expert_ahead(pass, &hidden_matvec(desc, pass, Hidden::Up, &mut Outputs::new()));
        inputs(pass);
        let mut upper = [0u32; TT_MAX_HELPERS as usize];
        for (helper, sequence) in (0..prefill_helpers()).zip(&mut upper) {
            *sequence = partner_post(desc, Kind::PassInputs, pass, helper);
        }
        first = end;
        if first < total {
            end = read(total, first);
        }
        hidden(desc, pass, ahead);
        if n != 0 {
            down(desc, previous);
        }
        for (helper, &sequence) in (0..prefill_helpers()).zip(&upper) {
            prefill_partner_wait(sequence, helper); // the helpers' groups' SwiGLU outputs are in
        }
        send(pass);
        n += 1;
    }
    down(desc, passes.at((n + 1) & 1));
    for helper in 0..prefill_helpers() {
        prefill_partner_wait(prefill_helper_last(helper), helper); // the helpers' down slices are in DRAM
    }
    // The passes' down input sets overlap the norm scratch, which the peers' next norms write: every local peer is
    // done with its last pass first.
    mesh::barrier();

    for row in 0..count {
        let chunk_row = row % DOWN_ROWS;
        let rows = (count - (row - chunk_row)).min(DOWN_ROWS);
        if chunk_row == 0 {
            // The next rows' slices and residual slots back from DRAM, once the passes' writes (and the last rows'
            // copies and slots) are done.
            noc::wait_id(id::BLOCKING, 0);
            read_strip(stage, down_stage(row, 0), rows * 4 * PREFILL.down_bytes, PREFILL.down, id::BLOCKING);
            residuals(row, rows, Move::Load);
        }
        // The row's four slices, read where they are (the loads above were waited for).
        let scale_bits: [u32; 4] = core::array::from_fn(|i| route(row).scale_bits.at(i as u32).get());
        moe::reduce_blocks(&scale_bits, down_first, down_count, residual_slot(chunk_row) - residual_offset,
                           DownOutputs::Slices { base: down_slice(chunk_row * 4, down_first), slice_bytes: PREFILL.down_bytes });
        if chunk_row + 1 == rows {
            residuals(row - chunk_row, rows, Move::Save);
        }
    }
    profile::stage(TT_PROFILE_RESIDUAL);
}

# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""fwcheck.py's self-test: a latent race, planted protocol bugs, refusals (stdlib unittest).

Usage: python3 test_fwcheck.py SRC GEN [unittest args]
Each case edits the firmware's source in memory (the files on disk are never written) and checks that the replay
fails with the expected message.
"""

import os
import re
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fwcheck  # noqa: E402
from rs_compile import Refusal  # noqa: E402

SRC = GEN = None
DECODE = fwcheck.WORKLOADS['decode with helpers']
PREFILL = fwcheck.WORKLOADS['prefill then decode'][:2]
HOT = fwcheck.WORKLOADS['prefill across the wrap, one hot set of experts']


def edited(edits):
    """A source reader applying (file, old, new) edits; each must apply exactly once."""
    def mutate(path, text):
        name = path.rsplit('/', 1)[-1]
        for file, old, new in edits:
            if file == name:
                if text.count(old) != 1:
                    raise AssertionError(f'{file}: {old!r} occurs {text.count(old)} times')
                text = text.replace(old, new)
        return text
    return mutate


def replay(edits, image='20b_1chip', helpers=1, commands=DECODE, routing='spread'):
    fw = fwcheck.Firmware(SRC, GEN, image, mutate=edited(edits))
    return fw.scenario(image, helpers, commands, routing).errors


class Tests(unittest.TestCase):
    def fails(self, errors, pattern):
        self.assertTrue(any(re.search(pattern, e) for e in errors), errors[:6])

    def refused(self, edits, pattern, image='20b_1chip'):
        with self.assertRaises(Refusal) as cm:
            fwcheck.Firmware(SRC, GEN, image, mutate=edited(edits))
        self.assertRegex(str(cm.exception), pattern)

    # A latent race found while the firmware moved to Rust: the shard's end-of-MoE wait read a sequence array the task send no
    # longer updated, so it waited for nothing; --check passed at 1 and 4 chips. Here, as all-Rust code: the wait
    # reads a copy of the array that nothing writes.
    def test_latent_stale_helper_sequence(self):
        errors = replay([('attention.rs', '''pub fn prefill_helper_last(helper: u32) -> u32 {
    PREFILL_HELPER_SEQUENCE.at(helper).load(Relaxed)
}''', '''static PREFILL_HELPER_SEQUENCE_STALE: [AtomicU32; TT_MAX_HELPERS as usize] =
    [const { AtomicU32::new(0) }; TT_MAX_HELPERS as usize];

pub fn prefill_helper_last(helper: u32) -> u32 {
    PREFILL_HELPER_SEQUENCE_STALE.at(helper).load(Relaxed)
}''')], helpers=3, commands=HOT, routing='hot')
        self.fails(errors, r'race on stage .*partner_task|race on stage .*passes::')

    # Dropped waits.
    def test_gather_without_completion(self):
        errors = replay([('mesh.rs', '''        group_send(base, offset, bytes, first, count);
        peer_writes_wait();''', '''        group_send(base, offset, bytes, first, count);''')])
        self.fails(errors, r'race on .*mesh::group_send')

    def test_decode_helper_not_awaited(self):
        errors = replay([('attention.rs', '        wait_equal(TT_L1_HELPER_DONE_ADDR, sequence);\n', '')],
                        image='20b_4chips')
        self.fails(errors, r'race on ATTENTION_OUTPUT_SAVE|race on .*attention::helper')

    def test_task_before_helper_done(self):
        errors = replay([('attention.rs', '''    wait_equal(prefill_helper_done(helper), PREFILL_HELPER_SEQUENCE.at(helper).load(Relaxed));''',
                          '')], helpers=3, commands=HOT, routing='hot')
        self.fails(errors, r'race on L1_PREFILL_TASK|race on ')

    def test_chain_without_consumed_wait(self):
        errors = replay([('groups.rs', 'wait_reached(TT_L1_CHAIN_CONSUMED_ADDR, sent.wrapping_sub(2));', '')],
                        helpers=7, commands=HOT, routing='hot')
        self.fails(errors, r'race on BFP8_STAGE')

    def test_chain_signal_before_ack(self):
        errors = replay([('groups.rs', '''fn chain_signal(coord: u32, addr: u32, src: u32, value: u32) {
    noc::wait_id(id::BLOCKING, 0);''', '''fn chain_signal(coord: u32, addr: u32, src: u32, value: u32) {''')],
                        helpers=7, commands=HOT, routing='hot')
        self.fails(errors, r'race on')

    def test_skipped_barrier(self):
        errors = replay([('entry.rs', '''        fence();
        mesh::barrier();''', '''        fence();
        if mesh::peer_index() != 5 {
            mesh::barrier();
        }''')])
        self.fails(errors, r'waits forever|deadlock')

    def test_late_go_clear(self):
        # GO cleared after the barrier: the host's next GO can come first (an exact wait's word overwritten).
        errors = replay([('entry.rs', '''        wr32(TT_L1_GO_ADDR, 0);
        fence();
        mesh::barrier();''', '''        fence();
        mesh::barrier();
        wr32(TT_L1_GO_ADDR, 0);''')], commands=PREFILL)
        self.fails(errors, r'race on L1_GO|waits forever')

    def test_exchange_without_credit(self):
        errors = replay([('mesh.rs', '    wait_reached(state.ready.addr(), seq.wrapping_sub(1));\n', '')],
                        image='20b_4chips')
        self.fails(errors, r'race on PCIE_STAGE|race on PCIE_EXCHANGE|awaited')

    def test_cache_row_unawaited(self):
        errors = replay([('attention.rs', '''        write_cache_vector(dram, cache.value_offset, piece_block, row, TT_ATTENTION_VALUE_L1_ADDR);
        noc::wait_id(id::BLOCKING, 0);''', '''        write_cache_vector(dram, cache.value_offset, piece_block, row, TT_ATTENTION_VALUE_L1_ADDR);''')],
                        image='20b_4chips')
        self.fails(errors, r'race on kv')

    def test_partner_done_before_ack(self):
        errors = replay([('passes.rs', '''fn partner_done(worker: u32) {
    noc::wait_id(id::BLOCKING, 0);''', '''fn partner_done(worker: u32) {''')], helpers=3, commands=HOT, routing='hot')
        self.fails(errors, r'race on')

    # Reads ahead: prefill's dense matvecs read their first strips into staging buffers still in use.
    def test_projection_strips_over_attention_outputs(self):
        # One chip: buffer 0 holds the rows' attention outputs until their gather sends them.
        errors = replay([('prefill.rs', 'self.blocks, self.outputs, 1)', 'self.blocks, self.outputs, 0)')],
                        commands=PREFILL)
        self.fails(errors, r'race on SWIGLU_GATE')

    def test_projection_read_ahead_before_next_qkv(self):
        # Across chips: the next batch's Q matvec streams through the same buffers.
        errors = replay([('prefill.rs', '    let ahead = o.read_ahead();\n', ''),
                         ('prefill.rs', '    if let Some((desc, next)) = next_qkv {',
                          '    let ahead = o.read_ahead();\n    if let Some((desc, next)) = next_qkv {')],
                        image='20b_4chips', commands=PREFILL)
        self.fails(errors, r'race on BFP8_STAGE')

    def test_access_outside_map(self):
        # The decode helper's save goes to the first L1 byte past the control block's words.
        errors = replay([('attention.rs', '''        noc::write_async(shard, save, save, TT_ATTENTION_PARTIAL_BYTES, false);''',
                          '''        noc::write_async(shard, 0x13F00, save, TT_ATTENTION_PARTIAL_BYTES, false);''')],
                        image='20b_4chips')
        self.fails(errors, r'outside the L1 map')

    # Off-by-one counters.
    def test_arrival_target_off_by_one(self):
        errors = replay([('mesh.rs', 'let target = rd32(at).wrapping_add(1);', 'let target = rd32(at).wrapping_add(2);')])
        self.fails(errors, r'waits forever|deadlock')

    def test_chain_count_off_by_one(self):
        errors = replay([('groups.rs', 'TT_L1_CHAIN_ARRIVED_SRC_ADDR, sent.wrapping_add(1));',
                          'TT_L1_CHAIN_ARRIVED_SRC_ADDR, sent.wrapping_add(2));')],
                        helpers=7, commands=HOT, routing='hot')
        self.fails(errors, r'counts up by one|race on BFP8_STAGE|waits forever')

    # Swapped NoC targets.
    def test_exchange_credit_to_wrong_chip(self):
        errors = replay([('mesh.rs', 'PcieExchange::far(state.source(), &state.ready)',
                          'PcieExchange::far(state.send(), &state.ready)')], image='20b_4chips')
        self.fails(errors, r'waits forever|deadlock|race on')

    def test_noc_write_source_and_destination_swapped(self):
        errors = replay([('noc.rs', '''    WRITE.wr(TARG_ADDR_LO, src_addr);
    WRITE.wr(RET_ADDR_LO, dst_addr);''', '''    WRITE.wr(TARG_ADDR_LO, dst_addr);
    WRITE.wr(RET_ADDR_LO, src_addr);''')])
        self.assertTrue(errors)

    # Missing fences.
    def test_exchange_span_without_fence_l1(self):
        errors = replay([('mesh.rs', '''    state.out_bytes.set(tag << 24 | bytes);
    fence_l1();''', '''    state.out_bytes.set(tag << 24 | bytes);''')], image='20b_4chips')
        self.fails(errors, r'without a drain')

    def test_norm_scalar_without_fence_l1(self):
        errors = replay([('norm.rs', '''        l1.scalars.set(local, sum);
        fence_l1();''', '''        l1.scalars.set(local, sum);''')])
        self.fails(errors, r'without a drain')

    def test_exchange_finish_without_read_back(self):
        # The sequence can overtake the payload over PCIe without the read through the window.
        errors = replay([('mesh.rs', '''        noc::read_async(id::BLOCKING, state.coord.get(), fence_addr as u32, state.out_offset.addr(), 4);
''', '')], image='20b_4chips')
        self.fails(errors, r'race on PCIE_STAGE|race on ')

    # Refusals: a construct outside the subset, at its file:line.
    def test_refuses_unsafe(self):
        self.refused([('mesh.rs', '''pub fn barrier() {
    group_range(0, 0, 0, 0, PEERS);''', '''pub fn barrier() {
    unsafe { core::ptr::write_volatile(0x1234 as *mut u32, 1) };
    group_range(0, 0, 0, 0, PEERS);''')], r'mesh\.rs:\d+: unsafe outside the trusted layer')

    def test_refuses_trait(self):
        self.refused([('mesh.rs', 'fn is_courier() -> bool {', '''trait Courier {
    fn go(&self);
}

fn is_courier() -> bool {''')], r'mesh\.rs:\d+: trait')

    def test_refuses_macro(self):
        self.refused([('mesh.rs', '    let tag = if bytes != 0 { EXCHANGE_TAG.load(Relaxed) } else { 0xFF };',
                       '    let tag = if matches!(bytes, 0) { 0xFF } else { EXCHANGE_TAG.load(Relaxed) };')],
                     r'mesh\.rs:\d+: macro matches! is outside the subset')

    def test_refuses_question_mark(self):
        self.refused([('mesh.rs', '    let seq = state.sequence.get().wrapping_add(1);',
                       '    let seq = state.sequence.get().checked_add(1)?;')], r'mesh\.rs:\d+: \? is outside the subset')

    def test_refuses_labeled_break(self):
        self.refused([('mesh.rs', '''    for peer in first..first + count {
        if peer != me {
            arrive(peer_coord(peer));''', '''    'peers: for peer in first..first + count {
        if peer != me {
            arrive(peer_coord(peer));''')], r'mesh\.rs:\d+: labels are outside the subset')

    def test_refuses_data_dependent_branch(self):
        # A branch on a value the Tensix produced (the norm's sum) is refused at run time, at its statement.
        errors = replay([('norm.rs', '''    let mut sum = sum_of_squares(t, l1.input.at(first, elements), &mut l1.partials);''',
                          '''    let mut sum = sum_of_squares(t, l1.input.at(first, elements), &mut l1.partials);
    if sum > 1.0 {
        noc::wait_id(id::SECOND, 0);
    }''')])
        self.fails(errors, r'norm\.rs:\d+: a branch on data')

    def test_refuses_branch_on_wall_clock(self):
        # The wall clock is timing: a branch on it (here, a gather's wait skipped once the clock has run on) is
        # refused, not replayed as a branch on 0.
        errors = replay([('mesh.rs', '''        group_send(base, offset, bytes, first, count);
        peer_writes_wait();''', '''        group_send(base, offset, bytes, first, count);
        if crate::hw::wall_clock() < 0x1000_0000 {
            peer_writes_wait();
        }''')])
        self.fails(errors, r'mesh\.rs:\d+: a branch on data')

    # Transaction counts: only a loop until the count is zero waits for an ID's transactions.
    def test_wait_id_leaving_one_in_flight(self):
        errors = replay([('noc.rs', '''    while reg_rd(noc, COUNTER_BASE + (MST_REQS_OUTSTANDING_ID0 + id) * 4) & 0xFF != 0 {}''',
                          '''    while reg_rd(noc, COUNTER_BASE + (MST_REQS_OUTSTANDING_ID0 + id) * 4) & 0xFF > 1 {}''')])
        self.fails(errors, r'noc\.rs:\d+: a wait on transaction ID 0 .* can end with one in flight')

    def test_count_read_is_not_a_wait(self):
        errors = replay([('mesh.rs', '''    WRITE.wait_accepted();
    noc::wait_id(id::BLOCKING, 0);''', '''    WRITE.wait_accepted();
    let _ = noc::reg_rd(0, noc::COUNTER_BASE + (noc::MST_REQS_OUTSTANDING_ID0 + id::BLOCKING) * 4);''')])
        self.fails(errors, r'noc\.rs:\d+: a read of transaction ID 0\'s count outside a wait loop')

    # tensix.rs is Tensix words to the replay: a function there that reaches the NoC or BRISC's memory through a call
    # the checker has no primitive for is refused, not skipped.
    def test_refuses_noc_write_in_tensix_rs(self):
        self.refused([('tensix.rs', '''/// Tensix work in flight: holds its job and every buffer it reads or writes until waited.''',
                       '''/// A queued write to a peer.
pub fn send(coord: u32, addr: u32, src: u32, size: u32) {
    crate::noc::write_async(coord, addr, src, size, true);
}

/// Tensix work in flight: holds its job and every buffer it reads or writes until waited.'''),
                      ('mesh.rs', '''        noc::write_async(coord, addr, src, size, true);''',
                       '''        crate::tensix::send(coord, addr, src, size);''')],
                     r'tensix\.rs:\d+: crate::tensix::send calls noc::write_async')

    def test_refuses_l1_store_in_tensix_rs(self):
        self.refused([('tensix.rs', '''/// Tensix work in flight: holds its job and every buffer it reads or writes until waited.''',
                       '''/// A word at `addr`, set.
pub fn mark(addr: u32, value: u32) {
    crate::hw::at::<crate::hw::Vol<u32>>(addr).set(value);
}

/// Tensix work in flight: holds its job and every buffer it reads or writes until waited.'''),
                      ('norm.rs', '''        l1.scalars.set(local, sum);
        fence_l1();''', '''        crate::tensix::mark(l1.scalars.addr() + local * 4, sum.to_bits());''')],
                     r'tensix\.rs:\d+: crate::tensix::mark calls')

    def test_refuses_wait_in_tensix_drop(self):
        # A drop runs at scope end, on no line the replay compiles: one that waits would be skipped.
        self.refused([('tensix.rs', '''    fn drop(&mut self) {
        tti!(SetAdcXx { adcs: ADC_UNPACK0, x_end: 63, x_start: 0 });''', '''    fn drop(&mut self) {
        wait(WAIT_PACK);
        tti!(SetAdcXx { adcs: ADC_UNPACK0, x_end: 63, x_start: 0 });''')],
                     r'tensix\.rs:\d+: .*SfpuJob::drop touches BRISC memory or waits')

    def test_done_posted_early_and_late(self):
        # The decode helper reports done before its save as well as after: the shard can leave its wait on the first
        # report, so the save races its reads even though the second report follows the save.
        errors = replay([('attention.rs', '''        pass(&cache, rd32(task + 8), GROUP, 1, count, 0, PassScope { quarter, half: 2, ..PassScope::default() });
        noc::write_async(shard, save, save, TT_ATTENTION_PARTIAL_BYTES, false);''',
                          '''        wr32(TT_L1_HELPER_DONE_ADDR, done);
        fence_l1();
        noc::write_async(shard, TT_L1_HELPER_DONE_ADDR, TT_L1_HELPER_DONE_ADDR, 4, false);
        noc::wait_id(id::BLOCKING, 0);
        pass(&cache, rd32(task + 8), GROUP, 1, count, 0, PassScope { quarter, half: 2, ..PassScope::default() });
        noc::write_async(shard, save, save, TT_ATTENTION_PARTIAL_BYTES, false);''')], image='20b_4chips')
        self.fails(errors, r'race on ATTENTION_OUTPUT_SAVE')

    # The typed Tensix jobs' footprints: an unpack reads its view and a pack writes its view until the work is waited.
    def test_norm_weight_unwaited_before_unpack(self):
        errors = replay([('norm.rs', '''    noc::wait_id(id::SECOND, 0);
    let out = l1.output.at_mut(first, elements);''', '''    let out = l1.output.at_mut(first, elements);''')])
        self.fails(errors, r'race on .*norm::rms_norm.*noc::read_async.*norm::scale_to_bf16|race on .*scale_to_bf16.*read_async')

    def test_norm_output_read_under_pack(self):
        # BRISC loads the norm's output (by its address: the types can't see that) while the pack is queued.
        errors = replay([('norm.rs', '''    s.pack_vector(scaled, out).wait();''',
                          '''    let packed = s.pack_vector(scaled, out);
    let _ = crate::hw::rd32(TT_MVMUL_B_L1_ADDR);
    packed.wait();''')])
        self.fails(errors, r'race on MVMUL_B_L1 of shard (\d+): shard \1 [^ ]*scale_to_bf16 .* and shard \1 [^ ]*scale_to_bf16 ')

    def test_norm_output_read_after_unpack_wait(self):
        # A wait for unpacker 0 says nothing about the packer: the output is still being written.
        errors = replay([('norm.rs', '''    s.pack_vector(scaled, out).wait();''',
                          '''    let packed = s.pack_vector(scaled, out);
    crate::tensix::wait(crate::tensix::WAIT_UNPACK0);
    let _ = crate::hw::rd32(TT_MVMUL_B_L1_ADDR);
    packed.wait();''')])
        self.fails(errors, r'race on MVMUL_B_L1 of shard (\d+): shard \1 [^ ]*scale_to_bf16 .* and shard \1 [^ ]*scale_to_bf16 ')

    def test_residual_read_under_add(self):
        # The residual add's pack accumulates onto L1 until it is waited (every typed job's packs have footprints).
        errors = replay([('moe.rs', '''    a.add_onto(rows, sum.all_mut()).wait();''', '''    let added = a.add_onto(rows, sum.all_mut());
    let _ = crate::hw::rd32(dst);
    added.wait();''')])
        self.fails(errors, r'race on .*: shard (\d+) [^ ]*add_f32_range .* and shard \1 [^ ]*add_f32_range ')

    def test_pack_onto_bytes_in_flight(self):
        # A chained wait (`job.add_onto(..).wait()`) runs the work it waits for: the pack onto the residual races a
        # NoC read into it that is still in flight.
        errors = replay([('moe.rs', '''    add_f32_range(TT_MOE_RESIDUAL_L1_ADDR + offset, TT_MOE_PROJECTED_L1_ADDR + offset, elements);
''', '''    crate::noc::read_async(id::SECOND, post_norm.coord, post_norm.addr, TT_MOE_RESIDUAL_L1_ADDR + offset, 64);
    add_f32_range(TT_MOE_RESIDUAL_L1_ADDR + offset, TT_MOE_PROJECTED_L1_ADDR + offset, elements);
    crate::noc::wait_id(id::SECOND, 0);
''')])
        self.fails(errors, r'race on MOE_RESIDUAL_L1 of shard (\d+): shard \1 [^ ]*add_f32_range \(moe\.rs:\d+\) and shard \1 [^ ]*noc::read_async')

    def test_store_into_matvec_output_under_block(self):
        # A matvec block reads its strip and the vector and writes its output row until it is waited.
        errors = replay([('matvec.rs', '''        m.block(stage_base + buffer * bytes, output, columns / TT_MVMUL_TILE_DIM).wait();''',
                          '''        let queued = m.block(stage_base + buffer * bytes, output, columns / TT_MVMUL_TILE_DIM);
        crate::hw::wr32(output, 0);
        queued.wait();''')])
        self.fails(errors, r'race on .*: shard (\d+) [^ ]*blocks_dram \(matvec\.rs:\d+\) and shard \1 [^ ]*blocks_dram ')

    def test_store_into_strip_under_token_groups(self):
        errors = replay([('groups.rs', '''        groups.block(stage_base + buffer * bytes, tokens.outputs, output).wait();''',
                          '''        let queued = groups.block(stage_base + buffer * bytes, tokens.outputs, output);
        wr32(stage_base + buffer * bytes, 0);
        queued.wait();''')], commands=PREFILL)
        self.fails(errors, r'race on .*groups::dram \(groups\.rs:\d+\) and .*groups::dram \(groups\.rs:\d+\)')

    def test_phase_buffers_overlap(self):
        # Two buffers of one phase placed over each other: the norm's partials over the peers' sums.
        errors = replay([('norm.rs', '''            partials: l1.fp32(TT_RMS_PARTIAL_L1_ADDR, TT_RMS_PARTIALS),''',
                          '''            partials: l1.fp32(scalars, TT_RMS_PARTIALS),''')])
        self.fails(errors, r'norm\.rs:\d+: a buffer at 0x[0-9a-f]+\.\.0x[0-9a-f]+ overlaps one of the same phase')

    def test_unpack_of_undrained_store(self):
        # BRISC's store may still sit in its store buffer when the unpacker reads L1: a drain must come between.
        errors = replay([('moe.rs', '''    let (mut sum, x) = (l1.fp32(dst, elements), l1.fp32(src, elements));
    let mut t = Tensix::assume_idle();''', '''    let (mut sum, mut x) = (l1.fp32(dst, elements), l1.fp32(src, elements));
    x.set(0, 0.0);
    let mut t = Tensix::assume_idle();''')], commands=PREFILL)
        self.fails(errors, r'moe\.rs:\d+: the Tensix reads .* which BRISC stored at .*moe\.rs:\d+ without a drain')

    def test_helper_hang_after_last_task(self):
        # A helper blocked anywhere but its wait for the next task is a deadlock, even when no shard waits on it.
        errors = replay([('attention.rs', '''        noc::write_async(shard, TT_L1_HELPER_DONE_ADDR, TT_L1_HELPER_DONE_ADDR, 4, false);
        noc::wait_id(id::BLOCKING, 0);
    }''', '''        noc::write_async(shard, TT_L1_HELPER_DONE_ADDR, TT_L1_HELPER_DONE_ADDR, 4, false);
        noc::wait_id(id::BLOCKING, 0);
        wait_equal(TT_L1_HELPER_DONE_ADDR, done.wrapping_add(7));
    }''')], image='20b_4chips')
        self.fails(errors, r'helper .*attention\.rs:\d+: waits forever')

    def test_index_out_of_bounds_is_a_panic(self):
        # An index past an array's end panics on BRISC (the tile stops): reported at its statement, not a crash.
        errors = replay([('moe.rs', '''    for selected in 0..4 {
        let s = slice[selected];''', '''    for selected in 0..5 {
        let s = slice[selected];''')], commands=PREFILL)
        self.fails(errors, r'moe\.rs:\d+: an index out of bounds')

    def test_empty_loop_stops_the_tile(self):
        # The exchange's credit wait dropped: the courier reads a stale span, finds the wrong tag and stops in its
        # `loop {}`. That is the tile stopping (the replay used to spin there forever).
        errors = replay([('mesh.rs', '''        wait_reached(state.in_sequence.addr(), seq);
''', '')], image='20b_4chips')
        self.fails(errors, r'mesh\.rs:\d+: the tile stops \(an empty loop\)')

    def test_wrapped_range_is_a_hang(self):
        # `0..n - 1` with n = 0 wraps to four billion trips: a hang on the chip, reported at the range.
        errors = replay([('attention.rs', '''    for block in 0..full_blocks {
        sfpu::sfpu_attention_max_block(base + block * GROUP);''', '''    for block in 0..full_blocks - 1 {
        sfpu::sfpu_attention_max_block(base + block * GROUP);''')], commands=PREFILL)
        self.fails(errors, r'attention\.rs:\d+: a loop of 4294967295 trips')

    def test_endless_while_is_a_hang(self):
        # A pass's group count rounded down: the owner search's while loop never ends.
        errors = replay([('passes.rs', '''    let tiles = 1 + prefill_helpers();
    let groups = count.div_ceil(8);''', '''    let tiles = 1 + prefill_helpers();
    let groups = count / 8;''')], commands=HOT)
        self.fails(errors, r'passes\.rs:\d+: a loop past \d+ trips')

    def test_profile_build(self):
        # The profile build (the `profile` feature: each stage's end stored with the wall clock) replays clean too.
        fw = fwcheck.Firmware(SRC, GEN, '20b_1chip', extra_features=('profile',))
        self.assertEqual(fw.scenario('20b_1chip', 1, PREFILL).errors, [])

    def test_closure_parameter_runs_the_closure(self):
        # A crate function taking a closure (`impl FnMut`) runs the caller's closure in the replay, checked like any
        # code: a strip read whose pieces all land at the stage's start overlaps itself.
        errors = replay([('matvec.rs', '''    let mut done = 0;
    while done < bytes {
        let count = (bytes - done).min(TT_NOC_MAX_BULK_BYTES);
        noc::read_async(id, weight.coord, weight.addr + offset + done, stage + done, count);
        done += TT_NOC_MAX_BULK_BYTES;
    }
}''', '''    pieces(bytes, |done, size| noc::read_async(id, weight.coord, weight.addr + offset + done, stage, size));
}

fn pieces(bytes: u32, mut f: impl FnMut(u32, u32)) {
    let mut done = 0;
    while done < bytes {
        f(done, (bytes - done).min(TT_NOC_MAX_BULK_BYTES));
        done += TT_NOC_MAX_BULK_BYTES;
    }
}''')])
        self.fails(errors, r'race on .*read_strip.*read_strip')

    def test_refuses_other_impl_trait_parameters(self):
        self.refused([('matvec.rs', '''pub fn read_strip(weight: Dram, offset: u32, bytes: u32, stage: u32, id: u32) {''',
                       '''pub fn read_strip(weight: Dram, offset: u32, bytes: u32, stage: u32, id: impl Copy) {''')],
                     r'matvec\.rs:\d+: impl Trait types are outside the subset')

    def test_underscore_binding(self):
        # `let _name = ...` binds (it lives to the end of its scope, unlike `let _ = ...`): a binding, not a path.
        errors = replay([('moe.rs', '''        let moved = j.to_dst(e0, DstRow::<0>);
        let mut sums = j.sfpu_on(moved);''', '''        let _moved = j.to_dst(e0, DstRow::<0>);
        let mut sums = j.sfpu_on(_moved);''')])
        self.assertEqual(errors, [])


def main():
    global SRC, GEN
    SRC, GEN = sys.argv[1], sys.argv[2]
    unittest.main(argv=[sys.argv[0]] + sys.argv[3:], verbosity=2)


if __name__ == '__main__':
    main()

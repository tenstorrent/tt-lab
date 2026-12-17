# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""fwcheck's self-test: a latent race, planted protocol bugs, refusals, the front end's regression cases (stdlib
unittest).

Usage: python3 test_fwcheck.py SRC GEN HOST [unittest args]
HOST: the host's crate (src/host). Each case edits the firmware's or the host's source in memory (the files on
disk are never written) and checks that the replay fails with the expected message.
"""

import os
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import host_model  # noqa: E402
import rs_run  # noqa: E402
from rs_compile import Refusal  # noqa: E402

SRC = GEN = HOST = None
DECODE = host_model.WORKLOADS['decode with helpers']
PREFILL = host_model.WORKLOADS['prefill then decode'][:2]
HOT = host_model.WORKLOADS['prefill across the wrap, one hot set of experts']
# mesh.rs's barrier wait: one arrival slot per peer, each with its own running target.
WAIT_ARRIVALS = '''    let me = peer_index();
    for peer in first..first + count {
        if peer != me {
            let at = TT_L1_ALLGATHER_TARGET_ADDR + peer * 4;
            let target = rd32(at).wrapping_add(1);
            wr32(at, target);
            wait_reached(TT_L1_ALLGATHER_ARRIVE_ADDR + peer * 4, target);
        }
    }
}'''


def edited(edits):
    """A source reader applying (file, old, new) edits; each must apply exactly once. A file is the firmware's if
    SRC has it (lib.rs is), else the host's."""
    def mutate(path, text):
        for file, old, new in edits:
            if os.path.normpath(path) == os.path.normpath(os.path.join(SRC if os.path.exists(os.path.join(SRC, file))
                                                                       else HOST, file)):
                if text.count(old) != 1:
                    raise AssertionError(f'{file}: {old!r} occurs {text.count(old)} times')
                text = text.replace(old, new)
        return text
    return mutate


def regress_cases():
    """regress.rs's cases, each as (its first line, its text after blank lines up to that line), so that a refusal names
    the file's line."""
    lines = open(os.path.join(HERE, 'regress.rs')).read().split('\n')
    starts = []
    for i, line in enumerate(lines):
        j = i
        while lines[j].startswith('//'):
            j += 1
        if j > i and not lines[i - 1] and lines[j].startswith('mod '):
            starts.append(i)
    return [(a + 1, '\n' * a + '\n'.join(lines[a:b])) for a, b in zip(starts, starts[1:] + [len(lines)])]


def replay(edits, image='20b_1chip', commands=DECODE, routing='spread', wrap=0):
    fw = host_model.Firmware(SRC, GEN, HOST, image, mutate=edited(edits))
    return fw.scenario(image, commands, routing, wrap=wrap).errors


class Tests(unittest.TestCase):
    def fails(self, errors, pattern):
        self.assertTrue(any(re.search(pattern, e) for e in errors), errors[:6])

    def refused(self, edits, pattern, image='20b_1chip'):
        with self.assertRaises(Refusal) as cm:
            host_model.Firmware(SRC, GEN, HOST, image, mutate=edited(edits))
        self.assertRegex(str(cm.exception), pattern)

    # Front-end bugs found by fuzzing against rustc: rustc's answer, or the line the checker must refuse.
    def test_regress(self):
        rs_run.load(HERE)
        for line, text in regress_cases():
            with self.subTest(line=line):
                entry = re.search(r'^mod (\w+) \{', text, re.M)[1] + '::fuzz_main'
                checks = re.search(r'^// overflow-checks: on$', text, re.M) is not None
                got = rs_run.run(text, [entry], overflow_checks=checks)[entry]
                rustc = re.search(r'^// rustc: (\S+?);', text, re.M)
                if rustc is None:
                    refused = re.search(r'^// expect: refused (\d+)', text, re.M)[1]
                    self.assertEqual(got[0], 'refused', got)
                    self.assertRegex(got[1], rf'^[\w.]+:{refused}:')
                elif rustc[1] == 'PANIC':
                    self.assertEqual(got[0], 'panic', got)
                else:
                    self.assertEqual(got, ('ok', rustc[1]))

    # A latent race found while the firmware moved to Rust: the shard's end-of-MoE wait read a sequence array the task send no
    # longer updated, so it waited for nothing; --check passed at 1 and 4 chips. Here, as all-Rust code: the wait
    # reads a copy of the array that nothing writes.
    def test_latent_stale_helper_sequence(self):
        errors = replay([('attention.rs', '''pub fn prefill_helper_last(helper: u32) -> u32 {
    PREFILL_HELPER_SEQUENCE.at(helper).load(Relaxed)
}''', '''static PREFILL_HELPER_SEQUENCE_STALE: [AtomicU32; TT_HELPERS as usize] =
    [const { AtomicU32::new(0) }; TT_HELPERS as usize];

pub fn prefill_helper_last(helper: u32) -> u32 {
    PREFILL_HELPER_SEQUENCE_STALE.at(helper).load(Relaxed)
}''')], commands=HOT, routing='hot')
        self.fails(errors, r'race on stage .*partner_task|race on stage .*passes::')

    # Dropped waits.
    def test_gather_without_completion(self):
        errors = replay([('mesh.rs', '''        group_send(base, offset, bytes, first, count);
        peer_writes_wait();''', '''        group_send(base, offset, bytes, first, count);''')])
        self.fails(errors, r'race on .*mesh::group_send')

    def test_read_in_flight_at_command_end(self):
        # The RoPE tables read under an ID nothing in decode waits on: still in flight when the command ends.
        errors = replay([('gpt_oss.rs', '''        id::BLOCKING,
        rope.coord,''', '''        id::BIAS,
        rope.coord,''')])
        self.fails(errors, r'gpt_oss::token>mesh::noc::read_async .*: a NoC read under transaction ID 5 still in flight')

    def test_decode_helper_not_awaited(self):
        errors = replay([('attention.rs', '        wait_equal(TT_L1_HELPER_DONE_ADDR, sequence);\n', '')],
                        image='20b_4chips')
        self.fails(errors, r'race on ATTENTION_OUTPUT_SAVE|race on .*attention::helper')

    def test_task_before_helper_done(self):
        errors = replay([('attention.rs', '''    wait_equal(prefill_helper_done(helper), PREFILL_HELPER_SEQUENCE.at(helper).load(Relaxed));''',
                          '')], commands=HOT, routing='hot')
        self.fails(errors, r'race on L1_PREFILL_TASK|race on ')

    def test_chain_without_consumed_wait(self):
        errors = replay([('matvec.rs', 'wait_reached(TT_L1_CHAIN_CONSUMED_ADDR, sent.wrapping_sub(2));', '')],
                        commands=HOT, routing='hot')
        self.fails(errors, r'race on BFP8_STAGE')

    def test_chain_signal_before_ack(self):
        errors = replay([('matvec.rs', '''        if next && CHAIN_NOC1 {
            noc::wait_noc1();''', '''        if next && CHAIN_NOC1 {''')],
                        commands=HOT, routing='hot')
        self.fails(errors, r'race on')

    def test_skipped_barrier(self):
        errors = replay([('lib.rs', '''            fence();
            mesh::barrier();''', '''            fence();
            if mesh::peer_index() != 5 {
                mesh::barrier();
            }''')])
        self.fails(errors, r'waits forever|deadlock')

    def test_late_go_clear(self):
        # GO cleared after the barrier: the host's next GO can come first (an exact wait's word overwritten).
        errors = replay([('lib.rs', '''            wr32(TT_L1_GO_ADDR, 0);
            fence();
            mesh::barrier();''', '''            fence();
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
        errors = replay([('prefill.rs', '''fn partner_done(worker: u32) {
        noc::wait_id(id::BLOCKING, 0);''', '''fn partner_done(worker: u32) {''')], commands=HOT, routing='hot')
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

    def test_chain_slot_from_count(self):
        # The slot taken from the count instead of carried: right from zero, wrong once the count wraps (2^32 isn't a
        # multiple of 3), as the Ring's offline proof found in the C firmware.
        edit = [('matvec.rs', '                let dst = stage_base + down_slot * bytes;',
                 '                let dst = stage_base + (sent % 3) * bytes;')]
        self.assertEqual(replay(edit, commands=HOT, routing='hot'), [])
        self.fails(replay(edit, commands=HOT, routing='hot', wrap=host_model.WRAP), r'race on BFP8_STAGE')

    def test_plain_add_across_the_wrap(self):
        # A count's plain `+`: a debug build panics where it passes 2^32 (the replay's wrap scenario gets it there).
        errors = replay([('matvec.rs', 'let strip = first_up.wrapping_add(block);', 'let strip = first_up + block;')],
                        commands=HOT, routing='hot', wrap=host_model.WRAP)
        self.fails(errors, r'matvec\.rs:\d+: arithmetic overflow: 4294967296 is no u32')

    def test_view_past_its_buffer(self):
        errors = replay([('gpt_oss.rs', 'sum_of_squares(t, l1.input.at(first, elements), &mut l1.partials)',
                          'sum_of_squares(t, l1.input.at(first, elements + 16), &mut l1.partials)')])
        self.fails(errors, r'gpt_oss\.rs:\d+: values \d+\.\.\d+ of a buffer of 2880')

    def test_chain_count_off_by_one(self):
        errors = replay([('matvec.rs', 'TT_L1_CHAIN_ARRIVED_SRC_ADDR, sent.wrapping_add(1));',
                          'TT_L1_CHAIN_ARRIVED_SRC_ADDR, sent.wrapping_add(2));')],
                        commands=HOT, routing='hot')
        self.fails(errors, r'counts up by one|race on BFP8_STAGE|waits forever')

    # Swapped NoC targets.
    def test_exchange_credit_to_wrong_chip(self):
        errors = replay([('mesh.rs', 'PcieExchange::far(state.source(), &state.ready)',
                          'PcieExchange::far(state.send(), &state.ready)')], image='20b_4chips')
        self.fails(errors, r'waits forever|deadlock|race on')

    def test_noc_write_source_and_destination_swapped(self):
        errors = replay([('mesh.rs', '''        WRITE.wr(TARG_ADDR_LO, src_addr);
        WRITE.wr(RET_ADDR_LO, dst_addr);''', '''        WRITE.wr(TARG_ADDR_LO, dst_addr);
        WRITE.wr(RET_ADDR_LO, src_addr);''')])
        self.assertTrue(errors)

    # Missing fences.
    def test_exchange_span_without_fence_l1(self):
        errors = replay([('mesh.rs', '''    state.out_bytes.set(tag << 24 | bytes);
    fence_l1();''', '''    state.out_bytes.set(tag << 24 | bytes);''')], image='20b_4chips')
        self.fails(errors, r'without a drain')

    def test_norm_scalar_without_fence_l1(self):
        errors = replay([('gpt_oss.rs', '''            l1.scalars.set(local, sum);
            fence_l1();''', '''            l1.scalars.set(local, sum);''')])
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
        errors = replay([('gpt_oss.rs', '''        if !whole {
            l1.scalars.set(local, sum);''', '''        if sum > 1.0 {
            noc::wait_id(id::SECOND, 0);
        }
        if !whole {
            l1.scalars.set(local, sum);''')])
        self.fails(errors, r'gpt_oss\.rs:\d+: a branch on data')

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
        errors = replay([('mesh.rs', '''        while reg_rd(noc, COUNTER_BASE + (MST_REQS_OUTSTANDING_ID0 + id) * 4) & 0xFF != 0 {}''',
                          '''        while reg_rd(noc, COUNTER_BASE + (MST_REQS_OUTSTANDING_ID0 + id) * 4) & 0xFF > 1 {}''')])
        self.fails(errors, r'mesh\.rs:\d+: a wait on transaction ID 0 .* can end with one in flight')

    def test_count_read_is_not_a_wait(self):
        errors = replay([('mesh.rs', '''    WRITE.wait_accepted();
    noc::wait_id(id::BLOCKING, 0);''', '''    WRITE.wait_accepted();
    let _ = noc::reg_rd(0, noc::COUNTER_BASE + (noc::MST_REQS_OUTSTANDING_ID0 + id::BLOCKING) * 4);''')])
        self.fails(errors, r'mesh\.rs:\d+: a read of transaction ID 0\'s count outside a wait loop')

    # tensix.rs is Tensix words to the replay: a function there that reaches the NoC or BRISC's memory through a call
    # the checker has no primitive for is refused, not skipped.
    def test_refuses_noc_write_in_tensix_rs(self):
        self.refused([('tensix.rs', '''/// Tensix work in flight: holds its job and every buffer it reads or writes until waited.''',
                       '''/// A queued write to a peer.
pub fn send(coord: u32, addr: u32, src: u32, size: u32) {
    crate::mesh::noc::write_async(coord, addr, src, size, true);
}

/// Tensix work in flight: holds its job and every buffer it reads or writes until waited.'''),
                      ('mesh.rs', '''        noc::write_async(coord, addr, src, size, true);''',
                       '''        crate::tensix::send(coord, addr, src, size);''')],
                     r'tensix\.rs:\d+: crate::tensix::send calls mesh::noc::write_async')

    def test_refuses_l1_store_in_tensix_rs(self):
        self.refused([('tensix.rs', '''/// Tensix work in flight: holds its job and every buffer it reads or writes until waited.''',
                       '''/// A word at `addr`, set.
pub fn mark(addr: u32, value: u32) {
    crate::hw::at::<crate::hw::Vol<u32>>(addr).set(value);
}

/// Tensix work in flight: holds its job and every buffer it reads or writes until waited.'''),
                      ('gpt_oss.rs', '''            l1.scalars.set(local, sum);
            fence_l1();''', '''            crate::tensix::mark(l1.scalars.addr() + local * 4, sum.to_bits());''')],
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
        errors = replay([('gpt_oss.rs', '''        noc::wait_id(id::SECOND, 0);
        let out = l1.output.at_mut(first, elements);''', '''        let out = l1.output.at_mut(first, elements);''')])
        self.fails(errors, r'race on .*norm::rms_norm.*noc::read_async.*norm::scale_to_bf16|race on .*scale_to_bf16.*read_async')

    def test_norm_output_read_under_pack(self):
        # BRISC loads the norm's output (by its address: the types can't see that) while the pack is queued.
        errors = replay([('gpt_oss.rs', '''        s.pack_vector(scaled, out).wait();''',
                          '''        let packed = s.pack_vector(scaled, out);
        let _ = crate::hw::rd32(TT_MVMUL_B_L1_ADDR);
        packed.wait();''')])
        self.fails(errors, r'race on MVMUL_B_L1 of shard (\d+): shard \1 [^ ]*scale_to_bf16 .* and shard \1 [^ ]*scale_to_bf16 ')

    def test_norm_output_read_after_unpack_wait(self):
        # A wait for unpacker 0 says nothing about the packer: the output is still being written.
        errors = replay([('gpt_oss.rs', '''        s.pack_vector(scaled, out).wait();''',
                          '''        let packed = s.pack_vector(scaled, out);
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
''', '''    crate::mesh::noc::read_async(id::SECOND, post_norm.coord, post_norm.addr, TT_MOE_RESIDUAL_L1_ADDR + offset, 64);
    add_f32_range(TT_MOE_RESIDUAL_L1_ADDR + offset, TT_MOE_PROJECTED_L1_ADDR + offset, elements);
    crate::mesh::noc::wait_id(id::SECOND, 0);
''')])
        self.fails(errors, r'race on MOE_RESIDUAL_L1 of shard (\d+): shard \1 [^ ]*noc::read_async \(mesh\.rs:\d+\) and shard \1 [^ ]*add_f32_range \(moe\.rs:\d+\)')

    def test_store_into_matvec_output_under_block(self):
        # A matvec block reads its strip and the vector and writes its output row until it is waited.
        errors = replay([('matvec.rs', '''        m.block(stage_base + buffer * bytes, output, columns / TT_MVMUL_TILE_DIM).wait();''',
                          '''        let queued = m.block(stage_base + buffer * bytes, output, columns / TT_MVMUL_TILE_DIM);
        crate::hw::wr32(output, 0);
        queued.wait();''')])
        self.fails(errors, r'race on .*: shard (\d+) [^ ]*blocks_dram \(matvec\.rs:\d+\) and shard \1 [^ ]*blocks_dram ')

    def test_store_into_strip_under_token_groups(self):
        errors = replay([('matvec.rs', '''            groups.block(stage_base + buffer * bytes, tokens.outputs, output).wait();''',
                          '''            let queued = groups.block(stage_base + buffer * bytes, tokens.outputs, output);
            wr32(stage_base + buffer * bytes, 0);
            queued.wait();''')], commands=PREFILL)
        self.fails(errors, r'race on .*groups::dram \(matvec\.rs:\d+\) and .*groups::dram \(matvec\.rs:\d+\)')

    def test_phase_buffers_overlap(self):
        # Two buffers of one phase placed over each other: the norm's partials over the peers' sums.
        errors = replay([('gpt_oss.rs', '''                partials: l1.fp32(TT_RMS_PARTIAL_L1_ADDR, TT_RMS_PARTIALS),''',
                          '''                partials: l1.fp32(scalars, TT_RMS_PARTIALS),''')])
        self.fails(errors, r'gpt_oss\.rs:\d+: a buffer at 0x[0-9a-f]+\.\.0x[0-9a-f]+ overlaps one of the same phase')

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
        # `0..n.wrapping_sub(1)` with n = 0 is four billion trips: a hang on the chip, reported at the range (a plain
        # `n - 1` is an overflow first, test_plain_add_across_the_wrap's kind).
        errors = replay([('attention.rs', '''    for block in 0..full_blocks {
        sfpu::sfpu_attention_max_block(base + block * GROUP);''', '''    for block in 0..full_blocks.wrapping_sub(1) {
        sfpu::sfpu_attention_max_block(base + block * GROUP);''')], commands=PREFILL)
        self.fails(errors, r'attention\.rs:\d+: a loop of 4294967295 trips')

    def test_endless_while_is_a_hang(self):
        # The owner search taking a pass's last, partial group as a whole one: its while loop never ends.
        loop = '''        while split(count, tile + 1) <= g * 8 {'''
        errors = replay([('prefill.rs', loop, loop.replace('<= g * 8', '< g * 8 + 8'))], commands=HOT)
        self.fails(errors, r'prefill\.rs:\d+: a loop past \d+ trips')

    def test_profile_build(self):
        # The profile build (the `profile` feature: each stage's end stored with the wall clock) replays clean too.
        fw = host_model.Firmware(SRC, GEN, HOST, '20b_1chip', extra_features=('profile',))
        self.assertEqual(fw.scenario('20b_1chip', PREFILL).errors, [])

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
        errors = replay([('moe.rs', '''            let moved = j.to_dst(e0, DstRow::<0>);
            let mut sums = j.sfpu_on(moved);''', '''            let _moved = j.to_dst(e0, DstRow::<0>);
            let mut sums = j.sfpu_on(_moved);''')])
        self.assertEqual(errors, [])

    # Atomic increments on a counter several agents share. One arrival counter for all peers instead of a slot each:
    # a fast peer's next barrier's arrival can stand in for a slow peer's, and the wait ends before the slow peer's
    # writes. The replay's order counted the right peers.
    def test_shared_counter_stand_in(self):
        errors = replay([('lib.rs', 'let arrival = TT_L1_ALLGATHER_ARRIVE_ADDR + mesh::peer_index() * 4;',
                          'let arrival = TT_L1_ALLGATHER_ARRIVE_ADDR;'),
                         ('mesh.rs', WAIT_ARRIVALS, '''    let me = peer_index();
    let others = if first <= me && me < first + count { count - 1 } else { count };
    let target = rd32(TT_L1_ALLGATHER_TARGET_ADDR).wrapping_add(others);
    wr32(TT_L1_ALLGATHER_TARGET_ADDR, target);
    while (rd32(TT_L1_ALLGATHER_ARRIVE_ADDR).wrapping_sub(target) as i32) < 0 {
        fence();
    }
}''')])
        self.fails(errors, r'could stand in for one of theirs')

    # A plain load of a word atomics increment: the barrier takes its next target from the count it sees, but a peer's
    # next arrival can land first, and then the next barrier waits for an arrival that never comes.
    def test_counter_read_races_increment(self):
        errors = replay([('mesh.rs', WAIT_ARRIVALS, '''    let me = peer_index();
    for peer in first..first + count {
        if peer != me {
            let at = TT_L1_ALLGATHER_TARGET_ADDR + peer * 4;
            let target = rd32(at).wrapping_add(1);
            wait_reached(TT_L1_ALLGATHER_ARRIVE_ADDR + peer * 4, target);
            wr32(at, rd32(TT_L1_ALLGATHER_ARRIVE_ADDR + peer * 4));
        }
    }
}''')])
        self.fails(errors, r'race on L1_ALLGATHER_ARRIVE')

    # One wait over every peer's slot (their sum): which slots it leaves on depends on the schedule, the stand-in again.
    # A wait loop follows one word.
    def test_wait_on_several_words(self):
        errors = replay([('mesh.rs', WAIT_ARRIVALS, '''    let me = peer_index();
    let mut target = 0u32;
    for peer in first..first + count {
        if peer != me {
            let at = TT_L1_ALLGATHER_TARGET_ADDR + peer * 4;
            wr32(at, rd32(at).wrapping_add(1));
            target = target.wrapping_add(rd32(at));
        }
    }
    while (arrived(first, count, me).wrapping_sub(target) as i32) < 0 {
        fence();
    }
}

fn arrived(first: u32, count: u32, me: u32) -> u32 {
    let mut sum = 0u32;
    for peer in first..first + count {
        if peer != me {
            sum = sum.wrapping_add(rd32(TT_L1_ALLGATHER_ARRIVE_ADDR + peer * 4));
        }
    }
    sum
}''')])
        self.fails(errors, r'a wait loop on \d+ words other agents write')

    # Raw unpacks (tti! outside tensix.rs) read L1 from their unit's base until a wait on the unit.
    # The chunk's last scores are done with the keys only once unpacker 0 is waited for; without the wait, the next
    # chunk's keys arrive over keys the unpacker may still be reading.
    def test_raw_unpack_until_its_wait(self):
        keys = '                load_blocks(\n                    cache,\n                    0,\n                    quarter,\n                    span_block + next'
        errors = replay([('attention.rs', '                tensix::wait(WAIT_UNPACK0);\n' + keys, keys)])
        self.fails(errors, r'race on ATTENTION_KEY_CHUNK_L1 .*attention\.rs:314')

    # The same for V: the chunk-start wait is what keeps the next chunk's values off the previous chunk's P.V.
    def test_raw_unpack_values_until_its_wait(self):
        wait = ("            // The previous chunk's P.V has read its weights and V before they're overwritten.\n"
                "            tensix::wait(WAIT_FPU | WAIT_UNPACK0);")
        errors = replay([('attention.rs', wait, '')])
        self.fails(errors, r'race on ATTENTION_VALUE_CHUNK_L1 .*attention\.rs:415')

    def test_refuses_raw_unpack_through_push(self):
        self.refused([('attention.rs', 'tti!(Unpacr { ch0_y: 1, flip_src: true, ..Unpacr::B });',
                       'push(Unpacr { ch0_y: 1, flip_src: true, ..Unpacr::B });')], r'attention\.rs:\d+: push\(Unpacr')

    # A raw unpack runs from its unit's base as last written: without the keys' set_base, unpacker 0 reads the value
    # chunk the previous P.V left it on, under the next values' NoC read.
    def test_raw_unpack_from_a_stale_base(self):
        errors = replay([('attention.rs', '''    set_base(Base::Unpack0, TT_ATTENTION_KEY_CHUNK_L1_ADDR);
''', '')])
        self.fails(errors, r'race on ATTENTION_VALUE_CHUNK_L1 .*scores_chunk')

    def test_refuses_raw_unpack_of_unknown_unit(self):
        self.refused([('attention.rs', 'tti!(Unpacr { ch0_y: 1, flip_src: true, ..Unpacr::B });',
                       'tti!(Unpacr { unpacker: PAIR as u32, ..Unpacr::B });')],
                     r'attention\.rs:\d+: Unpacr: which unit it runs on is not a literal')

    # A pack writes where the packer's base, strides and counters put it, from issue until a wait for the packer.
    # Waiting for unpacker 0 alone at the end of store_gather leaves its packs writing the attention outputs' token
    # groups under the allgather that reads them (their slices, rows a group row apart: a whole-buffer footprint
    # would race with the peers' slices beside them).
    def test_raw_pack_until_its_wait(self):
        errors = replay([('matvec.rs', 'tensix::wait(WAIT_PACK);\n        cfg(14, 0);\n        cfg(57, 0);',
                          'tensix::wait(WAIT_UNPACK0);\n        cfg(14, 0);\n        cfg(57, 0);')], commands=PREFILL)
        self.fails(errors, r'race on .*gather_rows \(matvec\.rs:4(69|71)\) and .*allgather_strided')

    # The same for the trusted layer's packs from a base this code sets: pack_row_groups without its wait leaves the
    # statistics' pack writing the rows BRISC reads.
    def test_pack_row_groups_until_its_wait(self):
        errors = replay([('attention.rs', 'pack_row_groups(2, true);', 'pack_row_groups(2, false);')])
        self.fails(errors, r'race on ATTENTION_DOT_L1 .*stats_read \(attention\.rs:\d+\)')

    # And a TileJob's: SwiGLU's strided packs (prefill's, into the down inputs' token groups) unwaited.
    def test_tile_job_pack_until_its_wait(self):
        errors = replay([('moe.rs', """        group += 1;
    }
    j.end().wait();""", """        group += 1;
    }
    let _ = j.end();""")], commands=PREFILL)
        self.fails(errors, r'race on .*moe::swiglu_blocks \(moe\.rs:6[25]\)')

    def test_refuses_push_of_a_word(self):
        word = 'SetAdc { adcs: ADC_PACK, channel: Channel::Ch0, dim: Dim::Y, value: c * CHUNK_ROWS }'
        self.refused([('matvec.rs', f'push({word});', f'let w = {word};\n            push(w);')],
                     r'matvec\.rs:\d+: push\(\.\.\) outside the trusted layer of something other than')

    def test_refuses_pack_x_bounds(self):
        errors = replay([('matvec.rs', 'tti!(SetAdcXx { adcs: ADC_UNPACK0, x_end: 127, x_start: 0 });',
                          'tti!(SetAdcXx { adcs: ADC_PACK, x_end: 127, x_start: 0 });')], commands=PREFILL)
        self.fails(errors, r"matvec\.rs:\d+: SetAdcXx of the packer's X bounds outside the trusted layer")

    # The host's side (src/host), replayed as written: planted bugs in its command handshake and mesh words.
    def test_host_without_fences(self):
        # Neither fence: the read back can pass the command words, so GO doesn't order them.
        errors = replay([('tt_backend.rs', '''    platform::l1_store(shard, slot, addr, words);
    platform::fence_after_store();''', '''    platform::l1_store(shard, slot, addr, words);'''),
                         ('tt_backend.rs', '''    platform::fence_before_load();
    let value = platform::l1_load(shard, slot, addr);''', '''    let value = platform::l1_load(shard, slot, addr);''')])
        self.fails(errors, r'race on .*tt_backend::token')

    def test_host_go_before_read_back(self):
        errors = replay([('tt_backend.rs', '''    for shard in 0..shards {
        l1_read(shard, 0, TT_L1_GO_ADDR);
    }
''', '')])
        self.fails(errors, r'race on .*tt_backend::token')

    def test_host_sentinel_not_cleared(self):
        # The second command's wait ends on the first's sentinel, before the firmware finished.
        errors = replay([('tt_backend.rs', '''    l1_write_word(0, 0, TT_L1_SENTINEL_ADDR, 0);
''', '')], commands=PREFILL)
        self.fails(errors, r'race on L1_SENTINEL of shard 0: host tt_backend::issue')

    def test_host_chain_down_skips_a_helper(self):
        errors = replay([('tt_backend.rs', 'mesh.helper(chip, courier, helper + 1) } else { 0 }',
                          'mesh.helper(chip, courier, helper) } else { 0 }')], commands=HOT,
                        routing='hot')
        # Helper 0's chain points back at itself: its own sends count on the word its shard counts on.
        self.fails(errors, r'L1_CHAIN_ARRIVED .* has writers .*; a counter has one')

    def test_host_exchange_wrong_window(self):
        # The send address one window off: the courier's register window, not its peer's L1.
        errors = replay([('tt_backend.rs', 'let offset = (courier * 2) as u64 * WINDOW_BYTES;',
                          'let offset = (courier * 2 + 1) as u64 * WINDOW_BYTES;')], image='20b_4chips')
        self.fails(errors, r"no peer tile's L1")

    def test_host_descriptors_not_on_helpers(self):
        # The helpers read their shard's weights through the descriptors too.
        errors = replay([('tt_backend.rs', '''        for helper in 0..mesh.helpers {
            l1_write(shard, 1 + helper, TT_LAYER_DESC_L1_ADDR, &desc[..words]);
        }
''', '')], commands=HOT, routing='hot')
        self.fails(errors, r'helper \d+ of shard \d+: mesh\.rs:\d+: NoC coordinate 0x0 is no tile')

    def test_host_staging_shared(self):
        # Every shard pointed at shard 0's prefill staging.
        errors = replay([('tt_backend.rs', 'config.stage_offsets[shard] as u32', 'config.stage_offsets[0] as u32')],
                        commands=PREFILL)
        self.fails(errors, r'race on stage of stage 0')

    def test_host_kv_pieces_refused(self):
        # A full layer's pieces counted from the shard instead of its group's first: the last shards' run off the
        # chip, which the host's own check refuses before anything is written.
        with self.assertRaisesRegex(host_model.CheckError, r'refused \(2\)'):
            replay([('tt_backend.rs', 'let first = shard / pieces * pieces;', 'let first = shard;')],
                   image='20b_4chips', commands=PREFILL)

def main():
    global SRC, GEN, HOST
    SRC, GEN, HOST = sys.argv[1], sys.argv[2], sys.argv[3]
    unittest.main(argv=[sys.argv[0]] + sys.argv[4:], verbosity=2)


if __name__ == '__main__':
    main()

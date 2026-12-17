# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""fwcheck's host model for tt-lab's firmware (Python 3.12+, stdlib only; every input path is an argument, nothing is
spawned): the mesh of tiles and the host as main.rs sets them up and drives them, the firmware's trusted layer,
the crate's loading, the scenarios and the router oracle. The front end and the engine beside it know nothing of this
firmware; fwcheck.py is the command line.

The crate is parsed (rs_parse.py) and compiled (rs_compile.py) as written, every function brisc_main reaches; a
construct outside the subset (docs/tools.md) is refused at its file:line, so the replay covers all the code it
runs. The replay runs every tile of a mapping (the shards and their helpers) and the host on a model of the hardware
the firmware drives: L1 words with their values, the NoC's command buffers, transaction IDs and completion
counters (as the registers the firmware writes and polls), PCIe windows between chips, DRAM regions, BRISC's store
buffer and L0 data cache. Each tile runs the compiled firmware; nothing about the protocols is modeled by hand.

The replay engine (vector clocks, the race and freshness checks, one replay deciding every interleaving) works on the
words the firmware actually waits on. It checks:
- every wait is satisfied; a deadlock is reported with each blocked tile's wait;
- a word a tile waits on with hw::wait_reached counts up by one at a time from one writer, and each count is awaited;
- a wait for a word to equal a value (wait_equal, `while rd32(w) != v {}`) can't miss it: the next write to the word
  is ordered after the wait;
- no two accesses to the same bytes (L1, DRAM or host memory), one of them a write, are unordered, a NoC transfer's
  source and destination counting as accessed from its issue to its completion;
- every NoC read into a tile's L1 is waited before the tile waits for its next command or task;
- a NoC transfer never reads bytes BRISC stored without draining them first (fence_l1, or a read back);
- a BRISC load never hits a line its L0 data cache held from before another agent wrote it (a fence() in between);
- every NoC and L1 access lies in the image's L1 map (layout.rs's L1_MAP, evaluated from the source);
- branches never depend on data the replay doesn't model (values the Tensix computes); the router's choice is the one
  such value, supplied per scenario (DATA_ORACLES).
"""


import argparse
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine  # noqa: E402
import rs_parse  # noqa: E402
import rs_compile  # noqa: E402
import rs_rt  # noqa: E402
from engine import M32, CheckError, Engine, Tile  # noqa: E402
from rs_compile import UNK, LRef, Refusal, Unk  # noqa: E402

# The packer as the trusted layer drives it: each function the replay models (the engine's Tile: pack_format, pacr
# and what calls it). pack_config and setup_f32_sfpu set the output format; pack_row_groups and TileJob's packs write
# from the packer's base and counters as a raw pack does; TileJob::pack_at sets the base. tensix.rs's other functions
# only leave what they change (Compiler.packer_effects).
PACK_SETTERS = {'crate::tensix::pack_config': 'pack_format', 'crate::tensix::setup_f32_sfpu': 'pack_format_f32_sfpu',
                'crate::tensix::pack_row_groups': 'pack_row_groups', 'crate::tensix::TileJob::pack_at': 'pack_at',
                'crate::tensix::TileJob::pack_rows': 'pack_rows',
                'crate::tensix::TileJob::pack_rows_strided': 'pack_rows_strided'}
# The packer's destination strides: config words 14 (Y stride in its high half; its low half, the X stride, is
# unsupported) and 15 (Z stride in its low half; its high half, the W stride, unsupported). A value with the
# unsupported half set isn't followed: the next pack that needs it is refused.
PACK_STRIDES = ((14, lambda v: v >> 16 if v & 0xFFFF == 0 else None),
                (15, lambda v: v & 0xFFFF if v >> 16 == 0 else None))


def tensix_word(name, w):
    """What a Tensix word outside the trusted layer does to the packer (engine Tile.tensix_word): a PACR's AddrMod,
    read interfaces (ReadIntfSel 0: all four) and Last; a write of the packer's channel 1 (destination) Y or Z, or a Z
    step. Channel 0 (Dst) and the unpackers' counters are no matter; the packer's X bounds and W are refused (every
    pack's row size, and a counter the trusted layer keeps zero)."""
    if name == 'Pacr':
        if isinstance(w.rows, Unk) or isinstance(w.addr_mod, Unk):
            return [('refuse', 'a PACR whose fields the checker can\'t read')]
        return [('pacr', w.addr_mod, 4 if w.rows == 0 else bin(w.rows).count('1'), bool(w.last))]
    if isinstance(w.adcs, Unk):
        return [('refuse', f'{name} on ADCs the checker can\'t read')]
    if not w.adcs & ADC_PACK:
        return []
    if name == 'SetAdc':
        if w.channel.name == 'Ch0':
            return []
        if w.dim.name in ('Y', 'Z'):
            return [(w.dim.name.lower(), w.value)]
        return [('refuse', f'SetAdc of the packer\'s destination {w.dim.name} outside the trusted layer')]
    if name == 'SetAdcXy':
        if isinstance(w.set, Unk) or w.set & CH1_X:
            return [('refuse', 'SetAdcXy of the packer\'s destination X outside the trusted layer')]
        return [('y', w.ch1_y)] if w.set & CH1_Y else []
    if name == 'SetAdcZw':
        if isinstance(w.set, Unk) or w.set & CH1_W and w.ch1_w != 0:
            return [('refuse', 'SetAdcZw of the packer\'s destination W outside the trusted layer')]
        return [('z', w.ch1_z)] if w.set & CH1_Z else []
    if name == 'IncAdcZw':
        if w.ch1_w != 0:
            return [('refuse', 'IncAdcZw of the packer\'s destination W outside the trusted layer')]
        return [('z+', w.ch1_z)] if w.ch1_z != 0 else []
    return [('refuse', f'{name} of the packer\'s X bounds outside the trusted layer (every pack\'s row size)')]


# The firmware's trusted layer (hw.rs and tensix.rs: their functions are the checker's primitives): what each function
# is to the replay, the encoder and SFPU modules, the Tensix-word macros, and what a Tensix function may call (Tensix
# words and config, and the drop bomb).
rs_compile.trusted_layer(
    files={'hw.rs', 'tensix.rs'},
    fns={
        'crate::hw::rd32': 'rd32', 'crate::hw::wr32': 'wr32', 'crate::hw::rd16': 'rd16', 'crate::hw::wr16': 'wr16',
        'crate::hw::rdf': 'rdf', 'crate::hw::wrf': 'wrf', 'crate::hw::fence': 'fence',
        'crate::hw::fence_l1': 'fence_l1',
        'crate::hw::push': 'tensix', 'crate::hw::cfg': 'cfg', 'crate::hw::wall_clock': 'wall_clock',
        'crate::hw::stop': 'stop', 'crate::hw::div': 'div', 'crate::hw::rem': 'rem', 'crate::hw::swizzle': 'pure',
        'crate::hw::at': 'at', 'crate::hw::wait_reached': 'wait_reached', 'crate::hw::wait_equal': 'wait_equal',
        'crate::tensix::wait': 'tensix_wait_mask', 'crate::tensix::set_base': 'set_base',
        'crate::tensix::set_base_pipelined': 'set_base',
        'crate::tensix::set_pack_output_base_pipelined': 'set_pack_base',
        'crate::tensix::Queued::wait': 'tensix_wait', 'crate::tensix::Queued::wait_fenced': 'tensix_wait_fence',
        # The typed jobs' footprints: an unpack reads its view, a pack writes its view, until the work is waited.
        'crate::tensix::SfpuJob::unpack': 'tensix_reads', 'crate::tensix::SfpuJob::pack_block': 'tensix_writes',
        'crate::tensix::SfpuJob::pack_vector': 'tensix_writes', 'crate::tensix::SfpuJob::unpack_values': 'tensix_reads',
        'crate::tensix::SfpuJob::pack_pairs': 'tensix_writes', 'crate::tensix::AddJob::unpack': 'tensix_reads',
        'crate::tensix::AddJob::add_onto': 'tensix_writes',
        'crate::tensix::Placer::fp32': 'place4', 'crate::tensix::Placer::bf16': 'place2',
        'crate::tensix::Arena::enter': 'arena_enter',
        'crate::tensix::Buf::at': 'view_at', 'crate::tensix::Buf::at_mut': 'view_at',
        'crate::tensix::Buf::all_mut': 'view_all', 'crate::tensix::Buf::addr': 'view_addr',
        'crate::tensix::View::len': 'view_len', 'crate::tensix::Buf::get': 'view_get',
        'crate::tensix::Buf::set': 'view_set',
        'crate::tensix::Tensix::bfp8_matvec': 'matvec_bfp8', 'crate::tensix::Tensix::bf16_matvec': 'matvec_bf16',
        'crate::tensix::Matvec::weights': 'matvec_weights', 'crate::tensix::TokenGroups::end': 'tensix_wait',
        'crate::tensix::Matvec::begin': 'matvec_begin', 'crate::tensix::Matvec::block': 'matvec_block',
        'crate::tensix::Matvec::token_groups': 'token_groups', 'crate::tensix::TokenGroups::block': 'groups_block',
        'crate::hw::rd32_at': 'rd32_at', 'crate::hw::wr32_at': 'wr32_at', 'crate::hw::rd16_at': 'rd16_at',
        'crate::hw::Rows::new': 'rows_new', 'crate::hw::Rows::push': 'rows_push', 'crate::hw::Rows::fill': 'rows_fill',
        **PACK_SETTERS,
        **{f'crate::hw::{name}': 'float' for name in ('fma', 'fnmsub', 'to_i32_rtne', 'bf16_to_f32', 'exp_approx',
                                                      'recip_approx', 'rsqrt_approx')},
    },
    modules={'crate::isa': 'encoder', 'crate::sfpu': 'tensix_body'},
    macros={'tti': 'tensix', 'set_addr_mod': 'tensix', 'set_pack_addr_mod': 'tensix', 'unroll8': 'unroll8'},
    tensix_calls={'push', 'cfg', 'forget', 'unwaited_tensix_work'},
    raw_l1={'Unpacr': {'field': 'unpacker', 'A': 'unpack0', 'B': 'unpack1', '0': 'unpack0', '1': 'unpack1'}},
    raw_l1_refused={'UnpacrFields', 'PacrFields', 'Replay'}, raw_stall='StallWait',
    pack_words={'Pacr', 'SetAdc', 'SetAdcXy', 'SetAdcZw', 'IncAdcZw', 'SetAdcXx'}, pack_setters=PACK_SETTERS,
    pack_strides=PACK_STRIDES)

# The host's side (src/host, the device protocol main.rs calls): its trusted layer, platform.rs's primitives, as the
# host participant's (HostPort), and the wait for a command's end (tt_backend::wait_done), which HostPort models as one
# wait. A fence after a store and one before a load both keep the CPU from passing earlier stores; the one after a
# load orders reads of host memory, which main.rs does. The idle tiles' start and stop touch no tile the protocol uses.
# The host is silicon's (silicon(): only the soft reset value the boot code loads differs under ttsim).
HOST_PRIMITIVES = {'l1_store': 'host_store', 'l1_load': 'host_load', 'l1_store_bytes': 'host_store_bytes',
                   'reg_store': 'host_store_reg', 'reg_load': 'host_load_reg', 'fence_after_store': 'host_fence',
                   'fence_before_load': 'host_fence', 'fence_after_load': 'nop', 'now_ns': 'host_now',
                   'start_idle': 'nop', 'stop_idle': 'nop', 'silicon': 'host_silicon'}
rs_compile.trusted_layer(
    files={'platform.rs'},
    fns={**{f'crate::platform::{name}': kind for name, kind in HOST_PRIMITIVES.items()},
         'crate::tt_backend::wait_done': 'host_wait_done'},
    modules={}, macros={}, tensix_calls=set())

# The host model's layout, as the host sets it up (platform.rs's place: the mesh's rows, worker and
# helper columns), and where it puts what the firmware reads from DRAM and host memory: a scenario's choices, not
# firmware facts.
ROWS = [2, 3, 4, 5, 6, 8, 10, 11]
WORKER_COLUMN = 1
HELPER_COLUMNS = [2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14]
# A chip's DRAM channels' coordinates, each local shard's own channel and its endpoint to it (default_tensix_shards).
CHANNEL_COORDS = [17 | (12 << 6), 17 | (15 << 6), 17 | (18 << 6), 17 | (21 << 6),
                  18 | (12 << 6), 18 | (15 << 6), 18 | (18 << 6), 18 | (21 << 6)]
SHARD_CHANNELS = [0, 1, 2, 3, 7, 6, 5, 4]
SHARD_ENDPOINTS = [17 | (13 << 6), 17 | (17 << 6), 17 | (19 << 6), 17 | (21 << 6),
                   18 | (23 << 6), 18 | (20 << 6), 18 | (16 << 6), 18 | (14 << 6)]
# What each of a chip's channels holds here: the weights, the KV cache, the prefill staging, the RoPE tables.
CH_WEIGHTS, CH_KV, CH_STAGE, CH_ROPE = 0, 1, 2, 3
COORD_CHANNEL = {**{c: k for k, c in enumerate(CHANNEL_COORDS)}, **dict(zip(SHARD_ENDPOINTS, SHARD_CHANNELS))}
KV_SPAN = 1 << 24
STAGE_SPAN = 1 << 24
HOST_LOGITS = 7
HOST_EMBEDDING = 8
FAR = 0x100  # chip c's tile windows over PCIe: (FAR + c) << 32, then (L1, registers) window pairs in local shard order
WINDOW_BYTES = 2 << 20


def pack_init_facts(fw):
    """From Tensix::init (lib.rs's hw_init runs it once, and no job changes them): every pack's row of datums
    (the packer's X bounds, x_end - x_start + 1), PACK_ROW_DATUMS, and the destination Y step of each pack AddrMod,
    PACK_YDST_INCR."""
    init = fw.crate.fns['crate::tensix::Tensix::init']
    found = {'datums': [], 'incr': {}}

    def field(words, name):
        i = words.index(name) if name in words else -1
        return int(words[i + 2].replace('_', ''), 0) if i >= 0 and words[i + 1] == ':' else 0

    def visit(n):
        if isinstance(n, rs_parse.Node):
            if n.kind == 'macro':
                words = [t[1] for t in n.tokens[1:-1]]
                if n.segs[-1] == 'set_pack_addr_mod':
                    found['incr'][int(words[0])] = field(words, 'ydst_incr')
                elif words[:1] == ['SetAdcXx'] and 'ADC_PACK' in words:
                    found['datums'].append(field(words, 'x_end') - field(words, 'x_start') + 1)
            for v in n.f.values():
                visit(v)
        elif isinstance(n, (list, tuple)):
            for x in n:
                visit(x)

    visit(init.node.body)
    if len(found['datums']) != 1 or not found['incr']:
        raise CheckError('Tensix::init: the packer\'s X bounds (one SetAdcXx) and AddrMods not found')
    return dict(PACK_ROW_DATUMS=found['datums'][0], PACK_YDST_INCR={k: v for k, v in found['incr'].items() if v})


def load_facts(fw):
    """The hardware and protocol facts the replay uses, read from the firmware's own source (hw.rs, mesh.rs,
    constants.rs, mesh.rs) as module names, so a change there is followed rather than shadowed by a copy here: the
    control block and layer descriptors, the PCIe exchange block, L1's size, the register bases, the NoC's registers
    and command values, the PCIe tile."""
    def const(path):
        return fw.c.const_value(fw.crate.resolve(fw.crate.root, path.split('::')))

    def base(name):  # tensix::Base's discriminant: the L1 base register's config word
        item = fw.crate.resolve(fw.crate.root, ['tensix', 'Base'], ns='type')
        return next(fw.c.const_int(value, item.node) for vname, _, value, _ in item.node.variants if vname == name)

    K = fw.K
    exchange = fw.crate.resolve(fw.crate.root, ['mesh', 'PcieExchange'])
    noc = {name: const('mesh::noc::' + name) for name in (
        'TARG_ADDR_LO', 'TARG_ADDR_MID', 'TARG_ADDR_HI', 'RET_ADDR_LO', 'RET_ADDR_MID', 'RET_ADDR_HI', 'PACKET_TAG',
        'CTRL', 'AT_LEN_BE', 'AT_DATA', 'CMD_CTRL', 'CMD_BUF_AVAIL', 'COUNTER_CLEAR', 'ID_LOGICAL', 'COUNTER_BASE',
        'MST_REQS_OUTSTANDING_ID0', 'CMD_BUF_OFFSET', 'FIFOS_EMPTY', 'PCIE_COORD', 'CTRL_RD_NONPOSTED',
        'CTRL_WR_NONPOSTED', 'CTRL_AT_POSTED')}
    facts = dict(
        CONTROL=(K['TT_L1_SENTINEL_ADDR'],
                 K['TT_LAYER_DESC_L1_ADDR'] + K['TT_GPT_OSS_MAX_LAYERS'] * K['TT_LAYER_DESC_BYTES']),
        ZEROED=(K['TT_PCIE_EXCHANGE_ADDR'], K['TT_PCIE_EXCHANGE_ADDR'] + fw.c.layout(exchange, exchange.node)[1]),
        L1_BYTES=K['TT_L1_BYTES'],
        NOC0_BASE=const('hw::NOC0_BASE'), NOC_INSTANCE_OFFSET=const('hw::NOC_INSTANCE_OFFSET'),
        TENSIX_CFG_BASE=const('hw::TENSIX_CFG_BASE'), TENSIX_REGFILE_BASE=const('hw::TENSIX_REGFILE_BASE'),
        WALL_CLOCK=const('hw::WALL_CLOCK_0'), WAIT_PACK=const('tensix::WAIT_PACK'),
        WAIT_UNPACK0=const('tensix::WAIT_UNPACK0'), NIU_CFG_0=const('mesh::noc::NIU_CFG_0'), MVMUL_DIM=K['TT_MVMUL_TILE_DIM'],
        MVMUL_TILE_BYTES={'Bf16': K['TT_MVMUL_TILE_DIM'] ** 2 * 2,
                          'Bfp8': K['TT_MVMUL_BFP8_TILE_DATUM_BYTES'] + K['TT_MVMUL_BFP8_TILE_EXP_BYTES']},
        TARG_LO=noc['TARG_ADDR_LO'], TARG_MID=noc['TARG_ADDR_MID'], TARG_HI=noc['TARG_ADDR_HI'],
        RET_LO=noc['RET_ADDR_LO'], RET_MID=noc['RET_ADDR_MID'], RET_HI=noc['RET_ADDR_HI'],
        PACKET_TAG=noc['PACKET_TAG'], CTRL=noc['CTRL'], AT_LEN_BE=noc['AT_LEN_BE'], AT_DATA=noc['AT_DATA'],
        CMD_CTRL=noc['CMD_CTRL'], CMD_BUF_AVAIL=noc['CMD_BUF_AVAIL'], COUNTER_CLEAR=noc['COUNTER_CLEAR'],
        ID_LOGICAL=noc['ID_LOGICAL'], COUNTER_BASE=noc['COUNTER_BASE'], ID0=noc['MST_REQS_OUTSTANDING_ID0'],
        CMD_BUF_OFFSET=noc['CMD_BUF_OFFSET'], FIFOS_EMPTY=noc['FIFOS_EMPTY'], PCIE_COORD=noc['PCIE_COORD'],
        CTRL_RD=noc['CTRL_RD_NONPOSTED'], CTRL_WR=noc['CTRL_WR_NONPOSTED'], CTRL_AT=noc['CTRL_AT_POSTED'],
        # A raw unpack or pack (tti! outside tensix.rs): its unit's L1 base register (tensix::Base), the STALLWAIT
        # conditions whose wait completes its L1 accesses, and whether it writes (a pack: its rows where the
        # packer's base and counters put them, Tile.pacr). Unpacker 0: C1. Unpacker 1: C2
        # (the firmware names no constant for it), or the Matrix Unit (C4): unpacker 1 only fills SrcB, which only
        # the Matrix Unit consumes, and no math instruction finishes before the unpack that filled its SrcB bank
        # (this firmware follows every unpacker 1 unpack with the matrix work that reads it). The packer: C3.
        RAW_UNITS={'unpack0': (base('Unpack0'), const('tensix::WAIT_UNPACK0'), False),
                   'unpack1': (base('Unpack1'), 1 << 2 | const('tensix::WAIT_FPU'), False),
                   'pack': (base('Pack'), const('tensix::WAIT_PACK'), True)},
        # A raw STALLWAIT: the raw units its stall bits hold, and its wait bits' values by name (others order nothing).
        STALL_UNITS={'STALL_PACK': ('pack',), 'STALL_UNPACK': ('unpack0', 'unpack1')},
        WAIT_BITS={name: const('tensix::' + name) for name in ('WAIT_UNPACK0', 'WAIT_PACK', 'WAIT_FPU', 'WAIT_SFPU')},
        # The packer (Tile.pacr, tensix_word): its counters' and ADCs' bits, its strides' config words, and what
        # Tensix::init sets once for every pack (pack_init_facts).
        ADC_PACK=const('isa::ADC_PACK'), CH1_X=const('isa::CH1_X'), CH1_Y=const('isa::CH1_Y'),
        CH1_Z=const('isa::CH1_Z'), CH1_W=const('isa::CH1_W'), PACK_STRIDES=PACK_STRIDES, TENSIX_WORD=tensix_word,
        **pack_init_facts(fw))
    engine.set_facts(**facts)
    globals().update(facts)


IMAGES = {'20b_1chip': ((), 8, 32), '20b_4chips': (('shards32',), 32, 32), '120b_4chips': (('shards32', 'experts128'), 32, 128)}



# ---------------------------------------------------------------------------------------------------------------
# The mesh and the host (tt_backend.rs's configure_mesh, write_token_config, the layer descriptors and main.rs's
# run_command), and the data oracle.

class Mesh:
    def __init__(self, fw, image, commands, layers=2, routing='spread', context=1024, helper_runs=1):
        features, shards, experts = IMAGES[image]
        self.fw = fw
        self.K = fw.K
        self.shards, self.peers, self.experts = shards, min(shards, 8), experts
        self.chips = shards // self.peers
        self.helpers = fw.K['TT_HELPERS']
        self.commands = list(commands)
        self.layers = layers
        self.routing = routing
        self.context = context
        self.helper_runs = helper_runs
        self.host = shards * (1 + self.helpers)
        self.names = [f'shard {p}' for p in range(shards)]
        self.names += [f'helper {h} of shard {s}' for h in range(self.helpers) for s in range(shards)]
        self.names.append('host')
        self.sites = fw.sites
        self.l1_map = fw.l1_map
        self.regions = fw.regions
        self.buffers = fw.buffers
        self.spare = {self.K['TT_PCIE_EXCHANGE_ADDR'] + 44: 1, self.K['TT_L1_CHAIN_CONSUMED_ADDR']: 3}
        self.initial = {}
        self.coords = {}
        for p in range(self.host):
            shard = p % shards
            self.coords[(shard // self.peers, self.coord_of(p))] = p
        self.tiles = []
        self.configure()

    def helper(self, shard, h):
        return self.shards + h * self.shards + shard

    def carries(self, space):
        """Whether a large transfer out of `space` keeps its values (engine.copy): never; the firmware's control never
        depends on tensor data."""
        return False

    def tile_chip(self, p):
        """Tile p's chip."""
        return p % self.shards // self.peers

    def coord_of(self, p):
        shard = p % self.shards
        local = shard % self.peers
        column = WORKER_COLUMN if p < self.shards else HELPER_COLUMNS[(p - self.shards) // self.shards]
        return (ROWS[local] << 6) | column

    def chip_of(self, space):
        if space[0] == 'l1':
            p = space[1]
            return 'host' if p == self.host else p % self.shards // self.peers
        if space[0] in ('kv', 'stage'):
            return space[-1] // self.peers
        return 'host'

    def resolve(self, chip, coord, addr, site):
        """(space, address) of a NoC endpoint as tile on `chip` sees it; space None: read-only data."""
        if isinstance(coord, Unk) or isinstance(addr, Unk):
            raise CheckError(f'{self.sites[site]}: a NoC endpoint from data')
        p = self.coords.get((chip, coord))
        if p is not None:
            if addr >= L1_BYTES:
                raise CheckError(f'{self.sites[site]}: NoC address {addr:#x} on {self.names[p]}, outside L1')
            return ('l1', p), addr
        if coord == PCIE_COORD:
            hi, lo = addr >> 32, addr & M32
            if hi >= FAR:
                target, (window, off) = hi - FAR, divmod(lo, WINDOW_BYTES)
                q = target * self.peers + window // 2
                if target >= self.chips or target == chip or window % 2 or window // 2 >= self.peers:
                    raise CheckError(f'{self.sites[site]}: a PCIe address {addr:#x}, no peer tile\'s L1')
                return ('l1', q), off
            if hi == HOST_LOGITS:
                return ('host', 'logits'), lo
            if hi == HOST_EMBEDDING:
                return None, lo
            raise CheckError(f'{self.sites[site]}: a PCIe address {addr:#x}')
        channel = COORD_CHANNEL.get(coord)
        if channel in (CH_WEIGHTS, CH_ROPE):
            return None, addr
        if channel == CH_KV:
            index, off = divmod(addr & M32, KV_SPAN)
            layer, shard = divmod(index, self.shards)
            return ('kv', layer, shard), off
        if channel == CH_STAGE:
            shard, off = divmod(addr & M32, STAGE_SPAN)
            return ('stage', shard), off
        raise CheckError(f'{self.sites[site]}: NoC coordinate {coord:#x} is no tile or region of chip {chip}')

    def set(self, p, addr, value):
        self.initial[(('l1', p), addr)] = value & M32

    def configure(self):
        """What the host writes before the firmware starts, by the host's own code (tt_backend::configure_mesh,
        write_descriptors, write_token_config: their stores taken as the tiles' starting values), with
        this scenario's placement and DRAM plan: a chip's weights, KV cache, prefill staging and RoPE tables each in a
        channel of their own (CH_*)."""
        K = self.K
        S, P = self.shards, self.peers
        host = self.fw.host
        mesh = host.struct('tt_backend::Mesh', shards=S, chips=self.chips, helpers=self.helpers,
                           helper_runs=self.helper_runs, rows=list(ROWS), channel_coords=list(CHANNEL_COORDS),
                           shard_channels=list(SHARD_CHANNELS), shard_endpoints=list(SHARD_ENDPOINTS),
                           worker_columns=[WORKER_COLUMN] * 4,
                           helper_columns=[HELPER_COLUMNS] * 4,
                           peer_bars=[[(FAR + c) << 32 for c in range(4)] for _ in range(4)])
        host.boot(host.call('tt_backend::configure_mesh', HostPort(self), mesh), self)
        host.boot(host.call('tt_backend::write_descriptors', HostPort(self), mesh, self.layer_refs()), self)
        G = K['TT_MAX_GLOBAL_SHARDS']
        config = host.struct(
            'tt_backend::TokenConfig',
            embeddings=self.weight(0, [0x100000 * s for s in range(G)]), output_norm=self.weight(0x1000000),
            output=self.weight(0x1000000), embedding_dma=[HOST_EMBEDDING << 32] * 4, logits_dma=[HOST_LOGITS << 32] * 4,
            rope_channels=[8 * c + CH_ROPE for c in range(4)], rope_offsets=[0] * 4,
            stage_channels=[8 * (s // P) + CH_STAGE for s in range(G)],
            stage_offsets=[s * STAGE_SPAN for s in range(G)], layers=self.layers)
        host.boot(host.call('tt_backend::write_token_config', HostPort(self), mesh, config), self)
        # The image's bytes aren't modeled; its start zeroes the control words and counters (the replay's own starting
        # values for them too) and lets the tiles go.
        image = [0] * (K['TT_L1_ARC_FW_SCRATCH_ADDR'] + K['TT_L1_ARC_FW_SCRATCH_SIZE'] + 16)
        host.boot(host.call('tt_backend::start_firmware', HostPort(self), mesh, image, False), self)

    def weight(self, offset, stripes=None):
        """A weight in each chip's weights channel at `offset`, or striped a shard (stripe offsets)."""
        K = self.K
        G = K['TT_MAX_GLOBAL_SHARDS']
        return self.fw.host.struct(
            'tt_backend::Weight', l1_coord=[0] * 4, l1_addr=[0] * 4, striped=int(stripes is not None),
            stripe_channels=[8 * (s // self.peers) + CH_WEIGHTS for s in range(G)],
            stripe_offsets=list(stripes) if stripes is not None else [0] * G,
            region_channels=[8 * c + CH_WEIGHTS for c in range(4)], region_offsets=[offset] * 4)

    def layer_refs(self):
        """Every layer's weights and KV cache: a sliding layer's cache is its KV head owner's one piece, every shard of
        the group pointing at it; a full layer's pieces are the group's shards'."""
        K = self.K
        G = K['TT_MAX_GLOBAL_SHARDS']
        per_head = max(self.shards // K['TT_GPT_OSS_KV_HEADS'], 1)
        layers = []
        for layer in range(self.layers):
            sliding = layer % 2 == 0
            pieces = 1 if sliding else per_head
            tokens = min(self.context, K['TT_GPT_OSS_SLIDING_WINDOW']) if sliding else self.context
            blocks = (tokens + 15) // 16
            piece_blocks = -(-blocks // (pieces * K['TT_KV_SPREAD_BLOCKS'])) * K['TT_KV_SPREAD_BLOCKS']
            owners = [(s // per_head * per_head if sliding else s) for s in range(G)]
            layers.append(self.fw.host.struct(
                'tt_backend::Layer',
                weights=[self.weight(0x2000000 + ref * 0x100000) for ref in range(K['TT_LAYER_REF_ATTENTION_CACHE'])],
                kv_channels=[8 * (s // self.peers) + CH_KV for s in range(G)],
                kv_offsets=[(layer * self.shards + o) * KV_SPAN if o < self.shards else 0 for o in owners],
                kv_pieces=pieces, kv_value_offset=piece_blocks * K['TT_ATTENTION_KEY_BLOCK_BYTES']))
        return layers

    def route(self, call, position):
        """The router's top four: one hot set, or spread by a call's position."""
        if self.routing == 'hot':
            return [3, 0, 2, 1]
        experts, chosen, x = self.experts, [], (call * 7919 + position * 104729) % 2 ** 31
        while len(chosen) < 4:
            x = (x * 1103515245 + 12345) % 2 ** 31
            if x % experts not in chosen:
                chosen.append(x % experts)
        return chosen

    def idle(self, p, op, engine):
        """A participant blocked at the end: helpers wait for tasks, shards for GO; anything else is a deadlock."""
        if p >= self.shards and p < self.host:
            K = self.K
            tasks = {(('l1', p), K['TT_L1_HELPER_TASK_ADDR'] + 12), (('l1', p), K['TT_L1_PREFILL_TASK_ADDR'])}
            words = engine.op_words(p, op) if op[0] == 'spin' else []
            return bool(words) and set(words) <= tasks  # not a wait on NoC counts, which reads no L1 word
        if op[0] == 'spin':
            words = engine.op_words(p, op)
            return words == [(('l1', p), self.K['TT_L1_GO_ADDR'])]
        return False


class HostPort:
    """The host participant as the host's trusted layer (platform.rs's primitives) drives the tiles: each primitive as engine ops. A
    tile is a shard's (slot 0) or one of its helpers' (slot 1 + helper)."""

    def __init__(self, mesh):
        self.mesh = mesh

    def tile(self, shard, slot):
        return shard if slot == 0 else self.mesh.helper(shard, slot - 1)

    def host_store(self, shard, slot, addr, words, site):
        words = list(words)
        yield ('hwrite', ('l1', self.tile(shard, slot)), addr, 4 * len(words), words, site)

    def host_store_bytes(self, shard, slot, addr, data, site):
        """The image: bytes the replay doesn't model."""
        yield ('hwrite', ('l1', self.tile(shard, slot)), addr, len(data), None, site)

    def host_store_reg(self, shard, slot, addr, value, site):
        """A tile register (its resets): the replay starts with the firmware running and doesn't model them."""
        return
        yield

    def host_load_reg(self, shard, slot, addr, site):
        return 0
        yield

    def host_load(self, shard, slot, addr, site):
        return (yield ('hread', ('l1', self.tile(shard, slot)), addr, 4, site))

    def host_fence(self, site):
        """Applied at once, not a step of its own: the host takes no extra turn in the replay's schedule."""
        engine = getattr(self.mesh, 'engine', None)
        if engine is not None:
            engine.host_fence(self.mesh.host)
        return
        yield

    def host_now(self, site):
        return 0
        yield

    def host_silicon(self, site):
        return True
        yield

    def host_wait_done(self, shards, max_polls, max_seconds, begin, site):
        """tt_backend::wait_done: until shard 0's sentinel says the command finished."""
        yield ('hwait', ('l1', 0), self.mesh.K['TT_L1_SENTINEL_ADDR'], self.mesh.K['TT_SENTINEL_TOKEN'], site)
        return True


class Host:
    """The host participant: each command by the host's own code (tt_backend::token or prefill, issue and, after a
    prefill, end_prefill), then, if the command wrote logits, main.rs's read of them."""

    def __init__(self, mesh):
        self.mesh = mesh
        self.p = mesh.host

    def run(self):
        mesh, K = self.mesh, self.mesh.K
        host, port = mesh.fw.host, HostPort(mesh)
        for kind, position, count, flags in mesh.commands:
            logits = bool(flags & K['TT_TOKEN_FLAG_LOGITS'])
            if kind == 'prefill':
                tokens = [1000 + t for t in range(count)]
                yield from host.call('tt_backend::prefill', port, mesh.shards, tokens, position, logits)
            else:
                yield from host.call('tt_backend::token', port, mesh.shards, 100 + position, position, logits)
            if not (yield from host.call('tt_backend::issue', port, mesh.shards, 1, 0.0)):
                raise CheckError('host: the command did not finish')
            if kind == 'prefill':
                yield from host.call('tt_backend::end_prefill', port, mesh.shards)
            if logits:
                yield ('hread', ('host', 'logits'), 0, K['TT_GPT_OSS_VOCAB'] * 4, 'host')


# The host crate's root and the files that hold its side of the protocol (the device protocol, the constants it shares
# with the firmware, and the trusted layer under it). The crate is read as those modules alone: the root's
# declarations of them (HOST_ROOT's other items unread), so the rest of the program (the parsers, the tokenizer,
# Harmony, the proxy's MVMUL) is outside the replay; of platform.rs, which the subset can't read, only its primitives'
# signatures (HOST_PRIMITIVES).
HOST_ROOT = 'main.rs'
HOST_PROTOCOL_FILES = {'tt_backend.rs', 'constants.rs', 'platform.rs'}
HOST_MOD = re.compile(r'(?:#\[path = "([^"]*)"\]\s*)?(?:pub )?mod (\w+);')


def primitive_signatures(text):
    """platform.rs's primitives (HOST_PRIMITIVES) as items with empty bodies: their one-line signatures, as written."""
    items = []
    for name in HOST_PRIMITIVES:
        m = re.search(rf'^pub fn {name}\(.*\) (?:-> \S+ )?\{{$', text, re.M)
        if m is None:
            raise CheckError(f'platform.rs: no primitive {name} (a one-line `pub fn {name}(..) {{`)')
        items.append(m[0] + '}')
    return '\n'.join(items)


def protocol_root(text):
    """The crate root's `mod` declarations of the protocol's files (HOST_PROTOCOL_FILES)."""
    return '\n'.join(m[0] for m in HOST_MOD.finditer(text)
                     if (m[1] or m[2] + '.rs').rsplit('/', 1)[-1] in HOST_PROTOCOL_FILES)


class HostCode:
    """The host's side of the protocol (src/host), parsed and compiled as written, as the firmware is; the host
    participant runs its functions."""

    def __init__(self, src, sites, read):
        root = src + '/' + HOST_ROOT

        def protocol_read(path):
            if path == root:
                return protocol_root(read(path))
            if path.rsplit('/', 1)[-1] == 'platform.rs':
                return primitive_signatures(read(path))
            return read(path) if path.rsplit('/', 1)[-1] in HOST_PROTOCOL_FILES else ''
        self.crate = rs_compile.Crate(src, None, (), protocol_read, root_file=HOST_ROOT)
        self.c = rs_compile.Compiler(self.crate, sites, overflow_checks=True)
        self.c.env.update(rs_rt.names())
        self.c.env.update({'UNK': UNK, 'NONE': rs_compile.NONE, 'Opt': rs_compile.Opt, 'LRef': LRef,
                           'PlaceRef': rs_compile.PlaceRef, 'EnumVal': rs_compile.EnumVal, 'cp': rs_compile.cp,
                           'Slice': rs_compile.Slice})
        self.fns = {}
        for name in ('configure_mesh', 'write_descriptors', 'write_token_config', 'start_firmware', 'stop_firmware',
                     'token', 'prefill', 'end_prefill', 'issue'):
            name = 'tt_backend::' + name
            self.fns[name] = self.c.fn_name(self.crate.resolve(self.crate.root, name.split('::')))
        self.c.compile_all()

    def call(self, name, port, *args):
        return self.c.env[self.fns[name].name](port, *args)

    def struct(self, name, **fields):
        """A value of one of the crate's structs, every field given."""
        item = self.crate.resolve(self.crate.root, name.split('::'), ns='type')
        o = object.__new__(self.c.env[self.c.struct_class(item)])
        for f in item.node.fields:
            setattr(o, f[0], fields.pop(f[0]))
        assert not fields, fields
        return o

    @staticmethod
    def boot(gen, mesh):
        """Runs a host function before the firmware starts (start_brisc_firmware releases the resets after the host's
        stores): its stores become the tiles' starting values (Mesh.initial), a read back sees them, a wait is
        refused."""
        value = None
        while True:
            try:
                op = gen.send(value)
            except StopIteration as e:
                if e.value not in (None, 0):  # tt_backend.rs's OK
                    raise CheckError(f'host: a write before the firmware starts refused ({e.value})')
                return
            if op[0] == 'hwrite':
                for i, v in enumerate(op[4] or ()):
                    mesh.set(op[1][1], op[2] + 4 * i, v)
            elif op[0] == 'hread':  # a read back, to land what came before
                value = mesh.initial.get((op[1], op[2]), 0)
            else:
                raise CheckError(f'host: {op[0]} before the firmware starts')
            if op[0] != 'hread':
                value = None


# ---------------------------------------------------------------------------------------------------------------
# The firmware: the crate compiled once per image.

DATA_ORACLES = {
    # The router's top four come from the Tensix's sort of the logits (data). The checker supplies them per scenario:
    # one hot set, or spread by the command's position and the call.
    'crate::moe::top4': 'route',
}


def read_file(path):
    with open(path) as f:
        return f.read()


class Firmware:
    def __init__(self, src, gen, host, image, read=None, mutate=None, extra_features=()):
        """`host`: the host's crate (src/host); `extra_features`: cargo features beyond the image's (the
        self-test's profile build)."""
        features, self.shards, self.experts = IMAGES[image]
        features += tuple(extra_features)
        read = read or read_file
        if mutate is not None:
            base_read = read
            read = lambda path: mutate(path, base_read(path))
        self.sites = []
        self.crate = rs_compile.Crate(src, gen, features, read)
        self.c = rs_compile.Compiler(self.crate, self.sites, overflow_checks=True)
        self.c.env.update(rs_rt.names())
        self.c.env.update({'UNK': UNK, 'NONE': rs_compile.NONE, 'Opt': rs_compile.Opt, 'LRef': LRef,
                           'PlaceRef': rs_compile.PlaceRef, 'EnumVal': rs_compile.EnumVal, 'cp': rs_compile.cp,
                           'Slice': rs_compile.Slice})
        consts = self.crate.root.types['constants']
        self.K = {name: self.c.const_value(item) for name, item in consts.items.items()
                  if isinstance(item, rs_compile.Item) and item.kind == 'const'}
        load_facts(self)
        self.install_oracles()
        main = self.crate.resolve(self.crate.root, ['entry', 'brisc_main'])
        self.main = self.c.fn_name(main)
        self.c.compile_all()
        self.l1_map, self.regions, self.buffers = self.layout()
        self.host = HostCode(host, self.sites, read)

    def rust_where(self, tb):
        """The Rust statement a Python traceback ended in (the compiler marks each statement)."""
        where = '?'
        while tb is not None:
            name = tb.tb_frame.f_code.co_filename
            src = self.c.sources.get(name)
            if src is not None:
                lines = src.split('\n')[:tb.tb_lineno]
                mark = next((x.split('# @', 1)[1] for x in reversed(lines) if '# @' in x), None)
                if mark:
                    where = mark
            tb = tb.tb_next
        return where

    def install_oracles(self):
        for fq, kind in DATA_ORACLES.items():
            item = self.crate.fns[fq]
            fn = rs_compile.Fn(item, 'oracle_' + kind, True, None, None)
            self.c.fns[item] = fn
            self.c.env['oracle_' + kind] = self.oracle_route

    def oracle_route(self, T, logits):
        """moe::top4's result: four experts and their weights (data)."""
        mesh = T.mesh
        K = self.K
        position = mesh.engine.read_value(('l1', T.p), K['TT_L1_LAYER_POSITION_ADDR'], 4)
        command = mesh.engine.read_value(('l1', T.p), K['TT_L1_COMMAND_ADDR'], 4)
        if T.oracle_key != (command, position):
            T.oracle_key, T.oracle_calls = (command, position), Counter()
        # The logits' address names the row (prefill's batch slot, or decode's one vector), and the calls before
        # with that address its layer and batch: whichever tile computes a row's top four gets the same experts.
        T.oracle_calls[logits] += 1
        experts = mesh.route(T.oracle_calls[logits] * 977 + logits, position)
        return experts, [UNK] * 4
        yield

    def layout(self):
        """layout.rs's L1_MAP evaluated: every stage's buffers, merged; the region names for messages; and every
        buffer, unmerged (a raw unpack's footprint)."""
        item = self.crate.resolve(self.crate.root, ['layout', 'L1_MAP'])
        stages = self.c.const_value(item)
        ranges = []
        for regions in stages:
            for r in regions.r[:regions.n]:
                ranges.append((r.addr, r.addr + r.bytes))
        # The control block the host and firmware share (constants.rs's TT_L1_* words) is named too.
        names = {}
        for name, value in self.K.items():
            if name.endswith('_ADDR') and isinstance(value, int) and value < L1_BYTES and \
                    not name.endswith(('_COORD_ADDR', '_SRC_ADDR')):
                names.setdefault(value, name[3:-5])
        ctrl = [a for a in names if 0x12000 <= a < 0x14000]
        if ctrl:
            ranges.append((min(ctrl), max(ctrl) + 64))
        ranges.sort()
        merged = []
        for a, b in ranges:
            if merged and a <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], b))
            else:
                merged.append((a, b))
        starts = sorted(names)
        return merged, (starts, [names[a] for a in starts]), sorted(set(ranges))

    def scenario(self, image, commands, routing='spread', layers=2, wrap=0):
        """`wrap`: the strip chain's counts (each tile's arrival and consumption words and the strips it has taken
        and sent) start `wrap` short of 2^32, as on a tile that has run that long, so a slot or parity taken from a
        count instead of carried fails across the wrap."""
        mesh = Mesh(self, image, commands, layers=layers, routing=routing)
        statics = list(self.c.static_init)
        if wrap:
            start = (1 << 32) - wrap
            for p in range(mesh.host):
                for name in ('TT_L1_CHAIN_ARRIVED_ADDR', 'TT_L1_CHAIN_CONSUMED_ADDR'):
                    mesh.set(p, self.K[name], start)
            for item, index in self.c.statics.items():
                if item.fq.split('::')[-2:] in (['groups', 'UP'], ['groups', 'DOWN']):
                    statics[index] = start
        engine = Engine(mesh)
        mesh.engine = engine
        mesh.tiles = [Tile(mesh, p, statics) for p in range(mesh.host)]
        main = self.c.env[self.main.name]
        gens = [main(t) for t in mesh.tiles] + [Host(mesh).run()]
        engine.run(gens)
        return engine.result


WORKLOADS = {
    'prefill then decode': (('prefill', 0, 20, 1), ('token', 20, 1, 1), ('token', 21, 1, 0)),
    'prefill across the wrap, one hot set of experts': (('prefill', 120, 24, 0),),
    'decode with helpers': (('token', 520, 1, 1),),
    # Full-attention batches that split each quarter's positions over the shard's group (spans): two spans a quarter
    # across chips and four on one chip, then four and eight.
    'prefill with spans': (('prefill', 32800, 16, 0),),
    'prefill with more spans': (('prefill', 66000, 16, 0),),
}


# The strip chain's counts started this short of 2^32 (Firmware.scenario's `wrap`), on the workload whose expert
# passes run the chain.
WRAP = 5


def scenarios(images):
    for image in images:
        for workload, commands in WORKLOADS.items():
            routing = 'hot' if 'hot' in workload else 'spread'
            yield f'{image}, {workload}', image, commands, routing, 0
        commands = WORKLOADS['prefill across the wrap, one hot set of experts']
        yield f'{image}, strip chain counts {WRAP} short of 2^32', image, commands, 'hot', WRAP


def report(label, result):
    print(f'{label}: {sum(v for k, v in result.stats.items() if k.startswith("NoC"))} NoC commands; ' +
          ('FAIL' if result.errors else 'ok'), flush=True)
    for message in result.errors[:20]:
        print('  ' + message)
    if len(result.errors) > 20:
        print(f'  ... {len(result.errors) - 20} more')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--src', required=True)
    parser.add_argument('--gen', required=True)
    parser.add_argument('--host', required=True)
    parser.add_argument('--image', action='append')
    parser.add_argument('--only')
    args = parser.parse_args()
    images = args.image or list(IMAGES)
    failed = False
    for image in images:
        try:
            fw = Firmware(args.src, args.gen, args.host, image)
        except (Refusal, rs_parse.ParseError) as e:
            print(f'{image}: refused: {e}')
            return 1
        for label, img, commands, routing, wrap in scenarios([image]):
            if args.only and args.only not in label:
                continue
            result = fw.scenario(img, commands, routing, wrap=wrap)
            report(label, result)
            failed |= bool(result.errors)
    return int(failed)

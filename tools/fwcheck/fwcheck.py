#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Static check of the Rust firmware's cross-tile protocols, replayed from its source (Python 3.12+, stdlib only;
every input path is an argument, nothing is spawned).

Usage: python3 fwcheck.py --src SRC --gen GEN [--quick] [--image NAME] [--self-test]
  SRC: the crate's src directory (src/fw); GEN: its generated modules (_out/fw/gen).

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
- a NoC transfer never reads bytes BRISC stored without draining them first (fence_l1, or a read back);
- a BRISC load never hits a line its L0 data cache held from before another agent wrote it (a fence() in between);
- every NoC and L1 access lies in the image's L1 map (layout.rs's L1_MAP, evaluated from the source);
- branches never depend on data the replay doesn't model (values the Tensix computes); the router's choice is the one
  such value, supplied per scenario (DATA_ORACLES).
"""

import argparse
import bisect
import os
import sys
import unittest
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rs_parse  # noqa: E402
import rs_compile  # noqa: E402
import rs_rt  # noqa: E402
from rs_compile import UNK, Unk, DataControl, LRef, Refusal  # noqa: E402

M32 = 0xFFFFFFFF
MMIO = 0xFF000000  # addresses from here up are registers, not L1
# The host model's layout, as the host sets it up (tt_backend.cpp's default_tensix_shards: the mesh's rows, worker and
# helper columns), and where it puts what the firmware reads from DRAM and host memory: a scenario's choices, not
# firmware facts.
ROWS = [2, 3, 4, 5, 6, 8, 10, 11]
WORKER_COLUMN = 1
HELPER_COLUMNS = [2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14]
DRAM_WEIGHTS = 17 | (13 << 6)
DRAM_KV = 17 | (17 << 6)
DRAM_STAGE = 17 | (19 << 6)
DRAM_ROPE = 17 | (21 << 6)
KV_SPAN = 1 << 24
STAGE_SPAN = 1 << 24
HOST_LOGITS = 7
HOST_EMBEDDING = 8
FAR = 0x100  # 64-bit PCIe windows: (FAR + participant) << 32 | L1 address


def load_facts(fw):
    """The hardware and protocol facts the replay uses, read from the firmware's own source (hw.rs, noc.rs,
    constants.rs, mesh.rs) as module names, so a change there is followed rather than shadowed by a copy here: the
    control block and layer descriptors, the PCIe exchange block, L1's size, the register bases, the NoC's registers
    and command values, the PCIe tile."""
    def const(path):
        return fw.c.const_value(fw.crate.resolve(fw.crate.root, path.split('::')))

    K = fw.K
    exchange = fw.crate.resolve(fw.crate.root, ['mesh', 'PcieExchange'])
    noc = {name: const('noc::' + name) for name in (
        'TARG_ADDR_LO', 'TARG_ADDR_MID', 'TARG_ADDR_HI', 'RET_ADDR_LO', 'RET_ADDR_MID', 'RET_ADDR_HI', 'PACKET_TAG',
        'CTRL', 'AT_LEN_BE', 'AT_DATA', 'CMD_CTRL', 'CMD_BUF_AVAIL', 'COUNTER_CLEAR', 'ID_LOGICAL', 'COUNTER_BASE',
        'MST_REQS_OUTSTANDING_ID0', 'CMD_BUF_OFFSET', 'FIFOS_EMPTY', 'PCIE_COORD', 'CTRL_RD_NONPOSTED',
        'CTRL_WR_NONPOSTED', 'CTRL_AT_POSTED')}
    g = globals()
    g.update(
        CONTROL=(K['TT_L1_SENTINEL_ADDR'],
                 K['TT_LAYER_DESC_L1_ADDR'] + K['TT_GPT_OSS_MAX_LAYERS'] * K['TT_LAYER_DESC_BYTES']),
        EXCHANGE=(K['TT_PCIE_EXCHANGE_ADDR'], K['TT_PCIE_EXCHANGE_ADDR'] + fw.c.layout(exchange, exchange.node)[1]),
        L1_BYTES=K['TT_L1_BYTES'],
        NOC0_BASE=const('hw::NOC0_BASE'), NOC_INSTANCE_OFFSET=const('hw::NOC_INSTANCE_OFFSET'),
        TENSIX_CFG_BASE=const('hw::TENSIX_CFG_BASE'), TENSIX_REGFILE_BASE=const('hw::TENSIX_REGFILE_BASE'),
        WALL_CLOCK=const('hw::WALL_CLOCK_0'), WAIT_PACK=const('tensix::WAIT_PACK'),
        WAIT_UNPACK0=const('tensix::WAIT_UNPACK0'), NIU_CFG_0=const('noc::NIU_CFG_0'), MVMUL_DIM=K['TT_MVMUL_TILE_DIM'],
        MVMUL_TILE_BYTES={'Bf16': K['TT_MVMUL_TILE_DIM'] ** 2 * 2,
                          'Bfp8': K['TT_MVMUL_BFP8_TILE_DATUM_BYTES'] + K['TT_MVMUL_BFP8_TILE_EXP_BYTES']},
        TARG_LO=noc['TARG_ADDR_LO'], TARG_MID=noc['TARG_ADDR_MID'], TARG_HI=noc['TARG_ADDR_HI'],
        RET_LO=noc['RET_ADDR_LO'], RET_MID=noc['RET_ADDR_MID'], RET_HI=noc['RET_ADDR_HI'],
        PACKET_TAG=noc['PACKET_TAG'], CTRL=noc['CTRL'], AT_LEN_BE=noc['AT_LEN_BE'], AT_DATA=noc['AT_DATA'],
        CMD_CTRL=noc['CMD_CTRL'], CMD_BUF_AVAIL=noc['CMD_BUF_AVAIL'], COUNTER_CLEAR=noc['COUNTER_CLEAR'],
        ID_LOGICAL=noc['ID_LOGICAL'], COUNTER_BASE=noc['COUNTER_BASE'], ID0=noc['MST_REQS_OUTSTANDING_ID0'],
        CMD_BUF_OFFSET=noc['CMD_BUF_OFFSET'], FIFOS_EMPTY=noc['FIFOS_EMPTY'], PCIE_COORD=noc['PCIE_COORD'],
        CTRL_RD=noc['CTRL_RD_NONPOSTED'], CTRL_WR=noc['CTRL_WR_NONPOSTED'], CTRL_AT=noc['CTRL_AT_POSTED'])
    g['CMDBUF_REGS'] = {g[r] for r in ('TARG_LO', 'TARG_MID', 'TARG_HI', 'RET_LO', 'RET_MID', 'RET_HI', 'PACKET_TAG',
                                       'CTRL', 'AT_LEN_BE', 'AT_DATA', 'CMD_CTRL')}


IMAGES = {'20b_1chip': ((), 8, 32), '20b_4chips': (('shards32',), 32, 32), '120b_4chips': (('shards32', 'experts128'), 32, 128)}


class CheckError(Exception):
    pass


# ---------------------------------------------------------------------------------------------------------------
# The engine: vector clocks over the words the tiles write and wait on.

class Access:
    __slots__ = ('who', 'stop', 'where', 'write', 'remote', 'noc', 'read', 'obs', 'issue')

    def __init__(self, who, stop, where, write, remote, noc, issue):
        self.who, self.stop, self.where, self.write, self.remote, self.noc = who, stop, where, write, remote, noc
        self.read = False
        self.obs = None  # (participant, its stamp) that saw this write land (a wait that observed it)
        self.issue = issue


class Shadow:
    """A space's bytes, as cells of [last write, reads since]."""

    def __init__(self):
        self.starts = [0]
        self.cells = [[None, []]]

    def split(self, at):
        i = bisect.bisect_right(self.starts, at) - 1
        if self.starts[i] != at:
            w, reads = self.cells[i]
            self.starts.insert(i + 1, at)
            self.cells.insert(i + 1, [w, list(reads)])

    def range(self, lo, hi):
        self.split(lo)
        self.split(hi)
        i = bisect.bisect_left(self.starts, lo)
        j = bisect.bisect_left(self.starts, hi)
        return zip(self.starts[i:j], self.cells[i:j])


class Word:
    """A 4-byte word's value and its writes (the last one's access and stamp; the history of a waited counter)."""
    __slots__ = ('value', 'access', 'stamp', 'history', 'waited', 'cursor', 'spun', 'base', 'writers')

    def __init__(self, value):
        self.value = value
        self.access = None
        self.stamp = None
        self.history = []  # (value, stamp, access) of every remote or host write
        self.waited = 0  # writes awaited (history entries)
        self.cursor = 0
        self.spun = 0  # history entries a wait loop has already left on (or that the owner's own store superseded)
        self.base = value
        self.writers = set()


RENDERED = {}


def chain(gen):
    """Where a participant is: its generators' code, outermost first."""
    codes = []
    while gen is not None and hasattr(gen, 'gi_code'):
        codes.append(gen.gi_code)
        gen = gen.gi_yieldfrom
    return tuple(codes)


def fn_label(name):
    if name.startswith('f_'):
        base = name[2:].rsplit('_', 1)[0]
        return base.replace('__', '::')
    return None


class Result:
    def __init__(self):
        self.errors = []
        self.races = Counter()
        self.unread = Counter()
        self.stats = Counter()


class Engine:
    def __init__(self, mesh):
        self.mesh = mesh
        self.names = mesh.names
        self.count = len(mesh.names)
        self.clock = [[0] * self.count for _ in mesh.names]
        self.pending = [[] for _ in mesh.names]
        self.tensix_pending = [[] for _ in mesh.names]  # the typed jobs' L1 accesses, until a Tensix wait
        self.shadows = {}
        self.words = {}  # (space, addr) -> Word
        self.addrs = {}  # space -> addresses in words
        self.result = Result()
        self.reported = set()
        self.sites = mesh.sites
        self.l1_map = mesh.l1_map
        self.region_starts, self.region_names = mesh.regions
        self.spare = mesh.spare
        self.cur_where = ()
        self.override = None  # ((space, addr), value): a word's value as a wait loop's condition sees it (spin_step)

    def error(self, message):
        if message not in self.reported:
            self.reported.add(message)
            self.result.errors.append(message)

    def tick(self, p):
        self.clock[p][p] += 1
        return self.clock[p][p]

    def merge(self, p, stamp):
        clock = self.clock[p]
        changed = False
        for i, v in enumerate(stamp):
            if v > clock[i]:
                clock[i] = v
                changed = True
        if changed and p < len(self.mesh.tiles):
            self.mesh.tiles[p].new_epoch(tuple(clock))

    def name(self, space):
        return self.names[space[1]] if space[0] == 'l1' else ' '.join(str(x) for x in space)

    def region(self, space, addr):
        if space[0] != 'l1':
            return space[0]
        i = bisect.bisect_right(self.region_starts, addr) - 1
        return self.region_names[i] if i >= 0 else f'{addr:#x}'

    def where(self, site):
        if isinstance(site, tuple):
            key = site
            if key not in RENDERED:
                codes, inner = site
                names = [fn_label(c.co_name) for c in codes]
                names = [n for n in names if n]
                outer = [n for n in names if not n.startswith('noc::')]
                if outer and outer[-1] != names[-1]:
                    names = outer[:-1] + [outer[-1] + '>' + next(n for n in names[len(outer):] if n.startswith('noc::'))] \
                        if False else outer + [n for n in names if n.startswith('noc::')][:1]
                RENDERED[key] = '>'.join(names[-6:]) + f' ({self.where(inner)})'
            return RENDERED[key]
        return self.sites[site] if isinstance(site, int) else site

    def ordered(self, w, p):
        """Does w (a write or read access) happen before participant p's current point?"""
        clock = self.clock[p]
        if w.stop is not None and clock[w.who] >= w.stop:
            return True
        if w.obs is not None:
            o, s = w.obs
            return clock[o] >= s
        return False

    def access(self, p, space, addr, size, write, site, noc=False, observed=None, l0=None):
        stamp = self.tick(p)
        if size <= 0:
            self.error(f'{self.names[p]} {self.where(site)}: an access of {size} bytes at {addr:#x} on '
                       f'{self.name(space)}')
            return None
        if space[0] == 'l1' and self.l1_map:
            i = bisect.bisect_right(self.l1_map, (addr, L1_BYTES)) - 1
            if i < 0 or self.l1_map[i][1] < addr + size:
                self.error(f'{self.names[p]} {self.where((self.cur_where, site))}: {"writes" if write else "reads"} {size} bytes at '
                           f'{addr:#x} on {self.name(space)}, outside the L1 map')
        a = Access(p, None if noc else stamp, (self.cur_where, site), write, space != ('l1', p), noc, stamp)
        shadow = self.shadows.get(space)
        if shadow is None:
            shadow = self.shadows[space] = Shadow()
        for at, cell in shadow.range(addr, addr + size):
            w, reads = cell
            if w is not None:
                if not write:
                    w.read = True
                if w is not observed and not self.ordered(w, p):
                    self.race(space, at, w, a)
                if l0 is not None and w.who is not None and (w.who != p or w.noc) and not self.before_fill(w, l0):
                    self.error(f'{self.names[p]} {self.where(site)}: loads {self.region(space, at)} ({at:#x}), '
                               f'which {self.where(w.where)} ({self.names[w.who]}) wrote after the line entered '
                               f'the L0 data cache; a fence() must come between')
            if write:
                for r in reads:
                    if not self.ordered(r, p):
                        self.race(space, at, r, a)
                if w is not None and w.remote and w.noc and not w.read:
                    self.result.unread[(self.region(space, at), self.where(w.where))] += 1
                cell[0] = a
                cell[1] = []
            else:
                if len(reads) > 8:
                    reads[:] = [r for r in reads if not self.ordered(r, p)]
                reads.append(a)
        return a

    def before_fill(self, w, l0):
        fill_clock, own, who = l0
        if w.obs is not None:
            o, s = w.obs
            if (own if o == who else fill_clock[o]) >= s:
                return True
        if w.stop is None:
            return False
        return (own if w.who == who else fill_clock[w.who]) >= w.stop

    def race(self, space, addr, a, b):
        first, second = sorted((f'{self.names[a.who]} {self.where(a.where)}', f'{self.names[b.who]} {self.where(b.where)}'))
        self.result.races[(self.region(space, addr), first, second, self.name(space))] += 1

    # Words: values in each space.
    def word(self, space, addr):
        key = (space, addr)
        w = self.words.get(key)
        if w is None:
            w = self.words[key] = Word(self.default(space, addr))
            self.addrs.setdefault(space, set()).add(addr)
        return w

    def read_value(self, space, addr, size):
        if self.override is not None and self.override[0] == (space, addr & ~3):
            v = self.override[1]
            return v if size == 4 or isinstance(v, Unk) else (v >> ((addr & 3) * 8)) & ((1 << (8 * size)) - 1)
        w = self.words.get((space, addr & ~3))
        if w is None:
            v = self.default(space, addr & ~3)
            if size == 4 or isinstance(v, Unk):
                return v
            return (v >> ((addr & 3) * 8)) & ((1 << (8 * size)) - 1)
        v = w.value
        if size == 4 or isinstance(v, Unk):
            return v
        shift = (addr & 3) * 8
        return (v >> shift) & ((1 << (8 * size)) - 1)

    def write_value(self, space, addr, size, value, a, p, remote):
        base = addr & ~3
        w = self.word(space, base)
        if size != 4:
            if isinstance(value, Unk) or isinstance(w.value, Unk):
                value = UNK
            else:
                shift = (addr & 3) * 8
                mask = ((1 << (8 * size)) - 1) << shift
                value = (w.value & ~mask) | ((value << shift) & mask)
        w.value = value
        w.access = a
        w.stamp = tuple(self.clock[p])
        if remote:
            w.history.append((value, w.stamp, a))
            w.writers.add(p)
        else:
            w.spun = len(w.history)

    def default(self, space, addr):
        """A word nothing has written: the host's setup value; else zero in the control block, data elsewhere."""
        v = self.mesh.initial.get((space, addr))
        if v is not None:
            return v
        return 0 if space[0] == 'l1' and (CONTROL[0] <= addr < CONTROL[1] or EXCHANGE[0] <= addr < EXCHANGE[1]) \
            else UNK

    def invalidate(self, space, addr, size):
        """Bytes overwritten with data the replay doesn't model (outside the control block, forgotten)."""
        lo, hi = addr & ~3, addr + size
        if lo < CONTROL[1] and hi > CONTROL[0] and space[0] == 'l1':
            for base in range(max(lo, CONTROL[0]), min(hi, CONTROL[1]), 4):
                self.word(space, base).value = UNK
        addrs = self.addrs.get(space)
        if not addrs:
            return
        if (hi - lo) // 4 < len(addrs):
            gone = [b for b in range(lo, hi, 4) if b in addrs and not CONTROL[0] <= b < CONTROL[1]]
        else:
            gone = [b for b in addrs if lo <= b < hi and not CONTROL[0] <= b < CONTROL[1]]
        for b in gone:
            addrs.discard(b)
            del self.words[(space, b)]

    # The run.
    def run(self, gens):
        n = self.count
        ops = [None] * n
        sends = [None] * n
        done = [False] * n
        progress = True
        while progress:
            progress = False
            for p in range(n):
                gen = gens[p]
                while not done[p]:
                    if ops[p] is None:
                        try:
                            ops[p] = gen.send(sends[p])
                        except StopIteration:
                            done[p] = True
                            break
                        except rs_rt.FirmwareError as e:
                            self.error(f'{self.names[p]} {self.where(e.site)}: {e}')
                            done[p] = True
                            break
                        except DataControl as e:
                            self.error(f'{self.names[p]} {self.mesh.fw.rust_where(e.__traceback__)}: a branch on data '
                                       'the replay doesn\'t model (a value the Tensix or a data transfer produced)')
                            done[p] = True
                            break
                        except CheckError as e:
                            self.error(f'{self.names[p]}: {e}')
                            done[p] = True
                            break
                        except IndexError as e:
                            self.error(f'{self.names[p]} {self.mesh.fw.rust_where(e.__traceback__)}: an index out of '
                                       'bounds (the firmware panics: the tile stops)')
                            done[p] = True
                            break
                    op = ops[p]
                    try:
                        if op[0] == 'spin':
                            ok = self.spin_ready(p, op)
                        elif op[0] == 'wait_reached':
                            ok = self.reached_ready(p, op)
                        elif op[0] == 'hwait':
                            ok = self.hwait_ready(op)
                        else:
                            ok = True
                    except (CheckError, DataControl) as e:
                        site = op[2] if op[0] == 'spin' else op[-1]
                        self.error(f'{self.names[p]} {self.where((chain(gen), site))}: '
                                   f'{e or "a wait on data the replay doesn\'t model"}')
                        done[p] = True
                        break
                    if not ok:
                        break
                    self.cur_where = chain(gen)
                    try:
                        sends[p] = self.step(p, op)
                    except CheckError as e:
                        self.error(f'{self.names[p]}: {e}')
                        done[p] = True
                        break
                    except DataControl:
                        self.error(f'{self.names[p]} {self.where(op[2])}: a wait on data the replay doesn\'t model')
                        done[p] = True
                        break
                    ops[p] = None
                    progress = True
        self.finish(gens, ops, done)

    def traceback(self, gen):
        frame = gen
        last = None
        while frame is not None:
            last = frame
            frame = getattr(frame, 'gi_yieldfrom', None)
            if frame is not None and not hasattr(frame, 'gi_code'):
                break
        code = last.gi_code if last is not None else None
        return code.co_filename if code else '?'

    def finish(self, gens, ops, done):
        mesh = self.mesh
        for p in range(self.count):
            if done[p] or ops[p] is None:
                continue
            op = ops[p]
            if mesh.idle(p, op, self):
                continue
            if op[0] in ('spin', 'wait_reached'):
                site = op[2] if op[0] == 'spin' else op[3]
                words = ', '.join(self.describe_word(p, a) for a in self.op_words(p, op))
                self.error(f'{self.names[p]} {self.where(site)}: waits forever ({words})')
            elif op[0] == 'hwait':
                self.error(f'host: waits forever for {self.name(op[1])} {op[2]:#x}')
        if any(e for e in self.result.errors if 'waits forever' in e):
            self.error('deadlock')
        # Counters: every count awaited.
        for (space, addr), w in self.words.items():
            if w.waited or w.cursor:
                spare = self.spare.get(addr, 0)
                if not w.waited <= len(w.history) <= w.waited + spare:
                    self.error(f'{self.name(space)}: {self.region(space, addr)} ({addr:#x}) written '
                               f'{len(w.history)} times; {w.waited} are awaited')
        for space, shadow in self.shadows.items():
            for at, (w, _) in zip(shadow.starts, shadow.cells):
                if w is not None and w.remote and w.noc and not w.read:
                    self.result.unread[(self.region(space, at), self.where(w.where))] += 1
        for (region, first, second, where), n in sorted(self.result.races.items()):
            self.error(f'race on {region} of {where}: {first} and {second} ({n} cells)')

    def describe_word(self, p, key):
        space, addr = key
        w = self.words.get(key)
        v = w.value if w is not None else self.default(space, addr)
        return f'{self.region(space, addr)} ({addr:#x}) of {self.name(space)} is {v}'

    def op_words(self, p, op):
        if op[0] == 'wait_reached':
            return [(('l1', p), op[1])]
        tile = self.mesh.tiles[p]
        tile.spin_reads = []
        tile.spin_ids = []
        try:
            op[1]()
        except Exception:
            pass
        return [(('l1', p), a) for a in tile.spin_reads]

    # Steps.
    def step(self, p, op):
        kind = op[0]
        tile = self.mesh.tiles[p] if p < len(self.mesh.tiles) else None
        if kind == 'rd':
            _, addr, size, site = op
            if addr < 0x7D0 or addr >= 0x7D8:
                l0 = tile.l0_probe(addr)
            else:
                l0 = None
            self.access(p, ('l1', p), addr, size, False, site, l0=l0)
            tile.l0_fill(addr, self.clock[p][p])
            tile.drain(addr)
            return self.read_value(('l1', p), addr, size)
        if kind == 'wr':
            _, addr, size, value, site = op
            a = self.access(p, ('l1', p), addr, size, True, site)
            self.write_value(('l1', p), addr, size, value, a, p, False)
            tile.undrained.pop(addr & ~3, None)
            tile.undrained[addr & ~3] = site
            return None
        if kind == 'noc':
            return self.noc(p, op)
        if kind == 'noc_wait':
            self.noc_wait(p, op[1])
            return None
        if kind == 'spin':
            return self.spin_step(p, op)
        if kind == 'wait_reached':
            return self.reached_step(p, op)
        if kind == 'wait_equal':
            return self.spin_step(p, op)
        if kind == 'tensix_wait':
            # A typed job's pack follows its unpacks (the rows' types), so a wait for the packer completes both; a
            # wait for unpacker 0 alone completes only the unpacks' reads.
            _, mask, site = op
            stamp = self.tick(p)
            pack = mask & WAIT_PACK != 0
            unpack = pack or mask & WAIT_UNPACK0 != 0
            pending = []
            for a in self.tensix_pending[p]:
                if pack if a.write else unpack:
                    a.stop = stamp
                else:
                    pending.append(a)
            self.tensix_pending[p] = pending
            return None
        if kind == 'tensix_acc':
            # The Tensix's own accesses, ordered like a NoC transfer's: from the job until its wait.
            _, addr, size, write, site = op
            if not write and tile.undrained:
                for base in sorted(b for b in tile.undrained if addr & ~3 <= b < addr + size):
                    self.error(f'{self.names[p]} {self.where(site)}: the Tensix reads '
                               f'{self.region(("l1", p), base)} ({base:#x}), which BRISC stored at '
                               f'{self.where(tile.undrained[base])} without a drain (fence_l1, or a read back) '
                               'before the work')
                    tile.undrained.pop(base)
            a = self.access(p, ('l1', p), addr, size, write, site, noc=True)
            if a is not None:  # None: an empty access, reported
                self.tensix_pending[p].append(a)
            if write:
                self.invalidate(('l1', p), addr, size)
            return None
        if kind == 'hwrite':
            return self.host_write(p, op)
        if kind == 'hread':
            return self.host_read(p, op)
        if kind == 'hwait':
            return self.hwait_step(p, op)
        raise CheckError(f'unknown operation {op}')

    def noc(self, p, op):
        _, what, key, src, dst, size, inc, site = op
        tile = self.mesh.tiles[p]
        self.result.stats['NoC ' + what] += 1
        if what == 'atomic':
            space, addr = dst
            if space is None:
                raise CheckError(f'{self.where(site)}: an atomic to read-only memory')
            w = self.word(space, addr & ~3)
            if isinstance(w.value, Unk):
                raise CheckError(f'{self.where(site)}: an atomic increment of a data word')
            self.tick(p)
            w.value = (w.value + inc) & M32
            w.stamp = tuple(self.clock[p])
            w.history.append((w.value, w.stamp, None))
            w.writers.add(p)
            tile.l0.clear()  # an AMO drops the L0 data cache
            return None
        if what == 'write':
            src_addr = src
            dspace, daddr = dst
            for base in range(src_addr & ~3, src_addr + size, 4):
                if base in tile.undrained:
                    self.error(f'{self.names[p]} {self.where(site)}: the NoC reads {self.region(("l1", p), base)} '
                               f'({base:#x}), which BRISC stored at {self.where(tile.undrained[base])} without a '
                               'drain (fence_l1, or a read back) before the command')
                    tile.undrained.pop(base)
            a = self.access(p, ('l1', p), src_addr, size, False, site, noc=True)
            self.pending[p].append([a, key, False, None])
            if dspace is None:
                raise CheckError(f'{self.where(site)}: a write to read-only memory ({dst})')
            pcie = self.mesh.chip_of(dspace) != tile.chip and dspace[0] != 'host'
            a = self.access(p, dspace, daddr, size, True, site, noc=True)
            self.pending[p].append([a, key, pcie, dspace if pcie else None])
            self.copy(('l1', p), src_addr, dspace, daddr, size, a, p)
            return None
        if what == 'read':
            sspace, saddr = src
            daddr = dst
            if sspace is not None and self.mesh.chip_of(sspace) != tile.chip and sspace[0] != 'host':
                stamp = self.tick(p)
                for entry in self.pending[p]:
                    if entry[2] == 'drained' and entry[3] == sspace:
                        entry[0].stop = stamp
                        entry[2] = 'done'
            if sspace is not None:
                a = self.access(p, sspace, saddr, size, False, site, noc=True)
                self.pending[p].append([a, key, False, None])
            a = self.access(p, ('l1', p), daddr, size, True, site, noc=True)
            self.pending[p].append([a, key, False, None])
            if sspace is not None:
                self.copy(sspace, saddr, ('l1', p), daddr, size, a, p)
            else:
                self.invalidate(('l1', p), daddr, size)
            return None
        raise CheckError(f'NoC {what}')

    def copy(self, sspace, saddr, dspace, daddr, size, a, p):
        """Values travel with small transfers (control words, tasks); larger ones are data."""
        if size <= 256 and saddr % 4 == 0 and daddr % 4 == 0 and size % 4 == 0:
            for off in range(0, size, 4):
                v = self.read_value(sspace, saddr + off, 4)
                self.write_value(dspace, daddr + off, 4, v, a, p, True)
        else:
            self.invalidate(dspace, daddr, size)

    def noc_wait(self, p, key):
        stamp = self.tick(p)
        rest = []
        for entry in self.pending[p]:
            a, nid, state, _ = entry
            if state == 'done' or a is None:
                continue
            if nid == key:
                if state is False:
                    a.stop = stamp
                    continue
                if state is True:
                    entry[2] = 'drained'
            rest.append(entry)
        self.pending[p] = rest

    # Waits.
    def spin_cond(self, p, op):
        """A wait loop's condition now. A read back of this BRISC's own stores ends at once, whatever their values
        (data, here): it sees its own stores."""
        tile = self.mesh.tiles[p]
        tile.spin_reads = []
        tile.spin_ids = []
        try:
            return bool(op[1]())
        except DataControl:
            for addr in tile.spin_reads:
                w = self.words.get((('l1', p), addr & ~3))
                if w is None or w.access is None or w.access.who != p or w.access.noc:
                    raise
            return False

    def first_exit(self, p, op, addr, w):
        """The earliest write of `addr` not yet waited past whose value ends the wait loop `op` (its condition read
        only this word), or None."""
        for k in range(w.spun, len(w.history)):
            self.override = ((('l1', p), addr), w.history[k][0])
            try:
                if not self.spin_cond(p, op):
                    return k
            finally:
                self.override = None
        return None

    def spin_ready(self, p, op):
        return not self.spin_cond(p, op)

    def spin_step(self, p, op):
        tile = self.mesh.tiles[p]
        if op[0] == 'wait_equal':
            _, addr, value, site = op
            reads, ids = [addr], []
            fenced = True
        else:
            if self.spin_cond(p, op):
                raise CheckError(f'{self.where(op[2])}: a wait loop on registers the NoC model doesn\'t end')
            reads, ids, site, fenced = tile.spin_reads, tile.spin_ids, op[2], op[3]
            if ids:
                # The replay completes every transaction of a waited ID, so the loop must not end while one is still
                # in flight (a count of 1 must keep it waiting).
                tile.count_probe = 1
                try:
                    waits = self.spin_cond(p, op)
                finally:
                    tile.count_probe = 0
                if not waits:
                    raise CheckError(f'{self.where(op[2])}: a wait on transaction ID {ids[0][1]} (NoC {ids[0][0]}) '
                                     'that can end with one in flight')
        for key in ids:
            self.noc_wait(p, key)
        words = list(dict.fromkeys(a & ~3 for a in reads))
        for addr in words:
            w = self.words.get((('l1', p), addr))
            observed = w.access if w is not None else None
            if w is not None and w.access is not None and w.access.who != p:
                stamp, first = w.stamp, None
                if op[0] == 'spin' and len(words) == 1 and not ids:
                    first = self.first_exit(p, op, addr, w)
                if first is not None:
                    # The loop can leave on the earliest write it accepts, not only the last one the replay saw.
                    _, stamp, observed = w.history[first]
                    w.spun = first + 1
                self.merge(p, stamp)
                if observed is not None and observed.obs is None:
                    observed.obs = (p, self.clock[p][p] + 1)
                w.waited = max(w.waited, len(w.history))
            self.access(p, ('l1', p), addr, 4, False, site, observed=observed)
            tile.drain(addr)
            tile.l0_fill(addr, self.clock[p][p])
        if fenced:
            tile.l0.clear()
        return None

    def reached_ready(self, p, op):
        _, addr, target, site = op
        w = self.words.get((('l1', p), addr))
        v = w.value if w is not None else self.default(('l1', p), addr)
        if isinstance(v, Unk) or isinstance(target, Unk):
            raise CheckError(f'{self.where(site)}: wait_reached on a data word')
        return ((v - target) & M32) < 0x80000000

    def reached_step(self, p, op):
        _, addr, target, site = op
        w = self.word(('l1', p), addr)
        if len(w.writers) > 1:
            self.error(f'{self.names[p]} {self.where(site)}: {self.region(("l1", p), addr)} ({addr:#x}) has '
                       f'writers {sorted(self.names[q] for q in w.writers)}; a counter has one')
        prev = w.history[w.cursor - 1][0] if w.cursor else w.base
        k = w.cursor
        reached = ((prev - target) & M32) < 0x80000000
        while not reached and k < len(w.history):
            value = w.history[k][0]
            if value != (prev + 1) & M32:
                self.error(f'{self.names[p]} {self.where(site)}: {self.region(("l1", p), addr)} ({addr:#x}) went '
                           f'from {prev} to {value}; a counter word counts up by one')
            prev = value
            k += 1
            reached = ((prev - target) & M32) < 0x80000000
        if k > w.cursor:
            self.merge(p, w.history[k - 1][1])
            w.cursor = k
            w.waited = max(w.waited, k)
            a = w.history[k - 1][2]
            if a is not None and a.obs is None:
                a.obs = (p, self.clock[p][p] + 1)
        self.tick(p)
        tile = self.mesh.tiles[p]
        tile.l0.clear()  # its loop fences each trip
        return None

    # The host.
    def host_write(self, p, op):
        _, space, addr, size, values, site = op
        a = self.access(p, space, addr, size, True, site, noc=True)
        self.pending[p].append([a, 0, 'drained', space])
        if values is None:
            self.invalidate(space, addr, size)
        else:
            for i, v in enumerate(values):
                self.write_value(space, addr + 4 * i, 4, v, a, p, True)
        return None

    def host_read(self, p, op):
        _, space, addr, size, site = op
        stamp = self.tick(p)
        for entry in self.pending[p]:
            if entry[2] == 'drained' and entry[3] == space:
                entry[0].stop = stamp
                entry[2] = 'done'
        self.access(p, space, addr, size, False, site)
        return self.read_value(space, addr, size)

    def hwait_ready(self, op):
        _, space, addr, value, site = op
        w = self.words.get((space, addr))
        return w is not None and w.value == value

    def hwait_step(self, p, op):
        _, space, addr, value, site = op
        stamp = self.tick(p)
        for entry in self.pending[p]:
            if entry[2] == 'drained' and entry[3] == space:
                entry[0].stop = stamp
                entry[2] = 'done'
        w = self.words[(space, addr)]
        self.merge(p, w.stamp)
        self.access(p, space, addr, 4, False, site, observed=w.access)
        return None


# ---------------------------------------------------------------------------------------------------------------
# A tile: the hardware the compiled firmware drives (T in the generated code).

class Tile:
    def __init__(self, mesh, p, statics):
        self.mesh = mesh
        self.p = p
        self.st = [rs_compile.cp(v) for v in statics]
        self.shard = p % mesh.shards
        self.chip = self.shard // mesh.peers
        self.coord = mesh.coord_of(p)
        self.regs = {}
        self.undrained = {}
        self.l0 = {}
        self.epoch_clock = (0,) * len(mesh.names)
        self.spin_reads = []
        self.spin_ids = []
        self.count_probe = 0
        self.oracle_calls = 0
        self.oracle_key = None

    def drain(self, addr):
        """A load of a word BRISC stored drains that store and every earlier one (the store buffer is in order)."""
        base = addr & ~3
        if base in self.undrained:
            for key in list(self.undrained):
                del self.undrained[key]
                if key == base:
                    break

    def new_epoch(self, clock):
        self.epoch_clock = clock

    def l0_probe(self, addr):
        fill = self.l0.get(addr >> 4)
        if fill is None:
            return None
        return (fill[0], fill[1], self.p)

    def l0_fill(self, addr, own):
        line = addr >> 4
        if line not in self.l0:
            self.l0[line] = (self.epoch_clock, own)

    # Memory, through the engine.
    def rd(self, addr, size, site):
        if isinstance(addr, Unk):
            raise CheckError(f'{self.mesh.sites[site]}: a load from a data-dependent address')
        if addr >= MMIO:
            return (yield from self.mmio_rd(addr, site))
        if addr >= L1_BYTES:
            raise CheckError(f'{self.mesh.sites[site]}: a load from {addr:#x}, outside L1')
        return (yield ('rd', addr, size, site))

    def wr(self, addr, size, value, site):
        if isinstance(addr, Unk):
            raise CheckError(f'{self.mesh.sites[site]}: a store to a data-dependent address')
        if addr >= MMIO:
            return (yield from self.mmio_wr(addr, value, site))
        if addr >= L1_BYTES:
            raise CheckError(f'{self.mesh.sites[site]}: a store to {addr:#x}, outside L1')
        yield ('wr', addr, size, value, site)

    def lget(self, ref, site):
        return (yield from self.rd(ref.addr, ref.lay[1] // 8, site))

    def lset(self, ref, value, site):
        yield from self.wr(ref.addr, ref.lay[1] // 8, value, site)

    def dmethod(self, recv, name, args, site):
        if type(recv) is LRef and recv.lay[0] == 'word':
            if name == 'get':
                return (yield from self.lget(recv, site))
            if name == 'set':
                return (yield from self.lset(recv, args[0], site))
            if name == 'addr':
                return recv.addr
        raise CheckError(f'{self.mesh.sites[site]}: .{name}() on {recv!r}')

    def peek(self, addr, size, site):
        """A read in a wait loop's condition: the current value, noted for the engine."""
        if addr >= MMIO:
            return self.mmio_peek(addr, site)
        self.spin_reads.append(addr)
        return self.mesh.engine.read_value(('l1', self.p), addr, size)

    def lpeek(self, ref, site):
        return self.peek(ref.addr, ref.lay[1] // 8, site)

    def dpeek(self, recv, site):
        return self.lpeek(recv, site)

    def fence(self):
        self.l0.clear()

    def fence_l1(self, site):
        self.l0.clear()
        self.undrained.clear()
        if False:
            yield

    def cfg(self, reg, value, site):
        return None

    def tensix_wait(self, site, mask=None):
        """A wait for the units in `mask` (None: the packer, as the typed jobs' waits)."""
        yield ('tensix_wait', WAIT_PACK if mask is None else mask, site)

    def tensix_access(self, view, write, site):
        """A typed job's unpack (reads) or pack (writes) of an L1 view."""
        yield ('tensix_acc', view.addr, view.n * view.esize, write, site)

    def matvec_block(self, m, strip, output, k_tiles, site):
        """Matvec::block: the strip read, one 16-value output row written; the vector read by the first block after
        Matvec::begin (each block reading it again doubled the replay's time)."""
        yield ('tensix_acc', strip, k_tiles * MVMUL_TILE_BYTES[m.weights.name], False, site)
        if m.vector is not None:
            yield ('tensix_acc', m.vector, k_tiles * MVMUL_DIM * 2, False, site)
            m.vector = None
        yield ('tensix_acc', output, MVMUL_DIM * m.out_bytes, True, site)

    def groups_block(self, g, strip, outputs, offset, site):
        """TokenGroups::block: the strip read, a 16-value row per token written; every group's BF16 inputs read by the
        first block (as Matvec::block's vector)."""
        yield ('tensix_acc', strip, g.columns // MVMUL_DIM * MVMUL_TILE_BYTES[g.weights.name], False, site)
        if g.vector is not None:
            yield ('tensix_acc', g.vector, -(-len(outputs) // 8) * 8 * g.columns * 2, False, site)
            g.vector = None
        for output in outputs:
            yield ('tensix_acc', (output + offset) & M32, MVMUL_DIM * g.out_bytes, True, site)

    def wait_reached(self, addr, target, site):
        yield ('wait_reached', addr, target, site)

    def wait_equal(self, addr, value, site):
        yield ('spin', lambda: self.peek(addr, 4, site) != value, site, True)

    def stop(self, code, site):
        raise rs_rt.FirmwareError(site, f'the tile stops (hw::stop {code})')
        yield

    # MMIO: the NoC's registers.
    def decode_noc(self, addr):
        off = addr - NOC0_BASE
        noc, rest = divmod(off, NOC_INSTANCE_OFFSET)
        if noc > 1 or off < 0:
            return None
        buf, reg = divmod(rest, CMD_BUF_OFFSET)
        if buf == 0 and reg not in CMDBUF_REGS:
            return noc, None, reg
        return noc, buf, reg

    def mmio_peek(self, addr, site):
        d = self.decode_noc(addr)
        if d is None:
            raise CheckError(f'{self.mesh.sites[site]}: a wait on register {addr:#x}')
        noc, buf, reg = d
        if buf is None:
            if reg == CMD_BUF_AVAIL:
                return FIFOS_EMPTY
            if COUNTER_BASE <= reg < COUNTER_BASE + 0x100:
                self.spin_ids.append((noc, (reg - COUNTER_BASE) // 4 - ID0))
                return self.count_probe  # 0: every transaction done (spin_step also tries one still in flight)
            if reg == ID_LOGICAL:
                return self.coord
            raise CheckError(f'{self.mesh.sites[site]}: a wait on NoC register {reg:#x}')
        if reg == CMD_CTRL:
            return 0
        raise CheckError(f'{self.mesh.sites[site]}: a wait on command buffer register {reg:#x}')

    def mmio_rd(self, addr, site):
        d = self.decode_noc(addr)
        if d is not None:
            noc, buf, reg = d
            if buf is None and COUNTER_BASE <= reg < COUNTER_BASE + 0x100:
                # A count read once says nothing about when the transactions finish: only a wait loop waits.
                id_ = (reg - COUNTER_BASE) // 4 - ID0
                raise CheckError(f'{self.mesh.sites[site]}: a read of transaction ID {id_}\'s count outside a wait '
                                 'loop')
            if buf is None and reg in (NIU_CFG_0,):
                return 0
            return self.mmio_peek(addr, site)
        if TENSIX_REGFILE_BASE <= addr < TENSIX_REGFILE_BASE + 0x1000:
            return UNK
        if addr == WALL_CLOCK:
            return UNK  # timing, as hw::wall_clock
        raise CheckError(f'{self.mesh.sites[site]}: a load from register {addr:#x}')
        yield  # a generator, as rd's other paths

    def mmio_wr(self, addr, value, site):
        d = self.decode_noc(addr)
        if d is None:
            if TENSIX_CFG_BASE <= addr < TENSIX_CFG_BASE + 0x10000 or TENSIX_REGFILE_BASE <= addr < 0xFFE80000:
                return None
            raise CheckError(f'{self.mesh.sites[site]}: a store to register {addr:#x}')
        noc, buf, reg = d
        if buf is None:
            return None  # NIU configuration, counter clears
        if isinstance(value, Unk):
            raise CheckError(f'{self.mesh.sites[site]}: a NoC command register set from data')
        if reg == CMD_CTRL:
            if value == 1:
                yield from self.trigger(noc, buf, site)
            return None
        self.regs[(noc, buf, reg)] = value & M32
        return None

    def trigger(self, noc, buf, site):
        r = lambda reg: self.regs.get((noc, buf, reg), 0)
        ctrl = r(CTRL)
        key = (noc, (r(PACKET_TAG) >> 10) & 0xF)
        size = r(AT_LEN_BE)
        if ctrl == CTRL_RD:
            src = self.mesh.resolve(self.chip, r(TARG_HI) & 0xFFF, r(TARG_LO) | r(TARG_MID) << 32, site)
            yield ('noc', 'read', key, src, r(RET_LO), size, 0, site)
        elif ctrl == CTRL_WR:
            dst = self.mesh.resolve(self.chip, r(RET_HI) & 0xFFF, r(RET_LO) | r(RET_MID) << 32, site)
            yield ('noc', 'write', key, r(TARG_LO), dst, size, 0, site)
        elif ctrl == CTRL_AT:
            dst = self.mesh.resolve(self.chip, r(TARG_HI) & 0xFFF, r(TARG_LO) | r(TARG_MID) << 32, site)
            yield ('noc', 'atomic', key, None, dst, 4, r(AT_DATA), site)
        else:
            raise CheckError(f'{self.mesh.sites[site]}: a NoC command with CTRL {ctrl:#x}')


# ---------------------------------------------------------------------------------------------------------------
# The mesh and the host (tt_backend.cpp's write_mesh_config_to_l1, write_token_config, the layer descriptors and
# issue_brisc_command), and the data oracle.

class Mesh:
    def __init__(self, fw, image, helpers, commands, layers=2, routing='spread', context=1024, helper_runs=1):
        features, shards, experts = IMAGES[image]
        self.fw = fw
        self.K = fw.K
        self.shards, self.peers, self.experts = shards, min(shards, 8), experts
        self.chips = shards // self.peers
        self.helpers = helpers
        self.commands = list(commands)
        self.layers = layers
        self.routing = routing
        self.context = context
        self.helper_runs = helper_runs
        self.host = shards * (1 + helpers)
        self.names = [f'shard {p}' for p in range(shards)]
        self.names += [f'helper {h} of shard {s}' for h in range(helpers) for s in range(shards)]
        self.names.append('host')
        self.sites = fw.sites
        self.l1_map = fw.l1_map
        self.regions = fw.regions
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
                q = hi - FAR
                if q >= self.host or q % self.shards // self.peers == chip:
                    raise CheckError(f'{self.sites[site]}: a PCIe window to {hi:#x}')
                return ('l1', q), lo
            if hi == HOST_LOGITS:
                return ('host', 'logits'), lo
            if hi == HOST_EMBEDDING:
                return None, lo
            raise CheckError(f'{self.sites[site]}: a PCIe address {addr:#x}')
        if coord in (DRAM_WEIGHTS, DRAM_ROPE):
            return None, addr
        if coord == DRAM_KV:
            index, off = divmod(addr & M32, KV_SPAN)
            layer, shard = divmod(index, self.shards)
            return ('kv', layer, shard), off
        if coord == DRAM_STAGE:
            shard, off = divmod(addr & M32, STAGE_SPAN)
            return ('stage', shard), off
        raise CheckError(f'{self.sites[site]}: NoC coordinate {coord:#x} is no tile or region of chip {chip}')

    def set(self, p, addr, value):
        self.initial[(('l1', p), addr)] = value & M32

    def configure(self):
        """What the host writes before the first command."""
        K = self.K
        S, P = self.shards, self.peers
        for shard in range(S):
            chip, local = divmod(shard, P)
            tiles = [shard] + [self.helper(shard, h) for h in range(self.helpers)]
            for i, p in enumerate(tiles):
                self.set(p, K['TT_L1_SHARD_INDEX_ADDR'], shard if i == 0 else i * K['TT_MAX_GLOBAL_SHARDS'] + shard)
                self.set(p, K['TT_L1_PEER_INDEX_ADDR'], local)
                for peer in range(K['TT_MAX_SHARDS']):
                    q = chip * P + peer
                    coord = self.coord_of(q if i == 0 else self.helper(q, i - 1)) if peer < P else 0
                    self.set(p, K['TT_L1_SHARD_COORD_ADDR'] + 4 * peer, coord)
                self.set(p, K['TT_L1_HELPER_RUNS_ADDR'], self.helper_runs)
                self.set(p, K['TT_L1_LAYER_COUNT_ADDR'], self.layers)
                self.set(p, K['TT_L1_COMMAND_ADDR'], K['TT_COMMAND_TOKEN'])
                self.set(p, K['TT_L1_PARTNER_COORD_ADDR'],
                         self.coord_of(self.helper(shard, 0)) if i == 0 and self.helpers else
                         (self.coord_of(shard) if i else 0))
                up = 0 if i == 0 else self.coord_of(tiles[i - 1])
                down = self.coord_of(tiles[i + 1]) if i + 1 < len(tiles) else 0
                self.set(p, K['TT_L1_CHAIN_UP_ADDR'], up)
                self.set(p, K['TT_L1_CHAIN_DOWN_ADDR'], down)
                self.descriptors(p, shard)
            p = shard
            self.set(p, K['TT_L1_HELPER_COUNT_ADDR'], self.helpers)
            for h in range(self.helpers):
                self.set(p, K['TT_L1_HELPER_COORD_ADDR'] + 4 * h, self.coord_of(self.helper(shard, h)))
            ex = K['TT_PCIE_EXCHANGE_ADDR']
            if local + 1 < self.chips:
                send = (FAR + ((chip + local + 1) % self.chips * P + local)) << 32
                source = (FAR + ((chip - local - 1) % self.chips * P + local)) << 32
                for off, v in ((0, send), (4, send >> 32), (8, source), (12, source >> 32), (16, PCIE_COORD)):
                    self.set(p, ex + off, v)
            for stripe in range(S if self.chips == 1 else 0):
                self.set(p, K['TT_L1_EMBEDDING_STRIPE_ADDR'] + 8 * stripe, DRAM_WEIGHTS)
                self.set(p, K['TT_L1_EMBEDDING_STRIPE_ADDR'] + 8 * stripe + 4, 0x100000 * stripe)
            self.set(p, K['TT_L1_EMBEDDING_DMA_ADDR'], 0)
            self.set(p, K['TT_L1_EMBEDDING_DMA_ADDR'] + 4, HOST_EMBEDDING)
            for coord_addr, src_addr in (('TT_L1_TOKEN_OUTPUT_NORM_COORD_ADDR', 'TT_L1_TOKEN_OUTPUT_NORM_SRC_ADDR'),
                                         ('TT_L1_TOKEN_OUTPUT_WEIGHT_COORD_ADDR', 'TT_L1_TOKEN_OUTPUT_WEIGHT_SRC_ADDR')):
                self.set(p, K[coord_addr], DRAM_WEIGHTS)
                self.set(p, K[src_addr], 0x1000000)
            self.set(p, K['TT_L1_TOKEN_LOGITS_COORD_ADDR'], PCIE_COORD)
            self.set(p, K['TT_L1_TOKEN_LOGITS_SRC_ADDR'], 0)
            self.set(p, K['TT_L1_TOKEN_LOGITS_MID_ADDR'], HOST_LOGITS)
            self.set(p, K['TT_L1_ROPE_COORD_ADDR'], DRAM_ROPE)
            self.set(p, K['TT_L1_ROPE_SRC_ADDR'], 0)
            self.set(p, K['TT_L1_PREFILL_STAGE_COORD_ADDR'], DRAM_STAGE)
            self.set(p, K['TT_L1_PREFILL_STAGE_SRC_ADDR'], shard * STAGE_SPAN)

    def descriptors(self, p, shard):
        """Every layer's descriptor (constants.rs's TT_LAYER_REF_* pairs; the KV cache's pieces)."""
        K = self.K
        base = K['TT_LAYER_DESC_L1_ADDR']
        per_head = max(self.shards // K['TT_GPT_OSS_KV_HEADS'], 1)
        for layer in range(self.layers):
            desc = base + layer * K['TT_LAYER_DESC_BYTES']
            for ref in range(K['TT_LAYER_REF_ATTENTION_CACHE']):
                self.set(p, desc + 8 * ref, DRAM_WEIGHTS)
                self.set(p, desc + 8 * ref + 4, 0x2000000 + ref * 0x100000)
            # A sliding layer's cache is its KV head owner's one piece; a full layer's pieces are the group's shards'.
            sliding = layer % 2 == 0
            pieces = 1 if sliding else per_head
            tokens = min(self.context, K['TT_GPT_OSS_SLIDING_WINDOW']) if sliding else self.context
            blocks = (tokens + 15) // 16
            piece_blocks = -(-blocks // (pieces * K['TT_KV_SPREAD_BLOCKS'])) * K['TT_KV_SPREAD_BLOCKS']
            owner = shard // per_head * per_head
            first = shard // pieces * pieces
            for i in range(pieces):
                s = owner if pieces == 1 else first + i
                ref = K['TT_LAYER_REF_ATTENTION_CACHE'] + i
                self.set(p, desc + 8 * ref, DRAM_KV)
                self.set(p, desc + 8 * ref + 4, (layer * self.shards + s) * KV_SPAN)
            self.set(p, desc + 4 * K['TT_LAYER_WORD_CACHE_VALUE_OFFSET'], piece_blocks * K['TT_ATTENTION_KEY_BLOCK_BYTES'])
            self.set(p, desc + 4 * K['TT_LAYER_WORD_CACHE_PIECES'], pieces)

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
            return op[0] == 'spin' and set(engine.op_words(p, op)) <= tasks
        if op[0] == 'spin':
            words = engine.op_words(p, op)
            return words == [(('l1', p), self.K['TT_L1_GO_ADDR'])]
        return False


class Host:
    """issue_brisc_command and its callers: each command's words to every shard, a read back through each tile's
    window, GO to every shard (last first), then shard 0's sentinel."""

    def __init__(self, mesh):
        self.mesh = mesh
        self.p = mesh.host

    def run(self):
        mesh, K = self.mesh, self.mesh.K
        site = 'host'
        for kind, position, count, flags in mesh.commands:
            for shard in range(mesh.shards):
                l1 = ('l1', shard)
                if kind == 'prefill':
                    yield ('hwrite', l1, K['TT_PREFILL_TOKENS_L1_ADDR'], 4 * count, [1000 + t for t in range(count)], site)
                    yield ('hwrite', l1, K['TT_L1_PREFILL_COUNT_ADDR'], 4, [count], site)
                    yield ('hwrite', l1, K['TT_L1_LAYER_POSITION_ADDR'], 4, [position], site)
                    yield ('hwrite', l1, K['TT_L1_TOKEN_FLAGS_ADDR'], 4, [flags], site)
                    yield ('hwrite', l1, K['TT_L1_COMMAND_ADDR'], 4, [K['TT_COMMAND_PREFILL']], site)
                else:
                    yield ('hwrite', l1, K['TT_L1_TOKEN_FLAGS_ADDR'], 12, [flags, 100 + position, position], site)
            yield ('hwrite', ('l1', 0), K['TT_L1_SENTINEL_ADDR'], 4, [0], site)
            for shard in range(mesh.shards):
                yield ('hread', ('l1', shard), K['TT_L1_GO_ADDR'], 4, site)
            for shard in reversed(range(mesh.shards)):
                yield ('hwrite', ('l1', shard), K['TT_L1_GO_ADDR'], 4, [1], site)
            yield ('hwait', ('l1', 0), K['TT_L1_SENTINEL_ADDR'], K['TT_SENTINEL_TOKEN'], site)
            if kind == 'prefill':
                for shard in range(mesh.shards):
                    yield ('hwrite', ('l1', shard), K['TT_L1_COMMAND_ADDR'], 4, [K['TT_COMMAND_TOKEN']], site)
            if flags & K['TT_TOKEN_FLAG_LOGITS']:
                yield ('hread', ('host', 'logits'), 0, K['TT_GPT_OSS_VOCAB'] * 4, site)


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
    def __init__(self, src, gen, image, read=None, mutate=None, extra_features=()):
        """`extra_features`: cargo features beyond the image's (the self-test's profile build)."""
        features, self.shards, self.experts = IMAGES[image]
        features += tuple(extra_features)
        read = read or read_file
        if mutate is not None:
            base_read = read
            read = lambda path: mutate(path, base_read(path))
        self.sites = []
        self.crate = rs_compile.Crate(src, gen, features, read)
        self.c = rs_compile.Compiler(self.crate, self.sites)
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
        self.l1_map, self.regions = self.layout()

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
        """layout.rs's L1_MAP evaluated: every stage's buffers, merged; and the region names for messages."""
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
        lo = min(a for a in names if a >= 0x10000) if names else 0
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
        return merged, (starts, [names[a] for a in starts])

    def scenario(self, image, helpers, commands, routing='spread', layers=2):
        mesh = Mesh(self, image, helpers, commands, layers=layers, routing=routing)
        engine = Engine(mesh)
        mesh.engine = engine
        statics = self.c.static_init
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
HELPERS = (1, 2, 3, 7, 11)


def scenarios(images, quick=False):
    for image in images:
        for workload, commands in WORKLOADS.items():
            for helpers in (1, 7) if quick else HELPERS:
                routing = 'hot' if 'hot' in workload else 'spread'
                yield f'{image}, {helpers} helpers, {workload}', image, helpers, commands, routing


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
    parser.add_argument('--image', action='append')
    parser.add_argument('--quick', action='store_true')
    parser.add_argument('--only')
    args = parser.parse_args()
    images = args.image or list(IMAGES)
    failed = False
    for image in images:
        try:
            fw = Firmware(args.src, args.gen, image)
        except (Refusal, rs_parse.ParseError) as e:
            print(f'{image}: refused: {e}')
            return 1
        for label, img, helpers, commands, routing in scenarios([image], args.quick):
            if args.only and args.only not in label:
                continue
            result = fw.scenario(img, helpers, commands, routing)
            report(label, result)
            failed |= bool(result.errors)
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())

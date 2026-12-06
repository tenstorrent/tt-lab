#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Static check of the firmware's cross-tile protocols (Python 3.12+, standard library only).

Usage: python3 tools/collectives.py [--out _out] [--quick]
       python3 tools/collectives.py --self-test [--out _out]

Replays a model of every protocol in src/brisc.cpp between tiles, chips and the host (the command handshake, the
allgather barriers and gathers, exchange_send and exchange_finish across chips, the strip chains, the decode attention
helper and the prefill helper tasks, the KV cache and prefill staging in DRAM) for each firmware image's mapping and
several helper counts, over decode and prefill commands, and checks that:
- every wait is satisfied; a deadlock is reported as a wait-for cycle or a missing post;
- every post is consumed by a matching wait, a word written with a sequence number gets consecutive ones, and a wait
  for a word to equal a value (or for one of two words to change) can't miss it: the next post comes after the wait;
- no two accesses to the same bytes (L1, DRAM or host memory), one of them a write, are unordered, a NoC transfer's
  source and destination counting as accessed from its issue to its completion;
- every modeled read of gathered data sees only bytes written for the current use, so a missing or stale send fails;
- at most one exchange across chips is in flight a tile;
- the firmware issues no multicast (one would need its rectangle and ordering checks here first).

All synchronization is through counters that only grow, so a wait once enabled stays enabled, and control flow never
depends on timing (the exact-wait check above covers the waits that would make it): one replay decides deadlock for
every interleaving, and vector clocks give the happens-before order every interleaving shares. Modeled timing: a NoC
transfer completes by its issuer's next wait for its transaction ID; a write to another chip (PCIe) or the host's write
to a tile only by a later read through the same window, after that wait; a tile's write to host memory by its ID's
wait. Within a tile, Tensix work is complete where the firmware waits for it (wait_tensix), so local reads and writes
are at their BRISC program points. Outside the model: NoC ordering beyond completion, command buffer reuse, register
and Tensix state, and read-only data (weights, RoPE tables, embeddings).

The model mirrors brisc.cpp function by function: each firmware function that sends, waits, or touches shared memory
or the control words has a method of the same name here, calling the same protocol functions the same number of times
and naming the same control words. The tool checks that against brisc.cpp's source, so a protocol change the model
lacks fails it. The firmware's constants come from each image's ELF (brisc.cpp's collectives_values, a section the
image doesn't load), and the ones this tool computes itself are checked against it.
"""

import argparse
import ast
import bisect
import hashlib
import io
from collections import Counter, namedtuple
from pathlib import Path
import re
import struct
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
TILES_PER_CHIP = 8  # TtMeshConfig


class Constants(dict):
    """constants.h macros, evaluated on use; K.X reads TT_X."""

    def __init__(self, path):
        super().__init__()
        self.exprs = {}
        text = path.read_text().replace('\\\n', ' ')
        for line in text.splitlines():
            m = re.match(r'#define (TT_\w+) (.+)', line.split('//')[0])
            if m:
                expr = re.sub(r'\b(0x[0-9A-Fa-f]+|\d+)u\b', r'\1', m[2])
                for name, size in (('float', 4), ('uint16_t', 2), ('uint32_t', 4), ('uint64_t', 8)):
                    expr = expr.replace(f'sizeof({name})', str(size))
                self.exprs[m[1]] = expr.replace('/', '//')
        body = re.search(r'struct TtPcieExchange \{(.*?)\};', text, re.S)[1]
        offset = 0
        for names in re.findall(r'uint32_t ([^;]+);', body):
            for name in names.split(','):
                m = re.fullmatch(r'\s*(\w+)(?:\[(\d+)\])?\s*', name)
                self[f'TT_PCIE_{m[1].upper()}_ADDR'] = self['TT_PCIE_EXCHANGE_ADDR'] + offset
                offset += 4 * int(m[2] or 1)

    def __missing__(self, name):
        value = eval(self.exprs[name], {'__builtins__': {}}, self)
        self[name] = value
        return value

    def __getattr__(self, name):
        return self['TT_' + name]


K = Constants(ROOT / 'src/constants.h')


# constants.h's layout functions; each image's ELF checks them (collectives_values).
def tt_hidden_block_bound(index, shard_count):
    return K.DIM_ROW_BLOCKS * index // shard_count


def tt_residual_block_bound(index, shard_count):
    if shard_count > K.MAX_SHARDS:
        return tt_hidden_block_bound(index, shard_count)
    return K.DIM_ROW_BLOCKS // 4 * index // shard_count * 4


def tt_residual_blocks_max(shard_count):
    return max(tt_residual_block_bound(s + 1, shard_count) - tt_residual_block_bound(s, shard_count)
               for s in range(shard_count))


def tt_attention_block_bound(blocks, shard, shards):
    return blocks // shards * shard


def tt_logits_block_bound(shard, shards):
    return K.LOGITS_ROW_BLOCKS * shard // shards


Slice = namedtuple('Slice', 'first count')


def tt_expert_hidden_slice(expert, shard, shard_count, peers):
    slot = shard - shard % peers + (shard % peers + expert) % peers
    first = tt_hidden_block_bound(slot, shard_count)
    return Slice(first, tt_hidden_block_bound(slot + 1, shard_count) - first)


def tt_router_shards(experts, peers):
    return peers if experts == K.GPT_OSS_120B_EXPERTS else 1


def tt_prefill_pass_groups(shard_count):
    return 4 if shard_count > K.MAX_SHARDS else 2


# The firmware's values (brisc.cpp collectives_values), read from an image's ELF.

def elf_section(path, name):
    data = path.read_bytes()
    if data[:4] != b'\x7fELF' or data[4] != 1 or data[5] != 1:
        raise ValueError(f'{path}: not a little-endian ELF32 file')
    shoff, = struct.unpack_from('<I', data, 0x20)
    shentsize, shnum, shstrndx = struct.unpack_from('<HHH', data, 0x2E)
    headers = [struct.unpack_from('<IIIIIIIIII', data, shoff + i * shentsize) for i in range(shnum)]
    strtab = headers[shstrndx][4]
    for header in headers:
        end = data.index(b'\0', strtab + header[0])
        if data[strtab + header[0]:end].decode() == name:
            return data[header[4]:header[4] + header[5]]
    raise ValueError(f'{path}: no {name} section')


def firmware_value_names(source):
    body = re.search(r'collectives_values\[\] = \{(.*?)\};', source, re.S)[1]
    names, depth, item = [], 0, ''
    for c in body:
        depth += (c == '(') - (c == ')')
        if c == ',' and depth == 0:
            names.append(' '.join(item.split()))
            item = ''
        else:
            item += c
    if item.strip():
        names.append(' '.join(item.split()))
    return names


def firmware_values(elf, source, shards, experts):
    """The image's values by name; the ones this tool computes must match."""
    names = firmware_value_names(source)
    raw = elf_section(elf, '.collectives')
    if len(raw) != 4 * len(names):
        raise ValueError(f'{elf}: {len(raw) // 4} values, {len(names)} names in brisc.cpp')
    env = {name: value for name, value in globals().items() if name.startswith('tt_')}
    env.update(MESH_SHARD_COUNT=shards, MESH_PEER_COUNT=min(shards, K.MAX_SHARDS), MODEL_EXPERT_COUNT=experts)
    values, errors = {}, []
    for name, (value,) in zip(names, struct.iter_unpack('<I', raw)):
        expr = re.sub(r'\b(0x[0-9A-Fa-f]+|\d+)u\b', r'\1', name).replace('/', '//')
        expr = re.sub(r'\bTT_(\w+)', r'K.\1', expr)
        try:
            mine = eval(expr, {'__builtins__': {}, 'K': K}, env)
        except NameError:
            values[name] = value
            continue
        if mine != value:
            errors.append(f'{elf.name}: {name} is {value} in the image, {mine} here')
        values[name] = value
    return values, errors


# The correspondence check between brisc.cpp and this model.

# Calls that make a firmware function part of the protocol, and the control words that do.
PROTOCOL = {'noc_write_from_l1_async', 'noc_write_from_l1', 'noc_write_from_l1_wide_async', 'allgather_arrive',
            'allgather_wait', 'attention_load_blocks', 'attention_cache', 'prefill_stage', 'mvmul_read_strip'}
CONTROL = re.compile(r'\bTT_(L1_GO_ADDR|L1_SENTINEL_ADDR|L1_CHAIN_\w+|L1_HELPER_(?:SEQUENCE|DONE|TASK)_ADDR|'
                     r'L1_PREFILL_TASK_ADDR|L1_PREFILL_PARTNER_DONE_ADDR|PCIE_EXCHANGE_ADDR|L1_ALLGATHER_\w+)\b')
# Calls compared in protocol functions but not making a function part of it: completions and DRAM reads.
OBSERVED = {'noc_wait_outstanding_id', 'noc_wait_outstanding_id0', 'peer_writes_wait', 'noc_read_to_l1', 'noc_read_to_l1_async',
            'noc_read_to_l1_async_id', 'l1_wait_reached', 'l1_wait_equal'}
# No multicast until this tool checks its rectangles (Matt's rule for tt-lab's firmware).
MULTICAST = re.compile(r'MCAST|BRCST|MULTICAST|NOC_CMD_BRCST|NOC_CTRL_\w*MC', re.I)


def firmware_functions(source):
    """brisc.cpp's function definitions (clang-formatted: signature from column 0, body to the next '}' there)."""
    lines = source.split('\n')
    functions = {}
    i = 0
    while i < len(lines):
        line = lines[i]
        if line[:1].strip() and '(' in line and not line.startswith(('//', '#', 'static_assert', 'struct', '}')):
            j, signature = i, line
            while not signature.rstrip().endswith(('{', ';')) and j + 1 < len(lines):
                j += 1
                signature += ' ' + lines[j].strip()
            stripped = re.sub(r'template\s*<[^>]*>|\[\[.*?\]\]', '', signature)
            match = re.match(r'[^=(]*?(\w+)\s*\(', stripped)
            if signature.rstrip().endswith('{') and match:
                name = match[1]
                k = j + 1
                while lines[k] != '}':
                    k += 1
                functions[name] = '\n'.join(lines[j + 1:k])
                i = k
        i += 1
    return functions


def fingerprint(body, names):
    """A digest of a function's calls of `names` (each with its arguments) and its lines naming control words."""
    parts = []
    for match in re.finditer(r'\b(\w+)\s*(?:<[^;()]*?>)?\s*\(', body):
        if match[1] in names:
            depth, end = 0, match.end() - 1
            for end in range(match.end() - 1, len(body)):
                depth += (body[end] == '(') - (body[end] == ')')
                if not depth:
                    break
            parts.append((match.start(), body[match.start():end + 1]))
    offset = 0
    for line in body.split('\n'):
        if CONTROL.search(line):
            parts.append((offset, line))
        offset += len(line) + 1
    text = '\n'.join(' '.join(part.split()) for _, part in sorted(parts))
    return hashlib.sha256(text.encode()).hexdigest()[:8]


def firmware_protocol(source):
    """Each protocol function's calls of protocol and observed functions (with counts), its control words and the
    fingerprint of those calls and words."""
    functions = {name: re.sub(r'//.*', '', body) for name, body in firmware_functions(source).items()}
    calls = {}
    for name, body in functions.items():
        found = re.findall(r'\b(\w+)\s*(?:<[^;()]*?>)?\s*\(', body)
        calls[name] = Counter(c for c in found if (c in functions or c in OBSERVED) and c != name)
    protocol = set(PROTOCOL) | {name for name, body in functions.items() if CONTROL.search(body)}
    changed = True
    while changed:
        changed = False
        for name in functions:
            if name not in protocol and set(calls[name]) & protocol:
                protocol.add(name)
                changed = True
    shown = protocol | OBSERVED
    return {name: (Counter({c: n for c, n in calls[name].items() if c in shown}),
                   set(CONTROL.findall(functions[name])), fingerprint(functions[name], shown))
            for name in protocol if name in functions}


def model_protocol(tree):
    """The same for this file's Tile methods: self.f(...) calls, K.X names among the control words, and the
    fingerprint each method records (@mirrors) of the firmware it was last checked against."""
    tile = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Tile')
    methods = {}
    for node in tile.body:
        if isinstance(node, ast.FunctionDef):
            calls, words = Counter(), set()
            for sub in ast.walk(node):
                if (isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and
                        isinstance(sub.func.value, ast.Name) and sub.func.value.id == 'self'):
                    calls[sub.func.attr] += 1
                if isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name) and sub.value.id == 'K':
                    if CONTROL.fullmatch('TT_' + sub.attr):
                        words.add(sub.attr)
            digest = next((d.args[0].value for d in node.decorator_list
                           if isinstance(d, ast.Call) and getattr(d.func, 'id', '') == 'mirrors'), None)
            methods[node.name] = (calls, words, digest)
    return methods


def correspondence(source, model_source):
    """Differences between the firmware's protocol functions and the model's methods."""
    errors = []
    for line in source.split('\n'):
        if MULTICAST.search(line.split('//')[0]):
            errors.append(f'brisc.cpp multicasts ({line.strip()}): model its rectangles and ordering first')
    fw = firmware_protocol(source)
    model = model_protocol(ast.parse(model_source))
    shown = set(fw) | OBSERVED
    for name, (calls, words, digest) in sorted(fw.items()):
        if name not in model:
            errors.append(f'{name}: in brisc.cpp\'s protocol, not modeled')
            continue
        mine = Counter({c: n for c, n in model[name][0].items() if c in shown})
        if mine != calls:
            diff = ', '.join(f'{c} {calls[c]} vs {mine[c]}' for c in sorted(set(calls) | set(mine))
                             if calls[c] != mine[c])
            errors.append(f'{name}: calls differ (brisc.cpp vs model): {diff}')
        if model[name][1] != words:
            errors.append(f'{name}: control words differ: brisc.cpp {sorted(words)}, model {sorted(model[name][1])}')
        if model[name][2] != digest:
            errors.append(f'{name}: its protocol calls changed in brisc.cpp (@mirrors(\'{digest}\')): check the '
                          f'model\'s {name} against them, then update its @mirrors')
    for name in sorted(set(model) - set(fw)):
        if name in MODEL_ONLY:
            continue
        if not model[name][0].keys() & set(fw):
            continue
        errors.append(f'{name}: modeled with protocol calls, but not a protocol function of brisc.cpp')
    return errors


# The replay: participants (tiles and the host) as generators of operations.
#   ('read', space, addr, bytes, since)            a local or host read; since: None, 'ever' (written at all) or a mark
#   ('write', space, addr, bytes)                   a local or host write
#   ('noc_write', space, addr, bytes, src, id, value)  src (own L1, or None) to space; value: what a read there returns
#   ('noc_read', space, addr, bytes, dst, id, since)   space to own L1 at dst; a read of another chip fences the
#                                                   issuer's drained PCIe writes to it first
#   ('noc_wait', id)                                completes the issuer's transfers under id (PCIe writes: drains)
#   ('post', counter, src)                          counter += 1; src, a word of own L1 the NoC reads, or None
#   ('set', counter, value, src)                    counter = value, which must be its next count
#   ('wait', counter, n, exact)                     until counter >= n (exact: == n, so the next post must follow)
#   ('wait_any', ((counter, n), ...))               until one does (the first in order); sends back its index
#   ('mark', name)                                  a use of a buffer starts: reads since name see later writes only
#   ('error', message)
# A counter is (owner, word address, poster): one writer each. A space is ('l1', participant) or a DRAM or host region.


class Access:
    __slots__ = ('who', 'stop', 'where', 'write', 'remote', 'noc', 'read')

    def __init__(self, who, stop, where, write, remote, noc):
        self.who, self.stop, self.where, self.write, self.remote, self.noc = who, stop, where, write, remote, noc
        self.read = False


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


class Result:
    def __init__(self):
        self.errors = []
        self.races = Counter()
        self.unread = Counter()
        self.accepted = Counter()
        self.known = Counter()
        self.stats = Counter()


class Engine:
    def __init__(self, names, chip, spare=None, daemons=()):
        self.names = names
        self.count = len(names)
        self.chip = chip  # space -> chip or 'host'; a participant's chip is chip(('l1', p))
        self.spare = spare or {}
        self.daemons = set(daemons)
        self.clock = [[0] * self.count for _ in names]
        self.posts = {}
        self.waited = {}
        self.exact = []
        self.pending = [[] for _ in names]
        self.shadows = {}
        self.marks = [{} for _ in names]
        self.values = {}
        self.result = Result()
        self.reported = set()

    def error(self, message):
        if message not in self.reported:
            self.reported.add(message)
            self.result.errors.append(message)

    def tick(self, p):
        self.clock[p][p] += 1
        return self.clock[p][p]

    def remote(self, p, space):
        return space != ('l1', p)

    def pcie(self, p, space):
        return self.chip(space) != self.chip(('l1', p)) and space[0] != 'host'

    def access(self, p, space, addr, size, write, where, noc=False, since=None):
        stamp = self.tick(p)
        if size <= 0:
            self.error(f'{self.names[p]} {render(where)}: an access of {size} bytes at {addr:#x} on {self.name(space)}')
            return None
        a = Access(p, None if noc else stamp, where, write, self.remote(p, space), noc)
        clock = self.clock[p]
        shadow = self.shadows.setdefault(space, Shadow())
        cells = shadow.range(addr, addr + size)
        stale = False
        for at, cell in cells:
            w, reads = cell
            if w is not None:
                if not write:
                    w.read = True
                if w.stop is None or clock[w.who] < w.stop:
                    self.race(space, at, w, a)
            if write:
                for r in reads:
                    if r.stop is None or clock[r.who] < r.stop:
                        self.race(space, at, r, a)
                if w is not None and w.remote and w.noc and not w.read:
                    self.result.unread[(self.region(space, at), render(w.where))] += 1
                cell[0] = a
                cell[1] = []
            else:
                reads[:] = [r for r in reads if r.stop is None or clock[r.who] < r.stop]
                reads.append(a)
                if since is not None and not stale:
                    if w is None:
                        stale = True
                    elif since != 'ever':
                        mark = self.marks[p].get(since)
                        stale = mark is not None and w.stop is not None and mark[w.who] >= w.stop
        if stale:
            self.error(f'{self.names[p]} {render(where)}: reads {self.region(space, addr)} ({size} bytes at {addr:#x}) on '
                       f'{self.name(space)}, not all written for this use')
        return a

    def race(self, space, addr, a, b):
        first, second = sorted((render(a.where), render(b.where)))
        self.result.races[(self.region(space, addr), first, second)] += 1

    def name(self, space):
        return self.names[space[1]] if space[0] == 'l1' else ' '.join(str(x) for x in space)

    def region(self, space, addr):
        if space[0] != 'l1':
            return space[0]
        i = bisect.bisect_right(REGION_STARTS, addr) - 1
        return REGION_NAMES[i] if i >= 0 else f'{addr:#x}'

    def step(self, p, op, where):
        kind = op[0]
        if kind == 'read':
            _, space, addr, size, since = op
            self.access(p, space, addr, size, False, where, since=since)
            return self.values.get((space, addr))
        if kind == 'write':
            _, space, addr, size = op
            self.access(p, space, addr, size, True, where)
        elif kind == 'noc_write':
            _, space, addr, size, src, nid, value, since = op
            self.result.stats['NoC writes'] += 1
            pcie = self.pcie(p, space)
            if src is not None:
                a = self.access(p, ('l1', p), src, size, False, where, noc=True, since=since)
                self.pending[p].append([a, nid, False, None])
            a = self.access(p, space, addr, size, True, where, noc=True)
            state = 'drained' if p == self.host else pcie
            self.pending[p].append([a, nid, state, space if pcie or p == self.host else None])
            if value is not None:
                self.values[(space, addr)] = value
        elif kind == 'noc_read':
            _, space, addr, size, dst, nid, since = op
            if space is not None and self.pcie(p, space):
                stamp = self.tick(p)
                for entry in self.pending[p]:
                    if entry[2] == 'drained' and entry[3] == space:
                        entry[0].stop = stamp
                        entry[2] = 'done'
            for target, offset, write in ((space, addr, False), (('l1', p), dst, True)):
                if target is not None and offset is not None:
                    a = self.access(p, target, offset, size, write, where, noc=p != self.host,
                                    since=None if write else since)
                    if p != self.host:
                        self.pending[p].append([a, nid, False, None])
            return self.values.get((space, addr))
        elif kind == 'noc_wait':
            stamp = self.tick(p)
            rest = []
            for entry in self.pending[p]:
                a, nid, state, _ = entry
                if state == 'done' or a is None:
                    continue
                if nid == op[1]:
                    if state is False:
                        a.stop = stamp
                        continue
                    if state is True:
                        entry[2] = 'drained'
                rest.append(entry)
            self.pending[p] = rest
        elif kind in ('post', 'set'):
            counter, src = op[1], op[-1]
            if counter[2] != p:
                raise ValueError(f'{self.names[p]} posts to {counter}, owned by poster {counter[2]}')
            self.result.stats['posts'] += 1
            if src is not None:
                a = self.access(p, ('l1', p), src, 4, False, where, noc=True)
                self.pending[p].append([a, 0, False, None])
            stamps = self.posts.setdefault(counter, [])
            if kind == 'set' and op[2] != len(stamps) + 1:
                self.error(f'{self.names[p]} {render(where)}: sets {self.counter_name(counter)} to {op[2]} after '
                           f'{len(stamps)}')
            self.tick(p)
            stamps.append(tuple(self.clock[p]))
        elif kind == 'wait':
            _, counter, n, exact = op
            self.waited[counter] = max(self.waited.get(counter, 0), n)
            if n > 0:
                self.merge(p, self.posts[counter][n - 1])
            stamp = self.tick(p)
            if exact:
                self.exact.append((counter, n, p, stamp, where))
        elif kind == 'wait_any':
            index = next(i for i, (counter, n) in enumerate(op[1]) if len(self.posts.get(counter, ())) >= n)
            counter, n = op[1][index]
            self.waited[counter] = max(self.waited.get(counter, 0), n)
            self.merge(p, self.posts[counter][n - 1])
            stamp = self.tick(p)
            for other in op[1]:
                self.exact.append((other[0], other[1] - (other is not op[1][index]), p, stamp, where))
            return index
        elif kind == 'mark':
            self.tick(p)
            self.marks[p][op[1]] = tuple(self.clock[p])
        elif kind == 'error':
            self.error(f'{self.names[p]} {render(where)}: {op[1]}')
        else:
            raise ValueError(f'unknown operation {op}')
        return None

    def merge(self, p, stamp):
        clock = self.clock[p]
        for i, v in enumerate(stamp):
            if v > clock[i]:
                clock[i] = v

    def counter_name(self, counter):
        owner, word, poster = counter
        return f'{REGION_NAMES[bisect.bisect_right(REGION_STARTS, word) - 1]}+{word:#x} of {self.names[owner]} ' \
               f'from {self.names[poster]}'

    def ready(self, op):
        if op[0] == 'wait':
            return len(self.posts.get(op[1], ())) >= op[2]
        if op[0] == 'wait_any':
            return any(len(self.posts.get(c, ())) >= n for c, n in op[1])
        return True

    def run(self, gens, host):
        self.host = host
        ops = [None] * self.count
        sends = [None] * self.count
        done = [False] * self.count
        progress = True
        while progress:
            progress = False
            for p, gen in enumerate(gens):
                while not done[p]:
                    if ops[p] is None:
                        try:
                            ops[p] = gen.send(sends[p])
                        except StopIteration:
                            done[p] = True
                            break
                    if not self.ready(ops[p]):
                        break
                    sends[p] = self.step(p, ops[p], chain(gen))
                    ops[p] = None
                    progress = True
        blocked = {p: ops[p] for p in range(self.count) if not done[p] and p not in self.daemons}
        if blocked:
            self.deadlock(gens, done, blocked)
            return
        for counter, stamps in self.posts.items():
            waited = self.waited.get(counter, 0)
            spare = self.spare.get(counter[1], 0)
            if not waited <= len(stamps) <= waited + spare:
                self.error(f'{self.names[counter[2]]} posts {self.counter_name(counter)} {len(stamps)} times; '
                           f'{waited} are awaited')
        for counter, n, p, stamp, at in self.exact:
            stamps = self.posts.get(counter, ())
            if len(stamps) > n and stamps[n][p] < stamp:
                self.error(f'{self.names[p]} {render(at)}: waits for {self.counter_name(counter)} to be {n}, '
                           'but the next post can come first')
        for space, shadow in self.shadows.items():
            for at, (w, _) in zip(shadow.starts, shadow.cells):
                if w is not None and w.remote and w.noc and not w.read:
                    self.result.unread[(self.region(space, at), render(w.where))] += 1
        for (region, first, second), n in sorted(self.result.races.items()):
            name = next((name for name, (r, a, b, _) in {**ACCEPTED, **KNOWN}.items()
                         if r == region and (a in first and b in second or a in second and b in first)), None)
            if name in ACCEPTED:
                self.result.accepted[name] += n
            elif name in KNOWN:
                self.result.known[name] += n
            else:
                self.error(f'race on {region}: {first} and {second} ({n} cells)')

    def deadlock(self, gens, done, blocked):
        for p, op in blocked.items():
            waits = [(op[1], op[2])] if op[0] == 'wait' else list(op[1])
            for counter, n in waits:
                have = len(self.posts.get(counter, ()))
                self.error(f'{self.names[p]} {where(gens[p])}: waits for {self.counter_name(counter)} to reach {n}, '
                           f'has {have}' + ('; the poster has finished' if done[counter[2]] else ''))
        p = next(iter(blocked))
        seen = []
        while p in blocked and p not in seen:
            seen.append(p)
            op = blocked[p]
            p = (op[1] if op[0] == 'wait' else op[1][0][0])[2]
        if p in seen:
            cycle = seen[seen.index(p):] + [p]
            self.error('deadlock: wait-for cycle ' + ' -> '.join(self.names[q] for q in cycle))
        else:
            self.error('deadlock: no wait-for cycle; a post is missing')


def chain(gen):
    """Where a participant is: its generators' code, outermost first."""
    codes = []
    while gen is not None:
        codes.append(gen.gi_code)
        gen = gen.gi_yieldfrom
    return tuple(codes)


_rendered = {}


def render(codes):
    if codes not in _rendered:
        _rendered[codes] = '>'.join(c.co_name for c in codes if c.co_name not in SKIP_WHERE)
    return _rendered[codes]


def where(gen):
    return render(chain(gen))


SKIP_WHERE = {'run', 'rewrite', 'rd', 'wr', 'mark', 'produce'}
# L1 buffers by first address, for messages: every TT_*_L1_ADDR and control word.
_regions = {}
for _name in sorted(K.exprs):
    if _name.endswith('_ADDR') and not _name.endswith(('_COORD_ADDR', '_SRC_ADDR')):
        try:
            _addr = K[_name]
        except Exception:
            continue
        if _addr < K.L1_BYTES:
            _regions.setdefault(_addr, _name[3:-5])
for _name in ('PCIE_IN_OFFSET_ADDR', 'PCIE_IN_SEQUENCE_ADDR', 'PCIE_READY_ADDR', 'PCIE_OUT_OFFSET_ADDR'):
    _regions[K['TT_' + _name]] = _name[:-5]
REGION_STARTS = sorted(_regions)
REGION_NAMES = [_regions[a] for a in REGION_STARTS]


# The model of brisc.cpp. A coordinate is a participant; a DramRef is (space, address), space None for read-only data.

WEIGHT = (None, 0)
EXCHANGE = {name: K[f'TT_PCIE_{name.upper()}_ADDR'] - K.PCIE_EXCHANGE_ADDR
            for name in ('in_offset', 'in_sequence', 'ready', 'out_offset', 'out_sequence', 'out_ready')}
KvCache = namedtuple('KvCache', 'piece value_offset pieces')
StripsAhead = namedtuple('StripsAhead', 'buffer count')
NextStrips = namedtuple('NextStrips', 'weight blocks')
AttentionShard = namedtuple('AttentionShard', 'shard shard_count q_start q_end kv_start kv_end query_head_first '
                            'query_heads kv_group piece group_first')
ExchangeOwners = namedtuple('ExchangeOwners', 'column base')
MvmulGroups = namedtuple('MvmulGroups', 'count input_base output_base bfp8_tile_bytes')
# Model methods that aren't brisc.cpp functions but call protocol ones.
MODEL_ONLY = {'run', 'mvmul_bfp8_bias_read', 'mvmul_bf16_bias_read_ahead', 'load_token_embedding'}


def chunks(total):
    for done in range(0, total, K.NOC_MAX_BULK_BYTES):
        yield done, min(total - done, K.NOC_MAX_BULK_BYTES)


class PrefillPass:
    def __init__(self):
        self.expert = self.count = self.keep = self.group = 0
        self.chained = self.chain_last = False
        self.hidden = None
        self.row = []
        self.rank = []


def mirrors(digest):
    """Marks a method as the model of the brisc.cpp function of its name, as of that function's fingerprint."""
    return lambda method: method


class Tile:
    """One tile's BRISC: a shard (0...shards - 1) or a helper tile of one."""

    def __init__(self, mesh, p):
        self.mesh = mesh
        self.F = mesh.F
        self.p = p
        self.S, self.P = mesh.shards, mesh.peers
        if p < mesh.shards:
            self.shard, self.helper = p, None
            self.index = p
        else:
            self.helper, self.shard = divmod(p - mesh.shards, mesh.shards)
            self.index = (1 + self.helper) * K.MAX_GLOBAL_SHARDS + self.shard
        self.peer = self.shard % self.P
        self.chip = self.shard // self.P
        self.target = {}
        self.sequence = 0
        self.exchange_open = False
        self.exchange_tag = 0
        self.exchange_expect = None
        self.write_id = 0
        self.helper_sequence = 0
        self.prefill_helper_sequence = [0] * K.MAX_HELPERS
        self.strip_chain = self.strip_chain_last = False
        self.strip_chain_up = self.strip_chain_down = 0
        self.stage_space = ('stage', self.shard)
        self.arrival = None
        self.layer_index = 0

    # The mesh, as the host configured it (TT_L1_SHARD_INDEX_ADDR, TT_L1_SHARD_COORD_ADDR, ...).
    def mesh_shard_index(self):
        return self.index

    def mesh_peer_index(self):
        return self.peer

    def mesh_peer_coord(self, peer):
        # A helper's peers are the same helper of each local peer.
        shard = self.chip * self.P + peer
        return shard if self.helper is None else self.mesh.helper(shard, self.helper)

    def noc_own_coord(self):
        return self.p

    def helper_coord(self, helper, shard=None):
        return self.mesh.helper(self.shard if shard is None else shard, helper)

    def column_tile(self, coord, column):
        # (coord & ~63) | column: the tile of the same row in a helper's column, i.e. that shard's helper.
        return self.mesh.helper(coord, column - 1)

    def prefill_helpers(self):
        return self.mesh.helpers

    def l1(self, coord):
        return ('l1', coord) if isinstance(coord, int) else coord

    # Local accesses.
    def rd(self, addr, size, since=None):
        return (yield ('read', ('l1', self.p), addr, size, since))

    def wr(self, addr, size):
        yield ('write', ('l1', self.p), addr, size)

    def mark(self, base):
        yield ('mark', ('use', base))

    def produce(self, base, addr, size):
        yield ('mark', ('use', base))
        yield ('write', ('l1', self.p), addr, size)

    # NoC primitives.
    @mirrors('e3b0c442')
    def noc_write_from_l1_async(self, dst, dst_addr, src_addr, size, value=None, post=None, since=None):
        if post is not None:
            yield ('set', (dst, dst_addr, self.p), post, src_addr)
        else:
            yield ('noc_write', self.l1(dst), dst_addr, size, src_addr, self.write_id, value, since)

    @mirrors('41d31d99')
    def noc_write_from_l1(self, dst, dst_addr, src_addr, size, value=None, post=None, since=None):
        yield from self.noc_write_from_l1_async(dst, dst_addr, src_addr, size, value, post, since)
        yield from self.noc_wait_outstanding_id0()

    @mirrors('de3dcfd8')
    def noc_write_from_l1_wide_async(self, dst, dst_addr, src_addr, size, value=None, post=None, since=None):
        yield from self.noc_write_from_l1_async(dst, dst_addr, src_addr, size, value, post, since)

    # Counter waits (brisc.cpp's functions of the same names): the counter is (owner, word, poster).
    def l1_wait_reached(self, counter, target):
        yield ('wait', counter, target, False)

    def l1_wait_equal(self, counter, value):
        yield ('wait', counter, value, True)

    def noc_wait_outstanding_id(self, nid):
        yield ('noc_wait', nid)

    def noc_wait_outstanding_id0(self):
        yield from self.noc_wait_outstanding_id(0)

    def noc_read_to_l1_async_id(self, nid, src, src_addr, dst_addr, size):
        return (yield ('noc_read', self.l1(src) if src is not None else None, src_addr, size, dst_addr, nid, None))

    def noc_read_to_l1_async(self, src, src_addr, dst_addr, size):
        return (yield from self.noc_read_to_l1_async_id(0, src, src_addr, dst_addr, size))

    def noc_read_to_l1(self, src, src_addr, dst_addr, size):
        value = yield from self.noc_read_to_l1_async(src, src_addr, dst_addr, size)
        yield from self.noc_wait_outstanding_id0()
        return value

    @mirrors('6f780861')
    def hw_init(self):
        self.arrival = K.L1_ALLGATHER_ARRIVE_ADDR + self.mesh_peer_index() * 4
        yield from ()

    def residual_first(self, shard, shard_count):
        return tt_residual_block_bound(shard, shard_count) * K.MVMUL_TILE_DIM

    def residual_elements(self, shard, shard_count):
        return (tt_residual_block_bound(shard + 1, shard_count) - tt_residual_block_bound(shard, shard_count)) * \
            K.MVMUL_TILE_DIM

    # Matvecs: their weight strips, staged three deep, and their outputs.
    @mirrors('27d6d660')
    def mvmul_read_strip(self, weight, offset, size, stage, nid):
        for done, count in chunks(size):
            yield from self.noc_read_to_l1_async_id(nid, weight[0], weight[1] + offset + done, stage + done, count)

    @mirrors('c1ef93ec')
    def mvmul_blocks_dram(self, weights, weight, output_base, columns, first_block, block_count, b_base,
                          output_block_bytes, ahead, next):
        bfp8 = weights == 'bfp8'
        size = K.BFP8_STRIP_BYTES if bfp8 else columns * 32
        stage_base = K.BFP8_STAGE_L1_ADDR if bfp8 else K.BF16_STAGE_L1_ADDR
        buffer = ahead.buffer
        after = [0, 0]
        for block in range(ahead.count, min(2, block_count)):
            slot = (buffer + block) % 3
            yield from self.mvmul_read_strip(weight, block * size, size, stage_base + slot * size, block)
        for block in range(block_count):
            nid = block & 1
            if block < ahead.count:
                yield from self.noc_wait_outstanding_id(2 + block)
            if block >= ahead.count or block == 0:
                yield from self.noc_wait_outstanding_id(0 if block < ahead.count else nid)
            spare = (buffer + 2) % 3
            if block + 2 < block_count:
                yield from self.mvmul_read_strip(weight, (block + 2) * size, size, stage_base + spare * size, nid)
            elif next and after[1] < next.blocks and after[1] < 2:
                if not after[1]:
                    after[0] = spare
                yield from self.mvmul_read_strip(next.weight, after[1] * size, size, stage_base + spare * size,
                                                 2 + after[1])
                after[1] += 1
            row = first_block + block
            output = (output_base + row // 4 * K.SWIGLU_TILE_BYTES + (row & 3) * 32 if bfp8
                      else output_base + block * output_block_bytes)
            yield from self.rd(stage_base + buffer * size, size)
            if block in (0, block_count - 1):
                yield from self.rd(b_base, columns * 2, ('use', b_base))
            yield from self.wr(output, output_block_bytes)
            buffer = (buffer + 1) % 3
        return StripsAhead(*after)

    def mvmul_bfp8_bias_read(self, bias, output_base, first_block, block_count, nid, tile_bytes=K.SWIGLU_TILE_BYTES):
        block = first_block
        while block < first_block + block_count:
            run_end = min((block // 4 + 1) * 4, first_block + block_count)
            output = output_base + block // 4 * tile_bytes + (block & 3) * 32
            yield from self.noc_read_to_l1_async_id(nid, bias[0], bias[1] + block * 32, output, (run_end - block) * 32)
            block = run_end

    @mirrors('a219d077')
    def mvmul_bf16_read_ahead(self, next, columns):
        count = 0
        while count < 2 and count < next.blocks:
            yield from self.mvmul_read_strip(next.weight, count * columns * 32, columns * 32,
                                             K.BF16_STAGE_L1_ADDR + count * columns * 32, 2 + count)
            count += 1
        return StripsAhead(0, count)

    @mirrors('12aff2f6')
    def mvmul_bf16_fp32_dram(self, weight, columns, row_blocks, ahead, next):
        return (yield from self.mvmul_blocks_dram('bf16', weight, K.BF16_MVMUL_OUT_L1_ADDR, columns, 0, row_blocks,
                                                  K.MVMUL_B_L1_ADDR, K.MVMUL_TILE_DIM * 4, ahead, next))

    @mirrors('34b67125')
    def mvmul_bf16_bias_dram(self, fp32, weight, bias, columns, row_blocks, output_base, b_base,
                             ahead=StripsAhead(0, 0), next=None):
        block_bytes = K.MVMUL_TILE_DIM * (4 if fp32 else 2)
        if not ahead.count:
            yield from self.noc_read_to_l1_async(bias[0], bias[1], output_base, row_blocks * block_bytes)
        return (yield from self.mvmul_blocks_dram('bf16', weight, output_base, columns, 0, row_blocks, b_base,
                                                  block_bytes, ahead, next))

    def mvmul_bf16_bias_read_ahead(self, fp32, bias, row_blocks, output_base):
        yield from self.noc_read_to_l1_async_id(2, bias[0], bias[1], output_base,
                                                row_blocks * K.MVMUL_TILE_DIM * (4 if fp32 else 2))

    # Strip chains (prefill expert passes on three or more tiles of a shard's group).
    @mirrors('ec682638')
    def strip_chain_signal(self, coord, addr, src, value):
        yield from self.noc_wait_outstanding_id0()
        yield from self.wr(src, 4)
        yield from self.noc_write_from_l1_async(coord, addr, src, 4, post=value)

    @mirrors('28e376d0')
    def mvmul_groups_dram(self, weights, weight, columns, first_block, block_count, tokens, output_block_bytes):
        bfp8 = weights == 'bfp8'
        size = K.BFP8_STRIP_BYTES if bfp8 else columns * 32
        stage_base = K.BFP8_STAGE_L1_ADDR if bfp8 else K.BF16_STAGE_L1_ADDR
        chain = bfp8 and self.strip_chain
        up = self.mesh.chain(self, K.L1_CHAIN_UP_ADDR) if chain else None
        down = self.mesh.chain(self, K.L1_CHAIN_DOWN_ADDR) if chain and not self.strip_chain_last else None
        first_up = self.strip_chain_up
        first_down = self.strip_chain_down
        buffer = first_up % 3 if up is not None else 0
        read_ids = 2 if down is not None else 0
        for block in range(min(2, block_count) if up is None else 0):
            slot = (buffer + block) % 3
            yield from self.mvmul_read_strip(weight, block * size, size, stage_base + slot * size, read_ids + block)
        for block in range(block_count):
            nid = read_ids + (block & 1)
            strip = first_up + block
            sent = first_down + block
            if up is not None:
                yield from self.l1_wait_reached((self.p, K.L1_CHAIN_ARRIVED_ADDR, up), strip + 1)
            else:
                yield from self.noc_wait_outstanding_id(nid)
            if chain and block == 0:
                yield from self.noc_wait_outstanding_id0()
            spare = (buffer + 2) % 3
            if down is not None:
                yield from self.l1_wait_reached((self.p, K.L1_CHAIN_CONSUMED_ADDR, down), sent - 2)
                src = stage_base + buffer * size
                dst = stage_base + sent % 3 * size
                for done, count in chunks(size):
                    yield from self.noc_write_from_l1_async(down, dst + done, src + done, count)
            if up is None and block + 2 < block_count:
                yield from self.mvmul_read_strip(weight, (block + 2) * size, size, stage_base + spare * size, nid)
            row = first_block + block
            output = row // 4 * tokens.bfp8_tile_bytes + (row & 3) * 32 if bfp8 else block * output_block_bytes
            yield from self.rd(stage_base + buffer * size, size)
            if block in (0, block_count - 1):
                yield from self.rd(tokens.input_base, (tokens.count + 7) // 8 * columns * K.MVMUL_GROUP_ROW_BYTES // 16,
                                   ('use', tokens.input_base))
            if block == block_count - 1 or not bfp8 or row & 3 == 3:
                # The outputs so far: a block's (BF16 weights), or a tile's run of four (BFP8).
                run = 1 if not bfp8 else row - max(first_block, row & ~3) + 1
                for token in range(tokens.count):
                    yield from self.wr(tokens.output_base[token] + output - (run - 1) * 32, run * output_block_bytes)
            if down is not None:
                yield from self.strip_chain_signal(down, K.L1_CHAIN_ARRIVED_ADDR, K.L1_CHAIN_ARRIVED_SRC_ADDR,
                                                   sent + 1)
            if up is not None:
                yield from self.strip_chain_signal(up, K.L1_CHAIN_CONSUMED_ADDR, K.L1_CHAIN_CONSUMED_SRC_ADDR,
                                                   strip + 1)
            buffer = (buffer + 1) % 3
        if up is not None:
            self.strip_chain_up = first_up + block_count
        if down is not None:
            self.strip_chain_down = first_down + block_count

    # Allgathers among a chip's peers. Each sender increments its own arrival word on the destination.
    @mirrors('e3b0c442')
    def allgather_arrive(self, dst_coord):
        yield ('post', (dst_coord, self.arrival, self.p), None)

    @mirrors('81de1872')
    def allgather_wait(self, first, count):
        for i in range(first, first + count):
            if i != self.mesh_peer_index():
                at = K.L1_ALLGATHER_TARGET_ADDR + i * 4
                self.target[at] = self.target.get(at, 0) + 1
                yield from self.l1_wait_reached((self.p, K.L1_ALLGATHER_ARRIVE_ADDR + i * 4, self.mesh_peer_coord(i)),
                                                self.target[at])

    # A write to a local peer on NoC 0 or NoC 1 (whichever way round the column is shorter), both under ID 0: the
    # model gives them an ID of their own, so only peer_writes_wait (which waits for both NoCs) completes them.
    @mirrors('8097a89e')
    def peer_write(self, coord, addr, size):
        saved, self.write_id = self.write_id, 'peer'
        yield from self.noc_write_from_l1_async(coord, addr, addr, size)
        self.write_id = saved

    def peer_writes_wait(self):
        yield from self.noc_wait_outstanding_id0()
        yield from self.noc_wait_outstanding_id('peer')

    @mirrors('e9e88834')
    def allgather_group_send(self, base, offset, size, first, count):
        for peer in range(first, first + count):
            if peer == self.mesh_peer_index():
                continue
            for done, length in chunks(size):
                at = base + offset + done
                yield from self.peer_write(self.mesh_peer_coord(peer), at, length)

    @mirrors('1a98e837')
    def allgather_group_range(self, base, offset, size, first, count):
        if size:
            yield from self.allgather_group_send(base, offset, size, first, count)
            yield from self.peer_writes_wait()
        for peer in range(first, first + count):
            if peer != self.mesh_peer_index():
                yield from self.allgather_arrive(self.mesh_peer_coord(peer))
        yield from self.allgather_wait(first, count)

    @mirrors('e50e2ab8')
    def allgather_barrier(self):
        yield from self.allgather_group_range(0, 0, 0, 0, self.P)

    @mirrors('64e872fd')
    def allgather_range(self, base, offset, size):
        yield from self.allgather_group_range(base, offset, size, 0, self.P)

    @mirrors('05d0455f')
    def allgather_strided(self, base, stride, pieces, offset, size, targets=None):
        for i in range(self.P if targets is None else targets):
            if i != self.mesh_peer_index():
                for piece in range(pieces):
                    at = base + piece * stride + offset[piece]
                    yield from self.peer_write(self.mesh_peer_coord(i), at, size[piece])
        yield from self.peer_writes_wait()
        yield from self.allgather_barrier()

    # Exchanges across chips: courier p of chip c sends to chip c + p + 1 and receives from chip c - p - 1.
    @mirrors('5e27ad6a')
    # `noc`: the NoC of the post (1: an expert pass's). Its ID 6 writes and the finish's ID 6 wait are on that NoC,
    # and only one exchange is open at a time, so ID 6 alone stands for them.
    def exchange_send(self, base, offset, size, stride, pieces, stage=K.PCIE_STAGE_ADDR, noc=0, since=None):
        chips = self.S // self.P
        if chips == 1:
            return
        state = K.PCIE_EXCHANGE_ADDR
        seq = self.sequence + 1
        self.sequence = seq
        if self.mesh_peer_index() + 1 < chips:
            send, _ = self.mesh.couriers(self)
            if self.exchange_open:
                yield ('error', 'starts an exchange with another in flight')
            self.exchange_open = True
            yield from self.l1_wait_reached((self.p, state + EXCHANGE['ready'], send), seq - 1)
            tag = self.exchange_tag if size else 0xFF
            self.exchange_expect = tag
            yield from self.wr(state + EXCHANGE['out_offset'], 8)
            self.write_id = self.F['exchange_payload_id']
            for piece in range(pieces if size else 0):
                yield from self.noc_write_from_l1_wide_async(send, stage + piece * size,
                                                             base + piece * stride + offset, size,
                                                             since=('use', base if since is None else since))
            yield from self.noc_write_from_l1_wide_async(send, state + EXCHANGE['in_offset'],
                                                         state + EXCHANGE['out_offset'], 8, value=(offset, tag << 24 | size))
            self.write_id = 0

    @mirrors('f278ba39')
    def exchange_finish(self, base, stride, pieces, owners=False, stage=K.PCIE_STAGE_ADDR, tiles=None, noc=0):
        peers = self.P
        chips = self.S // peers
        if chips == 1:
            return
        state = K.PCIE_EXCHANGE_ADDR
        seq = self.sequence
        courier = self.mesh_peer_index() + 1 < chips
        if courier:
            send, source = self.mesh.couriers(self)
            self.exchange_open = False
            yield from self.noc_wait_outstanding_id(self.F['exchange_payload_id'])
            yield from self.noc_read_to_l1(send, state + EXCHANGE['in_offset'], state + EXCHANGE['out_offset'], 4)
            yield from self.wr(state + EXCHANGE['out_sequence'], 4)
            yield from self.noc_write_from_l1_wide_async(send, state + EXCHANGE['in_sequence'],
                                                         state + EXCHANGE['out_sequence'], 4, post=seq)
            yield from self.l1_wait_reached((self.p, state + EXCHANGE['in_sequence'], source), seq)
            in_offset, in_bytes = yield from self.rd(state + EXCHANGE['in_offset'], 8, ('use', stage))
            if in_bytes >> 24 != self.exchange_expect:
                yield ('error', f'exchange {seq} pairs its tag {self.exchange_expect} with tag {in_bytes >> 24} '
                                f'(the firmware stops with a sentinel at {K.L1_SENTINEL_ADDR:#x})')
            in_bytes &= 0xFFFFFF
            if in_bytes:
                for peer in range(peers):
                    coord = self.mesh_peer_coord(peer)
                    for piece in range(pieces):
                        if tiles:
                            column = tiles.column[piece]
                            yield from self.noc_write_from_l1_async(
                                self.column_tile(coord, column) if column else coord, tiles.base[piece] + in_offset,
                                stage + piece * in_bytes, in_bytes, since=('use', stage))
                        elif not owners or piece % peers == peer:
                            yield from self.noc_write_from_l1_async(coord, base + (piece // peers if owners else
                                                                                   piece) * stride + in_offset,
                                                                    stage + piece * in_bytes, in_bytes,
                                                                    since=('use', stage))
            yield from self.noc_wait_outstanding_id0()
            yield from self.mark(stage)
            yield from self.wr(state + EXCHANGE['out_ready'], 4)
            yield from self.noc_write_from_l1_wide_async(source, state + EXCHANGE['ready'],
                                                         state + EXCHANGE['out_ready'], 4, post=seq)
        yield from self.allgather_barrier()
        if courier:
            yield from self.noc_wait_outstanding_id0()

    @mirrors('da5e4405')
    def exchange_across_chips(self, base, offset, size, stride, pieces):
        yield from self.exchange_send(base, offset, size, stride, pieces)
        yield from self.exchange_finish(base, stride, pieces)

    @mirrors('bab9607d')
    def rms_norm_to_bf16_vector(self, input, weight, output_base, scalar_addr, next, gathered=False,
                                weight_l1=K.RMS_WEIGHT_L1_ADDR):
        shard = self.mesh_shard_index()
        shard_count = self.S
        peers = self.P
        local = self.mesh_peer_index()
        multichip = shard_count > peers
        first = 0 if multichip else self.residual_first(local, peers)
        elements = K.GPT_OSS_DIM if multichip else self.residual_elements(local, peers)
        yield from self.noc_read_to_l1_async_id(1, weight[0], weight[1] + first * 4, weight_l1 + first * 4,
                                                elements * 4)
        ahead = (yield from self.mvmul_bf16_read_ahead(next, K.GPT_OSS_DIM)) if next else StripsAhead(0, 0)
        if multichip and not gathered:
            owned_first = self.residual_first(shard, shard_count)
            owned_elements = self.residual_elements(shard, shard_count)
            chip_first = shard - local
            chip_begin = self.residual_first(chip_first, shard_count)
            chip_end = self.residual_first(chip_first + peers, shard_count)
            yield from self.allgather_range(input, owned_first * 4, owned_elements * 4)
            yield from self.exchange_across_chips(input, chip_begin * 4, (chip_end - chip_begin) * 4, 0, 1)
        yield from self.rd(input + first * 4, elements * 4, ('use', input))
        if not multichip:
            yield from self.produce(scalar_addr, scalar_addr + local * 4, 4)
            yield from self.allgather_range(scalar_addr, local * 4, 4)
            yield from self.rd(scalar_addr, peers * 4, ('use', scalar_addr))
        yield from self.noc_wait_outstanding_id(1)
        yield from self.rd(weight_l1 + first * 4, elements * 4)
        yield from self.produce(output_base, output_base + first * 2, elements * 2)
        if not multichip:
            yield from self.allgather_range(output_base, first * 2, elements * 2)
        return ahead

    # Attention.
    @mirrors('e3b0c442')
    def attention_cache(self, desc):
        return self.mesh.kv(desc, self.shard)

    def attention_cache_block(self, cache, block):
        if cache.pieces == 1:
            return block, 0
        offset = block % K.KV_SPREAD_BLOCKS
        piece = block // K.KV_SPREAD_BLOCKS % cache.pieces
        return block // (K.KV_SPREAD_BLOCKS * cache.pieces) * K.KV_SPREAD_BLOCKS + offset, piece

    def attention_quarter_rows(self, count, quarter, quarters):
        if quarters == 1:
            return count
        run = self.F['attention_quarter_run']
        rest = count % (run * quarters)
        tail = max(0, rest - quarter * run)
        return count // (run * quarters) * run + min(tail, run)

    def attention_first_half_rows(self, rows):
        run = self.F['attention_quarter_run']
        if rows <= self.mesh.helper_runs * run:
            return rows
        return (rows + 2 * run - 1) // (2 * run) * run

    @mirrors('ce96a2dc')
    def attention_load_blocks(self, cache, values, quarter, first_block, blocks, dst_addr, nid):
        yield from self.mvmul_read_strip(cache.piece[quarter], values + first_block * K.ATTENTION_KEY_BLOCK_BYTES,
                                         blocks * K.ATTENTION_KEY_BLOCK_BYTES, dst_addr, nid)

    def attention_faces(self, row):
        return K.ATTENTION_QUERY_FACE_L1_ADDR + row // K.GPT_OSS_QUERY_GROUP * K.ATTENTION_QUERY_FACE_BYTES

    def face_rows(self, faces, first, heads):
        # A face's rows first...first + heads - 1 (eight rows of 32 bytes a 16-dimension slice).
        for tile in range(K.GPT_OSS_HEAD_SIZE // K.MVMUL_TILE_DIM):
            yield faces + (tile * K.GPT_OSS_QUERY_GROUP + first) * 32, heads * 32

    def attention_stage_query_faces(self, query, faces, first, heads, since):
        yield from self.rd(query, heads * K.GPT_OSS_HEAD_SIZE * 2, since)
        for addr, size in self.face_rows(faces, first, heads):
            yield from self.wr(addr, size)

    def attention_save_addr(self, group, quarter, groups):
        return K.ATTENTION_OUTPUT_SAVE_L1_ADDR + (quarter * groups + group) * K.ATTENTION_PARTIAL_BYTES

    @mirrors('05fb9e76')
    def attention_pass(self, cache, sink_first, heads, tokens, first_count, output_base, quarter=0, face_row=0,
                       preloaded=False, half=0, save_groups=0):
        quarters = cache.pieces
        split = self.S > K.GPT_OSS_KV_HEADS and quarters > 1
        total = tokens * heads
        groups = (total + 7) // 8
        save_first = face_row // 8 if save_groups else 0
        save_stride = save_groups or groups
        resident = total <= K.GPT_OSS_QUERY_GROUP
        part = 2 * quarter + half - 1 if half else quarter
        first_half = (self.attention_first_half_rows(self.attention_quarter_rows(first_count, quarter, quarters))
                      if half else 0)
        count = []
        for row in range(groups * 8):
            rows = first_count + row // heads
            rows = self.attention_quarter_rows(rows, quarter, quarters) if split else rows
            if half:
                rows = first_half if half == 1 else rows - first_half
            count.append(rows if row < total else 0)
        last_count = count[total - 1]
        yield from self.rd(K.ATTENTION_SINK_L1_ADDR, K.GPT_OSS_QUERY_HEADS * 2)
        for g in range(groups):
            for addr, size in self.face_rows(self.attention_faces(face_row + g * 8), 0, min(8, total - g * 8)):
                yield from self.rd(addr, size, ('use', K.ATTENTION_QUERY_FACE_L1_ADDR))
        chunk = 0
        while chunk < last_count:
            chunk_blocks = (min(K.ATTENTION_SCORE_CHUNK_TOKENS, last_count - chunk) + 15) // 16
            loaded = preloaded
            second = False
            for first in range(0, total, 8):
                rows = min(total - first, 8)
                rows_count = count[first + rows - 1]
                save = self.attention_save_addr(save_first + first // 8, part, save_stride)
                if rows_count <= chunk:
                    continue
                pair = not second and first + 8 < total
                pair_last = min(first + 16, total)
                blocks = (min(K.ATTENTION_SCORE_CHUNK_TOKENS, rows_count - chunk) + 15) // 16
                if not loaded:
                    if chunk == 0:
                        yield from self.attention_load_blocks(cache, 0, quarter, 0, chunk_blocks,
                                                              K.ATTENTION_KEY_CHUNK_L1_ADDR, 0)
                    yield from self.attention_load_blocks(cache, cache.value_offset, quarter, chunk // 16,
                                                          chunk_blocks, K.ATTENTION_VALUE_CHUNK_L1_ADDR, 1)
                    yield from self.noc_wait_outstanding_id0()
                yield from self.rd(K.ATTENTION_KEY_CHUNK_L1_ADDR, blocks * K.ATTENTION_KEY_BLOCK_BYTES)
                following = chunk + K.ATTENTION_SCORE_CHUNK_TOKENS
                if not second and (pair_last if pair else first + 8) >= total and following < last_count:
                    yield from self.attention_load_blocks(
                        cache, 0, quarter, following // 16,
                        (min(K.ATTENTION_SCORE_CHUNK_TOKENS, last_count - following) + 15) // 16,
                        K.ATTENTION_KEY_CHUNK_L1_ADDR, 0)
                second = pair
                if not loaded:
                    yield from self.noc_wait_outstanding_id(1)
                    loaded = True
                yield from self.rd(K.ATTENTION_VALUE_CHUNK_L1_ADDR, blocks * K.ATTENTION_KEY_BLOCK_BYTES)
                if resident:
                    continue
                if chunk + K.ATTENTION_SCORE_CHUNK_TOKENS < rows_count or split:
                    yield from self.wr(save, K.ATTENTION_PARTIAL_BYTES)
                    continue
                yield from self.wr(output_base + first * K.GPT_OSS_HEAD_SIZE * 2, rows * K.GPT_OSS_HEAD_SIZE * 2)
            chunk += K.ATTENTION_SCORE_CHUNK_TOKENS
        if split and resident and last_count:
            yield from self.wr(self.attention_save_addr(save_first, part, save_stride), K.ATTENTION_PARTIAL_BYTES)
        elif not split and resident:
            yield from self.wr(output_base, total * K.GPT_OSS_HEAD_SIZE * 2)

    def attention_combine(self, group, groups, heads, output_base, parts):
        # attention_combine and attention_combine_halves: the parts that hold positions, combined into part 0's save.
        save = ('use', K.ATTENTION_OUTPUT_SAVE_L1_ADDR)
        for part in parts:
            yield from self.rd(self.attention_save_addr(group, part, groups), K.ATTENTION_PARTIAL_BYTES, save)
        yield from self.wr(self.attention_save_addr(group, 0, groups), K.ATTENTION_PARTIAL_BYTES)
        yield from self.wr(output_base, heads * K.GPT_OSS_HEAD_SIZE * 2)

    @mirrors('e4eb5527')
    def write_cache_vector(self, piece, values, piece_block, row, l1_base, since=None):
        lane_offset = row % K.ATTENTION_BLOCK_TOKENS * 32
        block_addr = piece[1] + values + piece_block * K.ATTENTION_KEY_BLOCK_BYTES
        for tile in range(4):
            yield from self.noc_write_from_l1_async(piece[0], block_addr + tile * K.ATTENTION_KEY_FACE_BYTES +
                                                    lane_offset, l1_base + tile * 32, 32, since=since)

    @mirrors('2f386ee8')
    def attention_output_read_ahead(self, desc, shard, shard_count):
        first_block = tt_residual_block_bound(shard, shard_count)
        block_count = tt_residual_block_bound(shard + 1, shard_count) - first_block
        offset = first_block * K.MVMUL_TILE_DIM * 4
        yield from self.mvmul_bf16_bias_read_ahead(True, WEIGHT, block_count, K.MOE_PROJECTED_L1_ADDR + offset)
        return (yield from self.mvmul_bf16_read_ahead(NextStrips(WEIGHT, block_count), K.GPT_OSS_QUERY_WIDTH))

    @mirrors('ca7e8342')
    def run_attention_output_projection(self, weight, bias, shard, shard_count, ahead):
        first_block = tt_residual_block_bound(shard, shard_count)
        block_count = tt_residual_block_bound(shard + 1, shard_count) - first_block
        offset = first_block * K.MVMUL_TILE_DIM * 4
        yield from self.mvmul_bf16_bias_dram(True, weight, bias, K.GPT_OSS_QUERY_WIDTH, block_count,
                                             K.MOE_PROJECTED_L1_ADDR + offset, K.ATTENTION_OUT_L1_ADDR, ahead)

    def attention_shard(self):
        shard, shard_count = self.mesh_shard_index(), self.S
        q_start = tt_attention_block_bound(K.QUERY_ROW_BLOCKS, shard, shard_count)
        q_end = tt_attention_block_bound(K.QUERY_ROW_BLOCKS, shard + 1, shard_count)
        kv_start = tt_attention_block_bound(K.KV_ROW_BLOCKS, shard, shard_count)
        kv_end = tt_attention_block_bound(K.KV_ROW_BLOCKS, shard + 1, shard_count)
        kv_group = shard_count // K.GPT_OSS_KV_HEADS if shard_count > K.GPT_OSS_KV_HEADS else 1
        return AttentionShard(shard, shard_count, q_start, q_end, kv_start, kv_end,
                              q_start * K.MVMUL_TILE_DIM // K.GPT_OSS_HEAD_SIZE,
                              (q_end - q_start) * K.MVMUL_TILE_DIM // K.GPT_OSS_HEAD_SIZE, kv_group,
                              shard % kv_group, self.mesh_peer_index() // kv_group * kv_group)

    @mirrors('286a0105')
    def attention_inputs(self, desc, cache_mask, position, a, q_ahead):
        cache = self.attention_cache(desc)
        query_slice = a.query_heads * K.GPT_OSS_HEAD_SIZE * 2
        kv_blocks = a.kv_end - a.kv_start
        k_next = NextStrips(WEIGHT, kv_blocks)
        v_next = NextStrips(WEIGHT, kv_blocks)
        ahead = yield from self.mvmul_bf16_bias_dram(True, WEIGHT, WEIGHT, K.GPT_OSS_DIM, a.q_end - a.q_start,
                                                     K.ATTENTION_QUERY_F32_L1_ADDR, K.MVMUL_B_L1_ADDR, q_ahead,
                                                     k_next if q_ahead.count else None)
        yield from self.rd(K.ATTENTION_QUERY_F32_L1_ADDR, a.query_heads * K.GPT_OSS_HEAD_SIZE * 4)
        yield from self.rd(K.ROPE_COS_L1_ADDR, K.PREFILL_ROPE_BYTES)
        yield from self.produce(K.ATTENTION_QUERY_L1_ADDR, K.ATTENTION_QUERY_L1_ADDR + a.piece * query_slice,
                                query_slice)
        key_piece = K.ATTENTION_KEY_F32_L1_ADDR + a.piece * K.MVMUL_TILE_DIM * 4
        value_piece = K.ATTENTION_VALUE_L1_ADDR + a.piece * K.MVMUL_TILE_DIM * 2
        yield from self.mark(K.ATTENTION_KEY_F32_L1_ADDR)
        ahead = yield from self.mvmul_bf16_bias_dram(True, WEIGHT, WEIGHT, K.GPT_OSS_DIM, kv_blocks, key_piece,
                                                     K.MVMUL_B_L1_ADDR, ahead, v_next if ahead.count else None)
        yield from self.mark(K.ATTENTION_VALUE_L1_ADDR)
        yield from self.mvmul_bf16_bias_dram(False, WEIGHT, WEIGHT, K.GPT_OSS_DIM, kv_blocks, value_piece,
                                             K.MVMUL_B_L1_ADDR, ahead)
        if a.kv_group > 1:
            if cache.pieces > 1:
                yield from self.allgather_group_send(K.ATTENTION_QUERY_L1_ADDR, a.piece * query_slice, query_slice,
                                                     a.group_first, a.kv_group)
            yield from self.allgather_group_send(K.ATTENTION_KEY_F32_L1_ADDR, a.piece * K.MVMUL_TILE_DIM * 4,
                                                 K.MVMUL_TILE_DIM * 4, a.group_first, a.kv_group)
            yield from self.allgather_group_range(K.ATTENTION_VALUE_L1_ADDR, a.piece * K.MVMUL_TILE_DIM * 2,
                                                  K.MVMUL_TILE_DIM * 2, a.group_first, a.kv_group)
        yield from self.rd(K.ATTENTION_KEY_F32_L1_ADDR, K.GPT_OSS_HEAD_SIZE * 4, ('use', K.ATTENTION_KEY_F32_L1_ADDR))
        yield from self.wr(K.ATTENTION_KEY_L1_ADDR, K.GPT_OSS_HEAD_SIZE * 2)
        row = position & cache_mask
        piece_block, piece = self.attention_cache_block(cache, row // K.ATTENTION_BLOCK_TOKENS)
        if a.piece == piece:
            yield from self.write_cache_vector(cache.piece[piece], 0, piece_block, row, K.ATTENTION_KEY_L1_ADDR)
            yield from self.write_cache_vector(cache.piece[piece], cache.value_offset, piece_block, row,
                                               K.ATTENTION_VALUE_L1_ADDR, ('use', K.ATTENTION_VALUE_L1_ADDR))
            yield from self.noc_wait_outstanding_id0()

    @mirrors('657758b3')
    def attention_stage_token(self, a, spread):
        heads = K.GPT_OSS_QUERY_GROUP if spread else a.query_heads
        head = 0 if spread else a.query_head_first % K.GPT_OSS_QUERY_GROUP
        yield from self.mark(K.ATTENTION_QUERY_FACE_L1_ADDR)
        yield from self.attention_stage_query_faces(K.ATTENTION_QUERY_L1_ADDR + head * K.GPT_OSS_HEAD_SIZE * 2,
                                                    self.attention_faces(0), 0, heads,
                                                    ('use', K.ATTENTION_QUERY_L1_ADDR))
        if a.kv_group > 1:
            yield from self.allgather_group_range(0, 0, 0, a.group_first, a.kv_group)

    def attention_sinks_read(self, desc):
        yield from self.noc_read_to_l1_async_id(1, None, 0, K.ATTENTION_SINK_L1_ADDR, K.GPT_OSS_QUERY_HEADS * 2)

    @mirrors('cc847fc0')
    def attention_helper_start(self, desc, count, sink_first):
        task = K.L1_HELPER_TASK_ADDR
        helper = self.helper_coord(0)
        sequence = self.helper_sequence + 1  # TT_L1_HELPER_SEQUENCE_ADDR
        self.helper_sequence = sequence
        yield from self.wr(K.L1_HELPER_SEQUENCE_ADDR, 4)
        yield from self.wr(task, 16)
        faces = self.attention_faces(0)
        yield from self.noc_write_from_l1_async(helper, faces, faces, K.ATTENTION_QUERY_FACE_BYTES)
        yield from self.noc_write_from_l1(helper, task, task, 12, value=(desc, count, sink_first))
        yield from self.noc_write_from_l1_async(helper, task + 12, task + 12, 4, post=sequence)
        return sequence

    @mirrors('6cfc775e')
    def attention_tokens(self, desc, tokens, first_count, output_base, a, helped=False):
        cache = self.attention_cache(desc)
        tiles = 1 if helped else 1 + self.prefill_helpers()

        def split(tile):
            return (tile * tokens + tiles - 1) // tiles

        kept = split(1)
        upper = [0] * K.MAX_HELPERS
        yield from self.noc_wait_outstanding_id(1)
        if self.S <= K.GPT_OSS_KV_HEADS or cache.pieces == 1:
            helpers = tiles - 1 if self.S <= K.GPT_OSS_KV_HEADS else 0
            for h in range(helpers):
                first, end = split(1 + h), split(2 + h)
                upper[h] = ((yield from self.prefill_partner_attention_post(desc, tokens, first, end, first_count,
                                                                             a.query_head_first, h))
                            if first < end else 0)
            yield from self.attention_pass(cache, a.query_head_first, a.query_heads, kept if helpers else tokens,
                                           first_count, output_base)
            for h in range(helpers):
                yield from self.prefill_partner_wait(upper[h], h)
            return
        head_first = a.query_head_first % K.GPT_OSS_QUERY_GROUP
        sink_first = a.query_head_first - head_first
        halves = 1 if helped else 0
        run = self.F['attention_quarter_run']
        helper = helped and first_count > (self.mesh.helper_runs * cache.pieces + a.piece) * run
        yield from self.mark(K.ATTENTION_OUTPUT_SAVE_L1_ADDR)
        sequence = (yield from self.attention_helper_start(desc, first_count, sink_first)) if helper else 0
        for h in range(tiles - 1):
            first, end = split(1 + h), split(2 + h)
            upper[h] = ((yield from self.prefill_partner_attention_post(desc, tokens, first, end, first_count,
                                                                         sink_first, h)) if first < end else 0)
        yield from self.attention_pass(cache, sink_first, K.GPT_OSS_QUERY_GROUP, kept, first_count, 0, a.piece, 0,
                                       False, halves, tokens)
        if helper:
            yield from self.l1_wait_equal((self.p, K.L1_HELPER_DONE_ADDR, self.helper_coord(0)), sequence)
        for h in range(tiles - 1):
            yield from self.prefill_partner_wait(upper[h], h)
        yield from self.allgather_group_range(K.ATTENTION_OUTPUT_SAVE_L1_ADDR,
                                              (a.piece << halves) * tokens * K.ATTENTION_PARTIAL_BYTES,
                                              (2 if helper else 1) * tokens * K.ATTENTION_PARTIAL_BYTES,
                                              a.group_first, a.kv_group)
        for h in range(tiles - 1):
            first, end = split(1 + h), split(2 + h)
            upper[h] = ((yield from self.prefill_partner_combine_post(desc, tokens, first, end, first_count,
                                                                       head_first, a.query_heads, output_base, h))
                        if first < end else 0)
        for token in range(kept):
            output = output_base + token * a.query_heads * K.GPT_OSS_HEAD_SIZE * 2
            count = first_count + token
            if helped:
                parts = [part for part in range(2 * cache.pieces)
                         if count > ((part >> 1) + (self.mesh.helper_runs * cache.pieces if part & 1 else 0)) * run]
            else:
                parts = range(min((count + run - 1) // run, cache.pieces))
            yield from self.attention_combine(token, tokens, a.query_heads, output, parts)
        for h in range(tiles - 1):
            yield from self.prefill_partner_wait(upper[h], h)

    @mirrors('481c32ff')
    def attention_helper(self):
        task = K.L1_HELPER_TASK_ADDR
        prefill_task = K.L1_PREFILL_TASK_ADDR
        quarter = (self.mesh_shard_index() - K.MAX_GLOBAL_SHARDS) % (self.S // K.GPT_OSS_KV_HEADS)
        shard = self.mesh.shard_of(self)
        save = self.attention_save_addr(0, 2 * quarter + 1, 1)
        done = 0
        self.prefill_done = 0
        while True:
            which = yield ('wait_any', (((self.p, prefill_task, shard), self.prefill_done + 1),
                                        ((self.p, task + 12, shard), done + 1)))
            if which == 0:
                self.prefill_done += 1
                yield from self.prefill_partner_task(prefill_task)
                continue
            done += 1
            desc, count, sink_first = yield from self.rd(task, 12, 'ever')
            yield from self.attention_sinks_read(desc)
            yield from self.noc_wait_outstanding_id(1)
            cache = self.attention_cache(desc)
            first = self.attention_first_half_rows(self.attention_quarter_rows(count, quarter, cache.pieces))
            pieces = list(cache.piece)
            pieces[quarter] = (pieces[quarter][0], pieces[quarter][1] + first // K.ATTENTION_BLOCK_TOKENS *
                               K.ATTENTION_KEY_BLOCK_BYTES)
            yield from self.attention_pass(cache._replace(piece=pieces), sink_first, K.GPT_OSS_QUERY_GROUP, 1,
                                           count, 0, quarter, 0, False, 2)
            yield from self.mark(K.ATTENTION_QUERY_FACE_L1_ADDR)
            yield from self.noc_write_from_l1(shard, save, save, K.ATTENTION_PARTIAL_BYTES)
            yield from self.wr(K.L1_HELPER_DONE_ADDR, 4)
            yield from self.noc_write_from_l1(shard, K.L1_HELPER_DONE_ADDR, K.L1_HELPER_DONE_ADDR, 4, post=done)

    @mirrors('16daa1dd')
    def attention_gather_output(self, output_base, a):
        attended_slice = a.query_heads * K.GPT_OSS_HEAD_SIZE * 2
        chip_first = a.shard - a.shard % self.P
        yield from self.allgather_range(output_base, a.shard * attended_slice, attended_slice)
        yield from self.exchange_across_chips(output_base, chip_first * attended_slice, self.P * attended_slice, 0, 1)

    @mirrors('28ec84e1')
    def attention_phase(self, desc, cache_mask, position, count, q_ahead):
        a = self.attention_shard()
        output_base = K.ATTENTION_OUT_L1_ADDR
        attended_slice = a.query_heads * K.GPT_OSS_HEAD_SIZE * 2
        yield from self.attention_sinks_read(desc)
        yield from self.attention_inputs(desc, cache_mask, position, a, q_ahead)
        yield from self.attention_stage_token(a, cache_mask == FULL_MASK and a.kv_group > 1)
        yield from self.mark(output_base)
        yield from self.attention_tokens(desc, 1, count, output_base + a.shard * attended_slice, a, True)
        o_ahead = yield from self.attention_output_read_ahead(desc, a.shard, a.shard_count)
        yield from self.attention_gather_output(output_base, a)
        return o_ahead

    @mirrors('1bb3bf65')
    def attention_norm(self, desc):
        a = self.attention_shard()
        q = NextStrips(WEIGHT, a.q_end - a.q_start)
        yield from self.mvmul_bf16_bias_read_ahead(True, WEIGHT, a.q_end - a.q_start, K.ATTENTION_QUERY_F32_L1_ADDR)
        yield from self.mvmul_bf16_bias_read_ahead(True, WEIGHT, a.kv_end - a.kv_start, K.ATTENTION_KEY_F32_L1_ADDR +
                                                   a.piece * K.MVMUL_TILE_DIM * 4)
        yield from self.mvmul_bf16_bias_read_ahead(False, WEIGHT, a.kv_end - a.kv_start, K.ATTENTION_VALUE_L1_ADDR +
                                                   a.piece * K.MVMUL_TILE_DIM * 2)
        return (yield from self.rms_norm_to_bf16_vector(K.MOE_RESIDUAL_L1_ADDR, WEIGHT, K.MVMUL_B_L1_ADDR,
                                                        K.RMS_SCALAR_L1_ADDR, q))

    @mirrors('e3bdd6e8')
    def layer(self, desc, cache_mask, position, attention_count):
        q_ahead = yield from self.attention_norm(desc)
        o_ahead = yield from self.attention_phase(desc, cache_mask, position, attention_count, q_ahead)
        yield from self.run_attention_output_projection(WEIGHT, WEIGHT, self.mesh_shard_index(), self.S, o_ahead)
        yield from self.moe(WEIGHT, desc)

    @mirrors('1a13312b')
    def layers(self, position, count):
        for i in range(count):
            first = position + 1 - K.GPT_OSS_SLIDING_WINDOW if i % 2 == 0 and position + 1 > \
                K.GPT_OSS_SLIDING_WINDOW else 0
            yield from self.layer(i, RING_MASK if i % 2 == 0 else FULL_MASK, position, position + 1 - first)

    # The MoE half of a decode layer.
    @mirrors('f52d3bf7')
    def moe(self, post_norm, desc):
        shard, shard_count = self.mesh_shard_index(), self.S
        own = self.residual_first(shard, shard_count) * 4
        size = self.residual_elements(shard, shard_count) * 4
        yield from self.rd(K.MOE_PROJECTED_L1_ADDR + own, size)
        yield from self.produce(K.MOE_RESIDUAL_L1_ADDR, K.MOE_RESIDUAL_L1_ADDR + own, size)
        experts = self.mesh.experts
        parts = tt_router_shards(experts, self.P)
        rows = experts // parts
        offset = self.mesh_peer_index() % parts * rows * 4
        yield from self.mvmul_bf16_bias_read_ahead(True, WEIGHT, rows // K.MVMUL_TILE_DIM,
                                                   K.BF16_MVMUL_OUT_L1_ADDR + offset)
        router = NextStrips(WEIGHT, rows // K.MVMUL_TILE_DIM)
        router_ahead = yield from self.rms_norm_to_bf16_vector(K.MOE_RESIDUAL_L1_ADDR, post_norm, K.MVMUL_B_L1_ADDR,
                                                               K.RMS_SCALAR_L1_ADDR, router)
        yield from self.mark(K.BF16_MVMUL_OUT_L1_ADDR)
        yield from self.mvmul_bf16_bias_dram(True, WEIGHT, WEIGHT, K.GPT_OSS_DIM, rows // K.MVMUL_TILE_DIM,
                                             K.BF16_MVMUL_OUT_L1_ADDR + offset, K.MVMUL_B_L1_ADDR, router_ahead)
        if rows < experts:
            yield from self.allgather_range(K.BF16_MVMUL_OUT_L1_ADDR, offset, rows * 4)
        yield from self.rd(K.BF16_MVMUL_OUT_L1_ADDR, experts * 4, ('use', K.BF16_MVMUL_OUT_L1_ADDR))
        expert_index = self.mesh.route(desc, self.position)
        ahead = yield from self.moe_hidden(desc, expert_index, shard, shard_count)
        yield from self.moe_down(desc, expert_index, shard, shard_count, ahead)

    @mirrors('09dc23f5')
    def moe_hidden(self, desc, expert_index, shard, shard_count):
        peers = self.P
        down_first = tt_residual_block_bound(shard, shard_count)
        down_count = tt_residual_block_bound(shard + 1, shard_count) - down_first
        hidden = [tt_expert_hidden_slice(e, shard, shard_count, peers) for e in expert_index]
        gather_offset = [s.first * K.MVMUL_TILE_DIM * 2 for s in hidden]
        gather_bytes = [s.count * K.MVMUL_TILE_DIM * 2 for s in hidden]
        ahead = StripsAhead(0, 0)
        for i in range(4):
            yield from self.mvmul_bfp8_bias_read(WEIGHT, K.MOE_DOWN4_L1_ADDR + i * K.MOE_DOWN4_EXPERT_BYTES, down_first,
                                                 down_count, 2)
        yield from self.mark(K.MOE_HIDDEN_L1_ADDR)
        for selected in range(4):
            yield from self.mark(K.MOE_HIDDEN_L1_ADDR + selected * K.SWIGLU_OUTPUT_BYTES)
        for selected in range(4):
            first_block, block_count = hidden[selected]
            next = NextStrips(WEIGHT, block_count)
            yield from self.mvmul_bfp8_bias_read(WEIGHT, K.SWIGLU_GATE_L1_ADDR, first_block, block_count, 0)
            yield from self.mvmul_bfp8_bias_read(WEIGHT, K.SWIGLU_UP_L1_ADDR, first_block, block_count, 2)
            ahead = yield from self.mvmul_blocks_dram('bfp8', WEIGHT, K.SWIGLU_GATE_L1_ADDR, K.GPT_OSS_DIM,
                                                      first_block, block_count, K.MVMUL_B_L1_ADDR, 32, ahead, next)
            next = NextStrips(WEIGHT, hidden[selected + 1].count if selected < 3 else down_count)
            ahead = yield from self.mvmul_blocks_dram('bfp8', WEIGHT, K.SWIGLU_UP_L1_ADDR, K.GPT_OSS_DIM, first_block,
                                                      block_count, K.MVMUL_B_L1_ADDR, 32, ahead, next)
            yield from self.swiglu_blocks(K.MOE_HIDDEN_L1_ADDR + selected * K.SWIGLU_OUTPUT_BYTES, first_block,
                                          block_count)
        yield from self.allgather_strided(K.MOE_HIDDEN_L1_ADDR, K.SWIGLU_OUTPUT_BYTES, 4, gather_offset, gather_bytes)
        chip_first = shard - shard % peers
        begin = tt_hidden_block_bound(chip_first, shard_count)
        end = tt_hidden_block_bound(chip_first + peers, shard_count)
        yield from self.exchange_across_chips(K.MOE_HIDDEN_L1_ADDR, begin * K.MVMUL_TILE_DIM * 2,
                                              (end - begin) * K.MVMUL_TILE_DIM * 2, K.SWIGLU_OUTPUT_BYTES, 4)
        return ahead

    def swiglu_blocks(self, output_base, first_block, block_count, gate_base=K.SWIGLU_GATE_L1_ADDR, row_bytes=32):
        tiles = gate_base + first_block // 4 * K.SWIGLU_TILE_BYTES
        end = gate_base + (first_block + block_count + 3) // 4 * K.SWIGLU_TILE_BYTES
        yield from self.rd(tiles, end - tiles)
        yield from self.rd(tiles + K.SWIGLU_EXPERT_BYTES, end - tiles)
        yield from self.wr(output_base + first_block * row_bytes, block_count * row_bytes)

    @mirrors('1513fca8')
    def moe_down(self, desc, expert_index, shard, shard_count, ahead):
        first_block = tt_residual_block_bound(shard, shard_count)
        block_count = tt_residual_block_bound(shard + 1, shard_count) - first_block
        for selected in range(4):
            ahead = yield from self.mvmul_blocks_dram(
                'bfp8', WEIGHT, K.MOE_DOWN4_L1_ADDR + selected * K.MOE_DOWN4_EXPERT_BYTES, K.GPT_OSS_DIM, first_block,
                block_count, K.MOE_HIDDEN_L1_ADDR + selected * K.SWIGLU_OUTPUT_BYTES, 32, ahead,
                NextStrips(WEIGHT, block_count) if selected < 3 else None)
        yield from self.moe_reduce_blocks(first_block, block_count, K.MOE_RESIDUAL_L1_ADDR)

    def moe_reduce_blocks(self, first_block, block_count, residual, mark=True):
        for selected in range(4):
            base = K.MOE_DOWN4_L1_ADDR + selected * K.MOE_DOWN4_EXPERT_BYTES
            yield from self.rd(base + first_block // 4 * K.SWIGLU_TILE_BYTES,
                               ((first_block + block_count + 3) // 4 - first_block // 4) * K.SWIGLU_TILE_BYTES)
        at = residual + first_block * K.MVMUL_TILE_DIM * 4
        yield from self.rd(at, block_count * K.MVMUL_TILE_DIM * 4)
        if mark:
            yield from self.mark(K.MOE_RESIDUAL_L1_ADDR)
        yield from self.wr(at, block_count * K.MVMUL_TILE_DIM * 4)

    @mirrors('e08239f0')
    def final_logits(self, first_block, block_count):
        chunk_blocks = (K.SWIGLU_GATE_L1_ADDR - K.BF16_MVMUL_OUT_L1_ADDR) // 4 // K.MVMUL_TILE_DIM
        end_block = first_block + block_count
        next = NextStrips(WEIGHT, min(block_count, chunk_blocks))
        ahead = yield from self.rms_norm_to_bf16_vector(K.MOE_RESIDUAL_L1_ADDR, WEIGHT, K.MVMUL_B_L1_ADDR,
                                                        K.RMS_SCALAR_L1_ADDR, next)
        for block in range(first_block, end_block, chunk_blocks):
            current = next.blocks
            following = block + current
            next = NextStrips(WEIGHT, min(end_block - following, chunk_blocks))
            ahead = yield from self.mvmul_bf16_fp32_dram(WEIGHT, K.GPT_OSS_DIM, current, ahead,
                                                         next if next.blocks else None)
            yield from self.noc_write_from_l1_wide_async(LOGITS, block * K.MVMUL_TILE_DIM * 4, K.BF16_MVMUL_OUT_L1_ADDR,
                                                         current * K.MVMUL_TILE_DIM * 4)
            yield from self.noc_wait_outstanding_id0()

    @mirrors('5b9c2fd8')
    def final_logits_shard(self):
        shard = self.mesh_shard_index()
        first_block = tt_logits_block_bound(shard, self.S)
        yield from self.final_logits(first_block, tt_logits_block_bound(shard + 1, self.S) - first_block)

    def load_token_embedding(self, token):
        first = self.residual_first(self.mesh_shard_index(), self.S)
        elements = self.residual_elements(self.mesh_shard_index(), self.S)
        yield from self.noc_read_to_l1(None, 0, K.RMS_WEIGHT_L1_ADDR + first * 2, elements * 2)
        yield from self.rd(K.RMS_WEIGHT_L1_ADDR + first * 2, elements * 2)
        yield from self.produce(K.MOE_RESIDUAL_L1_ADDR, K.MOE_RESIDUAL_L1_ADDR + first * 4, elements * 4)

    @mirrors('d2fefc30')
    def token(self, token_index, position, layer_count, flags):
        self.position = position
        yield from self.noc_read_to_l1_async(None, 0, K.ROPE_COS_L1_ADDR, K.PREFILL_ROPE_BYTES)
        yield from self.load_token_embedding(token_index)
        yield from self.layers(position, layer_count)
        if flags & K.TOKEN_FLAG_LOGITS:
            yield from self.final_logits_shard()

    # Prefill: the attention half in batches, the MoE half over the command, staged in this shard's DRAM.
    @mirrors('e3b0c442')
    def prefill_stage(self, offset):
        return (self.stage_space, offset)  # TT_L1_PREFILL_STAGE_COORD_ADDR, TT_L1_PREFILL_STAGE_SRC_ADDR

    def prefill_slot_bytes(self):
        return self.residual_elements(self.mesh_shard_index(), self.S) * 4

    @mirrors('5f573574')
    def prefill_residual_stage(self, token):
        layout = self.F
        return self.prefill_stage(K.PREFILL_MAX_TOKENS * (K.GPT_OSS_DIM * 2 + 4 * layout['prefill_layout.down_bytes']) +
                                  token * self.prefill_slot_bytes())

    def prefill_residual_slot(self, row):
        return self.F['prefill_layout.residual'] + row * self.prefill_slot_bytes()

    @mirrors('21f62541')
    def prefill_residuals(self, first, count, save):
        stage = self.prefill_residual_stage(first)
        residual = self.F['prefill_layout.residual']
        for done, size in chunks(count * self.prefill_slot_bytes()):
            if save:
                yield from self.noc_write_from_l1_async(stage[0], stage[1] + done, residual + done, size)
            else:
                yield from self.noc_read_to_l1_async(stage[0], stage[1] + done, residual + done, size)
        if not save:
            yield from self.noc_wait_outstanding_id0()

    def prefill_vector(self, row):
        return K.PREFILL_STAGE_L1_ADDR + (row & 1) * K.PREFILL_VECTOR_BYTES

    def prefill_group_input(self):
        return K.PREFILL_STAGE_L1_ADDR + 2 * K.PREFILL_VECTOR_BYTES

    def prefill_row_output(self, row):
        return self.F['prefill_layout.row_output'] + row * self.F['prefill_layout.row_output_bytes']

    def prefill_moe_input(self, slot):
        return K.PREFILL_MOE_INPUT_L1_ADDR + slot * self.F['prefill_input_bytes']

    def prefill_norm_set_base(self, row):
        return K.PREFILL_NORM_INPUT_L1_ADDR + row // self.F['prefill_norm_rows'] % 2 * self.F['prefill_norm_set']

    def prefill_norm_input(self, row):
        return self.prefill_norm_set_base(row)

    def prefill_norm_weight(self, row):
        return self.prefill_norm_set_base(row) + self.F['prefill_norm_weight_offset']

    def prefill_norm_own(self, row):
        return K.PREFILL_NORM_INPUT_L1_ADDR + self.F['prefill_norm_own_offset'] + row * self.F['prefill_norm_own_bytes']

    def prefill_norm_scalars(self, row):
        return K.RMS_SCALAR_L1_ADDR + (row & 1) * K.MAX_SHARDS * 4

    @mirrors('5cbe3f47')
    def prefill_norm_post(self, rows, token=None):
        shard = self.mesh_shard_index()
        peers = self.P
        couriers = self.S // peers - 1
        size = self.prefill_slot_bytes()
        stage = K.PREFILL_NORM_INPUT_L1_ADDR + self.F['prefill_norm_stage_offset']
        if not couriers or rows < 2:
            return False
        for i in range(0, rows, self.F['prefill_norm_rows']):
            yield from self.mark(self.prefill_norm_input(i))
        yield from self.mark(stage)
        for i in range(rows if token is not None else 0):
            slot = self.prefill_residual_stage(token + i)
            yield from self.noc_read_to_l1_async(slot[0], slot[1], self.prefill_norm_own(i), size)
        if token is not None:
            yield from self.noc_wait_outstanding_id0()
        owned = self.residual_first(shard, self.S) * 4
        chip_offset = self.residual_first(shard - shard % peers, self.S) * 4
        chip_bytes = self.F['prefill_norm_chip_bytes']
        for i in range(rows):
            source = self.prefill_residual_slot(i) if token is None else self.prefill_norm_own(i)
            yield from self.noc_write_from_l1_async(self.mesh_peer_coord(i % peers), self.prefill_norm_input(i) + owned,
                                                    source, size)
            for courier in range(couriers):
                yield from self.noc_write_from_l1_async(self.mesh_peer_coord(courier),
                                                        stage + i * chip_bytes + owned - chip_offset, source, size)
        yield from self.noc_wait_outstanding_id0()
        yield from self.allgather_barrier()
        yield from self.exchange_send(stage - chip_offset, chip_offset, chip_bytes, chip_bytes, rows, K.PCIE_STAGE_ADDR,
                                      1, since=stage)
        return True

    @mirrors('db8d685b')
    def prefill_norm_group(self, weight, first, end, posted, barrier):
        if not posted:
            owned = self.residual_first(self.mesh_shard_index(), self.S) * 4
            for row in range(first, end):
                yield from self.mark(self.prefill_norm_input(row))
                yield from self.noc_write_from_l1(self.noc_own_coord(), self.prefill_norm_input(row) + owned,
                                                  self.prefill_residual_slot(row), self.prefill_slot_bytes())
                yield from self.rms_norm_to_bf16_vector(self.prefill_norm_input(row), weight,
                                                        self.prefill_moe_input(row), self.prefill_norm_scalars(row),
                                                        None, False, self.prefill_norm_weight(row))
            return
        for row in range(first, end):
            yield from self.mark(self.prefill_moe_input(row))
        row = first + self.mesh_peer_index()
        owner = row < end
        if owner:
            yield from self.rms_norm_to_bf16_vector(self.prefill_norm_input(row), weight, self.prefill_moe_input(row),
                                                    self.prefill_norm_scalars(row), None, True,
                                                    self.prefill_norm_weight(row))
        if barrier:
            yield from self.allgather_group_range(self.prefill_moe_input(row), 0,
                                                  self.F['prefill_input_bytes'] if owner else 0, 0, self.P)
        elif owner:
            yield from self.allgather_group_send(self.prefill_moe_input(row), 0, self.F['prefill_input_bytes'], 0,
                                                 self.P)
            yield from self.peer_writes_wait()

    @mirrors('3953f6e3')
    def prefill_norms_ahead(self, first, count):
        return self.S > self.P and (yield from self.prefill_norm_post(min(count, self.F['prefill_layout.rows']), first))

    @mirrors('60bc97b5')
    def prefill_norms(self, weight, count, posted=False):
        rows = self.F['prefill_norm_rows']
        gathered = posted or (yield from self.prefill_norm_post(count))
        if gathered:
            yield from self.exchange_finish(self.prefill_norm_input(0), self.F['prefill_norm_set'], count, True,
                                            K.PCIE_STAGE_ADDR, None, 1)
        for group in range(0, count, rows):
            end = min(group + rows, count)
            yield from self.prefill_norm_group(weight, group, end, gathered, end == count)

    def prefill_group_store(self, groups, row, src, columns, since=None):
        yield from self.rd(src, columns * 2, ('use', src) if since is None else since)
        yield from self.wr(groups + row // 8 * columns * K.MVMUL_GROUP_ROW_BYTES // K.MVMUL_TILE_DIM,
                           columns * K.MVMUL_GROUP_ROW_BYTES // K.MVMUL_TILE_DIM)

    def prefill_inputs_to_groups(self, rows, marked=True):
        for first in range(0, rows, 8):
            for row in range(first, min(rows, first + 8)):
                slot = self.prefill_moe_input(row)
                yield from self.rd(slot, K.GPT_OSS_DIM * 2, ('use', slot) if marked else None)
            yield from self.wr(self.prefill_group_input() + first // 8 * K.PREFILL_DIM_GROUP_BYTES,
                               K.PREFILL_DIM_GROUP_BYTES)

    @mirrors('e0e214df')
    def prefill_rows_matvec(self, fp32, weight, bias, columns, blocks, count, output_base):
        block_bytes = K.MVMUL_TILE_DIM * (4 if fp32 else 2)
        for row in range(count):
            yield from self.noc_read_to_l1_async(bias[0], bias[1], output_base[row], blocks * block_bytes)
        tokens = MvmulGroups(count, self.prefill_group_input(), output_base, K.SWIGLU_TILE_BYTES)
        yield from self.mvmul_groups_dram('bf16', weight, columns, 0, blocks, tokens, block_bytes)

    @mirrors('4351b620')
    def prefill_kv_matvecs(self, count, k_weight, k_bias, v_weight, v_bias, key, value):
        kv_blocks = K.KV_ROW_BLOCKS // self.S
        yield from self.prefill_rows_matvec(True, k_weight, k_bias, K.GPT_OSS_DIM, kv_blocks, count, key)
        yield from self.prefill_rows_matvec(False, v_weight, v_bias, K.GPT_OSS_DIM, kv_blocks, count, value)

    @mirrors('20f62f42')
    def prefill_partner_kv_post(self, count, k_weight, k_bias, v_weight, v_bias, key, value):
        task = yield from self.prefill_partner_words()
        words = {'kind': 3, 'count': count, 'key': key, 'value': value}
        yield from self.wr(task + 4, 13 * 4)
        return (yield from self.prefill_partner_send(13, value, 0, 0, 0, words))

    @mirrors('7274c7c3')
    def prefill_partner_kv(self, task, worker):
        count = task['count']
        group = self.prefill_group_input()
        for done, length in chunks((count + 7) // 8 * K.PREFILL_DIM_GROUP_BYTES):
            yield from self.noc_read_to_l1_async(worker, group + done, group + done, length)
        key = [task['key'] + row * K.GPT_OSS_HEAD_SIZE * 4 for row in range(K.MVMUL_ROWS_MAX)]
        value = [task['value'] + row * 2 * K.ATTENTION_CACHE_ROW_BYTES for row in range(K.MVMUL_ROWS_MAX)]
        yield from self.noc_wait_outstanding_id0()
        yield from self.mark(group)
        yield from self.wr(group, (count + 7) // 8 * K.PREFILL_DIM_GROUP_BYTES)
        yield from self.prefill_kv_matvecs(count, WEIGHT, WEIGHT, WEIGHT, WEIGHT, key, value)
        kv_blocks = K.KV_ROW_BLOCKS // self.S
        for row in range(count):
            yield from self.noc_write_from_l1_async(worker, key[row], key[row], kv_blocks * K.MVMUL_TILE_DIM * 4)
            yield from self.noc_write_from_l1_async(worker, value[row], value[row], kv_blocks * K.MVMUL_TILE_DIM * 2)

    def prefill_query(self, row):
        return K.PREFILL_QUERY_L1_ADDR + row * K.ATTENTION_QUERY_FACE_BYTES

    def prefill_key_f32(self, row):
        return K.PREFILL_KEY_F32_L1_ADDR + row * K.GPT_OSS_HEAD_SIZE * 4

    def prefill_kv(self, row):
        return K.PREFILL_KV_L1_ADDR + row * 2 * K.ATTENTION_CACHE_ROW_BYTES

    @mirrors('d44669a4')
    def prefill_attention_inputs(self, desc, cache_mask, position, count, query, a, sliding):
        cache = self.attention_cache(desc)
        query_slice = a.query_heads * K.GPT_OSS_HEAD_SIZE * 2
        kv_blocks = a.kv_end - a.kv_start
        key_slice = kv_blocks * K.MVMUL_TILE_DIM * 4
        value_slice = kv_blocks * K.MVMUL_TILE_DIM * 2
        for row in range(count):
            yield from self.rd(query + row * self.F['prefill_layout.row_output_bytes'], query_slice * 2)
            yield from self.rd(K.PREFILL_ROPE_L1_ADDR + row * K.PREFILL_ROPE_BYTES, K.PREFILL_ROPE_BYTES)
            yield from self.wr(self.prefill_query(row) + a.piece * query_slice, query_slice)
        if a.kv_group > 1:
            for row in range(count):
                yield from self.allgather_group_send(self.prefill_query(row), a.piece * query_slice, query_slice,
                                                     a.group_first, a.kv_group)
                yield from self.allgather_group_send(self.prefill_key_f32(row), a.piece * key_slice, key_slice,
                                                     a.group_first, a.kv_group)
                yield from self.allgather_group_send(self.prefill_kv(row) + K.ATTENTION_CACHE_ROW_BYTES,
                                                     a.piece * value_slice, value_slice, a.group_first, a.kv_group)
            yield from self.peer_writes_wait()
            yield from self.allgather_group_range(0, 0, 0, a.group_first, a.kv_group)
        for row in range(count):
            yield from self.rd(self.prefill_key_f32(row), K.GPT_OSS_HEAD_SIZE * 4, ('use', self.prefill_key_f32(row)))
            yield from self.wr(self.prefill_kv(row), K.ATTENTION_CACHE_ROW_BYTES)
        yield from self.mark(K.ATTENTION_QUERY_FACE_L1_ADDR)
        for row in range(count):
            cache_row = (position + row) & cache_mask
            piece_block, piece = self.attention_cache_block(cache, cache_row // K.ATTENTION_BLOCK_TOKENS)
            value = self.prefill_kv(row) + K.ATTENTION_CACHE_ROW_BYTES
            if (row % a.kv_group if cache.pieces == 1 else piece) == a.piece:
                yield from self.write_cache_vector(cache.piece[piece], 0, piece_block, cache_row, self.prefill_kv(row))
                yield from self.write_cache_vector(cache.piece[piece], cache.value_offset, piece_block, cache_row,
                                                   value, ('use', value))
            if not sliding or row % a.kv_group == a.piece:
                yield from self.attention_stage_query_faces(self.prefill_query(row),
                                                            self.attention_faces(row * K.GPT_OSS_QUERY_GROUP), 0,
                                                            K.GPT_OSS_QUERY_GROUP, ('use', self.prefill_query(row)))
        yield from self.noc_wait_outstanding_id0()
        if not sliding and a.kv_group > 1:
            yield from self.allgather_group_range(0, 0, 0, a.group_first, a.kv_group)

    @mirrors('5452a6d9')
    def prefill_sliding_attention(self, desc, layer_index, first, count, query):
        a = self.attention_shard()
        me = self.noc_own_coord()
        attended_slice = a.query_heads * K.GPT_OSS_HEAD_SIZE * 2
        cache = self.attention_cache(desc)
        ring_blocks = K.GPT_OSS_SLIDING_WINDOW // K.ATTENTION_BLOCK_TOKENS
        ring = (('l1', me), K.ATTENTION_KEY_CHUNK_L1_ADDR)
        ring_values = K.ATTENTION_VALUE_CHUNK_L1_ADDR - K.ATTENTION_KEY_CHUNK_L1_ADDR
        yield from self.attention_load_blocks(cache, 0, 0, 0, ring_blocks, K.ATTENTION_KEY_CHUNK_L1_ADDR, 0)
        yield from self.attention_load_blocks(cache, cache.value_offset, 0, 0, ring_blocks,
                                              K.ATTENTION_VALUE_CHUNK_L1_ADDR, 1)
        yield from self.noc_wait_outstanding_id0()
        yield from self.noc_wait_outstanding_id(1)
        yield from self.prefill_attention_inputs(desc, RING_MASK, first, count, query, a, True)
        ring_rows = 0
        for row in range(a.piece, count, a.kv_group):
            position = first + row
            while ring_rows <= row:
                ring_row = (first + ring_rows) & RING_MASK
                staged = self.prefill_kv(ring_rows)
                yield from self.write_cache_vector(ring, 0, ring_row // K.ATTENTION_BLOCK_TOKENS, ring_row, staged)
                yield from self.write_cache_vector(ring, ring_values, ring_row // K.ATTENTION_BLOCK_TOKENS, ring_row,
                                                   staged + K.ATTENTION_CACHE_ROW_BYTES,
                                                   ('use', staged + K.ATTENTION_CACHE_ROW_BYTES))
                ring_rows += 1
            yield from self.noc_wait_outstanding_id0()
            window = position + 1 - max(0, position + 1 - K.GPT_OSS_SLIDING_WINDOW)
            yield from self.attention_pass(cache, a.query_head_first - a.query_head_first % 8, 8, 1, window,
                                           K.ATTENTION_OUT_L1_ADDR, 0, row * 8, True)
            for peer in range(a.kv_group):
                yield from self.noc_write_from_l1_async(self.mesh_peer_coord(a.group_first + peer),
                                                        K.PREFILL_ATTENTION_OUT_L1_ADDR + row * attended_slice,
                                                        K.ATTENTION_OUT_L1_ADDR + peer * attended_slice,
                                                        attended_slice)
            yield from self.noc_wait_outstanding_id0()
        if a.kv_group > 1:
            yield from self.allgather_group_range(0, 0, 0, a.group_first, a.kv_group)

    @mirrors('6be6390d')
    def prefill_qkv(self, desc, count):
        q_blocks = K.QUERY_ROW_BLOCKS // self.S
        kv_blocks = K.KV_ROW_BLOCKS // self.S
        a = self.attention_shard()
        query, key, value = [], [], []
        for row in range(count):
            query.append(self.prefill_row_output(row))
            key.append(self.prefill_key_f32(row) + a.piece * kv_blocks * K.MVMUL_TILE_DIM * 4)
            value.append(self.prefill_kv(row) + K.ATTENTION_CACHE_ROW_BYTES + a.piece * kv_blocks * K.MVMUL_TILE_DIM * 2)
            for base in (self.prefill_query(row), self.prefill_key_f32(row),
                         self.prefill_kv(row) + K.ATTENTION_CACHE_ROW_BYTES):
                yield from self.mark(base)
        kv = (yield from self.prefill_partner_kv_post(count, WEIGHT, WEIGHT, WEIGHT, WEIGHT, key[0], value[0])) \
            if self.prefill_helpers() else 0
        yield from self.prefill_rows_matvec(True, WEIGHT, WEIGHT, K.GPT_OSS_DIM, q_blocks, count, query)
        if kv:
            yield from self.prefill_partner_wait(kv)
        else:
            yield from self.prefill_kv_matvecs(count, WEIGHT, WEIGHT, WEIGHT, WEIGHT, key, value)

    def prefill_output_rows(self):
        return K.PREFILL_MOE_INPUT_L1_ADDR

    @mirrors('fb728ed9')
    def prefill_attention_outputs(self, count, a, desc, next):
        rows = self.prefill_output_rows()
        slice = a.query_heads * K.GPT_OSS_HEAD_SIZE * 2
        peers = self.P
        yield from self.allgather_barrier()
        yield from self.mark(rows)
        offsets, sizes = [], []
        for row in range(count):
            yield from self.noc_write_from_l1_async(self.noc_own_coord(),
                                                    rows + row * K.PREFILL_VECTOR_BYTES + a.shard * slice,
                                                    K.PREFILL_ATTENTION_OUT_L1_ADDR + row * slice, slice,
                                                    since=('use', K.PREFILL_ATTENTION_OUT_L1_ADDR))
            offsets.append(a.shard * slice)
            sizes.append(slice)
        yield from self.noc_wait_outstanding_id0()
        yield from self.allgather_strided(rows, K.PREFILL_VECTOR_BYTES, count, offsets, sizes)
        yield from self.exchange_send(rows, (a.shard - a.shard % peers) * slice, peers * slice, K.PREFILL_VECTOR_BYTES,
                                      count, K.PCIE_STAGE_ADDR, 1)
        if desc is not None:
            yield from self.prefill_qkv(desc, next)
        yield from self.exchange_finish(rows, K.PREFILL_VECTOR_BYTES, count, False, K.PCIE_STAGE_ADDR, None, 1)
        for row in range(count):
            yield from self.prefill_group_store(self.prefill_group_input(), row, rows + row * K.PREFILL_VECTOR_BYTES,
                                                K.GPT_OSS_QUERY_WIDTH, ('use', rows))

    @mirrors('2415e686')
    def prefill_attention(self, desc, layer_index, first_position, first_token, count, next, state):
        shard, shard_count = self.mesh_shard_index(), self.S
        me = self.noc_own_coord()
        a = self.attention_shard()
        yield from self.noc_wait_outstanding_id0()
        yield from self.noc_read_to_l1_async(None, 0, K.PREFILL_ROPE_L1_ADDR, count * K.PREFILL_ROPE_BYTES)
        yield from self.prefill_residuals(first_token, count, False)
        if not state & PREFILL_READY:
            yield from self.prefill_norms(WEIGHT, count, bool(state & PREFILL_POSTED))
            yield from self.mark(self.prefill_group_input())
            yield from self.prefill_inputs_to_groups(count)
            state = PREFILL_POSTED if next and (yield from self.prefill_norms_ahead(first_token + count, next)) else 0
            yield from self.prefill_qkv(desc, count)
        ahead = min(next, self.F['prefill_layout.rows'])
        pipelined = bool(state & PREFILL_POSTED)
        if pipelined:
            yield from self.prefill_norms(WEIGHT, ahead, True)
            yield from self.mark(self.prefill_group_input())
            yield from self.prefill_inputs_to_groups(ahead)
        attended_slice = a.query_heads * K.GPT_OSS_HEAD_SIZE * 2
        yield from self.attention_sinks_read(desc)
        yield from self.mark(K.PREFILL_ATTENTION_OUT_L1_ADDR)
        if layer_index % 2 == 0:
            yield from self.prefill_sliding_attention(desc, layer_index, first_position + first_token, count,
                                                      self.prefill_row_output(0))
        else:
            yield from self.prefill_attention_inputs(desc, FULL_MASK, first_position + first_token, count,
                                                     self.prefill_row_output(0), a, False)
            yield from self.attention_tokens(desc, count, first_position + first_token + 1,
                                             K.PREFILL_ATTENTION_OUT_L1_ADDR, a)
        peers = self.P
        if shard_count > peers:
            yield from self.prefill_attention_outputs(count, a, desc if pipelined else None, ahead)
        for row in range(count if shard_count == peers else 0):
            yield from self.mark(self.prefill_vector(row))
            yield from self.noc_write_from_l1(me, self.prefill_vector(row) + a.shard * attended_slice,
                                              K.PREFILL_ATTENTION_OUT_L1_ADDR + row * attended_slice, attended_slice)
            yield from self.attention_gather_output(self.prefill_vector(row), a)
            yield from self.prefill_group_store(self.prefill_group_input(), row, self.prefill_vector(row),
                                                K.GPT_OSS_QUERY_WIDTH)
        output = [self.prefill_output_rows() + row * K.PREFILL_VECTOR_BYTES if shard_count > peers
                  else self.prefill_row_output(row) for row in range(count)]
        first_block = tt_residual_block_bound(shard, shard_count)
        block_count = tt_residual_block_bound(shard + 1, shard_count) - first_block
        after = next - ahead if pipelined else next
        posted = bool(after) and (yield from self.prefill_norms_ahead(first_token + count + next - after, after))
        state = (PREFILL_READY if pipelined else 0) | (PREFILL_POSTED if posted else 0)
        yield from self.prefill_rows_matvec(True, WEIGHT, WEIGHT, K.GPT_OSS_QUERY_WIDTH, block_count, count, output)
        for row in range(count):
            size = self.residual_elements(shard, shard_count) * 4
            yield from self.rd(output[row], size)
            yield from self.rd(self.prefill_residual_slot(row), size)
            yield from self.wr(self.prefill_residual_slot(row), size)
        yield from self.prefill_residuals(first_token, count, True)
        return state

    def prefill_down_stage(self, row, rank):
        return K.PREFILL_MAX_TOKENS * self.F['prefill_input_bytes'] + (row * 4 + rank) * \
            self.F['prefill_layout.down_bytes']

    def prefill_down_slice(self, slot, first):
        return self.F['prefill_layout.down'] + slot * self.F['prefill_layout.down_bytes'] + first * 32 % 64

    @mirrors('e68f9af9')
    def prefill_expert_matvec(self, weight, bias, group, count, output, first_block, block_count, tile_bytes, chained,
                              last):
        for row in range(count):
            yield from self.mvmul_bfp8_bias_read(bias, output[row], first_block, block_count, 0, tile_bytes)
        tokens = MvmulGroups(count, group, output, tile_bytes)
        self.strip_chain = chained
        self.strip_chain_last = last
        yield from self.mvmul_groups_dram('bfp8', weight, K.GPT_OSS_DIM, first_block, block_count, tokens, 32)
        self.strip_chain = False

    def prefill_pass_set(self, n):
        return K.PREFILL_DOWN_INPUT2_L1_ADDR if n & 1 else self.F['prefill_layout.down_input']

    def prefill_chip_stage(self, set):
        if self.S > K.MAX_SHARDS:
            return set + (2 if self.prefill_helpers() < 3 else 1) * K.PREFILL_DIM_GROUP_BYTES
        return set

    @mirrors('20983500')
    def prefill_read_input(self, row, slot):
        input = self.prefill_stage(row * self.F['prefill_input_bytes'])
        yield from self.noc_read_to_l1_async_id(4, input[0], input[1], self.prefill_moe_input(slot),
                                                self.F['prefill_input_bytes'])

    def prefill_pass_split(self, count, tile):
        tiles = 1 + self.prefill_helpers()
        groups = (count + 7) // 8
        rest = groups % tiles
        return min((tile * (groups // tiles) + min(tile, rest)) * 8, count)

    def prefill_pass_tiles(self, count):
        return min((count + 7) // 8, 1 + self.prefill_helpers())

    def prefill_pass_owner(self, count, set, g):
        tile = 0
        while self.prefill_pass_split(count, tile + 1) <= g * 8:
            tile += 1
        base = set + (g * 8 - self.prefill_pass_split(count, tile)) // 8 * K.PREFILL_DIM_GROUP_BYTES
        return tile, base

    def prefill_pass_keep(self, count):
        return self.prefill_pass_split(count, 1)

    @mirrors('1aaf7413')
    def prefill_pass_read(self, order, total, first):
        tiles_rows = 8 * (1 + self.prefill_helpers())
        cap = min(max(tiles_rows, 32), self.F['prefill_pass_rows'])
        end = first
        while end < total and end < first + cap and order[end] >> 13 == order[first] >> 13:
            end += 1
        for i in range(self.prefill_pass_keep(end - first)):
            yield from self.prefill_read_input(order[first + i] >> 2 & 0x7FF, i)
        return end

    def prefill_pass_inputs(self, p):
        yield from self.noc_wait_outstanding_id(4)
        yield from self.mark(self.prefill_group_input())
        yield from self.prefill_inputs_to_groups(p.keep, False)

    @mirrors('058f6fe0')
    def prefill_pass_hidden(self, desc, p):
        hidden = p.hidden
        tile_first = hidden.first // 4
        gate_part = ((hidden.first + hidden.count - 1) // 4 + 1 - tile_first) * K.SWIGLU_TILE_BYTES
        gate_base = K.SWIGLU_GATE_L1_ADDR - tile_first * K.SWIGLU_TILE_BYTES
        for gate in range(2):
            array = gate_base + (0 if gate else K.SWIGLU_EXPERT_BYTES)
            output = [array + i // 2 * gate_part + i % 2 * 128 for i in range(p.keep)]
            yield from self.prefill_expert_matvec(WEIGHT, WEIGHT, self.prefill_group_input(), p.keep, output,
                                                  hidden.first, hidden.count, K.SWIGLU_TILE_BYTES, p.chained,
                                                  p.chain_last)
        row_bytes = K.MVMUL_GROUP_ROW_BYTES
        for i in range(0, p.keep, 2):
            group = p.group + i // 8 * K.PREFILL_DIM_GROUP_BYTES
            yield from self.rd(gate_base + i // 2 * gate_part, gate_part)
            yield from self.rd(gate_base + i // 2 * gate_part + K.SWIGLU_EXPERT_BYTES, gate_part)
            yield from self.wr(group + hidden.first * row_bytes, hidden.count * row_bytes)

    @mirrors('bea705f5')
    def prefill_pass_send(self, p):
        shard, shard_count = self.mesh_shard_index(), self.S
        chip_first = shard - shard % self.P
        chip_begin = tt_hidden_block_bound(chip_first, shard_count)
        chip_end = tt_hidden_block_bound(chip_first + self.P, shard_count)
        groups = (p.count + 7) // 8
        stage = self.prefill_chip_stage(p.group)
        me = self.noc_own_coord()
        stride = self.F['prefill_chip_stride']
        begin = chip_begin * K.MVMUL_GROUP_ROW_BYTES
        size_all = (chip_end - chip_begin) * K.MVMUL_GROUP_ROW_BYTES
        offset, size = [], []
        for g in range(groups):
            offset.append(p.hidden.first * K.MVMUL_GROUP_ROW_BYTES - begin)
            size.append(p.hidden.count * K.MVMUL_GROUP_ROW_BYTES)
            if stage != p.group and g * 8 < p.keep:
                yield from self.noc_write_from_l1_async(me, stage + g * stride + offset[g],
                                                        p.group + g * K.PREFILL_DIM_GROUP_BYTES + offset[g] + begin,
                                                        size[g])
        yield from self.noc_wait_outstanding_id0()
        gathered = groups if stage != p.group else (p.keep + 7) // 8
        yield from self.allgather_strided(stage, stride, gathered, offset, size)
        self.exchange_tag = 1 + p.expert
        yield from self.exchange_send(stage - begin, begin, size_all, stride, groups, K.PREFILL_PASS_STAGE_L1_ADDR,
                                      noc=1, since=stage)
        self.exchange_tag = 0
        for g in range(groups if stage != p.group else 0):
            column, base = self.prefill_pass_owner(p.count, p.group, g)
            yield from self.noc_write_from_l1_async(self.column_tile(me, column) if column else me, base + begin,
                                                    stage + g * stride, size_all, since=('use', stage))

    @mirrors('e7e9cf3a')
    def prefill_pass_down_rows(self, desc, p):
        shard = self.mesh_shard_index() % K.MAX_GLOBAL_SHARDS
        down_first = tt_residual_block_bound(shard, self.S)
        down_count = tt_residual_block_bound(shard + 1, self.S) - down_first
        yield from self.noc_wait_outstanding_id0()
        output = [self.prefill_down_slice(i, down_first) - down_first * 32 for i in range(p.keep)]
        yield from self.prefill_expert_matvec(WEIGHT, WEIGHT, p.group, p.keep, output, down_first, down_count, 128,
                                              p.chained, p.chain_last)
        for i in range(p.keep):
            down = self.prefill_stage(self.prefill_down_stage(p.row[i], p.rank[i]))
            yield from self.noc_write_from_l1_async(down[0], down[1], self.F['prefill_layout.down'] +
                                                    i * self.F['prefill_layout.down_bytes'],
                                                    self.F['prefill_layout.down_bytes'])

    # Helper tasks: one at a time a helper, each acknowledged with its sequence number.
    @mirrors('631f8b75')
    def prefill_helper_done(self, helper):
        return (self.p, K.L1_PREFILL_PARTNER_DONE_ADDR + helper * 4, self.helper_coord(helper))

    @mirrors('091daa58')
    def prefill_partner_words(self, helper=0):
        yield from self.l1_wait_equal(self.prefill_helper_done(helper), self.prefill_helper_sequence[helper])
        return K.L1_PREFILL_TASK_ADDR

    @mirrors('591b0240')
    def prefill_partner_send(self, last, value, addr=0, size=0, helper=0, words=None):
        task = K.L1_PREFILL_TASK_ADDR
        partner = self.helper_coord(helper)
        for done, length in chunks(size):
            yield from self.noc_write_from_l1_async(partner, addr + done, addr + done, length)
        yield from self.noc_write_from_l1(partner, task + 4, task + 4, last * 4, value=words)
        self.prefill_helper_sequence[helper] += 1
        sequence = self.prefill_helper_sequence[helper]
        yield from self.wr(task, 4)
        yield from self.noc_write_from_l1(partner, task, task, 4, post=sequence)
        return sequence

    @mirrors('7f23eb5a')
    def prefill_partner_wait(self, sequence, helper=0):
        yield from self.l1_wait_reached(self.prefill_helper_done(helper), sequence)

    @mirrors('7f78581b')
    def prefill_partner_attention_post(self, desc, tokens, first, end, first_count, sink_first, helper):
        task = yield from self.prefill_partner_words(helper)
        words = {'kind': 2, 'desc': desc, 'tokens': tokens, 'first': first, 'first_count': first_count,
                 'sink_first': sink_first, 'end': end}
        yield from self.wr(task + 4, 7 * 4)
        return (yield from self.prefill_partner_send(7, end, self.attention_faces(first * K.GPT_OSS_QUERY_GROUP),
                                                     (end - first) * K.ATTENTION_QUERY_FACE_BYTES, helper, words))

    @mirrors('39d2d740')
    def prefill_partner_combine_post(self, desc, tokens, first, end, first_count, head_first, heads, output,
                                     helper):
        task = yield from self.prefill_partner_words(helper)
        words = {'kind': 4, 'desc': desc, 'tokens': tokens, 'first': first, 'first_count': first_count,
                 'head_first': head_first, 'heads': heads, 'output': output, 'end': end}
        yield from self.wr(task + 4, 9 * 4)
        return (yield from self.prefill_partner_send(9, end, 0, 0, helper, words))

    @mirrors('5a7e8fa4')
    def prefill_partner_combine(self, task, worker):
        tokens, first, end, heads = task['tokens'], task['first'], task['end'], task['heads']
        row_bytes = heads * K.GPT_OSS_HEAD_SIZE * 2
        quarters = self.attention_cache(task['desc']).pieces
        run = self.F['attention_quarter_run']
        last_count = task['first_count'] + end - 1
        used = [q for q in range(quarters) if last_count > q * run]
        for quarter in used:
            save = self.attention_save_addr(first, quarter, tokens)
            for done, length in chunks((end - first) * K.ATTENTION_PARTIAL_BYTES):
                yield from self.noc_read_to_l1_async(worker, save + done, save + done, length)
        yield from self.noc_wait_outstanding_id0()
        yield from self.mark(K.ATTENTION_OUTPUT_SAVE_L1_ADDR)
        for quarter in used:
            yield from self.wr(self.attention_save_addr(first, quarter, tokens),
                               (end - first) * K.ATTENTION_PARTIAL_BYTES)
        for token in range(first, end):
            count = task['first_count'] + token
            parts = range(min((count + run - 1) // run, quarters))
            yield from self.attention_combine(token, tokens, heads, task['output'] + token * row_bytes, parts)
        yield from self.noc_write_from_l1_async(worker, task['output'] + first * row_bytes,
                                                task['output'] + first * row_bytes, (end - first) * row_bytes)

    @mirrors('ba8f7c91')
    def prefill_partner_attention(self, task, worker):
        desc, tokens, kept, end = task['desc'], task['tokens'], task['first'], task['end']
        quarter = self.mesh_shard_index() % (self.S // K.GPT_OSS_KV_HEADS)
        yield from self.attention_sinks_read(desc)
        yield from self.noc_wait_outstanding_id(1)
        if self.S <= K.GPT_OSS_KV_HEADS:
            row_bytes = K.GPT_OSS_QUERY_GROUP * K.GPT_OSS_HEAD_SIZE * 2
            output = K.PREFILL_ATTENTION_OUT_L1_ADDR + kept * row_bytes
            yield from self.attention_pass(self.attention_cache(desc), task['sink_first'], K.GPT_OSS_QUERY_GROUP,
                                           end - kept, task['first_count'] + kept, output, 0, kept * 8)
            yield from self.noc_write_from_l1_async(worker, output, output, (end - kept) * row_bytes)
            return
        yield from self.attention_pass(self.attention_cache(desc), task['sink_first'], K.GPT_OSS_QUERY_GROUP,
                                       end - kept, task['first_count'] + kept, 0, quarter, kept * 8, False, 0, tokens)
        save = self.attention_save_addr(kept, quarter, tokens)
        for done, length in chunks((end - kept) * K.ATTENTION_PARTIAL_BYTES):
            yield from self.noc_write_from_l1_async(worker, save + done, save + done, length)

    @mirrors('df492920')
    def prefill_partner_post(self, desc, kind, p, helper):
        first = self.prefill_pass_split(p.count, 1 + helper)
        end = self.prefill_pass_split(p.count, 2 + helper)
        if first == end:
            return 0
        task = yield from self.prefill_partner_words(helper)
        words = {'kind': kind, 'chained': p.chained, 'last': 2 + helper == self.prefill_pass_tiles(p.count),
                 'set': p.group != self.F['prefill_layout.down_input'], 'desc': desc, 'expert': p.expert,
                 'count': end - first, 'stage': self.prefill_chip_stage(p.group) + first // 8 *
                 self.F['prefill_chip_stride'], 'stage_space': self.stage_space,
                 'rows': [(p.row[i], p.rank[i]) for i in range(first, end)]}
        yield from self.wr(task + 4, (7 + end - first) * 4)
        return (yield from self.prefill_partner_send(7 + end - first, 0, 0, 0, helper, words))

    @mirrors('bd6ad1c5')
    def prefill_pass_down(self, desc, p):
        groups = (p.count + 7) // 8
        owners = [self.prefill_pass_owner(p.count, p.group, g) for g in range(groups)]
        tiles = ExchangeOwners([o[0] for o in owners], [o[1] for o in owners])
        yield from self.exchange_finish(p.group, K.PREFILL_DIM_GROUP_BYTES, groups, False,
                                        K.PREFILL_PASS_STAGE_L1_ADDR, tiles, noc=1)
        yield from self.noc_wait_outstanding_id0()
        for helper in range(self.prefill_helpers() if p.keep < p.count else 0):
            yield from self.prefill_partner_post(desc, 1, p, helper)
        yield from self.prefill_pass_down_rows(desc, p)

    @mirrors('cf6ba1ae')
    def prefill_partner_done(self, task, worker):
        yield from self.noc_wait_outstanding_id0()
        sequence = self.prefill_done
        done = K.L1_PREFILL_PARTNER_DONE_ADDR + (self.mesh_shard_index() // K.MAX_GLOBAL_SHARDS - 1) * 4
        yield from self.wr(done, 4)
        yield from self.noc_write_from_l1(worker, done, done, 4, post=sequence)

    @mirrors('d5b12c59')
    def prefill_partner_task(self, task):
        shard = self.mesh_shard_index() % K.MAX_GLOBAL_SHARDS
        worker = self.mesh.shard_of(self)
        words = yield from self.rd(task + 4, 4, 'ever')
        if words['kind'] in (2, 3, 4):
            if words['kind'] == 2:
                yield from self.prefill_partner_attention(words, worker)
            elif words['kind'] == 3:
                yield from self.prefill_partner_kv(words, worker)
            else:
                yield from self.prefill_partner_combine(words, worker)
            yield from self.prefill_partner_done(task, worker)
            yield from self.mark(K.ATTENTION_QUERY_FACE_L1_ADDR)
            return
        desc = words['desc']
        self.stage_space = words['stage_space']
        p = PrefillPass()
        p.expert = words['expert']
        p.count = p.keep = words['count']
        p.group = self.prefill_pass_set(words['set'])
        p.chained, p.chain_last = words['chained'], words['last']
        p.hidden = tt_expert_hidden_slice(p.expert, shard, self.S, self.P)
        p.row = [r for r, _ in words['rows']]
        p.rank = [k for _, k in words['rows']]
        groups = (p.count + 7) // 8
        if words['kind'] == 0:
            yield from self.mark(p.group)
            for i in range(p.count):
                yield from self.prefill_read_input(p.row[i], i)
            yield from self.prefill_pass_inputs(p)
            yield from self.prefill_pass_hidden(desc, p)
            offset = p.hidden.first * K.MVMUL_GROUP_ROW_BYTES
            stage = words['stage'] + offset - tt_hidden_block_bound(shard - shard % self.P, self.S) * \
                K.MVMUL_GROUP_ROW_BYTES
            for g in range(groups if self.S > self.P else 0):
                yield from self.noc_write_from_l1_async(worker, stage + g * self.F['prefill_chip_stride'],
                                                        p.group + g * K.PREFILL_DIM_GROUP_BYTES + offset,
                                                        p.hidden.count * K.MVMUL_GROUP_ROW_BYTES)
        else:
            if self.S == self.P:
                offset = [p.hidden.first * K.MVMUL_GROUP_ROW_BYTES] * groups
                size = [p.hidden.count * K.MVMUL_GROUP_ROW_BYTES] * groups
                yield from self.allgather_strided(p.group, K.PREFILL_DIM_GROUP_BYTES, groups, offset, size)
            yield from self.prefill_pass_down_rows(desc, p)
        yield from self.prefill_partner_done(task, worker)

    @mirrors('1f6371f9')
    def prefill_moe(self, desc, count):
        shard, shard_count, peers = self.mesh_shard_index(), self.S, self.P
        me = self.noc_own_coord()
        experts = self.mesh.experts
        residual_offset = self.residual_first(shard, shard_count) * 4
        stage = self.prefill_stage(0)
        layout_rows = self.F['prefill_layout.rows']
        input_bytes = self.F['prefill_input_bytes']
        parts = tt_router_shards(experts, peers)
        router_rows = experts // parts
        router_offset = self.mesh_peer_index() % parts * router_rows * 4
        routes = {}
        posted = False
        for base in range(0, count, layout_rows):
            rows = min(count - base, layout_rows)
            batch_end = base + rows
            yield from self.noc_wait_outstanding_id0()
            yield from self.prefill_residuals(base, rows, False)
            yield from self.prefill_norms(WEIGHT, rows, posted)
            for row in range(base, batch_end):
                yield from self.noc_write_from_l1_async(stage[0], stage[1] + row * input_bytes,
                                                        self.prefill_moe_input(row - base), input_bytes,
                                                        since=('use', self.prefill_moe_input(row - base)))
            yield from self.mark(self.prefill_group_input())
            yield from self.prefill_inputs_to_groups(rows)
            output = [self.F['prefill_layout.router'] + row * K.GPT_OSS_MAX_EXPERTS * 4 + router_offset
                      for row in range(rows)]
            posted = batch_end < count and (yield from self.prefill_norms_ahead(batch_end, count - batch_end))
            for row in range(rows):
                yield from self.mark(output[row] - router_offset)
            yield from self.prefill_rows_matvec(True, WEIGHT, WEIGHT, K.GPT_OSS_DIM, router_rows // K.MVMUL_TILE_DIM,
                                                rows, output)
            for row in range(rows):
                logits = output[row] - router_offset
                if parts > 1:
                    yield from self.allgather_range(logits, router_offset, router_rows * 4)
                yield from self.noc_write_from_l1(me, K.BF16_MVMUL_OUT_L1_ADDR, logits, experts * 4,
                                                  since=('use', logits))
                yield from self.rd(K.BF16_MVMUL_OUT_L1_ADDR, experts * 4)
                routes[base + row] = self.mesh.route(desc, self.first_position + base + row)

        order = sorted((e << 13 | row << 2 | rank) for row in range(count) for rank, e in enumerate(routes[row]))
        total = len(order)
        down_first = tt_residual_block_bound(shard, shard_count)
        down_count = tt_residual_block_bound(shard + 1, shard_count) - down_first
        passes = [PrefillPass(), PrefillPass()]
        yield from self.noc_wait_outstanding_id0()
        end = yield from self.prefill_pass_read(order, total, 0)
        n = 0
        first = 0
        while first < total:
            p = passes[n & 1]
            p.group = self.prefill_pass_set(n)
            p.expert = order[first] >> 13
            p.count = end - first
            p.keep = self.prefill_pass_keep(p.count)
            p.chained = self.prefill_pass_tiles(p.count) > 2
            p.chain_last = False
            p.hidden = tt_expert_hidden_slice(p.expert, shard, shard_count, peers)
            p.row = [order[first + i] >> 2 & 0x7FF for i in range(p.count)]
            p.rank = [order[first + i] & 3 for i in range(p.count)]
            yield from self.mark(p.group)
            yield from self.mark(self.prefill_chip_stage(p.group))
            yield from self.prefill_pass_inputs(p)
            upper = [0] * K.MAX_HELPERS
            for helper in range(self.prefill_helpers()):
                upper[helper] = yield from self.prefill_partner_post(desc, 0, p, helper)
            first = end
            if first < total:
                end = yield from self.prefill_pass_read(order, total, first)
            yield from self.prefill_pass_hidden(desc, p)
            if n:
                yield from self.prefill_pass_down(desc, passes[(n - 1) & 1])
            for helper in range(self.prefill_helpers()):
                yield from self.prefill_partner_wait(upper[helper], helper)
            yield from self.prefill_pass_send(p)
            n += 1
        yield from self.prefill_pass_down(desc, passes[(n - 1) & 1])
        for helper in range(self.prefill_helpers()):
            yield from self.prefill_partner_wait(self.prefill_helper_sequence[helper], helper)
        yield from self.allgather_barrier()

        down_rows = self.F['prefill_down_rows']
        down_bytes = self.F['prefill_layout.down_bytes']
        for row in range(count):
            chunk_row = row % down_rows
            rows = min(count - (row - chunk_row), down_rows)
            if not chunk_row:
                yield from self.noc_wait_outstanding_id0()
                yield from self.mvmul_read_strip(stage, self.prefill_down_stage(row, 0), rows * 4 * down_bytes,
                                                 self.F['prefill_layout.down'], 0)
                yield from self.prefill_residuals(row, rows, False)
            for selected in range(4):
                slice = self.prefill_down_slice(chunk_row * 4 + selected, down_first)
                block = down_first
                while block < down_first + down_count:
                    run_end = min((block // 4 + 1) * 4, down_first + down_count)
                    yield from self.noc_write_from_l1_async(me, K.MOE_DOWN4_L1_ADDR + selected *
                                                            K.MOE_DOWN4_EXPERT_BYTES + block // 4 *
                                                            K.SWIGLU_TILE_BYTES + (block & 3) * 32,
                                                            slice + (block - down_first) * 32, (run_end - block) * 32)
                    block = run_end
            yield from self.noc_wait_outstanding_id0()
            yield from self.moe_reduce_blocks(down_first, down_count,
                                              self.prefill_residual_slot(chunk_row) - residual_offset, False)
            if chunk_row + 1 == rows:
                yield from self.prefill_residuals(row - chunk_row, rows, True)

    @mirrors('29672add')
    def prefill(self, first_position, count, layer_count, flags):
        batch = self.F['prefill_layout.rows']
        self.first_position = first_position
        owned = K.MOE_RESIDUAL_L1_ADDR + self.residual_first(self.mesh_shard_index(), self.S) * 4
        for t in range(count):
            slot = self.prefill_residual_stage(t)
            yield from self.rd(K.PREFILL_TOKENS_L1_ADDR + t * 4, 4, 'ever')
            yield from self.load_token_embedding(t)
            yield from self.noc_write_from_l1(slot[0], slot[1], owned, self.prefill_slot_bytes())
        if self.S > self.P:
            yield from self.allgather_barrier()
        for i in range(layer_count):
            state = 0
            for first in range(0, count, batch):
                rows = min(count - first, batch)
                state = yield from self.prefill_attention(i, i, first_position, first, rows, count - first - rows,
                                                          state)
            yield from self.prefill_moe(i, count)
        if flags & K.TOKEN_FLAG_LOGITS:
            slot = self.prefill_residual_stage(count - 1)
            yield from self.noc_wait_outstanding_id0()
            yield from self.mark(K.MOE_RESIDUAL_L1_ADDR)
            yield from self.noc_read_to_l1(slot[0], slot[1], owned, self.prefill_slot_bytes())
            yield from self.final_logits_shard()

    @mirrors('1c15f621')
    def brisc_main(self):
        yield from self.hw_init()
        if self.mesh_shard_index() >= K.MAX_GLOBAL_SHARDS:
            yield from self.attention_helper()
        yield from self.allgather_barrier()
        go = (self.p, K.L1_GO_ADDR, self.mesh.host)
        for k in range(len(self.mesh.commands)):
            yield ('wait', go, k + 1, False)
            command = yield from self.rd(K.L1_COMMAND_ADDR, 4, 'ever')
            yield from self.rd(K.L1_TOKEN_FLAGS_ADDR, 12, 'ever')
            kind, position, count, flags = command
            if kind == 'token':
                yield from self.token(position, position, self.mesh.layers, flags)
            else:
                yield from self.rd(K.L1_PREFILL_COUNT_ADDR, 4, 'ever')
                yield from self.prefill(position, count, self.mesh.layers, flags)
            yield from self.wr(K.L1_GO_ADDR, 4)
            yield ('wait', go, k + 1, True)  # the clear: the host's next GO must come after it
            yield from self.allgather_barrier()
            yield from self.exchange_across_chips(0, 0, 0, 0, 1)
            if self.mesh_shard_index() == 0:
                yield ('post', (self.p, K.L1_SENTINEL_ADDR, self.p), None)

    def run(self):
        yield from self.brisc_main()


PREFILL_POSTED, PREFILL_READY = 1, 2  # prefill_attention's state (brisc.cpp's prefill_posted, prefill_ready)
FULL_MASK = 0xFFFFFFFF
RING_MASK = K.GPT_OSS_SLIDING_WINDOW - 1
LOGITS = ('host', 'logits')


class Host:
    """issue_brisc_command and its callers: each command's words to every shard, a read back through each tile's
    window, GO to every shard (last first), then the sentinel."""

    def __init__(self, mesh, p):
        self.mesh = mesh
        self.p = p

    def run(self):
        yield from self.host_command()

    def host_command(self):
        mesh = self.mesh
        for space, size in mesh.initial:
            yield ('write', space, 0, size)
        for k, command in enumerate(mesh.commands):
            kind, _, count, flags = command
            for shard in range(mesh.shards):
                l1 = ('l1', shard)
                if kind == 'prefill':
                    yield ('noc_write', l1, K.PREFILL_TOKENS_L1_ADDR, count * 4, None, 0, None, None)
                    yield ('noc_write', l1, K.L1_PREFILL_COUNT_ADDR, 4, None, 0, count, None)
                yield ('noc_write', l1, K.L1_TOKEN_FLAGS_ADDR, 12, None, 0, None, None)
                yield ('noc_write', l1, K.L1_COMMAND_ADDR, 4, None, 0, command, None)
            for shard in range(mesh.shards):
                yield ('noc_read', ('l1', shard), K.L1_GO_ADDR, 4, None, 0, None)
            for shard in reversed(range(mesh.shards)):
                yield ('post', (shard, K.L1_GO_ADDR, self.p), None)
            yield ('wait', (0, K.L1_SENTINEL_ADDR, 0), k + 1, False)
            if flags & K.TOKEN_FLAG_LOGITS:
                yield ('read', LOGITS, 0, K.GPT_OSS_VOCAB * 4, 'ever')


class Mesh:
    """A firmware image's mapping, as the host sets it up (tt_backend.cpp write_mesh_config_to_l1 and the layer
    descriptors), and the commands the host issues."""

    def __init__(self, F, helpers=0, commands=(), layers=2, helper_runs=1, routing='spread', context=1024):
        self.F = F
        self.shards = F['MESH_SHARD_COUNT']
        self.peers = F['MESH_PEER_COUNT']
        self.experts = F['MODEL_EXPERT_COUNT']
        self.chips = self.shards // self.peers
        self.helpers = helpers
        self.commands = list(commands)
        self.layers = layers
        self.helper_runs = helper_runs
        self.routing = routing
        self.context = context
        self.host = self.shards * (1 + self.helpers)
        self.initial = []
        self.names = [f'shard {p}' for p in range(self.shards)]
        self.names += [f'helper {h} of shard {s}' for h in range(self.helpers) for s in range(self.shards)]
        self.names.append('host')

    def helper(self, shard, h):
        return self.shards + h * self.shards + shard

    def shard_of(self, tile):
        return tile.shard

    def chip(self, space):
        if space[0] == 'l1':
            p = space[1]
            return 'host' if p == self.host else p % self.shards // self.peers
        if space[0] in ('kv', 'stage'):
            return space[-1] // self.peers
        return 'host'

    def couriers(self, tile):
        local, chips = tile.peer, self.chips
        send = (tile.chip + local + 1) % chips * self.peers + local
        source = (tile.chip - local - 1) % chips * self.peers + local
        return send, source

    def chain(self, tile, word):
        # The chain runs shard, helper 0, helper 1, ...: TT_L1_CHAIN_UP_ADDR is the tile before, DOWN the one after.
        h = -1 if tile.helper is None else tile.helper
        if word == K.L1_CHAIN_UP_ADDR:
            return None if h < 0 else self.helper(tile.shard, h - 1) if h else tile.shard
        return self.helper(tile.shard, h + 1) if h + 1 < self.helpers else None

    def kv(self, layer, shard):
        sliding = layer % 2 == 0
        per_head = self.shards // K.GPT_OSS_KV_HEADS
        pieces = 1 if sliding else per_head
        tokens = min(self.context, K.GPT_OSS_SLIDING_WINDOW) if sliding else self.context
        blocks = (tokens + 15) // 16
        piece_blocks = -(-blocks // (pieces * K.KV_SPREAD_BLOCKS)) * K.KV_SPREAD_BLOCKS
        owner = shard // per_head * per_head
        first = shard // pieces * pieces
        spaces = [(('kv', layer, owner if pieces == 1 else first + i), 0) for i in range(pieces)]
        return KvCache(spaces, piece_blocks * K.ATTENTION_KEY_BLOCK_BYTES, pieces)

    def route(self, layer, position):
        if self.routing == 'hot':
            return [3, 0, 2, 1]
        experts, chosen, x = self.experts, [], (layer * 7919 + position * 104729) % 2 ** 31
        while len(chosen) < 4:
            x = (x * 1103515245 + 12345) % 2 ** 31
            if x % experts not in chosen:
                chosen.append(x % experts)
        return chosen


def load_images(out):
    """Every image rules.py builds: its values by name, and any that differ from this tool's."""
    source = (ROOT / 'src/brisc.cpp').read_text()
    rules = (ROOT / 'rules.py').read_text()
    images, errors = {}, []
    for name, shards, experts in ast.literal_eval(re.search(r'brisc_images = (\[.*?\])', rules)[1]):
        elf = out / f'brisc_{name}.elf'
        if not elf.exists():
            raise SystemExit(f'{elf}: missing; build the firmware first (python3 make.py :build)')
        values, mismatches = firmware_values(elf, source, shards, experts)
        images[name] = values
        errors += mismatches
    return images, errors


def check(F, helpers=0, commands=(), tile=Tile, routing='spread', layers=2):
    mesh = Mesh(F, helpers, commands, layers=layers, routing=routing)
    tiles = [tile(mesh, p) for p in range(mesh.host)]
    engine = Engine(mesh.names, mesh.chip,
                    spare={K.PCIE_READY_ADDR: 1, K.L1_CHAIN_CONSUMED_ADDR: 3},
                    daemons=range(mesh.shards, mesh.host))
    engine.run([t.run() for t in tiles] + [Host(mesh, mesh.host).run()], mesh.host)
    return engine.result


# Races, by buffer and a function on each side: name -> (buffer, function, function, why).
# The firmware accepts these.
ACCEPTED = {}
# Findings not yet fixed in the firmware: reported, not failed, until the fix lands (then the entry must go: an entry
# no scenario hits fails the run).
KNOWN = {}

# The workloads each mapping is checked on: decode after a prefill, a prefill across the sliding window's wrap with
# every row routed to the same experts (long expert passes: strip chains, helpers' rows), and decode far enough in
# that the attention helpers take part (TT_L1_HELPER_RUNS_ADDR 1).
WORKLOADS = {
    'prefill then decode': (('prefill', 0, 20, 1), ('token', 20, 1, 1), ('token', 21, 1, 0)),
    'prefill across the wrap, one hot set of experts': (('prefill', 120, 24, 0),),
    'decode with helpers': (('token', 520, 1, 1),),
}
# Helper tiles a shard (TTLAB_HELPERS: 1 to 11, 7 by default).
HELPERS = (1, 2, 3, 7, 11)


def scenarios(images, quick=False):
    for name, values in images.items():
        for workload, commands in WORKLOADS.items():
            for helpers in (1, 7) if quick else HELPERS:
                routing = 'hot' if 'hot' in workload else 'spread'
                yield f'{name}, {helpers} helpers, {workload}', values, helpers, commands, routing


def report(label, result):
    print(f'{label}: {result.stats["posts"]} posts, {result.stats["NoC writes"]} NoC writes; ' +
          ('FAIL' if result.errors else 'ok'))
    for message in result.errors[:20]:
        print('  ' + message)
    if len(result.errors) > 20:
        print(f'  ... {len(result.errors) - 20} more')
    for (region, at), n in sorted(result.unread.items()):
        print(f'  unread: {n} cells of {region} from {at}')
    for name, n in sorted(result.accepted.items()):
        print(f'  accepted race ({name}): {ACCEPTED[name][3]} ({n} cells)')
    for name, n in sorted(result.known.items()):
        print(f'  KNOWN RACE, a finding to fix ({name}): {KNOWN[name][3]} ({n} cells)')


def rewrite(gen, edit):
    """Replays gen with each operation replaced by the list edit returns, which may include it."""
    value = None
    while True:
        try:
            op = gen.send(value)
        except StopIteration as stop:
            return stop.value
        value = None
        for new in edit(op):
            result = yield new
            if new is op:
                value = result


def mutant(method, edit, who=lambda tile: tile.p == 1):
    """Tile with `method` of the tiles `who` picks replayed through edit(tile, op)."""
    original = getattr(Tile, method)

    def patched(self, *args, **kwargs):
        gen = original(self, *args, **kwargs)
        if not who(self):
            return (yield from gen)
        return (yield from rewrite(gen, lambda op: edit(self, op)))

    return type('Mutant', (Tile,), {method: patched})


SKIP_WHERE.add('patched')


class Tests(unittest.TestCase):
    images = None

    @classmethod
    def setUpClass(cls):
        cls.images, cls.value_errors = load_images(Tests.out)

    def run_check(self, tile=Tile, image='20b_4chips', helpers=3, commands=WORKLOADS['prefill then decode'][:2],
                  routing='spread'):
        return check(self.images[image], helpers, commands, tile, routing)

    def assertFails(self, result, pattern):
        self.assertTrue(any(re.search(pattern, e) for e in result.errors), result.errors[:8])

    def test_firmware(self):
        self.assertEqual(self.value_errors, [])
        source = (ROOT / 'src/brisc.cpp').read_text()
        self.assertEqual(correspondence(source, Path(__file__).read_text()), [])

    def test_task_words(self):
        # The model's prefill task words are brisc.cpp's prefill_word names (besides the kind's flags and stage_space,
        # which stands for the stage's coordinate and source words).
        source = (ROOT / 'src/brisc.cpp').read_text()
        words = {space: set(re.findall(r'(\w+) = ', names))
                 for space, names in re.findall(r'namespace (\w+) \{[^\n]*\nconstexpr uint32_t ([^;]*);', source)}
        tile = next(n for n in ast.parse(Path(__file__).read_text()).body if getattr(n, 'name', '') == 'Tile')
        for method, space, flags in (('prefill_partner_attention_post', 'attention', set()),
                                     ('prefill_partner_kv_post', 'kv', set()),
                                     ('prefill_partner_post', 'pass', {'chained', 'last', 'set', 'stage_space'})):
            node = next(n for n in tile.body if getattr(n, 'name', '') == method)
            keys = {k.value for k in next(d for d in ast.walk(node) if isinstance(d, ast.Dict)).keys}
            self.assertLessEqual(keys - flags, words['prefill_word'] | words[space], method)

    def test_workloads(self):
        known = Counter()
        for label, values, helpers, commands, routing in scenarios(self.images, quick=True):
            with self.subTest(label):
                result = check(values, helpers, commands, routing=routing)
                self.assertEqual(result.errors, [])
                known.update(result.known)
        self.assertEqual(sorted(known), sorted(KNOWN), 'a KNOWN race no scenario hits: remove it')

    # Seeded protocol mutations: each must fail.
    def test_correspondence_mutants(self):
        source = (ROOT / 'src/brisc.cpp').read_text()
        model = Path(__file__).read_text()
        cases = [
            # A barrier the model lacks.
            (source.replace('    exchange_send(stage - begin, begin, bytes', '    allgather_barrier();\n'
                            '    exchange_send(stage - begin, begin, bytes'), r'prefill_pass_send: calls differ'),
            # A wait the firmware dropped.
            (source.replace('    noc_wait_outstanding_id0(); // this chip\'s columns are at their owners\n', ''),
             r'prefill_pass_down: calls differ .*noc_wait_outstanding_id0 0 vs 1'),
            # An exact wait made a count reached, and back: the model's wait kind is the firmware's.
            (source.replace('l1_wait_equal(prefill_helper_done', 'l1_wait_reached(prefill_helper_done'),
             r'prefill_partner_words: calls differ .*l1_wait_equal 0 vs 1'),
            (source.replace('l1_wait_reached(prefill_helper_done', 'l1_wait_equal(prefill_helper_done'),
             r'prefill_partner_wait: calls differ .*l1_wait_equal 1 vs 0'),
            # A new protocol function.
            (source.replace('static void prefill_pass_send(const PrefillPass &pass) {',
                            'static void extra(uint32_t c) {\n    noc_write_from_l1_async(c, 0u, 0u, 4u);\n}\n\n'
                            'static void prefill_pass_send(const PrefillPass &pass) {'), r'extra: .*not modeled'),
            # An argument: a norm's input copied from somewhere else.
            (source.replace('prefill_norm_input(row) + owned, prefill_residual_slot(row),',
                            'prefill_norm_input(row) + owned, prefill_norm_own(row),'),
             r'prefill_norm_group: its protocol calls changed'),
            # A control word.
            (source.replace('    noc_wait_outstanding_id0(); // the previous pass\'s slices are out of the down area',
                            '    PHYS_WR32(TT_L1_GO_ADDR, 0u);'), r'prefill_pass_down_rows: control words differ'),
            (source.replace('static void noc_trigger(', '#define NOC_CMD_BRCST_PACKET 1\nstatic void noc_trigger('),
             r'multicasts'),
        ]
        for text, pattern in cases:
            with self.subTest(pattern):
                self.assertNotEqual(text, source)
                errors = correspondence(text, model)
                self.assertTrue(any(re.search(pattern, e) for e in errors), errors[:5])

    def test_value_mismatch(self):
        source = (ROOT / 'src/brisc.cpp').read_text()
        tampered = source.replace('    tt_residual_blocks_max(MESH_SHARD_COUNT),\n',
                                  '    tt_residual_blocks_max(MESH_SHARD_COUNT) + 1u,\n')
        _, errors = firmware_values(Tests.out / 'brisc_20b_4chips.elf', tampered, 32, 32)
        self.assertTrue(any('tt_residual_blocks_max' in e for e in errors), errors)

    def test_gather_without_completion(self):
        # The arrivals overtake the data.
        tile = mutant('allgather_group_range', lambda t, op: [] if op[0] == 'noc_wait' else [op])
        self.assertFails(self.run_check(tile), r'race on .*allgather_group_send')

    def test_skipped_barrier(self):
        tile = mutant('allgather_barrier', lambda t, op: [], who=lambda t: t.p == 5)
        self.assertFails(self.run_check(tile), r'deadlock')

    def test_missing_send(self):
        # One shard's slice of the gathered norm output never reaches peer 3: a stale read there (one chip).
        tile = mutant('allgather_group_send', lambda t, op: [] if op[0] == 'noc_write' and op[1] == ('l1', 3)
                      else [op], who=lambda t: t.p == 2)
        self.assertFails(self.run_check(tile, image='20b_1chip', helpers=0), r'shard 3 .*not all written')

    def test_exchange_without_credit(self):
        tile = mutant('exchange_send', lambda t, op: [] if op[0] == 'wait' else [op], who=lambda t: True)
        self.assertFails(self.run_check(tile), r'race on PCIE_STAGE')

    def test_exchange_without_fence(self):
        # The sequence number can overtake the payload over PCIe without the read back.
        tile = mutant('exchange_finish', lambda t, op: [] if op[0] == 'noc_read' else [op], who=lambda t: True)
        self.assertFails(self.run_check(tile), r'race on PCIE_STAGE|never complete')

    def test_two_exchanges_in_flight(self):
        def edit(t, op):
            return [op, op] if op[0] == 'wait' and op[1][1] == K.PCIE_READY_ADDR else [op]

        original = Tile.exchange_send

        def twice(self, *args, **kwargs):
            yield from original(self, *args, **kwargs)
            if args[2]:
                self.sequence -= 1
                yield from original(self, *args, **kwargs)

        tile = type('Mutant', (Tile,), {'exchange_send': twice})
        self.assertFails(self.run_check(tile), r'another in flight')

    def test_chain_without_consumed_wait(self):
        tile = mutant('mvmul_groups_dram', lambda t, op: [] if op[0] == 'wait' and op[1][1] ==
                      K.L1_CHAIN_CONSUMED_ADDR else [op], who=lambda t: True)
        result = self.run_check(tile, helpers=7, commands=WORKLOADS['prefill across the wrap, one hot set of experts'],
                                routing='hot')
        self.assertFails(result, r'race on BFP8_STAGE')

    def test_chain_signal_before_ack(self):
        tile = mutant('strip_chain_signal', lambda t, op: [] if op[0] == 'noc_wait' else [op], who=lambda t: True)
        result = self.run_check(tile, helpers=7, commands=WORKLOADS['prefill across the wrap, one hot set of experts'],
                                routing='hot')
        self.assertFails(result, r'race on BFP8_STAGE')

    def test_task_before_helper_done(self):
        tile = mutant('prefill_partner_words', lambda t, op: [] if op[0] == 'wait' else [op], who=lambda t: True)
        result = self.run_check(tile, helpers=7, commands=WORKLOADS['prefill across the wrap, one hot set of experts'],
                                routing='hot')
        self.assertFails(result, r'helper .* waits for L1_PREFILL_TASK.* the next post can come first')

    def test_decode_helper_not_awaited(self):
        tile = mutant('attention_tokens', lambda t, op: [] if op[0] == 'wait' and op[1][1] == K.L1_HELPER_DONE_ADDR
                      else [op], who=lambda t: True)
        self.assertFails(self.run_check(tile, commands=WORKLOADS['decode with helpers']), r'race on')

    def test_late_go_clear(self):
        # GO cleared when the next command's wait starts instead of before the barrier.
        held = []

        def edit(t, op):
            if op == ('write', ('l1', t.p), K.L1_GO_ADDR, 4) or op[0] == 'wait' and op[1][1] == K.L1_GO_ADDR and op[3]:
                held.append(op)
                return []
            if op[0] == 'wait' and op[1][1] == K.L1_GO_ADDR and held:
                late = held[:]
                held.clear()
                return late + [op]
            return [op]

        tile = mutant('brisc_main', edit, who=lambda t: t.p < t.S)
        self.assertFails(self.run_check(tile), r'waits for L1_GO.* the next post can come first')

    def test_partner_done_before_ack(self):
        # A helper reports a task done before its writes to its shard are acknowledged.
        tile = mutant('prefill_partner_done', lambda t, op: [] if op == ('noc_wait', 0) else [op], who=lambda t: True)
        result = self.run_check(tile, helpers=7, commands=WORKLOADS['prefill across the wrap, one hot set of experts'],
                                routing='hot')
        self.assertFails(result, r'race on .*(prefill_partner_task|prefill_partner_attention)')

    def test_exchange_missing_fan_out(self):
        # Courier 0 of chip 0 doesn't pass the other chips' pieces on to peer 2: stale bytes there.
        tile = mutant('exchange_finish', lambda t, op: [] if op[0] == 'noc_write' and op[1] == ('l1', 2) else [op],
                      who=lambda t: t.p == 0)
        self.assertFails(self.run_check(tile), r'shard 2 .*not all written for this use')

    def test_cache_row_unawaited(self):
        # The cache row write isn't complete before the group barrier: a peer's pass reads it in flight.
        def edit(t, op):
            return [] if op == ('noc_wait', 0) else [op]

        tile = mutant('attention_inputs', edit, who=lambda t: True)
        self.assertFails(self.run_check(tile, commands=WORKLOADS['decode with helpers']), r'race on kv')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--quick', action='store_true', help='1 and 7 helpers only')
    parser.add_argument('--out', type=Path, default=ROOT / '_out', help='where the firmware ELFs are')
    args = parser.parse_args()
    Tests.out = args.out
    if args.self_test:
        tests = unittest.defaultTestLoader.loadTestsFromTestCase(Tests)
        output = io.StringIO()
        passed = unittest.TextTestRunner(output).run(tests).wasSuccessful()
        sys.stderr.write('' if passed else output.getvalue())
        return not passed
    failed = False
    images, errors = load_images(args.out)
    errors += correspondence((ROOT / 'src/brisc.cpp').read_text(), Path(__file__).read_text())
    for message in errors:
        print(message)
    failed |= bool(errors)
    known = Counter()
    for label, values, helpers, commands, routing in scenarios(images, args.quick):
        result = check(values, helpers, commands, routing=routing)
        report(label, result)
        failed |= bool(result.errors)
        known.update(result.known)
    for name in sorted(set(KNOWN) - set(known)):
        print(f'KNOWN race {name} no longer occurs: remove it')
        failed = True
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())

# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The firmware's Rust subset compiled to Python generators, one per function, for the replay (fwcheck.py).

A compiled function takes the tile T first and yields the operations the engine orders (L1 reads and writes, NoC
commands, waits); everything else (arithmetic, records, control) runs as Python. The trusted layer (hw.rs, tensix.rs,
isa.rs and the generated sfpu module) is not compiled: PRIMITIVES says what each of its functions is. A construct outside
the subset is a Refusal at its file:line (docs/tools.md lists the subset).
"""

import re

import rs_parse
from rs_parse import Node

M = {8: 0xFF, 16: 0xFFFF, 32: 0xFFFFFFFF, 64: 0xFFFFFFFFFFFFFFFF}
INT = {'u8': (8, False), 'u16': (16, False), 'u32': (32, False), 'u64': (64, False), 'usize': (32, False),
       'i8': (8, True), 'i16': (16, True), 'i32': (32, True), 'i64': (64, True), 'isize': (32, True)}
FLOAT = {'f32', 'f64', 'float'}


from rs_parse import Refusal  # noqa: E402,F401


# ---------------------------------------------------------------------------------------------------------------
# Runtime values (used by the generated code through the names below).

class Unk:
    """A value the replay doesn't model (data the Tensix or a NoC transfer of data produced). Arithmetic keeps it
    unknown; branching on it is refused, so control never silently depends on modeled-away data."""
    __slots__ = ()

    def __repr__(self):
        return 'UNK'

    def __bool__(self):
        raise DataControl()

    def __index__(self):
        raise DataControl()

    def _op(self, *_):
        return self

    __add__ = __radd__ = __sub__ = __rsub__ = __mul__ = __rmul__ = __floordiv__ = __rfloordiv__ = _op
    __truediv__ = __rtruediv__ = __mod__ = __rmod__ = __and__ = __rand__ = __or__ = __ror__ = _op
    __xor__ = __rxor__ = __lshift__ = __rlshift__ = __rshift__ = __rrshift__ = __neg__ = __invert__ = _op
    __lt__ = __le__ = __gt__ = __ge__ = _op

    def __eq__(self, other):
        return self

    def __ne__(self, other):
        return self

    def __hash__(self):
        return 0


class DataControl(Exception):
    pass


UNK = Unk()


class Struct:
    """A struct value; fields are attributes (subclassed per struct with __slots__)."""
    __slots__ = ()

    def copy(self):
        new = object.__new__(type(self))
        for name in self.__slots__:
            setattr(new, name, cp(getattr(self, name)))
        return new

    def __eq__(self, other):
        return type(self) is type(other) and all(getattr(self, n) == getattr(other, n) for n in self.__slots__)

    def __repr__(self):
        return f'{type(self).__name__}({", ".join(f"{n}={getattr(self, n)!r}" for n in self.__slots__)})'


class EnumVal:
    __slots__ = ('ty', 'name', 'd', 'fields')

    def __init__(self, ty, name, d, fields=None):
        self.ty, self.name, self.d, self.fields = ty, name, d, fields

    def __eq__(self, other):
        return isinstance(other, EnumVal) and other.ty == self.ty and other.name == self.name and \
            other.fields == self.fields

    def __hash__(self):
        return hash((self.ty, self.name))

    def __repr__(self):
        return f'{self.ty}::{self.name}'

    def copy(self):
        return self if self.fields is None else EnumVal(self.ty, self.name, self.d, dict(self.fields))


class Opt:
    """Some(value); None is NONE."""
    __slots__ = ('v',)

    def __init__(self, v):
        self.v = v

    def __eq__(self, other):
        return isinstance(other, Opt) and other.v == self.v

    def copy(self):
        return Opt(cp(self.v))


class NoneT:
    __slots__ = ()

    def __repr__(self):
        return 'None'

    def copy(self):
        return self


NONE = NoneT()


class PlaceRef:
    """&mut to a scalar element or local."""
    __slots__ = ('c', 'k')

    def __init__(self, c, k):
        self.c, self.k = c, k

    def get(self):
        return self.c[self.k]

    def set(self, v):
        self.c[self.k] = v


class Cell:
    """A mutable local whose &mut is taken (a one-element box)."""
    __slots__ = ('v',)

    def __init__(self, v):
        self.v = v

    def __getitem__(self, k):
        return self.v

    def __setitem__(self, k, v):
        self.v = v


class LRef:
    """A reference to a record in L1 (hw::at): its address and the record's layout."""
    __slots__ = ('addr', 'lay')

    def __init__(self, addr, lay):
        self.addr, self.lay = addr, lay

    def __repr__(self):
        return f'LRef({self.addr:#x}, {self.lay})'


class Slice:
    """A view of part of a list (`&a[i..]`, `from_mut`)."""
    __slots__ = ('a', 'lo', 'hi')

    def __init__(self, a, lo, hi):
        if isinstance(a, Slice):
            a, lo, hi = a.a, a.lo + lo, a.lo + hi
        self.a, self.lo, self.hi = a, lo, hi

    def __len__(self):
        return self.hi - self.lo

    def __getitem__(self, i):
        if not 0 <= i < self.hi - self.lo:
            raise IndexError(i)
        return self.a[self.lo + i]

    def __setitem__(self, i, v):
        if not 0 <= i < self.hi - self.lo:
            raise IndexError(i)
        self.a[self.lo + i] = v

    def __iter__(self):
        return iter(self.a[self.lo:self.hi])


def cp(v):
    """A value copied, as Rust copies or moves it into a new place."""
    t = type(v)
    if t is int or t is bool or t is float or v is None or t is Unk:
        return v
    if t is list:
        return [cp(x) for x in v]
    if t is tuple:
        return tuple(cp(x) for x in v)
    if hasattr(v, 'copy'):
        return v.copy()
    return v


# ---------------------------------------------------------------------------------------------------------------
# The crate: modules, items, name resolution.

class Module:
    def __init__(self, crate, name, fq, path, parent):
        self.crate, self.name, self.fq, self.path, self.parent = crate, name, fq, path, parent
        self.items = {}  # the value namespace: name -> Item (fn, const, static; a tuple struct's constructor)
        self.types = {}  # the type namespace: name -> Module or Item (struct, enum, trait)
        self.uses = {}  # name -> segments
        self.globs = []  # segments
        self.impls = []


class Item:
    """A named item and where it lives."""
    __slots__ = ('kind', 'node', 'module', 'fq', 'owner', 'cache')

    def __init__(self, kind, node, module, fq, owner=None):
        self.kind, self.node, self.module, self.fq, self.owner = kind, node, module, fq, owner
        self.cache = {}


class Crate:
    def __init__(self, src_dir, gen_dir, features, read):
        """read(path) -> text: every source file comes through it (paths are the crate's own)."""
        self.src_dir, self.gen_dir, self.features, self.read = src_dir, gen_dir, set(features), read
        self.types = {}  # fq name -> Item (struct or enum)
        self.fns = {}  # fq -> Item
        self.tensix_trait_fns = []  # tensix.rs's trait impls' functions (Writer's waits, Drop): checked, not compiled
        self.root = self.load_module(None, 'crate', 'crate', src_dir + '/lib.rs')
        for m in list(self.modules()):
            for impl in m.impls:
                self.add_impl(m, impl)

    def modules(self, m=None):
        m = m or self.root
        yield m
        for it in m.types.values():
            if isinstance(it, Module):
                yield from self.modules(it)

    def file_path(self, parent_path, name, attrs):
        for text, _, _ in attrs:
            mm = re.match(r'path = "(.*)"', text)
            if mm:
                rel = mm[1]
                if 'fw/gen/' in rel:  # _out/fw/gen/ (make.py's rustc rules)
                    return self.gen_dir + '/' + rel.split('fw/gen/')[1]
                return parent_path.rsplit('/', 1)[0] + '/' + rel
        return self.src_dir + '/' + name + '.rs'

    def load_module(self, parent, name, fq, path, items=None):
        m = Module(self, name, fq, path, parent)
        if items is None:
            tree = rs_parse.parse(self.read(path), path.rsplit('/', 1)[-1])
            items = tree.items
        for item in items:
            self.add_item(m, item, path)
        return m

    def add_item(self, m, item, path):
        k = item.kind
        if k == 'mod':
            if not self.cfg_ok(item.attrs):
                return
            if item.items is None:
                sub = self.load_module(m, item.name, f'{m.fq}::{item.name}', self.file_path(path, item.name, item.attrs))
            else:
                sub = self.load_module(m, item.name, f'{m.fq}::{item.name}', path, item.items)
            m.types[item.name] = sub
        elif k == 'use':
            self.add_use(m, item.tree, [])
        elif k in ('fn', 'const', 'static', 'struct', 'enum', 'macro_rules', 'trait'):
            if k in ('trait', 'macro_rules') and item.path not in TRUSTED_FILES:
                raise Refusal(f'{item.at()}: {k} items are outside the subset (the trusted layer only)')
            if not self.cfg_ok(item.attrs):
                return
            name = item.name
            if k == 'const' and name == '_':
                m.items.setdefault('_', [])
                m.items['_'].append(Item('assert', item, m, f'{m.fq}::_'))
                return
            it = Item(k, item, m, f'{m.fq}::{name}')
            if k in ('struct', 'enum', 'trait'):
                m.types[name] = it
                if k == 'struct' and item.tuple:
                    m.items[name] = it
            else:
                m.items[name] = it
            if k in ('struct', 'enum'):
                self.types[it.fq] = it
                it.cache['impl'] = {}
            if k == 'fn':
                self.fns[it.fq] = it
        elif k == 'impl':
            m.impls.append(item)
        elif k in ('global_asm', 'extern_block'):
            pass  # boot code outside the replay (rs_parse.global_asm_item)
        elif k == 'type_alias':
            m.types[item.name] = Item('type_alias', item, m, f'{m.fq}::{item.name}')
        else:
            raise Refusal(f'{item.at()}: {k} items are outside the subset')

    def cfg_ok(self, attrs):
        for text, _, _ in attrs:
            mm = re.match(r'cfg \( feature = "(\w+)" \)', text)
            if mm and mm[1] not in self.features:
                return False
            mm = re.match(r'cfg \( not \( feature = "(\w+)" \) \)', text)
            if mm and mm[1] in self.features:
                return False
        return True

    def add_use(self, m, tree, prefix):
        if tree[0] == 'group':
            for sub in tree[2]:
                self.add_use(m, sub, prefix + tree[1])
        elif tree[0] == 'glob':
            m.globs.append(prefix + tree[1])
        else:
            segs = prefix + tree[1]
            alias = tree[2] or segs[-1]
            if segs[-1] == 'self':
                segs = segs[:-1]
                alias = tree[2] or segs[-1]
            m.uses[alias] = segs

    def add_impl(self, m, impl):
        ty = impl.ty
        if impl.trait is not None:
            trait = '::'.join(impl.trait[1])
            if impl.path not in TRUSTED_FILES and m.fq not in PRIMITIVE_MODULES:
                raise Refusal(f'{impl.at()}: trait impls are outside the subset (impl {trait})')
            if impl.path.rsplit('/', 1)[-1] == 'tensix.rs':
                self.tensix_trait_fns += [Item('fn', item, m, f'{m.fq}::{"::".join(impl.ty[1])}::{item.name}')
                                          for item in impl.items if item.kind == 'fn']
            return  # hw's At on slices and Instruction on u32, ops' Instruction on its structs: primitives
        if ty[0] != 'path':
            raise Refusal(f'{impl.at()}: an impl for a non-path type')
        target = self.resolve(m, ty[1], ns='type')
        if not isinstance(target, Item) or target.kind not in ('struct', 'enum'):
            if ty[1][-1] in ('Vol',):
                return  # hw's: primitive
            raise Refusal(f'{impl.at()}: impl for {"::".join(ty[1])}')
        for item in impl.items:
            if item.kind == 'fn':
                it = Item('fn', item, m, f'{target.fq}::{item.name}', owner=target)
                target.cache['impl'][item.name] = it
                self.fns[it.fq] = it
            elif item.kind == 'const':
                it = Item('const', item, m, f'{target.fq}::{item.name}', owner=target)
                target.cache['impl'][item.name] = it
            elif item.kind == 'type_alias' and impl.path in TRUSTED_FILES:
                pass
            else:
                raise Refusal(f'{item.at()}: {item.kind} in an impl')

    PRELUDE = {'Some', 'None', 'Option', 'Default', 'Copy', 'Clone', 'PartialEq', 'Eq', 'u32', 'u64', 'u16', 'u8',
               'i32', 'i64', 'usize', 'f32', 'bool', 'size_of'}

    def resolve(self, m, segs, seen=None, ns='value'):
        """A path in module m: an Item, a Module, ('prim', fq) for core/std paths and primitives, or None."""
        segs = list(segs)
        if not segs:
            return m
        head = segs[0]
        if head == 'crate':
            return self.resolve_in(self.root, segs[1:], ns)
        if head == 'self':
            return self.resolve_in(m, segs[1:], ns)
        if head == 'super':
            return self.resolve(m.parent, segs[1:], seen, ns)
        if head in ('core', 'std'):
            return ('prim', '::'.join(segs))
        found = self.lookup(m, head, seen or set(), 'type' if len(segs) > 1 else ns)
        if found is None and len(segs) == 1:
            found = self.lookup(m, head, seen or set(), 'type' if ns == 'value' else 'value')
        if found is None:
            if head in self.PRELUDE or head in INT or head in FLOAT:
                return ('prim', '::'.join(segs))
            return None
        if len(segs) == 1:
            return found
        return self.resolve_in(found, segs[1:], ns)

    def lookup(self, m, name, seen, ns='value'):
        key = (id(m), name, ns)
        if key in seen:
            return None
        seen = seen | {key}
        table = m.types if ns == 'type' else m.items
        if name in table and name != '_':
            return table[name]
        if name in m.uses:
            found = self.resolve(m, m.uses[name], seen, ns)
            if found is not None and self.in_ns(found, ns):
                return found
        for g in m.globs:
            target = self.resolve(m, g, seen, 'type')
            if isinstance(target, Module):
                found = self.lookup(target, name, seen, ns)
                if found is not None:
                    return found
        return None

    def in_ns(self, x, ns):
        if isinstance(x, Module):
            return ns == 'type'
        if isinstance(x, Item):
            if x.kind in ('struct', 'enum', 'trait'):
                return ns == 'type' or (x.kind == 'struct' and x.node.tuple)
            return ns == 'value'
        return True

    def resolve_in(self, x, segs, ns='value'):
        for i, s in enumerate(segs):
            if isinstance(x, Module):
                last = i == len(segs) - 1
                nxt = self.lookup(x, s, set(), ns if last else 'type')
                if nxt is None and last:
                    nxt = self.lookup(x, s, set(), 'type' if ns == 'value' else 'value')
                if nxt is None:
                    return None
                x = nxt
            elif isinstance(x, Item) and x.kind in ('struct', 'enum'):
                if s in x.cache['impl']:
                    x = x.cache['impl'][s]
                elif x.kind == 'enum' and any(v[0] == s for v in x.node.variants):
                    x = ('variant', x, s)
                else:
                    return None
            elif isinstance(x, tuple) and x[0] == 'prim':
                x = ('prim', x[1] + '::' + s)
            else:
                return None
        return x


# ---------------------------------------------------------------------------------------------------------------
# The compiler.

class Fn:
    """A compiled function's facts."""

    def __init__(self, item, name, effect, params, ret):
        self.item, self.name, self.effect, self.params, self.ret = item, name, effect, params, ret


def unwrap_ref(t):
    while isinstance(t, tuple) and t[0] == 'ref':
        t = t[2]
    return t


class Scope:
    def __init__(self, parent=None):
        self.parent = parent
        self.names = {}

    def get(self, name):
        s = self
        while s is not None:
            if name in s.names:
                return s.names[name]
            s = s.parent
        return None


# BRISC's own memory accesses and waits: a tensix.rs function that calls one of these is a primitive only if
# PRIMITIVE_FNS lists it.
BRISC_EFFECTS = {'rd32', 'wr32', 'rd16', 'wr16', 'rdf', 'wrf', 'rd32_at', 'wr32_at', 'rd16_at', 'fence', 'fence_l1',
                 'wait_reached', 'wait_equal', 'wait'}


def tensix_primitive(item, local):
    """tensix.rs's functions not in PRIMITIVE_FNS: Tensix instructions and config words, which the replay doesn't
    model ('tensix'), unless the body touches BRISC's memory or waits, which must be listed. `local`: the names of
    tensix.rs's own functions. A call to anything else (the NoC, mesh, hw::at) or a method that loads, stores or
    waits is refused too: the replay would skip it."""
    if item.fq in PRIMITIVE_FNS:
        return PRIMITIVE_FNS[item.fq]
    found = []

    def visit(n):
        if isinstance(n, Node):
            if n.kind == 'path' and n.segments and n.segments[-1] in BRISC_EFFECTS:
                found.append((n, None))
            elif n.kind == 'call' and n.func.kind == 'path' and n.func.segments:
                segs = n.func.segments
                if not (segs[-1] in local or segs[-1] in TENSIX_CALLS or segs[0] == 'sfpu'):
                    found.append((n, '::'.join(s for s in segs if s != 'crate')))
            elif n.kind == 'method' and (n.name in EFFECT_METHODS or n.name not in local | PURE_METHODS):
                found.append((n, '.' + n.name + '()'))
            for v in n.f.values():
                visit(v)
        elif isinstance(n, (list, tuple)):
            for x in n:
                visit(x)

    visit(item.node.body)
    if found:
        node, callee = found[0]
        if callee is None:
            raise Refusal(f'{item.node.path}:{node.line}: {item.fq} touches BRISC memory or waits, and the checker '
                          f'has no primitive for it')
        raise Refusal(f'{item.node.path}:{node.line}: {item.fq} calls {callee}, which a Tensix function of the '
                      f'trusted layer may not (the replay would skip it); give it a primitive or move the call out')
    return 'tensix'


# What a tensix.rs function may call besides tensix.rs's own: Tensix words and config, and the drop bomb.
TENSIX_CALLS = {'push', 'cfg', 'forget', 'unwaited_tensix_work'}
# Methods that load, store or wait whatever type they are on (Buf::get/set are BRISC's loads and stores), and methods
# of integers a Tensix function may compute with.
EFFECT_METHODS = {'get', 'set', 'wait', 'wait_fenced', 'load', 'store', 'trigger', 'wait_accepted', 'wr', 'rd'}
PURE_METHODS = {'min', 'max', 'div_ceil', 'wrapping_add', 'wrapping_sub', 'wrapping_mul', 'wrapping_neg',
                'wrapping_shl', 'wrapping_shr', 'saturating_add', 'saturating_sub', 'checked_div', 'checked_rem',
                'rotate_left', 'count_ones', 'leading_zeros', 'trailing_zeros', 'abs', 'to_bits', 'len', 'iter',
                'iter_mut', 'zip', 'enumerate', 'rev', 'skip', 'take', 'map', 'any', 'all', 'step_by', 'count',
                'copied', 'sum', 'is_some', 'is_none', 'unwrap_or', 'map_or'}


# What the trusted layer's functions are (hw.rs, tensix.rs): fq -> kind.
PRIMITIVE_FNS = {
    'crate::hw::rd32': 'rd32', 'crate::hw::wr32': 'wr32', 'crate::hw::rd16': 'rd16', 'crate::hw::wr16': 'wr16',
    'crate::hw::rdf': 'rdf', 'crate::hw::wrf': 'wrf', 'crate::hw::fence': 'fence', 'crate::hw::fence_l1': 'fence_l1',
    'crate::hw::push': 'tensix', 'crate::hw::cfg': 'cfg', 'crate::hw::wall_clock': 'wall_clock',
    'crate::hw::stop': 'stop', 'crate::hw::div': 'div', 'crate::hw::rem': 'rem', 'crate::hw::swizzle': 'pure',
    'crate::hw::at': 'at', 'crate::hw::wait_reached': 'wait_reached', 'crate::hw::wait_equal': 'wait_equal',
    'crate::tensix::wait': 'tensix_wait_mask', 'crate::tensix::pack_row_groups': 'tensix_wait_if',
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
    **{f'crate::hw::{name}': 'float' for name in ('fma', 'fnmsub', 'to_i32_rtne', 'bf16_to_f32', 'exp_approx',
                                                  'recip_approx', 'rsqrt_approx')},
}
PRIMITIVE_MODULES = {'crate::isa': 'encoder', 'crate::sfpu': 'tensix_body'}
TRUSTED_FILES = rs_parse.TRUSTED_FILES
# Macros: what each is to the replay.
MACROS = {'tti': 'tensix', 'set_addr_mod': 'tensix', 'set_pack_addr_mod': 'tensix', 'unroll8': 'unroll8',
          'cfg': 'cfg_flag', 'assert': 'assert', 'offset_of': 'offset_of'}


class Compiler:
    def __init__(self, crate, sites):
        self.crate = crate
        self.sites = sites  # list of 'file:line' strings, indexed by the generated code
        self.fns = {}  # Item -> Fn
        self.tensix_names = None  # tensix.rs's function names (tensix_primitive)
        self.lines = []
        self.pending = []
        self.consts = {}  # Item -> python global name
        self.const_values = {}
        self.globals = {}  # name -> value, for the generated module
        self.struct_classes = {}
        self.effect_cache = {}
        self.statics = {}  # Item -> index
        self.n = 0
        self.peek_fns = {}
        self.peek_mode = False
        self.env = {}
        self.sources = {}
        self.static_init = []
        self.cur_module = crate.root
        self.cur_owner = None
        self.cur_effect = False
        self.cur_generics = {}
        self.cur_ret = None
        self.loop_result = None
        self.int_hints, self.hint_log, self.int_local_key = {}, {}, {}
        self.first_pass = False
        self.closure_hints = {}  # id(closure node) -> its parameters' types, from the adapter it is passed to

    # Names.
    def fresh(self, base='t'):
        self.n += 1
        return f'{re.sub(r"[^A-Za-z0-9_]", "_", base)}_{self.n}'

    def site(self, node):
        self.sites.append(f'{node.path}:{node.line}')
        return len(self.sites) - 1

    def refuse(self, node, message):
        raise Refusal(f'{node.path}:{node.line}: {message}')

    # Types: strings for primitives, tuples otherwise.
    def type_of(self, m, t, generics=None):
        generics = generics or {}
        if t is None:
            return 'unit'
        k = t[0]
        if k == 'ref':
            return ('ref', t[1], self.type_of(m, t[2], generics))
        if k == 'array':
            return ('array', self.type_of(m, t[1], generics), t[2])
        if k == 'slice':
            return ('slice', self.type_of(m, t[1], generics))
        if k == 'tuple':
            return ('tuple', tuple(self.type_of(m, x, generics) for x in t[1])) if t[1] else 'unit'
        if k == 'never':
            return 'never'
        if k == 'impl' and len(t[1]) == 1 and t[1][0][0] == 'fnsugar':
            # A closure parameter (`impl FnMut(u32, u32)`): its calls run the closure the caller passed.
            return ('closure', self.type_of(m, t[1][0][3], generics), None)
        if k == 'infer':
            return None
        if k == 'path':
            segs, args = t[1], t[2]
            name = segs[-1]
            if len(segs) == 1 and name in generics:
                return generics[name]
            if len(segs) == 1 and (name in INT or name in FLOAT or name == 'bool'):
                return name
            if name == 'Self' and len(segs) == 1:
                return generics.get('Self')
            if name == 'Option':
                return ('opt', self.type_of(m, args[0], generics) if args else None)
            if name == 'Vol':
                return ('vol', self.type_of(m, args[0], generics))
            if name in ('AtomicU32', 'AtomicBool'):
                return ('atomic', name)
            if name == 'PanicInfo':
                return None
            if name == 'Rows' and args:
                return ('slice', self.type_of(m, args[0], generics), 'rows')
            target = self.crate.resolve(m, segs, ns='type')
            if isinstance(target, Item) and target.kind == 'type_alias':
                return self.type_of(target.module, target.node.ty, generics)
            if isinstance(target, Item) and target.kind == 'struct' and self.is_record(target):
                return ('lref', target)
            if isinstance(target, Item) and target.kind in ('struct', 'enum'):
                return (target.kind, target)
            return ('unknown', '::'.join(segs))
        return None

    def is_record(self, item):
        """A struct that lives in L1 at a fixed place (hw::at): its fields are Vol words or such records."""
        if 'record' not in item.cache:
            item.cache['record'] = False
            rec = False
            for _, fty, _, _ in item.node.fields:
                t = fty
                while t[0] == 'array':
                    t = t[1]
                if t[0] == 'path' and t[1][-1] == 'Vol':
                    rec = True
                elif t[0] == 'path':
                    target = self.crate.resolve(item.module, t[1], ns='type')
                    if isinstance(target, Item) and target.kind == 'struct' and self.is_record(target):
                        rec = True
            item.cache['record'] = rec
        return item.cache['record']

    # Layouts of #[repr(C)] records (for L1 records and offset_of!).
    def size_of(self, t, node):
        t = unwrap_ref(t) if not (isinstance(t, tuple) and t[0] == 'ref') else t
        if t in INT:
            return INT[t][0] // 8
        if t in ('f32',):
            return 4
        if t == 'bool':
            return 1
        if isinstance(t, tuple):
            if t[0] == 'vol':
                return self.size_of(t[1], node)
            if t[0] == 'array':
                return self.size_of(t[1], node) * self.const_int(t[2], node)
            if t[0] in ('struct', 'lref'):
                return self.layout(t[1], node)[1]
            if t[0] == 'enum':
                return 4
            if t[0] == 'ref':
                return 4
        self.refuse(node, f'the size of {t} is outside the subset')

    def layout(self, item, node):
        """(field -> (offset, type), size) of a repr(C) struct."""
        if 'layout' in item.cache:
            return item.cache['layout']
        offset, fields, align_max = 0, {}, 1
        for fname, fty, _, _ in item.node.fields:
            t = self.type_of(item.module, fty)
            size = self.size_of(t, node)
            align = min(4, self.align_of(t, node))
            align_max = max(align_max, align)
            offset = (offset + align - 1) // align * align
            fields[fname] = (offset, t)
            offset += size
        size = (offset + align_max - 1) // align_max * align_max
        item.cache['layout'] = (fields, size)
        return item.cache['layout']

    def align_of(self, t, node):
        if t in INT:
            return min(4, INT[t][0] // 8) if t != 'u64' else 8
        if isinstance(t, tuple) and t[0] == 'vol':
            return self.align_of(t[1], node)
        if isinstance(t, tuple) and t[0] == 'array':
            return self.align_of(t[1], node)
        return 4

    def const_int(self, e, node, scope=None):
        v = self.eval_const_expr(e, node, scope=scope)
        if not isinstance(v, int):
            self.refuse(node, 'an array length that is not a constant integer')
        return v

    # Constants: evaluated once, at compile time, by the compiled code itself (pure mode).
    def eval_const_expr(self, e, node, m=None, scope=None):
        m = m or self.cur_module
        code_fn = self.compile_pure_thunk(e, m, scope=scope, owner=self.cur_owner)
        try:
            return code_fn()
        except DataControl:
            self.refuse(node, 'a constant that depends on modeled-away data')

    def const_value(self, item):
        if item in self.const_values:
            v = self.const_values[item]
            if v is _EVALUATING:
                self.refuse(item.node, 'a recursive constant')
            return v
        self.const_values[item] = _EVALUATING
        saved = self.cur_module
        self.cur_module = item.module
        try:
            ty = self.type_of(item.module, item.node.ty, self.impl_generics(item))
            v = self.compile_pure_thunk(item.node.value, item.module, expect=ty, owner=item.owner)()
        finally:
            self.cur_module = saved
        self.const_values[item] = v
        return v

    def self_type(self, owner):
        if owner.kind == 'struct' and self.is_record(owner):
            return ('lref', owner)
        return (owner.kind, owner)

    def impl_generics(self, item):
        if item.owner is not None:
            return {'Self': self.self_type(item.owner)}
        return {}

    def compile_pure_thunk(self, e, m, expect=None, owner=None, scope=None):
        saved = (self.lines, self.cur_module, self.cur_owner, self.cur_effect, self.cur_generics)
        n0 = len(self.pending)
        self.lines = []
        self.cur_module, self.cur_owner, self.cur_effect = m, owner, False
        self.cur_generics = {'Self': self.self_type(owner)} if owner else {}
        name = self.fresh('const')
        self.emit(0, f'def {name}(T=None):')
        scope = Scope(scope)
        pre, code, _ = self.expr(e, scope, expect)
        for line in pre:
            self.emit(1, line)
        self.emit(1, f'return {code}')
        src = '\n'.join(self.lines)
        self.lines, self.cur_module, self.cur_owner, self.cur_effect, self.cur_generics = saved
        while len(self.pending) > n0:
            item, peek = self.pending.pop()
            self.compile_fn(item, peek)
        # A constant runs now: a function it calls that another caller queued earlier, not yet compiled, is
        # compiled first (and so on for what that one calls).
        need = src
        progress = True
        while progress:
            progress = False
            for k, (key, peek) in enumerate(self.pending):
                fn = (self.peek_fns if peek else self.fns)[key]
                if fn.name in need and fn.name not in self.env:
                    del self.pending[k]
                    self.compile_fn(key, peek)
                    need += '\n'.join(v for n, v in self.sources.items() if fn.name in n)
                    progress = True
                    break
        env = self.runtime_env()
        exec(compile(src, f'<const {name}>', 'exec'), env)
        return env[name]

    def runtime_env(self):
        return self.env

    # Effects: does a function (transitively) touch memory, the NoC, waits or statics?
    def fn_effect(self, item):
        if item in self.effect_cache:
            return self.effect_cache[item]
        self.effect_cache[item] = False  # recursion: assume pure until shown otherwise
        # A closure parameter may yield (the caller's closure touches memory or the NoC): run it as a generator.
        effect = any(ty is not None and ty[0] == 'impl' for _, ty, _ in item.node.params) or \
            self.node_effect(item.node.body, item.module, item)
        self.effect_cache[item] = effect
        return effect

    def node_effect(self, node, m, item):
        """True if executing node can yield. Conservative: any call to an effectful function or primitive."""
        found = False

        def visit(n):
            nonlocal found
            if found:
                return
            if isinstance(n, Node):
                if n.kind == 'call' and n.func.kind == 'path':
                    target = self.crate.resolve(m, n.func.segments)
                    if self.call_effect(target, n):
                        found = True
                        return
                elif n.kind == 'method':
                    if n.name in ('get', 'set', 'load', 'store', 'wr', 'trigger', 'rd', 'wait_accepted', 'set_target',
                                  'swap', 'fetch_add'):
                        found = True
                        return
                    for fq, fn in self.crate.fns.items():
                        if fq.endswith('::' + n.name) and fn.owner is not None and self.fn_effect(fn):
                            found = True
                            return
                elif n.kind == 'while' and self.is_spin(n):
                    found = True
                    return
                elif n.kind == 'path':
                    target = self.crate.resolve(m, n.segments)
                    if isinstance(target, Item) and target.kind == 'fn' and self.fn_effect(target):
                        found = True  # a function value passed on
                        return
                for v in n.f.values():
                    visit(v)
            elif isinstance(n, (list, tuple)):
                for x in n:
                    visit(x)

        visit(node)
        return found

    def call_effect(self, target, node):
        if isinstance(target, Item) and target.kind == 'fn':
            prim = self.primitive(target)
            if prim:
                return prim not in ('pure', 'float', 'encoder', 'tensix', 'tensix_body', 'div', 'rem', 'stop', 'place4',
                                    'place2', 'arena_enter', 'view_at', 'view_all', 'view_addr', 'view_len',
                                    'matvec_bfp8', 'matvec_bf16', 'matvec_weights')
            return self.fn_effect(target)
        return False

    def primitive(self, item):
        if item.fq in PRIMITIVE_FNS:
            return PRIMITIVE_FNS[item.fq]
        mod = item.fq.rsplit('::', 1)[0]
        if mod in PRIMITIVE_MODULES:
            return PRIMITIVE_MODULES[mod]
        if item.node.path == 'tensix.rs':
            return tensix_primitive(item, self.tensix_local())
        if item.node.path in TRUSTED_FILES:
            return 'trusted'
        return None

    def tensix_local(self):
        """tensix.rs's function names, its trait impls' included; on first use, those trait impls' bodies (run by
        drops and by the typed jobs' waits, never compiled) are checked as Tensix functions too."""
        if self.tensix_names is None:
            trait_fns = self.crate.tensix_trait_fns
            self.tensix_names = {fq.rsplit('::', 1)[1] for fq, it in self.crate.fns.items()
                                 if it.node.path == 'tensix.rs'} | {it.node.name for it in trait_fns}
            for it in trait_fns:
                tensix_primitive(it, self.tensix_names)
        return self.tensix_names

    def is_spin(self, n):
        """A wait loop: `while COND {}` or `while COND { fence(); }`."""
        if any(c[0] != 'expr' for c in n.cond):
            return False
        for s in n.body.stmts:
            if not (s.kind == 'expr_stmt' and s.expr.kind == 'call' and s.expr.func.kind == 'path' and
                    s.expr.func.segments[-1] == 'fence' and not s.expr.args):
                return False
        return n.body.tail is None

    def gcall(self, helper, args):
        """A call of a runtime helper that calls closures: through the generator in an effectful function, directly
        in a pure one (a pure function's compiled body must not yield, or its callers get a generator)."""
        if self.cur_effect:
            return f'(yield from {helper}({args}))'
        return f'{helper}_p({args})'

    # Output.
    def emit(self, indent, line):
        self.lines.append('    ' * indent + line)

    def fn_name(self, item, peek=False, inst=None):
        """A function's compiled name; inst: its type parameters' types (one copy per instance)."""
        table = self.peek_fns if peek else self.fns
        key = item if inst is None else (item, repr(sorted(inst.items())))
        if key not in table:
            effect = False if peek else self.fn_effect(item)
            name = self.fresh(('pk_' if peek else 'f_') + item.fq.replace('crate::', '').replace('::', '__'))
            table[key] = Fn(item, name, effect, None, None)
            table[key].inst = inst
            self.pending.append((key, peek))
        return table[key]

    def compile_all(self):
        self.tensix_local()
        while self.pending:
            key, peek = self.pending.pop()
            self.compile_fn(key, peek)

    def compile_fn(self, key, peek=False):
        fn = (self.peek_fns if peek else self.fns)[key]
        item = fn.item
        inst = getattr(fn, 'inst', None) or {}
        node = item.node
        if node.body is None:
            self.refuse(node, 'a function without a body')
        saved = (self.lines, self.cur_module, self.cur_owner, self.cur_effect, self.cur_generics, self.cur_ret,
                 self.peek_mode)
        self.lines = []
        self.cur_module, self.cur_owner = item.module, item.owner
        self.cur_effect = fn.effect
        self.peek_mode = peek
        generics = {}
        if item.owner is not None:
            generics['Self'] = self.self_type(item.owner)
        const_generics = []
        for g in node.generics:
            if g[0] == 'const':
                const_generics.append(g[1])
                generics[g[1]] = self.type_of(item.module, g[2])
            elif g[0] == 'type':
                if g[2]:
                    self.refuse(node, f'generic parameter {g[1]} with bounds is outside the subset')
                generics[g[1]] = inst.get(g[1], ('generic', g[1]))
        self.cur_generics = generics
        self.cur_ret = self.type_of(item.module, node.ret, generics)
        # Integer locals without a type (`let mut n = 0;`) take the type rustc infers from their uses: a first pass
        # records each one's first typed use, a second compiles with them (unconstrained: i32, rustc's default).
        saved_hints = (getattr(self, 'int_hints', {}), getattr(self, 'hint_log', {}), getattr(self, 'int_local_key', {}))
        self.int_hints = {}
        saved_first = getattr(self, 'first_pass', False)
        collecting = True
        for attempt in range(8):
            self.first_pass = collecting
            self.lines = []
            self.hint_log, self.int_local_key = {}, {}
            scope = Scope()
            params = ['T']
            for cg in const_generics:
                py = self.fresh('cg_' + cg)
                scope.names[cg] = (py, generics[cg], False)
                params.append(py)
            if node.receiver is not None:
                py = self.fresh('self')
                scope.names['self'] = (py, ('ref', node.receiver == 'ref_mut', generics['Self']), False)
                params.append(py)
            binds = []
            for pat, ty, _ in node.params:
                t = self.type_of(item.module, ty, generics)
                if pat.kind == 'p_bind':
                    py = self.fresh(pat.name)
                    scope.names[pat.name] = (py, t, pat.mut)
                    params.append(py)
                else:
                    py = self.fresh('arg')
                    params.append(py)
                    binds.append((pat, py, t))
            self.emit(0, f'def {fn.name}({", ".join(params)}):')
            body = []
            for pat, py, t in binds:
                body += self.bind(pat, py, t, scope)
            pre, code, bt = self.block(node.body, scope, self.cur_ret)
            if not self.first_pass and self.cur_ret in INT and bt in INT and bt != self.cur_ret:
                self.refuse(node, f'a body of type {bt} in a function returning {self.cur_ret} (rustc rejects it)')
            body += pre
            if code not in ('None', ''):
                body.append(f'return {code}')
            if fn.effect and not any('yield' in line for line in body):
                body.append('if False: yield')
            for line in body or ['pass']:
                self.emit(1, line)
            new_hints = {k: v for k, v in self.hint_log.items() if k not in self.int_hints}
            if collecting:
                # Collect until no new hint appears (a local typed by another one typed only in an earlier pass),
                # then compile once more for real: the type checks run only in that final pass.
                self.int_hints.update(new_hints)
                if not new_hints or attempt >= 6:
                    collecting = False
                continue
            break
        self.int_hints, self.hint_log, self.int_local_key = saved_hints
        self.first_pass = saved_first
        src = '\n'.join(self.lines)
        if peek and 'yield' in src:
            self.refuse(node, f'{item.fq} is called in a wait loop condition but does more than read')
        (self.lines, self.cur_module, self.cur_owner, self.cur_effect, self.cur_generics, self.cur_ret,
         self.peek_mode) = saved
        exec(compile(src, f'<{item.fq}#{fn.name}>', 'exec'), self.env)
        self.sources[f'<{item.fq}#{fn.name}>'] = src

    # Blocks and statements: each returns (lines, value code, type).
    def block(self, node, scope, expect=None):
        inner = Scope(scope)
        lines = []
        for s in node.stmts:
            lines.append(f'pass  # @{s.path}:{s.line}')
            lines += self.stmt(s, inner)
        if node.tail is not None:
            lines.append(f'pass  # @{node.tail.path}:{node.tail.line}')
            pre, code, t = self.expr(node.tail, inner, expect)
            return lines + pre, code, t
        return lines, 'None', 'unit'

    def stmt(self, s, scope):
        if s.kind == 'let':
            if s.init is None:
                if s.pat.kind != 'p_bind':
                    self.refuse(s, 'a let without a value')
                py = self.fresh(s.pat.name)
                scope.names[s.pat.name] = (py, self.type_of(self.cur_module, s.ty, self.cur_generics), True)
                return [f'{py} = None']
            t = self.type_of(self.cur_module, s.ty, self.cur_generics) if s.ty else None
            pre, code, it = self.expr(s.init, scope, t)
            if not self.first_pass and (t in INT and it in INT and t != it or t == 'bool' and it in INT or t in INT and it == 'bool'):
                self.refuse(s, f'a {it} value in a let of type {t} (rustc rejects it)')
            t = t or it
            # Keyed by place, not node identity: a macro body (unroll8!) is re-parsed each time it is compiled.
            key = (s.path, s.line, s.pat.name if s.pat.kind == 'p_bind' else repr(s.pat.kind))
            src = s.init
            while src.kind == 'paren':
                src = src.expr
            if t == 'int' and src.kind == 'path' and len(src.segments) == 1:
                entry = scope.get(src.segments[0])
                if entry is not None and entry[0] in self.int_local_key:
                    key = self.int_local_key[entry[0]]  # `let b = a;`: one type for both, as rustc infers
            if t == 'int':
                # The first pass leaves it untyped (so it doesn't steer its uses); the second gives the hint.
                t = self.int_hints.get(key, 'int' if self.first_pass else 'i32')
                code = self.mask(code, t)
            tmp = self.fresh('v')
            lines = pre + [f'{tmp} = {self.copy_code(code, s.init)}']
            before = dict(scope.names)
            lines += self.bind(s.pat, tmp, t, scope)
            if it == 'int' and not s.ty:
                for n, entry in scope.names.items():
                    if before.get(n) is not entry:  # new, or shadowing an earlier `let` of the same name
                        self.int_local_key[entry[0]] = key
            return lines
        if s.kind == 'expr_stmt':
            e = s.expr
            pre, code, _ = self.expr(e, scope, None, stmt=True)
            if code not in ('None', '') and not re.fullmatch(r'[A-Za-z_]\w*', code):
                pre.append(code)
            return pre
        if s.kind == 'item':
            it = s.item
            if it.kind == 'const':
                item = Item('const', it, self.cur_module, f'{self.cur_module.fq}::{it.name}@{it.line}')
                v = self.const_value(item)
                py = self.global_value(v)
                scope.names[it.name] = (py, self.type_of(self.cur_module, it.ty, self.cur_generics), False)
                return []
            if it.kind == 'fn':
                item = Item('fn', it, self.cur_module, f'{self.cur_module.fq}::{it.name}@{it.line}')
                self.crate.fns[item.fq] = item
                fn = self.fn_name(item)
                scope.names[it.name] = ('FN', item, False)
                return []
            if it.kind == 'use':
                self.local_use(it.tree, [], scope)
                return []
            self.refuse(s, f'a nested {it.kind} item')
        self.refuse(s, f'statement {s.kind}')

    def local_use(self, tree, prefix, scope):
        if tree[0] == 'group':
            for sub in tree[2]:
                self.local_use(sub, prefix + tree[1], scope)
            return
        if tree[0] == 'glob':
            self.refuse_at = None
            raise Refusal('a glob use inside a function is outside the subset')
        segs = prefix + tree[1]
        target = self.resolve_path(segs, scope, 'type')
        if target is None:
            target = self.resolve_path(segs, scope, 'value')
        scope.names['::' + (tree[2] or segs[-1])] = target

    def resolve_path(self, segs, scope, ns='value'):
        alias = scope.get('::' + segs[0]) if scope is not None else None
        if alias is not None:
            if len(segs) == 1:
                return alias
            return self.crate.resolve_in(alias, segs[1:], ns)
        return self.crate.resolve(self.cur_module, segs, ns=ns)

    def copy_code(self, code, node):
        if node.kind == 'unary' and node.op == '*':
            return f'cp({code})'
        if node.kind in ('lit', 'binary', 'call', 'method', 'struct_lit', 'array', 'array_repeat', 'tuple', 'closure',
                         'cast', 'if', 'match', 'block', 'unary', 'ref'):
            return code
        return f'cp({code})'

    def global_value(self, v):
        if isinstance(v, (int, float, bool)) and not isinstance(v, Unk):
            return f'({v!r})' if not isinstance(v, bool) and v < 0 else repr(v)
        name = self.fresh('g')
        self.env[name] = v
        return name

    # Patterns: bind (destructure) a value held in Python name `src`, of type t.
    def bind(self, pat, src, t, scope):
        k = pat.kind
        if k == 'p_bind':
            py = self.fresh(pat.name)
            scope.names[pat.name] = (py, t, pat.mut)
            return [f'{py} = {src}']
        if k == 'p_wild':
            return []
        if k == 'p_ref':
            return self.bind(pat.pat, f'deref({src})', unwrap_ref(t) if t else None, scope)
        if k in ('p_tuple', 'p_slice'):
            tt = unwrap_ref(t)
            lines = []
            for i, sub in enumerate(pat.elems):
                et = None
                if isinstance(tt, tuple) and tt[0] == 'tuple':
                    et = tt[1][i]
                elif isinstance(tt, tuple) and tt[0] in ('array', 'slice'):
                    et = tt[1]
                lines += self.bind(sub, f'{src}[{i}]', et, scope)
            if k == 'p_slice':
                lines.insert(0, f'assert len({src}) == {len(pat.elems)}')
            return lines
        if k == 'p_struct':
            target = self.crate.resolve(self.cur_module, pat.segs, ns='type')
            ftypes = {}
            if isinstance(target, Item) and target.kind == 'struct':
                ftypes = {f[0]: self.type_of(target.module, f[1]) for f in target.node.fields}
            lines = []
            for fname, fpat in pat.fields:
                lines += self.bind(fpat, f'{src}.{fname}', ftypes.get(fname), scope)
            return lines
        self.refuse(pat, f'pattern {k} in a binding')

    def pattern_test(self, pat, src, t, scope):
        """(test code, binding lines) for a match arm or if let."""
        k = pat.kind
        if k == 'p_wild':
            return 'True', []
        if k == 'p_bind':
            return 'True', self.bind(pat, src, t, scope)
        if k == 'p_lit':
            pre, code, _ = self.expr(pat.value, scope, t)
            return f'({src} == {code})', []
        if k == 'p_range':
            _, lo, _ = self.expr(pat.lo, scope, t)
            _, hi, _ = self.expr(pat.hi, scope, t)
            return f'({lo} <= {src} {"<" if pat.exclusive else "<="} {hi})', []
        if k == 'p_or':
            tests = [self.pattern_test(a, src, t, scope) for a in pat.alts]
            if any(b for _, b in tests):
                self.refuse(pat, 'an or-pattern that binds')
            return '(' + ' or '.join(x for x, _ in tests) + ')', []
        if k == 'p_tuple':
            tests, binds = [], []
            tt = unwrap_ref(t)
            for i, sub in enumerate(pat.elems):
                et = tt[1][i] if isinstance(tt, tuple) and tt[0] == 'tuple' else None
                x, b = self.pattern_test(sub, f'{src}[{i}]', et, scope)
                tests.append(x)
                binds += b
            return '(' + ' and '.join(tests) + ')', binds
        if k == 'p_path':
            target = self.crate.resolve(self.cur_module, pat.segs)
            if isinstance(target, tuple) and target[0] == 'variant':
                return f'({src}.name == {target[2]!r})', []
            if target == ('prim', 'None'):
                return f'({src} is NONE)', []
            if isinstance(target, Item) and target.kind == 'const':
                return f'({src} == {self.global_value(self.const_value(target))})', []
            self.refuse(pat, f'pattern path {"::".join(pat.segs)}')
        if k == 'p_tuple_struct':
            if pat.segs == ['Some']:
                inner_t = unwrap_ref(t)[1] if isinstance(unwrap_ref(t), tuple) and unwrap_ref(t)[0] == 'opt' else None
                x, b = self.pattern_test(pat.elems[0], f'{src}.v', inner_t, scope)
                return f'({src} is not NONE and {x})', b
            self.refuse(pat, f'pattern {"::".join(pat.segs)}(..)')
        if k == 'p_struct':
            target = self.crate.resolve(self.cur_module, pat.segs)
            binds = []
            if isinstance(target, tuple) and target[0] == 'variant':
                enum = target[1]
                vfields = next((v[1] for v in enum.node.variants if v[0] == target[2]), None) or []
                ftypes = {f: self.type_of(enum.module, ft) for f, ft in vfields}
                for fname, fpat in pat.fields:
                    binds += self.bind(fpat, f'{src}.fields[{fname!r}]', ftypes.get(fname), scope)
                return f'({src}.name == {target[2]!r})', binds
            self.refuse(pat, 'a struct pattern')
        if k == 'p_ref':
            return self.pattern_test(pat.pat, src, unwrap_ref(t) if t else None, scope)
        self.refuse(pat, f'pattern {k}')

    # Expressions: (lines, code, type). Lines run before code; code is a Python expression.
    def expr(self, e, scope, expect=None, stmt=False):
        method = getattr(self, 'e_' + e.kind, None)
        if method is None:
            self.refuse(e, f'expression {e.kind} is outside the subset')
        return method(e, scope, expect, stmt) if e.kind in ('if', 'match', 'block', 'while', 'loop', 'for',
                                                              'unsafe', 'const_block', 'macro', 'call', 'method') \
            else method(e, scope, expect)

    def seq(self, parts):
        """Several sub-expressions in order: if a later one needs lines, earlier codes are saved to temporaries."""
        lines, codes = [], []
        for i, (pre, code) in enumerate(parts):
            if pre:
                for j in range(len(codes)):
                    if not re.fullmatch(r'[A-Za-z_]\w*|-?\d+|True|False|None', codes[j]):
                        tmp = self.fresh('s')
                        lines.append(f'{tmp} = {codes[j]}')
                        codes[j] = tmp
                lines += pre
            codes.append(code)
        return lines, codes

    def e_lit(self, e, scope, expect):
        if e.lit == 'int':
            if not self.first_pass and expect == 'bool' and e.ty is None:
                self.refuse(e, 'an integer where a bool is expected (rustc rejects it)')
            t = e.ty or (expect if expect in INT or expect in FLOAT else None) or 'int'
            if t in FLOAT:
                return [], self.float_lit(float(e.value), t), t
            return [], str(e.value), t
        if e.lit == 'float':
            t = e.ty if e.ty != 'float' else (expect if expect in FLOAT else 'f32')
            return [], self.float_lit(e.value, t), t
        if e.lit == 'bool':
            return [], repr(e.value), 'bool'
        if e.lit == 'str':
            self.refuse(e, 'string literals are outside the subset')
        self.refuse(e, f'{e.lit} literals')

    def e_paren(self, e, scope, expect):
        return self.expr(e.expr, scope, expect)

    def e_tuple(self, e, scope, expect):
        if not e.elems:
            return [], 'None', 'unit'
        parts, types = [], []
        et = expect[1] if isinstance(expect, tuple) and expect[0] == 'tuple' else [None] * len(e.elems)
        for x, t in zip(e.elems, et):
            pre, code, ty = self.expr(x, scope, t)
            parts.append((pre, code))
            types.append(ty)
        lines, codes = self.seq(parts)
        return lines, '(' + ', '.join(codes) + ',)', ('tuple', tuple(types))

    def e_array(self, e, scope, expect):
        et = expect[1] if isinstance(expect, tuple) and expect[0] == 'array' else None
        parts, t = [], et
        for x in e.elems:
            pre, code, ty = self.expr(x, scope, et)
            parts.append((pre, self.copy_code(code, x)))
            t = t or ty
        lines, codes = self.seq(parts)
        return lines, '[' + ', '.join(codes) + ']', ('array', t, None)

    def e_array_repeat(self, e, scope, expect):
        et = expect[1] if isinstance(expect, tuple) and expect[0] == 'array' else None
        pre, code, t = self.expr(e.value, scope, et)
        n = self.const_int(e.count, e, scope)
        if t in INT or t in FLOAT or t == 'bool' or t == 'int':
            return pre, f'([{code}] * {n})', ('array', t, None)
        tmp = self.fresh('r')
        return pre + [f'{tmp} = {code}'], f'[cp({tmp}) for _ in range({n})]', ('array', t, None)

    def e_range(self, e, scope, expect):
        if e.lo is not None and e.hi is None:
            pre, lo, t = self.expr(e.lo, scope, None)
            return pre, f'count_from({lo})', ('range', t if t in INT else 'u32')
        if e.lo is None or e.hi is None:
            return self.range_open(e, scope)
        pre1, lo, t1 = self.expr(e.lo, scope, None)
        pre2, hi, t2 = self.expr(e.hi, scope, t1 if t1 in INT else None)
        t = t1 if t1 in INT else t2
        if t1 == 'int' and t2 in INT:
            t = t2
        lines, (lo, hi) = self.seq([(pre1, lo), (pre2, hi)])
        if e.inclusive:
            return lines, f'trips({lo}, ({hi}) + 1, {self.site(e)})', ('range', t)
        return lines, f'trips({lo}, {hi}, {self.site(e)})', ('range', t)

    def range_open(self, e, scope):
        lo = hi = 'None'
        lines = []
        if e.lo is not None:
            lines, lo, _ = self.expr(e.lo, scope, None)
        if e.hi is not None:
            pre, hi, _ = self.expr(e.hi, scope, None)
            lines += pre
            if e.inclusive:
                hi = f'({hi}) + 1'
        return lines, f'slice({lo}, {hi})', ('slicerange',)

    def int_type(self, a, b):
        for t in (a, b):
            if t in INT:
                return t
        for t in (a, b):
            if t in FLOAT:
                return t
        if 'int' in (a, b):
            return 'int'  # unconstrained (the caller decides: an expected type, or rustc's default)
        return a if a is not None else b

    def mask(self, code, t):
        if t in INT:
            bits, signed = INT[t]
            if signed:
                return f'sx{bits}({code})'
            return f'(({code}) & {M[bits]:#x})'
        return code

    def e_binary(self, e, scope, expect):
        op = e.op
        if op in ('&&', '||'):
            pre1, a, _ = self.expr(e.lhs, scope, 'bool')
            pre2, b, _ = self.expr(e.rhs, scope, 'bool')
            if pre2:
                tmp = self.fresh('b')
                lines = pre1 + [f'{tmp} = {a}', f'if {"" if op == "&&" else "not "}{tmp}:'] + \
                    ['    ' + x for x in pre2 + [f'{tmp} = {b}']]
                return lines, tmp, 'bool'
            return pre1, f'({a} {"and" if op == "&&" else "or"} {b})', 'bool'
        arith_expect = expect if op not in ('==', '!=', '<', '>', '<=', '>=') else None
        if op in ('<<', '>>'):
            pre1, a, t1 = self.expr(e.lhs, scope, arith_expect)
            pre2, b, _ = self.expr(e.rhs, scope, None)
            t = t1 if t1 not in (None, 'int') else (arith_expect or 'u32')
        else:
            # The literal side takes the other's type.
            pre1, a, t1 = self.expr(e.lhs, scope, arith_expect)
            pre2, b, t2 = self.expr(e.rhs, scope, t1 if t1 in INT or t1 in FLOAT else arith_expect)
            if t1 == 'int' and (t2 in INT or t2 in FLOAT):
                pre1, a, t1 = self.expr(e.lhs, scope, t2)
            if not self.first_pass and (t1 in INT and t2 in INT and t1 != t2 or (t1 in INT) != (t2 in INT) and {t1, t2} <= set(INT) | {'bool'}):
                self.refuse(e, f'{t1} {op} {t2}: operands of different types (rustc rejects it)')
            t = self.int_type(t1, t2)
            if t == 'int':
                # Unconstrained here: untyped in the first pass (a comparison or call may still type it, and an
                # untyped local in it); rustc's default, i32, in the second.
                t = arith_expect if arith_expect in INT else 'int'
        lines, (a, b) = self.seq([(pre1, a), (pre2, b)])
        if t == 'int' and op in ('+', '-', '*') and not self.first_pass:
            # Still unconstrained in the final pass: the value wraps as rustc's default, i32 (the type stays
            # open, so a `let` of it still takes its inferred type).
            return lines, self.mask(f'{a} {op} {b}', 'i32'), 'int'
        if op in ('==', '!=', '<', '>', '<=', '>='):
            return lines, f'({a} {op} {b})', 'bool'
        if t in FLOAT:
            return lines, self.fop(a, op, b, t), t
        if t == 'bool':
            if op in ('&', '|', '^'):
                return lines, f'({a} {op} {b})', 'bool'
        if op == '/':
            return lines, f'udiv({a}, {b})' if not (t in INT and INT[t][1]) else f'sdiv({a}, {b}, {INT[t][0]})', t
        if op == '%':
            return lines, f'urem({a}, {b})' if not (t in INT and INT[t][1]) else f'srem({a}, {b}, {INT[t][0]})', t
        if op in ('<<', '>>'):
            return lines, self.shift(a, op, b, t), t
        if op in ('+', '-', '*'):
            return lines, self.mask(f'{a} {op} {b}', t), t
        if op in ('&', '|', '^'):
            return lines, f'({a} {op} {b})', t
        self.refuse(e, f'operator {op}')

    def float_lit(self, v, t):
        """A float literal's value: an f32 literal is the f32 nearest its decimal text, as rustc reads it."""
        import struct
        if t == 'f32':
            try:
                v = struct.unpack('<f', struct.pack('<f', v))[0]
            except OverflowError:
                v = float('inf')
        return repr(v) if v != float('inf') else 'float("inf")'

    def fop(self, a, op, b, t):
        """IEEE arithmetic of type t: computed in double and rounded once to f32 (exact for + - * / of f32s)."""
        code = {'/': f'fdiv({a}, {b})', '%': f'frem({a}, {b})'}.get(op, f'({a} {op} {b})')
        return f'f32r({code})' if t == 'f32' else code

    def shift(self, a, op, b, t):
        """Rust's shift without overflow checks: the amount is taken modulo the left operand's width."""
        t = t if t in INT else 'u32'
        bits = INT[t][0]
        amount = f'(({b}) & {bits - 1})'
        if op == '<<':
            return self.mask(f'{a} << {amount}', t)
        return f'({a} >> {amount})'

    def e_unary(self, e, scope, expect):
        if e.op == '*':
            pre, code, t = self.expr(e.expr, scope, None)
            return pre, f'deref({code})', unwrap_ref(t) if isinstance(t, tuple) and t[0] == 'ref' else t
        pre, code, t = self.expr(e.expr, scope, expect)
        if e.op == '!':
            if t == 'bool':
                return pre, f'(not {code})', 'bool'
            if t not in INT:
                return pre, f'bnot({code})', t
            return pre, self.mask(f'~{code}', t), t
        if e.op == '-':
            if not self.first_pass and t in INT and not INT[t][1]:
                self.refuse(e, f'- of an unsigned {t} (rustc rejects it)')
            if t in FLOAT:
                return pre, f'(-{code})', t
            if t == 'int':
                return pre, f'(-{code})', 'int'
            return pre, self.mask(f'-{code}', t), t
        self.refuse(e, f'unary {e.op}')

    def e_cast(self, e, scope, expect):
        if e.ty[0] == 'ptr':
            # `record as *const T as usize`: an L1 record's address, the only pointer form in the subset.
            pre, code, t = self.expr(e.expr, scope, None)
            if not (isinstance(unwrap_ref(t), tuple) and unwrap_ref(t)[0] == 'lref'):
                self.refuse(e, 'a pointer cast of something other than an L1 record')
            return pre, code, ('ptr', unwrap_ref(t))
        target = self.type_of(self.cur_module, e.ty, self.cur_generics)
        pre, code, t = self.expr(e.expr, scope, None)
        if isinstance(t, tuple) and t[0] == 'ptr':
            if target not in ('usize', 'u32'):
                self.refuse(e, 'a pointer cast to other than usize')
            return pre, f'{code}.addr', target
        t = unwrap_ref(t)
        if target in INT:
            bits, signed = INT[target]
            if t in FLOAT:
                return pre, f'f2i({code}, {bits}, {signed})', target
            if t == 'bool':
                return pre, f'int({code})', target
            if isinstance(t, tuple) and t[0] == 'enum':
                return pre, f'({code}).d', target
            if signed:
                return pre, f'sx{bits}({code})', target
            return pre, f'(({code}) & {M[bits]:#x})', target
        if target in FLOAT:
            return pre, f'f32r(tofloat({code}))' if target == 'f32' else f'tofloat({code})', target
        self.refuse(e, f'a cast to {e.ty}')

    def e_ref(self, e, scope, expect):
        inner = e.expr
        if e.mut and inner.kind == 'path' and len(inner.segments) == 1:
            entry = scope.get(inner.segments[0])
            if entry and entry[0] != 'FN':
                t = entry[1]
                if t in INT or t in FLOAT or t == 'bool':
                    self.refuse(e, '&mut of a scalar local is outside the subset')
        if e.mut and inner.kind == 'index':
            pre1, base, bt = self.expr(inner.expr, scope, None)
            pre2, idx, _ = self.expr(inner.index, scope, 'usize')
            lines, (base, idx) = self.seq([(pre1, base), (pre2, idx)])
            et = unwrap_ref(bt)[1] if isinstance(unwrap_ref(bt), tuple) and unwrap_ref(bt)[0] in ('array', 'slice') else None
            if et in INT or et in FLOAT or et == 'bool':
                return lines, f'PlaceRef({base}, {idx})', ('ref', True, et)
            return lines, f'{base}[{idx}]', ('ref', True, et)
        pre, code, t = self.expr(inner, scope, unwrap_ref(expect) if expect else None)
        return pre, code, ('ref', e.mut, t)

    # Paths: locals, constants, statics, enum variants, unit structs, functions as values.
    def e_path(self, e, scope, expect):
        segs = e.segments
        if len(segs) == 1:
            entry = scope.get(segs[0])
            if entry is not None:
                if entry[0] == 'FN':
                    return [], self.fn_value(entry[1], e), ('fn', entry[1])
                self.note_int_use(entry[0], expect)
                return [], entry[0], entry[1]
        target = self.resolve_path(segs, scope)
        if target is None and segs[0] == 'Self' and self.cur_owner is not None:
            target = self.crate.resolve_in(self.cur_owner, segs[1:])
        if isinstance(target, Item):
            if target.kind == 'const':
                v = self.const_value(target)
                return [], self.global_value(v), self.type_of(target.module, target.node.ty, self.impl_generics(target))
            if target.kind == 'static':
                return [], self.static_ref(target), self.type_of(target.module, target.node.ty)
            if target.kind == 'fn':
                return [], self.fn_value(target, e), ('fn', target)
            if target.kind == 'struct' and target.node.fields == []:
                cls = self.struct_class(target)
                return [], f'{cls}()', ('struct', target)
        if isinstance(target, tuple):
            if target[0] == 'variant':
                enum, name = target[1], target[2]
                return [], self.variant_value(enum, name, e), ('enum', enum)
            if target == ('prim', 'None'):
                targs = getattr(e, 'targs', None) or []
                it = self.type_of(self.cur_module, targs[0], self.cur_generics) if targs else None
                if it is None and isinstance(expect, tuple) and expect[0] == 'opt':
                    it = expect[1]
                return [], 'NONE', ('opt', it)
            if target[0] == 'prim':
                head = target[1].replace('core::', '').split('::')[0]
                return [], self.prim_value(target[1], e), head if head in INT or head in FLOAT else None
        if isinstance(target, Item) and target.kind == 'fn':
            return [], self.fn_value(target, e), ('fn', target)
        self.refuse(e, f'unresolved path {"::".join(segs)}')

    def prim_value(self, fq, e):
        table = {'f32::to_bits': 'f32_to_bits', 'u32::MAX': '0xffffffff', 'core::f32::INFINITY': 'float("inf")',
                 'f32::INFINITY': 'float("inf")', 'f32::NEG_INFINITY': 'float("-inf")',
                 'core::sync::atomic::Ordering::Relaxed': 'None', 'Ordering::Relaxed': 'None', 'Relaxed': 'None',
                 'f32::MAX': '3.4028234663852886e+38', 'f32::MIN': '-3.4028234663852886e+38',
                 'u16::MAX': '0xffff', 'u8::MAX': '0xff', 'i32::MAX': '0x7fffffff', 'i32::MIN': '(-0x80000000)',
                 'u64::MAX': '0xffffffffffffffff', 'usize::MAX': '0xffffffff'}
        if fq in table:
            return table[fq]
        mm = re.fullmatch(r'(\w+)::(MIN|MAX|BITS)', fq)
        if mm and mm[1] in INT:
            bits, signed = INT[mm[1]]
            if mm[2] == 'BITS':
                return str(bits)
            if mm[2] == 'MIN':
                return f'({-(1 << (bits - 1))})' if signed else '0'
            return str((1 << (bits - 1)) - 1 if signed else (1 << bits) - 1)
        self.refuse(e, f'{fq} is outside the subset')

    def variant_value(self, enum, name, e):
        key = (enum.fq, name)
        if key not in self.globals:
            d = 0
            for i, (vname, fields, value, _) in enumerate(enum.node.variants):
                if value is not None:
                    d = self.eval_const_expr(value, e, enum.module)
                if vname == name:
                    break
                d += 1
            self.globals[key] = self.global_value(EnumVal(enum.node.name, name, d))
        return self.globals[key]

    def static_ref(self, item):
        ty = item.node.ty
        atomic = ty[0] == 'path' and ty[1][-1] in ('AtomicU32', 'AtomicBool')
        array = ty[0] == 'array' and ty[1][0] == 'path' and ty[1][1][-1] in ('AtomicU32', 'AtomicBool')
        if not (atomic or array):
            return self.global_value(self.const_value(item))
        if item not in self.statics:
            self.statics[item] = len(self.statics)
            v = item.node.value
            def init_of(n):
                if n.kind == 'const_block':
                    n = n.body.tail
                if n.kind == 'call' and n.func.kind == 'path' and n.func.segments[-1] == 'new' and len(n.args) == 1:
                    return self.eval_const_expr(n.args[0], n, item.module)
                self.refuse(n, 'a static initializer outside the subset')
            if atomic:
                self.static_init.append(init_of(v))
            else:
                if v.kind != 'array_repeat':
                    self.refuse(v, 'a static array initializer outside the subset')
                self.static_init.append([init_of(v.value)] * self.const_int(v.count, v))
        if atomic:
            return f'PlaceRef(T.st, {self.statics[item]})'
        return f'T.st[{self.statics[item]}]'

    def fn_value(self, item, e):
        prim = self.primitive(item)
        if prim:
            if prim == 'float':
                return 'float_unk'
            self.refuse(e, f'{item.fq} as a value')
        fn = self.fn_name(item)
        if fn.effect:
            return f'GenFn({fn.name}, T)'
        return f'partial_t({fn.name}, T)'

    def struct_class(self, item):
        if item not in self.struct_classes:
            name = self.fresh('S_' + item.node.name)
            fields = [f[0] if not item.node.tuple else f'_{f[0]}' for f in item.node.fields]
            self.env[name] = type(name, (Struct,), {'__slots__': tuple(fields)})
            self.struct_classes[item] = name
        return self.struct_classes[item]

    def default_value(self, item, node):
        """#[derive(Default)]: every field its type's default."""
        if not any('Default' in text for text, _, _ in item.node.attrs if text.startswith('derive')):
            self.refuse(node, f'{item.node.name}::default without #[derive(Default)]')
        cls = self.env[self.struct_class(item)]
        o = object.__new__(cls)
        for fname, fty, _, _ in item.node.fields:
            setattr(o, fname, self.default_of(self.type_of(item.module, fty), node))
        return o

    def default_of(self, t, node):
        if t in INT:
            return 0
        if t in FLOAT:
            return 0.0
        if t == 'bool':
            return False
        if isinstance(t, tuple):
            if t[0] == 'array':
                return [self.default_of(t[1], node) for _ in range(self.const_int(t[2], node))]
            if t[0] == 'struct':
                return self.default_value(t[1], node)
            if t[0] == 'opt':
                return NONE
        self.refuse(node, f'a default of {t}')

    def e_struct_lit(self, e, scope, expect):
        target = self.crate.resolve(self.cur_module, e.segs, ns='type')
        if target is None and e.segs[0] == 'Self' and self.cur_owner is not None:
            target = self.cur_owner if len(e.segs) == 1 else self.crate.resolve_in(self.cur_owner, e.segs[1:])
        if isinstance(target, tuple) and target[0] == 'variant':
            enum, name = target[1], target[2]
            d = None
            parts = []
            names = []
            vfields = next((v[1] for v in enum.node.variants if v[0] == name), None) or []
            ftypes = {f: self.type_of(enum.module, ft) for f, ft in vfields}
            for fname, value in e.fields:
                if fname not in ftypes:
                    self.refuse(e, f'no field {fname} in {enum.node.name}::{name}')
                pre, code, _ = self.expr(value, scope, ftypes[fname])
                parts.append((pre, code))
                names.append(fname)
            lines, codes = self.seq(parts)
            fields = '{' + ', '.join(f'{n!r}: {c}' for n, c in zip(names, codes)) + '}'
            idx = next(i for i, v in enumerate(enum.node.variants) if v[0] == name)
            return lines, f'EnumVal({enum.node.name!r}, {name!r}, {idx}, {fields})', ('enum', enum)
        if not isinstance(target, Item) or target.kind != 'struct':
            self.refuse(e, f'struct literal of {"::".join(e.segs)}')
        cls = self.struct_class(target)
        ftypes = {f[0]: self.type_of(target.module, f[1], {'Self': ('struct', target)}) for f in target.node.fields}
        parts, names = [], []
        for fname, value in e.fields:
            if fname not in ftypes:
                self.refuse(e, f'no field {fname}')
            pre, code, vt = self.expr(value, scope, ftypes[fname])
            if not self.first_pass and ftypes[fname] in INT and vt in INT and vt != ftypes[fname]:
                self.refuse(value, f'a {vt} value for field {fname} of type {ftypes[fname]} (rustc rejects it)')
            parts.append((pre, self.copy_code(code, value)))
            names.append(fname)
        base_code = None
        if e.base is not None:
            pre, base_code, _ = self.expr(e.base, scope, ('struct', target))
            parts.append((pre, base_code))
        lines, codes = self.seq(parts)
        if e.base is not None:
            base_code = codes.pop()
        tmp = self.fresh('o')
        if base_code is not None:
            lines.append(f'{tmp} = cp({base_code})')
        else:
            lines.append(f'{tmp} = object.__new__({cls})')
            missing = set(ftypes) - set(names)
            if missing:
                self.refuse(e, f'missing fields {sorted(missing)}')
        for n, c in zip(names, codes):
            lines.append(f'{tmp}.{n} = {c}')
        return lines, tmp, ('struct', target)

    def e_field(self, e, scope, expect):
        pre, base, bt = self.expr(e.expr, scope, None)
        t = unwrap_ref(bt)
        if isinstance(t, tuple) and t[0] == 'lref':
            item = t[1]
            fields, _ = self.layout(item, e)
            if e.name not in fields:
                self.refuse(e, f'no field {e.name} in {item.fq}')
            off, ft = fields[e.name]
            return pre, f'LRef({base}.addr + {off}, {self.lay_code(ft, e)})', self.lref_type(ft)
        if isinstance(t, tuple) and t[0] == 'struct':
            item = t[1]
            ftypes = {f[0]: f[1] for f in item.node.fields}
            if e.name not in ftypes:
                self.refuse(e, f'no field {e.name} in {item.node.name}')
            return pre, f'{base}.{e.name}', self.type_of(item.module, ftypes[e.name], {'Self': ('struct', item)})
        if t is None or (isinstance(t, tuple) and t[0] in ('unknown', 'generic')):
            return pre, f'{base}.{e.name}', None
        self.refuse(e, f'field {e.name} of {t}')

    def e_tuple_field(self, e, scope, expect):
        pre, base, bt = self.expr(e.expr, scope, None)
        t = unwrap_ref(bt)
        if isinstance(t, tuple) and t[0] == 'tuple':
            return pre, f'{base}[{e.index}]', t[1][e.index]
        if isinstance(t, tuple) and t[0] == 'struct' and t[1].node.tuple:
            item = t[1]
            return pre, f'{base}._{e.index}', self.type_of(item.module, item.node.fields[e.index][1])
        return pre, f'{base}[{e.index}]', None

    def e_index(self, e, scope, expect):
        pre1, base, bt = self.expr(e.expr, scope, None)
        t = unwrap_ref(bt)
        if e.index.kind == 'range':
            pre2, rng, _ = self.range_open(e.index, scope) if (e.index.lo is None or e.index.hi is None) else \
                self.e_range_slice(e.index, scope)
            lines, (base, rng) = self.seq([(pre1, base), (pre2, rng)])
            return lines, f'subslice({base}, {rng})', ('slice', t[1] if isinstance(t, tuple) and len(t) > 1 else None)
        pre2, idx, _ = self.expr(e.index, scope, 'usize')
        lines, (base, idx) = self.seq([(pre1, base), (pre2, idx)])
        if isinstance(t, tuple) and t[0] == 'lref':
            return lines, f'lindex({base}, {idx})', self.lref_type(t[1][1]) if False else self.lref_elem(t)
        et = t[1] if isinstance(t, tuple) and t[0] in ('array', 'slice') else None
        return lines, f'{base}[{idx}]', et

    def e_range_slice(self, e, scope):
        pre1, lo, _ = self.expr(e.lo, scope, 'usize')
        pre2, hi, _ = self.expr(e.hi, scope, 'usize')
        lines, (lo, hi) = self.seq([(pre1, lo), (pre2, hi)])
        return lines, f'slice({lo}, ({hi}){" + 1" if e.inclusive else ""})', None

    # L1 records (hw::at): types and layouts.
    def lay_code(self, t, node):
        key = repr(t)
        if key not in self.globals:
            self.globals[key] = self.global_value(self.lay(t, node))
        return self.globals[key]

    def lay(self, t, node):
        """A layout descriptor: ('word', bits) for a Vol<int>, ('rec', item), ('arr', elem_lay, n, elem_size)."""
        if isinstance(t, tuple) and t[0] == 'vol':
            if t[1] in INT:
                return ('word', INT[t[1]][0])
            if t[1] in FLOAT:
                return ('word', 32)
        if isinstance(t, tuple) and t[0] in ('struct', 'lref'):
            return ('rec', t[1])
        if isinstance(t, tuple) and t[0] == 'array':
            n = self.const_int(t[2], node) if isinstance(t[2], Node) else t[2]
            return ('arr', self.lay(t[1], node), n, self.size_of(t[1], node))
        self.refuse(node, f'an L1 record field of type {t}')

    def lref_type(self, t):
        if isinstance(t, tuple) and t[0] in ('struct', 'lref'):
            return ('lref', t[1])
        return ('lfield', t)

    def lref_elem(self, t):
        ft = t[1] if t[0] == 'lfield' else None
        if isinstance(ft, tuple) and ft[0] == 'array':
            return self.lref_type(ft[1])
        return None

    # Control flow.
    def e_block(self, e, scope, expect, stmt=False):
        lines, code, t = self.block(e, scope, expect)
        return lines, code, t

    def e_unsafe(self, e, scope, expect, stmt=False):
        self.refuse(e, 'unsafe outside the trusted layer (hw.rs)')

    def e_const_block(self, e, scope, expect, stmt=False):
        return [], 'None', 'unit'  # compile-time assertions: rustc's

    def e_if(self, e, scope, expect, stmt=False):
        result = None if stmt else self.fresh('if')
        inner = Scope(scope)
        lines, test = self.cond(e.cond, inner)
        lines.append(f'if {test}:')
        body, code, t = self.block(e.then, inner, expect)
        if result:
            body.append(f'{result} = {code}')
        lines += ['    ' + x for x in body] or ['    pass']
        if e.other is not None:
            if e.other.kind == 'if':
                other, ocode, t2 = self.e_if(e.other, scope, expect, stmt)
            else:
                other, ocode, t2 = self.block(e.other, Scope(scope), expect)
            if result:
                other = other + [f'{result} = {ocode}']
            lines += ['else:'] + (['    ' + x for x in other] or ['    pass'])
            if t in (None, 'never'):
                t = t2
        elif result:
            lines += ['else:', f'    {result} = None']
        return lines, result or 'None', t

    def cond(self, conds, scope):
        """A condition list (`let` chains): (lines, test code); bindings go into scope via walrus temporaries."""
        if len(conds) == 1 and conds[0][0] == 'expr':
            pre, code, ct = self.expr(conds[0][1], scope, 'bool')
            if not self.first_pass and (ct in INT):
                self.refuse(conds[0][1], f'a condition of type {ct} (rustc rejects it)')
            return pre, self.truth(code)
        lines, tests = [], []
        for c in conds:
            if c[0] == 'expr':
                pre, code, _ = self.expr(c[1], scope, 'bool')
                if pre:
                    self.refuse(c[1], 'a let chain condition that needs statements')
                tests.append(self.truth(code))
            else:
                _, pat, value = c
                pre, code, t = self.expr(value, scope, None)
                if pre:
                    if tests:
                        self.refuse(value, 'a let chain value that needs statements')
                    lines += pre
                tmp = self.fresh('m')
                test, binds = self.pattern_test(pat, tmp, t, scope)
                binding = ''.join(f'({b.split(" = ", 1)[0]} := {b.split(" = ", 1)[1]}) is None or ' for b in binds)
                tests.append(f'(({tmp} := {code}) is not None or True) and {test} and ({binding}True)')
        return lines, ' and '.join(f'({t})' for t in tests)

    def truth(self, code):
        return f'truth({code})' if not code.startswith('(') or ' == ' not in code and ' != ' not in code and \
            ' < ' not in code and ' > ' not in code and ' <= ' not in code and ' >= ' not in code and \
            'not ' not in code and ' and ' not in code and ' or ' not in code else code

    def e_match(self, e, scope, expect, stmt=False):
        pre, code, t = self.expr(e.expr, scope, None)
        tmp = self.fresh('mx')
        result = None if stmt else self.fresh('mr')
        lines = pre + [f'{tmp} = {code}']
        ty = None
        first = True
        for pat, guard, body, _ in e.arms:
            inner = Scope(scope)
            test, binds = self.pattern_test(pat, tmp, t, inner)
            if guard is not None:
                gpre, gcode, _ = self.expr(guard, inner, 'bool')
                if gpre:
                    self.refuse(guard, 'a match guard that needs statements')
                if binds:
                    binding = ''.join(f'({b.split(" = ", 1)[0]} := {b.split(" = ", 1)[1]}) is None or ' for b in binds)
                    test = f'{test} and ({binding}True) and {gcode}'
                    binds = []
                else:
                    test = f'{test} and {gcode}'
            lines.append(f'{"if" if first else "elif"} {test}:')
            first = False
            bpre, bcode, bt = self.expr(body, inner, expect, stmt=stmt)
            blines = binds + bpre
            if result:
                blines.append(f'{result} = {bcode}')
            elif bcode not in ('None', '') and not re.fullmatch(r'[A-Za-z_]\w*', bcode):
                blines.append(bcode)
            lines += ['    ' + x for x in blines] or ['    pass']
            if ty in (None, 'never', 'unit') and bt not in (None, 'never'):
                ty = bt
        lines += ['else:', f'    raise MatchError({self.site(e)})']
        return lines, result or 'None', ty

    def e_while(self, e, scope, expect, stmt=False):
        if self.is_spin(e):
            return self.spin(e, scope), 'None', 'unit'
        inner = Scope(scope)
        test_lines, test = self.cond(e.cond, inner)
        body, _, _ = self.block(e.body, inner, None)
        n, count = self.trip_counter(e)
        if test_lines:
            return [f'{n} = 0', 'while True:'] + ['    ' + x for x in test_lines] + [f'    if not ({test}): break'] + \
                ['    ' + count] + ['    ' + x for x in body], 'None', 'unit'
        return [f'{n} = 0', f'while {test}:', '    ' + count] + ['    ' + x for x in body], 'None', 'unit'

    def trip_counter(self, e):
        """A while or loop's trip count, checked against rs_rt.MAX_TRIPS (a loop that never ends hangs the tile)."""
        n = self.fresh('trips')
        return n, f'{n} += 1; check_trips({n}, {self.site(e)})'

    def spin(self, e, scope):
        """A wait loop: the condition, read without yielding (peek), handed to the engine to block on."""
        saved, self.peek_mode = self.peek_mode, True
        try:
            pre, code, _ = self.expr(e.cond[0][1], scope, 'bool')
        finally:
            self.peek_mode = saved
        if pre:
            self.refuse(e, 'a wait loop whose condition needs statements')
        fenced = bool(e.body.stmts)
        return [f'yield ("spin", lambda: {code}, {self.site(e)}, {fenced})']

    def e_loop(self, e, scope, expect, stmt=False):
        if not e.body.stmts and e.body.tail is None:
            # `loop {}`: the firmware stops this tile here on purpose (BRISC spins forever).
            return [f'raise FirmwareError({self.site(e)}, "the tile stops (an empty loop)")'], 'None', 'never'
        saved, self.loop_result = getattr(self, 'loop_result', None), self.fresh('brk')
        saved_t, self.loop_type = getattr(self, 'loop_type', None), [expect]
        body, _, _ = self.block(e.body, Scope(scope), None)
        result, self.loop_result = self.loop_result, saved
        t, self.loop_type = self.loop_type[0], saved_t
        n, count = self.trip_counter(e)
        return [f'{result} = None', f'{n} = 0', 'while True:', '    ' + count] + ['    ' + x for x in body], result, t

    def e_break(self, e, scope, expect):
        if e.value is not None:
            lt = getattr(self, 'loop_type', None)
            pre, code, t = self.expr(e.value, scope, lt[0] if lt else None)
            if lt is not None and lt[0] in (None, 'int') and t not in (None, 'never'):
                lt[0] = t
            return pre + [f'{self.loop_result} = {code}', 'break'], 'None', 'never'
        return ['break'], 'None', 'never'

    def e_continue(self, e, scope, expect):
        return ['continue'], 'None', 'never'

    def e_return(self, e, scope, expect):
        if e.value is None:
            return ['return'], 'None', 'never'
        pre, code, _ = self.expr(e.value, scope, self.cur_ret)
        return pre + [f'return {code}'], 'None', 'never'

    def e_for(self, e, scope, expect, stmt=False):
        pre, it, t = self.iterable(e.iter, scope)
        inner = Scope(scope)
        var = self.fresh('it')
        et = t[1] if isinstance(t, tuple) and t[0] in ('range', 'iter') else None
        binds = self.bind(e.pat, var, et, inner)
        body, _, _ = self.block(e.body, inner, None)
        return pre + [f'for {var} in {it}:'] + ['    ' + x for x in binds + body] + (['    pass'] if not body and not binds else []), 'None', 'unit'

    def iterable(self, e, scope):
        pre, code, t = self.expr(e, scope, None)
        tt = unwrap_ref(t)
        if isinstance(tt, tuple) and tt[0] in ('range', 'iter'):
            return pre, code, tt
        if isinstance(t, tuple) and t[0] == 'ref' and isinstance(tt, tuple) and tt[0] in ('array', 'slice'):
            if t[1]:
                return pre, f'iter_mut({code})', ('iter', ('ref', True, tt[1]))
            return pre, code, ('iter', tt[1])
        if isinstance(tt, tuple) and tt[0] in ('array', 'slice'):
            return pre, code, ('iter', tt[1])
        if isinstance(tt, tuple) and tt[0] in ('lfield', 'lref'):
            return pre, f'liter({code})', ('iter', self.lref_elem(tt))
        return pre, f'liter_any({code})', ('iter', None)

    def e_assign(self, e, scope, expect):
        target = e.target
        op = e.op
        if target.kind == 'path' and len(target.segments) == 1:
            entry = scope.get(target.segments[0])
            if entry is None:
                self.refuse(e, f'assignment to {target.segments[0]}')
            if self.captured(scope, target.segments[0]):
                self.refuse(e, f'a closure that assigns its captured variable {target.segments[0]}')
            py, t = entry[0], entry[1]
            if entry[0] != 'FN' and len(entry) > 2 and entry[2] is False and not target.segments[0].startswith('$'):
                self.refuse(e, f'assignment to {target.segments[0]}, which is not mut (rustc rejects it)')
            pre, code, vt = self.expr(e.value, scope, t)
            if op not in ('<<=', '>>='):
                self.note_int_use(py, vt)
            if op == '=':
                return pre + [f'{py} = {self.copy_code(code, e.value)}'], 'None', 'unit'
            return pre + [f'{py} = {self.compound(py, op, code, t or vt, e)}'], 'None', 'unit'
        if target.kind == 'unary' and target.op == '*':
            pre1, ref, rt = self.expr(target.expr, scope, None)
            t = unwrap_ref(rt)
            pre2, code, _ = self.expr(e.value, scope, t)
            lines, (ref, code) = self.seq([(pre1, ref), (pre2, code)])
            if op == '=':
                return lines + [f'assign_deref({ref}, {code})'], 'None', 'unit'
            return lines + [f'assign_deref({ref}, {self.compound(f"deref({ref})", op, code, t, e)})'], 'None', 'unit'
        if target.kind == 'field':
            pre1, base, bt = self.expr(target.expr, scope, None)
            ft = None
            bt = unwrap_ref(bt)
            if isinstance(bt, tuple) and bt[0] == 'struct':
                ftypes = {f[0]: f[1] for f in bt[1].node.fields}
                ft = self.type_of(bt[1].module, ftypes.get(target.name), {'Self': bt}) if target.name in ftypes else None
            pre2, code, _ = self.expr(e.value, scope, ft)
            lines, (base, code) = self.seq([(pre1, base), (pre2, code)])
            if op == '=':
                return lines + [f'{base}.{target.name} = {self.copy_code(code, e.value)}'], 'None', 'unit'
            return lines + [f'{base}.{target.name} = {self.compound(f"{base}.{target.name}", op, code, ft, e)}'], 'None', 'unit'
        if target.kind == 'index':
            pre1, base, bt = self.expr(target.expr, scope, None)
            pre2, idx, _ = self.expr(target.index, scope, 'usize')
            et = unwrap_ref(bt)[1] if isinstance(unwrap_ref(bt), tuple) and unwrap_ref(bt)[0] in ('array', 'slice') else None
            pre3, code, _ = self.expr(e.value, scope, et)
            lines, (base, idx, code) = self.seq([(pre1, base), (pre2, idx), (pre3, code)])
            if op == '=':
                return lines + [f'{base}[{idx}] = {self.copy_code(code, e.value)}'], 'None', 'unit'
            return lines + [f'{base}[{idx}] = {self.compound(f"{base}[{idx}]", op, code, et, e)}'], 'None', 'unit'
        if target.kind == 'tuple' and op == '=':
            pre, code, _ = self.expr(e.value, scope, None)
            tmp = self.fresh('d')
            lines = pre + [f'{tmp} = {code}']
            for i, sub in enumerate(target.elems):
                holder = self.fresh('de')
                scope.names['$' + holder] = (f'{tmp}[{i}]', None, False)
                value = Node('path', e.path, e.line, segments=['$' + holder], targs=[])
                more, _, _ = self.e_assign(Node('assign', e.path, e.line, op='=', target=sub, value=value), scope, None)
                lines += more
            return lines, 'None', 'unit'
        if target.kind == 'tuple_field':
            self.refuse(e, 'assignment to a tuple field')
        self.refuse(e, f'assignment to {target.kind}')

    def compound(self, cur, op, code, t, node):
        bop = op[:-1]
        if t in FLOAT:
            return self.fop(cur, bop, code, t)
        signed = t in INT and INT[t][1]
        if bop == '/':
            return f'sdiv({cur}, {code}, {INT[t][0]})' if signed else f'udiv({cur}, {code})'
        if bop == '%':
            return f'srem({cur}, {code}, {INT[t][0]})' if signed else f'urem({cur}, {code})'
        if bop in ('<<', '>>'):
            return self.shift(cur, bop, code, t)
        if bop in ('+', '-', '*'):
            return self.mask(f'{cur} {bop} {code}', t if t in INT else 'u32')
        return f'({cur} {bop} {code})'

    def note_int_use(self, py, t):
        """A use of an untyped integer local where type t is expected: its type, if it is the first."""
        key = getattr(self, 'int_local_key', {}).get(py)
        if key is not None and t in INT:
            self.hint_log.setdefault(key, t)

    def captured(self, scope, name):
        """Is name a variable a closure enclosing this scope captured (rather than its own)?"""
        bounds = getattr(self, 'closure_bounds', ())
        s = scope
        while s is not None:
            if name in s.names:
                return False
            if s in bounds and s.parent is not None and s.parent.get(name) is not None:
                return True
            s = s.parent
        return False

    def e_closure(self, e, scope, expect):
        name = self.fresh('cl')
        inner = Scope(scope)
        if not hasattr(self, 'closure_bounds'):
            self.closure_bounds = []
        self.closure_bounds.append(inner)
        params = []
        binds = []
        hint = self.closure_hints.pop(id(e), None)
        for k, (pat, ty) in enumerate(e.params):
            t = self.type_of(self.cur_module, ty, self.cur_generics) if ty else None
            if t is None and hint is not None and k < len(hint):
                # An untyped parameter of a closure passed to an adapter: the element type rustc infers.
                t = hint[k]
                if pat.kind == 'p_ref' and t is not None:
                    t = ('ref', False, t)
            py = self.fresh('p')
            params.append(py)
            binds += self.bind(pat, py, t, inner)
        saved_ret = self.cur_ret
        self.cur_ret = None
        try:
            pre, code, t = self.expr(e.body, inner, None)
        finally:
            self.closure_bounds.pop()
        self.cur_ret = saved_ret
        body = binds + pre + [f'return {code}']
        effect = any('yield' in x for x in body)
        lines = [f'def {name}({", ".join(params)}):'] + ['    ' + x for x in body]
        if effect:
            return lines, f'GenClosure({name})', ('closure', t, True)
        return lines, name, ('closure', t, False)

    def e_macro(self, e, scope, expect, stmt=False):
        name = e.segs[-1]
        kind = MACROS.get(name)
        if kind is None:
            self.refuse(e, f'macro {name}! is outside the subset')
        if kind == 'tensix':
            return [], 'None', 'unit'
        if kind == 'cfg_flag':
            text = ' '.join(t[1] for t in e.tokens[1:-1])
            mm = re.fullmatch(r'feature = "(\w+)"', text)
            if not mm:
                self.refuse(e, f'cfg!({text})')
            return [], repr(mm[1] in self.crate.features), 'bool'
        if kind == 'assert':
            # Outside a constant (`const _` items and `const { }` blocks are rustc's), assert! is a check that stops
            # the tile when it fails, as a panic would.
            p = rs_parse.parse_tokens(e.tokens[1:-1], e.path)
            cond = p.expr()
            pre, code, _ = self.expr(cond, scope, 'bool')
            return pre + [f'if not truth({code}): raise FirmwareError({self.site(e)}, "assert! failed (the tile '
                          f'would stop)")'], 'None', 'unit'
        if kind == 'offset_of':
            toks = [t for t in e.tokens[1:-1]]
            text = [t[1] for t in toks]
            comma = text.index(',')
            target = self.crate.resolve(self.cur_module, [x for x in text[:comma] if x != '::'])
            fields, _ = self.layout(target, e)
            return [], str(fields[text[comma + 1]][0]), 'usize'
        if kind == 'unroll8':
            toks = e.tokens[1:-1]
            ident = toks[0][1]
            assert toks[1][1] == '=>'
            p = rs_parse.parse_tokens(toks[2:], e.path)
            body = p.block()
            lines = []
            for i in range(8):
                inner = Scope(scope)
                py = self.fresh(ident)
                inner.names[ident] = (str(i), 'u32', False)
                pre, code, _ = self.block(body, inner, None)
                lines += pre
            return lines, 'None', 'unit'
        self.refuse(e, f'macro {name}!')

    # Calls.
    def args(self, e, scope, param_types):
        parts = []
        arg_types = []  # local: compiling an argument may compile another call's arguments
        for i, a in enumerate(e.args):
            pt = param_types[i] if i < len(param_types) else None
            pre, code, at = self.expr(a, scope, pt)
            if not self.first_pass and pt in INT and at in INT and pt != at:
                self.refuse(a, f'a {at} argument where {pt} is expected (rustc rejects it)')
            arg_types.append(at)
            parts.append((pre, self.copy_code(code, a) if not (isinstance(pt, tuple) and pt[0] == 'ref') else code))
        self.last_arg_types = arg_types
        return self.seq(parts)

    def e_call(self, e, scope, expect, stmt=False):
        f = e.func
        if f.kind != 'path':
            pre, code, t = self.expr(f, scope, None)
            lines, codes = self.args(e, scope, [])
            return pre + lines, self.gcall('call_value', f'{code}, {", ".join(codes)}'), None
        segs = f.segments
        if len(segs) == 1:
            entry = scope.get(segs[0])
            if entry is not None:
                if entry[0] == 'FN':
                    return self.call_item(entry[1], e, scope, expect, [], None)
                lines, codes = self.args(e, scope, [])
                return lines, self.gcall('call_value', f'{entry[0]}, {", ".join(codes)}'), \
                    entry[1][1] if isinstance(entry[1], tuple) and entry[1][0] == 'closure' else None
        target = self.resolve_path(segs, scope)
        if target is None and segs[0] == 'Self' and self.cur_owner is not None:
            target = self.crate.resolve_in(self.cur_owner, segs[1:])
        if target is None and len(segs) == 2:
            alias = self.resolve_path(segs[:1], scope, 'type')
            if isinstance(alias, Item) and alias.kind == 'type_alias' and alias.node.ty[0] == 'path':
                _, asegs, aargs, _ = alias.node.ty
                owner = self.crate.resolve(alias.module, asegs, ns='type')
                if isinstance(owner, Item) and segs[1] in owner.cache.get('impl', {}):
                    if alias.module is not self.cur_module:
                        self.refuse(e, 'a call through a type alias from another module')
                    saved, self.cur_module = self.cur_module, alias.module
                    try:
                        return self.call_item(owner.cache['impl'][segs[1]], e, scope, expect, aargs, None)
                    finally:
                        self.cur_module = saved
        if isinstance(target, Item) and target.kind == 'fn':
            return self.call_item(target, e, scope, expect, f.targs, None)
        if target is None and segs[-1] == 'default' and not e.args:
            owner = self.crate.resolve(self.cur_module, segs[:-1]) if len(segs) > 1 else None
            if segs[:-1] == ['Self']:
                owner = self.cur_owner
            if isinstance(owner, Item) and owner.kind == 'struct':
                return [], f'cp({self.global_value(self.default_value(owner, e))})', ('struct', owner)
        if isinstance(target, Item) and target.kind == 'struct' and target.node.tuple:
            cls = self.struct_class(target)
            lines, codes = self.args(e, scope, [self.type_of(target.module, fl[1]) for fl in target.node.fields])
            return lines, f'make_tuple_struct({cls}, {", ".join(codes)})', ('struct', target)
        if target == ('prim', 'Some'):
            pre, code, t = self.expr(e.args[0], scope, expect[1] if isinstance(expect, tuple) and expect[0] == 'opt' else None)
            return pre, f'Opt({code})', ('opt', t)
        if isinstance(target, tuple) and target[0] == 'prim':
            return self.call_prim(target[1], e, scope, expect, f.targs)
        self.refuse(e, f'call of {"::".join(segs)}')

    def call_prim(self, fq, e, scope, expect, targs):
        short = fq.replace('core::', '').replace('std::', '')
        if short == 'array::from_fn':
            for x in e.args:
                if x.kind == 'closure':
                    self.closure_hints[id(x)] = ['usize']
        lines, codes = self.args(e, scope, [None] * len(e.args))
        if short in ('array::from_fn',):
            n = None
            if isinstance(expect, tuple) and expect[0] == 'array':
                n = self.const_int(expect[2], e)
            if n is None:
                self.refuse(e, 'core::array::from_fn needs its array type')
            return lines, self.gcall('from_fn', f'{n}, {codes[0]}'), expect
        if short in ('mem::size_of', 'size_of'):
            t = self.type_of(self.cur_module, targs[0], self.cur_generics)
            return lines, str(self.size_of(t, e)), 'usize'
        if short in ('f32::from_bits',):
            return lines, f'f32_from_bits({codes[0]})', 'f32'
        if short in ('hint::spin_loop',):
            return lines, 'None', 'unit'
        if short.endswith('Default::default'):
            self.refuse(e, 'Default::default without a type')
        if short in ('mem::swap',):
            self.refuse(e, 'mem::swap')
        self.refuse(e, f'{fq} is outside the subset')

    def call_item(self, item, e, scope, expect, targs, recv):
        """A call of a crate function (recv: (lines, code, type) of a method receiver)."""
        self.cur_call_targs = targs
        node = item.node
        prim = self.primitive(item)
        generics = {}
        if item.owner is not None:
            generics['Self'] = self.self_type(item.owner)
        type_params = [g for g in node.generics if g[0] in ('type', 'const')]
        cg_codes = []
        for i, g in enumerate(type_params):
            if g[0] == 'type':
                if targs and i < len(targs):
                    generics[g[1]] = self.type_of(self.cur_module, targs[i], self.cur_generics)
                else:
                    generics[g[1]] = None
            else:
                if not targs or i >= len(targs):
                    # Inferred, as rustc does, from an argument whose type is an array of that length.
                    k = next((k for k, (_, ty, _) in enumerate(node.params) if ty[0] == 'array' and
                              ty[2].kind == 'path' and ty[2].segments == [g[1]]), None)
                    if k is None or k >= len(e.args):
                        self.refuse(e, f'a call of {item.fq} without its const argument {g[1]}')
                    cg_codes.append(('infer', k))
                    continue
                arg = targs[i]
                if arg[0] == 'const':
                    pre, code, _ = self.expr(arg[1], scope, None)
                    cg_codes.append(code)
                elif arg[0] == 'path':
                    pre, code, _ = self.e_path(Node('path', e.path, e.line, segments=arg[1], targs=[]), scope, None)
                    cg_codes.append(code)
                else:
                    self.refuse(e, 'a const argument')
        tparams = [g[1] for g in node.generics if g[0] == 'type']
        if tparams and any(generics.get(t) is None for t in tparams) and expect is not None and node.ret is not None:
            self.unify(node.ret, expect, generics, tparams)
        inst = {t: generics.get(t) for t in tparams} or None
        if inst and any(v is None for v in inst.values()) and not prim:
            self.refuse(e, f'a call of generic {item.fq} whose type parameters aren\'t known here')
        ptypes = [self.type_of(item.module, ty, generics) for _, ty, _ in node.params]
        if len(e.args) != len(node.params):
            self.refuse(e, f'{len(e.args)} arguments to {item.fq}, which takes {len(node.params)} (rustc rejects it)')
        for x, pt in zip(e.args, ptypes):
            if isinstance(pt, tuple) and pt[0] == 'ref' and pt[1] and x.kind == 'ref' and not x.mut:
                self.refuse(x, f'& where {item.fq} takes &mut (rustc rejects it)')
        for x, (_, ty, _) in zip(e.args, node.params):
            if x.kind == 'closure' and ty is not None and ty[0] == 'impl':
                self.closure_hints[id(x)] = [self.type_of(item.module, pt, generics) for pt in ty[1][0][2]]
        lines, codes = self.args(e, scope, ptypes)
        if any(isinstance(c, tuple) for c in cg_codes):
            if recv is not None:
                self.refuse(e, 'an inferred const argument in a method call')
            tmps = []
            for k, c in enumerate(codes):
                tmp = self.fresh('ca')
                lines.append(f'{tmp} = {c}')
                tmps.append(tmp)
            codes = tmps
            cg_codes = [f'len({codes[c[1]]})' if isinstance(c, tuple) else c for c in cg_codes]
        if recv is not None:
            rlines, rcode, _ = recv
            if rlines and lines:
                tmp = self.fresh('rv')
                rlines = rlines + [f'{tmp} = {rcode}']
                rcode = tmp
            lines = rlines + lines
            codes = [rcode] + codes
        ret = self.type_of(item.module, node.ret, generics)
        self.cur_call_targs = targs
        if prim:
            return self.primitive_call(prim, item, e, lines, codes, ret, generics, expect)
        if self.peek_mode:
            fn = self.fn_name(item, peek=True, inst=inst)
            return lines, f'{fn.name}(T{"".join(", " + c for c in cg_codes + codes)})', ret
        fn = self.fn_name(item, inst=inst)
        call = f'{fn.name}(T{"".join(", " + c for c in cg_codes + codes)})'
        if fn.effect:
            if not self.cur_effect:
                self.refuse(e, f'{item.fq} touches memory or the NoC, inside a constant or a pure closure')
            return lines, f'(yield from {call})', ret
        return lines, call, ret

    def unify(self, ast_t, t, generics, names):
        if ast_t[0] == 'path' and len(ast_t[1]) == 1 and ast_t[1][0] in names:
            generics[ast_t[1][0]] = t
            return
        if ast_t[0] == 'ref' and isinstance(t, tuple) and t[0] == 'ref':
            self.unify(ast_t[2], t[2], generics, names)

    def primitive_call(self, prim, item, e, lines, codes, ret, generics, expect):
        lines, code, t = self.primitive_code(prim, item, e, lines, codes, ret, generics, expect)
        # An argument with effects the primitive doesn't use still runs, first: `job.pack(..).wait()`'s receiver is
        # the work the wait waits for.
        dropped = [c for c in codes if 'yield' in c and c not in code]
        return lines, f'({", ".join(dropped)}, {code})[-1]' if dropped else code, t

    def primitive_code(self, prim, item, e, lines, codes, ret, generics, expect):
        name = item.fq.rsplit('::', 1)[1]
        s = self.site(e)
        if prim in ('tensix', 'tensix_body'):
            return lines, 'None', ret  # a typed Tensix value (a job, rows, queued work) is nothing to the replay
        if prim == 'matvec_bfp8':
            # A matvec job is its formats to the replay (blocks_dram's strip sizes and output layout, the footprints).
            return lines, "MatvecJob(EnumVal('Format', 'Bfp8', 6), 2)", ret
        if prim == 'matvec_bf16':
            return lines, f"MatvecJob(EnumVal('Format', 'Bf16', 5), 4 if {codes[1]}.name == 'Fp32' else 2)", ret
        if prim == 'matvec_weights':
            return lines, f'{codes[0]}.weights', ret
        if prim == 'matvec_begin':
            return lines, f'{codes[0]}.begin({codes[1]})', 'unit'
        if prim == 'token_groups':
            return lines, f'{codes[0]}.groups({codes[1]}, {codes[2]})', ret
        if prim == 'arena_enter':
            return lines, 'Placer()', ret
        if prim in ('place4', 'place2'):
            return lines, f'{codes[0]}.place({codes[1]}, {codes[2]}, {prim[-1]}, {s})', ret
        if prim == 'view_at':
            return lines, f'{codes[0]}.at({codes[1]}, {codes[2]})', ret
        if prim == 'view_all':
            return lines, f'{codes[0]}', ret
        if prim == 'view_addr':
            return lines, f'{codes[0]}.addr', 'u32'
        if prim == 'view_len':
            return lines, f'{codes[0]}.n', 'u32'
        if prim == 'encoder':
            return lines, 'UNK', 'u32'
        if prim == 'float':
            return lines, 'UNK', ret
        if prim == 'pure':
            if name == 'swizzle':
                return lines, f'(((({codes[0]}) << 2) | (({codes[0]}) >> 30)) & 0xffffffff)', 'u32'
        if prim == 'div':
            return lines, f'hw_div({codes[0]}, {codes[1]}, {s})', 'u32'
        if prim == 'rem':
            return lines, f'hw_rem({codes[0]}, {codes[1]}, {s})', 'u32'
        if prim == 'stop':
            return lines, f'(yield from T.stop({codes[0]}, {s}))', 'never'
        if prim == 'at':
            t = generics.get('T')
            if t is None and isinstance(expect, tuple) and expect[0] == 'ref':
                t = expect[2]
            if t is None and isinstance(self.cur_ret, tuple) and self.cur_ret[0] == 'ref':
                t = self.cur_ret[2]
            if not (isinstance(t, tuple) and t[0] in ('struct', 'lref')):
                self.refuse(e, f'hw::at of {t}: an L1 record type is needed')
            return lines, f'LRef({codes[0]}, {self.lay_code(t, e)})', ('lref', t[1])
        if self.peek_mode:
            if prim in ('rd32', 'rd16', 'rdf'):
                return lines, f'T.peek({codes[0]}, {2 if prim == "rd16" else 4}, {s})', 'u32'
            self.refuse(e, f'{item.fq} inside a wait loop condition (only reads may be there)')
        if not self.cur_effect:
            self.refuse(e, f'{item.fq} touches memory or the NoC, inside a constant or a pure closure')
        if prim == 'matvec_block':
            return lines, f'(yield from T.matvec_block({codes[0]}, {codes[1]}, {codes[2]}, {codes[3]}, {s}))', ret
        if prim == 'groups_block':
            return lines, f'(yield from T.groups_block({codes[0]}, {codes[1]}, {codes[2]}, {codes[3]}, {s}))', ret
        if prim in ('tensix_reads', 'tensix_writes'):
            view = codes[1] if prim == 'tensix_reads' else codes[2]
            return lines, f'(yield from T.tensix_access({view}, {prim == "tensix_writes"}, {s}))', ret
        if prim == 'rows_new':
            targs = self.cur_call_targs or []
            if len(targs) != 2:
                self.refuse(e, 'Rows::<T, N>::new() needs its type and length')
            if targs[1][0] == 'const':
                n_expr = targs[1][1]
            elif targs[1][0] == 'path':
                n_expr = Node('path', e.path, e.line, segments=targs[1][1], targs=[])
            else:
                self.refuse(e, 'a Rows length that is not a constant')
            n = self.const_int(n_expr, e)
            return lines, f'RowsBuf({n})', ('slice', self.type_of(self.cur_module, targs[0], self.cur_generics), 'rows')
        if prim == 'rows_push':
            return lines, f'{codes[0]}.push({codes[1]}, {s})', 'unit'
        if prim == 'rows_fill':
            return lines, f'(yield from rows_fill({codes[0]}, {codes[1]}, {codes[2]}, {s}))', 'unit'
        if prim in ('rd32_at', 'rd16_at'):
            size = 2 if prim == 'rd16_at' else 4
            if self.peek_mode:
                return lines, f'T.peek({codes[0]} + {size} * ({codes[1]}), {size}, {s})', 'u32'
            return lines, f'(yield from T.rd(({codes[0]} + {size} * ({codes[1]})) & 0xffffffff, {size}, {s}))', \
                'u16' if size == 2 else 'u32'
        if prim == 'wr32_at':
            return lines, f'(yield from T.wr(({codes[0]} + 4 * ({codes[1]})) & 0xffffffff, 4, {codes[2]}, {s}))', 'unit'
        if prim in ('rd32', 'rd16', 'rdf'):
            size = 2 if prim == 'rd16' else 4
            return lines, f'(yield from T.rd({codes[0]}, {size}, {s}))', 'f32' if prim == 'rdf' else ('u16' if size == 2 else 'u32')
        if prim in ('wr32', 'wr16', 'wrf'):
            size = 2 if prim == 'wr16' else 4
            return lines, f'(yield from T.wr({codes[0]}, {size}, {codes[1]}, {s}))', 'unit'
        if prim == 'fence':
            return lines, 'T.fence()', 'unit'
        if prim == 'fence_l1':
            return lines, f'(yield from T.fence_l1({s}))', 'unit'
        if prim == 'cfg':
            return lines, f'T.cfg({codes[0]}, {codes[1]}, {s})', 'unit'
        if prim == 'wall_clock':
            return lines, 'UNK', 'u32'  # timing: a branch on it is refused like one on data
        if prim == 'wait_reached':
            return lines, f'(yield from T.wait_reached({codes[0]}, {codes[1]}, {s}))', 'unit'
        if prim == 'wait_equal':
            return lines, f'(yield from T.wait_equal({codes[0]}, {codes[1]}, {s}))', 'unit'
        if prim == 'tensix_wait':
            return lines, f'(yield from T.tensix_wait({s}))', 'unit'
        if prim == 'tensix_wait_mask':
            return lines, f'(yield from T.tensix_wait({s}, {codes[0]}))', 'unit'
        if prim == 'tensix_wait_if':
            return lines, f'((yield from T.tensix_wait({s})) if {codes[1]} else None)', 'unit'
        if prim == 'tensix_wait_fence':
            return lines, f'((yield from T.tensix_wait({s})), T.fence())[1]', 'unit'
        if prim == 'view_get':
            return lines, f'(yield from T.rd(({codes[0]}.addr + 4 * ({codes[1]})) & 0xffffffff, 4, {s}))', 'f32'
        if prim == 'view_set':
            return lines, f'(yield from T.wr(({codes[0]}.addr + 4 * ({codes[1]})) & 0xffffffff, 4, {codes[2]}, {s}))', \
                'unit'
        self.refuse(e, f'{item.fq}: a trusted-layer function the checker has no primitive for')

    def e_method(self, e, scope, expect, stmt=False):
        name = e.name
        pre, recv, rt = self.expr(e.recv, scope, None)
        t = unwrap_ref(rt)
        s = self.site(e)
        # Methods of the crate's structs and enums.
        if isinstance(t, tuple) and t[0] in ('struct', 'enum'):
            item = t[1].cache['impl'].get(name)
            if item is not None:
                return self.call_item(item, e, scope, expect, e.targs or [], (pre, recv, rt))
        if isinstance(t, tuple) and t[0] == 'slice' and len(t) == 3 and name in ('push', 'fill'):
            rows = self.crate.resolve(self.crate.root, ['hw', 'Rows'], ns='type')
            return self.call_item(rows.cache['impl'][name], e, scope, expect, [], (pre, recv, rt))
        if isinstance(t, tuple) and t[0] == 'lref':
            item = t[1].cache['impl'].get(name)
            if item is not None:
                return self.call_item(item, e, scope, expect, e.targs or [], (pre, recv, rt))
        if isinstance(t, tuple) and t[0] == 'vol':
            t = ('lfield', t)
        hint = self.closure_param_types(name, t)
        if hint is not None:
            for x in e.args:
                if x.kind == 'closure':
                    self.closure_hints[id(x)] = hint
        lines, codes = self.args(e, scope, [None] * len(e.args))
        self.method_arg_types = list(self.last_arg_types)
        lines, allc = self.seq([(pre, recv), (lines, ', '.join(codes) if codes else '')])
        recv = allc[0]
        a = codes and allc[1]
        # Vol words and L1 fields.
        if isinstance(t, tuple) and t[0] == 'lfield':
            if name == 'get':
                if self.peek_mode:
                    return lines, f'T.lpeek({recv}, {s})', t[1][1] if isinstance(t[1], tuple) else None
                return lines, f'(yield from T.lget({recv}, {s}))', t[1][1] if isinstance(t[1], tuple) else None
            if self.peek_mode and name in ('set',):
                self.refuse(e, 'a store inside a wait loop condition')
            if name == 'set':
                return lines, f'(yield from T.lset({recv}, {a}, {s}))', 'unit'
            if name == 'addr':
                return lines, f'{recv}.addr', 'u32'
            if name in ('at', 'at_mut'):
                return lines, f'lindex({recv}, {a})', self.lref_elem(t)
            if name in ('iter', 'iter_mut'):
                return lines, f'liter({recv})', ('iter', self.lref_elem(t))
            if name == 'len':
                return lines, f'{recv}.lay[2]', 'usize'
        if isinstance(t, tuple) and t[0] == 'atomic':
            if name == 'load':
                return lines, f'{recv}.get()', 'u32' if t[1] == 'AtomicU32' else 'bool'
            if name == 'store':
                first = codes[0]
                return lines, f'{recv}.set({first})', 'unit'
            self.refuse(e, f'atomic {name}')
        if t is None and name in ('get', 'set', 'addr'):
            if self.peek_mode:
                if name != 'get':
                    self.refuse(e, f'.{name}() inside a wait loop condition')
                return lines, f'T.dpeek({recv}, {s})', None
            return lines, f'(yield from T.dmethod({recv}, {name!r}, [{", ".join(codes)}], {s}))', None
        return self.builtin_method(e, name, lines, recv, codes, t, rt, expect, s, scope)

    def closure_ret(self, k=0):
        """The return type of the closure passed as a method's argument k, if it is a closure literal."""
        at = self.method_arg_types[k] if k < len(self.method_arg_types) else None
        if isinstance(at, tuple) and at[0] == 'closure':
            return at[1]
        return None

    def closure_param_types(self, name, t):
        """The parameter types of a closure passed to method `name` of a receiver of type t (None: unknown)."""
        if not isinstance(t, tuple):
            return None
        if t[0] in ('range', 'iter', 'array', 'slice') and name in ('map', 'any', 'all'):
            et = t[1]
            return [unwrap_ref(et) if et is not None else None]
        if t[0] == 'opt' and name in ('map', 'map_or'):
            return [t[1]]
        return None

    def elem_type(self, t):
        """What iterating a value of type t yields."""
        if not isinstance(t, tuple):
            return None
        if t[0] in ('range', 'iter'):
            return t[1]
        mut = t[0] == 'ref' and t[1]
        tt = unwrap_ref(t)
        if not isinstance(tt, tuple):
            return None
        if tt[0] in ('array', 'slice'):
            return ('ref', True, tt[1]) if mut else tt[1]
        if tt[0] == 'lfield' and isinstance(tt[1], tuple) and tt[1][0] == 'array':
            return self.lref_type(tt[1][1])
        if tt[0] == 'vol':
            return None
        return None

    def builtin_method(self, e, name, lines, recv, codes, t, rt, expect, s, scope):
        a = codes
        intt = t if t in INT else ('u32' if t in (None, 'int') else t)
        simple = {
            'min': (f'min({recv}, {a[0] if a else ""})', t),
            'max': (f'max({recv}, {a[0] if a else ""})', t),
        }
        if name in simple and t in INT:
            return lines, simple[name][0], simple[name][1]
        if name in ('min', 'max') and len(a) == 1:
            return lines, f'fminmax({recv}, {a[0]}, {name!r})', t
        if name.startswith('wrapping_'):
            op = {'wrapping_add': '+', 'wrapping_sub': '-', 'wrapping_mul': '*'}.get(name)
            if op:
                return lines, self.mask(f'{recv} {op} {a[0]}', intt), intt
            if name == 'wrapping_neg':
                return lines, self.mask(f'-{recv}', intt), intt
        bits, signed = INT[intt] if intt in INT else (32, False)
        if name in ('saturating_sub', 'saturating_add'):
            lo, hi = (-(1 << (bits - 1)), (1 << (bits - 1)) - 1) if signed else (0, (1 << bits) - 1)
            op = '-' if name == 'saturating_sub' else '+'
            return lines, f'sat(({recv}) {op} ({a[0]}), {lo}, {hi})', intt
        if name == 'clamp':
            return lines, f'min(max({recv}, {a[0]}), {a[1]})', t
        if name == 'pow':
            return lines, self.mask(f'{recv} ** {a[0]}', intt), intt
        if name == 'leading_zeros':
            return lines, f'({bits} - (({recv}) & {M[bits]:#x}).bit_length())', 'u32'
        if name == 'div_ceil':
            return lines, f'div_ceil({recv}, {a[0]}, {s})', intt
        if name == 'next_multiple_of' and not signed:
            return lines, self.mask(f'div_ceil({recv}, {a[0]}, {s}) * ({a[0]})', intt), intt
        if name in ('checked_div', 'checked_rem'):
            return lines, f'{name}({recv}, {a[0]}, {bits if signed else "None"})', ('opt', intt)
        if name == 'rotate_left':
            return lines, self.mask(f'rotl(({recv}) & {M[bits]:#x}, {a[0]}, {bits})', intt), intt
        if name == 'to_bits':
            return lines, f'f32_to_bits({recv})', 'u32'
        if name == 'is_power_of_two':
            return lines, f'is_pow2({recv})', 'bool'
        if name == 'count_ones':
            return lines, f'bin(({recv}) & {M[bits]:#x}).count("1")', 'u32'
        if name == 'trailing_zeros':
            return lines, f'tz({recv}, {bits})', 'u32'
        if name == 'abs':
            return lines, self.mask(f'abs({recv})', intt), t
        # Slices and arrays.
        if name in ('at', 'at_mut') and isinstance(t, tuple) and t[0] in ('array', 'slice'):
            if isinstance(t[1], tuple) and t[1][0] == 'atomic':
                return lines, f'at_ref({recv}, {a[0]}, {s})', t[1]
            if name == 'at_mut' and (t[1] in INT or t[1] in FLOAT or t[1] == 'bool' or t[1] is None):
                return lines, f'at_ref({recv}, {a[0]}, {s})', ('ref', True, t[1])
            return lines, f'at({recv}, {a[0]}, {s})', t[1]
        if name in ('at', 'at_mut'):
            return lines, f'at({recv}, {a[0]}, {s})', None
        if name in ('from', 'from_mut'):
            return lines, f'at_from({recv}, {a[0]}, {s})', t
        if name == 'upto':
            return lines, f'at_upto({recv}, {a[0]}, {s})', ('slice', t[1] if isinstance(t, tuple) else None)
        if name == 'len':
            return lines, f'len({recv})', 'usize'
        if name in ('iter',):
            return lines, f'list({recv})' if not (isinstance(t, tuple) and t[0] in ('lfield',)) else f'liter({recv})', \
                ('iter', t[1] if isinstance(t, tuple) and t[0] in ('array', 'slice') else None)
        if name == 'iter_mut':
            return lines, f'iter_mut({recv})', ('iter', ('ref', True, t[1] if isinstance(t, tuple) else None))
        if name == 'map' and isinstance(t, tuple) and t[0] == 'array':
            return lines, self.gcall('map_array', f'{recv}, {a[0]}'), ('array', self.closure_ret(), t[2])
        if name in ('map', 'map_or', 'is_some', 'is_none', 'unwrap_or') and isinstance(t, tuple) and t[0] == 'opt':
            if name == 'map_or':
                return lines, self.gcall('opt_map_or', f'{recv}, {a[0]}, {a[1]}'), self.closure_ret(1)
            if name == 'is_some':
                return lines, f'({recv} is not NONE)', 'bool'
            if name == 'is_none':
                return lines, f'({recv} is NONE)', 'bool'
            if name == 'unwrap_or':
                return lines, f'opt_unwrap_or({recv}, {a[0]})', t[1]
            return lines, self.gcall('opt_map', f'{recv}, {a[0]}'), ('opt', self.closure_ret())
        # Iterators (eager lists; ranges stay ranges).
        if isinstance(t, tuple) and t[0] in ('range', 'iter', 'array', 'slice') or name in ('zip', 'enumerate', 'rev'):
            et = t[1] if isinstance(t, tuple) and t[0] in ('range', 'iter', 'array', 'slice') else None
            if name == 'zip':
                at0 = self.method_arg_types[0]
                other_t = self.elem_type(at0)
                other = a[0]
                if isinstance(at0, tuple) and at0[0] == 'ref' and at0[1] and isinstance(unwrap_ref(at0), tuple) and \
                        unwrap_ref(at0)[0] in ('array', 'slice'):
                    other = f'iter_mut({other})'
                return lines, f'izip({recv}, {other})', ('iter', ('tuple', (et, other_t)))
            if name == 'enumerate':
                return lines, f'list(enumerate({recv}))', ('iter', ('tuple', ('usize', et)))
            if name == 'rev':
                return lines, f'irev({recv})', ('iter', et) if t[0] != 'range' else ('iter', et)
            if name == 'skip':
                return lines, f'list({recv})[{a[0]}:]', ('iter', et)
            if name == 'take':
                return lines, f'list({recv})[:{a[0]}]', ('iter', et)
            if name == 'step_by':
                return lines, f'step_by({recv}, {a[0]})', ('iter', et)
            if name in ('any', 'all'):
                return lines, self.gcall('iany', f'{recv}, {a[0]}, {name == "any"}'), 'bool'
            if name == 'map':
                return lines, self.gcall('imap', f'{recv}, {a[0]}'), ('iter', self.closure_ret())
            if name in ('copied', 'cloned'):
                return lines, f'[deref(x) for x in {recv}]', ('iter', unwrap_ref(et))
            if name == 'sum':
                st = unwrap_ref(et)
                if st not in INT and isinstance(expect, str) and expect in INT:
                    st = expect
                return lines, self.mask(f'isum({recv})', st), st
            if name == 'count':
                return lines, f'len(list({recv}))', 'usize'
        if name == 'get' and isinstance(t, tuple) and t[0] == 'vol':
            pass
        if name in ('clone',):
            return lines, f'cp({recv})', t
        self.refuse(e, f'method .{name}() on {t} is outside the subset')


class _Evaluating:
    pass


_EVALUATING = _Evaluating()

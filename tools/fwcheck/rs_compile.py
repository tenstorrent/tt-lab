# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The replay's runtime values and the compiler llbc_compile.py drives: the firmware's functions, from their LLBC, as
Python generators, one per function, for the replay (fwcheck.py).

A compiled function takes the tile T first and yields the operations the engine orders (L1 reads and writes, NoC
commands, waits); everything else (arithmetic, records, control) runs as Python. The trusted layer (hw.rs, tensix.rs,
isa.rs and the generated sfpu module) is not compiled: PRIMITIVE_FNS says what each of its functions is. A construct
outside the subset is a Refusal at its file:line (docs/tools.md lists the subset).
"""

import collections
import math
import re

M = {8: 0xFF, 16: 0xFFFF, 32: 0xFFFFFFFF, 64: 0xFFFFFFFFFFFFFFFF}
INT = {'u8': (8, False), 'u16': (16, False), 'u32': (32, False), 'u64': (64, False), 'usize': (32, False),
       'i8': (8, True), 'i16': (16, True), 'i32': (32, True), 'i64': (64, True), 'isize': (32, True)}
FLOAT = {'f32', 'f64'}


class Refusal(Exception):
    """A construct outside the subset, at its file:line."""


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


def f32_nearest(q):
    """The f32 nearest the exact value q (an int or a Fraction), ties to even, as rustc rounds a literal or an
    integer cast; OverflowError past the largest f32."""
    n, d = q.numerator, q.denominator
    if n == 0:
        return 0.0
    a = abs(n)
    # e: the place of the last of f32's 24 significant bits, no lower than the subnormals' (2^-149).
    e = max(a.bit_length() - d.bit_length() - 24, -149)
    while True:
        num, den = (a, d << e) if e >= 0 else (a << -e, d)
        m, r = divmod(num, den)
        if m < 1 << 24:
            break
        e += 1
    if 2 * r > den or 2 * r == den and m & 1:
        m += 1
    if m << max(e, 0) >= 1 << 128:
        raise OverflowError('past the largest f32')
    v = math.ldexp(m, e)
    return -v if n < 0 else v


# ---------------------------------------------------------------------------------------------------------------
# The crate's items.

class Item:
    """A named item of the crate (llbc_compile's function or type). Items of the same kind and path are equal."""
    __slots__ = ('kind', 'node', 'module', 'fq', 'owner', 'cache')

    def __init__(self, kind, node, module, fq, owner=None):
        self.kind, self.node, self.module, self.fq, self.owner = kind, node, module, fq, owner
        self.cache = {}

    def __eq__(self, other):
        return isinstance(other, Item) and (self.kind, self.fq) == (other.kind, other.fq)

    def __hash__(self):
        return hash((self.kind, self.fq))

    def __repr__(self):
        return f'{self.kind} {self.fq}'


# ---------------------------------------------------------------------------------------------------------------
# The compiler.

class Fn:
    """A compiled function's facts."""

    def __init__(self, item, name, effect):
        self.item, self.name, self.effect = item, name, effect


# BRISC's own memory accesses and waits: a tensix.rs function that calls one of these is a primitive only if
# PRIMITIVE_FNS lists it.
BRISC_EFFECTS = {'rd32', 'wr32', 'rd16', 'rdf', 'wrf', 'rd32_at', 'wr32_at', 'fence', 'fence_l1',
                 'wait_reached', 'wait_equal', 'wait'}


# What tensix.rs's readers (tensix_check, base_setters, packer_effects) know of each of its functions, from its LLBC
# (Llbc.tensix_fns): its line, its calls and named paths in source order, and whether it names Base or moves the
# packer's counters.
TensixFn = collections.namedtuple('TensixFn', 'fq line name impl events base counters')
TensixCall = collections.namedtuple('TensixCall', 'line name method text callees args')
Named = collections.namedtuple('Named', 'line name')
Arg = collections.namedtuple('Arg', 'lit cast variant')


def tensix_check(fn, local, llbc):
    """tensix.rs's functions not in PRIMITIVE_FNS (fn: a TensixFn): Tensix instructions and config words, which the
    replay doesn't model ('tensix'), unless the body touches BRISC's memory or waits, which must be listed. `local`:
    the names of tensix.rs's own functions; `llbc`: the crate's (llbc_compile.Llbc). A call to anything else (the NoC,
    mesh, hw::at) or a method that loads, stores or waits is refused too: the replay would skip it."""
    if fn.fq in llbc.primitive_fns:
        return llbc.primitive_fns[fn.fq]
    for e in fn.events:
        if isinstance(e, Named):
            if e.name in BRISC_EFFECTS:
                raise Refusal(f'tensix.rs:{e.line}: {fn.fq} touches BRISC memory or waits, and the checker has no '
                              f'primitive for it')
        else:
            if e.method:  # a method of tensix.rs's, of a primitive module's (by its path), or one an integer or an
                # iterator computes with
                allowed = e.name.rsplit('::', 2)[0] in llbc.primitive_modules or \
                    e.name not in EFFECT_METHODS and e.name in local | PURE_METHODS
            else:
                allowed = e.name in local or e.name in TENSIX_CALLS or e.text.split('::')[0] == 'sfpu'
            if not allowed:
                raise Refusal(f'tensix.rs:{e.line}: {fn.fq} calls {e.text}, which a Tensix function of the trusted '
                              f'layer may not (the replay would skip it); give it a primitive or move the call out')
    return 'tensix'


def drop_effect(fns, fqs, what):
    """A drop among tensix.rs's functions fqs (fns: TensixFn by fq), refused: it runs where its value is dropped, on no
    line the replay compiles, so what it does there (`what`) would be skipped."""
    for k in fqs:
        if fns[k].impl and fns[k].name == 'drop':
            raise Refusal(f'tensix.rs:{fns[k].line}: {k} {what}, but runs where its value is dropped, which the replay '
                          f'doesn\'t follow')


# Tensix instructions written outside the trusted layer that read or write L1 (the host model's, trusted_layer):
# RAW_L1 maps an instruction to its unit by the default it starts from (`Unpacr::A`) or a literal field
# (`'field'`: that field's name; a single entry: always that unit); RAW_L1_REFUSED touch L1 another way.
RAW_L1 = {}
RAW_L1_REFUSED = set()
RAW_STALL = None  # the instruction that holds units until conditions are met (StallWait)
# Tensix instructions written outside the trusted layer that move the packer's L1 destination or pack (the host
# model's): the replay follows them (Tile.tensix_word), so a pack writes where the hardware would.
PACK_WORDS = set()
# The trusted layer's functions that set what packs write (the host model's): fq -> how (packer_effects reads the
# rest of tensix.rs's functions; these are modeled instead).
PACK_SETTERS = {}
# The config words of the packer's destination Y and Z strides, and how each word holds its stride (None: a value
# the replay doesn't take, refused at the next pack that needs it); the host model's.
PACK_STRIDE_REGS = (None, None)
PACK_STRIDE_OF = {'ystride': lambda v: None, 'zstride': lambda v: None}
# What a tensix.rs function may call besides tensix.rs's own (Tensix words and config): the host model's
# (trusted_layer).
TENSIX_CALLS = set()
# Methods that load, store or wait whatever type they are on (Buf::get/set are BRISC's loads and stores), and methods
# of integers a Tensix function may compute with.
EFFECT_METHODS = {'get', 'set', 'wait', 'wait_fenced', 'load', 'store', 'trigger', 'wait_accepted', 'wr', 'rd'}
PURE_METHODS = {'min', 'max', 'div_ceil', 'wrapping_add', 'wrapping_sub', 'wrapping_mul', 'wrapping_neg',
                'wrapping_shl', 'wrapping_shr', 'saturating_add', 'saturating_sub', 'checked_div', 'checked_rem',
                'rotate_left', 'count_ones', 'leading_zeros', 'trailing_zeros', 'abs', 'to_bits', 'len', 'iter',
                'iter_mut', 'zip', 'enumerate', 'rev', 'skip', 'take', 'map', 'any', 'all', 'step_by', 'count',
                'copied', 'sum', 'is_some', 'is_none', 'unwrap_or', 'map_or'}


# Each crate's trusted layer (hw.rs, tensix.rs, ...: its files are the checker's primitives, never compiled), by rustc's
# crate name, as the host model describes it (trusted_layer): its files; fq -> what each of its functions is; the
# modules whose every function is one kind.
TRUSTED_FILES = {}
PRIMITIVE_FNS = {}
PRIMITIVE_MODULES = {}
# The kinds of primitive that never yield.
PURE_PRIMITIVES = {'pure', 'float', 'encoder', 'tensix', 'tensix_body', 'div', 'rem', 'stop', 'place4', 'place2',
                   'arena_enter', 'view_at', 'view_all', 'view_addr', 'view_len', 'matvec_bfp8', 'matvec_bf16',
                   'matvec_weights', 'nop'}


def trusted_layer(crate, files, fns, modules, tensix_calls, raw_l1=None, raw_l1_refused=(), raw_stall=None,
                  pack_words=(), pack_setters=None, pack_strides=None):
    """The host model's trusted layer of one crate (rustc's crate name): its file names, functions (fq -> kind),
    modules (fq -> kind) and the calls a Tensix function of it may make."""
    TRUSTED_FILES[crate], PRIMITIVE_FNS[crate], PRIMITIVE_MODULES[crate] = set(files), dict(fns), dict(modules)
    TENSIX_CALLS.update(tensix_calls)
    RAW_L1.update(raw_l1 or {})
    RAW_L1_REFUSED.update(raw_l1_refused)
    PACK_WORDS.update(pack_words)
    PACK_SETTERS.update(pack_setters or {})
    global PACK_STRIDE_REGS
    if pack_strides is not None:
        PACK_STRIDE_REGS = tuple(reg for reg, _ in pack_strides)
        PACK_STRIDE_OF.update(zip(('ystride', 'zstride'), (of for _, of in pack_strides)))
    global RAW_STALL
    if raw_stall is not None:  # a second crate's trusted layer keeps the first's
        RAW_STALL = raw_stall


class Compiler:
    def __init__(self, sites, llbc, overflow_checks=False):
        self.sites = sites  # list of 'file:line' strings, indexed by the generated code
        # A debug build's arithmetic: a plain `+ - *` that overflows, or a shift by the width or more, is a panic (the
        # replays); without, they wrap as the firmware's release build runs them (rs_run's cases, rustc's semantics).
        self.overflow_checks = overflow_checks
        self.fns = {}  # Item -> Fn
        self.tensix_fn_map = None  # the readers' facts of tensix.rs's functions (tensix_fns)
        self.tensix_names = None  # tensix.rs's function names (tensix_check)
        self.base_setter_names = None  # tensix.rs's functions that write an L1 base register (base_setters)
        self.packer_effect_map = None  # tensix.rs's functions' effects on what packs write (packer_effects)
        self.pending = []
        self.globals = {}  # name -> value, for the generated module
        self.struct_classes = {}
        self.effect_cache = {}
        self.statics = {}  # path -> index
        self.n = 0
        self.peek_fns = {}
        self.peek_mode = False
        self.env = {}
        self.sources = {}
        self.static_init = []
        self.cur_effect = False
        self.llbc = llbc  # llbc_compile.Llbc: the crate's functions, compiled from Charon's LLBC

    # Names.
    def fresh(self, base='t'):
        self.n += 1
        return f'{re.sub(r"[^A-Za-z0-9_]", "_", base)}_{self.n}'

    def site(self, node):
        self.sites.append(f'{node.path}:{node.line}')
        return len(self.sites) - 1

    def refuse(self, node, message):
        raise Refusal(f'{node.path}:{node.line}: {message}')

    def is_record(self, item):
        """A struct that lives in L1 at a fixed place (hw::at): its fields are Vol words or such records (Gen.type_item
        decides)."""
        return item.cache['record']

    # Layouts of #[repr(C)] records (for L1 records and offset_of!).
    def size_of(self, t, node):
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
            if t[0] in ('struct', 'lref', 'enum'):
                return self.layout(t[1], node)[1]
            if t[0] == 'ref':
                return 4
        self.refuse(node, f'the size of {t} is outside the subset')

    def layout(self, item, node):
        """(field -> (offset, type), size) of a repr(C) struct, or ({}, size) of an enum: rustc's, cached when it has
        one (Gen.type_item)."""
        if 'layout' not in item.cache:
            self.refuse(node, f'the layout of {item.fq}, which depends on its generic parameters')
        return item.cache['layout']

    def const_int(self, e, node):
        if not isinstance(e, int):
            self.refuse(node, 'an array length that is not a constant integer')
        return e

    def self_type(self, owner):
        if owner.kind == 'struct' and self.is_record(owner):
            return ('lref', owner)
        return (owner.kind, owner)

    def impl_generics(self, item):
        if item.owner is not None:
            return {'Self': self.self_type(item.owner)}
        return {}

    def run_now(self, src, name, n0):
        """Function `name` of src, compiled to run now (a constant's): the functions its compilation queued (pending past
        n0) are compiled first, and a function it calls that another caller queued earlier, not yet compiled (and so on
        for what that one calls, compiled already or not)."""
        while len(self.pending) > n0:
            item, peek = self.pending.pop()
            self.compile_fn(item, peek)
        need, seen = src, set()
        progress = True
        while progress:
            progress = False
            for n, v in self.sources.items():
                if n not in seen and n.split('#')[1][:-1] in need:
                    seen.add(n)
                    need += v
                    progress = True
            for k, (key, peek) in enumerate(self.pending):
                fn = (self.peek_fns if peek else self.fns)[key]
                if fn.name in need and fn.name not in self.env:
                    del self.pending[k]
                    self.compile_fn(key, peek)
                    progress = True
                    break
        exec(compile(src, f'<const {name}>', 'exec'), self.env)
        return self.env[name]

    # Effects: does a function (transitively) touch memory, the NoC, waits or statics?
    def fn_effect(self, item):
        if item in self.effect_cache:
            return self.effect_cache[item]
        self.effect_cache[item] = False  # recursion: assume pure until shown otherwise
        if item.fq not in self.llbc.by_fq:
            self.refuse(item.node, f'{item.fq} has no function in the LLBC')
        self.effect_cache[item] = effect = self.llbc.effect(self, item)
        return effect

    def primitive(self, item):
        if item.fq in self.llbc.primitive_fns:
            return self.llbc.primitive_fns[item.fq]
        mod = item.fq.rsplit('::', 1)[0]
        if mod in self.llbc.primitive_modules:
            return self.llbc.primitive_modules[mod]
        if item.node.path not in self.llbc.trusted:
            return None
        if item.node.path == 'tensix.rs':
            local, fns = self.tensix_local(), self.tensix_fns()
            if item.fq not in fns:
                raise Refusal(f'tensix.rs:{item.node.line}: {item.fq}: no facts of it for the trusted layer\'s check')
            return tensix_check(fns[item.fq], local, self.llbc)
        return 'trusted'

    def tensix_local(self):
        """tensix.rs's function names, its trait impls' included; on first use, those trait impls' bodies (run by
        drops and by the typed jobs' waits, never compiled) are checked as Tensix functions too."""
        if self.tensix_names is None:
            fns = self.tensix_fns()
            self.tensix_names = {fn.name for fn in fns.values()}
            for fn in fns.values():
                if fn.impl:
                    tensix_check(fn, self.tensix_names, self.llbc)
        return self.tensix_names

    def tensix_fns(self):
        """The readers' facts of tensix.rs's functions (TensixFn by fq)."""
        if self.tensix_fn_map is None:
            self.tensix_fn_map = self.llbc.tensix_fns()
        return self.tensix_fn_map

    def gcall(self, helper, args):
        """A call of a runtime helper that calls closures: through the generator in an effectful function, directly
        in a pure one (a pure function's compiled body must not yield, or its callers get a generator)."""
        if self.cur_effect:
            return f'(yield from {helper}({args}))'
        return f'{helper}_p({args})'

    def fn_name(self, item, peek=False, inst=None):
        """A function's compiled name; inst: its type parameters' types (one copy per instance)."""
        table = self.peek_fns if peek else self.fns
        key = item if inst is None else (item, repr(sorted(inst.items())))
        if key not in table:
            effect = False if peek else self.fn_effect(item)
            name = self.fresh(('pk_' if peek else 'f_') + item.fq.replace('crate::', '').replace('::', '__'))
            table[key] = Fn(item, name, effect)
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
        if item.fq not in self.llbc.by_fq:
            self.refuse(item.node, f'{item.fq} has no function in the LLBC')
        src = self.llbc.source(self, fn, peek)
        if peek and 'yield' in src:
            self.refuse(item.node, f'{item.fq} is called in a wait loop condition but does more than read')
        exec(compile(src, f'<{item.fq}#{fn.name}>', 'exec'), self.env)
        self.sources[f'<{item.fq}#{fn.name}>'] = src

    def global_value(self, v):
        if isinstance(v, (int, float, bool)) and not isinstance(v, Unk):
            return f'({v!r})' if not isinstance(v, bool) and v < 0 else repr(v)
        name = self.fresh('g')
        self.env[name] = v
        return name

    def mask(self, code, t):
        if t in INT:
            bits, signed = INT[t]
            if signed:
                return f'sx{bits}({code})'
            return f'(({code}) & {M[bits]:#x})'
        return code

    def fop(self, a, op, b, t):
        """IEEE arithmetic of type t: computed in double and rounded once to f32 (exact for + - * / of f32s)."""
        code = {'/': f'fdiv({a}, {b})', '%': f'frem({a}, {b})'}.get(op, f'({a} {op} {b})')
        return f'f32r({code})' if t == 'f32' else code

    def checked(self, code, t, node, wrapped=None):
        """An integer operation of type t that overflow checks cover (`+ - *`, unary `-`, abs, pow, sum,
        next_multiple_of): with them, a value that doesn't fit is a panic at node; without, `wrapped` (default
        `code`) wraps."""
        if t not in INT or not self.overflow_checks:
            return self.mask(code if wrapped is None else wrapped, t)
        return f'ovf({code}, {INT[t]}, {self.site(node)})'

    def divrem(self, a, op, b, t):
        """Integer `/` or `%` of type t: a zero divisor, or a signed one's overflow, is a panic (the runtime's)."""
        if t in INT and INT[t][1]:
            return f'{"sdiv" if op == "/" else "srem"}({a}, {b}, {INT[t][0]})'
        return f'{"udiv" if op == "/" else "urem"}({a}, {b})'

    def shift(self, a, op, b, t, node):
        """Rust's shift: an amount of the left operand's width or more is a panic with overflow checks, else taken
        modulo the width."""
        bits = INT[t][0]
        amount = f'shamt({b}, {bits}, {self.site(node)})' if self.overflow_checks else f'(({b}) & {bits - 1})'
        if op == '<<':
            return self.mask(f'{a} << {amount}', t)
        return f'({a} >> {amount})'

    def cast_code(self, code, t, target):
        """`code as target`, code of type t, or None for a cast outside the subset."""
        if target in INT:
            bits, signed = INT[target]
            if t in FLOAT:
                return f'f2i({code}, {bits}, {signed})'
            if t == 'bool':
                return f'int({code})'
            return self.mask(code, target)
        if target in FLOAT:
            if target == 'f32' and t in INT:
                return f'i2f32({code})'
            return f'f32r(tofloat({code}))' if target == 'f32' else f'tofloat({code})'
        return None

    def prim_value(self, fq, e):
        table = {'f32::to_bits': 'f32_to_bits', 'f32::INFINITY': 'float("inf")', 'f32::NEG_INFINITY': 'float("-inf")',
                 'f32::MAX': '3.4028234663852886e+38', 'f32::MIN': '-3.4028234663852886e+38'}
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
            d = next(value for vname, _, value, _ in enum.node.variants if vname == name)
            self.globals[key] = self.global_value(EnumVal(enum.node.name, name, d))
        return self.globals[key]

    def static_slot(self, fq, atomic, init):
        """A static of atomics (one, or an array of them): its slot in each tile's T.st, its first value init."""
        if fq not in self.statics:
            self.statics[fq] = len(self.statics)
            self.static_init.append(init)
        if atomic:
            return f'PlaceRef(T.st, {self.statics[fq]})'
        return f'T.st[{self.statics[fq]}]'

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
            setattr(o, fname, self.default_of(fty, node))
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
            n = self.const_int(t[2], node)
            return ('arr', self.lay(t[1], node), n, self.size_of(t[1], node))
        self.refuse(node, f'an L1 record field of type {t}')

    def trip_counter(self, e):
        """A while or loop's trip count, checked against rs_rt.MAX_TRIPS (a loop that never ends hangs the tile)."""
        n = self.fresh('trips')
        return n, f'{n} += 1; check_trips({n}, {self.site(e)})'

    def base_setters(self):
        """The fqs of tensix.rs's functions that write an L1 base register (name `Base`, or call one that does):
        after one, the replay no longer knows the bases, and a raw unpack or pack is refused until they are set."""
        if self.base_setter_names is None:
            fns = self.tensix_fns()
            setters = {k for k, fn in fns.items() if fn.base}
            while True:
                targets = setters | {'crate::tensix::set_base', 'crate::tensix::set_base_pipelined',
                                     'crate::tensix::set_pack_output_base_pipelined'}
                more = {k for k, fn in fns.items() if any(isinstance(e, TensixCall) and targets & set(e.callees)
                                                          for e in fn.events)} - setters
                if not more:
                    break
                setters |= more
            drop_effect(fns, setters, 'sets an L1 base')
            self.base_setter_names = {k for k in setters if not fns[k].impl}
        return self.base_setter_names

    def packer_effects(self):
        """What each of tensix.rs's functions leaves of the facts a pack's destination is computed from (Tile.pacr): fq
        -> {fact: value, or None when not known}. 'esize' (the output format's bytes a datum: a call of pack_config, or
        setup_f32_sfpu, with a literal format), 'ystride' and 'zstride' (config words PACK_STRIDE_REGS: a literal cfg
        write), 'counters' (a write of the packer's ADCs, or a pack: the trusted layer leaves its destination counters
        at zero and its packs ended). A callee counts (the function rustc resolved, or a trait method's impls), and a
        fact one of them sets and another doesn't, or sets otherwise, is not known. PACK_SETTERS' functions are modeled
        instead, at their calls; their own effects count for their callers here."""
        if self.packer_effect_map is None:
            fns = self.tensix_fns()
            keep = object()  # a fact a function leaves as it was
            direct = {}
            for k, fn in fns.items():
                eff, called = {'counters': {True}} if fn.counters else {}, set()
                for e in fn.events:
                    if not isinstance(e, TensixCall):
                        continue
                    if e.name not in ('pack_config', 'setup_f32_sfpu'):
                        called.add(e.callees)
                    if e.method:
                        continue
                    if e.name == 'cfg' and len(e.args) == 2 and not e.args[0].cast:
                        # (A cast register is set_base's: `base as u32`, an L1 base register.)
                        reg, value = e.args[0].lit, e.args[1].lit
                        for r, fact in zip(PACK_STRIDE_REGS, ('ystride', 'zstride')):
                            if reg is None or reg == r:
                                eff.setdefault(fact, set()).add(
                                    PACK_STRIDE_OF[fact](value) if reg == r and value is not None else None)
                    elif e.name == 'pack_config' and len(e.args) == 3:
                        fp32 = e.args[1].lit
                        eff.setdefault('esize', set()).add(None if fp32 is None else 4 if fp32 else 2)
                    elif e.name == 'setup_f32_sfpu' and len(e.args) == 1:
                        eff.setdefault('esize', set()).add({'Fp32': 4, 'Bf16': 2}.get(e.args[0].variant))
                direct[k] = (eff, called)
            # pack_config's and setup_f32_sfpu's own bodies set the format from their argument: their calls count.
            total = {k: {f: set(v) for f, v in eff.items()} for k, (eff, _) in direct.items()}
            changed = True
            while changed:
                changed = False
                for k, (_, called) in direct.items():
                    for callees in called:
                        group = [total[c] for c in callees if c != k]
                        for f in {f for e in group for f in e}:
                            v = set().union(*(e.get(f, {keep}) for e in group))
                            if not v <= total[k].setdefault(f, set()):
                                total[k][f] |= v
                                changed = True
            drop_effect(fns, [k for k, eff in total.items() if eff], 'changes what packs write')
            self.packer_effect_map = {k: {f: next(iter(v)) if len(v) == 1 and keep not in v else None
                                          for f, v in eff.items()}
                                      for k, eff in total.items() if eff and not fns[k].impl}
        return self.packer_effect_map

    def primitive_call(self, prim, item, e, lines, codes, ret, generics, expect):
        if item.node.path == 'tensix.rs' and prim not in ('set_base', 'set_pack_base', 'pack_at') and \
                item.fq in self.base_setters():
            lines = lines + ['T.bases_lost()']
        if item.node.path == 'tensix.rs' and item.fq not in PACK_SETTERS:
            effect = self.packer_effects().get(item.fq)
            if effect:
                lines = lines + [f'T.packer_after({effect!r})']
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
            return lines, f'{codes[0]}.at({codes[1]}, {codes[2]}, {s})', ret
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
            if not self.cur_effect:  # a stop in a function that is otherwise pure (no T to yield to): the same error
                return lines + [f'raise FirmwareError({s}, f"the tile stops (hw::stop {{{codes[0]}}})")'], 'None', \
                    'never'
            return lines, f'(yield from T.stop({codes[0]}, {s}))', 'never'
        if prim == 'at':
            t = generics.get('T')
            if not (isinstance(t, tuple) and t[0] in ('struct', 'lref')):
                self.refuse(e, f'hw::at of {t}: an L1 record type is needed')
            return lines, f'LRef({codes[0]}, {self.lay_code(t, e)})', ('lref', t[1])
        if prim.startswith('host_'):  # the host's trusted layer: the participant's method of that name
            if not self.cur_effect:
                self.refuse(e, f'{item.fq} touches a tile, inside a constant or a pure closure')
            return lines, f'(yield from T.{prim}({", ".join([*codes, str(s)])}))', ret
        if self.peek_mode:
            if prim in ('rd32', 'rd16', 'rdf'):
                return lines, f'T.peek({codes[0]}, {2 if prim == "rd16" else 4}, {s})', 'u32'
            if prim == 'nop':
                return lines, 'None', 'unit'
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
        if prim == 'rows_push':
            return lines, f'{codes[0]}.push({codes[1]}, {s})', 'unit'
        if prim == 'rows_fill':
            return lines, f'(yield from rows_fill({codes[0]}, {codes[1]}, {codes[2]}, {s}))', 'unit'
        if prim == 'rd32_at':
            if self.peek_mode:
                return lines, f'T.peek({codes[0]} + 4 * ({codes[1]}), 4, {s})', 'u32'
            return lines, f'(yield from T.rd(({codes[0]} + 4 * ({codes[1]})) & 0xffffffff, 4, {s}))', 'u32'
        if prim == 'wr32_at':
            return lines, f'(yield from T.wr(({codes[0]} + 4 * ({codes[1]})) & 0xffffffff, 4, {codes[2]}, {s}))', 'unit'
        if prim in ('rd32', 'rd16', 'rdf'):
            size = 2 if prim == 'rd16' else 4
            return lines, f'(yield from T.rd({codes[0]}, {size}, {s}))', 'f32' if prim == 'rdf' else ('u16' if size == 2 else 'u32')
        if prim in ('wr32', 'wrf'):
            return lines, f'(yield from T.wr({codes[0]}, 4, {codes[1]}, {s}))', 'unit'
        if prim == 'nop':  # a hint or a timing aid: nothing the replay sees
            return lines, 'None', 'unit'
        if prim == 'fence':
            return lines, 'T.fence()', 'unit'
        if prim == 'fence_l1':
            return lines, f'(yield from T.fence_l1({s}))', 'unit'
        if prim == 'cfg':
            return lines, f'T.cfg({codes[0]}, {codes[1]}, {s})', 'unit'
        if prim == 'set_base':
            return lines, f'T.cfg({codes[0]}.d, ({codes[1]}) // 16 - 1, {s})', 'unit'
        if prim == 'set_pack_base':
            return lines, f'T.set_pack_base({codes[0]}, {s})', 'unit'
        # The packer as the trusted layer drives it (PACK_SETTERS): the replay follows where each pack writes.
        if prim == 'pack_format':
            return lines, f'T.pack_format({codes[1]})', 'unit'  # pack_config(read_32b, fp32_out, l1_accumulate)
        if prim == 'pack_format_f32_sfpu':
            return lines, f"T.pack_format({codes[0]}.name == 'Fp32')", 'unit'  # setup_f32_sfpu(output)
        if prim == 'pack_row_groups':
            return lines, f'(yield from T.pack_row_groups({codes[0]}, {codes[1]}, {s}))', 'unit'
        if prim == 'pack_at':
            return lines, f'T.set_pack_base({codes[1]}, {s})', 'unit'
        if prim in ('pack_rows', 'pack_rows_strided'):
            return lines, f'(yield from T.{prim}({codes[2]}, {s}))', ret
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
        if prim == 'tensix_wait_fence':
            return lines, f'((yield from T.tensix_wait({s})), T.fence())[1]', 'unit'
        if prim == 'view_get':
            return lines, f'(yield from T.rd({codes[0]}.index({codes[1]}, {s}), 4, {s}))', 'f32'
        if prim == 'view_set':
            return lines, f'(yield from T.wr({codes[0]}.index({codes[1]}, {s}), 4, {codes[2]}, {s}))', 'unit'
        self.refuse(e, f'{item.fq}: a trusted-layer function the checker has no primitive for')

    def vol_call(self, e, name, recv, a, s):
        """A Vol word's or an L1 field's get, set or addr."""
        if name == 'get':
            return f'T.lpeek({recv}, {s})' if self.peek_mode else f'(yield from T.lget({recv}, {s}))'
        if name == 'set':
            if self.peek_mode:
                self.refuse(e, 'a store inside a wait loop condition')
            return f'(yield from T.lset({recv}, {a}, {s}))'
        return f'{recv}.addr'

    def builtin_method(self, e, name, lines, recv, codes, t, rt, expect, s, scope):
        a = codes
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
                return lines, self.mask(f'{recv} {op} {a[0]}', t), t
            if name == 'wrapping_neg':
                return lines, self.mask(f'-{recv}', t), t
        bits, signed = INT[t] if t in INT else (32, False)
        if name in ('saturating_sub', 'saturating_add'):
            lo, hi = (-(1 << (bits - 1)), (1 << (bits - 1)) - 1) if signed else (0, (1 << bits) - 1)
            op = '-' if name == 'saturating_sub' else '+'
            return lines, f'sat(({recv}) {op} ({a[0]}), {lo}, {hi})', t
        if name == 'clamp':
            if t in INT:
                return lines, f'clamp({recv}, {a[0]}, {a[1]}, {s})', t
            return lines, f'min(max({recv}, {a[0]}), {a[1]})', t
        if name == 'pow':
            return lines, self.checked(f'ipow({recv}, {a[0]}, {bits}, False)', t, e,
                                       f'ipow({recv}, {a[0]}, {bits}, True)'), t
        if name == 'leading_zeros':
            return lines, f'({bits} - (({recv}) & {M[bits]:#x}).bit_length())', 'u32'
        if name == 'div_ceil':
            return lines, f'div_ceil({recv}, {a[0]}, {s})', t
        if name == 'next_multiple_of' and not signed:
            return lines, self.checked(f'div_ceil({recv}, {a[0]}, {s}) * ({a[0]})', t, e), t
        if name in ('checked_div', 'checked_rem'):
            return lines, f'{name}({recv}, {a[0]}, {bits if signed else "None"})', ('opt', t)
        if name == 'rotate_left':
            return lines, self.mask(f'rotl(({recv}) & {M[bits]:#x}, {a[0]}, {bits})', t), t
        if name == 'to_bits':
            return lines, f'f32_to_bits({recv})', 'u32'
        if name == 'is_power_of_two':
            return lines, f'is_pow2({recv})', 'bool'
        if name == 'count_ones':
            return lines, f'bin(({recv}) & {M[bits]:#x}).count("1")', 'u32'
        if name == 'trailing_zeros':
            return lines, f'tz({recv}, {bits})', 'u32'
        if name == 'abs':
            return lines, self.checked(f'abs({recv})', t, e) if t in INT else self.mask(f'abs({recv})', t), t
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
            return lines, f'list({recv})', ('iter', t[1] if isinstance(t, tuple) and t[0] in ('array', 'slice') else None)
        if name == 'iter_mut':
            return lines, f'iter_mut({recv})', ('iter', ('ref', True, t[1] if isinstance(t, tuple) else None))
        if name in ('is_some', 'is_none', 'unwrap_or') and isinstance(t, tuple) and t[0] == 'opt':
            if name == 'is_some':
                return lines, f'({recv} is not NONE)', 'bool'
            if name == 'is_none':
                return lines, f'({recv} is NONE)', 'bool'
            return lines, f'opt_unwrap_or({recv}, {a[0]})', t[1]
        # Iterators (eager lists; ranges stay ranges).
        if isinstance(t, tuple) and t[0] in ('range', 'iter', 'array', 'slice') or name in ('enumerate', 'rev'):
            et = t[1] if isinstance(t, tuple) and t[0] in ('range', 'iter', 'array', 'slice') else None
            if name == 'enumerate':
                return lines, f'list(enumerate({recv}))', ('iter', ('tuple', ('usize', et)))
            if name == 'rev':
                return lines, f'irev({recv})', ('iter', et)
            if name == 'skip':
                return lines, f'list({recv})[{a[0]}:]', ('iter', et)
            if name == 'take':
                return lines, f'list({recv})[:{a[0]}]', ('iter', et)
            if name == 'step_by':
                return lines, f'step_by({recv}, {a[0]})', ('iter', et)
        self.refuse(e, f'method .{name}() on {t} is outside the subset')

# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Runtime helpers the compiled firmware calls (names imported into the generated code's namespace)."""

import math
import struct

from rs_compile import (UNK, Unk, DataControl, Struct, EnumVal, Opt, NONE, PlaceRef, Cell, LRef, Slice, cp, M)


class MatchError(Exception):
    pass


# More trips than any loop of the firmware makes (at most 384 in the scenarios; a 128K context's KV blocks are 8K): a
# loop past it (a bound that wrapped below zero, a condition that never turns) would take the replay hours; on the
# chip it is a hang.
MAX_TRIPS = 1 << 20


def trips(lo, hi, site):
    r = range(lo, hi)
    if len(r) > MAX_TRIPS:
        raise FirmwareError(site, f'a loop of {len(r)} trips (a bound that wrapped?): the tile hangs')
    return r


def check_trips(n, site):
    if n > MAX_TRIPS:
        raise FirmwareError(site, f'a loop past {MAX_TRIPS} trips: the tile hangs')


class FirmwareError(Exception):
    """A stop, an index out of range, a division by zero: the firmware's own check, at a site."""

    def __init__(self, site, message):
        super().__init__(message)
        self.site = site


class GenFn:
    """A crate function that yields, as a value."""
    __slots__ = ('f', 'T')

    def __init__(self, f, T):
        self.f, self.T = f, T


class GenClosure:
    __slots__ = ('f',)

    def __init__(self, f):
        self.f = f


def partial_t(f, T):
    return lambda *a: f(T, *a)


def call_value(f, *args):
    if isinstance(f, GenClosure):
        return (yield from f.f(*args))
    if isinstance(f, GenFn):
        return (yield from f.f(f.T, *args))
    return f(*args)


def float_unk(*_):
    return UNK


def truth(v):
    if type(v) is bool:
        return v
    if isinstance(v, Unk):
        raise DataControl()
    return bool(v)


def bnot(v):
    if type(v) is bool:
        return not v
    if isinstance(v, Unk):
        return v
    raise TypeError(f'! of {v!r} with no known type')


def deref(v):
    if type(v) is PlaceRef:
        return v.get()
    return v


def assign_deref(ref, v):
    if type(ref) is PlaceRef:
        ref.set(v)
    elif isinstance(ref, Struct):
        for name in ref.__slots__:
            setattr(ref, name, cp(getattr(v, name)))
    elif type(ref) is list:
        ref[:] = cp(v)
    else:
        raise TypeError(f'assignment through {ref!r}')


def sx8(v):
    if isinstance(v, Unk):
        return v
    v &= 0xFF
    return v - 0x100 if v & 0x80 else v


def sx16(v):
    if isinstance(v, Unk):
        return v
    v &= 0xFFFF
    return v - 0x10000 if v & 0x8000 else v


def sx32(v):
    if isinstance(v, Unk):
        return v
    v &= 0xFFFFFFFF
    return v - 0x100000000 if v & 0x80000000 else v


def sx64(v):
    if isinstance(v, Unk):
        return v
    v &= M[64]
    return v - (1 << 64) if v >> 63 else v


def ovf(v, t, site):
    """A plain `+ - *` of integer type t (bits, signed): its value, or the panic a debug build takes when it doesn't
    fit (intended wraps say so: wrapping_add and the rest)."""
    if isinstance(v, Unk):
        return v
    bits, signed = t
    lo, hi = (-(1 << (bits - 1)), 1 << (bits - 1)) if signed else (0, 1 << bits)
    if not lo <= v < hi:
        raise FirmwareError(site, f'arithmetic overflow: {v} is no {"i" if signed else "u"}{bits} (a debug build panics)')
    return v


def shamt(b, bits, site):
    """A shift's amount: the panic a debug build takes at the operand's width or more."""
    if isinstance(b, Unk):
        return b
    if not 0 <= b < bits:
        raise FirmwareError(site, f'a shift by {b} of a {bits}-bit value (a debug build panics)')
    return b


def udiv(a, b):
    if isinstance(a, Unk) or isinstance(b, Unk):
        return UNK
    return a // b


def urem(a, b):
    if isinstance(a, Unk) or isinstance(b, Unk):
        return UNK
    return a % b


class DivOverflow(ArithmeticError):
    """MIN / -1 or MIN % -1: Rust panics whatever the overflow-check setting."""


def sdiv(a, b, bits=None):
    if isinstance(a, Unk) or isinstance(b, Unk):
        return UNK
    q = abs(a) // abs(b)
    q = q if (a < 0) == (b < 0) else -q
    if bits is not None and q >= 1 << (bits - 1):
        raise DivOverflow('attempt to divide with overflow')
    return q


def srem(a, b, bits=None):
    if isinstance(a, Unk) or isinstance(b, Unk):
        return UNK
    return a - sdiv(a, b, bits) * b


def hw_div(a, b, site):
    if isinstance(a, Unk) or isinstance(b, Unk):
        return UNK
    if b == 0:
        raise FirmwareError(site, 'hw::div by zero (the tile would stop)')
    return a // b


def hw_rem(a, b, site):
    if isinstance(a, Unk) or isinstance(b, Unk):
        return UNK
    if b == 0:
        raise FirmwareError(site, 'hw::rem by zero (the tile would stop)')
    return a % b


def div_ceil(a, b, site):
    if isinstance(a, Unk) or isinstance(b, Unk):
        return UNK
    return -(-a // b)


def sat(v, lo, hi):
    if isinstance(v, Unk):
        return UNK
    return max(lo, min(hi, v))


def checked_div(a, b, bits=None):
    """bits: the width of a signed type (None: unsigned). None on a zero divisor or MIN / -1."""
    if b == 0:
        return NONE
    if bits is None:
        return Opt(a // b)
    q = sdiv(a, b)
    return NONE if q >= 1 << (bits - 1) else Opt(q)


def checked_rem(a, b, bits=None):
    if b == 0:
        return NONE
    if bits is None:
        return Opt(a % b)
    if sdiv(a, b) >= 1 << (bits - 1):
        return NONE
    return Opt(srem(a, b))


def rotl(v, n, bits):
    n %= bits
    return ((v << n) | (v >> (bits - n))) & M[bits]


def is_pow2(v):
    return v != 0 and v & (v - 1) == 0


def tz(v, bits=32):
    return (v & -v).bit_length() - 1 if v else bits


def f2i(v, bits, signed):
    if isinstance(v, Unk):
        return UNK
    if v != v:
        return 0
    lo, hi = (-(1 << (bits - 1)), (1 << (bits - 1)) - 1) if signed else (0, (1 << bits) - 1)
    if v >= hi:
        return hi
    if v <= lo:
        return lo
    return max(lo, min(hi, int(v)))


def tofloat(v):
    if isinstance(v, Unk):
        return UNK
    return float(v)


def f32_to_bits(v):
    if isinstance(v, Unk):
        return UNK
    return struct.unpack('<I', struct.pack('<f', v))[0]


def f32_from_bits(v):
    if isinstance(v, Unk):
        return UNK
    return struct.unpack('<f', struct.pack('<I', v))[0]


def fminmax(a, b, which):
    """f32::min/max: a NaN operand gives the other operand."""
    if isinstance(a, Unk) or isinstance(b, Unk):
        return UNK
    if a != a:
        return b
    if b != b:
        return a
    if a == b == 0:
        # Signed zeros: -0 < +0, as RISC-V's fmin.s/fmax.s order them (Rust leaves it unspecified; rustc's answers in
        # regress.rs order them the same way).
        neg_a = math.copysign(1.0, a) < 0
        if which == 'min':
            return a if neg_a else b
        return b if neg_a else a
    return min(a, b) if which == 'min' else max(a, b)


def f32r(v):
    """v rounded to f32 (to nearest even; past the largest f32 by half an ulp or more, infinity)."""
    if isinstance(v, Unk):
        return UNK
    try:
        return struct.unpack('<f', struct.pack('<f', v))[0]
    except OverflowError:
        return math.copysign(math.inf, v)


def frem(a, b):
    """Rust's float %: the remainder of a truncated division (C fmod)."""
    if isinstance(a, Unk) or isinstance(b, Unk):
        return UNK
    if b == 0 or a != a or b != b or a in (math.inf, -math.inf):
        return math.nan
    return math.fmod(a, b)


def fdiv(a, b):
    if isinstance(a, Unk) or isinstance(b, Unk):
        return UNK
    if b == 0:
        if a != a or a == 0:
            return math.nan
        return math.copysign(math.inf, a) * math.copysign(1.0, b)
    return a / b


def at(a, i, site):
    if isinstance(i, Unk):
        raise DataControl()
    if type(a) is LRef:
        return lindex(a, i)
    if not 0 <= i < len(a):
        raise FirmwareError(site, f'index {i} out of range for length {len(a)} (the tile would stop)')
    v = a[i]
    return v


def at_ref(a, i, site):
    if isinstance(i, Unk):
        raise DataControl()
    if type(a) is LRef:
        return lindex(a, i)
    if not 0 <= i < len(a):
        raise FirmwareError(site, f'index {i} out of range for length {len(a)} (the tile would stop)')
    v = a[i]
    if type(v) in (int, float, bool) or isinstance(v, Unk):
        return PlaceRef(a, i)
    return v


def at_from(a, i, site):
    if not 0 <= i <= len(a):
        raise FirmwareError(site, f'subslice from {i} out of range for length {len(a)} (the tile would stop)')
    return Slice(a, i, len(a))


def at_upto(a, n, site):
    if not 0 <= n <= len(a):
        raise FirmwareError(site, f'subslice to {n} out of range for length {len(a)} (the tile would stop)')
    return Slice(a, 0, n)


def subslice(a, s):
    lo = 0 if s.start is None else s.start
    hi = len(a) if s.stop is None else s.stop
    if not 0 <= lo <= hi <= len(a):
        raise IndexError(f'{lo}..{hi} of {len(a)}')
    return Slice(a, lo, hi)


def iter_mut(a):
    out = []
    for i in range(len(a)):
        v = a[i]
        if type(v) in (int, bool, float) or isinstance(v, Unk):
            out.append(PlaceRef(a, i))
        else:
            out.append(v)
    return out


def count_from(n):
    import itertools
    return itertools.count(n)


def izip(a, b):
    if type(b) is LRef:
        b = liter(b)
    return list(zip(a, b))


def irev(a):
    if type(a) is range:
        return a[::-1]
    return list(a)[::-1]


def step_by(a, n):
    if type(a) is range:
        return a[::n]
    return list(a)[::n]


def iany(it, f, want):
    for x in it:
        r = yield from call_value(f, x)
        if truth(r) == want:
            return want
    return not want


def imap(it, f):
    out = []
    for x in it:
        out.append((yield from call_value(f, x)))
    return out


def isum(it, t=None, site=None):
    """An integer iterator's sum; with t (bits, signed), each partial sum checked as a debug build's (ovf)."""
    total = 0
    for x in it:
        total += deref(x)
        if t is not None:
            total = ovf(total, t, site)
    return total


def ipow(b, e, bits, wrap):
    """`b.pow(e)` of a `bits`-bit type: modulo 2^bits when `wrap`, else exact, or 2^bits (out of range of every
    `bits`-bit type, for ovf) once |b| >= 2 and e > bits, without computing the power."""
    if isinstance(b, Unk) or isinstance(e, Unk):
        return UNK
    if wrap:
        return pow(b, e, 1 << bits)
    if abs(b) <= 1 or e <= bits:
        return b**e
    return 1 << bits


def clamp(v, lo, hi, site):
    """Ord::clamp: a panic when lo > hi, whatever the overflow checks."""
    if isinstance(v, Unk) or isinstance(lo, Unk) or isinstance(hi, Unk):
        return UNK
    if lo > hi:
        raise FirmwareError(site, f'clamp with min {lo} > max {hi} (Rust panics)')
    return min(max(v, lo), hi)


def map_array(a, f):
    out = []
    for x in a:
        out.append((yield from call_value(f, x)))
    return out


def from_fn(n, f):
    out = []
    for i in range(n):
        out.append((yield from call_value(f, i)))
    return out


def opt_map(o, f):
    if o is NONE:
        return NONE
    return Opt((yield from call_value(f, o.v)))


def opt_map_or(o, default, f):
    if o is NONE:
        return default
    return (yield from call_value(f, o.v))


def opt_unwrap_or(o, default):
    return default if o is NONE else o.v


def make_tuple_struct(cls, *values):
    o = object.__new__(cls)
    for i, v in enumerate(values):
        setattr(o, f'_{i}', v)
    return o


# L1 records.
def lindex(r, i):
    lay = r.lay
    if lay[0] != 'arr':
        raise TypeError(f'indexing {lay}')
    if isinstance(i, Unk):
        raise DataControl()
    if not 0 <= i < lay[2]:
        raise IndexError(f'{i} of {lay[2]}')
    return LRef(r.addr + i * lay[3], lay[1])


def liter(r):
    lay = r.lay
    if lay[0] != 'arr':
        raise TypeError(f'iterating {lay}')
    return [LRef(r.addr + i * lay[3], lay[1]) for i in range(lay[2])]


def liter_any(v):
    if type(v) is LRef:
        return liter(v)
    return v


class L1View:
    """tensix.rs's Buf, View and ViewMut: n values of esize bytes at addr."""
    __slots__ = ('addr', 'n', 'esize')

    def __init__(self, addr, n, esize):
        self.addr, self.n, self.esize = addr, n, esize

    def at(self, first, n, site):
        """Values first.. (n of them), within the buffer."""
        if not any(isinstance(v, Unk) for v in (first, n, self.n)) and first + n > self.n:
            raise FirmwareError(site, f'values {first}..{first + n} of a buffer of {self.n}')
        return L1View((self.addr + first * self.esize) & 0xffffffff, n, self.esize)

    def index(self, i, site):
        """Value i's address, i checked against the buffer's length as a debug build checks it."""
        if not isinstance(i, Unk) and not isinstance(self.n, Unk) and not 0 <= i < self.n:
            raise FirmwareError(site, f'value {i} of a buffer of {self.n}')
        return (self.addr + self.esize * i) & 0xffffffff


class Placer:
    """tensix.rs's Placer: the buffers a phase placed so far, as (start, end) byte ranges."""
    __slots__ = ('placed',)

    def __init__(self):
        self.placed = []

    def place(self, addr, n, esize, site):
        start, end = addr, addr + n * esize
        for s, e in self.placed:
            if start < e and s < end:
                raise FirmwareError(site, f'a buffer at {start:#x}..{end:#x} overlaps one of the same phase at '
                                          f'{s:#x}..{e:#x}')
        self.placed.append((start, end))
        return L1View(addr, n, esize)


class MatvecJob:
    """tensix.rs's Matvec, and the TokenGroups taken from it: its weights' format, the bytes of an output value, the
    vector its blocks read (Matvec::begin) or the token groups' inputs (`columns` values a token)."""
    __slots__ = ('weights', 'out_bytes', 'vector', 'columns')

    def __init__(self, weights, out_bytes, vector=None, columns=None):
        self.weights, self.out_bytes, self.vector, self.columns = weights, out_bytes, vector, columns

    def begin(self, vector):
        self.vector = vector

    def groups(self, input_base, columns):
        return MatvecJob(self.weights, self.out_bytes, input_base, columns)


class RowsBuf(list):
    """hw::Rows<T, N>: up to N values pushed in order, read as the slice written so far."""
    __slots__ = ('cap',)

    def __init__(self, cap):
        super().__init__()
        self.cap = cap

    def push(self, v, site):
        if len(self) >= self.cap:
            raise FirmwareError(site, f'Rows push past its {self.cap} (the tile would stop)')
        self.append(v)

    def copy(self):
        new = RowsBuf(self.cap)
        new.extend(cp(x) for x in self)
        return new


def rows_fill(rows, n, f, site):
    for i in range(n):
        rows.push((yield from call_value(f, i)), site)


def _pure(g):
    """A closure-calling helper run in a pure function: the closures are plain functions, so it never yields."""
    try:
        op = next(g)
    except StopIteration as stop:
        return stop.value
    raise TypeError(f'a pure function called a closure that touches memory or the NoC ({op!r})')


def call_value_p(f, *args):
    return _pure(call_value(f, *args))


def from_fn_p(n, f):
    return _pure(from_fn(n, f))


def map_array_p(a, f):
    return _pure(map_array(a, f))


def opt_map_p(o, f):
    return _pure(opt_map(o, f))


def opt_map_or_p(o, default, f):
    return _pure(opt_map_or(o, default, f))


def iany_p(it, f, want):
    return _pure(iany(it, f, want))


def imap_p(it, f):
    return _pure(imap(it, f))


def names():
    return {k: v for k, v in globals().items() if not k.startswith('__')}

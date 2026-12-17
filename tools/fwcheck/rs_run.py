# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Run fuzz programs through the checker's front end (rs_parse + rs_compile), as a replay would, and return each
entry's value. Pure Python: the checker directory and the source text come in as arguments.

run(src_text, entries) -> {entry: ('ok', text) | ('refused', 'file:line: msg') | ('panic', msg) | ('crash', msg)}
  entries: paths like 'p3::fuzz_main'; each must be a function of no arguments returning an integer (u64), which is
  printed as Rust prints it, so the comparison with the rustc-built program is textual.
"""

import sys
import types

_ck = None


def load(checker_dir):
    global _ck
    if checker_dir not in sys.path:
        sys.path.insert(0, checker_dir)
    import rs_compile, rs_rt, rs_parse  # noqa: E401
    _ck = types.SimpleNamespace(rs_compile=rs_compile, rs_rt=rs_rt, rs_parse=rs_parse)
    return _ck


def drive(v):
    """A compiled function's result: a generator (yields only for memory and NoC operations, which a fuzz program
    never does) is run to its return value."""
    if isinstance(v, types.GeneratorType):
        try:
            while True:
                op = next(v)
                raise RuntimeError(f'the program yielded {op!r}: an operation of the hardware model')
        except StopIteration as stop:
            return stop.value
    return v


def show(v):
    if isinstance(v, bool) or not isinstance(v, int):
        return f'<not an integer: {v!r}>'
    return str(v)


def run(src_text, entries, features=(), overflow_checks=False):
    rc, rt, rp = _ck.rs_compile, _ck.rs_rt, _ck.rs_parse
    out = {}
    try:
        crate = rc.Crate('/fz', '/fz/gen', list(features), lambda path: src_text)
    except rp.Refusal as r:
        return {e: ('refused', str(r)) for e in entries}
    except Exception as x:  # noqa: BLE001
        return {e: ('crash', f'load: {type(x).__name__}: {x}') for e in entries}
    for entry in entries:
        sites = []
        try:
            c = rc.Compiler(crate, sites, overflow_checks=overflow_checks)
            c.env.update(rt.names())
            c.env.update({'UNK': rc.UNK, 'NONE': rc.NONE, 'Opt': rc.Opt, 'LRef': rc.LRef,
                          'PlaceRef': rc.PlaceRef, 'EnumVal': rc.EnumVal, 'cp': rc.cp, 'Slice': rc.Slice})
            item = crate.resolve(crate.root, entry.split('::'))
            if item is None:
                out[entry] = ('crash', f'no entry {entry}')
                continue
            fn = c.fn_name(item)
            c.compile_all()
            f = c.env[fn.name]
        except rp.Refusal as r:
            out[entry] = ('refused', str(r))
            continue
        except Exception as x:  # noqa: BLE001
            out[entry] = ('crash', f'compile: {type(x).__name__}: {x}')
            continue
        try:
            v = drive(f(None))
            out[entry] = ('ok', show(v))
        except rt.FirmwareError as x:
            out[entry] = ('panic', f'{x}')
        except (rt.MatchError, ZeroDivisionError, IndexError, AssertionError, getattr(rt, "DivOverflow", ZeroDivisionError)) as x:
            out[entry] = ('panic', f'{type(x).__name__}: {x}')
        except rc.DataControl:
            out[entry] = ('crash', 'run: DataControl')
        except RecursionError:
            out[entry] = ('crash', 'run: RecursionError')
        except Exception as x:  # noqa: BLE001
            out[entry] = ('crash', f'run: {type(x).__name__}: {x}')
    return out

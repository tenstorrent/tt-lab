# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Run fuzz programs through the checker's front end, compiled from the program's LLBC as a replay would, and return
each entry's value. Pure Python: the checker directory comes in as an argument.

run(entries, llbc, overflow_checks) -> {entry: ('ok', text) | ('refused', 'file:line: msg') | ('panic', msg) |
                                       ('crash', msg)}
  entries: paths like 'p3::fuzz_main'; each must be a function of no arguments returning an integer (u64), which is
  printed as Rust prints it, so the comparison with the rustc-built program is textual; `llbc`: the program's
  llbc_compile.Llbc; overflow_checks: as the program was built (its header's `// overflow-checks: on`).

python3 rs_run.py REGRESS DIR: each case of REGRESS (regress.rs) as DIR/L<line>.rs, for Charon (rules.py).
"""

import os
import sys
import types

_ck = None


def load(checker_dir):
    global _ck
    if checker_dir not in sys.path:
        sys.path.insert(0, checker_dir)
    import rs_compile, rs_rt  # noqa: E401
    _ck = types.SimpleNamespace(rs_compile=rs_compile, rs_rt=rs_rt)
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


def cases(text):
    """regress.rs's cases, each as (its first line, its text after blank lines up to that line), so that a refusal names
    the file's line."""
    lines = text.split('\n')
    starts = []
    for i, line in enumerate(lines):
        j = i
        while lines[j].startswith('//'):
            j += 1
        if j > i and not lines[i - 1] and lines[j].startswith('mod '):
            starts.append(i)
    return [(a + 1, '\n' * a + '\n'.join(lines[a:b])) for a, b in zip(starts, starts[1:] + [len(lines)])]


def run(entries, llbc, overflow_checks=False):
    rc, rt = _ck.rs_compile, _ck.rs_rt
    out = {}
    for entry in entries:
        sites = []
        try:
            c = rc.Compiler(sites, llbc, overflow_checks=overflow_checks)
            c.env.update(rt.names())
            if f'crate::{entry}' not in llbc.by_fq:
                out[entry] = ('crash', f'no entry {entry}')
                continue
            fn = c.fn_name(llbc.item(c, f'crate::{entry}'))
            c.compile_all()
            f = c.env[fn.name]
        except rc.Refusal as r:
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
        except (rt.DivOverflow, ZeroDivisionError, IndexError, AssertionError) as x:
            out[entry] = ('panic', f'{type(x).__name__}: {x}')
        except rc.DataControl:
            out[entry] = ('crash', 'run: DataControl')
        except RecursionError:
            out[entry] = ('crash', 'run: RecursionError')
        except Exception as x:  # noqa: BLE001
            out[entry] = ('crash', f'run: {type(x).__name__}: {x}')
    return out


def main():
    regress, out = sys.argv[1:3]
    os.makedirs(out, exist_ok=True)
    with open(regress) as f:
        text = f.read()
    for line, case in cases(text):
        with open(os.path.join(out, f'L{line}.rs'), 'w') as f:
            f.write(case)


if __name__ == '__main__':
    main()

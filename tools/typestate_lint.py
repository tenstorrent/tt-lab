#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""brisc.cpp's typed stages don't go around src/typestate.h (Python 3.12+, standard library only).

Usage: python3 tools/typestate_lint.py src/brisc.cpp
       python3 tools/typestate_lint.py --self-test

The typed stages (TYPED below) go through typestate.h for every NoC read, fence and BRISC access to L1: no raw
noc_read_to_l1_async_id/noc_read_to_l1_async, no noc_wait_outstanding_id on an ID (a literal or a noc_id role), no
FENCE() or FENCE_L1(), no PHYS_WR32, PHYS_RD32 or volatile pointer casts. So their loads go through view() and their
stores through store() or write() and publish(), and those fences can't be left out.
Exit status 1 with one line per finding.
"""

import argparse
import io
import re
import sys
import unittest

TYPED = [
    'rms_norm_to_bf16_vector',
    'attention_scores_partial',
    'attention_stats_load',
    'attention_stats_read',
]

RAW = [
    (re.compile(r'\bnoc_read_to_l1_async(_id)?\s*\('), 'a raw NoC read (use the typed noc_read_to_l1_async_id<Id>)'),
    (re.compile(r'\bnoc_wait_outstanding_id(0\b|\s*\(\s*(\d|noc_id::))'),
     'a wait on a NoC ID (wait on the read token)'),
    (re.compile(r'\bFENCE(_L1)?\s*\('), 'a raw fence (view() and publish() fence)'),
    (re.compile(r'\bPHYS_WR32\s*\('), 'a raw store (store() or write(), then publish())'),
    (re.compile(r'\bPHYS_RD32\s*\(|\(\s*(const\s+)?volatile\b'), 'a raw L1 pointer (view() or write())'),
]


def functions(src):
    """name -> (first line number, body lines) for each function defined at column 0 (brisc.cpp is clang-formatted:
    a definition's signature starts at column 0 and its body ends at the next line that is exactly '}')."""
    lines = src.split('\n')
    out = {}
    i = 0
    while i < len(lines):
        m = re.match(r'^[A-Za-z\[].*?\b(\w+)\(', lines[i])
        if m and not lines[i].startswith(('struct', 'enum', 'namespace', 'using', 'typedef')):
            j = i
            while j < len(lines) and not lines[j].rstrip().endswith(('{', ';')):
                j += 1
            if j < len(lines) and lines[j].rstrip().endswith('{'):
                k = j + 1
                while k < len(lines) and lines[k] != '}':
                    k += 1
                out.setdefault(m[1], (i + 1, lines[j + 1:k]))
                i = k
        i += 1
    return out


def code(line):
    return re.sub(r'"(\\.|[^"])*"', '""', line).split('//')[0]


def lint(src, typed=TYPED):
    found = []
    fns = functions(src)
    for name in typed:
        if name not in fns:
            found.append(f'typed stage {name} not found')
            continue
        first, body = fns[name]
        for n, line in enumerate(body):
            for pattern, what in RAW:
                if pattern.search(code(line)):
                    found.append(f'{first + 1 + n}: {name}: {what}')
    return found


def lint_one(src):
    return lint(src, ['rms_norm_to_bf16_vector'])


class SelfTest(unittest.TestCase):
    STAGE = ('static void rms_norm_to_bf16_vector(uint32_t a) {\n'
             '    auto read = noc_read_to_l1_async_id<1u>(weight, buffer);\n'
             '    set_base_cfg(L1Base::Unpack0, a);\n'
             '}\n')

    def test_clean(self):
        self.assertEqual(lint_one(self.STAGE), [])

    def test_raw(self):
        for bad in ('noc_read_to_l1_async_id(1u, c, s, d, n);', 'noc_read_to_l1_async(c, s, d, n);',
                    'noc_wait_outstanding_id(1u);', 'noc_wait_outstanding_id(noc_id::second);',
                    'noc_wait_outstanding_id0();', 'FENCE();', 'FENCE_L1();',
                    'PHYS_WR32(a, 0u);', 'x = ((volatile float *)a)[0];'):
            found = lint_one(self.STAGE.replace('    set_base_cfg(', f'    {bad}\n    set_base_cfg('))
            self.assertEqual(len(found), 1, bad)
        self.assertEqual(lint_one(self.STAGE.replace('    set_base_cfg(', '    // FENCE() in a comment\n    set_base_cfg(')), [])
        self.assertEqual(lint_one('static void other() {\n    FENCE();\n}\n'),
                         ['typed stage rms_norm_to_bf16_vector not found'])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('source', nargs='?')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        tests = unittest.defaultTestLoader.loadTestsFromTestCase(SelfTest)
        output = io.StringIO()
        passed = unittest.TextTestRunner(output).run(tests).wasSuccessful()
        sys.stderr.write('' if passed else output.getvalue())
        return not passed
    if not args.source:
        parser.error('a source file is required')
    with open(args.source) as f:
        found = lint(f.read())
    for line in found:
        print(f'{args.source}:{line}')
    return 1 if found else 0


if __name__ == '__main__':
    sys.exit(main())

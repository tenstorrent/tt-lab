# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Regression cases from fuzzing: each regress/*.rs is a minimized program (one `mod NAME { ... pub fn fuzz_main() ->
u64 }`) whose header records rustc's answer (`// rustc: VALUE;` or `// rustc: PANIC;`), or `// expect: refused LINE`
for a construct the checker must refuse at that line. Runs the checker only (pure Python; rustc's answers were
recorded when the case was made, for a 32-bit target with -C overflow-checks=off).

Usage: python3 regress.py --checker DIR [CASE.rs ...]   (default: every case in regress/)
Exit 0 when every case passes.
"""

import argparse
import glob
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rs_run  # noqa: E402


def check(path):
    text = open(path).read()
    mod = re.search(r'^mod (\w+) \{', text, re.M)
    entry = f'{mod[1]}::fuzz_main'
    ck = rs_run.run(text, [entry])[entry]
    m = re.search(r'^// rustc: (\S+?);', text, re.M)
    if m:
        want = m[1]
        if want == 'PANIC':
            return ck[0] == 'panic', f'want a panic, got {ck}'
        return ck == ('ok', want), f'want {want}, got {ck}'
    m = re.search(r'^// expect: refused (\d+)', text, re.M)
    if m:
        ok = ck[0] == 'refused' and re.match(rf'[\w.]+:{m[1]}:', ck[1]) is not None
        return ok, f'want a refusal at line {m[1]}, got {ck}'
    return False, 'no expectation in the header'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checker', required=True)
    ap.add_argument('cases', nargs='*')
    args = ap.parse_args()
    rs_run.load(args.checker)
    cases = args.cases or sorted(glob.glob(os.path.join(HERE, 'regress', '*.rs')))
    bad = 0
    for c in cases:
        ok, why = check(c)
        print(f'{"ok  " if ok else "FAIL"} {os.path.basename(c)}{"" if ok else ": " + why}')
        bad += not ok
    print(f'{len(cases) - bad}/{len(cases)} pass')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()

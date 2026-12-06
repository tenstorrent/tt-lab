#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Paired A/B device timing of two tt-lab builds (Python 3.12+, standard library only).

Usage: python3 tools/ab.py A B --min-effect PERCENT --ledger PATH [--pairs N] [--stage NAME]
                           [--numerical] -- run --hf CHECKPOINT_DIR --device|--sim PATH -p PROMPT -n N ...
       python3 tools/ab.py --self-test

Each timed run is the given tt-lab run command plus --check --profile, so every
run's logits must match its own device proxy exactly; a failed check ends the
comparison as failed. Runs are serial and interleaved as balanced pairs
(AB, BA, AB, ...) after one discarded warmup run of each binary. The metric is
the --profile device cycles/token of one stage (default total), never host
time. Without --numerical, both binaries must also produce identical token
streams. Both must be PROFILE=1 builds (make.py --env PROFILE=1): a release
build's firmware has no stage marks and refuses --profile.

The result is the mean of per-pair relative differences (B - A) / A with a 95%
percentile bootstrap interval over pairs. With minimum effect E: an interval
entirely below -E means B is faster, entirely above E slower, entirely within
[-E, E] no difference, and anything else inconclusive. The pair count and E are
fixed before running. The ledger holds one JSON line per comparison, including
SHA-256 hashes of both binaries and of every file argument, and the raw
per-run cycles. A comparison of the same binaries, inputs, arguments, and stage
already in the ledger is refused whatever its outcome, so an inconclusive
result is never rerun until it decides.
"""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import tempfile
import unittest


class AbError(Exception):
    pass


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            digest.update(chunk)
    return digest.hexdigest()


def run_once(binary, args, stage):
    result = subprocess.run([binary, *args, "--check", "--profile"], capture_output=True, text=True)
    if result.returncode or not re.search(r"logits exact match: \d+ tokens", result.stdout):
        tail = (result.stdout + result.stderr).strip().splitlines()[-5:]
        raise AbError(f"{binary}: check failed (exit {result.returncode}): " + " | ".join(tail))
    cycles = {name.strip(): int(value) for name, value in
              re.findall(r"^  (\S[^\n]*?)\s+(\d+) cycles/token", result.stderr, re.M)}
    if stage not in cycles:
        raise AbError(f"{binary}: no '{stage}' cycles/token in --profile output")
    return cycles[stage], re.findall(r"next token (-?\d+)", result.stdout)


def interval(differences, seed, resamples=10000):
    rng = random.Random(seed)
    n = len(differences)
    means = sorted(sum(rng.choices(differences, k=n)) / n for _ in range(resamples))
    return means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]


def verdict(low, high, min_effect):
    if high < -min_effect:
        return "B faster"
    if low > min_effect:
        return "B slower"
    if -min_effect <= low and high <= min_effect:
        return "no difference"
    return "inconclusive"


def compare(a, b, args, min_effect, ledger, pairs=10, stage="total", numerical=False, seed=0):
    if pairs < 5:
        raise AbError("at least 5 pairs are required")
    if not 0 < min_effect < 1:
        raise AbError("minimum effect must be a fraction in (0, 1)")
    if "--check" in args or "--profile" in args:
        raise AbError("--check and --profile are added to every run")
    inputs = {arg: sha256(arg) for arg in args if os.path.isfile(arg)}
    key = {"a": sha256(a), "b": sha256(b), "inputs": inputs, "args": args, "stage": stage}
    if ledger.exists():
        for line in ledger.read_text().splitlines():
            entry = json.loads(line)
            if {k: entry[k] for k in key} == key:
                raise AbError(f"already in {ledger}: {entry['verdict']}")
    entry = {**key, "pairs": pairs, "min_effect": min_effect, "numerical": numerical, "seed": seed,
             "runs": []}
    try:
        streams = {}
        for name, binary in (("a", a), ("b", b)):
            _, streams[name] = run_once(binary, args, stage)
        if streams["a"] != streams["b"] and not numerical:
            raise AbError("token streams differ; pass --numerical for an intended numerical change")
        for i in range(pairs):
            order = (("a", a), ("b", b)) if i % 2 == 0 else (("b", b), ("a", a))
            cycles = {}
            for name, binary in order:
                cycles[name], stream = run_once(binary, args, stage)
                if stream != streams[name]:
                    raise AbError(f"{binary}: token stream changed between runs")
            entry["runs"].append([cycles["a"], cycles["b"]])
        differences = [(cb - ca) / ca for ca, cb in entry["runs"]]
        low, high = interval(differences, seed)
        entry.update(mean=sum(differences) / pairs, low=low, high=high, verdict=verdict(low, high, min_effect))
    except AbError as e:
        entry.update(verdict="failed", error=str(e))
    with open(ledger, "a") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


FAKE = '''#!/usr/bin/env python3
import sys
from pathlib import Path
counter = Path(sys.argv[0]).with_suffix(".count")
count = int(counter.read_text()) if counter.exists() else 0
counter.write_text(str(count + 1))
cycles, check, token = {cycles}, {check!r}, {token}
if count == {fail_run}:
    check = False
for position in range(2):
    print(f"device 2-layer token {{position + 1}}/2 command 0.1 s, next token {{token + position}}")
if not check:
    sys.exit("sim/device-proxy mismatch at token 0")
print("device logits exact match: 2 tokens, 201088 values each")
print("profile: 2 tokens, shard 0 BRISC timeline (includes waits and overlap)", file=sys.stderr)
print(f"  rms norm   {{cycles // 4:12d}} cycles/token   25.0%", file=sys.stderr)
print(f"  total      {{cycles + (7 * count + {phase}) % 5:12d}} cycles/token", file=sys.stderr)
'''


class Tests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name)
        self.ledger = self.path / "ledger.jsonl"
        self.model = self.path / "libttsim.so"
        self.model.write_bytes(b"weights")
        self.args = ["run", "--sim", str(self.model), "-n", "2"]

    def tearDown(self):
        self.directory.cleanup()

    def fake(self, name, cycles, check=True, token=7, fail_run=-1, phase=0):
        path = self.path / name
        path.write_text(FAKE.format(cycles=cycles, check=check, token=token, fail_run=fail_run, phase=phase))
        path.chmod(0o755)
        return str(path)

    def test_verdicts(self):
        for low, high, expected in ((-0.03, -0.02, "B faster"), (0.02, 0.03, "B slower"),
                                    (-0.004, 0.004, "no difference"), (-0.02, 0.004, "inconclusive"),
                                    (-0.008, -0.002, "inconclusive"), (-0.006, 0.006, "inconclusive")):
            with self.subTest(low=low, high=high):
                self.assertEqual(verdict(low, high, 0.005), expected)

    def test_interval(self):
        differences = [0.01 * (i % 3) - 0.01 for i in range(12)]
        self.assertEqual(interval(differences, 0), interval(differences, 0))
        low, high = interval(differences, 0)
        self.assertLessEqual(low, sum(differences) / 12)
        self.assertGreaterEqual(high, sum(differences) / 12)
        self.assertEqual(interval([0.02] * 8, 1), (0.02, 0.02))

    def test_faster_and_ledger(self):
        a, b = self.fake("a", 100000), self.fake("b", 90000)
        entry = compare(a, b, self.args, 0.005, self.ledger, pairs=6)
        self.assertEqual(entry["verdict"], "B faster")
        self.assertEqual(len(entry["runs"]), 6)
        self.assertEqual(entry["inputs"], {str(self.model): hashlib.sha256(b"weights").hexdigest()})
        self.assertEqual(entry["a"], sha256(a))
        # Warmups, then AB, BA, AB, ...: each binary's own run counter places its pair.
        self.assertEqual([r[0] - 100000 for r in entry["runs"]], [7 * k % 5 for k in range(1, 7)])
        self.assertEqual(json.loads(self.ledger.read_text()), entry)
        for pairs, effect in ((6, 0.005), (20, 0.01)):
            with self.subTest(pairs=pairs), self.assertRaisesRegex(AbError, "already in"):
                compare(a, b, self.args, effect, self.ledger, pairs=pairs)
        self.assertEqual(compare(a, b, self.args, 0.005, self.ledger, pairs=6, stage="rms norm")["verdict"],
                         "B faster")
        self.model.write_bytes(b"other weights")
        self.assertEqual(compare(a, b, self.args, 0.005, self.ledger, pairs=6)["verdict"], "B faster")
        self.assertEqual(len(self.ledger.read_text().splitlines()), 3)

    def test_no_difference_and_inconclusive(self):
        entry = compare(self.fake("a", 100000), self.fake("b", 100000), self.args, 0.005, self.ledger)
        self.assertEqual(entry["verdict"], "no difference")
        entry = compare(self.fake("c", 100), self.fake("d", 100, phase=2), self.args, 0.005, self.ledger)
        self.assertEqual(entry["verdict"], "inconclusive")

    def test_failed(self):
        for b, stage, message in ((self.fake("b", 90000, check=False), "total", "check failed"),
                                      (self.fake("c", 90000, fail_run=4), "total", "check failed"),
                                      (self.fake("d", 90000, token=8), "total", "token streams differ"),
                                      (self.fake("e", 90000), "missing", "no 'missing' cycles/token")):
            with self.subTest(b=b):
                entry = compare(self.fake(f"a{b[-1]}", 100000), b, self.args, 0.005, self.ledger, stage=stage)
                self.assertEqual(entry["verdict"], "failed")
                self.assertIn(message, entry["error"])
        entry = compare(self.fake("a", 100000), self.fake("f", 80000, token=8), self.args, 0.005, self.ledger,
                        numerical=True)
        self.assertEqual(entry["verdict"], "B faster")
        self.assertEqual(len(self.ledger.read_text().splitlines()), 5)

    def test_rejections(self):
        a = self.fake("a", 100)
        for pairs, effect, args in ((4, 0.005, self.args), (10, 0.005, self.args + ["--profile"]),
                                    (10, 0.005, self.args + ["--check"]), (10, 0, self.args), (10, 1, self.args)):
            with self.subTest(pairs=pairs, effect=effect, args=args), self.assertRaises(AbError):
                compare(a, a, args, effect, self.ledger, pairs=pairs)
        self.assertFalse(self.ledger.exists())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("a", nargs="?")
    parser.add_argument("b", nargs="?")
    parser.add_argument("--min-effect", type=float, help="percent")
    parser.add_argument("--ledger", type=Path)
    parser.add_argument("--pairs", type=int, default=10)
    parser.add_argument("--stage", default="total")
    parser.add_argument("--numerical", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    argv = sys.argv[1:]
    split = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:split])
    args.args = argv[split + 1:]
    if args.self_test:
        tests = unittest.defaultTestLoader.loadTestsFromTestCase(Tests)
        output = io.StringIO()
        passed = unittest.TextTestRunner(output).run(tests).wasSuccessful()
        sys.stderr.write("" if passed else output.getvalue())
        return not passed
    if not args.b or not args.args or args.min_effect is None or args.ledger is None:
        parser.error("A, B, run arguments, --min-effect, and --ledger are required")
    try:
        entry = compare(args.a, args.b, args.args, args.min_effect / 100, args.ledger, args.pairs, args.stage,
                        args.numerical)
    except (AbError, OSError) as e:
        print(e, file=sys.stderr)
        return 1
    if entry["verdict"] == "failed":
        print(f"failed: {entry['error']}")
        return 1
    print(f"{entry['verdict']}: {args.stage} {100 * entry['mean']:+.2f}% "
          f"[{100 * entry['low']:+.2f}%, {100 * entry['high']:+.2f}%], {args.pairs} pairs, "
          f"minimum effect {args.min_effect}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())

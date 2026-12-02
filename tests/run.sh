#!/usr/bin/env bash
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

checkpoint=${GPT_OSS_TEST_CHECKPOINT:-$HOME/models/gpt-oss-20b-hf}

actual=$(_out/tt-lab tokenize --hf "$checkpoint" -p 'How do you like your steak?' | tail -n 1)
expected='tokens (7): [5299, 621, 481, 1299, 634, 67314, 30]'
[[ "$actual" == "$expected" ]]

actual=$(_out/tt-lab tokenize --hf "$checkpoint" -p $'HTTPServer can\x27t count 123456 — café 中文 👋\nNext line.' | tail -n 1)
expected='tokens (16): [17893, 6444, 8535, 3605, 220, 7633, 19354, 2733, 30469, 83711, 61138, 233, 198, 7695, 2543, 13]'
[[ "$actual" == "$expected" ]]

# Split as Hugging Face tokenizers splits: whitespace runs, and Unicode classes the same in every locale.
actual=$(_out/tt-lab tokenize --hf "$checkpoint" -p $'\n\n\n  \t\r\n x  y   z' | tail -n 1)
expected='tokens (8): [2499, 256, 7709, 1215, 220, 342, 256, 579]'
[[ "$actual" == "$expected" ]]
actual=$(_out/tt-lab tokenize --hf "$checkpoint" -p $'def f(x):\n    return x**2  # comment\n\n\tif a!=b: pass' | tail -n 1)
expected='tokens (19): [1314, 285, 4061, 1883, 271, 622, 1215, 410, 17, 220, 1069, 5375, 279, 1224, 261, 11408, 65, 25, 1853]'
[[ "$actual" == "$expected" ]]
actual=$(_out/tt-lab tokenize --hf "$checkpoint" -p 'Ελληνικά русский עברית العربية हिन्दी 한국어 日本語' | tail -n 1)
expected='tokens (12): [10303, 75237, 33428, 172163, 128301, 6277, 33968, 191681, 52971, 5959, 17428, 40909]'
[[ "$actual" == "$expected" ]]
actual=$(_out/tt-lab tokenize --hf "$checkpoint" -p $'e\u0301 \u00e9 \ufb01 \u2160\u2161 \u00bd \u0663\u0664 \u2070 \U0001d400 \U0001F600\U0001F680' | tail -n 1)
expected='tokens (21): [68, 13430, 1212, 99462, 220, 172768, 134901, 220, 27124, 220, 81473, 98713, 220, 37127, 108, 220, 91362, 222, 88038, 112927, 222]'
[[ "$actual" == "$expected" ]]

# BPE merging is O(n log n) in a word's length: 100,000 letters with no split point, in well under the timeout.
actual=$(timeout 10 _out/tt-lab tokenize --hf "$checkpoint" -p "$(head -c 100000 /dev/zero | tr '\0' a)" | tail -n 1)
[[ "$actual" == "tokens (12500): [117525, "* ]]

# Special tokens' text: special tokens by default, ordinary text with --text.
actual=$(_out/tt-lab tokenize --hf "$checkpoint" -p '<|start|>user<|message|>hi<|end|>' | tail -n 1)
[[ "$actual" == 'tokens (5): [200006, 1428, 200008, 3686, 200007]' ]]
actual=$(_out/tt-lab tokenize --hf "$checkpoint" --text -p '<|start|>user<|message|>hi<|end|>' | tail -n 1)
[[ "$actual" == 'tokens (17): [27, 91, 5236, 91, 29, 1428, 27, 91, 3938, 91, 29, 3686, 27, 91, 419, 91, 29]' ]]

# A conversation in Harmony, as openai-harmony 0.0.8 renders it.
conversation=$(mktemp)
trap 'rm -f "$conversation"' EXIT
cat > "$conversation" <<'JSON'
{"messages": [{"role": "system", "content": "You help with math."}, {"role": "user", "content": "What is 2+2?"}, {"role": "assistant", "content": "4"}, {"role": "user", "content": "And 3*3?"}], "date": "2026-12-01"}
JSON
actual=$(_out/tt-lab harmony --hf "$checkpoint" -f "$conversation" | tail -n 1)
[[ "$actual" == 'tokens (103): [200006, 17360, 200008, 3575, 553, 17554, 162016, 11, 261, 4410, 6439, 2359, 22203, 656, 7788, 17527, 558, 87447, 100594, 25, 220, 1323, 19, 12, 3218, 198, 6576, 3521, 25, 220, 1323, 21, 12, 899, 12, 2290, 279, 30377, 289, 25, 14093, 279, 2, 13888, 18403, 25, 8450, 11, 49159, 11, 1721, 13, 21030, 2804, 413, 7360, 395, 1753, 3176, 13, 200007, 200006, 77944, 200008, 2, 68406, 279, 3575, 1652, 483, 13324, 13, 200007, 200006, 1428, 200008, 4827, 382, 220, 17, 10, 17, 30, 200007, 200006, 173781, 200005, 17196, 200008, 19, 200007, 200006, 1428, 200008, 3436, 220, 18, 9, 18, 30, 200007, 200006, 173781]' ]]

# serve's HTTP handling, on the fake engine over loopback.
python3 tests/serve.py _out/tt-lab --hf "$checkpoint"

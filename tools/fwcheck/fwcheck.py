#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Static check of the Rust firmware's cross-tile protocols, replayed from its source (Python 3.12+, stdlib only).

Usage: python3 fwcheck.py --src SRC --gen GEN [--quick] [--image NAME] [--only TEXT]
  SRC: the crate's src directory (src/fw); GEN: its generated modules (_out/fw/gen).

The checker is three parts: the Rust-subset front end (rs_parse.py, rs_compile.py, rs_rt.py), the replay engine and
hardware model (engine.py), which know nothing of this firmware, and the host model
(host_model.py: the mesh of tiles and the host, the firmware's trusted layer and loading, the scenarios, the router
oracle). What it checks: host_model.py's docstring.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from host_model import main  # noqa: E402

if __name__ == '__main__':
    sys.exit(main())

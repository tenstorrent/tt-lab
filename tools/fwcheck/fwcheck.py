#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Static check of the Rust firmware's cross-tile protocols, replayed from its LLBC (Python 3.12+, stdlib only).

Usage: python3 fwcheck.py --llbc LLBC [--image NAME] [--only TEXT]
  LLBC: each image's crate as Charon writes it, LLBC/NAME/brisc.llbc, and the host's, LLBC/host.llbc (_out/fw).

The checker is three parts: the front end (llbc_compile.py, over rs_compile.py's runtime and rs_rt.py), the replay
engine and hardware model (engine.py), which know nothing of this firmware, and the host model (host_model.py: the
mesh of tiles and the host, the firmware's trusted layer and loading, the scenarios, the router oracle).
What it checks: host_model.py's docstring.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from host_model import main  # noqa: E402

if __name__ == '__main__':
    sys.exit(main())

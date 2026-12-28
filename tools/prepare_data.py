#!/usr/bin/env python3
# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Licensed under the Apache License, Version 2.0
"""Manual entry for the shared standalone preparation workflow."""

import sys
from pathlib import Path

if __name__ in {"__main__", "__mp_main__"}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from verl_speco.data.prepare_cli import main

if __name__ == "__main__":
    main()

# SPDX-License-Identifier: MIT-0
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
"""Single-file plugin for `--tool-parser-plugin` / `--reasoning-parser-plugin`.

Needs the plugin dir on PYTHONPATH (or sys.path edit below). Prefer the
entry-point route (PYTHONPATH only); this file is the fallback.
"""
import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
if _here not in sys.path:
    sys.path.insert(0, _here)

import ergo_vllm_plugin  # noqa: E402

ergo_vllm_plugin.register()

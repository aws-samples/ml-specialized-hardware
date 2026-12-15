#!/bin/bash
# SPDX-License-Identifier: MIT-0
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# usage: make_model_dir.sh FP8_DIR OUT_DIR
# Symlinks all files from FP8_DIR into OUT_DIR except config.json, which is copied with quantization_config removed.
set -euo pipefail
SRC=$(readlink -f "$1"); DST=$2
mkdir -p "$DST"
for f in "$SRC"/*; do b=$(basename "$f"); [ "$b" = config.json ] || ln -sfn "$f" "$DST/$b"; done
python3 - "$SRC/config.json" "$DST/config.json" <<'PY'
import json, sys
c = json.load(open(sys.argv[1])); c.pop("quantization_config", None)
json.dump(c, open(sys.argv[2], "w"), indent=1)
PY
echo "model dir ready: $DST"

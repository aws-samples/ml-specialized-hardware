# SPDX-License-Identifier: MIT-0
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
"""Optional: merge the routed and shared TP all-reduces in Ergo decode into one (enable with ERGO_AR_MERGE=1).
Usage: python -I apply_ar_merge.py PATH/TO/vllm_neuron/model/ergo/model.py   (works with or without patch 0003)."""
import sys, shutil
p = sys.argv[1]; s = open(p).read()
old = """        if self.tp_group.world_size > 1:
            routed = self.tp_group.all_reduce(routed)
            shared = self.tp_group.all_reduce(shared)
        return routed, shared
"""
new = """        if self.tp_group.world_size > 1 and _AR_MERGE:
            H = routed.shape[-1]
            both = self.tp_group.all_reduce(torch.cat([routed, shared], dim=-1))
            routed, shared = both[..., :H], both[..., H:]
        elif self.tp_group.world_size > 1:
            routed = self.tp_group.all_reduce(routed)
            shared = self.tp_group.all_reduce(shared)
        return routed, shared
"""
assert s.count(old) == 1 and "_AR_MERGE" not in s, "unexpected model.py (already patched or different)"
flag = "_AR_MERGE = __import__('os').environ.get('ERGO_AR_MERGE') == '1'  # merge routed+shared decode all-reduce\n"
i = s.index("\nMOE_TKG_MAX_TOKENS")  # module-level, read once (never inside traced code)
s = s[:i + 1] + flag + s[i + 1:]
shutil.copy(p, p + ".pre_armerge"); open(p, "w").write(s.replace(old, new)); print("patched", p)

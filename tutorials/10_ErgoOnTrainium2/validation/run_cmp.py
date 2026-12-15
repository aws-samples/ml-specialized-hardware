# SPDX-License-Identifier: MIT-0
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
import sys, json, torch
from vllm import LLM, SamplingParams
TOKENS = [2, 1051, 3874, 5012, 220, 9021, 17, 4410, 872, 31337, 6, 12000]
model, outp = sys.argv[1], sys.argv[2]
llm = LLM(model=model, max_model_len=512, max_num_seqs=4, max_num_batched_tokens=128,
          enable_prefix_caching=False, tensor_parallel_size=16, enable_expert_parallel=True,
          max_logprobs=-1, logprobs_mode="raw_logits", async_scheduling=False,
          additional_config={"neuron_config": {"num_batched_tokens_buckets": [128], "num_seqs_buckets": [4], "max_logprobs": -1}})
o = llm.generate([{"prompt_token_ids": TOKENS}], SamplingParams(max_tokens=1, temperature=0.0, logprobs=-1))
lp = o[0].outputs[0].logprobs[0]
t = torch.full((262144,), float("-inf"))
for k, v in lp.items(): t[int(k)] = float(v.logprob)
torch.save(t, outp)
print("CMP_DONE", t.topk(5))

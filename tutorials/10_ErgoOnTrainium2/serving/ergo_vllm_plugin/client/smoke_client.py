#!/usr/bin/env python3
# SPDX-License-Identifier: MIT-0
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
"""Ergo coding-demo smoke client for an OpenAI-compatible vLLM endpoint.

  python smoke_client.py [--base-url http://127.0.0.1:8000/v1] [--model ergo-1] \
      [--only tools,stream,long] [--long-lens 8192,32768] [--no-think]

Cases:
  tools   tool-calling round trip (read_file / run_tests): model call -> fake
          tool result -> final answer; checks finish_reason, parsed JSON args,
          tool_call ids, reasoning field.
  stream  streaming completion: TTFT (first reasoning OR content OR tool delta),
          TTFT-to-first-content, TPOT = (t_last - t_first) / (n_tokens - 1).
  long    N-token prompt (default 8K, 32K): TTFT + TPOT for a short answer.
          Prompt length is calibrated with the server's /tokenize.
Only talks to the URL given (default localhost).
"""
import argparse
import json
import os
import sys
import time
import urllib.request

from openai import OpenAI

TOOLS = [
    {"type": "function", "function": {
        "name": "read_file", "description": "Read a file from the repository.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "repo-relative path"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "run_tests", "description": "Run the project's test suite.",
        "parameters": {"type": "object", "properties": {"target": {"type": "string"}, "verbose": {"type": "boolean"}}}}},
]
SYSTEM = "You are a coding agent. Use the tools to inspect code and run tests before answering."
FAKE_FS = {"utils.py": "def add(a, b):\n    return a - b  # BUG\n"}


def delta_fields(delta):
    reasoning = getattr(delta, "reasoning", None) or getattr(delta, "reasoning_content", None)
    if reasoning is None and getattr(delta, "model_extra", None):
        reasoning = delta.model_extra.get("reasoning") or delta.model_extra.get("reasoning_content")
    return reasoning, delta.content, delta.tool_calls


def stream_once(client, model, messages, extra_body, max_tokens, tools=None):
    t0 = time.perf_counter()
    first = first_content = last = None
    n_chunks = 0
    reasoning, content, calls, usage, finish = "", "", {}, None, None
    stream = client.chat.completions.create(
        model=model, messages=messages, tools=tools, max_tokens=max_tokens, stream=True,
        stream_options={"include_usage": True, "continuous_usage_stats": True}, extra_body=extra_body)
    for ch in stream:
        now = time.perf_counter()
        if ch.usage:
            usage = ch.usage
        if not ch.choices:
            continue
        c = ch.choices[0]
        r, t, tc = delta_fields(c.delta)
        if r or t or tc:
            n_chunks += 1
            first = first or now
            last = now
            if t and first_content is None:
                first_content = now
        reasoning += r or ""
        content += t or ""
        for x in tc or []:
            s = calls.setdefault(x.index, {"id": None, "name": "", "args": ""})
            s["id"] = x.id or s["id"]
            if x.function:
                s["name"] += x.function.name or ""
                s["args"] += x.function.arguments or ""
        finish = c.finish_reason or finish
    n_tok = usage.completion_tokens if usage else None
    m = {
        "ttft_s": None if first is None else first - t0,
        "ttft_content_s": None if first_content is None else first_content - t0,
        "e2e_s": (last or time.perf_counter()) - t0,
        "completion_tokens": n_tok, "prompt_tokens": usage.prompt_tokens if usage else None,
        "chunks": n_chunks,
    }
    if first and last and n_tok and n_tok > 1:
        m["tpot_ms"] = (last - first) / (n_tok - 1) * 1000
        m["decode_tok_per_s"] = (n_tok - 1) / (last - first) if last > first else None
    return reasoning, content, [calls[i] for i in sorted(calls)], finish, m


def case_tools(client, model, extra):
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": "utils.py add() returns wrong results. Fix it, then run the tests."}]
    ok = True
    for turn in range(6):
        r = client.chat.completions.create(model=model, messages=msgs, tools=TOOLS, tool_choice="auto",
                                           max_tokens=2048, extra_body=extra)
        m = r.choices[0].message
        rc = getattr(m, "reasoning", None) or getattr(m, "reasoning_content", None) or (m.model_extra or {}).get("reasoning")
        print(f"[tools] turn {turn}: finish={r.choices[0].finish_reason} reasoning={'yes' if rc else 'no'} "
              f"content={(m.content or '')[:80]!r} tool_calls={[(t.function.name, t.function.arguments) for t in (m.tool_calls or [])]}")
        am = {"role": "assistant", "content": m.content or "", "tool_calls": [
            {"id": t.id, "type": "function", "function": {"name": t.function.name, "arguments": t.function.arguments}}
            for t in (m.tool_calls or [])] or None}
        if rc:
            am["reasoning_content"] = rc
        msgs.append({k: v for k, v in am.items() if v is not None})
        if not m.tool_calls:
            break
        for t in m.tool_calls:
            try:
                args = json.loads(t.function.arguments)
            except Exception as e:
                print(f"[tools] FAIL: unparsable arguments {t.function.arguments!r}: {e}")
                return False
            if t.function.name == "read_file":
                out = FAKE_FS.get(args.get("path"), "FileNotFoundError")
            elif t.function.name == "run_tests":
                out = "1 failed, 0 passed: test_add (assert add(1,2)==3)"
            else:
                print(f"[tools] FAIL: unknown tool {t.function.name}")
                ok = False
                out = "unknown tool"
            msgs.append({"role": "tool", "tool_call_id": t.id, "content": out})
    else:
        print("[tools] FAIL: no final answer after 6 turns")
        ok = False
    print(f"[tools] {'PASS' if ok else 'FAIL'}")
    return ok


def case_stream(client, model, extra):
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": "Write a Python function that merges two sorted lists, with a docstring and 3 pytest tests."}]
    rs = []
    for i in range(3):  # first run includes warmup/compile effects
        reasoning, content, calls, finish, m = stream_once(client, model, msgs, extra, 512)
        print(f"[stream] run {i}: {json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()})} finish={finish} "
              f"reasoning_chars={len(reasoning)} content_chars={len(content)}")
        rs.append(m)
    return all(m["ttft_s"] is not None for m in rs)


def filler(client, base, model, target_tokens):
    """Code-like filler calibrated to ~target_tokens with the server's /tokenize."""
    unit = ("def handler_{i}(request):\n    value = request.get('key_{i}', {i})\n"
            "    if value > {i}:\n        return {{'status': 'ok', 'value': value * {i}}}\n    return {{'status': 'skip'}}\n\n")
    def build(n): return "".join(unit.format(i=i) for i in range(n))
    def count(text):
        body = json.dumps({"model": model, "prompt": text, "add_special_tokens": False}).encode()
        req = urllib.request.Request(base.replace("/v1", "") + "/tokenize", body, {"Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(req, timeout=120))["count"]
    n = max(1, target_tokens // 45)
    for _ in range(4):
        c = count(build(n))
        if abs(c - target_tokens) < target_tokens * 0.02:
            break
        n = max(1, int(n * target_tokens / c))
    return build(n), count(build(n))


def case_long(client, base, model, extra, lens):
    ok = True
    for L in lens:
        text, c = filler(client, base, model, L - 200)
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": "Here is code:\n\n" + text + "\n\nHow many functions are defined above? Answer with one number."}]
        try:
            reasoning, content, calls, finish, m = stream_once(client, model, msgs, extra, 64)
        except Exception as e:
            print(f"[long {L}] FAIL: {e}")
            ok = False
            continue
        print(f"[long {L}] filler_tokens={c} " + json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()})
              + f" finish={finish} answer={content[:60]!r}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=os.environ.get("ERGO_BASE_URL", "http://127.0.0.1:8000/v1"))
    ap.add_argument("--model", default="ergo-1")
    ap.add_argument("--only", default="tools,stream,long")
    ap.add_argument("--long-lens", default="8192,32768")
    ap.add_argument("--no-think", action="store_true", help="chat_template_kwargs enable_thinking=false")
    a = ap.parse_args()
    client = OpenAI(base_url=a.base_url, api_key="EMPTY", timeout=3600, max_retries=0)
    extra = {"chat_template_kwargs": {"enable_thinking": False}} if a.no_think else {}
    ok = True
    for name in a.only.split(","):
        if name == "tools":
            ok &= case_tools(client, a.model, extra)
        elif name == "stream":
            ok &= case_stream(client, a.model, extra)
        elif name == "long":
            ok &= case_long(client, a.base_url, a.model, extra, [int(x) for x in a.long_lens.split(",")])
    print("OVERALL", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

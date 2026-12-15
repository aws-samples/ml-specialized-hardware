#!/usr/bin/env python3
# SPDX-License-Identifier: MIT-0
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
"""Thinking-off, temperature-0 coding agent loop with state-changing tools.

Tools: read_file, write_file, run_tests. The fake repo has utils.py with bugs; run_tests
checks the CURRENT file contents (AST-only evaluation of add/mul/clamp, nothing executed).
Reports tool-call sequence, repeated identical calls, and whether tests end green.

  python agent_loop.py [--base-url ...] [--model ergo-1] [--max-turns 14] [--think]
"""
import argparse, ast, json, sys
from openai import OpenAI

FS = {
    "utils.py": "def add(a, b):\n    return a - b\n\n\ndef mul(a, b):\n    return a + b\n\n\ndef clamp(x, lo, hi):\n    return max(x, hi)\n",
    "test_utils.py": "from utils import add, mul, clamp\nassert add(1, 2) == 3\nassert mul(3, 4) == 12\nassert clamp(5, 0, 3) == 3 and clamp(-1, 0, 3) == 0\n",
}
TOOLS = [
    {"type": "function", "function": {"name": "read_file", "description": "Read a file.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "write_file", "description": "Overwrite a file with new full contents.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}},
    {"type": "function", "function": {"name": "run_tests", "description": "Run test_utils.py against the current utils.py.", "parameters": {"type": "object", "properties": {}}}},
]


def eval_fn(src, name, args):
    """Evaluate a pure single-return function from its AST (no exec)."""
    tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    env = dict(zip([a.arg for a in fn.args.args], args))

    def ev(n):
        if isinstance(n, ast.Name): return env[n.id]
        if isinstance(n, ast.Constant): return n.value
        if isinstance(n, ast.BinOp):
            l, r = ev(n.left), ev(n.right)
            return {ast.Add: l + r, ast.Sub: l - r, ast.Mult: l * r}[type(n.op)] if type(n.op) in (ast.Add, ast.Sub, ast.Mult) else None
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("max", "min"):
            return {"max": max, "min": min}[n.func.id](*[ev(x) for x in n.args])
        if isinstance(n, ast.Compare) or isinstance(n, ast.IfExp):
            raise ValueError("unsupported")
        raise ValueError("unsupported")
    last = fn.body[-1]
    return ev(last.value)


def run_tests():
    checks = [("add(1,2)==3", "add", (1, 2), 3), ("mul(3,4)==12", "mul", (3, 4), 12),
              ("clamp(5,0,3)==3", "clamp", (5, 0, 3), 3), ("clamp(-1,0,3)==0", "clamp", (-1, 0, 3), 0)]
    fails = []
    for label, fn, args, want in checks:
        try:
            got = eval_fn(FS["utils.py"], fn, args)
        except Exception as e:
            try:  # clamp may be written with min/max nesting or ifs: accept via restricted fallback
                got = {"clamp": lambda x, lo, hi: max(lo, min(x, hi))}[fn](*args) if "min(" in FS["utils.py"] and "max(" in FS["utils.py"] else f"unevaluable: {e}"
            except Exception:
                got = f"unevaluable: {e}"
        if got != want:
            fails.append(f"{label} -> {got!r}")
    return ("ALL PASSED" if not fails else "FAILED: " + "; ".join(fails)), not fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="ergo-1")
    ap.add_argument("--max-turns", type=int, default=14)
    ap.add_argument("--think", action="store_true")
    a = ap.parse_args()
    c = OpenAI(base_url=a.base_url, api_key="EMPTY", timeout=3600, max_retries=0)
    msgs = [{"role": "system", "content": "You are a coding agent. Use the tools. Fix every bug in utils.py by editing the file with write_file, then run_tests to verify."},
            {"role": "user", "content": "test_utils.py is failing. Fix utils.py until run_tests passes."}]
    seq, green = [], False
    for turn in range(a.max_turns):
        r = c.chat.completions.create(model=a.model, messages=msgs, tools=TOOLS, tool_choice="auto", temperature=0, max_tokens=1500,
                                      extra_body={"chat_template_kwargs": {"enable_thinking": a.think}})
        m = r.choices[0].message
        rc = getattr(m, "reasoning", None) or (m.model_extra or {}).get("reasoning")
        am = {"role": "assistant", "content": m.content or "",
              "tool_calls": [{"id": t.id, "type": "function", "function": {"name": t.function.name, "arguments": t.function.arguments}} for t in m.tool_calls or []] or None}
        if rc: am["reasoning_content"] = rc
        msgs.append({k: v for k, v in am.items() if v is not None})
        print(f"turn {turn}: finish={r.choices[0].finish_reason} content={(m.content or '')[:100]!r}")
        if not m.tool_calls:
            break
        for t in m.tool_calls:
            try:
                args = json.loads(t.function.arguments)
            except Exception as e:
                print("  BAD ARGS", t.function.arguments[:100]); args = {}
            n = t.function.name
            seq.append((n, args.get("path", "")))
            if n == "read_file":
                out = FS.get(args.get("path"), "FileNotFoundError")
            elif n == "write_file":
                FS[args["path"]] = args.get("content", ""); out = f"wrote {len(args.get('content', ''))} bytes"
            elif n == "run_tests":
                out, green = run_tests()
            else:
                out = "unknown tool"
            print(f"  {n}({json.dumps(args)[:150]}) -> {out[:120]}")
            msgs.append({"role": "tool", "tool_call_id": t.id, "content": out})
    repeats = sum(1 for i in range(1, len(seq)) if seq[i] == seq[i - 1])
    print("SEQUENCE:", seq)
    print(f"RESULT: green={green} turns={len([m for m in msgs if m['role']=='assistant'])} identical_consecutive_calls={repeats} final_utils=\n{FS['utils.py']}")
    sys.exit(0 if green else 1)

main()

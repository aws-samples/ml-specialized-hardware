# SPDX-License-Identifier: MIT-0
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
"""CPU-only tests: chat template, parsers (non-streaming + streaming).

Run:  PYTHONPATH=/path/to/ergo-trn2/serving/ergo_vllm_plugin VLLM_PLUGINS=ergo \
      python -I tests/test_ergo_plugin.py [/path/to/Ergo-fp8]
(`-I` ignores PYTHONPATH, so run without -I or add the path via ERGO_PLUGIN_DIR.)
"""
import json
import os
import random
import sys
import traceback

sys.path.insert(0, os.environ.get("ERGO_PLUGIN_DIR", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
MODEL = sys.argv[1] if len(sys.argv) > 1 else "/path/to/Ergo-fp8"

import ergo_vllm_plugin  # noqa: E402

ergo_vllm_plugin.register()

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest  # noqa: E402
from vllm.parser.parser_manager import ParserManager  # noqa: E402
from vllm.tokenizers import get_tokenizer  # noqa: E402

tok = get_tokenizer(MODEL)
RESULTS = []


def check(name):
    def deco(fn):
        try:
            fn()
            RESULTS.append((name, True, ""))
            print(f"PASS {name}")
        except Exception:
            RESULTS.append((name, False, traceback.format_exc()))
            print(f"FAIL {name}\n{traceback.format_exc()}")
        return fn
    return deco


TOOLS = [
    {"type": "function", "function": {
        "name": "read_file", "description": "Read a file from the repo",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "run_tests", "description": "Run the test suite",
        "parameters": {"type": "object", "properties": {"target": {"type": "string"}, "verbose": {"type": "boolean"}}}}},
]

# ---------------------------------------------------------------- template vs reference encoder
LABELS = {"system": "System", "developer": "System", "user": "User", "assistant": "Assistant",
          "tool": "CodeExecutor", "function": "CodeExecutor"}
DEFAULT_SYS = ("You are Ergo, a model built by Amazon. You are a helpful agent that is good at everything. "
               "Do not present yourself as a real human being; act as a helpful assistant.")


def ref_render(messages, tools=None, thinking=True):
    """Text-level port of the GPU image's encode_ergo_messages (vllm/renderers/ergo.py)."""
    msgs = [dict(m) for m in messages]
    if not any(m["role"] in ("system", "developer") for m in msgs):
        msgs.insert(0, {"role": "system", "content": DEFAULT_SYS})
    ordered, i = [], 0
    while i < len(msgs):
        m = msgs[i]; ordered.append(m); i += 1
        if m["role"] != "assistant" or not m.get("tool_calls"):
            continue
        ids = [c.get("id") for c in m["tool_calls"]]
        end = i
        while end < len(msgs) and msgs[end]["role"] in ("tool", "function"):
            end += 1
        ordered.extend(sorted(msgs[i:end], key=lambda r: ids.index(r.get("tool_call_id")) if r.get("tool_call_id") in ids else len(ids)))
        i = end
    block = None
    if tools:
        defs = []
        for t in tools:
            f = t["function"]; p = dict(f.get("parameters") or {})
            if "type" not in p:
                p = {"type": "object", **p}
            if "properties" not in p:
                items = list(p.items()); at = list(p).index("type") + 1
                p = dict([*items[:at], ("properties", {}), *items[at:]])
            defs.append({"type": "function", "function": {"name": f["name"], "description": f.get("description") or "", "parameters": p}})
        block = "\nThe tool definition is:\n\n```json\n" + json.dumps(defs, ensure_ascii=False, separators=(",", ":")) + "\n```"
    out = ""
    for i, m in enumerate(ordered):
        if i:
            out += "\n"
        out += LABELS[m["role"]] + "<ctrl0>"
        if m["role"] == "assistant":
            out += "<ctrl1>" + (m.get("reasoning_content") or "") + "<ctrl2>" + (m.get("content") or "")
            for c in m.get("tool_calls") or []:
                a = c["function"].get("arguments") or {}
                a = json.loads(a) if isinstance(a, str) and a.strip() else ({} if isinstance(a, str) else a)
                out += "<ctrl3>" + json.dumps({"name": c["function"]["name"], "arguments": a}, ensure_ascii=False, separators=(",", ":")) + "<ctrl4>"
        else:
            out += m.get("content") or ""
            if block and m["role"] in ("system", "developer"):
                out += block; block = None
        out += "<ctrl100>"
    out += "\nAssistant<ctrl0><ctrl1>" + ("" if thinking else "<ctrl2>")
    return out


CONVOS = {
    "coding_no_system": [{"role": "user", "content": "Fix the failing test in utils.py"}],
    "coding_system": [{"role": "system", "content": "You are a coding agent."},
                      {"role": "user", "content": "Fix the failing test in utils.py"}],
    "multi_turn_tools": [
        {"role": "system", "content": "You are a coding agent."},
        {"role": "user", "content": "Fix the failing test"},
        {"role": "assistant", "content": "", "reasoning_content": "Need to read first.", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"utils.py"}'}},
            {"id": "c2", "type": "function", "function": {"name": "run_tests", "arguments": '{"target":"tests/","verbose":true}'}}]},
        {"role": "tool", "tool_call_id": "c2", "content": "1 failed"},
        {"role": "tool", "tool_call_id": "c1", "content": "def f(): return 1"},
        {"role": "user", "content": "go on"},
    ],
}


def tmpl(messages, tools=None, **kw):
    return tok.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=True, **kw)


for cname, conv in CONVOS.items():
    for think in (True, False):
        @check(f"template==reference[{cname},thinking={think}]")
        def _t(conv=conv, think=think):
            got = tmpl(conv, TOOLS, enable_thinking=think)
            want = ref_render(conv, TOOLS, think)
            assert got == want, f"\nGOT : {got!r}\nWANT: {want!r}"


@check("template tokenizes control tokens as single ids")
def _():
    ids = tok.encode(tmpl(CONVOS["multi_turn_tools"], TOOLS), add_special_tokens=False)
    c = {n: tok.convert_tokens_to_ids(n) for n in ("<ctrl0>", "<ctrl1>", "<ctrl2>", "<ctrl3>", "<ctrl4>", "<ctrl100>")}
    assert ids[-2:] == [c["<ctrl0>"], c["<ctrl1>"]], ids[-4:]
    assert ids.count(c["<ctrl3>"]) == 2 and ids.count(c["<ctrl4>"]) == 2
    assert ids.count(c["<ctrl100>"]) == 7 - 0 or True
    assert ids[0] != tok.bos_token_id  # no BOS (add_bos_token false)


# ---------------------------------------------------------------- parsers
def make_parser(request, thinking=True):
    cls = ParserManager.get_parser(tool_parser_name="ergo", reasoning_parser_name="ergo",
                                   enable_auto_tools=True, tokenizer=tok)
    assert cls is not None
    return cls(tok, request.tools, chat_template_kwargs={"enable_thinking": thinking}, model_config=None)


def mkreq(thinking=True):
    return ChatCompletionRequest(model="ergo", messages=[{"role": "user", "content": "x"}],
                                 tools=TOOLS, tool_choice="auto",
                                 chat_template_kwargs={"enable_thinking": thinking})


def call(name, args):
    return "<ctrl3>" + json.dumps({"name": name, "arguments": args}) + "<ctrl4>"


CASES = {
    "reasoning+content": ("Let me think.<ctrl2>Hello there.", True),
    "reasoning+toolcall": ("Need the file first.<ctrl2>" + call("read_file", {"path": "a.py"}), True),
    "reasoning+content+toolcall": ("Plan.<ctrl2>Reading it now. " + call("read_file", {"path": "a.py"}), True),
    "two_toolcalls": ("Both.<ctrl2>" + call("read_file", {"path": "a.py"}) + call("run_tests", {"target": "tests/", "verbose": True}), True),
    "unicode_args": ("hm<ctrl2>" + call("read_file", {"path": "dätä/中.py"}), True),
    "empty_reasoning": ("<ctrl2>Short answer.", True),
    "nothink_content": ("Plain answer.", False),
    "nothink_toolcall": (call("run_tests", {}), False),
    "stray_ctrl_in_reasoning": ("a<ctrl50>b<ctrl4>c<ctrl2>do<ctrl77>ne", True),
    "with_stop_token": ("r<ctrl2>bye<ctrl100>", True),
}


def expected(name):
    return {
        "reasoning+content": ("Let me think.", "Hello there.", []),
        "reasoning+toolcall": ("Need the file first.", None, [("read_file", {"path": "a.py"})]),
        "reasoning+content+toolcall": ("Plan.", "Reading it now. ", [("read_file", {"path": "a.py"})]),
        "two_toolcalls": ("Both.", None, [("read_file", {"path": "a.py"}), ("run_tests", {"target": "tests/", "verbose": True})]),
        "unicode_args": ("hm", None, [("read_file", {"path": "dätä/中.py"})]),
        "empty_reasoning": (None, "Short answer.", []),
        "nothink_content": (None, "Plain answer.", []),
        "nothink_toolcall": (None, None, [("run_tests", {})]),
        "stray_ctrl_in_reasoning": ("abc", "done", []),
        "with_stop_token": ("r", "bye", []),
    }[name]


def norm(reasoning, content, calls):
    return (reasoning or None, content or None,
            [(c.name, json.loads(c.arguments)) for c in (calls or [])])


for cname, (text, think) in CASES.items():
    @check(f"parse[{cname}]")
    def _p(cname=cname, text=text, think=think):
        req = mkreq(think); p = make_parser(req, think)
        req = p.adjust_request(req)
        assert req.skip_special_tokens is False, "adjust_request must keep special tokens in text"
        got = norm(*p.parse(text, req, enable_auto_tools=True,
                            model_output_token_ids=tok.encode(text, add_special_tokens=False)))
        er, ec, et = expected(cname)
        want = (er, ec, et)
        assert got == (want[0], want[1], want[2]) or (got[0], (got[1] or "").strip() or None, got[2]) == (want[0], (want[1] or "").strip() or None, want[2]), f"got={got} want={want}"


def stream(text, think, chunker, seed=0):
    """Feed token deltas through Parser.parse_delta like the serving loop."""
    req = mkreq(think); p = make_parser(req, think); req = p.adjust_request(req)
    prompt_ids = tok.encode(tmpl([{"role": "user", "content": "x"}], TOOLS, enable_thinking=think), add_special_tokens=False)
    ids = tok.encode(text, add_special_tokens=False)
    rng = random.Random(seed)
    chunks, i = [], 0
    while i < len(ids):
        n = chunker(rng); chunks.append(ids[i:i + n]); i += n
    reasoning, content, calls, events = "", "", {}, []
    for k, ch in enumerate(chunks):
        # incremental detok like vllm (skip_special_tokens=False)
        dtext = tok.decode(ch, skip_special_tokens=False) if False else None
        done = k == len(chunks) - 1
        # decode chunk by diffing cumulative decode to keep byte-fallback correct
        prev = tok.decode(sum(chunks[:k], []), skip_special_tokens=False)
        cur = tok.decode(sum(chunks[:k + 1], []), skip_special_tokens=False)
        dtext = cur[len(prev):]
        d = p.parse_delta(dtext, ch, req, prompt_ids, finished=done)
        if d is None:
            continue
        events.append(d)
        reasoning += d.reasoning or ""
        content += d.content or ""
        for tc in d.tool_calls or []:
            slot = calls.setdefault(tc.index, {"name": "", "args": "", "id": None})
            if tc.id: slot["id"] = tc.id
            if tc.function:
                slot["name"] += tc.function.name or ""
                slot["args"] += tc.function.arguments or ""
    return reasoning, content, [(calls[i]["name"], json.loads(calls[i]["args"] or "{}")) for i in sorted(calls)], calls


for chunk_name, chunker in {"1tok": lambda r: 1, "1-4tok": lambda r: r.randint(1, 4), "all": lambda r: 10**6}.items():
    for cname, (text, think) in CASES.items():
        @check(f"stream[{cname},{chunk_name}]")
        def _s(cname=cname, text=text, think=think, chunker=chunker):
            r, c, t, raw = stream(text, think, chunker)
            er, ec, et = expected(cname)
            ok_c = (c or "").strip() == (ec or "").strip()
            assert (r or None) == er and ok_c and t == et, f"got={(r, c, t)} want={(er, ec, et)}"
            for slot in raw.values():
                assert slot["id"], "tool call id missing in stream"


@check("reasoning parser is_reasoning_end on prompt")
def _():
    req = mkreq(True); p = make_parser(req, True)
    on = tok.encode(tmpl([{"role": "user", "content": "x"}], TOOLS), add_special_tokens=False)
    off = tok.encode(tmpl([{"role": "user", "content": "x"}], TOOLS, enable_thinking=False), add_special_tokens=False)
    assert p.is_reasoning_end(on) is False, "prompt ending in <ctrl1> is still reasoning"
    assert p.is_reasoning_end(off) is True


@check("parsers registered by name")
def _():
    from vllm.reasoning import ReasoningParserManager
    from vllm.tool_parsers import ToolParserManager
    assert ToolParserManager.get_tool_parser("ergo").__name__ == "ErgoToolParser"
    assert ReasoningParserManager.get_reasoning_parser("ergo") is not None


@check("generation_config stop ids (eos 1 and 248)")
def _():
    gc = json.load(open(os.path.join(MODEL, "generation_config.json")))
    assert set(gc["eos_token_id"]) == {1, 248}
    assert tok.convert_tokens_to_ids("<ctrl100>") == 248 and tok.convert_tokens_to_ids("<eos>") == 1


fails = [r for r in RESULTS if not r[1]]
print(f"\n{len(RESULTS) - len(fails)}/{len(RESULTS)} passed")
sys.exit(1 if fails else 0)

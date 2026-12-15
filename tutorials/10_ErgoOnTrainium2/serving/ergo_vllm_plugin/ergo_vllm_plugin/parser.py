# SPDX-License-Identifier: MIT-0
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
"""Ergo reasoning + tool-call parser for vLLM 0.32's ParserEngine.

An Ergo assistant turn, after the `<ctrl0><ctrl1>` opening of the prompt:

    ...reasoning...<ctrl2>content<ctrl3>{"name":"f","arguments":{...}}<ctrl4>

Ported from the GPU image's vllm/parser/ergo.py; the only change is that
the token constants come from ergo_vllm_plugin.tokens (the image's
vllm.tokenizers.ergo does not exist in vllm 0.32).
"""
from __future__ import annotations

import functools
import json
import re
from typing import TYPE_CHECKING

from vllm.parser.engine.adapters import make_adapters
from vllm.parser.engine.events import EventType
from vllm.parser.engine.parser_engine import ParserEngine
from vllm.parser.engine.parser_engine_config import (
    ParserEngineConfig,
    ParserState,
    Transition,
)
from vllm.parser.utils import extract_json_member_object

from .tokens import (
    FUNCTION_END,
    FUNCTION_START,
    INTERACTION_END,
    INTERACTION_START,
    REASONING_END,
    REASONING_START,
    resolve_thinking,
)

if TYPE_CHECKING:
    from vllm.tokenizers import TokenizerLike
    from vllm.tool_parsers.abstract_tool_parser import Tool


def _ergo_arg_converter(raw_args: str, partial: bool) -> str:
    # Arguments are sent once complete, re-serialized.
    if partial:
        return ""
    args = extract_json_member_object(raw_args, "arguments")
    return "{}" if args is None else json.dumps(json.loads(args), ensure_ascii=False)


def _drop(state: ParserState) -> Transition:
    return Transition(state, ())


@functools.cache
def ergo_config(thinking: bool = True) -> ParserEngineConfig:
    reasoning, content = ParserState.REASONING, ParserState.CONTENT
    return ParserEngineConfig(
        name="ergo",
        initial_state=reasoning if thinking else content,
        wait_for_reasoning=thinking,
        turn_boundary_tokens=frozenset((INTERACTION_START, INTERACTION_END)),
        terminals={
            "THINK_START": REASONING_START,
            "THINK_END": REASONING_END,
            "TOOL_START": FUNCTION_START,
            "TOOL_END": FUNCTION_END,
        },
        token_id_terminals={
            "THINK_START": REASONING_START,
            "THINK_END": REASONING_END,
            "TOOL_START": FUNCTION_START,
            "TOOL_END": FUNCTION_END,
        },
        transitions={
            (reasoning, "THINK_END"): Transition(content, (EventType.REASONING_END,)),
            (reasoning, "THINK_START"): _drop(reasoning),
            (reasoning, "TOOL_START"): _drop(reasoning),
            (reasoning, "TOOL_END"): _drop(reasoning),
            (content, "THINK_START"): Transition(reasoning, ()),
            (content, "THINK_END"): _drop(content),
            (content, "TOOL_START"): Transition(
                ParserState.TOOL_ARGS, (EventType.TOOL_CALL_START,)
            ),
            (content, "TOOL_END"): _drop(content),
            (ParserState.TOOL_ARGS, "TOOL_END"): Transition(
                content, (EventType.TOOL_CALL_END,)
            ),
        },
        arg_converter=_ergo_arg_converter,
        stream_arg_deltas=False,
        tool_args_json=True,
        strip_trailing_reasoning_whitespace=False,
        drop_whitespace_only_content_before_tools=False,
        strip_content_whitespace_with_tools=False,
    )


class _ControlAwareTokenizer:
    """The HF tokenizer only flags <pad>/<eos>/<bos>/<unk> as special; Ergo's
    GPU tokenizer flags every <ctrlN> piece. The engine drops special tokens
    that are not terminals, so expose all <ctrlN> pieces as special: stray
    control tokens are then dropped instead of leaking into text."""

    def __init__(self, inner) -> None:
        self._inner = inner
        vocab = inner.get_vocab()
        extra = sorted((i, t) for t, i in vocab.items() if _CTRL_RE.fullmatch(t))
        have = set(inner.all_special_ids)
        toks = list(inner.all_special_tokens)
        ids = list(inner.all_special_ids)
        for i, t in extra:
            if i not in have:
                toks.append(t)
                ids.append(i)
        self.all_special_tokens = toks
        self.all_special_ids = ids

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def __len__(self) -> int:
        return len(self._inner)


_CTRL_RE = re.compile(r"<ctrl\d+>")


class ErgoParser(ParserEngine):
    def __init__(
        self,
        tokenizer: "TokenizerLike",
        tools: "list[Tool] | None" = None,
        **kwargs,
    ) -> None:
        chat_kwargs = kwargs.get("chat_template_kwargs") or {}
        # A continued final message resumes after the reasoning block.
        thinking = resolve_thinking(chat_kwargs) and not chat_kwargs.get(
            "continue_final_message"
        )
        kwargs.setdefault("parser_engine_config", ergo_config(thinking))
        super().__init__(_ControlAwareTokenizer(tokenizer), tools, **kwargs)


ErgoParserReasoningAdapter, ErgoParserToolAdapter = make_adapters(ErgoParser)

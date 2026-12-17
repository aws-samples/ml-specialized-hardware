# SPDX-License-Identifier: MIT-0
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
"""Renderer that keeps user text from forging control tokens.

The chat template is rendered by the stock HfRenderer, but literal `<ctrlN>`
(and <bos>/<eos>/<pad>/<unk>) strings inside message content, tool results,
reasoning and tool definitions are first swapped for private-use sentinels. After
templating, the text is split on the sentinels: template-emitted control
tokens tokenize as single ids, sentinel pieces are encoded as plain text
(split_special_tokens=True), like the GPU image's split_special_tokens for
user content. Select with `--tokenizer-mode ergo`.
"""
import dataclasses
import re

from vllm.renderers.hf import HfRenderer

_LIT = re.compile(r"<(?:ctrl\d+|bos|eos|pad|unk)>")
_SENT = re.compile("(.*?)")


def sanitize(obj):
    """Deep-copy obj, replacing special-token literals in every string."""
    if isinstance(obj, str):
        obj = obj.replace("", "").replace("", "")
        return _LIT.sub(lambda m: "" + m.group(0)[1:-1] + "", obj)
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    return obj


def encode_split(tokenizer, text: str) -> list[int]:
    ids, pos = [], 0
    for m in _SENT.finditer(text):
        if m.start() > pos:
            ids += tokenizer.encode(text[pos:m.start()], add_special_tokens=False)
        ids += tokenizer.encode("<" + m.group(1) + ">", add_special_tokens=False,
                                split_special_tokens=True)
        pos = m.end()
    if pos < len(text):
        ids += tokenizer.encode(text[pos:], add_special_tokens=False)
    return ids


class ErgoRenderer(HfRenderer):
    def _tokenize_rendered(self, result):
        conversation, prompt = result
        tok = self.get_tokenizer()
        text = prompt.get("prompt") if isinstance(prompt, dict) else None
        if text is None and isinstance(prompt, dict) and prompt.get("prompt_token_ids"):
            text = tok.decode(prompt["prompt_token_ids"], skip_special_tokens=False)
        if isinstance(text, str) and "\ue000" in text:
            prompt = {k: v for k, v in prompt.items() if k != "prompt"}
            prompt["prompt_token_ids"] = encode_split(tok, text)
        return conversation, prompt

    def _prep(self, messages, params):
        messages = sanitize(messages)
        kw = getattr(params, "chat_template_kwargs", None)
        if kw and kw.get("tools"):
            params = dataclasses.replace(
                params, chat_template_kwargs={**kw, "tools": sanitize(kw["tools"])})
        return messages, params

    def render_messages(self, messages, params):
        messages, params = self._prep(messages, params)
        return self._tokenize_rendered(super().render_messages(messages, params))

    async def render_messages_async(self, messages, params):
        messages, params = self._prep(messages, params)
        return self._tokenize_rendered(await super().render_messages_async(messages, params))

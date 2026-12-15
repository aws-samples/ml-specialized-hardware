# SPDX-License-Identifier: MIT-0
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
"""Ergo chat-protocol control tokens (ids resolved from the tokenizer vocab)."""

INTERACTION_START = "<ctrl0>"   # after the role label: `Assistant<ctrl0>`
REASONING_START = "<ctrl1>"
REASONING_END = "<ctrl2>"
FUNCTION_START = "<ctrl3>"
FUNCTION_END = "<ctrl4>"
INTERACTION_END = "<ctrl100>"   # end of every turn; also an EOS id (248)


def resolve_thinking(chat_template_kwargs) -> bool:
    """Thinking is on unless the request sets enable_thinking=false
    (same switch the chat template reads)."""
    kwargs = chat_template_kwargs or {}
    return bool(kwargs.get("enable_thinking", True))

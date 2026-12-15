# SPDX-License-Identifier: MIT-0
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
from vllm.tool_parsers.tool_strict_level import ToolStrictLevel  # noqa: F401

from .parser import ErgoParserToolAdapter


class ErgoToolParser(ErgoParserToolAdapter):  # type: ignore[valid-type, misc]
    # No xgrammar structural-tag model for Ergo in vllm 0.32 (the GPU image
    # builds one by control-token id). So tool_choice=required/named is
    # handled by this parser like "auto" instead of by guided JSON decoding,
    # which the Neuron backend does not provide.
    structural_tag_model = None
    supports_required_and_named = False

# SPDX-License-Identifier: MIT-0
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
from .parser import ErgoParserReasoningAdapter

# Name under which the class is registered: --reasoning-parser ergo
ErgoReasoningParser = ErgoParserReasoningAdapter
__all__ = ["ErgoReasoningParser", "ErgoParserReasoningAdapter"]

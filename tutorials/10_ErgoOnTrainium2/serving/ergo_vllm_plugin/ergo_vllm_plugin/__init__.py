# SPDX-License-Identifier: MIT-0
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
"""Ergo serving plugin for vLLM 0.32 (no venv edits).

Loaded either as a `vllm.general_plugins` entry point (put this directory on
PYTHONPATH; the ergo_vllm_plugin-*.dist-info next to it carries the entry
point) or via the single-file `ergo_parser_plugin.py` passed to
--tool-parser-plugin / --reasoning-parser-plugin.

register() is idempotent and registers:
  * `--tool-call-parser ergo`, `--reasoning-parser ergo`
  * HF config for model_type=ergo if nobody else did
The chat template needs nothing: /path/to/Ergo-fp8/chat_template.jinja is
rendered by vllm's stock HF renderer (verified against the GPU renderer).
"""


def register() -> None:
    _register_config()
    _register_parsers()
    _register_renderer()


def _register_config() -> None:
    try:
        from transformers import AutoConfig
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING

        if "ergo" in CONFIG_MAPPING:
            return
        # Prefer the vllm-neuron config (what the model code expects).
        try:
            import vllm_neuron.model.ergo.config  # noqa: F401

            if "ergo" in CONFIG_MAPPING:
                return
        except Exception:
            pass
        from .config import ErgoConfig

        AutoConfig.register("ergo", ErgoConfig, exist_ok=True)
    except Exception as e:  # never break server start over config
        import logging

        logging.getLogger(__name__).warning("ergo config registration: %r", e)


def _register_parsers() -> None:
    from vllm.reasoning import ReasoningParserManager
    from vllm.tool_parsers import ToolParserManager

    ToolParserManager.register_lazy_module(
        "ergo", "ergo_vllm_plugin.tool_parser", "ErgoToolParser"
    )
    ReasoningParserManager.register_lazy_module(
        "ergo", "ergo_vllm_plugin.reasoning_parser", "ErgoReasoningParser"
    )


def _register_renderer() -> None:
    from vllm.renderers.registry import RENDERER_REGISTRY
    from vllm.tokenizers.registry import TokenizerRegistry

    if "ergo" not in TokenizerRegistry.tokenizers:
        TokenizerRegistry.register("ergo", "vllm.tokenizers.hf", "CachedHfTokenizer")
    if "ergo" not in RENDERER_REGISTRY.renderers:
        RENDERER_REGISTRY.register("ergo", "ergo_vllm_plugin.renderer", "ErgoRenderer")

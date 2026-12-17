# Serving
- `ergo_vllm_plugin/`: vLLM general plugin (entry point `ergo`): tokenizer mode, chat renderer, tool-call parser, reasoning parser;
  unit tests under `tests/`; client scripts under `client/` (`smoke_client.py`, `loadtest.py`, `agent_loop.py`).
  The `ergo_vllm_plugin-0.1.0.dist-info` directory carries the entry-point metadata; keep it next to the package on `PYTHONPATH`.
- `serve_validated.sh`: the configuration that has been brought up and answered requests (v0.1).
- `serve_template.sh`: parameterised variant. Not validated beyond the values used in `serve_validated.sh`.
- `client/serve_ergo.sh`: an early TP16 x DP4 skeleton from the design phase. NOT validated; kept for reference only.
Server binds to 127.0.0.1 only; put your own authenticated proxy in front if you need remote access.

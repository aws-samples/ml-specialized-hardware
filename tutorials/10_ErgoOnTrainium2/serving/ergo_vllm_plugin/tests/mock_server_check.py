# SPDX-License-Identifier: MIT-0
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
"""Run smoke_client.py against a canned localhost-only mock server (no model)."""
import json, subprocess, sys, threading, time, os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

STATE = {"turn": 0}

def chunk(delta=None, finish=None, usage=None):
    d = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "ergo-1",
         "choices": [{"index": 0, "delta": delta or {}, "finish_reason": finish}] if (delta is not None or finish) else []}
    if usage: d["usage"] = usage
    return "data: " + json.dumps(d) + "\n\n"

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, body, ctype="application/json"):
        self.send_response(200); self.send_header("Content-Type", ctype); self.end_headers(); self.wfile.write(body)
    def do_POST(self):
        n = int(self.headers["Content-Length"]); req = json.loads(self.rfile.read(n))
        if self.path == "/tokenize":
            return self._send(json.dumps({"count": len(req["prompt"]) // 4}).encode())
        if req.get("stream"):
            out = chunk({"role": "assistant", "reasoning": "think "})
            for i in range(10):
                time.sleep(0.01); out += chunk({"content": f"w{i} "})
            out += chunk({}, "stop") + chunk(None, None, {"prompt_tokens": 100, "completion_tokens": 11, "total_tokens": 111})
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
            self.wfile.write((out + "data: [DONE]\n\n").encode()); return
        STATE["turn"] += 1
        if STATE["turn"] == 1:
            msg = {"role": "assistant", "content": None, "reasoning": "need file", "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"utils.py\"}"}}]}
            fin = "tool_calls"
        elif STATE["turn"] == 2:
            msg = {"role": "assistant", "content": None, "tool_calls": [
                {"id": "call_2", "type": "function", "function": {"name": "run_tests", "arguments": "{}"}}]}
            fin = "tool_calls"
        else:
            msg = {"role": "assistant", "content": "Fixed."}; fin = "stop"
        self._send(json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": "ergo-1",
                               "choices": [{"index": 0, "message": msg, "finish_reason": fin}]}).encode())

srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
threading.Thread(target=srv.serve_forever, daemon=True).start()
port = srv.server_address[1]
here = os.path.dirname(os.path.abspath(__file__))
r = subprocess.run([sys.executable, os.path.join(here, "..", "client", "smoke_client.py"),
                    "--base-url", f"http://127.0.0.1:{port}/v1", "--long-lens", "8192,32768"], capture_output=True, text=True)
print(r.stdout[-3000:], r.stderr[-1500:]); sys.exit(r.returncode)

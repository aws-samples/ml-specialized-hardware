# SPDX-License-Identifier: MIT-0
# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
import os, subprocess, sys, threading
sys.argv = [sys.argv[0]]
sys.path.insert(0, os.path.dirname(__file__))
src = open(os.path.join(os.path.dirname(__file__), "mock_server_check.py")).read().split("srv = ThreadingHTTPServer")[0]
exec(src)
srv = ThreadingHTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
base = f"http://127.0.0.1:{srv.server_address[1]}/v1"
r = subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "..", "client", "loadtest.py"), "--base-url", base,
                    "--levels", "1,4", "--ramp", "8", "--out", "/tmp/mock_load.jsonl"], capture_output=True, text=True)
print(r.stdout[-2500:], r.stderr[-800:])

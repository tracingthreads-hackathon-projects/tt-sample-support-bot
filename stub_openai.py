"""A tiny local OpenAI-compatible server for offline runs: /v1/chat/completions and /v1/embeddings, non-streaming.

It lets the real openai, LangChain and LlamaIndex code paths (and their real tracing) run without a key or a bill.
Listens on 127.0.0.1 only, on a free port, in a background thread of the calling app.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def _reply(messages: list) -> str:
    last = next((m.get("content") for m in reversed(messages or []) if m.get("role") == "user"), "") or ""
    if isinstance(last, list):
        last = " ".join(p.get("text", "") for p in last if isinstance(p, dict))
    words = str(last).split()
    return "Offline answer: " + (" ".join(words[:12]) if words else "hello") + "."


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *args) -> None:  # quiet
        pass

    def _send(self, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self) -> None:  # noqa: N802
        size = int(self.headers.get("content-length") or 0)
        req = json.loads(self.rfile.read(size) or b"{}")
        now = int(time.time())
        if self.path.endswith("/chat/completions"):
            text = _reply(req.get("messages"))
            self._send({
                "id": "chatcmpl-offline", "object": "chat.completion", "created": now,
                "model": req.get("model", "gpt-4o-mini"),
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": len(text.split()), "total_tokens": 12 + len(text.split())},
            })
        elif self.path.endswith("/embeddings"):
            inputs = req.get("input")
            inputs = inputs if isinstance(inputs, list) else [inputs]
            data = []
            for i, t in enumerate(inputs):
                h = hashlib.sha256(str(t).encode()).digest()
                data.append({"object": "embedding", "index": i, "embedding": [b / 255 for b in h] * 48})
            self._send({"object": "list", "data": data, "model": req.get("model", "text-embedding-3-small"),
                        "usage": {"prompt_tokens": 8, "total_tokens": 8}})
        else:
            self.send_response(404)
            self.end_headers()


def serve() -> str:
    """Start the stub in the background; returns its base URL (…/v1)."""
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{srv.server_address[1]}/v1"

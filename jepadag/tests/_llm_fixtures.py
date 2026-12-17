"""Shared fixtures for the LLM adapter tests (not collected by pytest).

:class:`StubServer` is a real HTTP server on ``127.0.0.1`` (a thread, an ephemeral port)
that answers provider-shaped JSON and records every request it receives, headers
included.  No test in this suite talks to anything else.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

FAKE_KEY = "sk-test-DO-NOT-LOG-7f3a9c2e41b8"
KEY_ENV = "JEPADAG_TEST_LLM_KEY"


def openai_body(text: Any, *, finish: str = "stop", model: str = "stub-model", usage=(11, 7), **extra) -> dict:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish}],
        "usage": {"prompt_tokens": usage[0], "completion_tokens": usage[1], "total_tokens": sum(usage)},
        **extra,
    }


def ollama_body(text: Any, *, done_reason: str = "stop", model: str = "stub-model", usage=(11, 7)) -> dict:
    return {
        "model": model,
        "created_at": "2025-10-17T23:14:07.414671Z",
        "message": {"role": "assistant", "content": text},
        "done": True,
        "done_reason": done_reason,
        "prompt_eval_count": usage[0],
        "eval_count": usage[1],
    }


def anthropic_body(text: Any, *, stop_reason: str = "end_turn", model: str = "stub-model", usage=(11, 7),
                   blocks=None) -> dict:
    content = blocks if blocks is not None else [{"type": "text", "text": text}]
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop_reason,
        "usage": {"input_tokens": usage[0], "output_tokens": usage[1]},
    }


class StubServer:
    """``with StubServer(responder) as srv:`` -- ``srv.url`` is the base URL.

    ``responder(record) -> reply`` is called per request with ``record = {"path",
    "headers" (lower-cased names), "body" (parsed JSON), "n" (1-based request number),
    "method"}``.  GET requests are recorded and answered like POSTs.
    A reply is a dict (200 JSON), or a tuple ``(status, body)`` / ``(status, body,
    headers)`` where ``body`` is a dict, ``str`` or ``bytes``; ``{"sleep": seconds}`` as a
    4th tuple element delays the reply.  ``requests`` holds every record.
    """

    def __init__(self, responder: Callable[[dict], Any]) -> None:
        self.responder = responder
        self.requests: list[dict] = []
        self._lock = threading.Lock()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:  # silence
                pass

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(length)
                try:
                    body = json.loads(raw.decode("utf-8"))
                except ValueError:
                    body = None
                with outer._lock:
                    record = {
                        "path": self.path,
                        "method": self.command,
                        "headers": {k.lower(): v for k, v in self.headers.items()},
                        "body": body,
                        "n": len(outer.requests) + 1,
                    }
                    outer.requests.append(record)
                reply = outer.responder(record)
                status, payload, headers, opts = 200, reply, {}, {}
                if isinstance(reply, tuple):
                    status, payload = reply[0], reply[1]
                    headers = reply[2] if len(reply) > 2 else {}
                    opts = reply[3] if len(reply) > 3 else {}
                if opts.get("sleep"):
                    time.sleep(opts["sleep"])
                if isinstance(payload, (dict, list)):
                    data = json.dumps(payload).encode("utf-8")
                elif isinstance(payload, str):
                    data = payload.encode("utf-8")
                else:
                    data = payload
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    for name, value in headers.items():
                        self.send_header(name, value)
                    self.end_headers()
                    self.wfile.write(data)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            do_GET = do_POST  # noqa: N815 - a followed redirect would arrive as a GET; record it too

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(target=self._httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)

    @property
    def url(self) -> str:
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}"

    @property
    def count(self) -> int:
        return len(self.requests)

    def __enter__(self) -> "StubServer":
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)


def no_sleep(_seconds: float) -> None:
    return None


def log_text(log, run_id: str) -> str:
    """Everything the log holds for a run, as one string (payloads, ids and hashes)."""
    return json.dumps(
        [[e.seq, e.run_id, e.type, e.node_id, e.payload, e.prev_hash, e.hash] for e in log.read(run_id)],
        sort_keys=True,
    )


def count_events(log, run_id: str, type_: str, node_id: str | None = None, kind: str | None = None) -> int:
    return sum(
        1
        for e in log.read(run_id)
        if e.type == type_ and (node_id is None or e.node_id == node_id)
        and (kind is None or e.payload.get("kind") == kind)
    )


__all__ = [
    "FAKE_KEY",
    "KEY_ENV",
    "StubServer",
    "openai_body",
    "ollama_body",
    "anthropic_body",
    "no_sleep",
    "log_text",
    "count_events",
]

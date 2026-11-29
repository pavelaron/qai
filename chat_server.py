#!/usr/bin/env python3
"""Local chat UI for the Ollama model used by qai.

Start the server with:

    .venv/bin/python chat_server.py

Then open http://127.0.0.1:8765
"""

from __future__ import annotations

import json
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from main import OLLAMA_MODEL, OLLAMA_URL

STATIC_DIR = ROOT / "static"
OLLAMA_CHAT_URL = OLLAMA_URL.replace("/api/generate", "/api/chat")
HOST = "127.0.0.1"
PORT = 8765
ALLOWED_ROLES = {"system", "user", "assistant"}
MAX_MESSAGES = 100
MAX_CONTENT_LENGTH = 32_000
MAX_BODY_BYTES = 2_000_000
CONNECT_TIMEOUT = 10
STREAM_TIMEOUT = 300


class ChatHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(STATIC_DIR), **kwargs)

    def log_message(self, fmt, *args):
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/api/meta":
            self._send_json(
                200,
                {
                    "model": OLLAMA_MODEL,
                    "ollama": OLLAMA_CHAT_URL,
                },
            )
            return
        if path in ("/", "/index.html"):
            self.path = "/index.html"
        return super().do_GET()

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        if path != "/api/chat":
            self._send_json(404, {"error": "Not found."})
            return

        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = 0
        if length <= 0:
            self._send_json(400, {"error": "Request body must be JSON."})
            return
        if length > MAX_BODY_BYTES:
            self._send_json(413, {"error": "Request is too large."})
            return

        try:
            payload = json.loads(self.rfile.read(length))
        except json.JSONDecodeError:
            self._send_json(400, {"error": "Request body must be JSON."})
            return

        messages, error = validate_messages(payload)
        if error:
            self._send_json(400, {"error": error})
            return

        try:
            upstream = requests.post(
                OLLAMA_CHAT_URL,
                json={
                    "model": OLLAMA_MODEL,
                    "messages": messages,
                    "stream": True,
                },
                stream=True,
                timeout=(CONNECT_TIMEOUT, STREAM_TIMEOUT),
            )
        except requests.ConnectionError:
            self._send_json(
                502,
                {
                    "error": (
                        "Could not connect to Ollama at http://127.0.0.1:11434. "
                        "Start the Ollama server and try again."
                    )
                },
            )
            return
        except requests.Timeout:
            self._send_json(
                504,
                {
                    "error": "Ollama did not respond in time. Try again in a moment."
                },
            )
            return
        except requests.RequestException as exc:
            self._send_json(502, {"error": f"Ollama request failed: {exc}"})
            return

        if upstream.status_code != 200:
            try:
                detail = (upstream.text or "").strip()
            except Exception:
                detail = ""
            upstream.close()
            suffix = f" {detail[:300]}" if detail else ""
            self._send_json(
                502,
                {"error": f"Ollama returned HTTP {upstream.status_code}.{suffix}"},
            )
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache, no-transform")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        self.close_connection = True

        try:
            for raw in upstream.iter_lines(decode_unicode=False):
                if not raw:
                    continue
                try:
                    chunk = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if chunk.get("error"):
                    self._write_sse({"error": str(chunk["error"])})
                    break
                message = chunk.get("message") or {}
                content = message.get("content") or ""
                event = {}
                if content:
                    event["content"] = content
                if chunk.get("done"):
                    event["done"] = True
                if event:
                    self._write_sse(event)
                if chunk.get("done"):
                    break
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            upstream.close()

    def _write_sse(self, event):
        data = json.dumps(event, ensure_ascii=False)
        self.wfile.write(f"data: {data}\n\n".encode("utf-8"))
        self.wfile.flush()

    def _send_json(self, status, body):
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def validate_messages(payload):
    if not isinstance(payload, dict):
        return None, "Request body must be a JSON object."
    messages = payload.get("messages")
    if not isinstance(messages, list) or not messages:
        return None, "Send at least one chat message."
    if len(messages) > MAX_MESSAGES:
        return None, f"Conversation is too long (max {MAX_MESSAGES} messages)."
    cleaned = []
    for item in messages:
        if not isinstance(item, dict):
            return None, "Each message must have a role and content."
        role = item.get("role")
        content = item.get("content")
        if role not in ALLOWED_ROLES:
            return None, "Message role must be system, user, or assistant."
        if not isinstance(content, str):
            return None, "Message content must be a string."
        if len(content) > MAX_CONTENT_LENGTH:
            return None, "A message is too long."
        cleaned.append({"role": role, "content": content})
    if cleaned[-1]["role"] != "user" or not cleaned[-1]["content"].strip():
        return None, "The last message must be a non-empty user message."
    return cleaned, None


def main():
    index = STATIC_DIR / "index.html"
    if not index.is_file():
        print(f"Missing UI file: {index}", file=sys.stderr)
        sys.exit(1)

    server = ThreadingHTTPServer((HOST, PORT), ChatHandler)
    print(f"qai chat UI  →  http://{HOST}:{PORT}", flush=True)
    print(f"model         →  {OLLAMA_MODEL}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

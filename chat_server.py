#!/usr/bin/env python3
"""Local chat UI for the Ollama model used by qai.

Start the server with:

    .venv/bin/python chat_server.py

Then open http://127.0.0.1:8765

With --ibm, the first user question in a conversation runs the SWAP-test
ranking pipeline (one batched IBM job) and injects the top passages as
context. Follow-ups reuse that ranking unless you pass --rank-every.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from main import (
    DEFAULT_DOCS,
    OLLAMA_MODEL,
    OLLAMA_URL,
    _safe_exc_text,
    add_quantum_backend_args,
    apply_quantum_args,
    get_embedder,
    quantum_backend_info,
    retrieve_and_rank,
)

STATIC_DIR = ROOT / "static"
OLLAMA_CHAT_URL = OLLAMA_URL.replace("/api/generate", "/api/chat")
HOST = "127.0.0.1"
PORT = 8765
ALLOWED_ROLES = {"system", "user", "assistant"}
MAX_MESSAGES = 100
MAX_CONTENT_LENGTH = 32_000
MAX_BODY_BYTES = 2_000_000
MAX_CONVERSATION_ID_LENGTH = 80
CONNECT_TIMEOUT = 10
STREAM_TIMEOUT = 300

DOCS = DEFAULT_DOCS
RANK_EVERY = False
PIPELINE_LOCK = threading.Lock()
# Reuse SWAP-test results across follow-ups in the same conversation.
# Keyed by conversation id (when the UI sends one) and the first user question,
# so each chat tab keeps its own ranking and can skip extra IBM jobs.
RANKING_CACHE = {}


class ChatHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(STATIC_DIR), **kwargs)

    def log_message(self, fmt, *args):
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/api/meta":
            info = quantum_backend_info()
            self._send_json(
                200,
                {
                    "model": OLLAMA_MODEL,
                    "ollama": OLLAMA_CHAT_URL,
                    "backend": info["backend"],
                    "use_ibm": info["use_ibm"],
                    "shots": info["shots"],
                    "docs": DOCS,
                    "rank": "every" if RANK_EVERY else "first-question",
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

        conversation_id = conversation_id_from_payload(payload)

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache, no-transform")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        self.close_connection = True

        try:
            self._run_chat(messages, conversation_id)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _run_chat(self, messages, conversation_id=""):
        question = messages[-1]["content"].strip()
        ranking = None
        warning = None
        try:
            self._write_sse({"status": "Preparing SWAP-test ranking..."})
            ranking = resolve_ranking(
                messages,
                question,
                conversation_id=conversation_id,
                on_status=self._status,
            )
            if ranking:
                event = ranking_event(ranking)
                self._write_sse({"ranking": event, "status": ranking_status_line(event)})
        except Exception as exc:
            warning = (
                "Quantum ranking failed: "
                + _safe_exc_text(exc)
                + " Falling back to a direct chat answer."
            )
            print(warning, file=sys.stderr, flush=True)
            self._write_sse({"warning": warning, "status": warning})

        upstream_messages = messages
        if ranking and ranking.get("top_passages"):
            upstream_messages = messages_with_context(messages, ranking["top_passages"])

        try:
            self._status("Asking the local model...")
            upstream = requests.post(
                OLLAMA_CHAT_URL,
                json={
                    "model": OLLAMA_MODEL,
                    "messages": upstream_messages,
                    "stream": True,
                },
                stream=True,
                timeout=(CONNECT_TIMEOUT, STREAM_TIMEOUT),
            )
        except requests.ConnectionError:
            self._write_sse(
                {
                    "error": (
                        "Could not connect to Ollama at http://127.0.0.1:11434. "
                        "Start the Ollama server and try again."
                    )
                }
            )
            return
        except requests.Timeout:
            self._write_sse(
                {"error": "Ollama did not respond in time. Try again in a moment."}
            )
            return
        except requests.RequestException as exc:
            self._write_sse({"error": f"Ollama request failed: {exc}"})
            return

        if upstream.status_code != 200:
            try:
                detail = (upstream.text or "").strip()
            except Exception:
                detail = ""
            upstream.close()
            suffix = f" {detail[:300]}" if detail else ""
            self._write_sse(
                {"error": f"Ollama returned HTTP {upstream.status_code}.{suffix}"}
            )
            return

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
        finally:
            upstream.close()

    def _status(self, message):
        self._write_sse({"status": message})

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


def first_user_text(messages):
    for item in messages:
        if item["role"] == "user" and item["content"].strip():
            return item["content"].strip()
    return ""


def user_message_count(messages):
    return sum(1 for item in messages if item["role"] == "user")


def conversation_id_from_payload(payload):
    cid = payload.get("conversation_id")
    if not isinstance(cid, str):
        return ""
    cleaned = "".join(ch for ch in cid.strip() if ch.isprintable())
    return cleaned[:MAX_CONVERSATION_ID_LENGTH]


def cache_key(messages, conversation_id=""):
    question = first_user_text(messages).casefold()
    if not question:
        return ""
    if conversation_id:
        return f"{conversation_id}:{question}"
    return question


def ranking_event(ranking):
    return {
        "backend": ranking.get("backend"),
        "use_ibm": bool(ranking.get("use_ibm")),
        "shots": ranking.get("shots"),
        "circuits": ranking.get("circuits"),
        "job_id": ranking.get("job_id"),
        "reused": bool(ranking.get("reused")),
        "passages": ranking.get("top_passages") or [],
    }


def ranking_status_line(event):
    backend = event.get("backend") or "the configured backend"
    circuits = event.get("circuits")
    shots = event.get("shots")
    job_id = event.get("job_id")
    parts = [f"SWAP test on {backend}"]
    if circuits is not None:
        parts.append(f"{circuits} circuits")
    if shots is not None:
        parts.append(f"{shots} shots")
    if job_id:
        parts.append(f"job {job_id}")
    if event.get("reused"):
        parts.append("reused, no new job")
    return " · ".join(parts)


def log_ranking(ranking):
    backend = ranking.get("backend")
    circuits = ranking.get("circuits")
    shots = ranking.get("shots")
    job_id = ranking.get("job_id") or "none"
    tops = ", ".join(
        f"{item['score']:.3f}" for item in (ranking.get("top_passages") or [])
    )
    if ranking.get("reused"):
        print(
            f"SWAP test: reusing ranking from the first question "
            f"(backend={backend} circuits={circuits} shots={shots} "
            f"job_id={job_id}; no new IBM job)",
            flush=True,
        )
        return
    print(
        f"SWAP test complete: job_id={job_id} circuits={circuits} top={tops}",
        flush=True,
    )


def messages_with_context(messages, top_passages):
    top_context = "\n".join(f"- {item['text']}" for item in top_passages)
    system = (
        "Answer the user's question using ONLY the context below.\n\n"
        f"Context:\n{top_context}"
    )
    return [{"role": "system", "content": system}] + list(messages)


def resolve_ranking(messages, question, on_status=None, conversation_id=""):
    key = cache_key(messages, conversation_id)
    reuse = (not RANK_EVERY) and user_message_count(messages) > 1
    if reuse:
        cached = RANKING_CACHE.get(key) if key else None
        if cached:
            reused = dict(cached)
            reused["reused"] = True
            log_ranking(reused)
            if on_status:
                on_status(
                    "Skipping a new SWAP-test job for this follow-up "
                    "and reusing the first-question ranking."
                )
            return reused
        print(
            "SWAP test: follow-up with no cached ranking; answering from the "
            "conversation only (no new IBM job).",
            flush=True,
        )
        if on_status:
            on_status(
                "Skipping a new SWAP-test job for this follow-up. "
                "Start a new chat to rank a different question."
            )
        return None

    info = quantum_backend_info()
    print(
        f"SWAP test: backend={info['backend']} shots={info['shots']}",
        flush=True,
    )
    with PIPELINE_LOCK:
        ranking = retrieve_and_rank(question, DOCS, on_status=on_status)
    ranking["reused"] = False
    log_ranking(ranking)
    if key:
        RANKING_CACHE[key] = dict(ranking)
    return ranking


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Local chat UI for the Ollama model used by qai. "
            "Each new question is ranked with a quantum SWAP test; "
            "follow-ups reuse that ranking unless --rank-every is set."
        )
    )
    add_quantum_backend_args(parser)
    parser.add_argument(
        "--docs",
        type=int,
        default=DEFAULT_DOCS,
        metavar="N",
        help=f"Number of on-topic passages to generate (default: {DEFAULT_DOCS})",
    )
    parser.add_argument(
        "--rank-every",
        action="store_true",
        help=(
            "Run SWAP-test ranking on every user message. "
            "Default: only the first question in a conversation; "
            "follow-ups reuse that ranking and do not submit a new IBM job."
        ),
    )
    return parser.parse_args(argv)


def main():
    global DOCS, RANK_EVERY

    args = parse_args()
    if args.docs < 1:
        print("Please set --docs to an integer of at least 1.", file=sys.stderr)
        sys.exit(1)
    apply_quantum_args(args)
    DOCS = args.docs
    RANK_EVERY = bool(args.rank_every)

    index = STATIC_DIR / "index.html"
    if not index.is_file():
        print(f"Missing UI file: {index}", file=sys.stderr)
        sys.exit(1)

    print("Loading the embedding model…", flush=True)
    get_embedder()

    info = quantum_backend_info()
    server = ThreadingHTTPServer((HOST, PORT), ChatHandler)
    print(f"qai chat UI  →  http://{HOST}:{PORT}", flush=True)
    print(f"model         →  {OLLAMA_MODEL}", flush=True)
    rank_mode = "every user message" if RANK_EVERY else "first question in a chat, reuse on follow-ups"
    print(
        f"quantum       →  {info['backend']} ({info['shots']} shots, "
        f"{DOCS} on-topic passages; ranks the {rank_mode})",
        flush=True,
    )
    print("Press Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

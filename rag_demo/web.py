"""Hardened localhost-only HTTP server for the NovaSeal technical document assistant."""

from __future__ import annotations

import json
import re
import secrets
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Protocol

from .corpus import ROLES
from .model import ModelError

INDEX_PATH = Path(__file__).with_name("index.html")
SESSION_COOKIE = "demo_session"
TOKEN_HEADER = "X-Demo-Token"
TOKEN_PLACEHOLDER = "TOKEN_PLACEHOLDER"
NONCE_PLACEHOLDER = "NONCE_PLACEHOLDER"
SOCKET_TIMEOUT = 15
MAX_BODY_BYTES = 32768
MAX_QUESTION_CHARS = 2000

_FILE_ROUTE_RE = re.compile(r"^/files/([0-9a-f]{8})\.pdf$")
_PAGE_ROUTE_RE = re.compile(r"^/pages/([0-9a-f]{8}-p[0-9]{1,4})\.png$")


class _ReplyLike(Protocol):
    def as_json(self) -> dict[str, Any]: ...


class AssistantLike(Protocol):
    """Minimal backend contract required by the HTTP transport layer."""

    def new_session(self) -> tuple[str, str]: ...

    def state(self, session_id: str) -> dict[str, Any] | None: ...

    def switch_role(self, session_id: str, role: str) -> str: ...

    def asset(self, session_id: str, kind: str, identifier: str) -> tuple[Path, str] | None: ...

    def ask(self, session_id: str, conversation_id: str, question: str) -> _ReplyLike: ...


def _extract_session_cookie(cookie_headers: list[str] | None) -> str | None:
    """Extract a single non-empty demo_session cookie value, rejecting duplicates."""
    if not cookie_headers:
        return None
    found: list[str] = []
    for header in cookie_headers:
        for part in header.split(";"):
            name, sep, value = part.partition("=")
            if sep and name.strip() == SESSION_COOKIE:
                cleaned = value.strip()
                if cleaned:
                    found.append(cleaned)
    if len(found) != 1:
        return None
    return found[0]


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Unsupported JSON constant: {token!r}")


def _render_index(token: str, nonce: str) -> bytes:
    template = INDEX_PATH.read_text(encoding="utf-8")
    if TOKEN_PLACEHOLDER not in template or NONCE_PLACEHOLDER not in template:
        raise RuntimeError("index.html is missing required security placeholders.")
    rendered = template.replace(NONCE_PLACEHOLDER, nonce).replace(TOKEN_PLACEHOLDER, token)
    return rendered.encode("utf-8")


class DemoServer(ThreadingHTTPServer):
    """Localhost-bound threaded HTTP server carrying per-process security tokens."""

    daemon_threads = True

    def __init__(self, assistant: AssistantLike, port: int) -> None:
        self.assistant = assistant
        self.token = secrets.token_urlsafe(32)
        self.nonce = secrets.token_urlsafe(16)
        self.index_bytes = _render_index(self.token, self.nonce)
        super().__init__(("127.0.0.1", port), DemoRequestHandler)


class DemoRequestHandler(BaseHTTPRequestHandler):
    """Strict localhost request handler with CSRF, CSP, and payload boundary guards."""

    server: DemoServer
    timeout = SOCKET_TIMEOUT
    server_version = "NovaSealDemo"
    sys_version = ""

    def setup(self) -> None:
        self.request.settimeout(SOCKET_TIMEOUT)
        super().setup()

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def send_error(
        self,
        code: int,
        message: str | None = None,
        explain: str | None = None,
    ) -> None:
        if code < 200 or code in (204, 205, 304):
            self._send_bytes(code, "application/json; charset=utf-8", b"")
            return
        try:
            default_phrase = HTTPStatus(code).phrase
        except ValueError:
            default_phrase = "Error"
        self._send_json(
            code,
            {"error": {"code": "http_error", "message": message or default_phrase}},
        )

    def _send_security_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; connect-src 'self'; img-src 'self'; "
            f"script-src 'nonce-{self.server.nonce}'; style-src 'unsafe-inline'; "
            "frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
        )

    def _send_bytes(
        self,
        status: int,
        content_type: str,
        payload: bytes,
        extra_headers: tuple[tuple[str, str], ...] = (),
    ) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            for name, value in extra_headers:
                self.send_header(name, value)
            self._send_security_headers()
            self.end_headers()
            if getattr(self, "command", None) != "HEAD":
                self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            return

    def _send_json(self, status: int, body: dict[str, Any]) -> None:
        payload = json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", payload)

    def _send_api_error(self, status: int, code: str, message: str) -> None:
        self._send_json(status, {"error": {"code": code, "message": message}})

    def _valid_host(self) -> bool:
        return self.headers.get_all("Host") == [f"127.0.0.1:{self.server.server_port}"]

    def _valid_origin(self) -> bool:
        return self.headers.get_all("Origin") == [f"http://127.0.0.1:{self.server.server_port}"]

    def _valid_token(self) -> bool:
        values = self.headers.get_all(TOKEN_HEADER)
        if not values or len(values) != 1:
            return False
        return secrets.compare_digest(values[0], self.server.token)

    def _active_session(self) -> tuple[str, dict[str, Any]] | None:
        session_id = _extract_session_cookie(self.headers.get_all("Cookie"))
        if not session_id:
            return None
        state = self.server.assistant.state(session_id)
        if state is None:
            return None
        return session_id, state

    def _read_json_body(self) -> dict[str, Any]:
        if self.headers.get_all("Transfer-Encoding"):
            raise ValueError("Transfer-Encoding is not supported.")

        content_types = self.headers.get_all("Content-Type")
        if content_types != ["application/json"]:
            raise ValueError("Content-Type must be application/json.")

        content_lengths = self.headers.get_all("Content-Length")
        if not content_lengths or len(content_lengths) != 1:
            raise ValueError("Single Content-Length header is required.")

        raw_length = content_lengths[0].strip()
        if not raw_length.isdigit():
            raise ValueError("Content-Length must be a non-negative integer.")
        size = int(raw_length)
        if size <= 0 or size > MAX_BODY_BYTES:
            raise ValueError("Content-Length out of allowed range.")

        raw = self.rfile.read(size)
        if len(raw) != size:
            raise ValueError("Truncated request body.")

        parsed = json.loads(raw.decode("utf-8"), parse_constant=_reject_json_constant)
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object.")
        return parsed

    def do_GET(self) -> None:  # noqa: N802
        if not self._valid_host():
            self._send_api_error(403, "forbidden", "Forbidden.")
            return

        if self.path == "/":
            session_id, _conversation_id = self.server.assistant.new_session()
            cookie = f"{SESSION_COOKIE}={session_id}; HttpOnly; SameSite=Strict; Path=/"
            self._send_bytes(
                200,
                "text/html; charset=utf-8",
                self.server.index_bytes,
                extra_headers=(("Set-Cookie", cookie),),
            )
            return

        if self.path == "/api/state":
            if not self._valid_token():
                self._send_api_error(403, "forbidden", "Forbidden.")
                return
            active = self._active_session()
            if active is None:
                self._send_api_error(403, "forbidden", "Forbidden.")
                return
            _session_id, state = active
            self._send_json(200, state)
            return

        match = _FILE_ROUTE_RE.match(self.path)
        kind = "file"
        if match is None:
            match = _PAGE_ROUTE_RE.match(self.path)
            kind = "page"
        if match is not None:
            active = self._active_session()
            if active is None:
                self._send_api_error(404, "not_found", "Not found.")
                return
            session_id, _state = active
            try:
                asset = self.server.assistant.asset(session_id, kind, match.group(1))
            except KeyError:
                self._send_api_error(403, "forbidden", "Session expired. Reload the page.")
                return
            if asset is None:
                self._send_api_error(404, "not_found", "Not found.")
                return
            asset_path, content_type = asset
            try:
                data = asset_path.read_bytes()
            except OSError:
                self._send_api_error(404, "not_found", "Not found.")
                return
            self._send_bytes(200, content_type, data)
            return

        self._send_api_error(404, "not_found", "Not found.")

    def do_POST(self) -> None:  # noqa: N802
        if not self._valid_host() or not self._valid_origin() or not self._valid_token():
            self._send_api_error(403, "forbidden", "Forbidden.")
            return

        active = self._active_session()
        if active is None:
            self._send_api_error(403, "forbidden", "Forbidden.")
            return
        session_id, _state = active

        if self.path not in ("/api/role", "/api/chat"):
            self._send_api_error(404, "not_found", "Not found.")
            return

        try:
            body = self._read_json_body()
            if self.path == "/api/role":
                if set(body) != {"role"}:
                    raise ValueError("Unsupported fields for /api/role.")
                role = body["role"]
                if not isinstance(role, str) or role not in ROLES:
                    raise ValueError("Unsupported role.")
                conversation_id = self.server.assistant.switch_role(session_id, role)
                self._send_json(200, {"role": role, "conversation_id": conversation_id})
                return

            if set(body) != {"conversation_id", "question"}:
                raise ValueError("Unsupported fields for /api/chat.")
            conversation_id = body["conversation_id"]
            question = body["question"]
            if not isinstance(conversation_id, str) or not isinstance(question, str):
                raise ValueError("conversation_id and question must be strings.")
            trimmed = question.strip()
            if not (1 <= len(trimmed) <= MAX_QUESTION_CHARS):
                raise ValueError("Question length out of allowed range.")

            reply = self.server.assistant.ask(session_id, conversation_id, question)
            self._send_json(200, reply.as_json())
        except ModelError as exc:
            self._send_api_error(503, "model_unavailable", str(exc))
        except KeyError:
            self._send_api_error(403, "forbidden", "Session expired. Reload the page.")
        except (ValueError, TypeError, UnicodeError):
            self._send_api_error(
                400,
                "invalid_query",
                "Invalid JSON payload or unsupported fields.",
            )


def make_server(assistant: AssistantLike, port: int = 8768) -> ThreadingHTTPServer:
    """Create a hardened localhost-only HTTP server bound to 127.0.0.1."""
    if type(port) is not int or not (0 <= port <= 65535):
        raise ValueError("Invalid port.")
    return DemoServer(assistant, port)

"""End-to-end loopback HTTP security, boundary, asset, and error tests."""

from __future__ import annotations

import http.client
import json
import re
import threading
from collections.abc import Iterator
from contextlib import closing
from typing import Any

import pytest

from rag_demo.chat import Assistant
from rag_demo.demo_model import DemoModel
from rag_demo.model import ModelError, Turn
from rag_demo.store import Store
from rag_demo.web import MAX_BODY_BYTES, MAX_QUESTION_CHARS, TOKEN_HEADER, make_server

_NONCE_RE = re.compile(r'<script\s+nonce="([^"]+)">')
_TOKEN_RE = re.compile(r'const\s+TOKEN\s*=\s*"([^"]+)";')


class _FailingModel:
    """Minimal Model double that always raises ModelError to verify safe 503 responses."""

    name = "fake/failing-model"

    def step(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        final: bool,
    ) -> Turn:
        del messages, tools, final
        raise ModelError("Model provider temporarily unavailable.")


def _raw_request(
    port: int,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
    host: str | None = None,
) -> tuple[int, dict[str, str], bytes]:
    """Send an HTTP/1.1 request to 127.0.0.1:port with full header control."""
    target_host = host if host is not None else f"127.0.0.1:{port}"
    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=5)) as conn:
        conn.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
        conn.putheader("Host", target_host)
        header_map = dict(headers or {})
        if (
            body is not None
            and "Content-Length" not in header_map
            and "Transfer-Encoding" not in header_map
        ):
            header_map["Content-Length"] = str(len(body))
        for name, value in header_map.items():
            conn.putheader(name, value)
        conn.endheaders(body)
        resp = conn.getresponse()
        resp_body = resp.read()
        resp_headers = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, resp_headers, resp_body


def _bootstrap_session(port: int) -> tuple[str, str, str]:
    """Load GET / as a browser, returning (cookie_pair, csrf_token, conversation_id)."""
    status, headers, body = _raw_request(port, "GET", "/")
    assert status == 200
    set_cookie = headers["set-cookie"]
    cookie_pair = set_cookie.split(";", 1)[0].strip()

    html = body.decode("utf-8")
    token_match = _TOKEN_RE.search(html)
    assert token_match is not None
    token = token_match.group(1)

    st_code, _st_headers, st_body = _raw_request(
        port,
        "GET",
        "/api/state",
        headers={"Cookie": cookie_pair, TOKEN_HEADER: token},
    )
    assert st_code == 200
    state = json.loads(st_body.decode("utf-8"))
    return cookie_pair, token, state["conversation_id"]


def _post_headers(port: int, cookie: str, token: str) -> dict[str, str]:
    return {
        "Origin": f"http://127.0.0.1:{port}",
        TOKEN_HEADER: token,
        "Cookie": cookie,
        "Content-Type": "application/json",
    }


@pytest.fixture()
def demo_server_port(real_store: Store) -> Iterator[int]:
    """Start a real loopback DemoServer backed by the NovaSeal store and DemoModel."""
    assistant = Assistant(real_store, DemoModel())
    server = make_server(assistant, port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield port
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.fixture()
def failing_server_port(real_store: Store) -> Iterator[int]:
    """Start a real loopback DemoServer whose model always raises ModelError."""
    assistant = Assistant(real_store, _FailingModel())
    server = make_server(assistant, port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield port
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


class TestGetIndexAndSecurityHeaders:
    """Verify GET / cookie flags, nonce-matched CSP, and full defensive header set."""

    def test_get_index_sets_security_headers_cookie_and_matching_csp_nonce(
        self, demo_server_port: int
    ) -> None:
        status, headers, body = _raw_request(demo_server_port, "GET", "/")
        assert status == 200
        assert headers["content-type"] == "text/html; charset=utf-8"

        cookie = headers["set-cookie"]
        assert "demo_session=" in cookie
        assert "HttpOnly" in cookie
        assert "SameSite=Strict" in cookie
        assert "Path=/" in cookie

        assert headers["cache-control"] == "no-store"
        assert headers["x-content-type-options"] == "nosniff"
        assert headers["x-frame-options"] == "DENY"
        assert headers["referrer-policy"] == "no-referrer"
        assert headers["cross-origin-resource-policy"] == "same-origin"

        html = body.decode("utf-8")
        nonce_match = _NONCE_RE.search(html)
        assert nonce_match is not None
        nonce = nonce_match.group(1)
        csp = headers["content-security-policy"]
        assert f"script-src 'nonce-{nonce}'" in csp
        assert "default-src 'none'" in csp
        assert "frame-ancestors 'none'" in csp
        assert "base-uri 'none'" in csp
        assert "form-action 'none'" in csp


class TestRoleGatedAssets:
    """Verify restricted PDFs and PNGs return identical 404 until engineering role is active."""

    def test_restricted_pdf_and_png_match_missing_404_for_general_and_no_cookie_then_200_for_eng(
        self, demo_server_port: int
    ) -> None:
        cookie, token, _cid = _bootstrap_session(demo_server_port)

        # Without cookie: restricted, public, and nonexistent all return identical 404.
        no_cookie_res_pdf = _raw_request(demo_server_port, "GET", "/files/d4040001.pdf")
        no_cookie_mis_pdf = _raw_request(demo_server_port, "GET", "/files/deadbeef.pdf")
        assert no_cookie_res_pdf[0] == no_cookie_mis_pdf[0] == 404
        assert no_cookie_res_pdf[2] == no_cookie_mis_pdf[2]

        no_cookie_res_png = _raw_request(demo_server_port, "GET", "/pages/d4040001-p1.png")
        no_cookie_mis_png = _raw_request(demo_server_port, "GET", "/pages/deadbeef-p1.png")
        assert no_cookie_res_png[0] == no_cookie_mis_png[0] == 404
        assert no_cookie_res_png[2] == no_cookie_mis_png[2]

        # With general cookie: public assets return 200, restricted assets match nonexistent 404.
        pub_pdf = _raw_request(
            demo_server_port, "GET", "/files/a1010001.pdf", headers={"Cookie": cookie}
        )
        assert pub_pdf[0] == 200
        assert pub_pdf[1]["content-type"] == "application/pdf"
        assert pub_pdf[2].startswith(b"%PDF-")

        pub_png = _raw_request(
            demo_server_port, "GET", "/pages/a1010001-p1.png", headers={"Cookie": cookie}
        )
        assert pub_png[0] == 200
        assert pub_png[1]["content-type"] == "image/png"
        assert pub_png[2].startswith(b"\x89PNG\r\n\x1a\n")

        gen_res_pdf = _raw_request(
            demo_server_port, "GET", "/files/d4040001.pdf", headers={"Cookie": cookie}
        )
        gen_mis_pdf = _raw_request(
            demo_server_port, "GET", "/files/deadbeef.pdf", headers={"Cookie": cookie}
        )
        assert gen_res_pdf[0] == gen_mis_pdf[0] == 404
        assert gen_res_pdf[2] == gen_mis_pdf[2]

        gen_res_png = _raw_request(
            demo_server_port, "GET", "/pages/d4040001-p1.png", headers={"Cookie": cookie}
        )
        gen_mis_png = _raw_request(
            demo_server_port, "GET", "/pages/deadbeef-p1.png", headers={"Cookie": cookie}
        )
        assert gen_res_png[0] == gen_mis_png[0] == 404
        assert gen_res_png[2] == gen_mis_png[2]

        # Switch to engineering -> restricted PDF and PNG now return 200 with real bytes.
        switch_status, _, switch_body = _raw_request(
            demo_server_port,
            "POST",
            "/api/role",
            headers=_post_headers(demo_server_port, cookie, token),
            body=json.dumps({"role": "engineering"}).encode("utf-8"),
        )
        assert switch_status == 200
        assert json.loads(switch_body.decode("utf-8"))["role"] == "engineering"

        eng_pdf = _raw_request(
            demo_server_port, "GET", "/files/d4040001.pdf", headers={"Cookie": cookie}
        )
        assert eng_pdf[0] == 200
        assert eng_pdf[1]["content-type"] == "application/pdf"
        assert eng_pdf[2].startswith(b"%PDF-")

        eng_png = _raw_request(
            demo_server_port, "GET", "/pages/d4040001-p1.png", headers={"Cookie": cookie}
        )
        assert eng_png[0] == 200
        assert eng_png[1]["content-type"] == "image/png"
        assert eng_png[2].startswith(b"\x89PNG\r\n\x1a\n")


class TestApiValidationAndAuthGuards:
    """Verify strict payload schemas, CSRF/Host/Origin/Token/Cookie checks, and framing guards."""

    def test_post_chat_validates_fields_length_and_accepts_valid_turn(
        self, demo_server_port: int
    ) -> None:
        cookie, token, cid = _bootstrap_session(demo_server_port)
        hdrs = _post_headers(demo_server_port, cookie, token)

        invalid_payloads: list[dict[str, Any]] = [
            {"conversation_id": cid, "question": "NSB-210", "history": []},
            {"conversation_id": cid, "question": "NSB-210", "role": "engineering"},
            {"conversation_id": cid, "question": "NSB-210", "extra": True},
            {"conversation_id": cid, "question": "   "},
            {"conversation_id": cid, "question": "a" * (MAX_QUESTION_CHARS + 1)},
            {"conversation_id": cid},
        ]
        for payload in invalid_payloads:
            code, _, _ = _raw_request(
                demo_server_port,
                "POST",
                "/api/chat",
                headers=hdrs,
                body=json.dumps(payload).encode("utf-8"),
            )
            assert code == 400

        ok_code, _, ok_body = _raw_request(
            demo_server_port,
            "POST",
            "/api/chat",
            headers=hdrs,
            body=json.dumps(
                {"conversation_id": cid, "question": "What material and color is gasket NSG-704?"}
            ).encode("utf-8"),
        )
        assert ok_code == 200
        reply = json.loads(ok_body.decode("utf-8"))
        assert reply["status"] == "answered"
        assert "EPDM Rubber" in reply["text"]
        assert "hidden" not in reply

    def test_post_role_rejects_unknown_role_and_extra_keys(self, demo_server_port: int) -> None:
        cookie, token, _cid = _bootstrap_session(demo_server_port)
        hdrs = _post_headers(demo_server_port, cookie, token)

        for payload in (
            {"role": "admin"},
            {"role": "engineering", "extra": 1},
            {"role": 123},
            {},
        ):
            code, _, _ = _raw_request(
                demo_server_port,
                "POST",
                "/api/role",
                headers=hdrs,
                body=json.dumps(payload).encode("utf-8"),
            )
            assert code == 400

    def test_host_origin_token_and_cookie_guards_return_403(self, demo_server_port: int) -> None:
        cookie, token, cid = _bootstrap_session(demo_server_port)
        valid_body = json.dumps({"conversation_id": cid, "question": "NSB-210"}).encode("utf-8")

        # Invalid Host on GET / and POST /api/chat
        assert _raw_request(demo_server_port, "GET", "/", host="evil.example:8768")[0] == 403
        assert (
            _raw_request(
                demo_server_port,
                "POST",
                "/api/chat",
                host=f"localhost:{demo_server_port}",
                headers=_post_headers(demo_server_port, cookie, token),
                body=valid_body,
            )[0]
            == 403
        )

        # Missing or wrong Origin
        no_origin = _post_headers(demo_server_port, cookie, token)
        no_origin.pop("Origin")
        assert (
            _raw_request(demo_server_port, "POST", "/api/chat", headers=no_origin, body=valid_body)[
                0
            ]
            == 403
        )
        wrong_origin = {
            **_post_headers(demo_server_port, cookie, token),
            "Origin": "http://evil.test",
        }
        assert (
            _raw_request(
                demo_server_port, "POST", "/api/chat", headers=wrong_origin, body=valid_body
            )[0]
            == 403
        )

        # Missing or wrong X-Demo-Token
        no_tok = _post_headers(demo_server_port, cookie, token)
        no_tok.pop(TOKEN_HEADER)
        assert (
            _raw_request(demo_server_port, "POST", "/api/chat", headers=no_tok, body=valid_body)[0]
            == 403
        )
        wrong_tok = {**_post_headers(demo_server_port, cookie, token), TOKEN_HEADER: "bad-token"}
        assert (
            _raw_request(demo_server_port, "POST", "/api/chat", headers=wrong_tok, body=valid_body)[
                0
            ]
            == 403
        )
        assert (
            _raw_request(demo_server_port, "GET", "/api/state", headers={"Cookie": cookie})[0]
            == 403
        )

        # Missing or invalid Cookie
        no_cookie = _post_headers(demo_server_port, cookie, token)
        no_cookie.pop("Cookie")
        assert (
            _raw_request(demo_server_port, "POST", "/api/chat", headers=no_cookie, body=valid_body)[
                0
            ]
            == 403
        )
        bad_cookie = {
            **_post_headers(demo_server_port, cookie, token),
            "Cookie": "demo_session=forged_session_id",
        }
        assert (
            _raw_request(
                demo_server_port, "POST", "/api/chat", headers=bad_cookie, body=valid_body
            )[0]
            == 403
        )

    def test_malformed_json_content_type_transfer_encoding_and_oversized_body_return_400(
        self, demo_server_port: int
    ) -> None:
        cookie, token, _cid = _bootstrap_session(demo_server_port)
        base = _post_headers(demo_server_port, cookie, token)

        # Non-JSON body
        assert (
            _raw_request(demo_server_port, "POST", "/api/role", headers=base, body=b"{not-json")[0]
            == 400
        )

        # Wrong Content-Type
        bad_ct = {**base, "Content-Type": "text/plain"}
        assert (
            _raw_request(
                demo_server_port, "POST", "/api/role", headers=bad_ct, body=b'{"role":"general"}'
            )[0]
            == 400
        )

        # Transfer-Encoding: chunked rejected
        te_headers = {**base, "Transfer-Encoding": "chunked"}
        chunk = b'12\r\n{"role":"general"}\r\n0\r\n\r\n'
        assert (
            _raw_request(demo_server_port, "POST", "/api/role", headers=te_headers, body=chunk)[0]
            == 400
        )

        # Oversized body > MAX_BODY_BYTES (32768) rejected
        oversized = b'{"role":"' + (b"x" * MAX_BODY_BYTES) + b'"}'
        assert len(oversized) > MAX_BODY_BYTES
        assert (
            _raw_request(demo_server_port, "POST", "/api/role", headers=base, body=oversized)[0]
            == 400
        )

    def test_model_error_returns_safe_503(self, failing_server_port: int) -> None:
        cookie, token, cid = _bootstrap_session(failing_server_port)
        hdrs = _post_headers(failing_server_port, cookie, token)

        status, _, body = _raw_request(
            failing_server_port,
            "POST",
            "/api/chat",
            headers=hdrs,
            body=json.dumps({"conversation_id": cid, "question": "Find NSB-210"}).encode("utf-8"),
        )
        assert status == 503
        payload = json.loads(body.decode("utf-8"))
        assert payload["error"]["code"] == "model_unavailable"
        assert "Traceback" not in payload["error"]["message"]

"""Capture headless Chromium CDP screenshots of the live NovaSeal demo web UI.

Pure Python stdlib + local Chromium executable (no Playwright/Selenium dependency).
Starts the real NovaSeal localhost server backed by SQLite + DemoModel, drives all
four showcase flows through the live DOM, verifies rendered PDF/PNG asset links
with the browser's session cookie, and saves Retina (2x) PNG screenshots under
``docs/images/``.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import secrets
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from rag_demo.__main__ import DEFAULT_CONFIG, DEFAULT_DB  # noqa: E402
from rag_demo.chat import Assistant  # noqa: E402
from rag_demo.demo_model import DemoModel  # noqa: E402
from rag_demo.store import Store, build_database  # noqa: E402
from rag_demo.web import make_server  # noqa: E402

DEFAULT_CHROMIUM = Path("/usr/bin/chromium")
DEFAULT_OUT_DIR = REPO_ROOT / "docs" / "images"
VIEWPORT_WIDTH = 1180
DEFAULT_VIEWPORT_HEIGHT = 900
DEVICE_SCALE_FACTOR = 2

_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


@dataclass(frozen=True)
class AssetCheck:
    """Result of fetching a rendered /files/*.pdf or /pages/*.png link in Chromium."""

    href: str
    status: int
    content_type: str
    size_bytes: int


@dataclass(frozen=True)
class ScreenshotReport:
    """Verification summary for one captured PNG screenshot."""

    name: str
    output_path: Path
    width_px: int
    height_px: int
    size_bytes: int
    asset_checks: tuple[AssetCheck, ...]


def _free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _read_png_dimensions(png_bytes: bytes) -> tuple[int, int]:
    if len(png_bytes) < 24 or png_bytes[:8] != _PNG_SIGNATURE or png_bytes[12:16] != b"IHDR":
        raise ValueError("Captured bytes are not a valid PNG image.")
    width, height = struct.unpack(">II", png_bytes[16:24])
    return int(width), int(height)


class CDPClient:
    """Minimal RFC 6455 WebSocket client for Chromium DevTools Protocol."""

    def __init__(self, ws_url: str, timeout: float = 30.0) -> None:
        self._ws_url = ws_url
        self._timeout = timeout
        self._sock: socket.socket | None = None
        self._buf = bytearray()
        self._next_id = 1

    def __enter__(self) -> CDPClient:
        self.connect()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def connect(self) -> None:
        parsed = urllib.parse.urlparse(self._ws_url)
        if parsed.scheme != "ws":
            raise ValueError(f"Expected ws:// URL, got {self._ws_url!r}")
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 80
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"

        sock = socket.create_connection((host, port), timeout=self._timeout)
        sock.settimeout(self._timeout)
        self._sock = sock

        ws_key = base64.b64encode(secrets.token_bytes(16)).decode("ascii")
        request = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {ws_key}\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n"
        ).encode("ascii")
        sock.sendall(request)

        header_end = -1
        while header_end == -1:
            chunk = sock.recv(4096)
            if not chunk:
                raise RuntimeError("WebSocket handshake closed before response headers.")
            self._buf.extend(chunk)
            header_end = self._buf.find(b"\r\n\r\n")

        raw_headers = bytes(self._buf[:header_end]).decode("iso-8859-1")
        del self._buf[: header_end + 4]

        lines = raw_headers.split("\r\n")
        if not lines or "101" not in lines[0]:
            status_line = lines[0] if lines else raw_headers
            raise RuntimeError(f"WebSocket upgrade rejected: {status_line!r}")

        headers: dict[str, str] = {}
        for line in lines[1:]:
            name, sep, value = line.partition(":")
            if sep:
                headers[name.strip().lower()] = value.strip()

        expected_accept = base64.b64encode(
            hashlib.sha1((ws_key + _WS_GUID).encode("ascii")).digest()
        ).decode("ascii")
        if headers.get("sec-websocket-accept") != expected_accept:
            raise RuntimeError("WebSocket Sec-WebSocket-Accept mismatch.")

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._send_frame(0x8, b"")
            except OSError:
                pass
            try:
                self._sock.close()
            finally:
                self._sock = None

    def _read_exact(self, count: int) -> bytes:
        assert self._sock is not None
        while len(self._buf) < count:
            chunk = self._sock.recv(max(4096, count - len(self._buf)))
            if not chunk:
                raise RuntimeError("WebSocket connection closed unexpectedly.")
            self._buf.extend(chunk)
        data = bytes(self._buf[:count])
        del self._buf[:count]
        return data

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        assert self._sock is not None
        length = len(payload)
        header = bytearray([0x80 | (opcode & 0x0F)])
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack(">H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack(">Q", length))

        mask = secrets.token_bytes(4)
        header.extend(mask)
        masked = bytes(byte ^ mask[i & 3] for i, byte in enumerate(payload))
        self._sock.sendall(bytes(header) + masked)

    def _recv_message(self) -> str:
        fragments: list[bytes] = []
        message_opcode: int | None = None

        while True:
            first, second = self._read_exact(2)
            fin = bool(first & 0x80)
            opcode = first & 0x0F
            masked = bool(second & 0x80)
            payload_len = second & 0x7F

            if payload_len == 126:
                payload_len = struct.unpack(">H", self._read_exact(2))[0]
            elif payload_len == 127:
                payload_len = struct.unpack(">Q", self._read_exact(8))[0]

            mask_key = self._read_exact(4) if masked else b""
            payload = self._read_exact(payload_len) if payload_len else b""
            if masked:
                payload = bytes(byte ^ mask_key[i & 3] for i, byte in enumerate(payload))

            if opcode == 0x9:  # Ping
                self._send_frame(0xA, payload)
                continue
            if opcode == 0xA:  # Pong
                continue
            if opcode == 0x8:  # Close
                raise RuntimeError("Chromium closed the CDP WebSocket connection.")

            if opcode != 0x0:
                message_opcode = opcode
                fragments = [payload]
            else:
                if message_opcode is None:
                    raise RuntimeError("Unexpected WebSocket continuation frame.")
                fragments.append(payload)

            if fin:
                full_payload = b"".join(fragments)
                if message_opcode == 0x1:
                    return full_payload.decode("utf-8")
                fragments = []
                message_opcode = None

    def call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        cmd_id = self._next_id
        self._next_id += 1
        body: dict[str, Any] = {"id": cmd_id, "method": method}
        if params is not None:
            body["params"] = params
        self._send_frame(0x1, json.dumps(body).encode("utf-8"))

        while True:
            message = json.loads(self._recv_message())
            if message.get("id") != cmd_id:
                continue
            if "error" in message:
                raise RuntimeError(f"CDP error for {method}: {message['error']}")
            return dict(message.get("result", {}))

    def evaluate(self, expression: str, *, await_promise: bool = False) -> Any:
        result = self.call(
            "Runtime.evaluate",
            {
                "expression": expression,
                "returnByValue": True,
                "awaitPromise": await_promise,
            },
        )
        if "exceptionDetails" in result:
            details = result["exceptionDetails"]
            desc = details.get("exception", {}).get("description") or details.get("text")
            raise RuntimeError(f"Page JS exception: {desc}")
        return result.get("result", {}).get("value")

    def wait_until(
        self,
        predicate_js: str,
        *,
        description: str,
        timeout: float = 15.0,
        interval: float = 0.08,
    ) -> Any:
        deadline = time.monotonic() + timeout
        last_val: Any = None
        while time.monotonic() < deadline:
            last_val = self.evaluate(predicate_js)
            if last_val:
                return last_val
            time.sleep(interval)
        raise TimeoutError(f"Timed out waiting for: {description} (last={last_val!r})")

    def set_viewport(self, width: int, height: int) -> None:
        self.call(
            "Emulation.setDeviceMetricsOverride",
            {
                "width": width,
                "height": height,
                "deviceScaleFactor": DEVICE_SCALE_FACTOR,
                "mobile": False,
            },
        )
        self.evaluate(
            "new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)))",
            await_promise=True,
        )

    def capture_full_app_png(
        self,
        output_path: Path,
        *,
        viewport_width: int = VIEWPORT_WIDTH,
        min_height: int = 540,
    ) -> tuple[int, int]:
        """Expand viewport to fit the entire app without clipping and save a 2x PNG."""
        self.evaluate("if (document.activeElement) { document.activeElement.blur(); }")

        measure_js = """
        (() => {
          const topbar = document.querySelector(".topbar");
          const controls = document.querySelector(".controls-bar");
          const scenarios = document.querySelector(".scenarios-bar");
          const transcript = document.querySelector(".transcript-wrap");
          const logContainer = transcript.querySelector(".container");
          const composer = document.querySelector(".composer-bar");
          const style = window.getComputedStyle(transcript);
          const padTop = parseFloat(style.paddingTop) || 0;
          const padBottom = parseFloat(style.paddingBottom) || 0;
          const transcriptNeeded = Math.ceil(
            logContainer.getBoundingClientRect().height + padTop + padBottom
          );
          const totalHeight = Math.ceil(
            topbar.getBoundingClientRect().height +
            controls.getBoundingClientRect().height +
            scenarios.getBoundingClientRect().height +
            transcriptNeeded +
            composer.getBoundingClientRect().height
          );
          return totalHeight;
        })()
        """
        target_height = max(min_height, int(self.evaluate(measure_js)) + 6)
        self.set_viewport(viewport_width, target_height)

        overflow = int(
            self.evaluate(
                """
                (() => {
                  const t = document.querySelector(".transcript-wrap");
                  return Math.max(0, Math.ceil(t.scrollHeight - t.clientHeight));
                })()
                """
            )
        )
        if overflow > 0:
            target_height += overflow + 8
            self.set_viewport(viewport_width, target_height)

        self.evaluate(
            """
            (() => {
              const t = document.querySelector(".transcript-wrap");
              if (t) { t.scrollTop = 0; }
              window.scrollTo(0, 0);
            })()
            """
        )
        self.evaluate(
            "new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve)))",
            await_promise=True,
        )

        clipped_tables = self.evaluate(
            """
            (() => {
              return Array.from(document.querySelectorAll(".table-wrap"))
                .filter((el) => el.scrollWidth > el.clientWidth + 1)
                .map((el) => ({ scrollWidth: el.scrollWidth, clientWidth: el.clientWidth }));
            })()
            """
        )
        if clipped_tables:
            raise AssertionError(
                f"Horizontal table clipping detected before capture of {output_path.name}: "
                f"{clipped_tables}"
            )

        shot = self.call(
            "Page.captureScreenshot",
            {
                "format": "png",
                "fromSurface": True,
                "captureBeyondViewport": True,
                "clip": {
                    "x": 0,
                    "y": 0,
                    "width": viewport_width,
                    "height": target_height,
                    "scale": 1,
                },
            },
        )
        png_bytes = base64.b64decode(shot["data"])
        width_px, height_px = _read_png_dimensions(png_bytes)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(png_bytes)

        self.set_viewport(viewport_width, DEFAULT_VIEWPORT_HEIGHT)
        return width_px, height_px


@contextmanager
def run_demo_server(db_path: Path, config_path: Path) -> Iterator[str]:
    """Ensure SQLite demo DB exists and serve the live app on an ephemeral localhost port."""
    if not db_path.exists():
        build_database(config_path, db_path)

    store = Store(db_path)
    assistant = Assistant(store, DemoModel())
    server = make_server(assistant, port=0)
    host, port = server.server_address[:2]

    thread = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.1},
        daemon=True,
    )
    thread.start()
    try:
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        thread.join(timeout=5.0)
        server.server_close()


def _wait_for_page_ws_url(
    debug_port: int,
    proc: subprocess.Popen[bytes],
    stderr_path: Path,
    timeout: float = 20.0,
) -> str:
    url = f"http://127.0.0.1:{debug_port}/json/list"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            stderr_text = stderr_path.read_text(encoding="utf-8", errors="replace")
            raise RuntimeError(
                f"Chromium exited early (code {proc.returncode}). Stderr:\n{stderr_text}"
            )
        try:
            with urllib.request.urlopen(url, timeout=1.0) as resp:
                targets = json.loads(resp.read().decode("utf-8"))
            for target in targets:
                if target.get("type") == "page" and target.get("webSocketDebuggerUrl"):
                    return str(target["webSocketDebuggerUrl"])
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
            pass
        time.sleep(0.1)

    stderr_text = stderr_path.read_text(encoding="utf-8", errors="replace")
    raise TimeoutError(f"Timed out waiting for Chromium CDP on port {debug_port}.\n{stderr_text}")


@contextmanager
def launch_chromium(chromium_bin: Path) -> Iterator[CDPClient]:
    """Launch sandbox-safe headless Chromium and yield a connected CDPClient."""
    if not chromium_bin.exists():
        raise FileNotFoundError(f"Chromium binary not found at {chromium_bin}")

    debug_port = _free_local_port()
    with tempfile.TemporaryDirectory(prefix="novaseal-chromium-") as tmp:
        tmp_path = Path(tmp)
        home_dir = tmp_path / "home"
        xdg_config = tmp_path / "xdg_config"
        xdg_cache = tmp_path / "xdg_cache"
        user_data = tmp_path / "user_data"
        for directory in (home_dir, xdg_config, xdg_cache, user_data):
            directory.mkdir(parents=True, exist_ok=True)

        stderr_path = tmp_path / "chromium.stderr.log"
        env = os.environ.copy()
        env["HOME"] = str(home_dir)
        env["XDG_CONFIG_HOME"] = str(xdg_config)
        env["XDG_CACHE_HOME"] = str(xdg_cache)

        cmd = [
            str(chromium_bin),
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--disable-dev-shm-usage",
            "--disable-crash-reporter",
            "--disable-background-networking",
            "--no-first-run",
            "--no-default-browser-check",
            "--hide-scrollbars",
            f"--force-device-scale-factor={DEVICE_SCALE_FACTOR}",
            f"--window-size={VIEWPORT_WIDTH},{DEFAULT_VIEWPORT_HEIGHT}",
            f"--remote-debugging-port={debug_port}",
            f"--user-data-dir={user_data}",
            "about:blank",
        ]

        with stderr_path.open("wb") as stderr_file:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=stderr_file,
                env=env,
            )
        try:
            ws_url = _wait_for_page_ws_url(debug_port, proc, stderr_path)
            with CDPClient(ws_url) as client:
                client.call("Page.enable")
                client.call("Runtime.enable")
                yield client
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5.0)


def _submit_question(cdp: CDPClient, question: str, *, use_chip: bool = False) -> None:
    prev_cards = int(cdp.evaluate('document.querySelectorAll("#log .assistant-card").length'))
    q_json = json.dumps(question)
    if use_chip:
        clicked = cdp.evaluate(
            f"""
            (() => {{
              const chips = Array.from(document.querySelectorAll(".chip"));
              const match = chips.find((c) => c.getAttribute("data-question") === {q_json});
              if (!match) return false;
              match.click();
              return true;
            }})()
            """
        )
        if not clicked:
            raise RuntimeError(f"Scenario chip not found for question: {question!r}")
    else:
        cdp.evaluate(
            f"""
            (() => {{
              const input = document.getElementById("question");
              const send = document.getElementById("send");
              input.value = {q_json};
              input.dispatchEvent(new Event("input", {{ bubbles: true }}));
              send.click();
            }})()
            """
        )

    cdp.wait_until(
        f"""
        (() => {{
          const cards = document.querySelectorAll("#log .assistant-card");
          const loading = document.querySelectorAll("#log .loading-text");
          const send = document.getElementById("send");
          return cards.length === {prev_cards + 1} && loading.length === 0 && !send.disabled;
        }})()
        """,
        description=f"assistant response for {question!r}",
    )


def _click_reset(cdp: CDPClient) -> None:
    cdp.evaluate('document.getElementById("reset").click()')
    cdp.wait_until(
        """
        (() => {
          const cards = document.querySelectorAll("#log .assistant-card");
          const msgs = document.querySelectorAll("#log .msg-user");
          const welcome = document.querySelector("#log .welcome-card");
          const send = document.getElementById("send");
          return cards.length === 0 && msgs.length === 0 && Boolean(welcome) && !send.disabled;
        })()
        """,
        description="reset conversation to clear prior chat log",
    )


def _switch_role(cdp: CDPClient, role: str) -> None:
    role_json = json.dumps(role)
    cdp.evaluate(
        f"""
        (() => {{
          const select = document.getElementById("role");
          select.value = {role_json};
          select.dispatchEvent(new Event("change", {{ bubbles: true }}));
        }})()
        """
    )
    cdp.wait_until(
        f"""
        (() => {{
          const select = document.getElementById("role");
          const cards = document.querySelectorAll("#log .assistant-card");
          const msgs = document.querySelectorAll("#log .msg-user");
          const welcome = document.querySelector("#log .welcome-card");
          const send = document.getElementById("send");
          return (
            select.value === {role_json} &&
            cards.length === 0 &&
            msgs.length === 0 &&
            Boolean(welcome) &&
            !send.disabled
          );
        }})()
        """,
        description=f"role switch to {role!r} and log wipe",
    )


def _open_last_trace(cdp: CDPClient) -> str:
    summary_text = cdp.evaluate(
        """
        (() => {
          const cards = document.querySelectorAll("#log .assistant-card");
          const card = cards[cards.length - 1];
          const details = card ? card.querySelector("details.trace-box") : null;
          if (!details) return null;
          if (!details.open) {
            const summary = details.querySelector("summary");
            if (summary) summary.click();
          }
          return details.open ? details.textContent : null;
        })()
        """
    )
    if not summary_text:
        raise RuntimeError("Failed to open <details class='trace-box'> on last assistant card.")
    return str(summary_text)


def _verify_rendered_assets(cdp: CDPClient) -> tuple[AssetCheck, ...]:
    raw_checks = cdp.evaluate(
        """
        (async () => {
          const links = Array.from(document.querySelectorAll("#log a.source-link"));
          const seen = new Set();
          const out = [];
          for (const link of links) {
            const href = link.getAttribute("href") || "";
            if (!href || seen.has(href)) continue;
            seen.add(href);
            const resp = await fetch(href, { credentials: "same-origin" });
            const buf = await resp.arrayBuffer();
            out.push({
              href,
              status: resp.status,
              contentType: resp.headers.get("content-type") || "",
              sizeBytes: buf.byteLength,
            });
          }
          return out;
        })()
        """,
        await_promise=True,
    )
    checks: list[AssetCheck] = []
    for item in raw_checks or []:
        check = AssetCheck(
            href=str(item["href"]),
            status=int(item["status"]),
            content_type=str(item["contentType"]),
            size_bytes=int(item["sizeBytes"]),
        )
        if check.status != 200 or check.size_bytes <= 0:
            raise AssertionError(f"Asset link check failed: {check}")
        if check.href.startswith("/files/") and "application/pdf" not in check.content_type:
            raise AssertionError(f"Expected PDF content-type for {check}")
        if check.href.startswith("/pages/") and "image/png" not in check.content_type:
            raise AssertionError(f"Expected PNG content-type for {check}")
        checks.append(check)
    if not checks:
        raise AssertionError("Expected at least one rendered /files/*.pdf or /pages/*.png link.")
    return tuple(checks)


def _assert_log_contains(cdp: CDPClient, snippets: tuple[str, ...], scenario: str) -> None:
    log_text = str(cdp.evaluate('document.getElementById("log").innerText'))
    missing = [s for s in snippets if s not in log_text]
    if missing:
        raise AssertionError(f"{scenario}: missing expected text in #log: {missing}")


def capture_all(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    db_path: Path = REPO_ROOT / DEFAULT_DB,
    config_path: Path = REPO_ROOT / DEFAULT_CONFIG,
    chromium_bin: Path = DEFAULT_CHROMIUM,
) -> list[ScreenshotReport]:
    """Run all 4 showcase scenarios against the live server and save Retina PNGs."""
    reports: list[ScreenshotReport] = []

    with run_demo_server(db_path, config_path) as base_url, launch_chromium(chromium_bin) as cdp:
        cdp.set_viewport(VIEWPORT_WIDTH, DEFAULT_VIEWPORT_HEIGHT)
        cdp.call("Page.navigate", {"url": f"{base_url}/"})
        cdp.wait_until(
            """
            (() => {
              const role = document.getElementById("role");
              const model = document.getElementById("model");
              const send = document.getElementById("send");
              return (
                document.readyState === "complete" &&
                role && role.options.length >= 2 &&
                model && model.textContent.includes("demo/scripted-tool-caller") &&
                send && !send.disabled
              );
            })()
            """,
            description="initial UI hydration (#role options and #model label)",
        )

        # 1. Vague bakery query with expanded 3-round tool-call trace
        _submit_question(
            cdp,
            "We need a food-grade belt for a hot bakery line",
            use_chip=True,
        )
        trace_1 = _open_last_trace(cdp)
        _assert_log_contains(
            cdp,
            ("NSB-210", "NSB-145", "NSB-400F", "140-180", "125-150", "-40 to 425"),
            "01-vague-bakery-query",
        )
        for marker in ("R1", "R2", "R3", "search_values", "search_pages", "get_page_records"):
            if marker not in trace_1:
                raise AssertionError(f"01-vague-bakery-query: missing trace marker {marker!r}")
        assets_1 = _verify_rendered_assets(cdp)
        path_1 = out_dir / "01-vague-bakery-query.png"
        w1, h1 = cdp.capture_full_app_png(path_1)
        reports.append(
            ScreenshotReport(
                name="01-vague-bakery-query",
                output_path=path_1,
                width_px=w1,
                height_px=h1,
                size_bytes=path_1.stat().st_size,
                asset_checks=assets_1,
            )
        )

        # 2. Conflict sheet (NSG-704) + Older revision comparison (8810400215)
        _click_reset(cdp)
        _submit_question(cdp, "What material and color is gasket NSG-704?", use_chip=True)
        _submit_question(
            cdp,
            "Compare the revisions of rotary shaft seal 8810400215",
            use_chip=True,
        )
        _assert_log_contains(
            cdp,
            (
                "CONFLICT",
                "EPDM Rubber",
                "Viton Fluoroelastomer",
                "Black",
                "Rust Brown",
                "OLDER REVISION",
                "8810400215-RevB",
            ),
            "02-conflict-and-older-version",
        )
        assets_2 = _verify_rendered_assets(cdp)
        path_2 = out_dir / "02-conflict-and-older-version.png"
        w2, h2 = cdp.capture_full_app_png(path_2)
        reports.append(
            ScreenshotReport(
                name="02-conflict-and-older-version",
                output_path=path_2,
                width_px=w2,
                height_px=h2,
                size_bytes=path_2.stat().st_size,
                asset_checks=assets_2,
            )
        )

        # 3. Typo clarification + verified follow-up turn with fresh tool calls
        _click_reset(cdp)
        _submit_question(
            cdp,
            "What belts do we make for Hearthston Bakery?",
            use_chip=True,
        )
        clarify_state = cdp.evaluate(
            """
            (() => {
              const card = document.querySelector("#log .assistant-card");
              if (!card) return null;
              return {
                text: card.innerText,
                recordRows: card.querySelectorAll("tbody tr").length,
              };
            })()
            """
        )
        if not clarify_state or "Did you mean Hearthstone Bakery Co.?" not in clarify_state["text"]:
            raise AssertionError(f"03-typo-clarification: unexpected clarify card {clarify_state}")
        if clarify_state["recordRows"] != 0:
            raise AssertionError("03-typo-clarification: clarify card leaked records.")

        _submit_question(cdp, "Yes", use_chip=False)
        trace_3 = _open_last_trace(cdp)
        _assert_log_contains(
            cdp,
            (
                "Clarify",
                "Did you mean Hearthstone Bakery Co.?",
                "NSB-210",
                "NSB-145",
                "Memory turns used: 1",
            ),
            "03-typo-clarification-followup",
        )
        if "memory turns: 1" not in trace_3 or "get_page_records" not in trace_3:
            raise AssertionError("03-typo-clarification-followup: missing follow-up trace proof.")
        assets_3 = _verify_rendered_assets(cdp)
        path_3 = out_dir / "03-typo-clarification-followup.png"
        w3, h3 = cdp.capture_full_app_png(path_3)
        reports.append(
            ScreenshotReport(
                name="03-typo-clarification-followup",
                output_path=path_3,
                width_px=w3,
                height_px=h3,
                size_bytes=path_3.stat().st_size,
                asset_checks=assets_3,
            )
        )

        # 4. Role switch to Engineering unlocks restricted NSX-900-PRO + wipes memory
        _switch_role(cdp, "engineering")
        badge_text = str(cdp.evaluate('document.getElementById("role-badge-text").textContent'))
        if "All 16 pages visible" not in badge_text:
            raise AssertionError(
                f"04-role-switch-engineering: unexpected role badge {badge_text!r}"
            )

        _submit_question(cdp, "Show specs for NSX-900-PRO", use_chip=True)
        trace_4 = _open_last_trace(cdp)
        _assert_log_contains(
            cdp,
            (
                "NSX-900-PRO",
                "310",
                "65",
                "35",
                "Para-Aramid Composite",
                "Memory turns used: 0",
            ),
            "04-role-switch-engineering",
        )
        if "memory turns: 0" not in trace_4:
            raise AssertionError("04-role-switch-engineering: expected memory turns: 0 after wipe.")
        assets_4 = _verify_rendered_assets(cdp)
        if not any(c.href.startswith("/files/d4040002.pdf") and c.status == 200 for c in assets_4):
            raise AssertionError("04-role-switch-engineering: restricted PDF d4040002.pdf missing.")
        path_4 = out_dir / "04-role-switch-engineering.png"
        w4, h4 = cdp.capture_full_app_png(path_4)
        reports.append(
            ScreenshotReport(
                name="04-role-switch-engineering",
                output_path=path_4,
                width_px=w4,
                height_px=h4,
                size_bytes=path_4.stat().st_size,
                asset_checks=assets_4,
            )
        )

    return reports


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Capture 4 Retina PNG screenshots of the live NovaSeal demo web UI.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Directory for generated PNG screenshots (default: {DEFAULT_OUT_DIR}).",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=REPO_ROOT / DEFAULT_DB,
        help=f"SQLite database path (default: {REPO_ROOT / DEFAULT_DB}).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / DEFAULT_CONFIG,
        help=f"Corpus config path used if DB is missing (default: {REPO_ROOT / DEFAULT_CONFIG}).",
    )
    parser.add_argument(
        "--chromium",
        type=Path,
        default=DEFAULT_CHROMIUM,
        help=f"Path to Chromium executable (default: {DEFAULT_CHROMIUM}).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    reports = capture_all(
        out_dir=args.out_dir,
        db_path=args.db,
        config_path=args.config,
        chromium_bin=args.chromium,
    )
    for report in reports:
        rel_path = report.output_path
        try:
            rel_path = report.output_path.relative_to(REPO_ROOT)
        except ValueError:
            pass
        print(
            f"[OK] {rel_path}  {report.width_px}x{report.height_px}px  "
            f"{report.size_bytes:,} bytes  ({len(report.asset_checks)} asset links HTTP 200)"
        )
        for check in report.asset_checks:
            print(
                f"     - {check.href} -> HTTP {check.status} "
                f"({check.content_type}, {check.size_bytes:,} bytes)"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""URDT (Universal Robot Development & Training Platform) parameterized host gateway (1 Docker = 1 Robot).

Standalone stdlib-only HTTP/1.1 & WebSocket reverse proxy (including HTTP 206
byte-range video streaming and 105 MiB model uploads) that bridges host requests
to a URDT Docker container over the Docker bridge:
  - / and /api/*        -> <container_ip>:<studio_port>  (Studio API + Web Cockpit)
  - /tensorboard/*      -> <container_ip>:<tb_port>      (TensorBoard with --path_prefix /tensorboard)
  - /vnc/*              -> <container_ip>:<vnc_port>     (noVNC HTTP + WebSocket, strips /vnc)
  - /code/*             -> <container_ip>:<code_port>    (code-server HTTP + WebSocket, strips /code)
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import select
import signal
import socket
import subprocess
import sys
import threading
import time
from typing import Optional


DEFAULT_BIND = os.environ.get("RL_BIND", "0.0.0.0")
DEFAULT_PANEL_PORT = int(os.environ.get("RL_PANEL_PORT", "18092"))
DEFAULT_CONTAINER = os.environ.get("RL_CONTAINER", "urdt")
DEFAULT_UPSTREAM_HOST = os.environ.get("RL_UPSTREAM_HOST", "").strip()
DEFAULT_STUDIO_PORT = int(os.environ.get("RL_STUDIO_PORT", "8192"))
DEFAULT_TB_PORT = int(os.environ.get("RL_TB_PORT", "6009"))
DEFAULT_VNC_PORT = int(os.environ.get("RL_VNC_PORT", "8082"))
DEFAULT_CODE_PORT = int(os.environ.get("RL_CODE_PORT", "8085"))

DEFAULT_BODY_LIMIT = 4 * 1024 * 1024        # 4 MiB
API_BODY_LIMIT = 16 * 1024 * 1024           # 16 MiB
CODE_BODY_LIMIT = 64 * 1024 * 1024          # 64 MiB
UPLOAD_BODY_LIMIT = 105 * 1024 * 1024       # 105 MiB (robot model/archive uploads)
_CHUNK_SIZE = 65536


class ContainerIPResolver:
    """Caches the Docker container bridge IP with a short TTL, or returns a static upstream host."""

    def __init__(
        self,
        container_name: str,
        ttl_sec: float = 5.0,
        static_host: Optional[str] = None,
    ) -> None:
        self.container_name = container_name
        self.ttl_sec = ttl_sec
        self.static_host = (static_host or "").strip() or None
        self._lock = threading.Lock()
        self._ip: Optional[str] = None
        self._expires_at: float = 0.0

    def invalidate(self) -> None:
        if self.static_host:
            return
        with self._lock:
            self._ip = None
            self._expires_at = 0.0

    def get_ip(self) -> Optional[str]:
        if self.static_host:
            return self.static_host
        now = time.monotonic()
        with self._lock:
            if self._ip and now < self._expires_at:
                return self._ip
        ip = self._inspect()
        with self._lock:
            self._ip = ip
            self._expires_at = time.monotonic() + (self.ttl_sec if ip else 1.0)
        return ip

    def _inspect(self) -> Optional[str]:
        try:
            out = subprocess.check_output(
                ["docker", "inspect", self.container_name],
                timeout=3,
                stderr=subprocess.DEVNULL,
            )
            data = json.loads(out)
            networks = data[0]["NetworkSettings"]["Networks"]
            for net in networks.values():
                addr = net.get("IPAddress")
                if addr:
                    return str(addr)
        except Exception:
            return None
        return None


def _proxy_raw(
    handler: BaseHTTPRequestHandler,
    host: str,
    port: int,
    upstream_path: str,
    *,
    body_limit: int = DEFAULT_BODY_LIMIT,
    service_label: str = "upstream",
) -> bool:
    """Bidirectional HTTP/1.1 + WebSocket TCP proxy preserving Range & Upgrade headers.

    Returns False if initial upstream TCP connect failed (so caller can invalidate IP cache).
    """
    is_chunked = "chunked" in handler.headers.get("Transfer-Encoding", "").lower()
    length = 0
    if not is_chunked:
        try:
            lengths = handler.headers.get_all("Content-Length", ())
            length = int(lengths[0]) if lengths else 0
            if len(lengths) > 1 or not (0 <= length <= body_limit):
                raise ValueError("body size out of range")
        except ValueError:
            handler.close_connection = True
            handler.send_json({"error": "Invalid Content-Length or body exceeds limit"}, 400)
            return True

    try:
        upstream = socket.create_connection((host, port), timeout=5)
    except OSError:
        return False

    handler.close_connection = True
    with upstream:
        upgrade = handler.headers.get("Upgrade", "").lower() == "websocket"
        req_lines = [
            f"{handler.command} {upstream_path} HTTP/1.1",
            "Host: " + handler.headers.get("Host", f"{host}:{port}"),
        ]
        for name, value in handler.headers.items():
            low = name.lower()
            if low in ("host", "connection"):
                continue
            req_lines.append(f"{name}: {value}")
        req_lines.append("Connection: Upgrade" if upgrade else "Connection: close")
        if "x-forwarded-for" not in {k.lower() for k in handler.headers.keys()}:
            client_ip = handler.client_address[0] if handler.client_address else ""
            if client_ip:
                req_lines.append(f"X-Forwarded-For: {client_ip}")

        try:
            upstream.sendall(("\r\n".join(req_lines) + "\r\n\r\n").encode("latin-1"))

            if length > 0:
                handler.connection.settimeout(60)
                upstream.settimeout(60)
                remaining = length
                while remaining > 0:
                    chunk = handler.rfile.read(min(_CHUNK_SIZE, remaining))
                    if not chunk:
                        return True
                    upstream.sendall(chunk)
                    remaining -= len(chunk)
                handler.connection.settimeout(None)

            # Flush any bytes already buffered in rfile (e.g. chunked body or early WS frames)
            buffered = b""
            if hasattr(handler.rfile, "peek"):
                try:
                    raw_buf = getattr(handler.rfile, "_read_buf", None)
                    if raw_buf:
                        buffered = handler.rfile.read(len(raw_buf))
                except Exception:
                    buffered = b""
            if buffered:
                upstream.sendall(buffered)

            upstream.settimeout(None)
            client = handler.connection
            while True:
                ready, _, _ = select.select((upstream, client), (), (), 30.0)
                if not ready:
                    continue
                for src in ready:
                    data = src.recv(_CHUNK_SIZE)
                    if not data:
                        return True
                    dst = client if src is upstream else upstream
                    dst.sendall(data)
        except OSError:
            return True


class GatewayHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def send_json(self, payload: dict, status: int) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def send_redirect(self, location: str) -> None:
        self.send_response(302)
        self.send_header("Location", location)
        self.send_header("Content-Length", "0")
        self.send_header("Connection", "close")
        self.end_headers()

    def _ports(self) -> dict[str, int]:
        srv = getattr(self, "server", None)
        ports = getattr(srv, "ports", None) if srv is not None else None
        if isinstance(ports, dict):
            return ports
        return {
            "studio": DEFAULT_STUDIO_PORT,
            "tb": DEFAULT_TB_PORT,
            "vnc": DEFAULT_VNC_PORT,
            "code": DEFAULT_CODE_PORT,
        }

    def _route(self) -> tuple[int, str, int, str] | None:
        """Return (port, upstream_path, body_limit, label) or None if handled via redirect."""
        path = self.path or "/"
        ports = self._ports()

        if path == "/tensorboard":
            self.send_redirect("/tensorboard/")
            return None
        if path.startswith("/tensorboard/"):
            p = ports["tb"]
            return (p, path, DEFAULT_BODY_LIMIT, f"TensorBoard ({p})")

        if path == "/vnc":
            self.send_redirect("/vnc/vnc.html?autoconnect=true&resize=scale&path=vnc/websockify&reconnect=true")
            return None
        if path.startswith("/vnc/"):
            p = ports["vnc"]
            stripped = path[len("/vnc"):] or "/"
            return (p, stripped, DEFAULT_BODY_LIMIT, f"noVNC ({p})")

        if path == "/code":
            self.send_redirect("/code/")
            return None
        if path.startswith("/code/"):
            p = ports["code"]
            stripped = path[len("/code"):] or "/"
            return (p, stripped, CODE_BODY_LIMIT, f"code-server ({p})")

        sp = ports["studio"]
        if path.startswith("/api/onboard/upload"):
            return (sp, path, UPLOAD_BODY_LIMIT, f"Studio v3 Upload ({sp})")
        limit = API_BODY_LIMIT if path.startswith("/api/") else DEFAULT_BODY_LIMIT
        return (sp, path, limit, f"Studio v3 ({sp})")

    def _handle(self) -> None:
        route = self._route()
        if route is None:
            return
        port, upstream_path, body_limit, label = route

        resolver: ContainerIPResolver = self.server.resolver  # type: ignore[attr-defined]
        ip = resolver.get_ip()
        if not ip:
            self.send_json(
                {"error": f"Docker container {resolver.container_name!r} is unreachable"},
                503,
            )
            return

        ok = _proxy_raw(
            self,
            ip,
            port,
            upstream_path,
            body_limit=body_limit,
            service_label=label,
        )
        if not ok:
            resolver.invalidate()
            new_ip = resolver.get_ip()
            if new_ip and new_ip != ip:
                ok = _proxy_raw(
                    self,
                    new_ip,
                    port,
                    upstream_path,
                    body_limit=body_limit,
                    service_label=label,
                )
        if not ok:
            self.send_json(
                {
                    "error": f"Upstream {label} unavailable at {ip}:{port}",
                    "container": resolver.container_name,
                    "hint": "Ensure the RL-Lab v3 container and studio.service are running.",
                },
                503,
            )

    def do_GET(self) -> None:
        self._handle()

    def do_HEAD(self) -> None:
        self._handle()

    def do_POST(self) -> None:
        self._handle()

    def do_PUT(self) -> None:
        self._handle()

    def do_PATCH(self) -> None:
        self._handle()

    def do_DELETE(self) -> None:
        self._handle()

    def do_OPTIONS(self) -> None:
        self._handle()

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        if getattr(self.server, "verbose", False):
            panel_port = self.server.server_address[1]
            sys.stderr.write(f"[gateway-{panel_port}] {self.address_string()} - {format % args}\n")


class GatewayServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 128

    def __init__(
        self,
        address: tuple[str, int],
        container_name: str,
        *,
        upstream_host: str = DEFAULT_UPSTREAM_HOST,
        studio_port: int = DEFAULT_STUDIO_PORT,
        tb_port: int = DEFAULT_TB_PORT,
        vnc_port: int = DEFAULT_VNC_PORT,
        code_port: int = DEFAULT_CODE_PORT,
        verbose: bool = False,
    ) -> None:
        self.resolver = ContainerIPResolver(container_name, static_host=upstream_host)
        self.ports = {
            "studio": int(studio_port),
            "tb": int(tb_port),
            "vnc": int(vnc_port),
            "code": int(code_port),
        }
        self.verbose = verbose
        super().__init__(address, GatewayHandler)


def build_arg_parser(
    *,
    default_bind: str = DEFAULT_BIND,
    default_panel_port: int = DEFAULT_PANEL_PORT,
    default_container: str = DEFAULT_CONTAINER,
    default_upstream_host: str = DEFAULT_UPSTREAM_HOST,
    default_studio_port: int = DEFAULT_STUDIO_PORT,
    default_tb_port: int = DEFAULT_TB_PORT,
    default_vnc_port: int = DEFAULT_VNC_PORT,
    default_code_port: int = DEFAULT_CODE_PORT,
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="URDT parameterized HTTP/WebSocket gateway")
    parser.add_argument("--bind", "--host", dest="bind", default=default_bind, help=f"Bind address (env RL_BIND, default {default_bind})")
    parser.add_argument("--panel-port", "--port", dest="panel_port", type=int, default=default_panel_port, help=f"Listen port (env RL_PANEL_PORT, default {default_panel_port})")
    parser.add_argument("--container", default=default_container, help=f"Docker container name when resolving bridge IP (env RL_CONTAINER, default {default_container})")
    parser.add_argument("--upstream-host", default=default_upstream_host, help="Static upstream host (e.g. 127.0.0.1 for embedded Docker Compose gateway; env RL_UPSTREAM_HOST)")
    parser.add_argument("--studio-port", type=int, default=default_studio_port, help=f"Container Studio HTTP port (env RL_STUDIO_PORT, default {default_studio_port})")
    parser.add_argument("--tb-port", type=int, default=default_tb_port, help=f"Container TensorBoard port (env RL_TB_PORT, default {default_tb_port})")
    parser.add_argument("--vnc-port", type=int, default=default_vnc_port, help=f"Container noVNC port (env RL_VNC_PORT, default {default_vnc_port})")
    parser.add_argument("--code-port", type=int, default=default_code_port, help=f"Container code-server port (env RL_CODE_PORT, default {default_code_port})")
    parser.add_argument("--verbose", action="store_true")
    return parser


def main(argv: list[str] | None = None, **defaults) -> None:
    parser = build_arg_parser(**defaults)
    args = parser.parse_args(argv)

    server = GatewayServer(
        (args.bind, args.panel_port),
        args.container,
        upstream_host=args.upstream_host,
        studio_port=args.studio_port,
        tb_port=args.tb_port,
        vnc_port=args.vnc_port,
        code_port=args.code_port,
        verbose=args.verbose,
    )

    def _shutdown(signum, _frame):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    target_desc = f"upstream={args.upstream_host}" if args.upstream_host else f"container={args.container}"
    print(
        f"[gateway-{args.panel_port}] Listening on http://{args.bind}:{args.panel_port} "
        f"-> {target_desc} "
        f"(/:{args.studio_port}, /tensorboard/:{args.tb_port}, /vnc/:{args.vnc_port}, /code/:{args.code_port})",
        flush=True,
    )
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

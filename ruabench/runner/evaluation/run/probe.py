"""Probe remote policy inference servers over HTTP or WebSocket."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import socket
import ssl
import struct
import urllib.request
from typing import Any

from ruabench.core.policy_endpoint import PolicyEndpoint
from ruabench.runner.evaluation.policy_spec import PolicySpec

__all__ = ["probe_endpoint"]

_WS_PROBE_GUID = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_WS_PROBE_MAX_BYTES = 16 * 1024 * 1024


def _probe_ws_metadata(parsed: PolicyEndpoint, timeout_s: float) -> Any:
    """Probe metadata over RFC 6455 WebSocket using stdlib only (no policy package imports)."""
    raw_sock = socket.create_connection((parsed.hostname, parsed.port), timeout=timeout_s)
    sock = raw_sock
    try:
        raw_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        if parsed.scheme == "wss":
            sock = ssl.create_default_context().wrap_socket(
                raw_sock, server_hostname=parsed.hostname
            )
        sock.settimeout(timeout_s)
        sec_key = base64.b64encode(os.urandom(16)).decode("ascii")
        sock.sendall(
            (
                f"GET {parsed.ws_path} HTTP/1.1\r\n"
                f"Host: {parsed.host_header}\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Key: {sec_key}\r\n"
                "Sec-WebSocket-Version: 13\r\n"
                "\r\n"
            ).encode("ascii")
        )
        buf = bytearray()
        while b"\r\n\r\n" not in buf:
            if len(buf) >= 16384:
                raise ValueError("WebSocket handshake header exceeds size limit")
            chunk = sock.recv(4096)
            if not chunk:
                raise EOFError("incomplete WebSocket handshake")
            buf.extend(chunk)
        head_end = buf.index(b"\r\n\r\n") + 4
        lines = bytes(buf[:head_end]).decode("iso-8859-1").split("\r\n")
        del buf[:head_end]
        status_parts = lines[0].split(" ", 2)
        if len(status_parts) < 2 or not status_parts[0].startswith("HTTP/1."):
            raise ValueError("invalid WebSocket handshake response")
        if int(status_parts[1]) != 101:
            reason = status_parts[2] if len(status_parts) > 2 else "upgrade rejected"
            raise RuntimeError(f"HTTP {status_parts[1]}: {reason}")
        headers = {
            k.strip().lower(): v.strip()
            for line in lines[1:]
            if ":" in line
            for k, v in (line.split(":", 1),)
        }
        expected_accept = base64.b64encode(
            hashlib.sha1(sec_key.encode("ascii") + _WS_PROBE_GUID).digest()
        ).decode("ascii")
        if (
            headers.get("upgrade", "").lower() != "websocket"
            or "upgrade"
            not in {t.strip().lower() for t in headers.get("connection", "").split(",")}
            or headers.get("sec-websocket-accept") != expected_accept
        ):
            raise ValueError("invalid WebSocket upgrade response headers")

        req_json = b'{"op":"metadata"}'
        payload = struct.pack(">I", len(req_json)) + req_json
        mask = os.urandom(4)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        sock.sendall(struct.pack("!BB", 0x82, 0x80 | len(payload)) + mask + masked)

        def read_exact(n: int) -> bytes:
            while len(buf) < n:
                chunk = sock.recv(max(4096, n - len(buf)))
                if not chunk:
                    raise EOFError("incomplete WebSocket frame")
                buf.extend(chunk)
            out = bytes(buf[:n])
            del buf[:n]
            return out

        assembled = bytearray()
        in_fragment = False
        while True:
            b0, b1 = read_exact(2)
            if b0 & 0x70:
                raise ValueError("unsupported WebSocket RSV bits")
            fin = bool(b0 & 0x80)
            opcode = b0 & 0x0F
            length = b1 & 0x7F
            if b1 & 0x80:
                raise ValueError("server WebSocket frame must not be masked")
            if length == 126:
                length = struct.unpack("!H", read_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", read_exact(8))[0]
            is_control = opcode >= 0x8
            if is_control:
                if not fin or length > 125:
                    raise ValueError("invalid WebSocket control frame")
            elif length > _WS_PROBE_MAX_BYTES or len(assembled) + length > _WS_PROBE_MAX_BYTES:
                raise ValueError("WebSocket probe response exceeds size limit")
            data = read_exact(length)
            if opcode == 0x9:  # ping
                pmask = os.urandom(4)
                pmasked = bytes(b ^ pmask[i & 3] for i, b in enumerate(data))
                sock.sendall(struct.pack("!BB", 0x8A, 0x80 | len(data)) + pmask + pmasked)
                continue
            if opcode == 0xA:  # pong
                continue
            if opcode == 0x8:  # close
                raise EOFError("policy WebSocket closed before replying")
            if opcode in (0x1, 0x2):
                if in_fragment:
                    raise ValueError("unexpected new WebSocket data frame during fragmentation")
                in_fragment = not fin
            elif opcode == 0x0:
                if not in_fragment:
                    raise ValueError("unexpected WebSocket continuation frame")
                in_fragment = not fin
            else:
                raise ValueError(f"unsupported WebSocket opcode: {opcode}")
            assembled.extend(data)
            if fin:
                break

        envelope = json.loads(assembled.decode("utf-8"))
        if not isinstance(envelope, dict):
            raise ValueError("expected JSON object envelope")
        status = envelope.get("status")
        if not isinstance(status, int) or isinstance(status, bool):
            raise ValueError("missing status in WebSocket probe response")
        if status != 200:
            raise RuntimeError(f"WS {status}: {envelope.get('error', 'probe failed')}")
        return envelope.get("body")
    finally:
        try:
            sock.close()
        except OSError:
            pass
        if sock is not raw_sock:
            try:
                raw_sock.close()
            except OSError:
                pass


def probe_endpoint(
    spec: PolicySpec,
    endpoint: str,
    *,
    timeout_s: float = 10.0,
    expected_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify the remote VLA inference server is reachable and matches the policy protocol."""
    parsed = PolicyEndpoint.parse(endpoint)
    if parsed.scheme in {"ws", "wss"}:
        url = endpoint.rstrip("/")
        try:
            payload = _probe_ws_metadata(parsed, timeout_s=timeout_s)
        except Exception as exc:
            raise RuntimeError(
                f"{spec.name} server probe failed at {url}; start the server or check --endpoint: {exc}"
            ) from exc
    else:
        url = endpoint.rstrip("/") + spec.probe_path
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(url, timeout=timeout_s) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except Exception as exc:
            raise RuntimeError(
                f"{spec.name} server probe failed at {url}; start the server or check --endpoint: {exc}"
            ) from exc
    if not isinstance(payload, dict):
        raise ValueError(f"unexpected {spec.name} probe payload from {url}")
    expected_protocol = (expected_metadata or {}).get("protocol", spec.protocol)
    if expected_protocol is not None and payload.get("protocol") != expected_protocol:
        raise ValueError(
            f"{spec.name} server at {url} reported protocol {payload.get('protocol')!r}, "
            f"expected {expected_protocol!r}"
        )
    if expected_metadata and any(payload.get(k) != v for k, v in expected_metadata.items()):
        raise ValueError(f"{spec.name} server at {url} does not match the policy contract")
    return payload

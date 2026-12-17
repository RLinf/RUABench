"""Bounded HTTP and WebSocket transport for a policy running outside Isaac Python."""

import base64
import hashlib
import json
import logging
import math
import os
import selectors
import socket
import ssl
import struct
import threading
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import ip_address
from types import SimpleNamespace
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

import cv2
import numpy as np

from ruabench.core.policy_endpoint import DEFAULT_WS_PATH, PolicyEndpoint
from ruabench.runner.evaluation.drain import WORK_FINISHED_HEADER, remote_work_unconfirmed

MAX_BODY_BYTES = 16 * 1024 * 1024
MAX_IMAGE_PIXELS = 4096 * 4096
IMAGE_KEYS = ("main_rgb", "wrist_rgb", "left_wrist_rgb", "right_wrist_rgb")
_WS_GUID = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_WS_MAX_HANDSHAKE_BYTES = 16 * 1024
_WS_IDLE_POLL_S = 0.05
_WS_IO_TIMEOUT_S = 30.0
_WS_OP_CONT = 0x0
_WS_OP_TEXT = 0x1
_WS_OP_BINARY = 0x2
_WS_OP_CLOSE = 0x8
_WS_OP_PING = 0x9
_WS_OP_PONG = 0xA
logger = logging.getLogger(__name__)


class _PolicyStatusError(RuntimeError):
    """Status error preserving X-RUABench-Work-Finished semantics for drain checks."""

    def __init__(self, message: str, *, status_code: int, work_finished: bool):
        super().__init__(message)
        headers = {WORK_FINISHED_HEADER: "1"} if work_finished else {}
        self.response = SimpleNamespace(status_code=status_code, headers=headers)


class _WsProtocolError(ValueError):
    """Raised when a WebSocket peer violates framing or size limits."""


def _default_max_body_bytes():
    return MAX_BODY_BYTES


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def _dumps(value, max_body_bytes):
    body = json.dumps(value, default=_json_default, allow_nan=False).encode("utf-8")
    if len(body) > max_body_bytes():
        raise ValueError("JSON body exceeds the transport size limit")
    return body


def _finite_float(value):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("JSON numbers must be finite")
    return result


def _invalid_constant(value):
    raise ValueError(f"Invalid JSON constant: {value}")


def _loads(body):
    value = json.loads(body, parse_float=_finite_float, parse_constant=_invalid_constant)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def _validate_rgb_image(key, image):
    if (
        not isinstance(image, np.ndarray)
        or image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
        or not 0 < image.shape[0] * image.shape[1] <= MAX_IMAGE_PIXELS
    ):
        raise ValueError(f"{key} must be a bounded HxWx3 uint8 RGB array")


def _encode_observation(observation):
    if not isinstance(observation, dict):
        raise ValueError("Observation must be a dictionary")
    encoded = dict(observation)
    for key in IMAGE_KEYS:
        image = encoded.get(key)
        if image is None:
            continue
        _validate_rgb_image(key, image)
        ok, png = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        if not ok:
            raise ValueError(f"Could not encode {key}")
        encoded[key] = {"encoding": "png", "data": base64.b64encode(png).decode("ascii")}
    return encoded


def _decode_png_image(key, value):
    if not isinstance(value, dict) or set(value) != {"encoding", "data"}:
        raise ValueError(f"{key} must contain a PNG encoding and data")
    if value["encoding"] != "png" or not isinstance(value["data"], str):
        raise ValueError(f"{key} must contain base64 PNG data")
    png = base64.b64decode(value["data"], validate=True)
    if len(png) < 33 or png[:8] != b"\x89PNG\r\n\x1a\n" or png[12:16] != b"IHDR":
        raise ValueError(f"Invalid PNG in {key}")
    width, height = int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")
    if not 0 < width * height <= MAX_IMAGE_PIXELS:
        raise ValueError(f"{key} exceeds the image size limit")
    image = cv2.imdecode(np.frombuffer(png, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None or image.dtype != np.uint8 or image.shape != (height, width, 3):
        raise ValueError(f"{key} must encode an 8-bit RGB image")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _decode_observation(observation):
    decoded = dict(observation)
    for key in IMAGE_KEYS:
        value = decoded.get(key)
        if value is None:
            continue
        decoded[key] = _decode_png_image(key, value)
    return decoded


def _pack_ws_request(op, payload, max_body_bytes):
    blobs = []
    blob_bytes = 0
    if op == "infer":
        if not isinstance(payload, dict):
            raise ValueError("Observation must be a dictionary")
        encoded = dict(payload)
        for key in IMAGE_KEYS:
            image = encoded.get(key)
            if image is None:
                continue
            _validate_rgb_image(key, image)
            contig = np.ascontiguousarray(image, dtype=np.uint8)
            nbytes = int(contig.nbytes)
            encoded[key] = {
                "encoding": "raw_rgb_u8",
                "shape": [int(contig.shape[0]), int(contig.shape[1]), 3],
                "offset": blob_bytes,
                "nbytes": nbytes,
            }
            blobs.append(memoryview(contig).cast("B"))
            blob_bytes += nbytes
        envelope = {"op": "infer", "payload": encoded}
    elif op == "reset":
        envelope = {"op": "reset", "payload": {} if payload is None else payload}
    elif op == "metadata":
        envelope = {"op": "metadata"}
    else:
        raise ValueError(f"Unknown policy operation: {op}")

    header_bytes = json.dumps(envelope, default=_json_default, allow_nan=False).encode("utf-8")
    total_len = 4 + len(header_bytes) + blob_bytes
    if total_len > max_body_bytes():
        raise ValueError("WS body exceeds the transport size limit")
    parts = [struct.pack(">I", len(header_bytes)), header_bytes, *blobs]
    return parts, total_len


def _is_strict_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _decode_raw_rgb_image(key, value, blob_view):
    if set(value) != {"encoding", "shape", "offset", "nbytes"}:
        raise ValueError(f"{key} must contain raw_rgb_u8 metadata")
    shape = value["shape"]
    offset = value["offset"]
    nbytes = value["nbytes"]
    if (
        not isinstance(shape, list)
        or len(shape) != 3
        or any(not _is_strict_int(dim) for dim in shape)
        or shape[2] != 3
        or shape[0] <= 0
        or shape[1] <= 0
        or shape[0] * shape[1] > MAX_IMAGE_PIXELS
    ):
        raise ValueError(f"{key} must be a bounded HxWx3 uint8 RGB array")
    expected_nbytes = shape[0] * shape[1] * 3
    if (
        not _is_strict_int(offset)
        or not _is_strict_int(nbytes)
        or offset < 0
        or nbytes != expected_nbytes
        or offset + nbytes > len(blob_view)
    ):
        raise ValueError(f"{key} raw_rgb_u8 slice is out of bounds")
    return (
        np.frombuffer(blob_view, dtype=np.uint8, count=nbytes, offset=offset)
        .reshape((shape[0], shape[1], 3))
        .copy()
    )


def _unpack_ws_request(data):
    if len(data) < 4:
        raise ValueError("Incomplete WS request header")
    header_len = struct.unpack_from(">I", data, 0)[0]
    blob_start = 4 + header_len
    if blob_start > len(data):
        raise ValueError("Invalid WS request header length")
    envelope = _loads(bytes(memoryview(data)[4:blob_start]))
    op = envelope.get("op")
    if op == "metadata":
        if blob_start != len(data):
            raise ValueError("Unexpected binary payload for metadata")
        return "metadata", None
    if op == "reset":
        if blob_start != len(data):
            raise ValueError("Unexpected binary payload for reset")
        payload = envelope.get("payload", {})
        if not isinstance(payload, dict) or payload:
            raise ValueError("Policy reset expects an empty object")
        return "reset", {}
    if op == "infer":
        payload = envelope.get("payload")
        if not isinstance(payload, dict):
            raise ValueError("Observation must be a dictionary")
        decoded = dict(payload)
        blob_view = memoryview(data)[blob_start:]
        for key in IMAGE_KEYS:
            value = decoded.get(key)
            if value is None:
                continue
            if isinstance(value, dict) and value.get("encoding") == "raw_rgb_u8":
                decoded[key] = _decode_raw_rgb_image(key, value, blob_view)
            else:
                decoded[key] = _decode_png_image(key, value)
        return "infer", decoded
    return op, None


def _xor_mask_inplace(buf: bytearray, start: int, length: int, mask: bytes) -> None:
    if length <= 0:
        return
    mv = memoryview(buf)[start : start + length]
    n4 = (length // 4) * 4
    if n4:
        mask_u32 = np.frombuffer(mask, dtype=np.uint32)[0]
        words = np.frombuffer(mv[:n4], dtype=np.uint32)
        np.bitwise_xor(words, mask_u32, out=words)
    for idx in range(n4, length):
        mv[idx] ^= mask[idx & 3]


def _ws_accept_key(sec_key: str) -> str:
    digest = hashlib.sha1(sec_key.encode("ascii") + _WS_GUID).digest()
    return base64.b64encode(digest).decode("ascii")


def _ws_send_frame(sock, opcode: int, parts, total_len: int, *, mask: bool) -> None:
    mask_bit = 0x80 if mask else 0x00
    if total_len < 126:
        header = struct.pack("!BB", 0x80 | opcode, mask_bit | total_len)
    elif total_len <= 0xFFFF:
        header = struct.pack("!BBH", 0x80 | opcode, mask_bit | 126, total_len)
    else:
        header = struct.pack("!BBQ", 0x80 | opcode, mask_bit | 127, total_len)
    mask_key = os.urandom(4) if mask else b""
    prefix_len = len(header) + len(mask_key)
    frame = bytearray(prefix_len + total_len)
    frame[: len(header)] = header
    if mask:
        frame[len(header) : prefix_len] = mask_key
    pos = prefix_len
    for part in parts:
        part_len = len(part)
        if part_len:
            frame[pos : pos + part_len] = part
            pos += part_len
    if mask:
        _xor_mask_inplace(frame, prefix_len, total_len, mask_key)
    sock.sendall(frame)


def _ws_send_close(sock, code: int = 1000, *, mask: bool = False) -> None:
    try:
        _ws_send_frame(sock, _WS_OP_CLOSE, [struct.pack("!H", code)], 2, mask=mask)
    except OSError:
        pass


class _BufferedSocket:
    """Minimal buffered reader around a blocking TCP/TLS socket."""

    def __init__(self, sock):
        self.sock = sock
        self._buf = bytearray()
        self._pos = 0

    def has_buffered(self) -> bool:
        return self._pos < len(self._buf)

    def push_bytes(self, data: bytes) -> None:
        if data:
            self._buf.extend(data)

    def read_until(self, delimiter: bytes, max_bytes: int) -> bytes:
        while True:
            idx = self._buf.find(delimiter, self._pos)
            if idx != -1:
                end = idx + len(delimiter)
                out = bytes(self._buf[self._pos : end])
                self._pos = end
                if self._pos == len(self._buf):
                    self._buf.clear()
                    self._pos = 0
                return out
            if len(self._buf) - self._pos >= max_bytes:
                raise _WsProtocolError("WS handshake header exceeds size limit")
            chunk = self.sock.recv(4096)
            if not chunk:
                raise EOFError("Incomplete WS handshake")
            self._buf.extend(chunk)

    def read_exact_bytearray(self, n: int) -> bytearray:
        out = bytearray(n)
        if n == 0:
            return out
        filled = 0
        avail = len(self._buf) - self._pos
        if avail > 0:
            take = min(avail, n)
            out[:take] = self._buf[self._pos : self._pos + take]
            self._pos += take
            filled = take
            if self._pos == len(self._buf):
                self._buf.clear()
                self._pos = 0
        mv = memoryview(out)
        while filled < n:
            got = self.sock.recv_into(mv[filled:])
            if got == 0:
                raise EOFError("Incomplete WS frame")
            filled += got
        return out

    def read_idle_header(self, poll_s: float, shutdown_event: threading.Event, register_idle):
        if len(self._buf) - self._pos >= 2:
            return self.read_exact_bytearray(2)
        first = bytearray(1)
        mv = memoryview(first)
        if len(self._buf) - self._pos == 1:
            first[0] = self._buf[self._pos]
            self._buf.clear()
            self._pos = 0
            got_first = True
        else:
            got_first = False
        while not got_first:
            if shutdown_event.is_set():
                return None
            self.sock.settimeout(poll_s)
            register_idle(self.sock, True)
            try:
                got = self.sock.recv_into(mv)
            except TimeoutError:
                continue
            except OSError:
                if shutdown_event.is_set():
                    return None
                raise
            finally:
                register_idle(self.sock, False)
            if got == 0:
                return None
            got_first = True
        self.sock.settimeout(_WS_IO_TIMEOUT_S)
        second = self.read_exact_bytearray(1)
        out = bytearray(2)
        out[0] = first[0]
        out[1] = second[0]
        return out


def _ws_recv_message(
    bsock: _BufferedSocket,
    max_body_bytes,
    *,
    expect_masked: bool,
    reply_mask: bool,
    shutdown_event: threading.Event | None = None,
    register_idle=None,
):
    message_opcode = None
    assembled = None
    while True:
        if shutdown_event is not None and assembled is None and register_idle is not None:
            head = bsock.read_idle_header(_WS_IDLE_POLL_S, shutdown_event, register_idle)
            if head is None:
                return None
        else:
            head = bsock.read_exact_bytearray(2)

        b0, b1 = head[0], head[1]
        if b0 & 0x70:
            raise _WsProtocolError("Unsupported WebSocket RSV bits")
        fin = bool(b0 & 0x80)
        opcode = b0 & 0x0F
        masked = bool(b1 & 0x80)
        length = b1 & 0x7F
        if masked != expect_masked:
            raise _WsProtocolError("Unexpected WebSocket frame masking")
        if length == 126:
            length = struct.unpack("!H", bsock.read_exact_bytearray(2))[0]
        elif length == 127:
            length = struct.unpack("!Q", bsock.read_exact_bytearray(8))[0]

        is_control = opcode >= 0x8
        if is_control:
            if not fin or length > 125:
                raise _WsProtocolError("Invalid WebSocket control frame")
        else:
            limit = max_body_bytes()
            current = 0 if assembled is None else len(assembled)
            if length > limit or current + length > limit:
                raise _WsProtocolError("WS body exceeds the transport size limit")

        mask_key = bytes(bsock.read_exact_bytearray(4)) if masked else b""
        payload = bsock.read_exact_bytearray(length)
        if masked:
            _xor_mask_inplace(payload, 0, length, mask_key)

        if opcode == _WS_OP_CLOSE:
            _ws_send_close(bsock.sock, 1000, mask=reply_mask)
            return None
        if opcode == _WS_OP_PING:
            _ws_send_frame(bsock.sock, _WS_OP_PONG, [payload], len(payload), mask=reply_mask)
            continue
        if opcode == _WS_OP_PONG:
            continue
        if opcode in (_WS_OP_BINARY, _WS_OP_TEXT):
            if message_opcode is not None:
                raise _WsProtocolError("Unexpected new WebSocket data frame during fragmentation")
            if fin:
                return opcode, payload
            message_opcode = opcode
            assembled = payload
        elif opcode == _WS_OP_CONT:
            if message_opcode is None or assembled is None:
                raise _WsProtocolError("Unexpected WebSocket continuation frame")
            assembled.extend(payload)
            if fin:
                return message_opcode, assembled
        else:
            raise _WsProtocolError(f"Unsupported WebSocket opcode: {opcode}")


def _read_body(stream, headers, max_body_bytes):
    lengths = headers.get_all("Content-Length", [])
    if len(lengths) != 1 or not lengths[0].isdigit() or headers.get("Transfer-Encoding"):
        raise ValueError("Expected one valid Content-Length and no Transfer-Encoding")
    length = int(lengths[0])
    if length > max_body_bytes():
        raise ValueError("HTTP body exceeds the transport size limit")
    body = stream.read(length)
    if len(body) != length:
        raise ValueError("Incomplete HTTP body")
    return body


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, message, headers, newurl):
        return None


def _is_loopback_host(hostname: str) -> bool:
    normalized = hostname.strip().lower().rstrip(".")
    if normalized == "localhost":
        return True
    try:
        return ip_address(normalized).is_loopback
    except ValueError:
        return False


class HttpPolicyClient:
    """Bounded HTTP(S) or persistent WS(S) policy client; inference is never retried."""

    def __init__(self, endpoint: str, timeout_s=30, *, max_body_bytes=_default_max_body_bytes):
        parsed = PolicyEndpoint.parse(endpoint)
        if (
            isinstance(timeout_s, (bool, np.bool_))
            or not isinstance(timeout_s, (int, float, np.integer, np.floating))
            or not math.isfinite(timeout_s)
            or timeout_s <= 0
        ):
            raise ValueError("timeout_s must be positive and finite")
        self.endpoint = endpoint.rstrip("/")
        self.timeout_s = float(timeout_s)
        self._max_body_bytes = max_body_bytes
        self._address = parsed
        self._ws_lock = threading.Lock()
        self._ws_sock = None
        self._ws_buf = None
        if self.is_websocket:
            self._opener = None
        else:
            handlers = [_NoRedirect()]
            if _is_loopback_host(parsed.hostname):
                handlers.insert(0, ProxyHandler({}))
            self._opener = build_opener(*handlers)

    @property
    def is_websocket(self) -> bool:
        return self._address.scheme in {"ws", "wss"}

    def close(self) -> None:
        with self._ws_lock:
            self._ws_close_unlocked()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def __del__(self):
        try:
            sock = getattr(self, "_ws_sock", None)
            if sock is not None:
                sock.close()
        except Exception:
            pass

    def _ws_close_unlocked(self) -> None:
        sock = self._ws_sock
        self._ws_sock = None
        self._ws_buf = None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass

    def _ws_connect_unlocked(self) -> None:
        raw_sock = socket.create_connection(
            (self._address.hostname, self._address.port), timeout=self.timeout_s
        )
        sock = raw_sock
        try:
            raw_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            if self._address.scheme == "wss":
                context = ssl.create_default_context()
                sock = context.wrap_socket(raw_sock, server_hostname=self._address.hostname)
            sock.settimeout(self.timeout_s)
            sec_key = base64.b64encode(os.urandom(16)).decode("ascii")
            handshake = (
                f"GET {self._address.ws_path} HTTP/1.1\r\n"
                f"Host: {self._address.host_header}\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Key: {sec_key}\r\n"
                "Sec-WebSocket-Version: 13\r\n"
                "\r\n"
            ).encode("ascii")
            sock.sendall(handshake)
            bsock = _BufferedSocket(sock)
            head_bytes = bsock.read_until(b"\r\n\r\n", _WS_MAX_HANDSHAKE_BYTES)
            lines = head_bytes.decode("iso-8859-1").split("\r\n")
            status_parts = lines[0].split(" ", 2)
            if len(status_parts) < 2 or not status_parts[0].startswith("HTTP/1."):
                raise ValueError("Invalid WebSocket handshake response")
            status_code = int(status_parts[1])
            reason = status_parts[2] if len(status_parts) > 2 else ""
            headers = {}
            for line in lines[1:]:
                if not line:
                    continue
                if ":" not in line:
                    raise ValueError("Malformed WebSocket handshake header")
                key, value = line.split(":", 1)
                headers[key.strip().lower()] = value.strip()
            if status_code != 101:
                work_finished = headers.get(WORK_FINISHED_HEADER.lower()) == "1"
                detail = reason or "WebSocket upgrade rejected"
                raw_len = headers.get("content-length", "")
                if raw_len.isdigit():
                    body_len = int(raw_len)
                    if 0 < body_len <= self._max_body_bytes():
                        try:
                            err_body = bsock.read_exact_bytearray(body_len)
                            detail = _loads(bytes(err_body)).get("error", detail)
                        except (OSError, EOFError, ValueError):
                            pass
                raise _PolicyStatusError(
                    f"Policy HTTP {status_code}: {detail}",
                    status_code=status_code,
                    work_finished=work_finished,
                )
            if headers.get("upgrade", "").lower() != "websocket":
                raise ValueError("Missing Upgrade: websocket header")
            conn_tokens = {tok.strip().lower() for tok in headers.get("connection", "").split(",")}
            if "upgrade" not in conn_tokens:
                raise ValueError("Missing Connection: Upgrade header")
            if headers.get("sec-websocket-accept") != _ws_accept_key(sec_key):
                raise ValueError("Invalid Sec-WebSocket-Accept header")
            self._ws_sock = sock
            self._ws_buf = bsock
        except Exception:
            try:
                sock.close()
            except OSError:
                pass
            if sock is not raw_sock:
                try:
                    raw_sock.close()
                except OSError:
                    pass
            raise

    def _ws_has_pending_read_unlocked(self) -> bool:
        sock = self._ws_sock
        if sock is None or self._ws_buf is None:
            return False
        if self._ws_buf.has_buffered():
            return True
        pending = getattr(sock, "pending", None)
        if callable(pending) and pending() > 0:
            return True
        with selectors.DefaultSelector() as selector:
            selector.register(sock, selectors.EVENT_READ)
            return bool(selector.select(timeout=0.0))

    def _ws_ensure_connected_unlocked(self) -> None:
        """Verify an idle WS socket is still open before sending; reconnect if stale."""
        while self._ws_sock is not None and self._ws_has_pending_read_unlocked():
            if not self._ws_buf.has_buffered():
                try:
                    self._ws_sock.setblocking(False)
                    chunk = self._ws_sock.recv(4096)
                except (BlockingIOError, ssl.SSLWantReadError, ssl.SSLWantWriteError):
                    # Non-application TLS control records (e.g. TLS 1.3 NewSessionTicket /
                    # KeyUpdate) make the fd readable without WS payload bytes; socket is healthy.
                    break
                except OSError:
                    self._ws_close_unlocked()
                    break
                finally:
                    if self._ws_sock is not None:
                        self._ws_sock.settimeout(self.timeout_s)
                if not chunk:
                    self._ws_close_unlocked()
                    break
                self._ws_buf.push_bytes(chunk)
            try:
                self._ws_sock.settimeout(min(self.timeout_s, 0.2))
                head = self._ws_buf.read_exact_bytearray(2)
                b0, b1 = head[0], head[1]
                fin = bool(b0 & 0x80)
                opcode = b0 & 0x0F
                masked = bool(b1 & 0x80)
                length = b1 & 0x7F
                if (b0 & 0x70) or masked or not fin or length > 125:
                    self._ws_close_unlocked()
                    break
                payload = self._ws_buf.read_exact_bytearray(length)
                if opcode == _WS_OP_PING:
                    _ws_send_frame(self._ws_sock, _WS_OP_PONG, [payload], len(payload), mask=True)
                    continue
                if opcode == _WS_OP_PONG:
                    continue
                if opcode == _WS_OP_CLOSE:
                    _ws_send_close(self._ws_sock, 1000, mask=True)
                self._ws_close_unlocked()
                break
            except (OSError, EOFError, ValueError):
                self._ws_close_unlocked()
                break
        if self._ws_sock is None:
            self._ws_connect_unlocked()

    def _ws_request(self, op, payload=None):
        parts, total_len = _pack_ws_request(op, payload, self._max_body_bytes)
        with self._ws_lock:
            try:
                self._ws_ensure_connected_unlocked()
                self._ws_sock.settimeout(self.timeout_s)
                _ws_send_frame(self._ws_sock, _WS_OP_BINARY, parts, total_len, mask=True)
                reply = _ws_recv_message(
                    self._ws_buf,
                    self._max_body_bytes,
                    expect_masked=False,
                    reply_mask=True,
                )
                if reply is None:
                    raise EOFError("Policy WebSocket closed before replying")
                opcode, body = reply
                if opcode not in (_WS_OP_BINARY, _WS_OP_TEXT):
                    raise ValueError("Unexpected WebSocket response opcode")
                envelope = _loads(bytes(body))
            except _PolicyStatusError:
                self._ws_close_unlocked()
                raise
            except (OSError, EOFError, ValueError) as exc:
                self._ws_close_unlocked()
                raise RuntimeError(f"Policy request failed: {exc}") from exc

        status = envelope.get("status")
        if not _is_strict_int(status):
            raise RuntimeError("Policy request failed: missing response status")
        work_finished = envelope.get("work_finished") is True
        if status != 200:
            detail = envelope.get("error", f"status {status}")
            raise _PolicyStatusError(
                f"Policy WS {status}: {detail}",
                status_code=status,
                work_finished=work_finished,
            )
        result = envelope.get("body")
        if not isinstance(result, dict):
            raise RuntimeError("Policy request failed: expected a JSON object body")
        if "error" in result:
            raise RuntimeError(f"Policy inference failed: {result['error']}")
        return result

    def _http_request(self, path, payload=None):
        body = None if payload is None else _dumps(payload, self._max_body_bytes)
        request = Request(
            self.endpoint + path,
            data=body,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="GET" if payload is None else "POST",
        )
        try:
            with self._opener.open(request, timeout=self.timeout_s) as response:
                result = _loads(_read_body(response, response.headers, self._max_body_bytes))
        except HTTPError as exc:
            try:
                with exc:
                    detail = _loads(_read_body(exc, exc.headers, self._max_body_bytes)).get(
                        "error", exc.reason
                    )
            except (ValueError, OSError, HTTPException):
                detail = exc.reason
            raise RuntimeError(f"Policy HTTP {exc.code}: {detail}") from exc
        except (URLError, OSError, ValueError, HTTPException) as exc:
            raise RuntimeError(f"Policy request failed: {exc}") from exc
        if "error" in result:
            raise RuntimeError(f"Policy inference failed: {result['error']}")
        return result

    def metadata(self):
        if self.is_websocket:
            return self._ws_request("metadata")
        return self._http_request("/metadata")

    def reset(self):
        if self.is_websocket:
            return self._ws_request("reset", {})
        return self._http_request("/reset", {})

    def infer(self, observation):
        if self.is_websocket:
            return self._ws_request("infer", observation)
        return self._http_request("/infer", _encode_observation(observation))


class WsPolicyClient(HttpPolicyClient):
    """Explicit WebSocket policy client requiring a ws:// or wss:// endpoint."""

    def __init__(self, endpoint: str, timeout_s=30, *, max_body_bytes=_default_max_body_bytes):
        super().__init__(endpoint, timeout_s=timeout_s, max_body_bytes=max_body_bytes)
        if not self.is_websocket:
            raise ValueError("endpoint must be a WS(S) URL")


class _PolicyHTTPServer(ThreadingHTTPServer):
    """Dual-protocol HTTP + WebSocket server with immediate idle-WS shutdown."""

    def __init__(self, server_address, handler_class):
        self._shutdown_event = threading.Event()
        self._idle_ws_lock = threading.Lock()
        self._idle_ws_sockets = set()
        super().__init__(server_address, handler_class)

    def _register_idle_ws(self, sock, idle: bool) -> None:
        with self._idle_ws_lock:
            if idle:
                self._idle_ws_sockets.add(sock)
            else:
                self._idle_ws_sockets.discard(sock)

    def shutdown(self) -> None:
        self._shutdown_event.set()
        with self._idle_ws_lock:
            idle_sockets = list(self._idle_ws_sockets)
        for sock in idle_sockets:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        super().shutdown()


def make_server(
    host, port, backend, metadata, *, max_body_bytes=_default_max_body_bytes, reset=None
):
    """Create an unstarted HTTP + WS service; callers own serve_forever/shutdown/server_close."""

    def encode(value):
        return _dumps(value, max_body_bytes)

    reset = reset if reset is not None else getattr(backend, "reset", None)
    metadata_body = encode(metadata)
    metadata_dict = _loads(metadata_body)
    inference_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def _send(self, status, body, *, work_finished=False):
            self.send_response(status)
            if work_finished:
                self.send_header(WORK_FINISHED_HEADER, "1")
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError) as exc:
                logger.debug("Policy client disconnected while receiving a response: %s", exc)

        def _ws_send_envelope(self, status: int, *, body=None, error=None, work_finished=False):
            envelope = {"status": status, "work_finished": bool(work_finished)}
            if error is not None:
                envelope["error"] = error
            else:
                envelope["body"] = body
            encoded = encode(envelope)
            _ws_send_frame(self.connection, _WS_OP_BINARY, [encoded], len(encoded), mask=False)

        def _serve_websocket(self):
            upgrade = self.headers.get("Upgrade", "")
            conn_tokens = {
                tok.strip().lower() for tok in self.headers.get("Connection", "").split(",")
            }
            version = self.headers.get("Sec-WebSocket-Version", "")
            sec_key = self.headers.get("Sec-WebSocket-Key", "").strip()
            try:
                valid_key = len(base64.b64decode(sec_key, validate=True)) == 16
            except Exception:
                valid_key = False
            if (
                upgrade.lower() != "websocket"
                or "upgrade" not in conn_tokens
                or version != "13"
                or not valid_key
            ):
                self._send(
                    400,
                    encode({"error": "Invalid WebSocket upgrade headers"}),
                    work_finished=True,
                )
                return

            accept = _ws_accept_key(sec_key)
            self.wfile.write(
                (
                    "HTTP/1.1 101 Switching Protocols\r\n"
                    "Upgrade: websocket\r\n"
                    "Connection: Upgrade\r\n"
                    f"Sec-WebSocket-Accept: {accept}\r\n"
                    "\r\n"
                ).encode("ascii")
            )
            self.wfile.flush()
            self.close_connection = True
            try:
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
            bsock = _BufferedSocket(self.connection)
            try:
                while not self.server._shutdown_event.is_set():
                    try:
                        message = _ws_recv_message(
                            bsock,
                            max_body_bytes,
                            expect_masked=True,
                            reply_mask=False,
                            shutdown_event=self.server._shutdown_event,
                            register_idle=self.server._register_idle_ws,
                        )
                    except _WsProtocolError as exc:
                        code = 1009 if "size limit" in str(exc) else 1002
                        _ws_send_close(self.connection, code, mask=False)
                        return
                    if message is None:
                        return
                    opcode, raw_data = message
                    if opcode != _WS_OP_BINARY:
                        self._ws_send_envelope(
                            400,
                            error="Expected a binary WebSocket frame",
                            work_finished=True,
                        )
                        continue
                    try:
                        op, payload = _unpack_ws_request(raw_data)
                    except (ValueError, OSError, cv2.error) as exc:
                        self._ws_send_envelope(400, error=str(exc), work_finished=True)
                        continue
                    if op == "metadata":
                        self._ws_send_envelope(200, body=metadata_dict, work_finished=True)
                        continue
                    if op not in {"infer", "reset"} or (op == "reset" and reset is None):
                        self._ws_send_envelope(
                            404, error="Unknown policy endpoint", work_finished=True
                        )
                        continue
                    try:
                        with inference_lock:
                            if op == "reset":
                                reset()
                                result = {"reset": True}
                            else:
                                result = backend(payload)
                            if not isinstance(result, dict):
                                raise ValueError("Policy backend must return a dictionary")
                            encoded_reply = encode(
                                {
                                    "status": 200,
                                    "body": result,
                                    "work_finished": op == "reset",
                                }
                            )
                    except Exception as exc:
                        self._ws_send_envelope(
                            500,
                            error=f"{type(exc).__name__}: {str(exc)[:2000]}",
                            work_finished=not remote_work_unconfirmed(exc),
                        )
                        continue
                    _ws_send_frame(
                        self.connection,
                        _WS_OP_BINARY,
                        [encoded_reply],
                        len(encoded_reply),
                        mask=False,
                    )
            except (BrokenPipeError, ConnectionResetError, EOFError, OSError) as exc:
                logger.debug("Policy WebSocket client disconnected: %s", exc)

        def do_GET(self):
            if self.path == "/metadata":
                self._send(200, metadata_body)
            elif self.path.rstrip("/") == DEFAULT_WS_PATH:
                self._serve_websocket()
            else:
                self._send(404, encode({"error": "Unknown policy endpoint"}), work_finished=True)

        def do_POST(self):
            if self.path not in {"/infer", "/reset"} or (self.path == "/reset" and reset is None):
                self._send(404, encode({"error": "Unknown policy endpoint"}), work_finished=True)
                return
            try:
                self.connection.settimeout(30)
                if self.headers.get_content_type() != "application/json":
                    raise ValueError("Expected application/json")
                payload = _loads(_read_body(self.rfile, self.headers, max_body_bytes))
                if self.path == "/reset":
                    if payload:
                        raise ValueError("Policy reset expects an empty object")
                else:
                    payload = _decode_observation(payload)
            except (ValueError, OSError, cv2.error) as exc:
                self._send(400, encode({"error": str(exc)}), work_finished=True)
                return
            try:
                with inference_lock:
                    if self.path == "/reset":
                        reset()
                        result = {"reset": True}
                    else:
                        result = backend(payload)
                    if not isinstance(result, dict):
                        raise ValueError("Policy backend must return a dictionary")
                    body = encode(result)
            except Exception as exc:
                self._send(
                    500,
                    encode({"error": f"{type(exc).__name__}: {str(exc)[:2000]}"}),
                    work_finished=not remote_work_unconfirmed(exc),
                )
                return
            self._send(200, body, work_finished=self.path == "/reset")

    return _PolicyHTTPServer((host, port), Handler)

"""Exercise policy RPC over real local sockets without loading a model or Isaac."""

import http.client
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from policy.pi05 import transport as pi05_transport
from policy.pi05.transport import HttpPolicyClient, make_server


@contextmanager
def running_server(backend, metadata=None):
    with make_server("127.0.0.1", 0, backend, metadata or {"model": "test"}) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            yield server, f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join(2)
            assert not thread.is_alive()


def test_metadata_and_rgb_numpy_roundtrip():
    seen = []
    image = np.array([[[255, 0, 7], [3, 129, 254]], [[1, 2, 3], [80, 90, 100]]], np.uint8)

    def backend(observation):
        seen.append(observation)
        return {"actions": np.arange(16, dtype=np.float32).reshape(2, 8)}

    with running_server(backend, {"control_hz": 25}) as (_, endpoint):
        client = HttpPolicyClient(endpoint + "/")
        assert client.metadata() == {"control_hz": 25}
        result = client.infer(
            {
                "main_rgb": image,
                "wrist_rgb": image[:, ::-1],
                "joint_positions_rad": np.zeros(7, np.float32),
                "state_sim_time_s": np.float64(1.5),
                "instruction": "拿起杯子",
            }
        )
    np.testing.assert_array_equal(seen[0]["main_rgb"], image)
    np.testing.assert_array_equal(seen[0]["wrist_rgb"], image[:, ::-1])
    assert seen[0]["instruction"] == "拿起杯子"
    assert seen[0]["joint_positions_rad"] == [0] * 7
    assert seen[0]["state_sim_time_s"] == 1.5
    assert result["actions"] == np.arange(16).reshape(2, 8).tolist()


def test_missing_wrist_and_backend_failure_are_explicit():
    seen = []

    def backend(observation):
        seen.append(observation)
        raise ValueError("checkpoint has incompatible action shape")

    with running_server(backend) as (_, endpoint):
        with pytest.raises(RuntimeError, match="HTTP 500.*incompatible action shape"):
            HttpPolicyClient(endpoint).infer({"wrist_rgb": None})
    assert seen == [{"wrist_rgb": None}]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_request_never_reaches_backend(value):
    seen = []
    with running_server(lambda observation: seen.append(observation) or {}) as (_, endpoint):
        with pytest.raises(ValueError, match="JSON compliant"):
            HttpPolicyClient(endpoint).infer({"joint_positions_rad": [value]})
    assert not seen


@pytest.mark.parametrize(
    "body",
    [b'{"state":NaN}', b'{"state":1e400}', b"[]", b'{"main_rgb":{"encoding":"png","data":"bad!"}}'],
)
def test_server_rejects_malformed_observations(body):
    seen = []
    with running_server(lambda observation: seen.append(observation) or {}) as (server, _):
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=1)
        try:
            connection.request("POST", "/infer", body, {"Content-Type": "application/json"})
            response = connection.getresponse()
            assert response.status == 400
            assert "error" in json.loads(response.read())
        finally:
            connection.close()
    assert not seen


def test_server_rejects_nonfinite_model_output():
    with running_server(lambda observation: {"actions": np.full((1, 8), np.nan)}) as (_, endpoint):
        with pytest.raises(RuntimeError, match="HTTP 500.*JSON compliant"):
            HttpPolicyClient(endpoint).infer({})


def test_timeout_does_not_retry_inference():
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    calls = []

    def backend(observation):
        calls.append(observation)
        entered.set()
        try:
            assert release.wait(2)
            return {"actions": [[0] * 8]}
        finally:
            finished.set()

    with running_server(backend) as (_, endpoint):
        try:
            with pytest.raises(RuntimeError, match="timed out"):
                HttpPolicyClient(endpoint, timeout_s=0.05).infer({})
            assert entered.is_set()
        finally:
            release.set()
            assert finished.wait(2)
    assert calls == [{}]


def test_backend_calls_are_serialized_across_clients():
    entered, release = threading.Event(), threading.Event()
    active = 0
    peak = 0
    calls = 0

    def backend(observation):
        nonlocal active, peak, calls
        active += 1
        peak = max(peak, active)
        calls += 1
        entered.set()
        assert release.wait(2)
        active -= 1
        return {"actions": [[0] * 8]}

    with running_server(backend) as (_, endpoint), ThreadPoolExecutor(2) as pool:
        first = pool.submit(HttpPolicyClient(endpoint).infer, {})
        assert entered.wait(1)
        second = pool.submit(HttpPolicyClient(endpoint).infer, {})
        release.set()
        first.result(timeout=2)
        second.result(timeout=2)
    assert calls == 2
    assert peak == 1


def test_size_limit_rejects_request_before_backend(monkeypatch):
    monkeypatch.setattr(pi05_transport, "MAX_BODY_BYTES", 128)
    seen = []
    with running_server(lambda observation: seen.append(observation) or {}) as (server, endpoint):
        with pytest.raises(ValueError, match="size limit"):
            HttpPolicyClient(endpoint).infer({"instruction": "a" * 200})
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=1)
        try:
            connection.request("POST", "/infer", b" " * 129, {"Content-Type": "application/json"})
            response = connection.getresponse()
            assert response.status == 400
            assert "size limit" in json.loads(response.read())["error"]
        finally:
            connection.close()
    assert not seen


@pytest.mark.parametrize("reply", [b'{"actions":[NaN]}', b'{"actions":[1e400]}', b"[]"])
def test_client_rejects_invalid_response(reply):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            with pytest.raises(RuntimeError, match="Policy request failed"):
                HttpPolicyClient(f"http://127.0.0.1:{server.server_port}").metadata()
        finally:
            server.shutdown()
            thread.join(2)


@pytest.mark.parametrize("kind", ["incomplete", "oversized", "redirect"])
def test_response_bounds_and_no_redirect_retry(kind, monkeypatch):
    monkeypatch.setattr(pi05_transport, "MAX_BODY_BYTES", 128)
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_POST(self):
            seen.append(self.path)
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(307 if kind == "redirect" else 200)
            if kind == "redirect":
                self.send_header("Location", "/retry")
                self.send_header("Content-Length", "2")
            else:
                self.send_header("Content-Length", "10" if kind == "incomplete" else "129")
            self.end_headers()
            self.wfile.write(b"{}")

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            expected = {
                "incomplete": "Incomplete",
                "oversized": "size limit",
                "redirect": "HTTP 307",
            }
            with pytest.raises(RuntimeError, match=expected[kind]):
                HttpPolicyClient(f"http://127.0.0.1:{server.server_port}").infer({})
        finally:
            server.shutdown()
            thread.join(2)
    assert seen == ["/infer"]


@pytest.mark.parametrize(
    "endpoint",
    ["file:///tmp/model", "http://", "http://host?q=x", "http://host#x", "http://user:pass@host"],
)
def test_client_rejects_invalid_endpoint(endpoint):
    with pytest.raises(ValueError, match="HTTP"):
        HttpPolicyClient(endpoint)


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan"), True])
def test_client_rejects_invalid_timeout(timeout):
    with pytest.raises(ValueError, match="timeout_s"):
        HttpPolicyClient("http://127.0.0.1:8000", timeout_s=timeout)

"""Sequential RPent client for a continuously running RUABench episode."""

import logging
import math
import ssl
import time
from http.client import IncompleteRead
from urllib.error import URLError

from ruabench.core.clock import action_chunk_duration_s

try:
    from rpent.robots.components.env_client_base import BaseEnvClient
except ModuleNotFoundError as exc:
    if exc.name != "rpent.robots.components":
        raise
    from rpent.components.env.client import BaseEnvClient
from rpent.utils.rpc.rpc_client import RpcError

logger = logging.getLogger(__name__)


class RecoverableActionError(RuntimeError):
    """A rejected action whose episode remains active, with measured feedback."""

    def __init__(self, observation):
        self.observation = observation
        super().__init__(observation["action_result"]["error"])


def _transient_poll_error(error):
    # The pinned HTTP transport wraps socket failures in RpcError, sometimes via urllib.
    if isinstance(error, RpcError):
        error = error.__cause__
    if isinstance(error, URLError):
        error = error.reason
    return isinstance(
        error,
        (
            TimeoutError,
            ConnectionResetError,
            ConnectionAbortedError,
            BrokenPipeError,
            ssl.SSLEOFError,
            EOFError,
            IncompleteRead,
        ),
    )


class EnvironmentRpcClient:
    """Bind inherited BaseEnvClient calls as well as custom tools to one slot."""

    def __init__(self, client, env_id, *, receipt_for=None):
        self.client, self.env_id = client, env_id
        self.receipt_for = receipt_for

    def call(self, method, *, kwargs=None, **options):
        values = dict(kwargs or {})
        if method == "env.get_env_meta" and self.receipt_for is not None:
            values["receipt_for"] = self.receipt_for
        if method.startswith("env."):
            if values.get("env_id", self.env_id) != self.env_id:
                raise ValueError("client is bound to a different environment")
            values["env_id"] = self.env_id
        return self.client.call(method, kwargs=values, **options)


class RUABenchEnvClient(BaseEnvClient):
    def __init__(self, client, metadata):
        super().__init__(
            EnvironmentRpcClient(
                client,
                metadata.get("env_id", 0),
                receipt_for=metadata.get("episode_id")
                if "final_evaluation_timeout_s" in metadata
                else None,
            ),
            expected_meta=metadata,
            reset_on_connect=False,
        )
        self.metadata = metadata
        mode = metadata.get("mode", "realtime")
        difficulty = metadata.get("difficulty") or {}
        raw_scale = difficulty.get("time_scale")
        self._time_scale = (
            None if mode == "offline" else (1.0 if raw_scale is None else float(raw_scale))
        )
        self.last_obs = None

    def _flat_call(self, method, actions, count, **kwargs):
        ticks = count
        if kwargs["action_type"] in ("ee_abs", "ee_delta"):
            # The first IK result cannot be polled until the next control tick.
            # Per-frame captures submit a fresh chunk for every pose.
            ticks += count if kwargs.get("return_all_frames") else 1
        return self._client.call(
            method,
            args=(actions,),
            kwargs=kwargs,
            timeout_s=self._rpc_timeout(
                base_s=self._TIMEOUT_S[method], sim_duration_s=ticks / self.metadata["control_hz"]
            ),
        )

    def step(self, flat_action, *, capture=False, action_type="joint_abs"):
        result = self._flat_call(
            "env.step", flat_action, 1, capture=capture, action_type=action_type
        )
        self.last_obs = (result["result"] if capture else result)[0]
        return result

    def chunk_step(self, flat_actions, *, return_all_frames=False, action_type="joint_abs"):
        result = self._flat_call(
            "env.chunk_step",
            flat_actions,
            len(flat_actions),
            return_all_frames=return_all_frames,
            action_type=action_type,
        )
        self.last_obs = result[0][-1] if return_all_frames else result[0]
        return result

    def _rpc_timeout(self, *, base_s=130.0, sim_duration_s=0.0, margin_s=40.0):
        if (
            sim_duration_s.__class__ not in (int, float)
            or not math.isfinite(sim_duration_s)
            or sim_duration_s <= 0
        ):
            return base_s
        scale = 1.0 if self._time_scale is None else self._time_scale
        return max(base_s, float(sim_duration_s) / scale + margin_s)

    def _call(self, method, *, kwargs=None, **options):
        values = dict(kwargs or {})
        values["env_id"] = self.metadata.get("env_id", 0)
        if method in {"env.finish", "env.close"} and getattr(self, "last_obs", None):
            if "episode_id" in self.last_obs:
                values.setdefault("episode_id", self.last_obs["episode_id"])
        return self._client.call(method, kwargs=values, **options)

    def get_action_spec(self):
        return self._call("env.get_action_spec", timeout_s=130)

    def close(self):
        """Close only this environment; borrowed peers keep running."""
        self.last_obs = self._call("env.close", timeout_s=130)
        return self.last_obs

    def observe(self):
        self.last_obs = self._call("env.observe", timeout_s=130)
        return self.last_obs

    def motion_state(self):
        return self._call("env.motion_state", timeout_s=130)

    def plan_path(self, xyz, quaternion, *, arm_id=None):
        if self.last_obs is None:
            raise RuntimeError("observe before planning")
        result = self._call(
            "env.plan_path",
            kwargs={
                "payload": {
                    "xyz": xyz,
                    "quaternion": quaternion,
                    **({"arm_id": arm_id} if arm_id is not None else {}),
                    "episode_id": self.last_obs["episode_id"],
                    "observed_sim_time_s": self.last_obs["captured_sim_time_s"],
                }
            },
            timeout_s=130,
        )
        self._execution_result(result)
        return result["plan"]

    def control(self, method, values):
        """Primitive feedback never replaces the last visual observation or its timestamp."""
        if self.last_obs is None:
            raise RuntimeError("observe before acting")
        if method not in {"execute", "gripper"}:
            raise ValueError("unknown control method")
        if method == "gripper":
            sim_duration_s = values.get("duration_s", 0.0)
        else:
            sim_duration_s = action_chunk_duration_s(
                values, control_hz=self.metadata.get("control_hz")
            )
        result = self._call(
            f"env.{method}",
            kwargs={
                "payload": {
                    **values,
                    "feedback_only": True,
                    "episode_id": self.last_obs["episode_id"],
                    "observed_sim_time_s": self.last_obs["captured_sim_time_s"],
                }
            },
            timeout_s=self._rpc_timeout(sim_duration_s=sim_duration_s),
        )
        return self._execution_result(result)

    def execute(self, actions):
        if self.last_obs is None:
            raise RuntimeError("observe before acting")
        self.last_obs = self._call(
            "env.execute",
            kwargs={
                "payload": {
                    "actions": actions,
                    "episode_id": self.last_obs["episode_id"],
                    "observed_sim_time_s": self.last_obs["captured_sim_time_s"],
                }
            },
            timeout_s=self._rpc_timeout(
                sim_duration_s=action_chunk_duration_s(
                    {"actions": actions}, control_hz=self.metadata.get("control_hz")
                )
            ),
        )
        return self._execution_result()

    def gripper(self, width_m, duration_s):
        if self.last_obs is None:
            raise RuntimeError("observe before acting")
        self.last_obs = self._call(
            "env.gripper",
            kwargs={
                "payload": {
                    "width_m": width_m,
                    "duration_s": duration_s,
                    "episode_id": self.last_obs["episode_id"],
                    "observed_sim_time_s": self.last_obs["captured_sim_time_s"],
                }
            },
            timeout_s=self._rpc_timeout(sim_duration_s=duration_s),
        )
        return self._execution_result()

    def wait(self, seconds):
        if self.last_obs is None:
            raise RuntimeError("observe before waiting")
        self.last_obs = self._call(
            "env.wait",
            kwargs={
                "payload": {
                    "seconds": seconds,
                    "episode_id": self.last_obs["episode_id"],
                }
            },
            timeout_s=self._rpc_timeout(sim_duration_s=seconds),
        )
        return self._execution_result()

    def finish(self):
        if self.metadata.get("finish_waits_for_task"):
            if self.last_obs is not None and not self.last_obs["status"]["active"]:
                return self.last_obs
            # The task can outlast a transport request. Stop once and poll only
            # public proprioception until the terminal camera observation is ready.
            result = self._call("env.finish", kwargs={"wait_for_terminal": False}, timeout_s=130)
            if result["status"]["active"]:
                while result["status"]["active"]:
                    time.sleep(0.25)
                    result = self.motion_state()
                return self.observe()
            self.last_obs = result
        else:
            self.last_obs = self._call("env.finish", timeout_s=130)
        return self.last_obs

    def wait_for_final_evaluation(self, terminal, *, timeout_s=None):
        """Read the archived verdict and a native-clock receipt after tool drain."""
        if not self.metadata.get("final_evaluation"):
            return None
        episode_id = terminal["episode_id"]
        if timeout_s is None:
            timeout_s = self.metadata.get("final_evaluation_timeout_s", 130)
        deadline = time.monotonic() + timeout_s
        drain_observed_s = None
        first_poll = True
        while (remaining := deadline - time.monotonic()) > 0:
            try:
                observed = self._call(
                    "env.observe",
                    kwargs={"final_evaluation": True, "episode_id": episode_id},
                    timeout_s=min(remaining, 5.0),
                )
            except (OSError, RpcError, EOFError, IncompleteRead) as exc:
                if not _transient_poll_error(exc):
                    return None
            else:
                if observed["episode_id"] != episode_id:
                    return None
                # Only the first poll can witness the end of controller work.
                if first_poll:
                    drain_observed_s = observed.get("evaluation_observed_s")
                if observed.get("evaluation") is not None and not observed["status"]["active"]:
                    if "final_evaluation_timeout_s" in self.metadata:
                        try:
                            self._call(
                                "env.ack_final_evaluation",
                                kwargs={"episode_id": episode_id},
                                timeout_s=5,
                            )
                        except (OSError, RpcError, EOFError, IncompleteRead) as exc:
                            # The archive is already in this client; server retention is bounded.
                            logger.debug(
                                "Could not acknowledge final evaluation for %s: %s", episode_id, exc
                            )
                    return {**observed, "evaluation_observed_s": drain_observed_s}
            first_poll = False
            time.sleep(max(0, min(deadline - time.monotonic(), 0.25)))
        return None

    def _execution_result(self, observation=None):
        observation = self.last_obs if observation is None else observation
        status = observation["status"]
        if not status["valid"] or (not status["active"] and not status["success"]):
            detail = status.get("action_error")
            reason = f"{status['outcome']}: {detail}" if detail else status["outcome"]
            raise RuntimeError(f"action interrupted: {reason}")
        result = observation.get("action_result", {})
        if result.get("recoverable") and result.get("success") is False:
            raise RecoverableActionError(observation)
        return observation

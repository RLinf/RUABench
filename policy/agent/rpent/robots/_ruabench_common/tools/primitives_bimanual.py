"""Full cuRobo paths sampled like RPent's RoboDojo primitives."""

import math
from typing import Literal

import numpy as np
from rpent.tools import ToolResult, tool
from scipy.spatial.transform import Rotation

ALLOWED_SUBSTEPS = frozenset(range(1, 26))


def _validate_substeps(substeps):
    if (
        isinstance(substeps, (bool, np.bool_))
        or not isinstance(substeps, (int, np.integer))
        or substeps not in ALLOWED_SUBSTEPS
    ):
        raise ValueError("substeps must be an integer in [1, 25]")


def _positive(value, name):
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")


def _budget(value):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or not 1 <= value <= 256
    ):
        raise ValueError("step budget must be an integer in [1, 256]")


def _wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def _rotation(quaternion):
    q = np.asarray(quaternion, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-9:
        raise ValueError("expected a finite nonzero wxyz quaternion")
    return Rotation.from_quat(q, scalar_first=True)


def _absolute_angle(rotation, tool_frame, *, pitch):
    matrix = rotation.as_matrix()
    if tool_frame == "link6":
        # At the ARX5 top-down reference, +X points down and +Z points along world +X.
        if pitch:
            _, y, z = matrix[:, 0]
            if np.hypot(y, z) < 1e-6:
                raise ValueError("link6 X axis is parallel to world X; pitch is undefined")
            return math.atan2(y, -z)
        x, y, _ = matrix[:, 2]
        if np.hypot(x, y) < 1e-6:
            raise ValueError("link6 Z axis is vertical; yaw is undefined")
        return math.atan2(y, x)
    if np.hypot(matrix[0, 0], matrix[1, 0]) < 1e-6:
        raise ValueError("hand X axis is vertical; yaw is undefined at this orientation")
    if pitch:
        return math.atan2(matrix[1, 2], -matrix[2, 2])
    return math.atan2(matrix[1, 0], matrix[0, 0])


_SHARPA_DEFAULT_LIMITS = {
    "thumb_CMC_FE": (-0.174, 1.920),
    "thumb_CMC_AA": (-0.349, 0.349),
    "thumb_MCP_FE": (-0.524, 1.396),
    "thumb_MCP_AA": (-0.349, 0.349),
    "thumb_IP": (0.000, 1.745),
    "index_MCP_FE": (-0.175, 1.571),
    "index_MCP_AA": (-0.349, 0.349),
    "index_PIP": (0.000, 1.745),
    "index_DIP": (0.000, 1.396),
    "middle_MCP_FE": (-0.175, 1.571),
    "middle_MCP_AA": (-0.349, 0.349),
    "middle_PIP": (0.000, 1.745),
    "middle_DIP": (0.000, 1.396),
    "ring_MCP_FE": (-0.175, 1.571),
    "ring_MCP_AA": (-0.349, 0.349),
    "ring_PIP": (0.000, 1.745),
    "ring_DIP": (0.000, 1.396),
    "pinky_CMC": (0.000, 0.262),
    "pinky_MCP_FE": (-0.175, 1.571),
    "pinky_MCP_AA": (-0.349, 0.349),
    "pinky_PIP": (0.000, 1.745),
    "pinky_DIP": (0.000, 1.396),
}

_GRASP_DEFAULT_FORCE_N = {
    "open": None,
    "pregrasp": None,
    "pinch_pregrasp": None,
    "pinch": 6.5,
    "power": 10.0,
}

# Exact URDF rubber-pulp-calibrated 45-deg jaw axis in C_MC palm frame (thumb -> midpoint(index, middle))
_SHARPA_JAW_TILT_RAD = math.radians(45.0)
_SHARPA_U_JAW_LOCAL = np.array(
    [-math.cos(_SHARPA_JAW_TILT_RAD), 0.0, math.sin(_SHARPA_JAW_TILT_RAD)], dtype=float
)
_SHARPA_U_APP_LOCAL = np.array(
    [math.sin(_SHARPA_JAW_TILT_RAD), 0.0, math.cos(_SHARPA_JAW_TILT_RAD)], dtype=float
)
# Exact URDF mount rotation R_link6_from_CMC for ARX5 + Sharpa Wave01 (identical on left and right):
# +X_CMC (palm) = -Z_link6, +Y_CMC = +Y_link6, +Z_CMC (fingers) = +X_link6
_T_LINK6_FROM_CMC = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=float)

# Piecewise-linear URDF rubber-pulp-calibrated joint knots (v3.1):
# Order: (thumb_CMC_FE, thumb_CMC_AA, thumb_MCP_FE, thumb_MCP_AA, thumb_IP, opp_MCP_FE, opp_PIP, opp_DIP)
# Calibrated on actual elastomer palmar pulp centers with gentle PIP <= 0.98 (zero scissoring/hooking),
# constant 45-deg jaw tilt, dy=0.0mm to midpoint(index,middle), and stationary pinch center on BOTH left & right hands.
_SHARPA_PINCH_KNOTS = (
    (0.00, 0.0919, (1.414, -0.147, 0.149, -0.107, 0.188, -0.058, 0.844, 0.550)),
    (0.35, 0.0580, (1.396, -0.047, 0.215, -0.058, 0.212, 0.093, 0.969, 0.550)),
    (0.70, 0.0251, (1.401, 0.100, 0.187, -0.034, 0.155, 0.310, 0.980, 0.516)),
    (1.00, 0.0016, (1.425, 0.240, 0.107, -0.042, 0.050, 0.492, 0.936, 0.454)),
)
_SHARPA_POWER_KNOTS = (
    (0.00, 0.1080, (1.430, -0.179, 0.098, -0.129, 0.153, -0.119, 0.769, 0.525)),
    (0.35, 0.0720, (1.405, -0.093, 0.195, -0.071, 0.209, 0.027, 0.910, 0.584)),
    (0.70, 0.0361, (1.395, 0.044, 0.210, -0.037, 0.187, 0.237, 0.968, 0.568)),
    (1.00, 0.0051, (1.413, 0.206, 0.143, -0.031, 0.089, 0.464, 0.938, 0.500)),
)

# URDF distal-rubber-pad-calibrated 55-deg jaw axis and joint knots for single-arm FR3 + Sharpa
# (right_hand_C_MC): flatter PIP arch (0.31..0.55 rad) to avoid table poking/hooking and -4.8 mm
# closure preload at c=1.0 so thin rims/stamps close cleanly onto 200 Hz compliant tactile stop.
_FR3_SHARPA_JAW_TILT_RAD = math.radians(55.0)
_FR3_SHARPA_U_JAW_LOCAL = np.array(
    [-math.cos(_FR3_SHARPA_JAW_TILT_RAD), 0.0, math.sin(_FR3_SHARPA_JAW_TILT_RAD)], dtype=float
)
_FR3_SHARPA_U_APP_LOCAL = np.array(
    [math.sin(_FR3_SHARPA_JAW_TILT_RAD), 0.0, math.cos(_FR3_SHARPA_JAW_TILT_RAD)], dtype=float
)
_FR3_SHARPA_PINCH_KNOTS = (
    (0.00, 0.0899, (1.524, -0.329, -0.076, -0.033, 0.700, 0.425, 0.366, 0.226)),
    (0.32, 0.0600, (1.522, -0.224, -0.048, -0.012, 0.700, 0.532, 0.451, 0.271)),
    (0.64, 0.0300, (1.522, -0.115, -0.028, 0.005, 0.682, 0.667, 0.507, 0.292)),
    (1.00, -0.0048, (1.521, 0.017, -0.003, 0.025, 0.661, 0.836, 0.550, 0.300)),
)
_FR3_SHARPA_POWER_KNOTS = (
    (0.00, 0.1049, (1.681, -0.229, -0.504, 0.057, 0.685, 0.375, 0.315, 0.195)),
    (0.32, 0.0700, (1.687, -0.110, -0.462, 0.079, 0.699, 0.493, 0.421, 0.253)),
    (0.64, 0.0350, (1.691, 0.004, -0.414, 0.093, 0.700, 0.642, 0.496, 0.287)),
    (1.00, -0.0048, (1.696, 0.139, -0.351, 0.105, 0.700, 0.830, 0.550, 0.300)),
)


def _interp_sharpa_knots(knots, c: float) -> tuple[float, ...]:
    c = min(1.0, max(0.0, float(c)))
    for i in range(len(knots) - 1):
        c0, _, q0 = knots[i]
        c1, _, q1 = knots[i + 1]
        if c0 <= c <= c1:
            t = (c - c0) / (c1 - c0) if c1 > c0 else 0.0
            return tuple(a + t * (b - a) for a, b in zip(q0, q1))
    return knots[-1][2]


def _aperture_to_closure(knots, aperture_m: float) -> float:
    ap = float(aperture_m)
    if ap >= knots[0][1]:
        return 0.0
    if ap <= knots[-1][1]:
        return 1.0
    for i in range(len(knots) - 1):
        c0, a0, _ = knots[i]
        c1, a1, _ = knots[i + 1]
        if a0 >= ap >= a1:
            t = (a0 - ap) / (a0 - a1) if a0 > a1 else 0.0
            return c0 + t * (c1 - c0)
    return 1.0


def _sharpa_joint_suffix(name: str) -> str:
    for prefix in ("left_", "right_"):
        if name.startswith(prefix):
            return name[len(prefix) :]
    return name


def _clamp_sharpa_targets(
    joint_names, targets: dict[str, float], limits=None, base_positions=None
) -> list[float]:
    positions = []
    for idx, jname in enumerate(joint_names):
        suffix = _sharpa_joint_suffix(str(jname))
        if suffix not in _SHARPA_DEFAULT_LIMITS:
            raise ValueError(f"dexterous hand helper does not recognize joint: {jname}")
        default_v = (
            float(base_positions[idx])
            if (base_positions is not None and idx < len(base_positions))
            else 0.0
        )
        val = float(targets.get(suffix, default_v))
        lo, hi = (
            limits[idx]
            if limits is not None and idx < len(limits)
            else _SHARPA_DEFAULT_LIMITS[suffix]
        )
        if not math.isfinite(val):
            raise ValueError(f"invalid hand position for {jname}")
        if suffix in targets:
            val = round(val, 4)
        positions.append(min(float(hi), max(float(lo), val)))
    return positions


def _sharpa_synergy_positions(
    joint_names,
    style: str,
    closure: float,
    limits=None,
    *,
    use_fr3_pad_knots: bool = False,
) -> list[float]:
    if style not in _GRASP_DEFAULT_FORCE_N:
        raise ValueError(
            "grasp_hand style must be one of: open, pregrasp, pinch_pregrasp, pinch, power"
        )
    if (
        isinstance(closure, bool)
        or not isinstance(closure, (int, float))
        or not math.isfinite(closure)
        or not 0.0 <= closure <= 1.0
    ):
        raise ValueError("closure must be finite and in [0.0, 1.0]")
    c = float(closure)
    pinch_knots = _FR3_SHARPA_PINCH_KNOTS if use_fr3_pad_knots else _SHARPA_PINCH_KNOTS
    power_knots = _FR3_SHARPA_POWER_KNOTS if use_fr3_pad_knots else _SHARPA_POWER_KNOTS
    tuck_joints = (
        (("MCP_FE", 1.35), ("PIP", 1.45), ("DIP", 1.00))
        if use_fr3_pad_knots
        else (("MCP_FE", 1.25), ("PIP", 1.35), ("DIP", 0.90))
    )
    tuck_pinky_cmc = 0.20 if use_fr3_pad_knots else 0.18
    targets: dict[str, float] = {}
    if style == "open":
        pass
    elif style in ("pinch_pregrasp", "pinch"):
        t_cfe, t_caa, t_mfe, t_maa, t_ip, f_mfe, f_pip, f_dip = _interp_sharpa_knots(pinch_knots, c)
        targets = {
            "thumb_CMC_FE": t_cfe,
            "thumb_CMC_AA": t_caa,
            "thumb_MCP_FE": t_mfe,
            "thumb_MCP_AA": t_maa,
            "thumb_IP": t_ip,
            **{
                f"{f}_{j}": v
                for f in ("index", "middle")
                for j, v in (("MCP_FE", f_mfe), ("PIP", f_pip), ("DIP", f_dip))
            },
            # Tuck ring & pinky tightly into palm out of the workspace
            **{f"{f}_{j}": v for f in ("ring", "pinky") for j, v in tuck_joints},
            "pinky_CMC": tuck_pinky_cmc,
        }
    elif style in ("pregrasp", "power"):
        t_cfe, t_caa, t_mfe, t_maa, t_ip, f_mfe, f_pip, f_dip = _interp_sharpa_knots(power_knots, c)
        targets = {
            "thumb_CMC_FE": t_cfe,
            "thumb_CMC_AA": t_caa,
            "thumb_MCP_FE": t_mfe,
            "thumb_MCP_AA": t_maa,
            "thumb_IP": t_ip,
            **{
                f"{f}_{j}": v
                for f in ("index", "middle", "ring", "pinky")
                for j, v in (("MCP_FE", f_mfe), ("PIP", f_pip), ("DIP", f_dip))
            },
            "pinky_CMC": 0.15 * c,
        }
    return _clamp_sharpa_targets(joint_names, targets, limits=limits)


def _sharpa_semantic_finger_positions(
    joint_names,
    fingers: dict[str, float],
    *,
    thumb_oppose: float | None = None,
    spread: float | None = None,
    limits=None,
    base_positions=None,
    use_fr3_pad_knots: bool = False,
) -> list[float]:
    valid_digits = {"thumb", "index", "middle", "ring", "pinky"}
    unknown = set(fingers) - valid_digits
    if unknown:
        raise ValueError(f"Unknown finger names in fingers dict: {sorted(unknown)}")
    targets: dict[str, float] = {}
    if "thumb" in fingers or thumb_oppose is not None:
        curl = float(fingers.get("thumb", 0.35))
        if not math.isfinite(curl) or not 0.0 <= curl <= 1.0:
            raise ValueError("thumb curl must be in [0.0, 1.0]")
        opp = 0.85 if thumb_oppose is None else float(thumb_oppose)
        if not math.isfinite(opp) or not 0.0 <= opp <= 1.0:
            raise ValueError("thumb_oppose must be in [0.0, 1.0]")
        if use_fr3_pad_knots:
            targets.update(
                {
                    "thumb_CMC_FE": 1.50 * opp,
                    "thumb_CMC_AA": -0.22 + 0.46 * curl,
                    "thumb_MCP_FE": -0.15 + 0.65 * curl,
                    "thumb_MCP_AA": -0.10 + 0.10 * curl,
                    "thumb_IP": 0.15 + 0.65 * curl,
                }
            )
        else:
            targets.update(
                {
                    "thumb_CMC_FE": 1.45 * opp,
                    "thumb_CMC_AA": -0.18 + 0.42 * curl,
                    "thumb_MCP_FE": 0.05 + 0.35 * curl,
                    "thumb_MCP_AA": -0.08 + 0.05 * curl,
                    "thumb_IP": 0.05 + 0.45 * curl,
                }
            )
    mfe_gain, pip_gain, dip_gain = (1.20, 1.40, 0.85) if use_fr3_pad_knots else (1.05, 1.25, 0.75)
    for digit in ("index", "middle", "ring", "pinky"):
        if digit in fingers:
            curl = float(fingers[digit])
            if not math.isfinite(curl) or not 0.0 <= curl <= 1.0:
                raise ValueError(f"{digit} curl must be in [0.0, 1.0]")
            targets[f"{digit}_MCP_FE"] = mfe_gain * curl
            targets[f"{digit}_PIP"] = pip_gain * curl
            targets[f"{digit}_DIP"] = dip_gain * curl
            if digit == "pinky":
                targets["pinky_CMC"] = 0.18 * curl
    if spread is not None:
        sp = float(spread)
        if not math.isfinite(sp) or not -1.0 <= sp <= 1.0:
            raise ValueError("spread must be in [-1.0, 1.0]")
        targets["index_MCP_AA"] = 0.25 * sp
        targets["middle_MCP_AA"] = 0.06 * sp
        targets["ring_MCP_AA"] = -0.10 * sp
        targets["pinky_MCP_AA"] = -0.25 * sp
    return _clamp_sharpa_targets(joint_names, targets, limits=limits, base_positions=base_positions)


def _planned_path(plan, samples):
    return {
        "joint_names": plan["joint_names"],
        "start": plan["position"][0],
        "locked_hand": plan["locked_hand"],
        "positions": samples.tolist(),
    }


def _sample_peak_fingers(sample):
    # The sensor tests unrounded forces. Even an empty list is authoritative.
    if "peak_active_fingers" in sample:
        return list(sample["peak_active_fingers"])
    threshold = sample.get("contact_threshold_n", 0.05)
    return [
        finger
        for finger, entry in (sample.get("by_finger") or {}).items()
        if entry.get("peak_force_n", 0.0) >= threshold
    ]


def _merge_tactile_peaks(acc, cur):
    if cur is None:
        return acc
    if acc is None:
        return {
            **cur,
            "peak_active_fingers": _sample_peak_fingers(cur),
            "by_finger": {k: dict(v) for k, v in (cur.get("by_finger") or {}).items()},
            "by_link_n": dict(cur.get("by_link_n") or {}),
            "peak_by_link_n": dict(cur.get("peak_by_link_n") or {}),
        }
    merged = {
        **cur,
        "peak_total_force_n": round(
            max(acc.get("peak_total_force_n", 0.0), cur.get("peak_total_force_n", 0.0)), 3
        ),
        "by_finger": {},
        "by_link_n": dict(cur.get("by_link_n") or {}),
        "peak_by_link_n": dict(acc.get("peak_by_link_n") or {}),
    }
    for ln, val in (cur.get("peak_by_link_n") or {}).items():
        if val > merged["peak_by_link_n"].get(ln, 0.0):
            merged["peak_by_link_n"][ln] = val
    acc_bf = acc.get("by_finger") or {}
    cur_bf = cur.get("by_finger") or {}
    for g, entry in cur_bf.items():
        prev_peak = (acc_bf.get(g) or {}).get("peak_force_n", 0.0)
        merged["by_finger"][g] = {
            **entry,
            "peak_force_n": round(max(prev_peak, entry.get("peak_force_n", 0.0)), 3),
        }
    active = _sample_peak_fingers(acc) + _sample_peak_fingers(cur)
    # Preserve sensor order, including reported fingers absent from sparse samples.
    order = dict.fromkeys([*acc_bf, *cur_bf, *active])
    merged["peak_active_fingers"] = [finger for finger in order if finger in active]
    return merged


class BimanualPrimitives:
    def __init__(self, env, check_cancelled):
        self.env, self.check_cancelled = env, check_cancelled

    def _resolve_hand_frame(self, arm_id: str | None = None) -> tuple[str, bool, bool]:
        env_meta = self.env.metadata
        meta = self._arm_metadata(arm_id)
        profile = str(meta.get("robot_profile") or env_meta.get("robot_profile") or "")
        explicit_tool_frame = str(meta.get("tool_frame") or "")
        tool_frame = explicit_tool_frame
        hand_joint_names = meta.get("hand_joint_names") or ()
        arm_joint_names = meta.get("joint_names") or env_meta.get("joint_names") or ()
        is_left = (
            str(arm_id or "").lower() == "left"
            or tool_frame.startswith("left_")
            or str(meta.get("robot_id") or "").startswith("left")
            or any(str(name).startswith("left_") for name in hand_joint_names)
        )
        if not tool_frame:
            if profile.startswith("arx5") or (
                len(arm_joint_names) == 6 and "joint6" in arm_joint_names
            ):
                tool_frame = "link6"
            else:
                tool_frame = "left_hand_C_MC" if is_left else "right_hand_C_MC"
        use_fr3_pad = (
            profile == "fr3_sharpa"
            or explicit_tool_frame.endswith("_C_MC")
            or (not env_meta.get("arms") and tool_frame.endswith("_C_MC"))
        )
        return tool_frame, is_left, use_fr3_pad

    def _width(self, gripper, metadata=None):
        if not math.isfinite(gripper) or not -1 <= gripper <= 1:
            raise ValueError("gripper must be in [-1, 1]: -1 open, +1 close")
        metadata = self.env.metadata if metadata is None else metadata
        return (1 - gripper) * 0.5 * metadata["gripper_max_width_m"]

    def _hand_contact_force(self, requested, *, default=None):
        if requested is None and default is None:
            return None
        if not self.env.metadata.get("tactile_feedback"):
            raise ValueError("max_contact_force_n requires tactile_feedback to be enabled")
        if requested is None:
            return default
        if (
            not isinstance(requested, (int, float))
            or not math.isfinite(requested)
            or requested <= 0
        ):
            raise ValueError("max_contact_force_n must be positive and finite")
        return float(requested)

    def _period(self):
        hz = self.env.metadata["control_hz"]
        _positive(hz, "control_hz")
        return 1 / hz

    def _arm_metadata(self, arm_id):
        metadata = self.env.metadata
        arms = metadata.get("arms", {})
        if arms:
            if not isinstance(arm_id, str) or arm_id not in arms:
                raise ValueError(f"select a configured arm_id from {', '.join(arms)}")
            return arms[arm_id]
        if arm_id is not None and arm_id != metadata["robot_id"]:
            raise ValueError("arm_id does not match the configured robot")
        return metadata

    def _state(self):
        self.check_cancelled()
        feedback = self.env.motion_state()
        if feedback["episode_id"] != self.env.last_obs["episode_id"]:
            raise RuntimeError("robot feedback belongs to a different episode")
        return self.env._execution_result(feedback)

    def _move(
        self,
        name,
        xyz,
        quat,
        gripper,
        substeps,
        tol,
        ori_tol,
        arm_id=None,
        stop_on_contact_n=None,
    ):
        _validate_substeps(substeps)
        _positive(tol, "tol")
        _positive(ori_tol, "ori_tol")
        if stop_on_contact_n is not None:
            if not self.env.metadata.get("tactile_feedback"):
                raise ValueError("stop_on_contact_n requires tactile_feedback to be enabled")
            _positive(stop_on_contact_n, "stop_on_contact_n")
        metadata = self._arm_metadata(arm_id)
        named = bool(self.env.metadata.get("arms"))
        if gripper is not None and not metadata.get("supports_gripper_width", True):
            raise ValueError("use set_hand for a dexterous hand")
        width = None if gripper is None else self._width(gripper, metadata)
        target = np.asarray(xyz, dtype=float)
        if target.shape != (3,) or not np.isfinite(target).all():
            raise ValueError("xyz must contain three finite world-frame metres")
        rotation = None if quat is None else _rotation(quat)
        feedback = self._state()

        def measured(row):
            return row["robots"][arm_id]["state"] if named else row["robot_state"]

        if rotation is None:
            rotation = _rotation(measured(feedback)["hand_quaternion"])
        route = {"arm_id": arm_id} if named else {}
        planned = self.env.plan_path(
            target.tolist(), rotation.as_quat(scalar_first=True).tolist(), **route
        )
        self.check_cancelled()
        if planned["status"] != "Success":
            feedback = self._state()
            return ToolResult(
                data={
                    "name": name,
                    "success": False,
                    "completed": False,
                    "converged": False,
                    "stop_reason": "plan_failed" if feedback["status"]["active"] else "episode_end",
                    "plan_status": planned["status"],
                    "error": planned.get("error", "path planning failed"),
                    "steps_used": 0,
                    "recoverable": feedback["status"]["active"],
                    "sim_time_s": feedback["sim_time_s"],
                    "robot_state": measured(feedback),
                    **route,
                }
            )
        path = np.asarray(planned["position"], dtype=float)
        names = planned["joint_names"]
        if (
            path.ndim != 2
            or not len(path)
            or path.shape[1] != len(names)
            or not np.isfinite(path).all()
        ):
            raise ValueError("planner returned an invalid joint path")
        if substeps == 1:
            path = path[-1:]
        elif len(path) > substeps:
            path = path[np.linspace(0, len(path) - 1, substeps).astype(int)]
        used, max_drift = 0, 0.0
        tactile_acc = None
        stopped_on_contact = False
        start = np.asarray(measured(feedback)["hand_position"])
        for q in path:
            self.check_cancelled()
            if not feedback["status"]["active"]:
                break
            action = {
                "robot_id": metadata["robot_id"],
                "kind": "joint_abs",
                "joint_names": names,
                "values": q.tolist(),
                "duration_s": self._period(),
            }
            if width is not None:
                action["gripper_width_m"] = width
            payload = {"actions": [action]}
            if named:
                payload = {"arms": {arm_id: payload}}
                if used == 0 and "locked_hand" in planned:
                    payload["planned_paths"] = {arm_id: _planned_path(planned, path)}
            feedback = self.env.control("execute", payload)
            used += 1
            step_state = measured(feedback)
            step_tac = step_state.get("tactile")
            if step_tac is not None:
                tactile_acc = _merge_tactile_peaks(tactile_acc, step_tac)
            max_drift = max(
                max_drift,
                float(np.linalg.norm(np.asarray(step_state["hand_position"]) - start)),
            )
            if (
                stop_on_contact_n is not None
                and step_tac is not None
                and max(
                    float(step_tac.get("total_force_n", 0.0)),
                    float(step_tac.get("peak_total_force_n", 0.0)),
                )
                >= float(stop_on_contact_n)
            ):
                stopped_on_contact = True
                break
        path_done = used == len(path)
        actual = measured(feedback)
        actual_pos = np.asarray(actual["hand_position"], dtype=float)
        actual_rot = _rotation(actual["hand_quaternion"])
        distance = float(np.linalg.norm(target - actual_pos))
        angle = float((rotation * actual_rot.inv()).magnitude())
        extended_motion = (
            named
            or self.env.metadata.get("tactile_feedback")
            or not metadata.get("supports_gripper_width", True)
            or name == "move_delta"
        )
        # Keep ordinary single-arm moves within their original control-tick budget.
        max_settle = 30 if substeps >= 5 and extended_motion else 0
        settle_used = 0
        if (
            max_settle > 0
            and path_done
            and feedback["status"]["active"]
            and not stopped_on_contact
            and (distance >= tol or angle >= ori_tol)
        ):
            q_final = path[-1].tolist()
            prev_pos = actual_pos
            prev_rot = actual_rot
            stall_ticks = 0
            while (
                settle_used < max_settle
                and feedback["status"]["active"]
                and not stopped_on_contact
                and (distance >= tol or angle >= ori_tol)
            ):
                self.check_cancelled()
                action = {
                    "robot_id": metadata["robot_id"],
                    "kind": "joint_abs",
                    "joint_names": names,
                    "values": q_final,
                    "duration_s": self._period(),
                }
                if width is not None:
                    action["gripper_width_m"] = width
                payload = {"actions": [action]}
                feedback = self.env.control(
                    "execute", {"arms": {arm_id: payload}} if named else payload
                )
                used += 1
                settle_used += 1
                actual = measured(feedback)
                step_tac = actual.get("tactile")
                if step_tac is not None:
                    tactile_acc = _merge_tactile_peaks(tactile_acc, step_tac)
                actual_pos = np.asarray(actual["hand_position"], dtype=float)
                actual_rot = _rotation(actual["hand_quaternion"])
                max_drift = max(max_drift, float(np.linalg.norm(actual_pos - start)))
                distance = float(np.linalg.norm(target - actual_pos))
                angle = float((rotation * actual_rot.inv()).magnitude())
                if (
                    stop_on_contact_n is not None
                    and step_tac is not None
                    and max(
                        float(step_tac.get("total_force_n", 0.0)),
                        float(step_tac.get("peak_total_force_n", 0.0)),
                    )
                    >= float(stop_on_contact_n)
                ):
                    stopped_on_contact = True
                    break
                pos_step = float(np.linalg.norm(actual_pos - prev_pos))
                rot_step = float((actual_rot * prev_rot.inv()).magnitude())
                if pos_step < 0.0008 and rot_step < 0.004:
                    stall_ticks += 1
                    if stall_ticks >= 4:
                        break
                else:
                    stall_ticks = 0
                prev_pos = actual_pos
                prev_rot = actual_rot
        completed = path_done and not stopped_on_contact
        stop_reason = (
            "contact_stop" if stopped_on_contact else ("completed" if completed else "episode_end")
        )
        return ToolResult(
            data={
                "name": name,
                **route,
                "success": completed,
                "completed": completed,
                "stop_reason": stop_reason,
                **(
                    {"stopped_on_contact": stopped_on_contact}
                    if stop_on_contact_n is not None
                    else {}
                ),
                "plan_status": planned["status"],
                "target_xyz": target.tolist(),
                "final_eef_pos": actual["hand_position"],
                **(
                    {"delta_xyz_achieved": (actual_pos - start).tolist()} if extended_motion else {}
                ),
                "final_dist_m": distance,
                "final_orientation_error_rad": angle,
                "converged": distance < tol and angle < ori_tol,
                "steps_used": used,
                "waypoints": len(path),
                "substeps": substeps,
                "max_pos_drift_m": max_drift,
                "sim_time_s": feedback["sim_time_s"],
                "terminated": feedback["status"]["success"],
                "truncated": not feedback["status"]["active"] and not feedback["status"]["success"],
                **(
                    {"tactile": tactile_acc or actual["tactile"]}
                    if (tactile_acc is not None or "tactile" in actual)
                    else {}
                ),
            }
        )

    @tool
    def move_delta(
        self,
        dxyz: list[float],
        *,
        delta_yaw: float | None = None,
        delta_pitch: float | None = None,
        gripper: float | None = None,
        substeps: int = 5,
        tol: float = 0.012,
        ori_tol: float = 0.05,
        stop_on_contact_n: float | None = None,
        arm_id: str | None = None,
    ) -> ToolResult:
        """Plan a short relative world-frame displacement [dx, dy, dz] in metres from
        the arm's current hand_position, with optional world-Z delta_yaw and world-X
        delta_pitch in radians. Defaults to substeps=5 for responsive micro-adjustments,
        hinged lid arcs, pouring tilts, or moving targets. Omitted orientation and
        gripper command are held. Select a configured arm_id in dual-arm environments.
        """
        delta = np.asarray(dxyz, dtype=float)
        if delta.shape != (3,) or not np.isfinite(delta).all():
            raise ValueError("dxyz must contain three finite world-frame metres")
        if delta_yaw is not None and not math.isfinite(delta_yaw):
            raise ValueError("delta_yaw must be finite")
        if delta_pitch is not None and not math.isfinite(delta_pitch):
            raise ValueError("delta_pitch must be finite")
        self._arm_metadata(arm_id)
        named = bool(self.env.metadata.get("arms"))
        feedback = self._state()
        state = feedback["robots"][arm_id]["state"] if named else feedback["robot_state"]
        target = (np.asarray(state["hand_position"], dtype=float) + delta).tolist()
        quat = None
        if delta_yaw is not None or delta_pitch is not None:
            rot = _rotation(state["hand_quaternion"])
            if delta_yaw is not None:
                rot = Rotation.from_rotvec([0.0, 0.0, delta_yaw]) * rot
            if delta_pitch is not None:
                rot = Rotation.from_rotvec([delta_pitch, 0.0, 0.0]) * rot
            quat = rot.as_quat(scalar_first=True).tolist()
        result = self._move(
            "move_delta", target, quat, gripper, substeps, tol, ori_tol, arm_id, stop_on_contact_n
        )
        result.data["requested_dxyz"] = delta.tolist()
        return result

    @tool
    def move_dual(
        self,
        *,
        left_xyz: list[float] | None = None,
        left_quat: list[float] | None = None,
        left_gripper: float | None = None,
        right_xyz: list[float] | None = None,
        right_quat: list[float] | None = None,
        right_gripper: float | None = None,
        left_arm_id: str = "left",
        right_arm_id: str = "right",
        substeps: int = 15,
        tol: float = 0.012,
        ori_tol: float = 0.05,
    ) -> ToolResult:
        """Plan and execute both arms simultaneously in lockstep on the same physics ticks.
        Provide world XYZ / wxyz quaternion / gripper targets for one or both arms; omitted
        orientation or gripper on a requested arm is held (omitted XYZ holds current XYZ).
        Both paths are planned before any motion runs — if either plan fails, nothing moves.
        Paths are resampled to equal length so both arms start and finish together.
        Default arm IDs are 'left' and 'right'; pass left_arm_id/right_arm_id if configured
        differently in control_metadata['arms'].
        """
        _validate_substeps(substeps)
        _positive(tol, "tol")
        _positive(ori_tol, "ori_tol")
        if not self.env.metadata.get("arms"):
            raise ValueError("move_dual requires a dual-arm environment")
        requests = []
        if any(v is not None for v in (left_xyz, left_quat, left_gripper)):
            requests.append((left_arm_id, left_xyz, left_quat, left_gripper))
        if any(v is not None for v in (right_xyz, right_quat, right_gripper)):
            requests.append((right_arm_id, right_xyz, right_quat, right_gripper))
        if not requests:
            raise ValueError("provide targets for at least one arm")
        if len(requests) == 2 and requests[0][0] == requests[1][0]:
            raise ValueError("left_arm_id and right_arm_id must be distinct")

        metas, targets, rotations, widths = {}, {}, {}, {}
        for aid, xyz, quat, gripper in requests:
            meta = self._arm_metadata(aid)
            if gripper is not None and not meta.get("supports_gripper_width", True):
                raise ValueError("use set_hand for a dexterous hand")
            widths[aid] = None if gripper is None else self._width(gripper, meta)
            if xyz is not None:
                arr = np.asarray(xyz, dtype=float)
                if arr.shape != (3,) or not np.isfinite(arr).all():
                    raise ValueError(f"{aid} xyz must contain three finite world-frame metres")
                targets[aid] = arr
            else:
                targets[aid] = None
            rotations[aid] = None if quat is None else _rotation(quat)
            metas[aid] = meta

        feedback = self._state()
        active_arms = [aid for aid, *_ in requests]
        for aid in active_arms:
            state = feedback["robots"][aid]["state"]
            if targets[aid] is None:
                targets[aid] = np.asarray(state["hand_position"], dtype=float)
            if rotations[aid] is None:
                rotations[aid] = _rotation(state["hand_quaternion"])

        def plan_failure(aid, planned, feedback):
            return ToolResult(
                data={
                    "name": "move_dual",
                    "arm_ids": active_arms,
                    "failed_arm_id": aid,
                    "success": False,
                    "completed": False,
                    "converged": False,
                    "stop_reason": (
                        "plan_failed" if feedback["status"]["active"] else "episode_end"
                    ),
                    "plan_status": planned["status"],
                    "error": planned.get("error", "path planning failed"),
                    "arms": {k: {"plan_status": v["status"]} for k, v in plans.items()},
                    "steps_used": 0,
                    "recoverable": feedback["status"]["active"],
                    "sim_time_s": feedback["sim_time_s"],
                    "robots": {k: feedback["robots"][k]["state"] for k in active_arms},
                }
            )

        plans, paths, joint_names = {}, {}, {}
        for aid in active_arms:
            planned = self.env.plan_path(
                targets[aid].tolist(),
                rotations[aid].as_quat(scalar_first=True).tolist(),
                arm_id=aid,
            )
            self.check_cancelled()
            plans[aid] = planned
            if planned["status"] != "Success":
                feedback = self._state()
                return plan_failure(aid, planned, feedback)
            path = np.asarray(planned["position"], dtype=float)
            names = planned["joint_names"]
            if (
                path.ndim != 2
                or not len(path)
                or path.shape[1] != len(names)
                or not np.isfinite(path).all()
            ):
                raise ValueError(f"planner returned an invalid joint path for {aid}")
            paths[aid] = path
            joint_names[aid] = names

        max_len = max(len(path) for path in paths.values())
        n_steps = 1 if substeps == 1 else min(substeps, max_len)
        sampled = {}
        for aid, path in paths.items():
            if n_steps == 1:
                sampled[aid] = path[-1:]
            else:
                idx = np.round(np.linspace(0, len(path) - 1, n_steps)).astype(int)
                sampled[aid] = path[idx]

        planned_paths = {}
        if all("locked_hand" in p for p in plans.values()):
            # The first hand can move after its own plan returned, especially
            # while waiting for the other arm in realtime mode.
            feedback = self._state()
            for aid, plan in plans.items():
                locked = plan["locked_hand"]
                meta = metas[aid]
                state = feedback["robots"][aid]["state"]
                hand = np.asarray(state["hand_joint_pos"], dtype=float)
                limits = meta.get("hand_joint_limits_rad")
                if limits is not None and len(limits):
                    hand = np.clip(hand, *np.asarray(limits).T)
                reference = [locked[n] for n in meta["hand_joint_names"]]
                if not np.allclose(hand, reference, rtol=0, atol=0.05):
                    plans[aid] = {
                        "status": "Fail",
                        "error": f"{aid} hand configuration changed during planning. Request a new path.",
                    }
                    return plan_failure(aid, plans[aid], feedback)
                planned_paths[aid] = _planned_path(plan, sampled[aid])

        starts = {
            aid: np.asarray(feedback["robots"][aid]["state"]["hand_position"], dtype=float)
            for aid in active_arms
        }
        max_drifts = {aid: 0.0 for aid in active_arms}
        # Each execute RPC resets the sensor peaks, including during settling.
        tactile = dict.fromkeys(active_arms)
        used = 0
        period = self._period()
        for step_idx in range(n_steps):
            self.check_cancelled()
            if not feedback["status"]["active"]:
                break
            arms_payload = {}
            for aid in active_arms:
                action = {
                    "robot_id": metas[aid]["robot_id"],
                    "kind": "joint_abs",
                    "joint_names": joint_names[aid],
                    "values": sampled[aid][step_idx].tolist(),
                    "duration_s": period,
                }
                if widths[aid] is not None:
                    action["gripper_width_m"] = widths[aid]
                arms_payload[aid] = {"actions": [action]}
            payload = {"arms": arms_payload}
            if step_idx == 0 and planned_paths:
                payload["planned_paths"] = planned_paths
            feedback = self.env.control("execute", payload)
            used += 1
            for aid in active_arms:
                state = feedback["robots"][aid]["state"]
                tactile[aid] = _merge_tactile_peaks(tactile[aid], state.get("tactile"))
                pos = np.asarray(state["hand_position"], dtype=float)
                max_drifts[aid] = max(max_drifts[aid], float(np.linalg.norm(pos - starts[aid])))

        path_done = used == n_steps
        max_settle = 30 if substeps >= 5 else 0
        settle_used = 0
        if max_settle > 0 and path_done and feedback["status"]["active"]:

            def _dual_unconverged():
                for aid in active_arms:
                    st_a = feedback["robots"][aid]["state"]
                    d_a = float(
                        np.linalg.norm(
                            targets[aid] - np.asarray(st_a["hand_position"], dtype=float)
                        )
                    )
                    r_a = float(
                        (rotations[aid] * _rotation(st_a["hand_quaternion"]).inv()).magnitude()
                    )
                    if d_a >= tol or r_a >= ori_tol:
                        return True
                return False

            if _dual_unconverged():
                prev_poses = {
                    aid: (
                        np.asarray(feedback["robots"][aid]["state"]["hand_position"], dtype=float),
                        _rotation(feedback["robots"][aid]["state"]["hand_quaternion"]),
                    )
                    for aid in active_arms
                }
                stall_ticks = 0
                while (
                    settle_used < max_settle
                    and feedback["status"]["active"]
                    and _dual_unconverged()
                ):
                    self.check_cancelled()
                    arms_payload = {}
                    for aid in active_arms:
                        action = {
                            "robot_id": metas[aid]["robot_id"],
                            "kind": "joint_abs",
                            "joint_names": joint_names[aid],
                            "values": sampled[aid][-1].tolist(),
                            "duration_s": period,
                        }
                        if widths[aid] is not None:
                            action["gripper_width_m"] = widths[aid]
                        arms_payload[aid] = {"actions": [action]}
                    feedback = self.env.control("execute", {"arms": arms_payload})
                    used += 1
                    settle_used += 1
                    all_stalled = True
                    for aid in active_arms:
                        st_a = feedback["robots"][aid]["state"]
                        tactile[aid] = _merge_tactile_peaks(tactile[aid], st_a.get("tactile"))
                        cur_p = np.asarray(st_a["hand_position"], dtype=float)
                        cur_r = _rotation(st_a["hand_quaternion"])
                        max_drifts[aid] = max(
                            max_drifts[aid], float(np.linalg.norm(cur_p - starts[aid]))
                        )
                        prv_p, prv_r = prev_poses[aid]
                        if (
                            float(np.linalg.norm(cur_p - prv_p)) >= 0.0008
                            or float((cur_r * prv_r.inv()).magnitude()) >= 0.004
                        ):
                            all_stalled = False
                        prev_poses[aid] = (cur_p, cur_r)
                    if all_stalled:
                        stall_ticks += 1
                        if stall_ticks >= 4:
                            break
                    else:
                        stall_ticks = 0

        arm_results = {}
        for aid in active_arms:
            actual = feedback["robots"][aid]["state"]
            actual_pos = np.asarray(actual["hand_position"], dtype=float)
            distance = float(np.linalg.norm(targets[aid] - actual_pos))
            angle = float((rotations[aid] * _rotation(actual["hand_quaternion"]).inv()).magnitude())
            arm_results[aid] = {
                "plan_status": plans[aid]["status"],
                "target_xyz": targets[aid].tolist(),
                "final_eef_pos": actual["hand_position"],
                "delta_xyz_achieved": (actual_pos - starts[aid]).tolist(),
                "final_dist_m": distance,
                "final_orientation_error_rad": angle,
                "converged": distance < tol and angle < ori_tol,
                "max_pos_drift_m": max_drifts[aid],
                **({"tactile": tactile[aid]} if tactile[aid] is not None else {}),
            }
        completed = path_done
        return ToolResult(
            data={
                "name": "move_dual",
                "arm_ids": active_arms,
                "arms": arm_results,
                "success": completed,
                "completed": completed,
                "converged": all(item["converged"] for item in arm_results.values()),
                "stop_reason": "completed" if completed else "episode_end",
                "steps_used": used,
                "waypoints": n_steps,
                "substeps": substeps,
                "sim_time_s": feedback["sim_time_s"],
                "terminated": feedback["status"]["success"],
                "truncated": not feedback["status"]["active"] and not feedback["status"]["success"],
            }
        )

    @tool
    def move_pose(
        self,
        xyz: list[float],
        *,
        target_quaternion: list[float],
        gripper: float | None = None,
        substeps: int = 25,
        tol: float = 0.012,
        ori_tol: float = 0.05,
        stop_on_contact_n: float | None = None,
        arm_id: str | None = None,
    ) -> ToolResult:
        """Plan to world XYZ metres and an explicit world wxyz target_quaternion for the
        arm's tool frame. substeps defaults to 25 and accepts integers from 1 through 25;
        named-arm, dexterous or tactile sessions may settle at the end of the path when
        substeps >= 5. For ARX5 grippers, [0.70710678,0,0.70710678,0] points link6 +X
        down with jaws opening along world Y. For dexterous hands, use hand_quat(approach_dir=...,
        jaw_dir=..., arm_id=...) instead of guessing quaternions. Omitted gripper commands
        are held. Pass arm_id in dual-arm tasks. Planning checks robot self/table
        collisions only, not objects or held cargo. Use stop_on_contact_n (at least 12 N)
        only for guarded empty-hand approaches toward flat surfaces. Inspect converged and
        final_dist_m.
        """
        return self._move(
            "move_pose",
            xyz,
            target_quaternion,
            gripper,
            substeps,
            tol,
            ori_tol,
            arm_id,
            stop_on_contact_n,
        )

    def _rotate(self, name, target, delta, pitch, gripper, substeps, tol, pos_tol, arm_id=None):
        if (target is None) == (delta is None):
            raise ValueError("provide exactly one absolute target or relative delta")
        if not math.isfinite(target if target is not None else delta):
            raise ValueError("rotation angle must be finite")
        _positive(pos_tol, "pos_tol")
        self._arm_metadata(arm_id)
        feedback = self._state()
        state = (
            feedback["robots"][arm_id]["state"]
            if self.env.metadata.get("arms")
            else feedback["robot_state"]
        )
        rotation = _rotation(state["hand_quaternion"])
        if target is not None:
            frame = state.get("tool_frame") or self._resolve_hand_frame(arm_id)[0]
            delta = _wrap(target - _absolute_angle(rotation, frame, pitch=pitch))
        axis = [delta, 0, 0] if pitch else [0, 0, delta]
        result = self._move(
            name,
            state["hand_position"],
            (Rotation.from_rotvec(axis) * rotation).as_quat(scalar_first=True).tolist(),
            gripper,
            substeps,
            0.012,
            tol,
            arm_id,
        )
        if "max_pos_drift_m" in result.data:
            result.data["position_hold_ok"] = result.data["max_pos_drift_m"] <= pos_tol
        return result

    @tool
    def rotate_wrist(
        self,
        *,
        target_yaw: float | None = None,
        delta_yaw: float | None = None,
        gripper: float | None = None,
        substeps: int = 25,
        tol: float = 0.02,
        pos_tol: float = 0.03,
        arm_id: str | None = None,
    ) -> ToolResult:
        """Plan a world-Z rotation in radians at current hand XYZ.
        Supply target_yaw (world XY heading of link6 +Z or C_MC +X) OR delta_yaw.
        Full planning may move the hand along the path; position_hold_ok checks
        sampled feedback, not continuous safety.
        Omitted gripper command is held. Same substeps choices as move_pose.
        """
        return self._rotate(
            "rotate_wrist", target_yaw, delta_yaw, False, gripper, substeps, tol, pos_tol, arm_id
        )

    @tool
    def rotate_pitch(
        self,
        *,
        target_pitch: float | None = None,
        delta_pitch: float | None = None,
        gripper: float | None = None,
        substeps: int = 25,
        tol: float = 0.02,
        pos_tol: float = 0.03,
        arm_id: str | None = None,
    ) -> ToolResult:
        """Plan a world-X rotation in radians at current hand XYZ.
        Supply target_pitch (tilt of link6 +X or C_MC +Z from world -Z toward +Y)
        OR delta_pitch. Use move_pose for general 3-D orientation. Same sampling as
        move_pose. Inspect position_hold_ok; the path need not keep hand position fixed.
        """
        return self._rotate(
            "rotate_pitch", target_pitch, delta_pitch, True, gripper, substeps, tol, pos_tol, arm_id
        )

    def _gripper(self, name, gripper, steps, arm_id):
        _budget(steps)
        arms = self.env.metadata.get("arms", {})
        metadata = self._arm_metadata(arm_id)
        if not metadata.get("supports_gripper_width", True):
            raise ValueError("the selected arm does not support gripper width")
        width = self._width(gripper, metadata)
        payload = {"width_m": width, "duration_s": steps * self._period()}
        if arm_id is not None:
            payload["arm_id"] = arm_id
        self.check_cancelled()
        feedback = self.env.control("gripper", payload)
        state = feedback["robots"][arm_id]["state"] if arms else feedback["robot_state"]
        opening = float(state["finger_gap"])
        closing = gripper > 0 and width < 0.015
        return ToolResult(
            data={
                "name": name,
                "gripper": gripper,
                "steps": steps,
                "target_width_m": width,
                "final_gripper_opening": opening,
                "gripper_stalled_on_object": bool(closing and (opening - width) > 0.004),
                "gripper_closed_empty": bool(closing and opening <= 0.003),
                **({"arm_id": arm_id} if arm_id is not None else {}),
                "sim_time_s": feedback["sim_time_s"],
                "terminated": feedback["status"]["success"],
                "truncated": not feedback["status"]["active"] and not feedback["status"]["success"],
                "note": "Finger opening is not proof of grasp or successful placement.",
                **({"tactile": state["tactile"]} if "tactile" in state else {}),
            }
        )

    @tool
    def set_gripper(
        self, *, gripper: float = -1.0, steps: int = 5, arm_id: str | None = None
    ) -> ToolResult:
        """Hold the arm and set opening for steps/control_hz seconds. -1 open, +1 close.
        For dual-arm environments, select a configured arm_id.
        Environment motion and task verdicts continue throughout.
        """
        return self._gripper("set_gripper", gripper, steps, arm_id)

    @tool
    def release(self, *, max_steps: int = 20, arm_id: str | None = None) -> ToolResult:
        """Open the gripper for max_steps/control_hz seconds without retreating.
        For dual-arm environments, select a configured arm_id.
        """
        return self._gripper("release", -1.0, max_steps, arm_id)

    @tool
    def set_hand(
        self,
        positions_rad: list[float] | None = None,
        *,
        fingers: dict[str, float] | None = None,
        thumb_oppose: float | None = None,
        spread: float | None = None,
        steps: int = 8,
        max_contact_force_n: float | None = None,
        arm_id: str | None = None,
    ) -> ToolResult:
        """Control a dexterous hand either by per-finger semantic curls OR raw 22-DoF joint radians.

        Two modes (pass one):
        1. High-level per-finger control:
           fingers={'thumb': 0.2, 'index': 0.4, 'middle': 0.4, 'ring': 1.0, 'pinky': 1.0}
           Each curl is in [0.0 (straight) .. 1.0 (fully flexed)]. Omitted fingers hold their
           current measured pose. Optional thumb_oppose in [0.0..1.0] (default 0.85)
           controls thumb opposition across the palm; optional spread in [-1.0..1.0] abducts fingers.
        2. Raw joint control: positions_rad = list of all hand joints in hand_joint_names order.

        Pass positive max_contact_force_n (e.g. 6.0..12.0 N) to engage 200 Hz per-finger compliant
        force tracking that actively holds grip force during subsequent arm lifts.
        """
        _budget(steps)
        metadata = self._arm_metadata(arm_id)
        names = metadata.get("hand_joint_names", ())
        if not names:
            raise ValueError("set_hand requires a dexterous hand arm")
        limits = metadata.get("hand_joint_limits_rad") or metadata.get("hand_joint_limits")
        if positions_rad is not None and (
            fingers is not None or thumb_oppose is not None or spread is not None
        ):
            raise ValueError("Pass either positions_rad OR fingers/thumb_oppose/spread, not both")
        if positions_rad is not None:
            if len(positions_rad) != len(names) or not all(map(math.isfinite, positions_rad)):
                raise ValueError("Supply every dexterous hand joint in radians")
            target_positions = [float(v) for v in positions_rad]
        elif fingers is not None or thumb_oppose is not None or spread is not None:
            _, _, use_fr3_pad = self._resolve_hand_frame(arm_id)
            feedback = self._state()
            state = (
                feedback["robots"][arm_id]["state"]
                if self.env.metadata.get("arms")
                else feedback["robot_state"]
            )
            base_pos = state["hand_joint_pos"]
            if len(base_pos) != len(names):
                raise ValueError("incomplete measured hand positions")
            target_positions = _sharpa_semantic_finger_positions(
                names,
                fingers or {},
                thumb_oppose=thumb_oppose,
                spread=spread,
                limits=limits,
                base_positions=base_pos,
                use_fr3_pad_knots=use_fr3_pad,
            )
        else:
            raise ValueError("Supply either fingers={...} or positions_rad=[...]")
        action = {
            "robot_id": metadata["robot_id"],
            "kind": "hand_abs",
            "joint_names": list(names),
            "values": target_positions,
            "duration_s": steps * self._period(),
        }
        force = self._hand_contact_force(max_contact_force_n)
        if force is not None:
            action["max_contact_force_n"] = force
        payload = {"actions": [action]}
        named = bool(self.env.metadata.get("arms"))
        self.check_cancelled()
        feedback = self.env.control("execute", {"arms": {arm_id: payload}} if named else payload)
        state = feedback["robots"][arm_id]["state"] if named else feedback["robot_state"]
        tactile = state.get("tactile")
        return ToolResult(
            data={
                "arm_id": arm_id,
                "hand_joint_names": list(names),
                "hand_joint_positions_rad": state["hand_joint_pos"],
                **(
                    {"stopped_fingers": list((tactile or {}).get("stopped_fingers", []))}
                    if max_contact_force_n is not None
                    else {}
                ),
                "sim_time_s": feedback["sim_time_s"],
                "environment_status": feedback["status"],
                **({"tactile": tactile} if tactile is not None else {}),
            }
        )

    @tool(readonly=True)
    def hand_quat(
        self,
        finger_dir: list[float] | None = None,
        palm_dir: list[float] | None = None,
        *,
        approach_dir: list[float] | None = None,
        jaw_dir: list[float] | None = None,
        strict_jaw_sign: bool = False,
        arm_id: str | None = None,
    ) -> ToolResult:
        """Compute an exact right-handed world [w,x,y,z] quaternion for a dexterous hand's
        configured tool_frame (automatically handling both link6 on dual-arm ARX5+Sharpa and
        right_hand_C_MC on single-arm FR3+Sharpa, as well as left vs right chirality).
        Pure kinematics; uses no sim time.

        Two modes:
        1. Level-jaw grasp mode (RECOMMENDED for grasping): pass approach_dir and jaw_dir.
           - approach_dir: world direction the hand approaches the object (e.g. [0,0,-1] top-down,
             [1,0,0] horizontal reach-in).
           - jaw_dir: world axis across the object between thumb and opposing fingers (e.g. [1,0,0]
             or [0,1,0]). Automatically pitches the hand 45 deg so thumb pulp and index/middle pulps
             arrive LEVEL along jaw_dir, and canonicalizes jaw_dir sign when needed (unless
             strict_jaw_sign=True) to avoid inward/upside-down 135-deg wrist twists.
        2. Direct palm/finger mode: pass finger_dir (wrist-to-fingertips in world) and palm_dir
           (inner palm normal in world).
        """
        tool_frame, is_left, use_fr3_pad = self._resolve_hand_frame(arm_id)
        u_jaw_local = _FR3_SHARPA_U_JAW_LOCAL if use_fr3_pad else _SHARPA_U_JAW_LOCAL
        u_app_local = _FR3_SHARPA_U_APP_LOCAL if use_fr3_pad else _SHARPA_U_APP_LOCAL

        use_jaw = approach_dir is not None or jaw_dir is not None
        use_raw = finger_dir is not None or palm_dir is not None
        if use_jaw and use_raw:
            raise ValueError(
                "Pass either (approach_dir, jaw_dir) OR (finger_dir, palm_dir), not both"
            )
        jaw_flipped = False
        if use_jaw:
            if approach_dir is None or jaw_dir is None:
                raise ValueError("Both approach_dir and jaw_dir are required in level-jaw mode")
            a = np.asarray(approach_dir, dtype=float)
            j_raw = np.asarray(jaw_dir, dtype=float)
            if (
                a.shape != (3,)
                or j_raw.shape != (3,)
                or not (np.isfinite(a).all() and np.isfinite(j_raw).all())
            ):
                raise ValueError("approach_dir and jaw_dir must each be 3 finite floats")
            an = float(np.linalg.norm(a))
            if an < 1e-6:
                raise ValueError("approach_dir must be non-zero")
            a = a / an
            j = j_raw - float(np.dot(j_raw, a)) * a
            jn = float(np.linalg.norm(j))
            if jn < 1e-4:
                raise ValueError("jaw_dir and approach_dir must not be parallel")
            j = j / jn
            u_side_local = np.cross(u_app_local, u_jaw_local)
            R_local = np.column_stack([u_app_local, u_jaw_local, u_side_local])

            def _build_cmc(j_vec):
                s_vec = np.cross(a, j_vec)
                s_vec = s_vec / float(np.linalg.norm(s_vec))
                m_cmc = np.column_stack([a, j_vec, s_vec]) @ R_local.T
                t_vec = (-m_cmc[:, 1]) if is_left else m_cmc[:, 1]
                return m_cmc, t_vec

            mat_cmc, thumb_vec = _build_cmc(j)
            if not strict_jaw_sign and (float(thumb_vec[0]) < -0.55 or float(thumb_vec[2]) < -0.55):
                alt_cmc, alt_thumb = _build_cmc(-j)
                if not (float(alt_thumb[0]) < -0.55 or float(alt_thumb[2]) < -0.55):
                    j = -j
                    mat_cmc, thumb_vec = alt_cmc, alt_thumb
                    jaw_flipped = True
            x_cmc, y_cmc, z_cmc = mat_cmc[:, 0], mat_cmc[:, 1], mat_cmc[:, 2]
        elif use_raw:
            if finger_dir is None or palm_dir is None:
                raise ValueError("Both finger_dir and palm_dir are required in palm/finger mode")
            z_cmc = np.asarray(finger_dir, dtype=float)
            x_raw = np.asarray(palm_dir, dtype=float)
            if (
                z_cmc.shape != (3,)
                or x_raw.shape != (3,)
                or not (np.isfinite(z_cmc).all() and np.isfinite(x_raw).all())
            ):
                raise ValueError("finger_dir and palm_dir must each be 3 finite floats")
            zn = float(np.linalg.norm(z_cmc))
            if zn < 1e-6:
                raise ValueError("finger_dir must be non-zero")
            z_cmc = z_cmc / zn
            x_cmc = x_raw - float(np.dot(x_raw, z_cmc)) * z_cmc
            xn = float(np.linalg.norm(x_cmc))
            if xn < 1e-4:
                raise ValueError("palm_dir and finger_dir must not be parallel")
            x_cmc = x_cmc / xn
            y_cmc = np.cross(z_cmc, x_cmc)
            y_cmc = y_cmc / float(np.linalg.norm(y_cmc))
            mat_cmc = np.column_stack([x_cmc, y_cmc, z_cmc])
            thumb_vec = (-y_cmc) if is_left else y_cmc
        else:
            raise ValueError("Supply (approach_dir, jaw_dir) or (finger_dir, palm_dir)")

        mat_tool = (mat_cmc @ _T_LINK6_FROM_CMC.T) if tool_frame == "link6" else mat_cmc
        q = Rotation.from_matrix(mat_tool).as_quat(scalar_first=True)
        jaw_w = mat_cmc @ u_jaw_local
        app_w = mat_cmc @ u_app_local
        data = {
            "quat_wxyz": [round(float(v), 6) for v in q],
            "tool_frame": tool_frame or "hand",
            "hand_side": "left" if is_left else "right",
            "approach_dir_world": [round(float(v), 4) for v in app_w],
            "jaw_dir_world": [round(float(v), 4) for v in jaw_w],
            "palm_normal_world": [round(float(v), 4) for v in x_cmc],
            "finger_dir_world": [round(float(v), 4) for v in z_cmc],
            "thumb_dir_world": [round(float(v), 4) for v in thumb_vec],
            **({"jaw_sign_flipped": True} if jaw_flipped else {}),
        }
        notes = []
        if float(thumb_vec[2]) < -0.5:
            notes.append(
                "Warning: thumb points downward (thumb_dir_world[2] < -0.5), which may invert the "
                "wrist; adjust palm_dir/finger_dir or jaw_dir if you want a thumb-up upright pose."
            )
        if use_fr3_pad and float(thumb_vec[0]) < -0.7:
            notes.append(
                "Warning: thumb points backward toward the robot base (thumb_dir_world[0] < -0.7), "
                "which twists the wrist and can force a large arm reconfiguration; negate jaw_dir "
                "(flipping thumb toward +X) for a natural wrist angle if the grasp is symmetric."
            )
        if notes:
            data["note"] = " ".join(notes)
        return ToolResult(data=data)

    @tool
    def grasp_hand(
        self,
        style: Literal["open", "pregrasp", "pinch_pregrasp", "pinch", "power"] = "pinch",
        *,
        closure: float | None = None,
        aperture_m: float | None = None,
        max_contact_force_n: float | None = None,
        steps: int = 15,
        arm_id: str | None = None,
    ) -> ToolResult:
        """Execute a URDF rubber-pulp-calibrated dexterous-hand synergy with 200 Hz tactile stopping.

        All closing/pre-shape synergies share a stationary pinch center and a constant 45-deg jaw
        axis (matching hand_quat(approach_dir=..., jaw_dir=..., arm_id=...)), closing thumb pulp and
        opposing finger pulps straight together without scissoring or sideways drift. Control opening
        continuously via aperture_m (metres between rubber pads) OR closure in [0.0..1.0]:
        - open: all fingers flat/straight (~11.5 cm span), no force stop.
        - pregrasp: 5-finger opposed pre-shape (0.5..10.8 cm, default 10.8 cm), no force stop.
        - pinch_pregrasp: 3-finger tripod pre-shape with ring/pinky tucked (0.2..9.2 cm, default 5.8 cm), no force stop.
        - pinch: 3-finger tripod opposing closure down to 0.16 cm (ring/pinky tucked); defaults to
          closure=0.92, max_contact_force_n=6.5 N.
        - power: 5-finger opposing wrap closure down to 0.5 cm; defaults to closure=0.90,
          max_contact_force_n=10.0 N.
        """
        _budget(steps)
        metadata = self._arm_metadata(arm_id)
        names = metadata.get("hand_joint_names", ())
        if not names:
            raise ValueError("grasp_hand requires a dexterous hand arm")
        limits = metadata.get("hand_joint_limits_rad") or metadata.get("hand_joint_limits")
        _, _, use_fr3_pad = self._resolve_hand_frame(arm_id)
        pinch_knots = _FR3_SHARPA_PINCH_KNOTS if use_fr3_pad else _SHARPA_PINCH_KNOTS
        power_knots = _FR3_SHARPA_POWER_KNOTS if use_fr3_pad else _SHARPA_POWER_KNOTS
        if closure is not None and aperture_m is not None:
            raise ValueError("Pass either closure OR aperture_m, not both")
        if aperture_m is not None:
            if (
                not isinstance(aperture_m, (int, float))
                or not math.isfinite(aperture_m)
                or aperture_m < 0
            ):
                raise ValueError("aperture_m must be a non-negative finite float in metres")
            knots = pinch_knots if style in ("pinch_pregrasp", "pinch") else power_knots
            eff_closure = _aperture_to_closure(knots, float(aperture_m))
        elif closure is not None:
            eff_closure = float(closure)
        else:
            default_closures = (
                {
                    "open": 0.0,
                    "pregrasp": 0.0,
                    "pinch_pregrasp": 0.32,
                    "pinch": 0.98,
                    "power": 0.98,
                }
                if use_fr3_pad
                else {
                    "open": 0.0,
                    "pregrasp": 0.0,
                    "pinch_pregrasp": 0.35,
                    "pinch": 0.92,
                    "power": 0.90,
                }
            )
            eff_closure = default_closures[style]
        positions_rad = _sharpa_synergy_positions(
            names,
            style,
            eff_closure,
            limits=limits,
            use_fr3_pad_knots=use_fr3_pad,
        )
        effective_force = self._hand_contact_force(
            max_contact_force_n, default=_GRASP_DEFAULT_FORCE_N[style]
        )
        action = {
            "robot_id": metadata["robot_id"],
            "kind": "hand_abs",
            "joint_names": list(names),
            "values": positions_rad,
            "duration_s": steps * self._period(),
        }
        if effective_force is not None:
            action["max_contact_force_n"] = effective_force
        payload = {"actions": [action]}
        named = bool(self.env.metadata.get("arms"))
        self.check_cancelled()
        feedback = self.env.control("execute", {"arms": {arm_id: payload}} if named else payload)
        state = feedback["robots"][arm_id]["state"] if named else feedback["robot_state"]
        tactile = state.get("tactile")
        return ToolResult(
            data={
                "arm_id": arm_id,
                "style": style,
                "closure": round(float(eff_closure), 4),
                "max_contact_force_n": effective_force,
                "stopped_fingers": list((tactile or {}).get("stopped_fingers", [])),
                "hand_joint_positions_rad": state["hand_joint_pos"],
                "sim_time_s": feedback["sim_time_s"],
                "environment_status": feedback["status"],
                **({"tactile": tactile} if tactile is not None else {}),
            }
        )

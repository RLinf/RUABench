"""Shared layout for RPent vector bounds and conversion to native RUABench chunks."""

from dataclasses import dataclass

from ruabench.core.types import Pose

try:
    from rpent.robots.components.action_spec import validate_action
except ModuleNotFoundError as exc:
    if exc.name != "rpent.robots.components":
        raise
    from rpent.components.env.action_spec import validate_action

_KINDS = ("joint_abs", "joint_delta", "ee_abs", "ee_delta", "hand_abs", "hand_delta")
_UNBOUNDED = (None, None)


@dataclass(frozen=True)
class _Arm:
    name: str
    robot_id: str | None
    joints: tuple
    hand: tuple
    width: bool
    columns: tuple
    bounds: tuple

    def decode(self, kind, row, period):
        if not self.robot_id:
            raise ValueError("missing robot_id in environment metadata")
        # A joint command can carry absolute hand targets, including for joint_delta.
        size = len(self.columns) - len(self.hand) - int(self.width)
        action = dict(
            robot_id=self.robot_id,
            kind=kind,
            duration_s=period,
            joint_names=list(self.joints),
            values=row[:size],
        )
        if self.width:
            action["gripper_width_m"] = row[-1]
        if self.hand:
            action.update(hand_joint_names=list(self.hand), hand_positions_rad=row[size:])
        if kind == "ee_abs":
            Pose(row[:3], row[3:7])  # Check the whole chunk before per-frame dispatch.
        return action


def _layout(metadata, kind):
    spec = metadata["action_spec"]
    # Model contracts put left before right, even for right-first robot YAMLs.
    arms = metadata.get("arms") or {"": spec}
    blocks = []
    for name, arm in sorted(arms.items()):
        robot_id = arm.get("robot_id", name or metadata.get("robot_id"))
        label = name or robot_id or "robot"
        fingers = tuple(arm.get("hand_joint_names", ()))
        dex = not arm.get("supports_gripper_width", not fingers)
        if dex and not fingers:
            raise ValueError(f"{label}: missing dexterous hand joint names")
        if kind.startswith("hand") and not dex:
            continue
        limits = arm.get("hand_joint_limits_rad", arm.get("hand_joint_limits", ()))
        if dex and (limits is None or len(limits) != len(fingers)):
            raise ValueError(f"{label}: missing or inconsistent hand joint limits")
        hand = ()
        width = not dex
        if kind.startswith("ee"):
            joints = ()
            if kind == "ee_abs":
                columns = ("x", "y", "z", "qw", "qx", "qy", "qz")
                bounds = [_UNBOUNDED] * 3 + [(-1.0, 1.0)] * 4
            else:
                columns = ("x", "y", "z", "rx", "ry", "rz")
                bounds = [_UNBOUNDED] * 6
        else:
            hand_only = kind.startswith("hand")
            joints = fingers if hand_only else tuple(arm.get("joint_names", ()))
            columns = joints
            bounds = limits if hand_only else arm.get("joint_limits_rad")
            if not joints or bounds is None or len(bounds) != len(joints):
                raise ValueError(f"{label}: missing or inconsistent joint limits")
            bounds = list(bounds)
            if kind.endswith("delta"):
                bounds = [_UNBOUNDED] * len(joints)
            if dex and not hand_only:
                hand = fingers
                columns += hand
                bounds.extend(limits)
        if width:
            columns += ("gripper_width_m",)
            width_range = (
                (0.0, arm.get("gripper_max_width_m")) if name else arm.get("gripper_width_m")
            )
            if not width_range or width_range[1] is None:
                raise ValueError(f"{label}: missing gripper width limits")
            bounds.append(width_range)
        blocks.append(_Arm(name, robot_id, joints, hand, width, columns, tuple(bounds)))
    return blocks


def _spec(kind, blocks):
    coordinates = [f"{b.name}.{c}" if b.name else c for b in blocks for c in b.columns]
    bounds = [pair for b in blocks for pair in b.bounds]
    return dict(
        low=[lo for lo, _ in bounds],
        high=[hi for _, hi in bounds],
        coordinates=coordinates,
        description=f"{kind} in robot-base coordinates (meters and radians), "
        + ", ".join(coordinates),
    )


def _kinds(metadata):
    allowed = metadata["action_spec"].get("kinds", _KINDS)
    return [kind for kind in _KINDS if kind in allowed]


def action_specs(metadata):
    return {
        kind: _spec(kind, blocks)
        for kind in _kinds(metadata)
        if (blocks := _layout(metadata, kind))
    }


def native_batches(metadata, kind, rows, per_frame):
    """Validate every row, then group synchronized targets into one or more RPC payloads."""
    if kind not in _kinds(metadata) or not (blocks := _layout(metadata, kind)):
        raise ValueError("unknown action type")
    spec = _spec(kind, blocks)
    period = 1 / metadata["control_hz"]
    chunks = {b.name: [] for b in blocks}
    for row in rows:
        vector = validate_action(row, spec).tolist()
        start = 0
        for block in blocks:
            stop = start + len(block.columns)
            chunks[block.name].append(block.decode(kind, vector[start:stop], period))
            start = stop
    stride = 1 if per_frame else len(rows)
    for start in range(0, len(rows), stride):
        arms = {}
        for name, actions in chunks.items():
            body = {"actions": actions[start : start + stride]}
            if kind.endswith("delta"):
                body["delta_reference"] = "chunk_start"
            arms[name] = body
        yield {"arms": arms} if metadata.get("arms") else arms[""]

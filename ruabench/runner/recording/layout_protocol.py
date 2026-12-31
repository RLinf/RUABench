"""Apply the published Sharpa observation and FR3 robot choices to a portable layout."""

import hashlib
from pathlib import Path

import numpy as np

from ruabench.env.robot.profile import ROBOT_CONFIGS, load_robot_profile
from ruabench.runner.recording.eval_layout import LayoutMismatch, robot_embodiment

SCHEMA = "layout-protocol.v1"
_ROBOT_FIELDS = ("robot", "position_target", "effort_target", "gripper_force")


def configure_layout_protocol(env, args, layout, source, *, task_config=None):
    """Apply owned config fields only. Keep the source layout bytes and identity intact."""
    protocol = {
        "schema": SCHEMA,
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "overlay": None,
    }
    if "robot_config" in args:
        fr3_config = ROBOT_CONFIGS["fr3_sharpa"]
        arms_map = env.robot.get("arms") or {}
        only_arm = next(iter(arms_map.values())) if len(arms_map) == 1 else None
        source_arms = [e for e in layout.get("entities", ()) if e["role"] == "robot"]
        if (
            Path(args["robot_config"]).resolve() != fr3_config.resolve()
            or layout.get("embodiment") != "panda_gripper"
            or only_arm is None
            or only_arm.get("name") != "fr3_sharpa"
            or (source_arms and [e["asset_id"] for e in source_arms] != ["isaac/panda"])
            or not only_arm.get("usd_path")
            or layout["physics"].get("extra_robots")
            or len(layout["physics"]["robot"]["position"][0]) != 9
        ):
            raise ValueError(
                "frozen --robot-config requires a single 9-joint Panda layout "
                f"and the shipped robots/{fr3_config.name}"
            )
        if task_config is not None and "entities" in task_config:
            arms = [entity for entity in task_config["entities"] if entity["role"] == "robot"]
            if len(arms) != 1 or arms[0].get("asset_id") != "isaac/fr3_sharpa":
                raise ValueError("FR3 substitution requires the target robot in the task inventory")
        camera_path = Path(only_arm["wrist_camera"])
        protocol.update(
            overlay="fr3_sharpa",
            robot_config_sha256=hashlib.sha256(fr3_config.read_bytes()).hexdigest(),
            camera_config_sha256=hashlib.sha256(camera_path.read_bytes()).hexdigest(),
        )
    arm_names = [arm.get("name", "") for arm in (env.robot.get("arms") or {}).values()]
    if not arm_names or not all("sharpa" in name for name in arm_names):
        raise ValueError("frozen tactile feedback requires a Sharpa robot profile")
    profile = (
        "fr3_sharpa" if len(arm_names) == 1 and arm_names[0] == "fr3_sharpa" else "arx5_sharpa"
    )
    tactile = args.get("tactile_feedback", env.simulation.get("tactile_feedback", False))
    if not isinstance(tactile, (bool, np.bool_)):
        raise ValueError("tactile feedback must be boolean")
    env.simulation.tactile_feedback = bool(tactile)
    if "tactile_feedback" in args:
        env.simulation.fingertip_feedback = bool(tactile)
    protocol.update(robot_profile=profile, tactile_feedback=bool(tactile))
    return protocol


def robot_initial(physics):
    """Validate and retain the actual single FR3's post-settle articulation and targets."""
    if physics.get("extra_robots"):
        raise ValueError("the FR3 layout protocol requires exactly one arm")
    state = {name: physics[name] for name in _ROBOT_FIELDS}
    profile = load_robot_profile("fr3_sharpa")
    dof = len(profile.arm_joint_names) + len(profile.hand_joint_names)
    robot = state["robot"]
    fields = [
        (robot["root"], (1, 13)),
        (robot["position"], (1, dof)),
        (robot["velocity"], (1, dof)),
        (state["position_target"], (1, dof)),
        (state["effort_target"], (1, dof)),
        (state["gripper_force"], ()),
    ]
    for values, shape in fields:
        array = np.asarray(values)
        if array.dtype.kind not in "fiu" or array.shape != shape or not np.isfinite(array).all():
            raise ValueError("invalid recorded FR3 articulation or control targets")
    if not np.isclose(np.linalg.norm(robot["root"][0][3:7]), 1, rtol=0, atol=1e-4):
        raise ValueError("invalid FR3 root quaternion")
    return state


def settled_layout(layout, protocol, record, world):
    """On first use bind the replacement robot; on replay compare it just like a native layout."""
    if protocol["overlay"] is None:
        actual_arms = {
            arm_id: {
                "name": arm.profile.name,
                "end_effector_type": getattr(arm.profile, "end_effector_type", None),
                "gripper_max_width_m": (
                    arm.profile.gripper_max_width_m
                    if getattr(arm.profile, "supports_gripper_width", True)
                    else None
                ),
            }
            for arm_id, arm in world.robots.items()
        }
        try:
            profiles_match = robot_embodiment({"arms": actual_arms}) == layout["embodiment"]
        except ValueError:
            profiles_match = False
    else:
        profiles_match = world.robot.profile.name == protocol["overlay"]
    if not profiles_match:
        raise LayoutMismatch(
            ["layout protocol differs from instantiated robot"], layout_id=layout["layout_id"]
        )
    if protocol["overlay"] is None:
        return layout, protocol
    actual = robot_initial(record["physics"])
    state = protocol.get("robot_initial", actual)
    return {**layout, "physics": {**layout["physics"], **state}}, {
        **protocol,
        "robot_initial": state,
    }

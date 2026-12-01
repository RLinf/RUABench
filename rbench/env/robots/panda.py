"""The existing Panda embodiment, with unchanged Isaac Lab defaults."""

from pathlib import Path

from rbench.env.robots import RobotProfile

ARM_JOINTS = tuple(f"panda_joint{i}" for i in range(1, 8))
HAND_JOINTS = ("panda_finger_joint1", "panda_finger_joint2")
CONTACT_LINKS = ("panda_leftfinger", "panda_rightfinger")


def build_articulation_cfg(usd_path):
    from isaaclab_assets.robots.franka import FRANKA_PANDA_HIGH_PD_CFG

    cfg = FRANKA_PANDA_HIGH_PD_CFG.copy()
    cfg.spawn.usd_path = str(Path(usd_path).resolve())
    return cfg


PROFILE = RobotProfile(
    name="panda",
    asset_id="isaac/panda",
    tool_frame="panda_hand",
    arm_joint_names=ARM_JOINTS,
    hand_joint_names=HAND_JOINTS,
    contact_links=CONTACT_LINKS,
    contact_link_groups={"panda_leftfinger": "left", "panda_rightfinger": "right"},
    body_paths={name: name for name in (*CONTACT_LINKS, "panda_hand", "panda_link7")},
    open_hand_positions=(0.04, 0.04),
    initial_joint_positions={},
    planner_model="franka.yml",
    gripper_max_width_m=0.08,
    hand_joint_units="m",
    articulation_factory=build_articulation_cfg,
    supports_task_expert=True,
)

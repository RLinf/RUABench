"""Robot-specific declarations; physics scheduling remains owned by IsaacWorld."""

from dataclasses import dataclass, field
from typing import Callable


@dataclass(frozen=True)
class RobotProfile:
    name: str
    asset_id: str
    tool_frame: str
    arm_joint_names: tuple[str, ...]
    hand_joint_names: tuple[str, ...]
    contact_links: tuple[str, ...]
    contact_link_groups: dict[str, str]
    body_paths: dict[str, str]
    open_hand_positions: tuple[float, ...]
    initial_joint_positions: dict[str, float]
    planner_model: str | None
    gripper_max_width_m: float | None
    hand_joint_units: str
    articulation_factory: Callable = field(repr=False, compare=False)
    supports_task_expert: bool = False

    @property
    def supports_gripper_width(self):
        return self.gripper_max_width_m is not None

    def build_articulation_cfg(self, usd_path):
        """Import the SDK only when constructing a live simulator articulation."""
        return self.articulation_factory(usd_path)


def get_robot_profile(name="panda"):
    if name == "panda":
        from rbench.env.robots.panda import PROFILE
    elif name == "fr3_sharpa":
        from rbench.env.robots.fr3_sharpa import PROFILE
    else:
        raise ValueError(f"unsupported robot profile: {name}")
    return PROFILE

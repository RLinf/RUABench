"""Unified plug-and-play robot loading and simulation control."""

from ruabench.env.robot.controllers import action_spec as action_spec
from ruabench.env.robot.controllers import apply_action as apply_action
from ruabench.env.robot.controllers import build_action_controllers as build_action_controllers
from ruabench.env.robot.isaac_control import IsaacControlAdapter as IsaacControlAdapter
from ruabench.env.robot.manager import (
    TACTILE_CONTACT_THRESHOLD_N as TACTILE_CONTACT_THRESHOLD_N,
)
from ruabench.env.robot.manager import RobotManager as RobotManager
from ruabench.env.robot.manager import create_robot as create_robot
from ruabench.env.robot.manager import entity_config as entity_config
from ruabench.env.robot.profile import (
    MODELS_DIR as MODELS_DIR,
)
from ruabench.env.robot.profile import (
    RobotProfile as RobotProfile,
)
from ruabench.env.robot.profile import (
    build_articulation_cfg as build_articulation_cfg,
)
from ruabench.env.robot.profile import (
    load_model_spec as load_model_spec,
)
from ruabench.env.robot.profile import (
    load_robot_profile as load_robot_profile,
)
from ruabench.env.robot.profile import (
    profile_from_spec as profile_from_spec,
)
from ruabench.env.robot.profile import (
    resolve_robot_config as resolve_robot_config,
)

__all__ = [
    "IsaacControlAdapter",
    "MODELS_DIR",
    "RobotManager",
    "RobotProfile",
    "TACTILE_CONTACT_THRESHOLD_N",
    "action_spec",
    "apply_action",
    "build_action_controllers",
    "build_articulation_cfg",
    "create_robot",
    "entity_config",
    "load_model_spec",
    "load_robot_profile",
    "profile_from_spec",
    "resolve_robot_config",
]

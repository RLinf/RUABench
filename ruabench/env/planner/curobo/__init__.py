"""Public entry point for the cuRobo motion planner subpackage."""

from time import monotonic as monotonic

from ruabench.env.planner.curobo.backend import CuroboBackend as CuroboBackend
from ruabench.env.planner.curobo.geometry import (
    ColliderGeometry as ColliderGeometry,
)
from ruabench.env.planner.curobo.geometry import (
    PlanningGeometryCache as PlanningGeometryCache,
)
from ruabench.env.planner.curobo.geometry import (
    box_spheres as box_spheres,
)
from ruabench.env.planner.curobo.geometry import (
    carried_robot_clearance as carried_robot_clearance,
)
from ruabench.env.planner.curobo.geometry import (
    convex_mesh_spheres as convex_mesh_spheres,
)
from ruabench.env.planner.curobo.geometry import (
    cube_spheres as cube_spheres,
)
from ruabench.env.planner.curobo.geometry import (
    linear_speed_timing as linear_speed_timing,
)
from ruabench.env.planner.curobo.geometry import (
    simplified_convex_spheres as simplified_convex_spheres,
)
from ruabench.env.planner.curobo.geometry import (
    swept_mesh as swept_mesh,
)
from ruabench.env.planner.curobo.ipc import (
    ProcessIK as ProcessIK,
)
from ruabench.env.planner.curobo.ipc import (
    ProcessPlanner as ProcessPlanner,
)
from ruabench.env.planner.curobo.ipc import (
    SharedIKHandle as SharedIKHandle,
)
from ruabench.env.planner.curobo.ipc import (
    SharedIKWorker as SharedIKWorker,
)
from ruabench.env.planner.curobo.ipc import (
    worker_main as worker_main,
)
from ruabench.env.planner.curobo.model import (
    FIXED_POINT_TOOL_FRAME as FIXED_POINT_TOOL_FRAME,
)
from ruabench.env.planner.curobo.model import (
    IKBackend as IKBackend,
)
from ruabench.env.planner.curobo.model import (
    apply_collision_padding as apply_collision_padding,
)
from ruabench.env.planner.curobo.model import (
    load_robot_model as load_robot_model,
)
from ruabench.env.planner.curobo.model import (
    model_identity as model_identity,
)
from ruabench.env.planner.curobo.model import (
    planner_model_config as planner_model_config,
)
from ruabench.env.planner.curobo.model import (
    resolve_custom_model_assets as resolve_custom_model_assets,
)
from ruabench.env.planner.curobo.model import (
    validate_collision_padding as validate_collision_padding,
)
from ruabench.env.planner.curobo.model import (
    validate_motion_config as validate_motion_config,
)
from ruabench.env.planner.curobo.model import (
    validated_locked_joints as validated_locked_joints,
)
from ruabench.env.planner.curobo.model import (
    with_fixed_point_tool as with_fixed_point_tool,
)
from ruabench.env.planner.curobo.scene import (
    PlanningScene as PlanningScene,
)
from ruabench.env.planner.curobo.scene import (
    measured_carried_entities as measured_carried_entities,
)


def _reply_clock():
    return monotonic()


# Resolve the facade clock dynamically so tests can monkeypatch curobo.monotonic.
ProcessPlanner._reply_clock = staticmethod(_reply_clock)

from collections.abc import Callable
from dataclasses import dataclass
from math import atan2, cos, isfinite, sin, sqrt

from rbench.motion.types import GripperGoal, MotionFeedback, Pose, validate_cartesian_constraints


def multiply(a, b):
    w, x, y, z = a
    v, i, j, k = b
    return (
        w * v - x * i - y * j - z * k,
        w * i + x * v + y * k - z * j,
        w * j - x * k + y * v + z * i,
        w * k + x * j - y * i + z * v,
    )


@dataclass(frozen=True)
class CartesianTarget:
    pose: Pose
    grip: float
    contacts: tuple = ()
    held: str | None = None
    complete_when: Callable[[dict], bool] | None = None
    gripper_width_m: float | None = None
    linear_axis: str | None = None
    arrival_time_s: float | None = None
    orientation_path_tolerance_rad: float | None = None
    time_scale: float = 1.0
    position_tolerance_m: float = 0.003
    orientation_tolerance_rad: float = 0.03
    move_while_opening: bool = False
    settle_error_rad: float | None = None
    arrival_position_tolerance_m: float | None = None
    arrival_orientation_tolerance_rad: float | None = None
    local_joint_motion_limit_rad: float | None = None
    local_cartesian_path_tolerance_m: float | None = None
    linear_speed_m_s: float | None = None
    require_motion: bool = False
    path_position_cost_scale: float = 0.0
    fixed_point_path: dict | None = None

    def __post_init__(self):
        validate_cartesian_constraints(
            self.arrival_position_tolerance_m,
            self.arrival_orientation_tolerance_rad,
            self.local_joint_motion_limit_rad,
            self.local_cartesian_path_tolerance_m,
        )
        if type(self.require_motion) is not bool:
            raise ValueError("require_motion must be boolean")
        if self.arrival_time_s is not None and (
            type(self.arrival_time_s) not in (int, float)
            or not isfinite(self.arrival_time_s)
            or self.arrival_time_s < 0
        ):
            raise ValueError("arrival time must be finite and nonnegative")
        for value in (self.position_tolerance_m, self.orientation_tolerance_rad):
            if type(value) not in (int, float) or not isfinite(value) or value <= 0:
                raise ValueError("Cartesian decision tolerances must be positive and finite")
        if self.gripper_width_m is not None:
            GripperGoal("gripper", self.gripper_width_m)


def cartesian_target(
    state,
    target,
    rotation,
    grip,
    *,
    reference=None,
    contacts=(),
    held=None,
    complete_when=None,
    gripper_width_m=None,
    linear_axis=None,
    arrival_time_s=None,
    orientation_path_tolerance_rad=None,
    time_scale=1.0,
    feedback=MotionFeedback(),
    position_tolerance_m=0.003,
    orientation_tolerance_rad=0.03,
    move_while_opening=False,
    settle_error_rad=None,
    arrival_position_tolerance_m=None,
    arrival_orientation_tolerance_rad=None,
    local_joint_motion_limit_rad=None,
    local_cartesian_path_tolerance_m=None,
):
    """Convert a measured finger target into an absolute hand-frame target."""
    finger = state["robot"]["finger_mid_position"]
    reference = finger if reference is None else reference
    current = state["robot"]["hand_quaternion"]
    error = rotation
    if len(error) != 4:
        raise ValueError("rotation correction must be a wxyz quaternion")
    orientation = multiply(error, current)
    local = (
        Pose((0, 0, 0), tuple(current))
        .inverse()
        .apply(tuple((state["robot"]["hand_position"][i] - reference[i] for i in range(3))))
    )
    offset = Pose((0, 0, 0), orientation).apply(local)
    return CartesianTarget(
        Pose(tuple((target[i] + offset[i] for i in range(3))), orientation),
        grip,
        tuple(contacts),
        held,
        complete_when,
        gripper_width_m,
        linear_axis,
        arrival_time_s,
        orientation_path_tolerance_rad,
        time_scale,
        position_tolerance_m,
        orientation_tolerance_rad,
        move_while_opening,
        settle_error_rad,
        arrival_position_tolerance_m,
        arrival_orientation_tolerance_rad,
        local_joint_motion_limit_rad,
        local_cartesian_path_tolerance_m,
    )


def hold_gripper(state, grip, *, feedback=MotionFeedback()):
    """Keep the measured arm pose while opening or closing the gripper."""
    robot = state["robot"]
    return CartesianTarget(
        Pose(tuple(robot["hand_position"]), tuple(robot["hand_quaternion"])), grip
    )


class HeldObjectMotion:
    def __init__(self, limit=0.35, yaw=0, orientation_wxyz=None):
        self.limit, self.yaw = limit, yaw
        self.orientation = (
            Pose((0, 0, 0), tuple(orientation_wxyz)).orientation_wxyz
            if orientation_wxyz is not None
            else None
        )

    def rotation(self, item):
        if self.orientation is not None:
            return _orientation_action(item["orientation_wxyz"], self.orientation)
        return _object_orientation_action(item["rotation"], self.yaw)

    def move_gripper(
        self,
        state,
        target,
        grip=1,
        rotation=(1, 0, 0, 0),
        *,
        contacts=(),
        feedback=MotionFeedback(),
    ):
        return cartesian_target(state, target, rotation, grip, contacts=contacts)

    def move_lowest_feature(
        self,
        state,
        item_id,
        local_points,
        target_xy,
        finger_height,
        rotation,
        *,
        contacts=(),
        feedback=MotionFeedback(),
    ):
        from rbench.env.scene.objects import RigidPoint

        finger = state["robot"]["finger_mid_position"]
        points = [RigidPoint(point).position(state["entities"][item_id]) for point in local_points]
        offsets = [tuple((point[i] - finger[i] for i in range(3))) for point in points]
        command = cartesian_target(state, finger, rotation, -1)
        current = Pose((0, 0, 0), tuple(state["robot"]["hand_quaternion"]))
        desired = Pose((0, 0, 0), command.pose.orientation_wxyz)
        delta = desired.compose(current.inverse())
        offsets = [delta.apply(offset) for offset in offsets]
        lowest = min(offsets, key=lambda offset: offset[2])
        target = (*[target_xy[i] - lowest[i] for i in range(2)], finger_height)
        return cartesian_target(state, target, rotation, -1, held=item_id, contacts=contacts)

    def move_object(
        self,
        state,
        item_id,
        center,
        grip=-1,
        *,
        contacts=(),
        feedback=MotionFeedback(),
        linear_axis=None,
    ):

        item = state["entities"][item_id]
        finger = state["robot"]["finger_mid_position"]
        rotation, _ = self.rotation(item)
        offset = [finger[i] - item["position"][i] for i in range(3)]
        offset = Pose((0, 0, 0), rotation).apply(offset)
        target = [center[i] + offset[i] for i in range(3)]
        return cartesian_target(
            state,
            target,
            rotation,
            grip,
            held=item_id if grip < 0 else None,
            contacts=contacts,
            linear_axis=linear_axis,
        )


def _distance(a, b) -> float:
    return sqrt(sum((a[index] - b[index]) ** 2 for index in range(3)))


def _orientation_action(current, target=(0, 1, 0, 0)) -> tuple[list[float], float]:
    w, x, y, z = current
    tw, tx, ty, tz = target
    error = (
        tw * w + tx * x + ty * y + tz * z,
        -tw * x + tx * w - ty * z + tz * y,
        -tw * y + tx * z + ty * w - tz * x,
        -tw * z - tx * y + ty * x + tz * w,
    )
    if error[0] < 0:
        error = tuple(-value for value in error)
    length = sqrt(sum(value * value for value in error[1:]))
    if length < 1e-8:
        return (1, 0, 0, 0), 0.0
    angle = 2 * atan2(length, error[0])
    return error, angle


def _gripper_orientation(current, yaw):
    """Return the complete desired gripper orientation and measured angular error."""
    return _orientation_action(current, (0, cos(yaw / 2), sin(yaw / 2), 0))


def upright_correction(error, rotation):
    """Keep the established tilt correction while returning one quaternion."""
    length = sqrt(sum(v * v for v in error[1:]))
    angle = 2 * atan2(length, error[0])
    yaw = max(-1.0, min(1.0, angle * error[3] / length / 0.1)) if length > 1e-8 else 0.0
    axis = (*_upright_action(rotation), yaw)
    magnitude = sqrt(sum((v * 0.1) ** 2 for v in axis))
    return (
        (1, 0, 0, 0)
        if magnitude < 1e-8
        else (cos(magnitude / 2), *(v * 0.1 * sin(magnitude / 2) / magnitude for v in axis))
    )


def _object_orientation_action(current, yaw):
    desired = ((cos(yaw), -sin(yaw), 0), (sin(yaw), cos(yaw), 0), (0, 0, 1))
    m = [[sum(desired[i][k] * current[j][k] for k in range(3)) for j in range(3)] for i in range(3)]
    trace = sum(m[i][i] for i in range(3))
    if trace > 0:
        scale = sqrt(1 + trace) * 2
        q = (
            scale / 4,
            (m[2][1] - m[1][2]) / scale,
            (m[0][2] - m[2][0]) / scale,
            (m[1][0] - m[0][1]) / scale,
        )
    else:
        i = max(range(3), key=lambda k: m[k][k])
        j, k = (i + 1) % 3, (i + 2) % 3
        scale = sqrt(max(1e-12, 1 + m[i][i] - m[j][j] - m[k][k])) * 2
        values = [0.0] * 3
        values[i], values[j], values[k] = (
            scale / 4,
            (m[j][i] + m[i][j]) / scale,
            (m[k][i] + m[i][k]) / scale,
        )
        q = ((m[k][j] - m[j][k]) / scale, *values)
    return _orientation_action((1, 0, 0, 0), q)


def target_decision(target, state, previous_width=None):
    """Convert a Cartesian target to a named motion goal at the execution boundary."""
    from rbench.experts.base import Decision
    from rbench.motion.types import EEGoal

    robot = state["robot"]
    maximum = robot["gripper_max_width_m"]
    width = target.gripper_width_m
    if width is None:
        width = maximum if target.grip > 0 else 0.0
        if robot["gripper_mode"] == "incremental_position":
            width = min(
                maximum, max(0.0, robot["finger_gap"] + target.grip * robot["gripper_step_m"])
            )
    if target.grip == 0 and target.gripper_width_m is None:
        width = robot["finger_gap"] if previous_width is None else previous_width
    if width - robot["finger_gap"] > 0.001 and not target.move_while_opening:
        return Decision("submit", gripper_width_m=width)
    distance = _distance(target.pose.position_m, robot["hand_position"])
    _, angle = _orientation_action(robot["hand_quaternion"], target.pose.orientation_wxyz)
    if (
        not target.require_motion
        and distance < target.position_tolerance_m
        and angle < target.orientation_tolerance_rad
    ):
        return Decision("submit", gripper_width_m=width)
    held = target.held
    if held is not None:
        force = state["entities"][held].get("contact_force_n") or {}
        if min(force.get("left_finger_n", 0), force.get("right_finger_n", 0)) <= 0.1:
            held = None
    return Decision(
        "submit",
        EEGoal(
            robot["robot_id"],
            target.pose,
            robot["tool_frame"],
            linear_axis=target.linear_axis,
            linear_speed_m_s=target.linear_speed_m_s,
            orientation_path_tolerance_rad=target.orientation_path_tolerance_rad,
            time_scale=target.time_scale,
            settle_error_rad=target.settle_error_rad,
            arrival_position_tolerance_m=target.arrival_position_tolerance_m,
            arrival_orientation_tolerance_rad=target.arrival_orientation_tolerance_rad,
            local_joint_motion_limit_rad=target.local_joint_motion_limit_rad,
            local_cartesian_path_tolerance_m=target.local_cartesian_path_tolerance_m,
            path_position_cost_scale=target.path_position_cost_scale,
            fixed_point_path=target.fixed_point_path,
        ),
        width,
        target.contacts,
        held,
        arrival_time_s=target.arrival_time_s,
    )


def _upright_action(rotation):
    x, y, z = (rotation[i][2] for i in range(3))
    length = sqrt(x * x + y * y)
    if length < 1e-8:
        return [0.0, 0.0] if z > 0 else [1.0, 0.0]
    scale = atan2(length, z) / length / 0.1
    return [max(-1.0, min(1.0, y * scale)), max(-1.0, min(1.0, -x * scale))]

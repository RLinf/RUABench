"""Full-pose planning for interactive clients, with robot/table geometry only."""

from dataclasses import asdict
from pathlib import Path

from rbench.motion.types import (
    EEGoal,
    JointTrajectory,
    Pose,
    clamp_measured_positions,
    ordered_positions,
)


class InteractivePathPlanner:
    """Reuse the native process planner without constructing a task expert."""

    def __init__(self, run, *, env_id=0):
        settings = run.config.environment.robot
        robot = run.slots[env_id].world.robot
        if settings.motion.device is None or not robot.description().get("planner_model"):
            raise ValueError("path planning is disabled; use --enable-planner to enable it")
        from omegaconf import OmegaConf
        from pxr import Usd, UsdGeom

        from rbench.motion.curobo import ProcessPlanner

        slot = run.slots[env_id]
        self.robot = slot.world.robot
        loader = slot.world.scene.loader
        table_path = loader.data["roles"]["table_slab"]["bodies"]["root"]
        table = slot.world.sim.stage.GetPrimAtPath(table_path)
        bounds = (
            UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
            .ComputeWorldBound(table)
            .ComputeAlignedRange()
        )
        size = tuple(float(v) for v in bounds.GetSize())
        if any(v <= 0 for v in size):
            raise ValueError("interactive planner requires a nonempty table slab")
        center = tuple(float(v) for v in (bounds.GetMin() + bounds.GetMax()) / 2)
        base = Pose(**self.robot.description()["base_pose"])
        pose = Pose(center).relative_to(base)
        self.world = {
            "cuboid": {
                "table": {
                    "dims": size,
                    "pose": [*pose.position_m, *pose.orientation_wxyz],
                }
            }
        }
        output = Path(slot.output) / "interactive-planner"
        output.mkdir()
        config = OmegaConf.to_container(run.config.environment.robot.motion, resolve=True)
        # Match the inspected RoboDojo planner's search budgets, not its robot model.
        config.update(
            ik_seeds=32,
            trajectory_seeds=4,
            max_attempts=5,
            pose_position_tolerance_m=0.001,
            pose_orientation_tolerance_rad=0.02,
        )
        self.worker = run.session.own(
            ProcessPlanner(config, self.robot.description(), output, parallel=True)
        )
        self.worker.start(self.scene(slot.world_state), self.robot.arm_positions())
        if run.resource_meter is not None:
            run.resource_meter.pids.add(self.worker.process.pid)

    def scene(self, state):
        return {
            "world": self.world,
            "obstacle_entities": {"table": "fixture:table_slab"},
            "permissions": [],
            "attachment": None,
            "sim_time_s": state["sim_time_s"],
            "locked_joints": self.robot.planning_locked_positions(state),
        }

    def submit(self, command_id, payload, state):
        pose = Pose(tuple(payload["xyz"]), tuple(payload["quaternion"]))
        goal = EEGoal(self.robot.robot_id, pose, tool_frame=self.robot.tool_frame)
        scene = self.scene(state)
        self.locked_hand = (
            dict(scene["locked_joints"])
            if not getattr(self.robot, "supports_gripper_width", True)
            else None
        )
        self.worker.submit(command_id, goal, self.robot.arm_positions(), scene)
        self.command_id = command_id

    def poll(self):
        reply = self.worker.poll()
        if reply is None:
            return None
        if reply.get("command_id") != self.command_id:
            raise RuntimeError("path planner returned an unexpected command ID")
        if not reply.get("success"):
            return {"status": "Fail", "error": reply.get("error", "path planning failed")}
        if self.locked_hand is not None:
            try:
                measured = clamp_measured_positions(
                    self.robot.hand_positions(), self.robot.hand_joint_limits
                )
            except ValueError as error:
                # Contact can displace a joint while the worker solves. Reject
                # this path instead of letting the polling error end the episode.
                return {
                    "status": "Fail",
                    "error": f"measured hand configuration cannot validate the path: {error}",
                }
            if any(
                abs(value - self.locked_hand[name]) > 0.001
                for name, value in zip(self.robot.hand_joint_names, measured)
            ):
                return {
                    "status": "Fail",
                    "error": "hand configuration changed during planning; request a new path",
                }
        trajectory = JointTrajectory(**reply["trajectory"])
        if trajectory.robot_id != self.robot.robot_id:
            raise ValueError("planner returned another robot's trajectory")
        positions = [
            list(
                ordered_positions(
                    trajectory.joint_names, q, self.robot.joint_names, self.robot.joint_limits
                )
            )
            for q in trajectory.positions_rad
        ]
        if (
            max(abs(a - b) for a, b in zip(positions[0], self.robot.arm_positions()))
            > self.worker.config["max_start_error_rad"]
        ):
            return {"status": "Fail", "error": "robot moved away from planned start"}
        return {
            "status": "Success",
            "position": positions,
            "joint_names": list(self.robot.joint_names),
            "trajectory": asdict(trajectory),
        }

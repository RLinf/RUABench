"""Lossless dual-view expert transitions, independently of labelled review videos."""

import json
import re
from pathlib import Path

import numpy as np


class EpisodeLayout:
    """Name and reserve task/scene episodes without replacing earlier attempts."""

    SCENES = {"laboratory": "laboratory", "home": "living_room", "warehouse": "warehouse"}
    EPISODE = re.compile(r"episode_(\d+)_seed_(\d+)")
    README = """# RBench expert dataset

Episodes are stored as `<task>/<scene>/episode_<index>_seed_<seed>/`.
Scenes are `laboratory`, `living_room` (runtime `home`), and `warehouse`.
Each episode contains `trajectory.hdf5`, `metadata.json`, and
`videos/external.mp4` / `videos/wrist.mp4`. Native run records may also be
retained inside the episode; the uploader selects only the dataset files.
Episode indices start at 1 by default, independently for each task and scene.
Collectors may select a different starting index. Repeated seeds receive new indices. Only complete, valid, successful episodes marked
`training_eligible` are eligible for upload.
"""

    @classmethod
    def scene_name(cls, kind):
        if kind == "living_room":
            return kind
        try:
            return cls.SCENES[kind]
        except (KeyError, TypeError) as error:
            raise ValueError(f"Missing or unsupported recorded scene: {kind!r}") from error

    @classmethod
    def reserve(cls, root, task, scene, seed, *, start_index=1):
        if not isinstance(task, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", task):
            raise ValueError(f"Missing or unsafe task ID: {task!r}")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("Seed must be a nonnegative integer")
        if isinstance(start_index, bool) or not isinstance(start_index, int) or start_index < 0:
            raise ValueError("Episode start index must be a nonnegative integer")
        root = Path(root).resolve()
        parent = root / task / cls.scene_name(scene)
        parent.mkdir(parents=True, exist_ok=True)
        try:
            with (root / "README.md").open("x", encoding="utf-8") as stream:
                stream.write(cls.README)
        except FileExistsError:
            pass
        index = (
            max(
                (
                    int(match[1])
                    for path in parent.iterdir()
                    if (match := cls.EPISODE.fullmatch(path.name))
                ),
                default=start_index - 1,
            )
            + 1
        )
        index = max(index, start_index)
        while True:
            output = parent / f"episode_{index:06d}_seed_{seed:06d}"
            reservation = parent / f".episode_{index:06d}.pending"
            try:
                reservation.mkdir()
            except FileExistsError:
                index += 1
                continue
            # Claim the index independently of the seed, including parallel collectors.
            if any(parent.glob(f"episode_{index:06d}_seed_*")):
                reservation.rmdir()
                index += 1
                continue
            try:
                reservation.rename(output)
            except BaseException:
                reservation.rmdir()
                raise
            return output


class HDF5Recorder:
    """Stream one episode; an unfinished file is never presented as a complete dataset.

    Row i pairs observation(t_i) with the last applied position setpoint before
    t_(i+1). The last observation is stored separately, not given a fabricated action.
    Dense command samples preserve the trajectory between the image-rate knots.
    """

    def __init__(self, directory, config):
        from rbench.env.robots import get_robot_profile

        if not get_robot_profile(
            getattr(config.environment.robot, "profile", "panda")
        ).supports_gripper_width:
            raise ValueError(
                "rbench.expert.hdf5.v1 supports the Panda parallel gripper only; "
                "dexterous hand joints cannot be stored as a finger gap"
            )
        import h5py

        self.path = Path(directory) / "episode.hdf5"
        self.partial = self.path.with_suffix(".hdf5.partial")
        if self.path.exists() or self.partial.exists():
            raise FileExistsError(self.path)
        self.file = h5py.File(self.partial, "x")
        self.file.attrs.update(
            schema="rbench.expert.hdf5.v1",
            complete=False,
            fps=float(config.environment.camera.frequency_hz),
            physics_hz=int(config.environment.simulation.physics_hz),
            joint_control_hz=int(config.environment.robot.joint_control_hz),
            state_semantics="measured arm joint radians + full finger gap meters",
            action_semantics="absolute position setpoint last applied before next_timestamp",
            image_encoding="uint8 RGB; no video labels; no resize",
            resolved_config_json=json.dumps(config.as_dict(), ensure_ascii=False),
        )
        self.pending = None
        self.rows = 0
        self.closed = False
        self.last_time = None
        self.commands = []
        self.save_replay = getattr(config, "save_replay", False)
        self.controller = getattr(config, "replay_controller", "expert")
        self.action_source_stopped_step = None
        self.control_steps = 0
        self.tools = []

    def _append(self, key, value):
        value = np.asarray(value)
        if key not in self.file:
            options = {}
            if value.ndim == 3:
                options = dict(compression="gzip", compression_opts=1, shuffle=True)
            self.file.create_dataset(
                key,
                shape=(0, *value.shape),
                maxshape=(None, *value.shape),
                chunks=(1, *value.shape),
                dtype=value.dtype,
                **options,
            )
        dataset = self.file[key]
        dataset.resize(len(dataset) + 1, axis=0)
        dataset[-1] = value

    @staticmethod
    def _array(value):
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        return np.asarray(value)

    @classmethod
    def target(cls, robot):
        cls.validate_robot(robot)
        target = cls._array(robot.position_target)[0]
        values = np.asarray(
            [*target[list(robot.arm_ids)], target[list(robot.finger_ids)].sum()],
            dtype=np.float32,
        )
        if values.shape != (8,) or not np.isfinite(values).all():
            raise ValueError("HDF5 requires seven arm targets and a finite finger gap")
        return values

    @staticmethod
    def validate_robot(robot):
        """Reject unsupported hands before summing finger coordinates into metres."""
        if (
            getattr(robot, "supports_gripper_width", True) is False
            or len(robot.arm_ids) != 7
            or len(robot.finger_ids) != 2
        ):
            raise ValueError(
                "rbench.expert.hdf5.v1 requires seven arm joints and two parallel-gripper "
                "joints; dexterous hand recording needs a separate schema"
            )

    def command(self, robot, sim_time_s):
        command = (sim_time_s, self.target(robot), robot.gripper_closing_effort_n)
        if self.save_replay:
            velocity = robot.articulation.data.joint_vel_target[
                robot.env_index, list(robot.arm_ids)
            ]
            command += (np.asarray(self._array(velocity), dtype=np.float32).copy(),)
        self.commands.append(command)
        self.control_steps += 1
        if len(self.commands) >= 256:
            self._flush_commands()

    def tool(self, step, entity_id, speed_m_s, duration_s):
        if self.save_replay:
            self.tools.append((step, entity_id, speed_m_s, duration_s))

    def _flush_commands(self):
        if not self.commands:
            return
        fields = [
            ("timestamp", np.float64),
            ("action", np.float32),
            ("gripper_closing_effort_n", np.float32),
        ]
        if self.save_replay:
            fields.append(("arm_velocity_target_rad_s", np.float32))
        for index, (name, dtype) in enumerate(fields):
            values = np.asarray([row[index] for row in self.commands], dtype=dtype)
            key = "control/" + name
            if key not in self.file:
                self.file.create_dataset(
                    key,
                    shape=(0, *values.shape[1:]),
                    maxshape=(None, *values.shape[1:]),
                    chunks=(256, *values.shape[1:]),
                    dtype=dtype,
                )
            data = self.file[key]
            count = len(data)
            data.resize(count + len(values), axis=0)
            data[count:] = values
        self.commands.clear()

    def capture(self, world, state, sim_time_s, main, wrist):
        if self.closed:
            raise RuntimeError("HDF5 writer is closed")
        self.validate_robot(world.robot)
        if self.pending is None:
            settle_steps = getattr(world, "initial_settle_steps", 0)
            self.file.attrs["initial_settle_steps"] = settle_steps
            self.file.attrs["initial_settle_s"] = settle_steps / self.file.attrs["physics_hz"]
        if wrist is None:
            raise ValueError("HDF5 collection requires synchronized agentview and wrist RGB")
        images = {}
        for name, image in (("agentview", main), ("wrist", wrist)):
            pixels = np.asarray(image)
            if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] < 3:
                raise ValueError("HDF5 images must be HxWx3/4 uint8")
            images[f"observations/images/{name}"] = pixels[..., :3].copy()
        robot = world.robot
        measured = state["robot"]
        q = np.asarray(measured["joint_pos"])
        qpos = np.asarray([*q[list(robot.arm_ids)], measured["finger_gap"]], dtype=np.float32)
        if qpos.shape != (8,) or not np.isfinite(qpos).all():
            raise ValueError("invalid HDF5 robot state")
        observation = {**images, "observations/qpos": qpos, "timestamp": np.float64(sim_time_s)}
        self.file.attrs["joint_names_json"] = json.dumps([*robot.joint_names, "finger_gap_m"])
        if self.pending is not None:
            duration = sim_time_s - self.last_time
            if duration <= 0:
                raise ValueError("HDF5 capture timestamps must increase")
            for key, value in self.pending.items():
                self._append(key, value)
            self._append("action", self.target(robot))
            self._append(
                "action_gripper_closing_effort_n", np.float32(robot.gripper_closing_effort_n)
            )
            self._append("next_timestamp", np.float64(sim_time_s))
            self._append("transition_duration", np.float64(duration))
            self._append("done", np.bool_(False))
            self.rows += 1
        self.pending, self.last_time = observation, sim_time_s

    def close(self):
        if self.closed:
            return
        self.closed = True
        try:
            self._flush_commands()
            if self.save_replay and not self.control_steps:
                control = self.file.create_group("control")
                control.create_dataset("timestamp", shape=(0,), dtype=np.float64)
                control.create_dataset("action", shape=(0, 8), dtype=np.float32)
                control.create_dataset("gripper_closing_effort_n", shape=(0,), dtype=np.float32)
                control.create_dataset("arm_velocity_target_rad_s", shape=(0, 7), dtype=np.float32)
            tools = [command for command in self.tools if command[0] < self.control_steps]
            if tools:
                import h5py

                steps, entities, speeds, durations = zip(*tools)
                group = self.file.create_group("control/tools")
                group.create_dataset("step", data=steps, dtype=np.int64)
                group.create_dataset("entity_id", data=entities, dtype=h5py.string_dtype())
                group.create_dataset("speed_m_s", data=speeds, dtype=np.float64)
                group.create_dataset("duration_s", data=durations, dtype=np.float64)
            if self.pending is not None:
                for key, value in self.pending.items():
                    self.file.create_dataset("final_observation/" + key, data=value)
            self.file.flush()
        finally:
            self.file.close()

    def finalize(self, report):
        import h5py

        self.close()
        with h5py.File(self.partial, "r+") as file:
            if self.save_replay:
                file.attrs.update(
                    layout_id=report["layout_id"],
                    task_id=report["task_id"],
                    controller=self.controller,
                )
                if self.action_source_stopped_step is not None:
                    file.attrs["action_source_stopped_step"] = self.action_source_stopped_step
            file.attrs.update(
                complete=True,
                valid=bool(report["valid"]),
                outcome=report["outcome"],
                success=bool(report["valid"] and report["outcome"] == "success"),
                training_eligible=bool(
                    self.controller == "expert"
                    and report["valid"]
                    and report["outcome"] == "success"
                    and self.rows
                ),
                num_transitions=self.rows,
                instruction=report["instruction"],
                seed=int(report["seed"]),
                result_json=json.dumps(report, ensure_ascii=False),
            )
            if self.rows:
                file["done"][-1] = True
        self.partial.rename(self.path)

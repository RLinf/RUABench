from collections import Counter
from dataclasses import replace
from itertools import product
from math import atan2, hypot, pi

import numpy as np

from ruabench.core.config import as_int
from ruabench.core.language import instruction_template
from ruabench.env.scene.objects.window_kinematics import live_kinematics
from ruabench.env.scene.physics.contacts import is_contact_grasped
from ruabench.env.scene.scene_types import BodyWrenchCommand, DeviceCommand, VisualCommand
from ruabench.task.base import BaseTask
from ruabench.task.base import ContinuousTask as ContinuousTask
from ruabench.task.base import TaskResult as TaskResult
from ruabench.task.base import TaskStatus as TaskStatus
from ruabench.task.shared.dwell import duration_reached
from ruabench.task.shared.predicates import max_hand_contact_n
from ruabench.task.shared.predicates import supported as supported
from ruabench.task.shared.scoring import CumulativeSubtaskScore
from ruabench.task.shared.scoring.score_window import ScoreWindow

__all__ = ["OrderedFeedTask", "WordAssemblyTask"]

# Finite, continuously moving supplies and order-independent slot completion.


class OrderedFeedTask(ContinuousTask):
    config_fields = ContinuousTask.config_fields | {
        "feed_speed_m_s",
        "symbols",
        "slots",
        "pickup_y_range_m",
        "lost_is_failure",
    }

    def sample_episode(self, seed):
        super().sample_episode(seed)
        self.symbols = dict(self.config.symbols)
        self.required_symbols = tuple(self.config.get("target_word", self.config.get("slots", {})))
        groups = {}
        for name in self.symbols:
            group = name.split("_")[1] if "_" in name else "documents"
            groups.setdefault(group, []).append(name)
        positions = {}
        for items in groups.values():
            slots = [self.origins[n] for n in items]
            self.rng.shuffle(items)
            positions.update(zip(items, slots))
        self.definitions = tuple(
            replace(e, position=positions[e.entity_id]) if e.entity_id in positions else e
            for e in self.definitions
        )
        self.colors = {
            name: [self.rng.uniform(0.2, 0.8) for _ in range(3)] for name in self.symbols
        }
        self.sampled.update(
            supply_positions={k: list(v) for k, v in positions.items()}, colors=self.colors
        )

    def reset_state(self):
        self.colored = False
        self.completed = set()
        self.process = {"completed": 0}

    def correct(self, state, object_id, slot_id):
        obj = state["entities"][object_id]
        angle = atan2(obj["rotation"][1][0], obj["rotation"][0][0])
        return (
            supported(state, object_id, slot_id, radius=0.035, height=0.05)
            and obj["rotation"][2][2] > 0.98
            and abs(angle) < 0.15
        )

    def progress(self, state):
        return {
            symbol
            for symbol, slot in self.config.slots.items()
            if any(
                self.symbols[name] == symbol and self.correct(state, name, slot)
                for name in self.symbols
            )
        }

    def visual_commands_at_reset(self, state):
        if self.colored:
            return ()
        return tuple(
            VisualCommand(name, "body", color=tuple(rgb)) for name, rgb in self.colors.items()
        )

    def update(self, state, dt):
        self.completed = self.progress(state)
        self.process = {"completed": len(self.completed), "required": len(self.required_symbols)}
        commands = [DeviceCommand("conveyor", self.config.feed_speed_m_s)]
        if not self.colored:
            commands.extend(
                VisualCommand(name, "body", color=tuple(rgb)) for name, rgb in self.colors.items()
            )
            self.colored = True
        if "clip" in state["entities"]:
            clip = state["entities"]["clip"]
            from math import sin

            torque = -0.018 * sin(4 * clip["angle_rad"]) - 0.004 * clip["angular_velocity_rad_s"]
            commands.append(
                BodyWrenchCommand("clip", torque_nm=tuple(torque * v for v in clip["axis"]))
            )
        return tuple(commands)

    def step_substep_forces(self, scene, dt):
        clip = scene.objects.get("clip")
        if clip is None:
            return
        from math import sin

        angle, omega, axis, _ = clip.read_substep_hinge(dt)
        torque = -0.018 * sin(4 * angle) - 0.004 * omega
        clip.apply_wrench((0.0, 0.0, 0.0), tuple(float(torque * v) for v in axis))

    def evaluate(self, state):
        if self.config.lost_is_failure:
            for name in self.symbols:
                if state["entities"][name]["position"][2] < 0.75:
                    return TaskResult(TaskStatus.FAILURE, "document_lost")
        ready = len(self.progress(state)) == len(self.required_symbols)
        if "clip" in state["entities"]:
            clip = state["entities"]["clip"]
            ready = (
                ready
                and abs(clip["angle_rad"]) < 0.12
                and abs(clip["angular_velocity_rad_s"]) < 0.08
                and not clip.get("grasped", False)
            )
        return self.held_success(
            state, ready, "ordered_delivery_complete", {"completed": len(self.progress(state))}
        )


class WordAssemblyTaskBase(OrderedFeedTask):
    task_id = "WORD-ASSEMBLY-01"
    instruction = (
        "Collect uppercase letters from the conveyor and spell the requested word "
        "from left to right on the table as seen by the main camera."
    )
    config_fields = (OrderedFeedTask.config_fields - {"slots"}) | {
        "target_word",
        "distractor_count",
        "letter_yaw_rad",
        "assembly_origin_m",
        "letter_spacing_m",
        "alignment_tolerance_m",
        "gap_range_m",
    }

    def _describe_instruction(self):
        return f"Collect uppercase letters from the conveyor and spell {self.config.target_word} from left to right on the table as seen by the main camera."

    def sample_episode(self, seed):
        super().sample_episode(seed)
        self.instruction = self._describe_instruction()
        target = set(self.config.target_word)
        pool = sorted(set(self.symbols.values()) - target)
        distractor_count = as_int(
            self.config.distractor_count, "distractor_count", non_negative=True
        )
        distractors = self.rng.sample(pool, distractor_count)
        active = target | set(distractors)
        kept = [
            e
            for e in self.definitions
            if not e.entity_id.startswith("token_r0_") or self.symbols[e.entity_id] in active
        ]
        positions = {}
        index = 0
        for group in ("r0", "r1", "r2"):
            items = [e for e in kept if e.entity_id.startswith("token_" + group + "_")]
            self.rng.shuffle(items)
            for e in items:
                positions[e.entity_id] = (e.position[0], 0.16 - 0.11 * index, e.position[2])
                index += 1
        self.definitions = tuple(
            replace(e, position=positions[e.entity_id]) if e.entity_id in positions else e
            for e in kept
        )
        self.symbols = {name: symbol for name, symbol in self.symbols.items() if name in positions}
        self.colors = {name: rgb for name, rgb in self.colors.items() if name in positions}
        self.origins = {e.entity_id: e.position for e in self.definitions}
        self.sampled.update(
            distractors=distractors,
            supply_positions={k: list(v) for k, v in positions.items()},
            colors=self.colors,
        )

    def correct(self, state, object_id, target_id="table_support"):
        obj = state["entities"][object_id]
        forces = obj.get("contact_force_n") or {}
        if not (
            obj.get("support_contact_n", {}).get("table_support", 0) > 0.005
            and abs(
                obj["position"][2]
                - obj["half_size"][2]
                - state["entities"]["table_support"]["floor_z"]
            )
            < 0.002
            and not obj.get("grasped", False)
            and max_hand_contact_n(forces) < 0.08
            and max(abs(v) for v in obj["velocity"]) < 0.025
            and obj["rotation"][2][2] > 0.98
        ):
            return False
        angle = atan2(obj["rotation"][1][0], obj["rotation"][0][0])
        period = pi if self.symbols[object_id] in {"H", "N"} else 2 * pi
        error = (angle - self.config.letter_yaw_rad + period / 2) % period - period / 2
        return abs(error) < 0.15

    def _placed_names(self, state):
        return tuple(name for name in self.symbols if self.correct(state, name))

    def progress(self, state, *, placed_names=None):
        if placed_names is None:
            placed_names = self._placed_names(state)
        available = Counter(self.symbols[name] for name in placed_names)
        collected = []
        for letter in self.config.target_word:
            if available[letter] > 0:
                collected.append(letter)
                available[letter] -= 1
        return tuple(collected)

    def reset_state(self):
        super().reset_state()
        self._substep_terminal_result = None

    def _read_substep_state(self, scene, dt, sim_time_s):
        names = (*self.symbols, "table_support")
        return scene.read_substep_state(names, dt, sim_time_s)

    def _update_dwell(self, ready, sim_time_s):
        if not ready:
            self.since = None
            return False
        if self.since is None or sim_time_s < self.since:
            self.since = sim_time_s
        return duration_reached(sim_time_s - self.since, self.config.required_dwell_s)

    def step_substep_events(self, scene, dt, sim_time_s):
        if getattr(self, "_substep_terminal_result", None) is not None:
            return
        state = self._read_substep_state(scene, dt, sim_time_s)
        placed = self._placed_names(state)
        ready = len(placed) >= len(self.config.target_word) and self.word_ready(
            state, placed_names=placed
        )
        if self._update_dwell(ready, sim_time_s):
            self._substep_terminal_result = TaskResult(
                TaskStatus.SUCCESS,
                "word_assembled_on_table",
                {"completed": len(self.progress(state, placed_names=placed))},
            )

    def word_ready(self, state, *, placed_names=None):
        # Read left to right in the frontal camera. No target slots or fixed success coordinates.
        if placed_names is None:
            placed_names = self._placed_names(state)
        names = sorted(placed_names, key=lambda n: state["entities"][n]["position"][1])
        count = len(self.config.target_word)
        for first in names:
            if self.symbols[first] != self.config.target_word[0]:
                continue
            x, y, _ = state["entities"][first]["position"]
            row = [
                n
                for n in names
                if abs(state["entities"][n]["position"][0] - x) <= self.config.alignment_tolerance_m
                and state["entities"][n]["position"][1] >= y
            ][:count]
            if "".join(self.symbols[n] for n in row) != self.config.target_word:
                continue
            bodies = [state["entities"][n] for n in row]
            xs = [b["position"][0] for b in bodies]
            if max(xs) - min(xs) > self.config.alignment_tolerance_m:
                continue
            gaps = [
                b["position"][1]
                - a["position"][1]
                - sum(abs(a["rotation"][1][k]) * a["half_size"][k] for k in range(3))
                - sum(abs(b["rotation"][1][k]) * b["half_size"][k] for k in range(3))
                for a, b in zip(bodies, bodies[1:])
            ]
            if all(self.config.gap_range_m[0] <= g <= self.config.gap_range_m[1] for g in gaps):
                return True
        return False

    def evaluate(self, state):
        if getattr(self, "_substep_terminal_result", None) is not None:
            return self._substep_terminal_result
        placed = self._placed_names(state)
        return self.held_success(
            state,
            self.word_ready(state, placed_names=placed),
            "word_assembled_on_table",
            {"completed": len(self.progress(state, placed_names=placed))},
        )


class WordAssemblyTask(CumulativeSubtaskScore, WordAssemblyTaskBase):
    instruction = instruction_template("WORD-ASSEMBLY-01")
    _WINDOW_TASK_IDS = frozenset({"WORD-ASSEMBLY-01", "B-WORD-ASSEMBLY-01"})
    _WINDOW_Z_TOL = 0.002
    _WINDOW_VEL_TOL = 0.025
    _WINDOW_HAND_TOL = 0.08
    _WINDOW_R22_MIN = 0.98
    _WINDOW_YAW_TOL = 0.15
    _WINDOW_HALF_TURN_SYMBOLS = frozenset({"H", "N"})

    def reset_state(self):
        super().reset_state()
        self.placed_letter_ids = set()
        self._window_plan = None
        self.reset_scores()

    def _word_tolerances(self):
        gap_range = self.config.gap_range_m
        return self.config.alignment_tolerance_m, gap_range[0], gap_range[1]

    def _resolve_window_plan(self):
        plan = getattr(self, "_window_plan", None)
        if plan is not None and plan[0] == self.symbols:
            return plan[1], plan[2]
        names = tuple(self.symbols)
        half_turn = self._WINDOW_HALF_TURN_SYMBOLS
        periods = np.asarray(
            [pi if self.symbols[name] in half_turn else 2.0 * pi for name in names],
            dtype=np.float64,
        )
        self._window_plan = (dict(self.symbols), names, periods)
        return names, periods

    def _window_contact_ok_native(self, obj, dz, robot_state):
        contact, support = obj.read_substep_contacts(robot_state)
        if is_contact_grasped(contact):
            return False
        if not (max_hand_contact_n(contact or {}) < self._WINDOW_HAND_TOL):
            return False
        sup_vec = support.get("table_support")
        return sup_vec is not None and hypot(*sup_vec) > 0.005

    def _window_contact_ok_state(self, ent, dz):
        if ent.get("grasped", False):
            return False
        forces = ent.get("contact_force_n") or {}
        if not (max_hand_contact_n(forces) < self._WINDOW_HAND_TOL):
            return False
        return (ent.get("support_contact_n") or {}).get("table_support", 0) > 0.005

    def _observe_window_step(self, scene, dt, sim_time_s, names):
        z_tol = self._WINDOW_Z_TOL
        vel_tol = self._WINDOW_VEL_TOL
        objects = getattr(scene, "objects", None)
        loader = getattr(scene, "loader", None)
        offset = getattr(loader, "offset", None) if loader is not None else None
        scene_dict = getattr(scene, "__dict__", None)
        use_native = (
            isinstance(objects, dict)
            and offset is not None
            and len(offset) == 3
            and (scene_dict is None or "read_substep_state" not in scene_dict)
            and "_read_substep_state" not in self.__dict__
            and "table_support" in objects
            and hasattr(objects["table_support"], "get_state")
        )
        if use_native:
            for name in names:
                obj = objects.get(name)
                half = getattr(obj, "_cached_half_size", None) if obj is not None else None
                obj_dict = getattr(obj, "__dict__", None) if obj is not None else None
                if (
                    obj is None
                    or getattr(obj, "body", None) is None
                    or half is None
                    or len(half) != 3
                    or (obj_dict is not None and "read_substep_state" in obj_dict)
                    or not hasattr(obj, "read_substep_kinematics")
                    or not hasattr(obj, "read_substep_contacts")
                ):
                    use_native = False
                    break
        if use_native:
            ox, oy, oz = float(offset[0]), float(offset[1]), float(offset[2])
            robot_state = getattr(scene, "_substep_robot_contacts", None)
            table_obj = objects["table_support"]
            if getattr(table_obj, "body", None) is None:
                table_state = table_obj.get_state()
            elif hasattr(table_obj, "read_substep_state"):
                table_state = table_obj.read_substep_state(dt, robot_state)
            else:
                table_state = None
            if table_state is not None and "floor_z" in table_state:
                floor_z = float(table_state["floor_z"]) - oz
                candidates = []
                for idx, name in enumerate(names):
                    obj = objects[name]
                    half = obj._cached_half_size
                    hz = float(half[2])
                    body = obj.body
                    view = getattr(body, "root_physx_view", None)
                    batched = getattr(body, "_ruabench_batched", False)
                    refresh_pose = getattr(body, "_ruabench_refresh_batched_wrench_pose", False)
                    if (
                        batched
                        and view is not None
                        and (not refresh_pose or getattr(body, "device", None) == "cpu")
                    ):
                        tf, vel = live_kinematics(body, view, obj.body_index)
                        pz = float(tf[2]) - oz
                        dz = abs(pz - hz - floor_z)
                        if not (dz < z_tol):
                            continue
                        if not (
                            abs(float(vel[0])) < vel_tol
                            and abs(float(vel[1])) < vel_tol
                            and abs(float(vel[2])) < vel_tol
                        ):
                            continue
                        if not self._window_contact_ok_native(obj, dz, robot_state):
                            continue
                        candidates.append(
                            (
                                idx,
                                float(tf[0]) - ox,
                                float(tf[1]) - oy,
                                float(tf[6]),
                                float(tf[3]),
                                float(tf[4]),
                                float(tf[5]),
                                float(half[0]),
                                float(half[1]),
                                hz,
                            )
                        )
                    else:
                        pos, quat, _, lin, _ = obj.read_substep_kinematics(dt)
                        pz = pos[2] - oz
                        dz = abs(pz - hz - floor_z)
                        if not (dz < z_tol):
                            continue
                        if not (
                            abs(lin[0]) < vel_tol
                            and abs(lin[1]) < vel_tol
                            and abs(lin[2]) < vel_tol
                        ):
                            continue
                        if not self._window_contact_ok_native(obj, dz, robot_state):
                            continue
                        candidates.append(
                            (
                                idx,
                                pos[0] - ox,
                                pos[1] - oy,
                                quat[0],
                                quat[1],
                                quat[2],
                                quat[3],
                                float(half[0]),
                                float(half[1]),
                                hz,
                            )
                        )
                return (float(sim_time_s), True, tuple(candidates))
        state = self._read_substep_state(scene, dt, sim_time_s)
        entities = state["entities"]
        floor_z = float(entities["table_support"]["floor_z"])
        candidates = []
        for idx, name in enumerate(names):
            ent = entities[name]
            pos = ent["position"]
            half = ent["half_size"]
            dz = abs(pos[2] - half[2] - floor_z)
            if not (dz < z_tol):
                continue
            vel = ent["velocity"]
            if not (abs(vel[0]) < vel_tol and abs(vel[1]) < vel_tol and abs(vel[2]) < vel_tol):
                continue
            if not self._window_contact_ok_state(ent, dz):
                continue
            rot = ent["rotation"]
            candidates.append(
                (
                    idx,
                    float(pos[0]),
                    float(pos[1]),
                    float(rot[0][0]),
                    float(rot[1][0]),
                    float(rot[1][1]),
                    float(rot[1][2]),
                    float(rot[2][2]),
                    float(half[0]),
                    float(half[1]),
                    float(half[2]),
                )
            )
        return (float(sim_time_s), False, tuple(candidates))

    def _word_ready_geom(self, placed_names, geom, word, align_tol, gap_lo, gap_hi):
        pos = geom
        names = sorted(placed_names, key=lambda n: pos[n][1])
        count = len(word)
        symbols = self.symbols
        first_letter = word[0]
        for first in names:
            if symbols[first] != first_letter:
                continue
            x, y, _ = pos[first]
            row = [n for n in names if abs(pos[n][0] - x) <= align_tol and pos[n][1] >= y][:count]
            if "".join(symbols[n] for n in row) != word:
                continue
            xs = [pos[n][0] for n in row]
            if max(xs) - min(xs) > align_tol:
                continue
            gaps = [pos[b][1] - pos[a][1] - pos[a][2] - pos[b][2] for a, b in zip(row, row[1:])]
            if all(gap_lo <= g <= gap_hi for g in gaps):
                return True
        return False

    def _partial_word_pairs_geom(self, placed_names, geom, word, align_tol, gap_lo, gap_hi):
        symbols = self.symbols
        options = [
            (None, *(name for name in placed_names if symbols[name] == letter)) for letter in word
        ]
        best = (False,) * (len(word) - 1)
        for assignment in product(*options):
            selected = [name for name in assignment if name is not None]
            if len(selected) < 2 or len(set(selected)) != len(selected):
                continue
            positions = [geom[name] for name in selected]
            if any(a[1] >= b[1] for a, b in zip(positions, positions[1:])):
                continue
            if max(p[0] for p in positions) - min(p[0] for p in positions) > align_tol:
                continue
            row_x = positions[0][0]
            pairs = []
            for first, second in zip(assignment, assignment[1:]):
                valid = first is not None and second is not None
                if valid:
                    _, ay, aey = geom[first]
                    _, by, bey = geom[second]
                    gap = by - ay - aey - bey
                    valid = gap_lo <= gap <= gap_hi
                    valid = valid and not any(
                        ay < geom[name][1] < by and abs(geom[name][0] - row_x) <= align_tol
                        for name in placed_names
                    )
                pairs.append(bool(valid))
            if sum(pairs) > sum(best):
                best = tuple(pairs)
        return best

    def _reduce_score_window(self, frames, dt, names, periods):
        if getattr(self, "_substep_terminal_result", None) is not None:
            return
        if not hasattr(self, "placed_letter_ids"):
            self.placed_letter_ids = set()
        if not hasattr(self, "_achieved_subtasks"):
            self._achieved_subtasks = set()
        if not any(frame[2] for frame in frames):
            self.since = None
            return

        quat_rows = []
        q_locs = []
        rot_rows = []
        r_locs = []
        for frame_idx, (_, is_quat, candidates) in enumerate(frames):
            if not candidates:
                continue
            if is_quat:
                for row in candidates:
                    q_locs.append((frame_idx, row[0]))
                    quat_rows.append(row[1:])
            else:
                for row in candidates:
                    r_locs.append((frame_idx, row[0]))
                    rot_rows.append(row[1:])

        placed_by_frame = [[] for _ in range(len(frames))]
        letter_yaw = float(self.config.letter_yaw_rad)
        r22_min = self._WINDOW_R22_MIN
        yaw_tol = self._WINDOW_YAW_TOL

        if quat_rows:
            arr = np.asarray(quat_rows, dtype=np.float64)
            idx_arr = np.fromiter((loc[1] for loc in q_locs), dtype=np.intp, count=len(q_locs))
            w = arr[:, 2]
            x = arr[:, 3]
            y = arr[:, 4]
            z = arr[:, 5]
            with np.errstate(divide="ignore", invalid="ignore"):
                scale = 2.0 / (w * w + x * x + y * y + z * z)
                r00 = 1.0 - scale * (y * y + z * z)
                r10 = scale * (x * y + z * w)
                r11 = 1.0 - scale * (x * x + z * z)
                r12 = scale * (y * z - x * w)
                r22 = 1.0 - scale * (x * x + y * y)
                angles = np.arctan2(r10, r00)
                per = periods[idx_arr]
                half_per = per * 0.5
                yaw_err = np.remainder(angles - letter_yaw + half_per, per) - half_per
                valid = (r22 > r22_min) & (np.abs(yaw_err) < yaw_tol)
            if valid.any():
                valid_idx = np.flatnonzero(valid)
                px_v = arr[valid_idx, 0].tolist()
                py_v = arr[valid_idx, 1].tolist()
                ey_v = (
                    np.abs(r10[valid_idx]) * arr[valid_idx, 6]
                    + np.abs(r11[valid_idx]) * arr[valid_idx, 7]
                    + np.abs(r12[valid_idx]) * arr[valid_idx, 8]
                ).tolist()
                for pos_i, vi in enumerate(valid_idx.tolist()):
                    f_idx, tok_idx = q_locs[vi]
                    placed_by_frame[f_idx].append(
                        (names[tok_idx], px_v[pos_i], py_v[pos_i], ey_v[pos_i])
                    )

        if rot_rows:
            arr = np.asarray(rot_rows, dtype=np.float64)
            idx_arr = np.fromiter((loc[1] for loc in r_locs), dtype=np.intp, count=len(r_locs))
            r00 = arr[:, 2]
            r10 = arr[:, 3]
            r11 = arr[:, 4]
            r12 = arr[:, 5]
            r22 = arr[:, 6]
            with np.errstate(invalid="ignore"):
                angles = np.arctan2(r10, r00)
                per = periods[idx_arr]
                half_per = per * 0.5
                yaw_err = np.remainder(angles - letter_yaw + half_per, per) - half_per
                valid = (r22 > r22_min) & (np.abs(yaw_err) < yaw_tol)
            if valid.any():
                valid_idx = np.flatnonzero(valid)
                px_v = arr[valid_idx, 0].tolist()
                py_v = arr[valid_idx, 1].tolist()
                ey_v = (
                    np.abs(r10[valid_idx]) * arr[valid_idx, 7]
                    + np.abs(r11[valid_idx]) * arr[valid_idx, 8]
                    + np.abs(r12[valid_idx]) * arr[valid_idx, 9]
                ).tolist()
                for pos_i, vi in enumerate(valid_idx.tolist()):
                    f_idx, tok_idx = r_locs[vi]
                    placed_by_frame[f_idx].append(
                        (names[tok_idx], px_v[pos_i], py_v[pos_i], ey_v[pos_i])
                    )

        target_word = self.config.target_word
        target_len = len(target_word)
        max_pairs = target_len - 1
        align_tol, gap_lo, gap_hi = self._word_tolerances()
        previous_pairs = {key for key in self._achieved_subtasks if key.startswith("pair_")}

        for frame, placed_entries in zip(frames, placed_by_frame, strict=True):
            if not placed_entries:
                self.since = None
                continue
            sim_time_s = frame[0]
            placed_names = tuple(entry[0] for entry in placed_entries)
            placed_geom = {entry[0]: (entry[1], entry[2], entry[3]) for entry in placed_entries}
            if not self.placed_letter_ids.issuperset(placed_names):
                self.placed_letter_ids.update(placed_names)
                collected = len(self.progress(None, placed_names=tuple(self.placed_letter_ids)))
                self._achieved_subtasks.update(f"letter_{i}" for i in range(collected))
            if len(previous_pairs) < max_pairs and len(placed_names) - 1 > len(previous_pairs):
                pairs = self._partial_word_pairs_geom(
                    placed_names, placed_geom, target_word, align_tol, gap_lo, gap_hi
                )
                achieved_pairs = {f"pair_{i}" for i, passed in enumerate(pairs) if passed}
                if len(achieved_pairs) > len(previous_pairs):
                    self._achieved_subtasks.difference_update(previous_pairs)
                    self._achieved_subtasks.update(achieved_pairs)
                    previous_pairs = achieved_pairs
            ready = len(placed_names) >= target_len and self._word_ready_geom(
                placed_names, placed_geom, target_word, align_tol, gap_lo, gap_hi
            )
            if self._update_dwell(ready, sim_time_s):
                collected = len(self.progress(None, placed_names=tuple(self.placed_letter_ids)))
                pairs = self._partial_word_pairs_geom(
                    placed_names, placed_geom, target_word, align_tol, gap_lo, gap_hi
                )
                completed = len(self.progress(None, placed_names=placed_names))
                self._score_metrics = {"completed": completed}
                subtasks = {
                    **{f"letter_{i}": collected > i for i in range(target_len)},
                    **{f"pair_{i}": passed for i, passed in enumerate(pairs)},
                    "native": True,
                }
                score, metrics = self.calculate_score(subtasks, TaskStatus.SUCCESS)
                self._substep_terminal_result = TaskResult(
                    TaskStatus.SUCCESS,
                    "word_assembled_on_table",
                    metrics=metrics,
                    score=score,
                )
                break

    def begin_score_window(self, length):
        if getattr(self, "task_id", None) not in self._WINDOW_TASK_IDS:
            return None
        if getattr(self, "_substep_terminal_result", None) is not None:
            return None
        names, periods = self._resolve_window_plan()
        return ScoreWindow(
            self,
            length,
            lambda scene, dt, sim_time_s: self._observe_window_step(scene, dt, sim_time_s, names),
            lambda frames, dt: self._reduce_score_window(frames, dt, names, periods),
        )

    def evaluate(self, state):
        if getattr(self, "_substep_terminal_result", None) is not None:
            return self._substep_terminal_result
        return BaseTask.evaluate(self, state)

    def _record_substep_subtasks(self, state, placed):
        if not hasattr(self, "_achieved_subtasks"):
            self._achieved_subtasks = set()
        if not self.placed_letter_ids.issuperset(placed):
            self.placed_letter_ids.update(placed)
            collected = len(self.progress(state, placed_names=tuple(self.placed_letter_ids)))
            self._achieved_subtasks.update(f"letter_{i}" for i in range(collected))
        max_pairs = len(self.config.target_word) - 1
        previous = {key for key in self._achieved_subtasks if key.startswith("pair_")}
        if len(previous) < max_pairs and len(placed) - 1 > len(previous):
            pairs = self.partial_word_pairs(state, placed)
            achieved_pairs = {f"pair_{i}" for i, passed in enumerate(pairs) if passed}
            if len(achieved_pairs) > len(previous):
                self._achieved_subtasks.difference_update(previous)
                self._achieved_subtasks.update(achieved_pairs)

    def step_substep_events(self, scene, dt, sim_time_s):
        if getattr(self, "_substep_terminal_result", None) is not None:
            return
        state = self._read_substep_state(scene, dt, sim_time_s)
        placed = self._placed_names(state)
        if not placed:
            self.since = None
            return
        self._record_substep_subtasks(state, placed)
        ready = len(placed) >= len(self.config.target_word) and self.word_ready(
            state, placed_names=placed
        )
        if self._update_dwell(ready, sim_time_s):
            collected = len(self.progress(state, placed_names=tuple(self.placed_letter_ids)))
            pairs = self.partial_word_pairs(state, placed)
            self._score_metrics = {"completed": len(self.progress(state, placed_names=placed))}
            subtasks = {
                **{f"letter_{i}": collected > i for i in range(len(self.config.target_word))},
                **{f"pair_{i}": passed for i, passed in enumerate(pairs)},
                "native": True,
            }
            score, metrics = self.calculate_score(subtasks, TaskStatus.SUCCESS)
            self._substep_terminal_result = TaskResult(
                TaskStatus.SUCCESS,
                "word_assembled_on_table",
                metrics=metrics,
                score=score,
            )

    @property
    def subtask_weights(self):
        count = len(self.config.target_word)
        return {
            **{f"letter_{i}": 6 for i in range(count)},
            **{f"pair_{i}": 15 for i in range(count - 1)},
            "native": 10,
        }

    def record_achieved_subtasks(self, subtasks):
        self._achieved_subtasks.update(
            key for key, passed in subtasks.items() if passed and key.startswith("letter_")
        )
        # Retain the best observed row as a unit. OR-ing pair flags across
        # rows lets the same tile receive credit for multiple word positions.
        pairs = {key for key, passed in subtasks.items() if passed and key.startswith("pair_")}
        previous = {key for key in self._achieved_subtasks if key.startswith("pair_")}
        if len(pairs) > len(previous):
            self._achieved_subtasks.difference_update(previous)
            self._achieved_subtasks.update(pairs)

    def partial_word_pairs(self, state, placed):
        """Find adjacent pairs within one ordered, distinct-entity word assignment."""
        word = self.config.target_word
        entities = state["entities"]
        options = [
            (None, *(name for name in placed if self.symbols[name] == letter)) for letter in word
        ]
        best = (False,) * (len(word) - 1)
        for assignment in product(*options):
            selected = [name for name in assignment if name is not None]
            if len(selected) < 2 or len(set(selected)) != len(selected):
                continue
            positions = [entities[name]["position"] for name in selected]
            if any(a[1] >= b[1] for a, b in zip(positions, positions[1:])):
                continue
            if (
                max(p[0] for p in positions) - min(p[0] for p in positions)
                > self.config.alignment_tolerance_m
            ):
                continue
            row_x = positions[0][0]
            pairs = []
            for first, second in zip(assignment, assignment[1:]):
                valid = first is not None and second is not None
                if valid:
                    a, b = entities[first], entities[second]
                    gap = (
                        b["position"][1]
                        - a["position"][1]
                        - sum(abs(a["rotation"][1][k]) * a["half_size"][k] for k in range(3))
                        - sum(abs(b["rotation"][1][k]) * b["half_size"][k] for k in range(3))
                    )
                    valid = self.config.gap_range_m[0] <= gap <= self.config.gap_range_m[1]
                    valid = valid and not any(
                        a["position"][1] < entities[name]["position"][1] < b["position"][1]
                        and abs(entities[name]["position"][0] - row_x)
                        <= self.config.alignment_tolerance_m
                        for name in placed
                    )
                pairs.append(bool(valid))
            if sum(pairs) > sum(best):
                best = tuple(pairs)
        return best

    def check_subtasks(self, state):
        placed = self._placed_names(state)
        self.placed_letter_ids.update(placed)
        collected = len(self.progress(state, placed_names=tuple(self.placed_letter_ids)))
        pairs = self.partial_word_pairs(state, placed)
        ready = self.word_ready(state, placed_names=placed)
        now = state["sim_time_s"]
        self.since = (now if self.since is None else self.since) if ready else None
        complete = self.since is not None and duration_reached(
            now - self.since, self.config.required_dwell_s
        )
        self._score_metrics = {"completed": len(self.progress(state, placed_names=placed))}
        return {
            **{f"letter_{i}": collected > i for i in range(len(self.config.target_word))},
            **{f"pair_{i}": passed for i, passed in enumerate(pairs)},
            "native": complete,
        }, ""

    def verify(self, state, checked):
        checks, _ = checked
        if checks["native"]:
            return TaskStatus.SUCCESS, "word_assembled_on_table"
        return TaskStatus.RUNNING, ""

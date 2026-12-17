"""Dual-Panda expansion of WORD-ASSEMBLY-01.

The belt, letters, distractors, word pose and success check stay exactly as
in WORD-ASSEMBLY-01. A second Franka Panda stands on a shared metal plate
beside the original pedestal, driven through the same named-arm interface as
dual_arx5. Both arms grasp and place in one control frame. The centered arm
takes letters on the left of the belt. The side arm takes letters once they
have travelled in front of it.
"""

from dataclasses import replace
from itertools import product
from math import atan2, hypot, pi

from ruabench.core.language import instruction_template
from ruabench.core.state import contact_forces_by_arm, grasping_arm_ids, set_arm_contact_evidence
from ruabench.env.scene.physics.contacts import is_contact_grasped
from ruabench.env.scene.scene_types import DeviceCommand, VisualCommand
from ruabench.task.family.target_selection.spell_rondo.task import WordAssemblyTask
from ruabench.task.shared.predicates import max_hand_contact_n


class DualWordAssemblyTask(WordAssemblyTask):
    task_id = "B-WORD-ASSEMBLY-01"
    use_paired_state_snapshot = True
    _WINDOW_Z_TOL = 0.010
    _WINDOW_VEL_TOL = 0.04
    _WINDOW_HAND_TOL = 0.10
    _WINDOW_R22_MIN = 0.96
    _WINDOW_YAW_TOL = 0.26
    _WINDOW_HALF_TURN_SYMBOLS = frozenset({"H", "N", "O"})
    instruction = instruction_template("B-WORD-ASSEMBLY-01")

    def _describe_instruction(self):
        word = self.config.target_word
        return (
            "Using both arms at the same time, collect the uppercase letters from "
            f"the conveyor and spell {word} from left to right on the table as "
            "seen by the main camera."
        )

    def sample_episode(self, seed):
        super().sample_episode(seed)
        self.grasp_arm = {}
        self._arx5_layout = any(
            entity.role == "robot" and entity.position[0] > -0.45 for entity in self.definitions
        )
        owners = self._plan_roles()
        target_symbols = set(self.config.target_word)
        updated = []
        for entity in self.definitions:
            if entity.entity_id not in self.symbols:
                updated.append(entity)
                continue
            arm = owners.get(entity.entity_id, "right")
            self.grasp_arm[entity.entity_id] = arm
            parameters = dict(entity.parameters)
            parameters["grasp_arm_id"] = arm
            if self._arx5_layout and self.symbols[entity.entity_id] in target_symbols:
                parameters["grasp_arm_ids"] = ["left", "right"]
            updated.append(replace(entity, parameters=parameters))
        self.definitions = tuple(updated)

    def reset_state(self):
        super().reset_state()
        self._feed_started = False
        self._step_placed_cache = None

    def _eff_align_tol(self):
        return max(float(self.config.alignment_tolerance_m), 0.045)

    def _eff_gap_range(self):
        lo, hi = self.config.gap_range_m
        return (min(float(lo), 0.002), max(float(hi), 0.12))

    def _word_tolerances(self):
        gap_lo, gap_hi = self._eff_gap_range()
        return self._eff_align_tol(), gap_lo, gap_hi

    def _window_contact_ok_native(self, obj, dz, robot_state):
        contact, support = obj.read_substep_contacts(robot_state)
        if is_contact_grasped(contact):
            return False
        if max_hand_contact_n(contact or {}) >= self._WINDOW_HAND_TOL:
            return False
        if not (dz < 0.006):
            table_n = 0.0
            for key in ("table_support", "table_slab_support"):
                vec = support.get(key)
                if vec is not None:
                    val = hypot(*vec)
                    if val > table_n:
                        table_n = val
            if not (table_n > 0.005):
                return False
        by_arm = self._read_substep_arm_forces(obj)
        if by_arm:
            for row in by_arm.values():
                if max_hand_contact_n(row or {}) >= self._WINDOW_HAND_TOL:
                    return False
                if (
                    row is not None
                    and "left_finger_n" in row
                    and "right_finger_n" in row
                    and min(row["left_finger_n"], row["right_finger_n"]) > 0.1
                ):
                    return False
        return True

    def _window_contact_ok_state(self, ent, dz):
        if ent.get("grasped", False) or grasping_arm_ids(ent):
            return False
        forces = ent.get("contact_force_n") or {}
        if max_hand_contact_n(forces) >= self._WINDOW_HAND_TOL:
            return False
        if any(
            max_hand_contact_n(row or {}) >= self._WINDOW_HAND_TOL
            for row in contact_forces_by_arm(ent).values()
        ):
            return False
        if dz < 0.006:
            return True
        sup = ent.get("support_contact_n") or {}
        table_n = max(sup.get("table_support", 0.0), sup.get("table_slab_support", 0.0))
        return table_n > 0.005

    def _reduce_score_window(self, frames, dt, names, periods):
        self._step_placed_cache = None
        super()._reduce_score_window(frames, dt, names, periods)

    def begin_score_window(self, length):
        self._step_placed_cache = None
        return super().begin_score_window(length)

    def correct(self, state, object_id, target_id="table_support"):
        obj = state["entities"][object_id]
        forces = obj.get("contact_force_n") or {}
        sup = obj.get("support_contact_n") or {}
        table_n = max(sup.get("table_support", 0.0), sup.get("table_slab_support", 0.0))
        floor_z = state["entities"]["table_support"]["floor_z"]
        hand_touch = max_hand_contact_n(forces) >= 0.10 or any(
            max_hand_contact_n(row or {}) >= 0.10 for row in contact_forces_by_arm(obj).values()
        )
        if not (
            (table_n > 0.005 or abs(obj["position"][2] - obj["half_size"][2] - floor_z) < 0.006)
            and abs(obj["position"][2] - obj["half_size"][2] - floor_z) < 0.010
            and not obj.get("grasped", False)
            and not grasping_arm_ids(obj)
            and not hand_touch
            and max(abs(v) for v in obj["velocity"]) < 0.04
            and obj["rotation"][2][2] > 0.96
        ):
            return False
        angle = atan2(obj["rotation"][1][0], obj["rotation"][0][0])
        period = pi if self.symbols[object_id] in {"H", "N", "O"} else 2 * pi
        error = (angle - self.config.letter_yaw_rad + period / 2) % period - period / 2
        return abs(error) < 0.26

    def word_ready(self, state, *, placed_names=None):
        if placed_names is None:
            placed_names = self._placed_names(state)
        names = sorted(placed_names, key=lambda n: state["entities"][n]["position"][1])
        count = len(self.config.target_word)
        align_tol = self._eff_align_tol()
        gap_lo, gap_hi = self._eff_gap_range()
        for first in names:
            if self.symbols[first] != self.config.target_word[0]:
                continue
            x, y, _ = state["entities"][first]["position"]
            row = [
                n
                for n in names
                if abs(state["entities"][n]["position"][0] - x) <= align_tol
                and state["entities"][n]["position"][1] >= y
            ][:count]
            if "".join(self.symbols[n] for n in row) != self.config.target_word:
                continue
            bodies = [state["entities"][n] for n in row]
            xs = [b["position"][0] for b in bodies]
            if max(xs) - min(xs) > align_tol:
                continue
            gaps = [
                b["position"][1]
                - a["position"][1]
                - sum(abs(a["rotation"][1][k]) * a["half_size"][k] for k in range(3))
                - sum(abs(b["rotation"][1][k]) * b["half_size"][k] for k in range(3))
                for a, b in zip(bodies, bodies[1:])
            ]
            if all(gap_lo <= g <= gap_hi for g in gaps):
                return True
        return False

    def partial_word_pairs(self, state, placed):
        word = self.config.target_word
        entities = state["entities"]
        align_tol = self._eff_align_tol()
        gap_lo, gap_hi = self._eff_gap_range()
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
            if max(p[0] for p in positions) - min(p[0] for p in positions) > align_tol:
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
                    valid = gap_lo <= gap <= gap_hi
                    valid = valid and not any(
                        a["position"][1] < entities[name]["position"][1] < b["position"][1]
                        and abs(entities[name]["position"][0] - row_x) <= align_tol
                        for name in placed
                    )
                pairs.append(bool(valid))
            if sum(pairs) > sum(best):
                best = tuple(pairs)
        return best

    def _placed_names(self, state):
        cache = getattr(self, "_step_placed_cache", None)
        if cache is not None and cache[0] is state and cache[1] == state.get("sim_time_s"):
            return cache[2]
        return super()._placed_names(state)

    @staticmethod
    def _read_substep_arm_forces(obj):
        read_arms = getattr(obj, "read_substep_arm_contact_forces", None)
        if read_arms is not None:
            forces = read_arms()
            if forces:
                return forces
        filter_indices = getattr(obj, "grasp_arm_filter_indices", None)
        sensor = getattr(obj, "contact", None)
        if not filter_indices or sensor is None:
            return {}
        arm_pairs = [(arm, indices) for arm, indices in filter_indices.items() if len(indices) == 2]
        if not arm_pairs:
            return {}
        contact_index = getattr(obj, "contact_index", 0)
        live_ref = getattr(sensor, "_ruabench_live_view", None)
        if live_ref is not None and live_ref[0][0]:
            live, row_indices = live_ref
            row_idx = row_indices[contact_index]
            mat_norm = live[3]
            if mat_norm is None:
                return {arm: {"left_finger_n": 0.0, "right_finger_n": 0.0} for arm, _ in arm_pairs}
            if getattr(getattr(mat_norm, "device", None), "type", None) == "cpu" and hasattr(
                mat_norm, "numpy"
            ):
                norms = mat_norm[row_idx].numpy()
                return {
                    arm: {
                        "left_finger_n": float(norms[left]),
                        "right_finger_n": float(norms[right]),
                    }
                    for arm, (left, right) in arm_pairs
                }
            norms = mat_norm[row_idx].cpu().tolist()
            return {
                arm: {
                    "left_finger_n": float(norms[left]),
                    "right_finger_n": float(norms[right]),
                }
                for arm, (left, right) in arm_pairs
            }
        view = getattr(sensor, "contact_physx_view", None)
        if view is not None:
            raw_m = view.get_contact_force_matrix(dt=sensor._sim_physics_dt)
        else:
            data = getattr(sensor, "data", None)
            if data is None:
                return {}
            raw_m = data.force_matrix_w
        if raw_m.dim() == 4:
            raw_m = raw_m[contact_index, 0]
        elif raw_m.dim() == 3:
            raw_m = raw_m[contact_index]
        norms = (raw_m * raw_m).sum(dim=-1).sqrt().cpu().tolist()
        return {
            arm: {
                "left_finger_n": float(norms[left]),
                "right_finger_n": float(norms[right]),
            }
            for arm, (left, right) in arm_pairs
        }

    def _read_substep_state(self, scene, dt, sim_time_s):
        self._step_placed_cache = None
        state = super()._read_substep_state(scene, dt, sim_time_s)
        objects = getattr(scene, "objects", None)
        if not objects:
            return state
        entities = state["entities"]
        for name in self.symbols:
            ent = entities.get(name)
            if ent is None or contact_forces_by_arm(ent):
                continue
            obj = objects.get(name)
            if obj is None:
                continue
            by_arm = self._read_substep_arm_forces(obj)
            if by_arm:
                set_arm_contact_evidence(ent, by_arm)
                if ent.get("grasped_by_arms"):
                    ent["grasped"] = True
        return state

    def update(self, state, dt):
        self._step_placed_cache = None
        placed = super()._placed_names(state)
        self._step_placed_cache = (state, state.get("sim_time_s"), placed)
        self.completed = self.progress(state, placed_names=placed)
        self.process = {"completed": len(self.completed), "required": len(self.required_symbols)}
        commands = []
        if not getattr(self, "_feed_started", False):
            commands.append(DeviceCommand("conveyor", self.config.feed_speed_m_s))
            self._feed_started = True
        if not self.colored:
            commands.extend(
                VisualCommand(name, "body", color=tuple(rgb)) for name, rgb in self.colors.items()
            )
            self.colored = True
        return tuple(commands)

    def evaluate(self, state):
        try:
            return super().evaluate(state)
        finally:
            self._step_placed_cache = None

    def _downstream(self, letter, predicate=None):
        names = [
            name
            for name, symbol in self.symbols.items()
            if symbol == letter and (predicate is None or predicate(name))
        ]
        if not names:
            names = [name for name, symbol in self.symbols.items() if symbol == letter]
        return max(names, key=lambda name: self.origins[name][1])

    def _plan_roles(self):
        """Left O is the conveyor-left O (word slot 2). Right O is the conveyor-right O (slot 5)."""
        o_names = [name for name, symbol in self.symbols.items() if symbol == "O"]
        left_pool = [name for name in o_names if self.origins[name][1] < 0] or o_names
        right_pool = [name for name in o_names if self.origins[name][1] >= 0] or o_names
        left_o = max(left_pool, key=lambda name: self.origins[name][1])
        right_o = max(right_pool, key=lambda name: self.origins[name][1])
        if left_o == right_o and len(o_names) > 1:
            ordered = sorted(o_names, key=lambda name: self.origins[name][1])
            left_o, right_o = (
                (ordered[-2], ordered[-1])
                if getattr(self, "_arx5_layout", False)
                else (ordered[0], ordered[-1])
            )
        roles = {
            "left_o": left_o,
            "right_o": right_o,
            "letter_r": self._downstream("R"),
            "letter_n": self._downstream("N"),
            "letter_d": self._downstream("D"),
        }
        if getattr(self, "_arx5_layout", False):
            # Non-crossing split: right (-Y) handles R (0) and left O (1);
            # left (+Y) handles N (2), D (3), and right O (4).
            return {
                left_o: "right",
                right_o: "left",
                roles["letter_r"]: "right",
                roles["letter_n"]: "left",
                roles["letter_d"]: "left",
            }
        return {
            left_o: "right",
            right_o: "left",
            roles["letter_r"]: "right",
            roles["letter_n"]: "left",
            roles["letter_d"]: "right",
        }

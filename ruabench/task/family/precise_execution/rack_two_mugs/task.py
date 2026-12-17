"""Two ordered mugs arriving on a moving conveyor and a fixed mug rack."""

from dataclasses import replace
from math import isfinite, pi

import yaml
from omegaconf import OmegaConf

from ruabench.core.config import as_float
from ruabench.core.geom import quat_from_yaw
from ruabench.core.language import instruction_template
from ruabench.core.state import local_prim_path
from ruabench.env.scene.assets import asset_root
from ruabench.env.scene.scene_types import DeviceCommand
from ruabench.task.base import ContinuousTask, TaskResult, TaskStatus
from ruabench.task.family.motion_prediction.hang_mug.task import (
    MUGS,
    geometry,
    hanging_evidence,
)
from ruabench.task.shared.background_clutter import sample_background_clutter
from ruabench.task.shared.composition import grasped_with_contact
from ruabench.task.shared.scoring import WeightedSubtaskScore
from ruabench.task.shared.scoring.score_window import ScoreWindow
from ruabench.task.shared.substep_guards import check_substep_min_z, substep_local_position

# Validated top-down grasp clearances for the reviewed hookable mugs (~27 mm above rim for solid moving-belt transport).
MUG_GRASP_CLEARANCE_M = {
    "M01": 0.056,
    "M02": 0.05190940250456344,
    "M04": 0.056,
}

# Peg-local metadata for the two opposing upper hooks on fixed_two_hooks (H02).
PEG_PROFILES = {
    "rack_target_peg": {
        "peg_group": "rack/peg_upper",
        "local_yaw": -pi / 2,
        "retreat_local_m": (-0.05, 0.0, 0.06),
    },
    "rack_component_01": {
        "peg_group": "rack/peg_opposite",
        "local_yaw": pi / 2,
        "retreat_local_m": (0.05, 0.0, 0.06),
    },
}


def _sample_scalar_or_range(rng, value):
    if isinstance(value, (int, float)):
        return float(value)
    lo, hi = float(value[0]), float(value[1])
    return lo if lo == hi else rng.uniform(lo, hi)


def _validate_range(value, name, *, positive=False):
    if isinstance(value, (int, float)):
        lo = hi = float(value)
    elif len(value) == 2 and all(isinstance(v, (int, float)) for v in value):
        lo, hi = float(value[0]), float(value[1])
    else:
        raise ValueError(f"{name} must be a finite number or [low, high] range")
    if not (isfinite(lo) and isfinite(hi)) or lo > hi or (positive and lo <= 0):
        raise ValueError(f"Invalid {name} bounds: {value}")
    return lo, hi


def _mug_recipe(code):
    directory = asset_root() / "objects/containers/robodojo_hook_mug" / MUGS[code]
    recipe = yaml.safe_load((directory / "parameters.yaml").read_text(encoding="utf-8"))
    parameters = dict(recipe["parameters"])
    parameters["usd_path"] = str((directory / "asset.usd").resolve())
    return recipe["asset_id"], parameters


class Task(WeightedSubtaskScore, ContinuousTask):
    task_id = "W-CUP-RESCUE-01"
    _language_enabled = True
    instruction = instruction_template("W-CUP-RESCUE-01")
    subtask_weights = {
        "first_picked": 15,
        "first_hanging": 30,
        "second_picked": 15,
        "second_hanging": 25,
        "both_stable": 15,
    }
    config_fields = ContinuousTask.config_fields | {
        "cup_ids",
        "peg_names",
        "mug_variants",
        "belt_speed_m_s",
        "departure_y_m",
        "pickup_ready_y_m",
        "cup_x_m",
        "lead_cup_y_m",
        "cup_spacing_y_m",
        "cup_yaw_rad",
        "rack_x_m",
        "rack_y_m",
        "rack_yaw_rad",
    }

    def __init__(self, config):
        super().__init__(config)
        self.instruction = self.instructions[0]

    def validate_config(self):
        super().validate_config()
        if (
            len(self.config.cup_ids) != 2
            or len(set(self.config.cup_ids)) != 2
            or len(self.config.peg_names) != 2
            or len(set(self.config.peg_names)) != 2
        ):
            raise ValueError("Two distinct mugs and two distinct pegs are required")
        variants = list(self.config.get("mug_variants", ("M01", "M02", "M04")))
        if not variants or any(code not in MUGS for code in variants):
            raise ValueError(f"mug_variants must be chosen from {sorted(MUGS)}")
        for peg in self.config.peg_names:
            if peg not in PEG_PROFILES:
                raise ValueError(f"Unsupported reference peg: {peg}")
        _validate_range(self.config.belt_speed_m_s, "belt_speed_m_s", positive=True)
        for key in ("departure_y_m", "pickup_ready_y_m"):
            try:
                as_float(self.config[key], key)
            except ValueError:
                raise ValueError(f"{key} must be finite") from None
        if self.config.pickup_ready_y_m >= self.config.departure_y_m:
            raise ValueError("pickup_ready_y_m must precede departure_y_m")
        _validate_range(self.config.cup_x_m, "cup_x_m")
        lead_lo, lead_hi = _validate_range(self.config.lead_cup_y_m, "lead_cup_y_m")
        gap_lo, _ = _validate_range(self.config.cup_spacing_y_m, "cup_spacing_y_m", positive=True)
        if gap_lo < 0.16:
            raise ValueError("cup_spacing_y_m must leave clear separation between mugs")
        if lead_hi >= self.config.departure_y_m - 0.15:
            raise ValueError("lead_cup_y_m starts too close to departure_y_m")
        _validate_range(self.config.cup_yaw_rad, "cup_yaw_rad")
        _validate_range(self.config.rack_x_m, "rack_x_m")
        _validate_range(self.config.rack_y_m, "rack_y_m")
        _validate_range(self.config.rack_yaw_rad, "rack_yaw_rad")
        if lead_lo - gap_lo < -1.8:
            raise ValueError("trailing cup may start off the conveyor infeed")

    def sample_episode(self, seed):
        super().sample_episode(seed)
        rng = self.rng
        entities = {e.entity_id: e for e in self.definitions}
        belt = entities.get("conveyor")
        belt_x = belt.position[0] if belt is not None else 0.15
        belt_half_x = belt.parameters["half_size"][0] if belt is not None else 0.14
        belt_top = belt.position[2] + belt.parameters["half_size"][2] if belt is not None else 0.84

        self.belt_speed_m_s = _sample_scalar_or_range(rng, self.config.belt_speed_m_s)
        cup_ids = list(self.config.cup_ids)
        feed_order = list(cup_ids)
        rng.shuffle(feed_order)
        self.feed_order = tuple(feed_order)

        pool = list(self.config.get("mug_variants", ("M01", "M02", "M04")))
        if len(pool) >= len(cup_ids):
            chosen_variants = rng.sample(pool, len(cup_ids))
        else:
            chosen_variants = [rng.choice(pool) for _ in cup_ids]
        self.cup_variants = dict(zip(self.feed_order, chosen_variants, strict=True))
        self.mug_infos = {cup_id: geometry(code) for cup_id, code in self.cup_variants.items()}
        self.mug_info = self.mug_infos[self.feed_order[0]]

        lead_y = _sample_scalar_or_range(rng, self.config.lead_cup_y_m)
        spacing_y = _sample_scalar_or_range(rng, self.config.cup_spacing_y_m)
        cup_ys = (lead_y, lead_y - spacing_y)

        cup_poses = {}
        for cup_id, y in zip(self.feed_order, cup_ys, strict=True):
            code = self.cup_variants[cup_id]
            asset_id, recipe_params = _mug_recipe(code)
            base = entities[cup_id]
            mug_info = self.mug_infos[cup_id]
            radius_xy = max(
                abs(mug_info["bounds_min_m"][0]),
                abs(mug_info["bounds_max_m"][0]),
                abs(mug_info["bounds_min_m"][1]),
                abs(mug_info["bounds_max_m"][1]),
            )
            min_x = belt_x - belt_half_x + radius_xy + 0.015
            max_x = belt_x + belt_half_x - radius_xy - 0.015
            x = min(max_x, max(min_x, _sample_scalar_or_range(rng, self.config.cup_x_m)))
            yaw = _sample_scalar_or_range(rng, self.config.cup_yaw_rad)
            z = float(belt_top - mug_info["bounds_min_m"][2]) + 0.001
            orientation = quat_from_yaw(yaw)
            merged = {
                **recipe_params,
                **{
                    k: v
                    for k, v in base.parameters.items()
                    if k
                    in {
                        "support_contacts",
                        "robot_contact",
                        "collider_contacts",
                        "solver_position_iteration_count",
                        "solver_velocity_iteration_count",
                    }
                },
                "initial_orientation_wxyz": orientation,
            }
            entities[cup_id] = replace(
                base,
                asset_id=asset_id,
                position=(x, y, z),
                parameters=merged,
            )
            cup_poses[cup_id] = {"position_m": [x, y, z], "yaw_rad": yaw}

        rack = entities["rack"]
        rack_x = _sample_scalar_or_range(rng, self.config.rack_x_m)
        rack_y = _sample_scalar_or_range(rng, self.config.rack_y_m)
        rack_yaw = _sample_scalar_or_range(rng, self.config.rack_yaw_rad)
        self.rack_initial_yaw = rack_yaw
        rack_orientation = quat_from_yaw(rack_yaw)
        entities["rack"] = replace(
            rack,
            position=(rack_x, rack_y, rack.position[2]),
            parameters={**rack.parameters, "initial_orientation_wxyz": rack_orientation},
        )
        if belt is not None:
            entities["conveyor"] = replace(
                belt, parameters={**belt.parameters, "speed_m_s": self.belt_speed_m_s}
            )

        self.definitions = tuple(entities.values())
        self.origins = {e.entity_id: e.position for e in self.definitions}
        self.cup_assignments = {
            cup_id: {
                "peg": peg,
                **PEG_PROFILES[peg],
                "mug_variant": self.cup_variants[cup_id],
            }
            for cup_id, peg in zip(self.feed_order, self.config.peg_names, strict=True)
        }
        self.sampled.update(
            belt_speed_m_s=self.belt_speed_m_s,
            feed_order=list(self.feed_order),
            cup_variants=dict(self.cup_variants),
            cup_initial_poses=cup_poses,
            rack_pose={
                "position_m": [rack_x, rack_y, rack.position[2]],
                "yaw_rad": rack_yaw,
            },
        )
        self.reset_state()

    def background_clutter_spec(self):
        # Handled in scene_spec so the randomized rack footprint is reserved dynamically.
        return None

    def scene_spec(self):
        scene = super().scene_spec()
        config = self.config.get("background_clutter")
        if not config:
            return scene
        spec = OmegaConf.to_container(config, resolve=True)
        rack = next(e for e in self.definitions if e.entity_id == "rack")
        rx, ry = rack.position[:2]
        reserved = list(spec.get("reserved_xy_m", ()))
        # Keep a generous clearance around the fixed rack and both hanging cup envelopes.
        reserved.append([[rx - 0.20, ry - 0.18], [rx + 0.20, ry + 0.18]])
        spec["reserved_xy_m"] = reserved
        entities, record = sample_background_clutter(
            scene.entities, spec, self.episode_seed, self.task_id
        )
        self.sampled["background_clutter"] = record
        return replace(scene, entities=entities, sampled=dict(self.sampled))

    def reset_state(self):
        self.failure = None
        self.last_speed = None
        self.belt_seen = set()
        self.picked_from_belt = set()
        self.pickup_order = []
        self.hang_order = []
        self.hanging_since = {}
        self.supported_count = 0
        self.outcome = None
        self._last_checks = None
        self._last_robot = {}
        self._score_metrics = {}
        self._window_kinematics = None
        self.paths = {
            e.entity_id: (e.prim_path or "/World/Objects/" + e.entity_id)
            + ("/moving" if e.role == "mechanism" else "")
            for e in self.definitions
        }
        self.robot_path = "/World/Robot"
        self.belt_top_z = 0.84
        for e in self.definitions:
            if e.entity_id == "conveyor":
                self.belt_top_z = e.position[2] + e.parameters["half_size"][2]
                break
        self.cup_masses = {
            e.entity_id: float(e.parameters.get("mass_kg", 0.25))
            for e in self.definitions
            if e.entity_id in self.config.cup_ids
        }
        if not hasattr(self, "mug_infos"):
            self.mug_infos = {cup_id: geometry("M01") for cup_id in self.config.cup_ids}
            self.mug_info = self.mug_infos[self.config.cup_ids[0]]
        source = geometry("H02")
        self.racks = {
            p: dict(
                source,
                target_peg=next(x for x in source["all_pegs"] if x["collider"] == p),
                tray_colliders=["rack_component_00"],
            )
            for p in [peg["collider"] for peg in source["all_pegs"]]
        }

    def reset(self, context, rng):
        from pxr import Sdf, Usd, UsdShade

        super().reset(context, rng)
        for name, e in context.entity_specs.items():
            self.paths[name] = (e.prim_path or "/World/Objects/" + name) + (
                "/moving" if e.role == "mechanism" else ""
            )
            if e.role == "robot":
                self.robot_path = e.prim_path or "/World/Robot"
            if name == "conveyor":
                self.belt_top_z = e.position[2] + e.parameters["half_size"][2]

        # Tiled UVs need repeat sampling. Author it on these scene instances only.
        for entity_id in (*self.config.cup_ids, "rack"):
            obj = context.get(entity_id)
            stage = obj.sim.stage
            with Usd.EditContext(stage, stage.GetRootLayer()):
                for prim in Usd.PrimRange(stage.GetPrimAtPath(obj.prim_path)):
                    shader = UsdShade.Shader(prim)
                    if not shader or shader.GetIdAttr().Get() != "UsdUVTexture":
                        continue
                    for name in ("wrapS", "wrapT"):
                        wrap = shader.GetInput(name)
                        if not wrap or not (
                            wrap.GetAttr().HasAuthoredValue() or wrap.HasConnectedSource()
                        ):
                            shader.CreateInput(name, Sdf.ValueTypeNames.Token).Set("repeat")

    def _observe_belt_pickup(self, state):
        window_kin = getattr(self, "_window_kinematics", None)
        above_row = window_kin[2] if window_kin is not None else None
        for idx, cup_id in enumerate(self.feed_order):
            cup = state["entities"][cup_id]
            mass = self.cup_masses.get(cup_id, 0.25)
            upward = cup.get("support_contact_force_w", {}).get("conveyor", (0.0, 0.0, 0.0))[2]
            support_n = cup.get("support_contact_n", {}).get("conveyor", 0.0)
            on_belt = upward > mass * 9.81 * 0.2 or support_n > 0.2
            if on_belt:
                self.belt_seen.add(cup_id)
            if (
                cup_id in self.belt_seen
                and cup_id not in self.picked_from_belt
                and (grasped_with_contact(cup) or cup.get("grasped", False))
                and support_n < 0.05
                and upward < 0.05
                and (
                    above_row[idx]
                    if above_row is not None
                    else cup["position"][2] > self.belt_top_z + 0.012
                )
            ):
                self.picked_from_belt.add(cup_id)
                self.pickup_order.append(cup_id)
                if self.failure is None and self.pickup_order[0] != self.feed_order[0]:
                    self.failure = "out_of_order_pickup"

    def update(self, state, dt):
        if self.outcome is None:
            if state.get("robot"):
                self._last_robot = dict(state["robot"])
            self._observe_belt_pickup(state)
        speed = self.belt_speed_m_s
        if speed == self.last_speed:
            return ()
        self.last_speed = speed
        return (DeviceCommand("conveyor", speed),)

    def evidence(self, state, cup_id, peg):
        alias = {
            "entities": {
                "part0": state["entities"][cup_id],
                "carrier0": state["entities"]["rack"],
            },
            "assembly": {
                "paths": {"part0": self.paths[cup_id], "carrier0": self.paths["rack"]},
                "robot_path": self.robot_path,
            },
            "contact_pairs": state.get("contact_pairs", ()),
            "robot": state.get("robot", {}),
        }
        mug_info = getattr(self, "mug_infos", {}).get(cup_id, getattr(self, "mug_info", None))
        return hanging_evidence(alias, mug_info, self.racks[peg])

    def _cup_touches_rack(self, pairs, cup_id):
        cup_root = self.paths[cup_id]
        rack_root = self.paths["rack"]
        cup_prefix = cup_root + "/"
        rack_prefix = rack_root + "/"
        for a, b in pairs:
            if (a == cup_root or a.startswith(cup_prefix)) and (
                b == rack_root or b.startswith(rack_prefix)
            ):
                return True
            if (b == cup_root or b.startswith(cup_prefix)) and (
                a == rack_root or a.startswith(rack_prefix)
            ):
                return True
        return False

    def step_substep_events(self, scene, dt, sim_time_s):
        if self.outcome is not None:
            return
        need_eval = (
            self.failure is not None
            or bool(self.hanging_since)
            or bool(self.hang_order)
            or sim_time_s >= self.config.timeout_s
            or len(self.belt_seen) < len(self.feed_order)
        )
        dropped = None
        if not need_eval:
            for cup_id in self.feed_order:
                pos = substep_local_position(scene, cup_id, dt)
                if pos is None:
                    continue
                if pos[2] < 0.65:
                    dropped = cup_id
                    need_eval = True
                    break
                if cup_id not in self.picked_from_belt and (
                    pos[1] > self.config.departure_y_m or pos[2] > self.belt_top_z + 0.012
                ):
                    need_eval = True
                    break
        if not need_eval and self.picked_from_belt:
            cp = getattr(scene, "contact_pairs", None)
            if cp is None or "evidence" in self.__dict__:
                need_eval = True
            else:
                ns = getattr(getattr(scene, "loader", None), "namespace", None)
                raw_pairs = cp.get_pairs()
                pairs = (
                    [(local_prim_path(a, ns), local_prim_path(b, ns)) for a, b in raw_pairs]
                    if ns
                    else raw_pairs
                )
                if any(
                    cup_id in self.paths and self._cup_touches_rack(pairs, cup_id)
                    for cup_id in self.feed_order
                ):
                    need_eval = True
        if not need_eval:
            return
        if not hasattr(scene, "read_substep_state"):
            if self.failure is None:
                if dropped is None:
                    dropped = check_substep_min_z(scene, self.feed_order, 0.65, dt)
                if dropped is not None:
                    self.failure = "cup_lost:" + dropped
            return
        sub_state = scene.read_substep_state(
            (*self.feed_order, "rack"), dt, sim_time_s, contacts=True
        )
        if not sub_state.get("robot"):
            sub_state["robot"] = self._last_robot
        for cup_id in self.feed_order:
            cup = sub_state["entities"][cup_id]
            if "link_velocity" not in cup:
                obj = scene.get(cup_id)
                if obj is not None and hasattr(obj, "substep_link_velocity"):
                    cup["link_velocity"] = obj.substep_link_velocity(cup)
                else:
                    cup["link_velocity"] = cup["velocity"]
        checked = self.check_subtasks(sub_state)
        subtasks, _ = checked
        status, reason = self.verify(sub_state, checked)
        if status != TaskStatus.RUNNING:
            score, metrics = self.calculate_score(subtasks, status)
            self.outcome = TaskResult(status, reason, metrics=metrics, score=score)

    def _read_rescue_substep(self, scene, dt, sim_time_s, eval_names, last_robot):
        sub_state = scene.read_substep_state(eval_names, dt, sim_time_s, contacts=True)
        if not sub_state.get("robot"):
            sub_state["robot"] = last_robot
        for cup_id in self.feed_order:
            cup = sub_state["entities"][cup_id]
            if "link_velocity" not in cup:
                try:
                    obj = scene.get(cup_id)
                except KeyError:
                    obj = None
                if obj is not None and hasattr(obj, "substep_link_velocity"):
                    cup["link_velocity"] = obj.substep_link_velocity(cup)
                else:
                    cup["link_velocity"] = cup["velocity"]
        return sub_state

    def begin_score_window(self, length):
        if self.outcome is not None:
            return None
        feed_order = tuple(self.feed_order)
        eval_names = (*feed_order, "rack")
        timeout_s = float(self.config.timeout_s)
        departure_y_m = float(self.config.departure_y_m)
        belt_lift_z = float(self.belt_top_z) + 0.012
        initial_failure = self.failure
        picked_snapshot = frozenset(self.picked_from_belt)
        last_robot = self._last_robot
        custom_evidence = "evidence" in self.__dict__
        static_need_eval = (
            initial_failure is not None
            or bool(self.hanging_since)
            or bool(self.hang_order)
            or len(self.belt_seen) < len(feed_order)
        )
        triggered = False

        def observe(scene, dt, now):
            nonlocal triggered
            has_reader = hasattr(scene, "read_substep_state")
            if not has_reader:
                if initial_failure is None:
                    dropped = check_substep_min_z(scene, feed_order, 0.65, dt)
                    if dropped is not None:
                        return ("drop", dropped)
                return None
            need_eval = static_need_eval or triggered or now >= timeout_s
            if not need_eval:
                for cup_id in feed_order:
                    pos = substep_local_position(scene, cup_id, dt)
                    if pos is None:
                        continue
                    if pos[2] < 0.65:
                        need_eval = True
                        break
                    if cup_id not in picked_snapshot and (
                        pos[1] > departure_y_m or pos[2] > belt_lift_z
                    ):
                        need_eval = True
                        break
            if not need_eval and picked_snapshot:
                cp = getattr(scene, "contact_pairs", None)
                if cp is None or custom_evidence:
                    need_eval = True
                else:
                    ns = getattr(getattr(scene, "loader", None), "namespace", None)
                    raw_pairs = cp.get_pairs()
                    pairs = (
                        [(local_prim_path(a, ns), local_prim_path(b, ns)) for a, b in raw_pairs]
                        if ns
                        else raw_pairs
                    )
                    if any(
                        cup_id in self.paths and self._cup_touches_rack(pairs, cup_id)
                        for cup_id in feed_order
                    ):
                        need_eval = True
            if not need_eval:
                return None
            triggered = True
            return ("full", self._read_rescue_substep(scene, dt, now, eval_names, last_robot))

        return ScoreWindow(self, length, observe, self._rescue_window)

    def _needs_rescue_eval(self, sub_state, drop_row, past_row, above_row):
        if (
            self.failure is not None
            or bool(self.hanging_since)
            or bool(self.hang_order)
            or sub_state["sim_time_s"] >= self.config.timeout_s
            or len(self.belt_seen) < len(self.feed_order)
        ):
            return True
        for idx, cup_id in enumerate(self.feed_order):
            if drop_row[idx]:
                return True
            if cup_id not in self.picked_from_belt and (past_row[idx] or above_row[idx]):
                return True
        if self.picked_from_belt:
            if "evidence" in self.__dict__ or "contact_pairs" not in sub_state:
                return True
            pairs = sub_state["contact_pairs"]
            if any(
                cup_id in self.paths and self._cup_touches_rack(pairs, cup_id)
                for cup_id in self.feed_order
            ):
                return True
        return False

    def _rescue_window(self, frames, dt):
        import numpy as np

        if self.outcome is not None:
            return
        states = []
        for frame in frames:
            if frame is None:
                continue
            if frame[0] == "drop":
                if self.failure is None and frame[1] is not None:
                    self.failure = "cup_lost:" + frame[1]
                return
            states.append(frame[1])
        if not states:
            return
        feed_order = self.feed_order
        cup_pos = np.asarray(
            [[s["entities"][c]["position"] for c in feed_order] for s in states],
            dtype=np.float64,
        )
        drop_mask = (cup_pos[:, :, 2] < 0.65).tolist()
        past_mask = (cup_pos[:, :, 1] > self.config.departure_y_m).tolist()
        above_mask = (cup_pos[:, :, 2] > self.belt_top_z + 0.012).tolist()
        for sub_state, drop_row, past_row, above_row in zip(
            states, drop_mask, past_mask, above_mask, strict=True
        ):
            if not self._needs_rescue_eval(sub_state, drop_row, past_row, above_row):
                continue
            self._window_kinematics = (drop_row, past_row, above_row)
            try:
                checked = self.check_subtasks(sub_state)
            finally:
                self._window_kinematics = None
            subtasks, _ = checked
            status, reason = self.verify(sub_state, checked)
            if status != TaskStatus.RUNNING:
                score, metrics = self.calculate_score(subtasks, status)
                self.outcome = TaskResult(status, reason, metrics=metrics, score=score)
                break

    def check_subtasks(self, state):
        if self.outcome is not None:
            return self._last_checks, (
                self.outcome.reason if self.outcome.status == TaskStatus.FAILURE else ""
            )
        robot = state.get("robot")
        if robot and robot is not self._last_robot:
            self._last_robot = dict(robot)
        self._observe_belt_pickup(state)
        now = state["sim_time_s"]
        first, second = self.feed_order
        available = {first: [], second: []}
        currently_hanging = {first: False, second: False}
        self.supported_count = 0
        can_precheck_rack = (
            "evidence" not in self.__dict__ and "contact_pairs" in state and "rack" in self.paths
        )
        pairs = state["contact_pairs"] if can_precheck_rack else ()

        window_kin = getattr(self, "_window_kinematics", None)
        drop_row = window_kin[0] if window_kin is not None else None
        past_row = window_kin[1] if window_kin is not None else None
        for idx, cup_id in enumerate(self.feed_order):
            cup = state["entities"][cup_id]
            if self.failure is None:
                if drop_row[idx] if drop_row is not None else cup["position"][2] < 0.65:
                    self.failure = "cup_lost:" + cup_id
                elif (
                    cup_id not in self.picked_from_belt
                    and not cup.get("grasped", False)
                    and (
                        past_row[idx]
                        if past_row is not None
                        else cup["position"][1] > self.config.departure_y_m
                    )
                ):
                    self.failure = "cup_missed_window:" + cup_id
            supported = False
            if (
                can_precheck_rack
                and cup_id in self.paths
                and not self._cup_touches_rack(pairs, cup_id)
            ):
                for peg in self.racks:
                    self.hanging_since.pop(cup_id + ":" + peg, None)
                continue
            for peg in self.racks:
                key = cup_id + ":" + peg
                ev = self.evidence(state, cup_id, peg)
                good = ev["released_stable"]
                supported |= ev.get("supported", good)
                if good:
                    currently_hanging[cup_id] = True
                    if cup_id not in self.hang_order:
                        self.hang_order.append(cup_id)
                        if self.failure is None and self.hang_order[0] != first:
                            self.failure = "out_of_order_hang"
                    self.hanging_since.setdefault(key, now)
                    if now - self.hanging_since[key] >= self.config.required_dwell_s:
                        available[cup_id].append(peg)
                else:
                    self.hanging_since.pop(key, None)
            self.supported_count += int(supported)

        first_picked = first in self.picked_from_belt and (
            not self.pickup_order or self.pickup_order[0] == first
        )
        second_picked = (
            first_picked
            and second in self.picked_from_belt
            and self.pickup_order[:2] == [first, second]
        )
        first_hanging = first_picked and (currently_hanging[first] or bool(available[first]))
        second_hanging = (
            second_picked
            and first in self.hang_order
            and (currently_hanging[second] or bool(available[second]))
            and self.hang_order[:2] == [first, second]
        )
        distinct_pegs_ready = any(a != b for a in available[first] for b in available[second])
        both_stable = (
            self.failure is None
            and distinct_pegs_ready
            and self.pickup_order == [first, second]
            and self.hang_order == [first, second]
        )

        failure = self.failure or ""
        if not failure and not both_stable and now >= self.config.timeout_s:
            failure = "rescue_timeout"

        checks = {
            "first_picked": first_picked,
            "first_hanging": first_hanging,
            "second_picked": second_picked,
            "second_hanging": second_hanging,
            "both_stable": both_stable,
        }
        self._last_checks = checks
        self._score_metrics = {
            "hanging_count": float(self.supported_count),
            "picked_count": float(len(self.picked_from_belt)),
            "belt_speed_m_s": float(self.belt_speed_m_s),
            "first_cup_y_m": float(state["entities"][first]["position"][1]),
            "second_cup_y_m": float(state["entities"][second]["position"][1]),
        }
        return checks, failure

    def verify(self, state, checked):
        if self.outcome is not None:
            return self.outcome.status, self.outcome.reason
        checks, failure = checked
        if failure:
            return TaskStatus.FAILURE, failure
        if checks["both_stable"]:
            return TaskStatus.SUCCESS, "both_cups_rescued_and_hanging"
        return TaskStatus.RUNNING, ""

    def evaluate(self, state):
        if self.outcome is not None:
            return self.outcome
        result = super().evaluate(state)
        if result.status != TaskStatus.RUNNING:
            self.outcome = result
        return result

    def state_fields(self):
        return {
            "rescue": {
                "belt_speed_m_s": self.belt_speed_m_s,
                "feed_order": list(self.feed_order),
                "pickup_order": list(self.pickup_order),
                "hang_order": list(self.hang_order),
                "failure": self.failure,
                "hanging_since": dict(self.hanging_since),
            }
        }

"""Two ordered mugs arriving on a moving conveyor and a fixed mug rack."""

from copy import deepcopy
from dataclasses import replace
from math import atan2, cos, isfinite, pi, sin, sqrt

import yaml
from omegaconf import OmegaConf

from rbench.env.scene.assets import asset_root
from rbench.env.scene.scene_types import DeviceCommand
from rbench.task.base import ContinuousTask, TaskStatus
from rbench.task.language import instruction_template
from rbench.task.shared.background_clutter import sample_background_clutter
from rbench.task.shared.composition import grasped_with_contact
from rbench.task.shared.subtask_score import WeightedSubtaskScore
from rbench.task.tasks.w_u07 import (
    MUGS,
    geometry,
    hanging_evidence,
    inverse_rotate,
    rotate,
    target_pose,
    threaded_geometry,
)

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
    directory = asset_root() / "models/containers/robodojo_hook_mug/variants" / MUGS[code] / "v2"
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
            value = self.config[key]
            if type(value) not in (int, float) or not isfinite(value):
                raise ValueError(f"{key} must be finite")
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
            orientation = (cos(yaw / 2), 0.0, 0.0, sin(yaw / 2))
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
        rack_orientation = (cos(rack_yaw / 2), 0.0, 0.0, sin(rack_yaw / 2))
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
        self._score_metrics = {}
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
        for cup_id in self.feed_order:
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
                and cup["position"][2] > self.belt_top_z + 0.012
            ):
                self.picked_from_belt.add(cup_id)
                self.pickup_order.append(cup_id)
                if self.failure is None and self.pickup_order[0] != self.feed_order[0]:
                    self.failure = "out_of_order_pickup"

    def update(self, state, dt):
        self._observe_belt_pickup(state)
        speed = self.belt_speed_m_s
        if speed == self.last_speed:
            return ()
        self.last_speed = speed
        return (DeviceCommand("conveyor", speed),)

    def evidence(self, state, cup_id, peg):
        alias = dict(state)
        alias["entities"] = {
            **state["entities"],
            "part0": state["entities"][cup_id],
            "carrier0": state["entities"]["rack"],
        }
        alias["assembly"] = {
            "paths": {"part0": self.paths[cup_id], "carrier0": self.paths["rack"]},
            "robot_path": self.robot_path,
        }
        mug_info = getattr(self, "mug_infos", {}).get(cup_id, getattr(self, "mug_info", None))
        return hanging_evidence(alias, mug_info, self.racks[peg])

    def check_subtasks(self, state):
        if self.outcome is not None:
            return self._last_checks, (
                self.outcome.reason if self.outcome.status == TaskStatus.FAILURE else ""
            )
        self._observe_belt_pickup(state)
        now = state["sim_time_s"]
        first, second = self.feed_order
        available = {first: [], second: []}
        currently_hanging = {first: False, second: False}
        self.supported_count = 0

        for cup_id in self.feed_order:
            cup = state["entities"][cup_id]
            if self.failure is None:
                if cup["position"][2] < 0.65:
                    self.failure = "cup_lost:" + cup_id
                elif (
                    cup_id not in self.picked_from_belt
                    and not cup.get("grasped", False)
                    and cup["position"][1] > self.config.departure_y_m
                ):
                    self.failure = "cup_missed_window:" + cup_id
            supported = False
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

    def expert_targets(self, selector, state, completed, context):
        if selector == "rescue_sequence":
            targets = []
            for cup_id in self.feed_order:
                assignment = self.cup_assignments[cup_id]
                targets.append(
                    {
                        "key": cup_id,
                        "object_id": cup_id,
                        "peg": assignment["peg"],
                        "peg_group": assignment["peg_group"],
                        "yaw": assignment["local_yaw"],
                    }
                )
            return targets, True
        return super().expert_targets(selector, state, completed, context)

    def expert_step(self, step, state):
        step = deepcopy(step)
        cup_id = step.get("object_id")
        if cup_id not in self.cup_assignments:
            return step
        assignment = self.cup_assignments[cup_id]
        rack = state["entities"]["rack"]
        rack_yaw = atan2(rack["rotation"][1][0], rack["rotation"][0][0])
        world_hang_yaw = assignment["local_yaw"] + rack_yaw
        if step.get("skill") == "grasp":
            settings = dict(step.get("settings", {}))
            settings["grasp_clearance_m"] = MUG_GRASP_CLEARANCE_M[assignment["mug_variant"]]
            if settings.get("align_held_object"):
                settings["placement_yaw_rad"] = world_hang_yaw
            step["settings"] = settings
        elif step.get("target_query", "").startswith("rack_"):
            step["yaw_rad"] = world_hang_yaw
        elif step.get("target_query") == "release_retreat":
            step["offset_m"] = rotate(rack["rotation"], assignment["retreat_local_m"])
        return step

    def expert_target(self, name, state, context, step):
        if name.startswith("rack_"):
            cup_id = step["object_id"]
            assignment = self.cup_assignments[cup_id]
            local_yaw = assignment["local_yaw"]
            offset = target_pose(
                self.mug_infos[cup_id],
                self.racks[assignment["peg"]],
                name.removeprefix("rack_"),
                local_yaw,
                orientation_wxyz=(cos(local_yaw / 2), 0.0, 0.0, sin(local_yaw / 2)),
            )
            rack = state["entities"]["rack"]
            delta = rotate(rack["rotation"], offset)
            return [rack["position"][i] + delta[i] for i in range(3)]
        if name == "release_retreat":
            anchor = context.setdefault(
                "release_anchor_" + step["object_id"], tuple(state["robot"]["finger_mid_position"])
            )
            return [anchor[i] + step["offset_m"][i] for i in range(3)]
        return super().expert_target(name, state, context, step)

    def expert_condition(self, name, state, context, condition):
        cup = condition.get("object_id")
        peg = condition.get("peg")
        if name == "pickup_ready":
            return state["entities"][cup]["position"][1] >= self.config.pickup_ready_y_m
        if name == "hook_supported":
            return self.evidence(state, cup, peg)["supported"]
        if name == "hook_released":
            return self.evidence(state, cup, peg)["released_stable"]
        if name == "hook_inserted":
            item, rack = state["entities"][cup], state["entities"]["rack"]
            info = self.racks[peg]
            mug_info = self.mug_infos[cup]
            data = threaded_geometry(item, rack, mug_info, info)
            if not data["threaded"]:
                return False
            axis = inverse_rotate(
                item["rotation"], rotate(rack["rotation"], info["target_peg"]["axis"])
            )
            normal = abs(axis[1])
            radius = info["target_peg"]["radius_m"]
            required = (
                mug_info["handle_half_thickness_m"]
                + radius * sqrt(max(0.0, 1.0 - normal * normal))
                + 0.001
            ) / normal
            return info["target_peg"]["length_m"] - data["peg_parameter_m"] >= required
        return super().expert_condition(name, state, context, condition)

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

    def video_labels(self, state):
        first, second = self.feed_order
        y1 = state["entities"][first]["position"][1]
        y2 = state["entities"][second]["position"][1]
        return (
            f"{self.task_id} | t={state['sim_time_s']:.1f}s | belt {self.belt_speed_m_s * 1000:.1f}mm/s | hanging {self.supported_count}/2",
            f"order: {first}({self.cup_variants[first]}, y={y1:.2f}m) -> {second}({self.cup_variants[second]}, y={y2:.2f}m) | deadline y={self.config.departure_y_m:.2f}m",
        )

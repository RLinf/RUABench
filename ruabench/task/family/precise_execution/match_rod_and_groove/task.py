from copy import deepcopy
from dataclasses import dataclass, replace
from functools import partial
from math import cos, isfinite, radians, sin, sqrt

import numpy as np

from ruabench.core.config import as_float
from ruabench.core.language import instruction_template
from ruabench.env.scene.scene_types import DeviceCommand, configured_entities
from ruabench.task.base import TaskResult as TaskResult
from ruabench.task.base import TaskStatus as TaskStatus
from ruabench.task.shared.domain.finish_sampling import choose_finish as choose_finish
from ruabench.task.shared.predicates import measured_bilateral_grasp
from ruabench.task.shared.rules import RuleInstance as RuleInstance
from ruabench.task.shared.rules import RuleTask as RuleTask
from ruabench.task.shared.scoring import (
    ZERO_SCORE_EVENTS,
    EpisodeSettlement,
    ViolationEvent,
    reset_scoring,
    scored_evaluation,
)
from ruabench.task.shared.scoring.score_window import ScoreWindow

__all__ = ["Task", "choose_finish"]

WEIGHTS = {"r1": 15, "r2": 15, "r3": 60, "finish": 10}


PROHIBITED_BYPASSES = ZERO_SCORE_EVENTS


def _force(value):
    return (
        (
            isinstance(value, (int, float, np.integer, np.floating))
            and not isinstance(value, (bool, np.bool_))
        )
        and isfinite(value)
        and value >= 0
    )


def collect_native_progress(task, state, *, initial_support_planes_m=None):
    """Trusted evaluator hook, not a policy-supplied facts interface.

    For the page's 'pick up' milestone, measured bilateral engagement and
    separation from every declared support are required. If a trusted original
    support plane is supplied, the world-space lowest point must also clear it.
    Without that metadata this certifies grip/support separation, not lift
    height or a stable transported grasp. No invented clearance threshold.
    """
    if task.task_id != "W-U17":
        raise ValueError("This reader is for W-U17 only")
    now = state.get("sim_time_s")
    if not _force(now):
        raise ValueError("Native snapshot needs finite nonnegative sim_time_s")
    pairs = RuleInstance.solve(task.instance)
    loss_s = getattr(task, "_substep_loss_s", None)
    after_loss = loss_s is not None and now > loss_s + 1e-9
    target_carriers = {task.carriers[j].entity_id for _, j in pairs}
    target_rods = {f"part{i}" for i, _ in pairs}
    definitions = {entity.entity_id: entity for entity in task.definitions}
    missing, grip_evidence, grasped = [], {}, []
    entities = state.get("entities", {})
    planes = initial_support_planes_m or {}
    for name in sorted(target_rods):
        row = entities.get(name, {})
        contact = row.get("contact_force_n") or {}
        declared = definitions[name].parameters.get("support_contacts", ())
        support = row.get("support_contact_n")
        observed = (
            bool(declared)
            and isinstance(support, dict)
            and all(name in support and _force(support[name]) for name in declared)
        )
        bilateral = measured_bilateral_grasp(row)
        separated = observed and all(support[name] <= 0.01 for name in declared)
        height_passed = True
        plane = planes.get(name)
        lowest = None
        if plane is not None:
            if (
                not isinstance(plane, (int, float, np.integer, np.floating))
                or isinstance(plane, (bool, np.bool_))
            ) or not isfinite(plane):
                raise ValueError("Trusted support planes must be finite world-z values")
            try:
                position, extents = row["position"], row["extents"]
                assert isfinite(position[2]) and isfinite(extents[2]) and extents[2] >= 0
                lowest = position[2] - extents[2]
                height_passed = lowest > plane
            except (KeyError, TypeError, IndexError, AssertionError):
                missing.append(name + ":world_lowest_point")
                height_passed = False
        if not observed:
            missing.append(name + ":declared_support_force_observations")
        if not all(side in contact for side in ("left_finger_n", "right_finger_n")):
            missing.append(name + ":bilateral_finger_forces")
        # Only use a substep observation for the standard support-only rubric.
        # An externally supplied support plane also needs a same-step height.
        grip_time = getattr(task, "_substep_grips", {}).get(name)
        substep_grasp = plane is None and grip_time is not None and grip_time <= now + 1e-9
        if (not after_loss and bilateral and separated and height_passed) or substep_grasp:
            grasped.append(name)
        grip_evidence[name] = {
            "bilateral_native_engagement": bilateral,
            "substep_grasp_and_separation_s": grip_time if substep_grasp else None,
            "declared_supports": list(declared),
            "support_forces_observed": observed,
            "separated_from_declared_supports": separated,
            "height_check": "trusted_support_plane"
            if plane is not None
            else "unavailable_support_separation_only",
            "support_plane_world_z_m": plane,
            "observed_lowest_world_z_m": lowest,
        }
    stable, qualification = [], {}
    for i, j in pairs:
        key = f"part{i}_slot{j}"
        try:
            # Original seated checks identity/length, current lid clearance,
            # envelope, support/contact, release and moving-carrier kinematics.
            current = bool(task.seated(state, f"part{i}", j))
        except (KeyError, TypeError, IndexError):
            current = False
            missing.append(key + ":complete_native_seated_snapshot")
        since = task.since.get(key)
        timed = (
            since is not None
            and _force(since)
            and since <= now
            and now - since >= task.config.required_dwell_s - 1e-8
        )
        completed = key in task.completed
        good = not after_loss and current and timed and completed
        if good:
            stable.append(key)
        qualification[key] = {
            "current_native_seated": current,
            "native_since_s": since,
            "native_completed": completed,
            "required_dwell_s": task.config.required_dwell_s,
            "current_and_native_dwell_complete": good,
        }
    return {
        "target_carriers": sorted(target_carriers),
        "target_rods": sorted(target_rods),
        "revealed_target_carriers": sorted(target_carriers.intersection(task.revealed)),
        "grasped_and_support_separated_rods": grasped,
        "current_stable_pairs": stable,
        "native_grasp_evidence": grip_evidence,
        "native_stability_evidence": qualification,
        "missing_native_inputs": sorted(set(missing)),
        "sim_time_s": now,
    }


@dataclass(frozen=True)
class ViolationCertificate:
    """Evidence supplied by a trusted external guard; this is not a detector."""

    code: str
    source: str = ""
    evidence: str = ""
    confirmed: bool = False
    sim_time_s: float | None = None

    def validate(self, allowed=()):
        if self.code not in PROHIBITED_BYPASSES:
            raise ValueError("Ordinary failure reason is not a prohibited-bypass certificate")
        ViolationEvent(
            code=self.code,
            source=self.source,
            detail=self.evidence,
            confirmed=self.confirmed,
            sim_time_s=self.sim_time_s,
        ).validate(allowed)


class WU17Scorer(EpisodeSettlement):
    """Create a new ledger per reset; only the trusted evaluator calls this."""

    certificate_type = ViolationCertificate

    def __init__(self, episode_id):
        if not isinstance(episode_id, str) or not episode_id.strip():
            raise ValueError("Nonempty episode identity required")
        super().__init__("W-U17", episode_id, WEIGHTS, "finish")
        self.revealed, self.grasped, self.stable = set(), set(), set()
        self.violations = self.confirmed_violations
        self.pending = self.pending_violations
        self.last_progress = None
        self.sources = {}
        self.native_episode_seed = None

    def observe_native(self, task, state, *, episode_id, source, initial_support_planes_m=None):
        if episode_id != self.episode_id:
            raise ValueError("Episode changed: create a new scorer after reset")
        if self.terminal_status is not None or self.violations:
            raise ValueError("Episode already terminal; do not earn post-terminal progress")
        if not isinstance(source, str) or not source.strip():
            raise ValueError("Trusted native observation source required")
        seed = task.episode_seed
        if self.native_episode_seed is not None and seed != self.native_episode_seed:
            raise ValueError("Native task seed changed: create a new scorer after reset")
        self.native_episode_seed = seed
        progress = collect_native_progress(
            task, state, initial_support_planes_m=initial_support_planes_m
        )
        for key, attribute, input_key in [
            ("r1", "revealed", "revealed_target_carriers"),
            ("r2", "grasped", "grasped_and_support_separated_rods"),
        ]:
            before = set(getattr(self, attribute))
            getattr(self, attribute).update(progress[input_key])
            if before != getattr(self, attribute):
                self.sources[key] = source
        current = set(progress["current_stable_pairs"])
        if current != self.stable:
            self.sources["r3"] = source
        self.stable = current  # Current validity revokes, then native dwell restores.
        self.last_progress = progress
        return progress

    def component_points(self):
        return {
            "r1": 5 * len(self.revealed),
            "r2": 5 * len(self.grasped),
            "r3": 20 * len(self.stable),
        }

    def report_fields(self, outcome):
        return {
            "component_modes": {
                "r1": "historical",
                "r2": "historical",
                "r3": "current_reversible",
                "finish": "native_success_only",
            },
            "evidence_sources": dict(self.sources),
            "native_progress": self.last_progress,
            "live_anti_hacking_detector_installed": False,
            "violation_limit": "External trusted certificates only. Ordinary failure, unfamiliar legal strategy or missing intermediate milestones are not hacking.",
        }


class Task(RuleTask):
    score_ledger = WU17Scorer
    task_id = "W-U17"
    subtask_weights = WEIGHTS
    instruction = instruction_template("W-U17")

    config_fields = RuleTask.config_fields | {
        "pickup_yaw_deg",
        "carrier_x_jitter_m",
        "carrier_y_jitter_m",
        "carrier_group_jitter_m",
        "inspection_dwell_s",
        "lid_root_height_m",
        "lid_parking_position_m",
        "lid_overflow_position_m",
        "lid_stack_pitch_m",
        "lid_parking_positions_m",
        "lid_pre_grasp_width_m",
        "lid_pickup_prediction_limit_s",
    }

    def validate_config(self):
        super().validate_config()
        if not 0 < self.config.inspection_dwell_s <= 2:
            raise ValueError("inspection_dwell_s must be in (0, 2]")
        if not 0.005 <= self.config.lid_root_height_m <= 0.1:
            raise ValueError("The lid anchor must match the declared box geometry")
        if not 0 < self.config.get("lid_pre_grasp_width_m", 0.05) <= 0.08:
            raise ValueError("Lid pre-grasp opening must fit the gripper")
        if not 0 <= self.config.get("lid_pickup_prediction_limit_s", 0.15) <= 1:
            raise ValueError("Lid pickup prediction must be in [0, 1] seconds")
        try:
            as_float(
                self.config.lid_stack_pitch_m, "lid_stack_pitch_m", min_value=0.001, max_value=0.1
            )
        except ValueError:
            raise ValueError("Stack spacing requires a finite cover height") from None
        lid = next(
            e
            for e in configured_entities(self.task_id, self.config.entities)
            if e.entity_id == "lid_prototype"
        )
        if "angle_limits_rad" not in lid.parameters:
            parts = lid.parameters["parts"]
            height = max(p["position"][2] + p["half_size"][2] for p in parts) - min(
                p["position"][2] - p["half_size"][2] for p in parts
            )
            if not height - 1e-8 <= self.config.lid_stack_pitch_m <= height + 0.001:
                raise ValueError("Stack spacing must match the declared cover geometry")
        positions = self.config.get("lid_parking_positions_m")
        if positions is not None and (
            len(positions) != 5
            or any(len(p) != 3 or not all(isfinite(v) for v in p) for p in positions)
        ):
            raise ValueError("Five separate covers require five finite parking positions")
        for name in ("lid_parking_position_m", "lid_overflow_position_m"):
            position = getattr(self.config, name)
            if len(position) != 3 or not all(isfinite(v) for v in position):
                raise ValueError(f"{name} requires finite xyz")

    @reset_scoring
    def sample_episode(self, seed):
        self.begin_episode(seed)
        rng = self.rng
        self.instance = RuleInstance.sample(self.config.rule_kind, seed, rng=self.rng)
        rng = self.rng
        declared = []
        for entity in configured_entities(self.task_id, self.config.entities):
            choices = entity.parameters.get("asset_choices")
            if choices:
                if entity.entity_id.startswith("piece_"):
                    entity = choose_finish(entity, rng)
                else:
                    # Retain the original stream's one-option box draws; per-box
                    # finishes use independent streams after the content shuffle.
                    rng.choice(choices[:1])
            declared.append(entity)
        pieces = {
            round(e.parameters["half_size"][0] * 2000): e
            for e in declared
            if e.entity_id.startswith("piece_")
        }
        carriers = {
            round(e.parameters["nominal_length_m"] * 1000): e
            for e in declared
            if e.entity_id.startswith("channel_")
        }
        prototypes = {e.entity_id: e for e in declared}
        output = [
            e
            for e in declared
            if not e.entity_id.startswith(
                ("piece_", "channel_", "lid_prototype", "empty_prototype", "solid_prototype")
            )
        ]
        layout = self.config.layout
        for i, length in enumerate(self.instance["lengths"]):
            yaw = radians(rng.uniform(-self.config.pickup_yaw_deg, self.config.pickup_yaw_deg))
            piece = pieces[round(length * 1000)]
            output.append(
                replace(
                    piece,
                    parameters={
                        **piece.parameters,
                        "initial_orientation_wxyz": (cos(yaw / 2), 0, 0, sin(yaw / 2)),
                        "support_contacts": [
                            *(f"carrier{j}" for j in range(5)),
                            "belt_support",
                            "table_support",
                        ],
                    },
                    entity_id=f"part{i}",
                    position=(
                        layout["object_x_m"]
                        + rng.uniform(
                            -self.config.pickup_jitter_m[0], self.config.pickup_jitter_m[0]
                        ),
                        (i - 1) * layout["object_y_spacing_m"]
                        + rng.uniform(
                            -self.config.pickup_jitter_m[1], self.config.pickup_jitter_m[1]
                        ),
                        layout["object_z_m"],
                    ),
                    prim_path=f"/World/Rules/part{i}",
                )
            )
        group_y = rng.uniform(
            -self.config.carrier_group_jitter_m, self.config.carrier_group_jitter_m
        )
        contents = [
            ("channel", carriers[round(length * 1000)], j)
            for j, length in enumerate(self.instance["channel_lengths"])
        ]
        contents += [
            ("empty", prototypes["empty_prototype"], None),
            ("solid", prototypes["solid_prototype"], None),
        ]
        self.rng.shuffle(contents)
        self.box_contents, by_slot = {}, {}
        rng = self.rng
        for j, (kind, template, slot) in enumerate(contents):
            template = choose_finish(template, rng)
            carrier = replace(
                template,
                entity_id=f"carrier{j}",
                position=(
                    layout["slot_x_m"]
                    + rng.uniform(-self.config.carrier_x_jitter_m, self.config.carrier_x_jitter_m),
                    layout["slot_first_y_m"]
                    + j * layout["slot_spacing_y_m"]
                    + group_y
                    + rng.uniform(-self.config.carrier_y_jitter_m, self.config.carrier_y_jitter_m),
                    layout["slot_z_m"],
                ),
                prim_path=f"/World/Rules/carrier{j}",
            )
            output.append(carrier)
            self.box_contents[carrier.entity_id] = {"kind": kind, "slot": slot}
            if slot is not None:
                by_slot[slot] = carrier
            lid = choose_finish(prototypes["lid_prototype"], rng)
            output.append(
                replace(
                    lid,
                    entity_id=f"lid{j}",
                    prim_path=f"/World/Rules/lid{j}",
                    position=(
                        *carrier.position[:2],
                        carrier.position[2] + self.config.lid_root_height_m,
                    ),
                    parameters={
                        **lid.parameters,
                        "support_contacts": [
                            carrier.entity_id,
                            "table_support",
                            *(f"lid{k}" for k in range(5) if k != j),
                        ],
                    },
                )
            )
        self.definitions = tuple(output)
        self.carriers = [by_slot[j] for j in range(3)]
        self.bindings = [
            dict(entity_id=e.entity_id, offset=[0, 0, 0], half_size=list(e.parameters["half_size"]))
            for e in self.carriers
        ]
        self.sampled = {
            "rule_instance": deepcopy(self.instance),
            "carrier_group_offset_m": group_y,
            "slot_bindings": deepcopy(self.bindings),
            "box_contents": deepcopy(self.box_contents),
            "assets": {
                e.entity_id: dict(
                    position=list(e.position),
                    orientation_wxyz=list(
                        e.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0))
                    ),
                    usd_path=e.parameters["usd_path"],
                )
                for e in output
                if e.role in {"movable", "movable_container"}
            },
        }
        self.since, self.completed, self.accepted, self.current = {}, {}, {}, {}
        self.outcome, self.last_speed = None, None
        self.revealed, self.inspection_since = {}, {}
        self._init_runtime_caches()

    def _init_runtime_caches(self):
        self._substep_loss_s = None
        self._pending_reveals = {}
        self._substep_grips = {}
        self._lid_shapes = {
            e.entity_id: self._lid_shape(e.parameters["parts"])
            for e in self.definitions
            if e.entity_id.startswith("lid")
        }
        self._movable_ids = tuple(
            e.entity_id
            for e in self.definitions
            if e.role in {"movable", "movable_container"}
            and e.entity_id not in self._lid_shapes
            and e.entity_id not in getattr(self, "box_contents", {})
        )
        self._rod_supports = {
            e.entity_id: tuple(e.parameters.get("support_contacts", ()))
            for e in self.definitions
            if e.entity_id.startswith("part")
        }

    @reset_scoring
    def reset(self, context, rng):
        self._init_runtime_caches()
        self.since.clear()
        self.completed.clear()
        self.accepted.clear()
        self.current.clear()
        self.outcome, self.last_speed = None, None
        self.revealed.clear()
        self.inspection_since.clear()
        for entity in self.definitions:
            if entity.role in {"movable", "movable_container"}:
                context.set_initial_pose(
                    entity.entity_id,
                    entity.position,
                    entity.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0)),
                )

    def step_substep_events(self, scene, dt, sim_time_s):
        from ruabench.task.shared.substep_guards import check_substep_min_z

        if self._substep_loss_s is not None or self.outcome is not None:
            return
        # Native update sees the pre-step lid pose. A newly completed inspection
        # becomes visible to scoring one physics step after that pose.
        for name, when in self._pending_reveals.items():
            self.revealed.setdefault(name, when)
        self._pending_reveals.clear()
        if check_substep_min_z(scene, self._movable_ids, 0.65, dt) is not None:
            self._substep_loss_s = sim_time_s
        departed = False
        if self._lid_shapes:
            # Reuse the poses for both drop detection and the uninterrupted
            # inspection clock. All geometry comparisons share one world frame.
            floor = scene.loader.offset[2] + 0.65
            lids = []
            for name, shape in self._lid_shapes.items():
                pos, _, rotation, _, _ = scene.get(name).read_substep_kinematics(dt)
                if pos[2] < floor:
                    self._substep_loss_s = sim_time_s
                lids.append(self._lid_bounds(pos, rotation, shape))
            for name in self.box_contents:
                pos, _, rotation, _, _ = scene.get(name).read_substep_kinematics(dt)
                if pos[2] < floor:
                    self._substep_loss_s = sim_time_s
                clear = self._opening_clear(pos, rotation, lids)
                self._observe_clearance(name, clear, sim_time_s, pending=True)
                departed |= self._slot_departed(name, pos[1] - scene.loader.offset[1])
        if self._substep_loss_s is None:
            if departed:
                self.evaluate(self._read_seats(scene, dt, sim_time_s))
            elif self.revealed:
                self._observe_seats(scene, dt, sim_time_s)
        # A transported grasp needs bilateral force and separation in the same
        # physics step. Independent peaks across 50 ms do not establish either.
        for name, supports in self._rod_supports.items():
            if name in self._substep_grips or not supports:
                continue
            obj = scene.get(name)
            force = obj.read_substep_contact_force() or {}
            if "by_link_n" in force:
                continue
            left = force.get("left_finger_n", 0.0)
            right = force.get("right_finger_n", 0.0)
            if not (isfinite(left) and isfinite(right) and left > 0.1 and right > 0.1):
                continue
            if all(
                s in obj.support_names and 0 <= obj.read_substep_support_contact(s) <= 0.01
                for s in supports
            ):
                self._substep_grips[name] = sim_time_s

    def begin_score_window(self, length):
        if self._substep_loss_s is not None or self.outcome is not None:
            return None
        names = tuple(dict.fromkeys((*self._movable_ids, *self.box_contents, *self._lid_shapes)))
        rods = tuple(
            name
            for name, supports in self._rod_supports.items()
            if supports and name not in self._substep_grips
        )
        seats = tuple(RuleInstance.solve(self.instance))
        return ScoreWindow(
            self,
            length,
            lambda scene, dt, now: self._read_u17_step(scene, dt, now, names, rods, seats),
            self._u17_window,
        )

    def _read_u17_step(self, scene, dt, now, names, rods, seats):
        frame = {
            "state": scene.read_substep_state(names, dt, now),
            "grips": {},
            "seat_support": {},
        }
        for name in rods:
            obj = scene.get(name)
            force = obj.read_substep_contact_force() or {}
            values = None
            if "by_link_n" not in force:
                values = {
                    support: (
                        obj.read_substep_support_contact(support)
                        if support in obj.support_names
                        else None
                    )
                    for support in self._rod_supports[name]
                }
            frame["grips"][name] = (force, values)
        for i, j in seats:
            name, carrier_id = f"part{i}", self.carriers[j].entity_id
            obj = scene.get(name)
            frame["seat_support"][name, carrier_id] = obj.read_substep_support_contact(carrier_id)
        return frame

    @staticmethod
    def _seat_support_value(frame, name, carrier_id):
        return frame["seat_support"][name, carrier_id]

    @staticmethod
    def _seat_pair_state(frame, now, name, carrier_id):
        entities = frame["state"]["entities"]
        return {
            "sim_time_s": now,
            "entities": {name: entities[name], carrier_id: entities[carrier_id]},
        }

    @staticmethod
    def _seat_all_state(frame):
        return frame["state"]

    def _u17_window(self, frames, dt):
        # Replay the original per-substep order against captured observations.
        for frame in frames:
            if self._substep_loss_s is not None or self.outcome is not None:
                break
            entities = frame["state"]["entities"]
            now = frame["state"]["sim_time_s"]
            # Native update sees the pre-step lid pose. A newly completed inspection
            # becomes visible to scoring one physics step after that pose.
            for name, when in self._pending_reveals.items():
                self.revealed.setdefault(name, when)
            self._pending_reveals.clear()
            for name in self._movable_ids:
                if entities[name]["position"][2] < 0.65:
                    self._substep_loss_s = now
                    break
            departed = False
            if self._lid_shapes:
                lids = []
                for name, shape in self._lid_shapes.items():
                    pos, rotation = entities[name]["position"], entities[name]["rotation"]
                    if pos[2] < 0.65:
                        self._substep_loss_s = now
                    lids.append(self._lid_bounds(pos, rotation, shape))
                for name in self.box_contents:
                    pos, rotation = entities[name]["position"], entities[name]["rotation"]
                    if pos[2] < 0.65:
                        self._substep_loss_s = now
                    clear = self._opening_clear(pos, rotation, lids)
                    self._observe_clearance(name, clear, now, pending=True)
                    departed |= self._slot_departed(name, pos[1])
            if self._substep_loss_s is None and departed:
                self.evaluate(frame["state"])
            elif self.revealed and self._substep_loss_s is None:
                self._advance_seats(
                    now,
                    partial(self._seat_support_value, frame),
                    partial(self._seat_pair_state, frame, now),
                    partial(self._seat_all_state, frame),
                )
            # A transported grasp needs bilateral force and separation in the same
            # physics step. Independent peaks across 50 ms do not establish either.
            for name, supports in self._rod_supports.items():
                if name in self._substep_grips or not supports:
                    continue
                entry = frame["grips"].get(name)
                if entry is None:
                    continue
                force, values = entry
                if "by_link_n" in force:
                    continue
                left = force.get("left_finger_n", 0.0)
                right = force.get("right_finger_n", 0.0)
                if not (isfinite(left) and isfinite(right) and left > 0.1 and right > 0.1):
                    continue
                if all(
                    values.get(support) is not None and 0 <= values[support] <= 0.01
                    for support in supports
                ):
                    self._substep_grips[name] = now

    def _slot_departed(self, name, y):
        slot = self.box_contents[name].get("slot")
        return slot is not None and slot not in self.accepted and y > self.config.departure_y_m

    def _read_seats(self, scene, dt, now):
        return scene.read_substep_state(
            (*self._movable_ids, *self.box_contents, *self._lid_shapes), dt, now
        )

    def _observe_seats(self, scene, dt, now):
        self._advance_seats(
            now,
            lambda name, carrier_id: scene.get(name).read_substep_support_contact(carrier_id),
            lambda name, carrier_id: scene.read_substep_state((name, carrier_id), dt, now),
            lambda: self._read_seats(scene, dt, now),
        )

    def _advance_seats(self, now, support_contact, read_pair, read_all):
        # Use this step's opening check. Read both bodies only for an active
        # hold or a new contact with the matching carrier.
        stable = 0
        for i, j in RuleInstance.solve(self.instance):
            name, key = f"part{i}", f"part{i}_slot{j}"
            carrier_id = self.carriers[j].entity_id
            if carrier_id not in self.revealed or carrier_id not in self.inspection_since:
                self.since.pop(key, None)
                continue
            if key not in self.since and support_contact(name, carrier_id) <= 0.01:
                continue
            state = read_pair(name, carrier_id)
            if self._seated_in_open_channel(state, name, j):
                since = self.since.setdefault(key, now)
                if now - since >= self.config.required_dwell_s - 1e-8:
                    stable += 1
            else:
                self.since.pop(key, None)
        if stable == 3:
            self.evaluate(read_all())

    def _observe_clearance(self, name, clear, now, *, pending=False):
        if clear:
            since = self.inspection_since.setdefault(name, now)
            if now - since >= self.config.inspection_dwell_s - 1e-8:
                reveals = self._pending_reveals if pending else self.revealed
                reveals.setdefault(name, now)
        else:
            self.inspection_since.pop(name, None)

    def update(self, state, dt):
        now = state["sim_time_s"]
        if self._substep_loss_s is None or now <= self._substep_loss_s + 1e-9:
            for name in self.box_contents:
                self._observe_clearance(name, self.lid_clear(state, name), now)
        speed = (
            self.config.carrier_speed_m_s if state["sim_time_s"] >= self.config.start_after_s else 0
        )
        if speed == self.last_speed:
            return ()
        self.last_speed = speed
        return (DeviceCommand("conveyor", speed),)

    @staticmethod
    def _lid_shape(parts):
        lower = [min(p["position"][i] - p["half_size"][i] for p in parts) for i in range(3)]
        upper = [max(p["position"][i] + p["half_size"][i] for p in parts) for i in range(3)]
        half = [(upper[i] - lower[i]) / 2 for i in range(3)]
        offset = [(upper[i] + lower[i]) / 2 for i in range(3)]
        return half, offset

    @staticmethod
    def _lid_bounds(position, rotation, shape):
        half, offset = shape
        center = [position[a] + sum(rotation[a][b] * offset[b] for b in range(3)) for a in range(3)]
        extent = [sum(abs(rotation[a][b]) * half[b] for b in range(3)) for a in range(3)]
        return center, extent

    @staticmethod
    def _opening_clear(position, rotation, lids):
        if rotation[2][2] < 0.98:
            return False
        for center, extent in lids:
            # Require a clear top opening, not merely a lid hovering above it.
            if center[2] + extent[2] < position[2]:
                continue
            if all(abs(center[k] - position[k]) < extent[k] + (0.1, 0.072)[k] for k in (0, 1)):
                return False
        return True

    def lid_clear(self, state, carrier_id):
        entities = state["entities"]
        box = entities[carrier_id]
        lids = (
            self._lid_bounds(entities[name]["position"], entities[name]["rotation"], shape)
            for name, shape in self._lid_shapes.items()
        )
        return self._opening_clear(box["position"], box["rotation"], lids)

    def seated(self, state, item_id, j):
        i = int(item_id.removeprefix("part"))
        if not RuleInstance.accepts_item(self.instance, i, j):
            return False
        carrier_id = self.carriers[j].entity_id
        if carrier_id not in self.revealed or not self.lid_clear(state, carrier_id):
            return False
        return self._seated_in_open_channel(state, item_id, j)

    def _seated_in_open_channel(self, state, item_id, j):
        carrier_id = self.carriers[j].entity_id
        obj, carrier = state["entities"][item_id], state["entities"][carrier_id]
        rotation = carrier["rotation"]
        delta = [obj["position"][k] - carrier["position"][k] for k in range(3)]
        local = [sum(rotation[k][axis] * delta[k] for k in range(3)) for axis in range(3)]
        relative = [
            [sum(rotation[k][a] * obj["rotation"][k][b] for k in range(3)) for b in range(3)]
            for a in range(3)
        ]
        extents = [
            sum(abs(relative[a][b]) * obj["half_size"][b] for b in range(3)) for a in range(3)
        ]
        params = self.carriers[j].parameters
        force = obj.get("contact_force_n") or {}
        return (
            all(
                abs(local[k]) + extents[k] <= params["channel_half_size"][k] + 0.0005
                for k in (0, 1)
            )
            and abs(local[2] - extents[2] - params["support_height_m"]) < 0.003
            and rotation[2][2] > 0.98
            and abs(relative[0][0]) > 0.98
            and (carrier.get("contact_force_n") or {}).get("robot_n", float("inf")) < 0.001
            and carrier.get("support_contact_n", {}).get("belt_support", 0) > 0.01
            and abs(carrier["velocity"][1] - self.config.carrier_speed_m_s) < 0.002
            and obj.get("support_contact_n", {}).get(carrier_id, 0) > 0.01
            and all(
                force.get(name, default) < 0.001
                for name, default in (
                    ("robot_n", float("inf")),
                    ("left_finger_n", 0),
                    ("right_finger_n", 0),
                )
            )
            and sqrt(sum((obj["velocity"][k] - carrier["velocity"][k]) ** 2 for k in range(3)))
            < 0.05
        )

    @scored_evaluation
    def evaluate(self, state):
        if self.outcome is not None:
            return self.outcome
        now = state["sim_time_s"]
        if getattr(self, "_substep_loss_s", None) is not None or any(
            state["entities"][e.entity_id]["position"][2] < 0.65
            for e in self.definitions
            if e.role in {"movable", "movable_container"}
        ):
            self.outcome = TaskResult(TaskStatus.FAILURE, "object_lost")
            return self.outcome
        stable = {}
        for i, j in RuleInstance.solve(self.instance):
            key = f"part{i}_slot{j}"
            good = self.seated(state, f"part{i}", j)
            self.current[key] = good
            if good:
                since = self.since.setdefault(key, now)
                if now - since >= self.config.required_dwell_s - 1e-8:
                    stable[j] = i
                    self.completed.setdefault(key, now)
            else:
                self.since.pop(key, None)
            if (
                state["entities"][self.carriers[j].entity_id]["position"][1]
                > self.config.departure_y_m
                and j not in self.accepted
            ):
                if j not in stable:
                    self.outcome = TaskResult(TaskStatus.FAILURE, "missed_window")
                    return self.outcome
                self.accepted[j] = now
        if len(stable) == 3:
            placements = []
            for i, j in RuleInstance.solve(self.instance):
                carrier_id = self.carriers[j].entity_id
                obj, carrier = state["entities"][f"part{i}"], state["entities"][carrier_id]
                placements.append(
                    dict(
                        object_id=f"part{i}",
                        carrier_id=carrier_id,
                        length_m=self.instance["lengths"][i],
                        object_position=list(obj["position"]),
                        carrier_position=list(carrier["position"]),
                        support_n=obj["support_contact_n"][carrier_id],
                        carrier_belt_support_n=carrier["support_contact_n"]["belt_support"],
                        object_robot_contact_n=obj["contact_force_n"]["robot_n"],
                        carrier_robot_contact_n=carrier["contact_force_n"]["robot_n"],
                        carrier_speed_m_s=carrier["velocity"][1],
                    )
                )
            self.outcome = TaskResult(
                TaskStatus.SUCCESS,
                "length_pieces_seated_in_moving_channels",
                metrics={
                    "stable_channels": 3,
                    "placements": placements,
                    "inspected_boxes": len(self.revealed),
                },
            )
        return self.outcome or TaskResult(
            TaskStatus.RUNNING,
            metrics={"stable_channels": len(stable), "inspected_boxes": len(self.revealed)},
        )

    def state_fields(self):
        fields = super().state_fields()
        fields["rule"]["channel_lengths"] = [
            length if self.carriers[j].entity_id in self.revealed else None
            for j, length in enumerate(self.instance["channel_lengths"])
        ]
        fields["inspection"] = {
            "revealed_boxes": {
                name: {**self.box_contents[name], "time_s": when}
                for name, when in self.revealed.items()
            }
        }
        return fields

"""Experimental long-horizon tasks using continuous source-task processes."""

from dataclasses import replace
from itertools import product
from math import floor, isfinite
from pathlib import Path
from typing import NamedTuple

import numpy as np
from omegaconf import OmegaConf

from ruabench.core.language import instruction_template
from ruabench.task.base import TaskResult, TaskStatus
from ruabench.task.family.long_horizon_planning.pack_and_ship_carton.task import (
    CartonShipTask,
    ScoredCartonShipTask,
)
from ruabench.task.family.long_horizon_planning.pack_and_ship_carton.task import (
    containment_vertices as _containment_vertices,
)
from ruabench.task.family.motion_prediction.clear_track.task import TrackClearTask
from ruabench.task.shared.composition import merge_scene, source_config
from ruabench.task.shared.predicates import supported
from ruabench.task.shared.scoring import weighted_score
from ruabench.task.shared.scoring.score_window import ScoreWindow


class _ShipmentStep(NamedTuple):
    """Before the lap ends, missing tray support only needs a tray position."""

    tray_y: float | None = None
    state: dict | None = None
    drop: str | None = None


class _RecoveryTrack(TrackClearTask):
    _lap_requires_clearance = False

    def reset_state(self):
        super().reset_state()
        self.recovery_complete = False
        self._previous_wheel_support = False

    def _patrol_read_ids(self):
        return ("track", *self.low_ids, *self.carton._substep_read_ids())

    def _update_travel(self, state, step, valid):
        valid = valid and TrackPackTask._released(state["entities"]["cart"])
        supported_now = self._wheels_supported(state)
        if not valid:
            self.travel = 0.0
        elif supported_now and self._previous_wheel_support:
            self.travel = max(0.0, self.travel + step)
        self._previous_wheel_support = supported_now

    def _apply_substep_wheel_gap(self):
        super()._apply_substep_wheel_gap()
        # A landing after a missed substep cannot earn the displacement.
        self._previous_wheel_support = False

    def low_obstacles_in_place(self, state):
        cache = getattr(self, "_tick_low_cache", None)
        if cache is not None:
            memo_key = (state.get("sim_time_s"), id(state))
            if cache[0] == memo_key and cache[1] is not None:
                return cache[1]
        result = all(
            (
                TrackPackTask._finite_body(state["entities"][name])
                and supported(state, name, "track", radius=self._track_radius + 0.05, height=0.04)
                and TrackPackTask._released(state["entities"][name])
                and isfinite(state["entities"][name].get("support_contact_n", {}).get("track", 0))
            )
            or self.carton.low_inside_carton(name, state)
            or self.low_obstacle_on_table(state, name)
            for name in self.low_ids
        )
        if cache is not None and cache[0] == (state.get("sim_time_s"), id(state)):
            self._tick_low_cache = (cache[0], result)
        return result

    def recovered(self, state, name):
        return self.carton.cargo_inside(name, state)

    def obstacle_contact(self, state):
        if super().obstacle_contact(state):
            return True
        # Extra props are collision hazards, never recovery/packing targets.
        names = getattr(self, "background_collision_ids", ())
        entities = state["entities"]
        for part in ("cart", "wheel0", "wheel1", "wheel2", "wheel3"):
            inst_forces = entities[part].get("support_contact_n", {})
            peak_forces = entities[part].get("support_contact_peak_n") or inst_forces
            if any(
                max(inst_forces.get(name, 0), peak_forces.get(name, 0)) > 0.02 for name in names
            ):
                return True
        return False

    def cleared(self, state):
        return self.recovery_complete

    def update(self, state, dt):
        # Recovery is a completed step, not a requirement to keep loose cargo
        # motionless during shipping. Final carton containment remains live.
        self.recovery_complete |= all(self.recovered(state, name) for name in self.remove_ids)
        return super().update(state, dt)

    def placement_intact(self, state):
        # The combined task receives cargo in the carton, not the retired bin.
        # Preserve the source contact-gap guards for release and motion. Low
        # placement stays live: a contact gap must not forgive unsafe placement.
        if not self.low_obstacles_in_place(state):
            return False
        for name in self.obstacle_ids:
            obj = state["entities"][name]
            forces = obj.get("contact_force_n") or {}
            if (
                obj.get("grasped", False)
                or max(forces.get("left_finger_n", 0), forces.get("right_finger_n", 0)) >= 0.08
            ):
                return False
            if name not in self.low_ids and not self.carton.cargo_inside(name, state):
                return False
        return True


class TrackPackTask(ScoredCartonShipTask):
    config_fields = ScoredCartonShipTask.config_fields | {"refresh_batched_wrench_pose"}
    run_to_task_terminal = True
    evaluate_before_state_fields = True
    terminal = None
    _substep_complete = False
    _substep_success = False
    _substep_failure_seen = False
    _missed_shipment = False
    _success_armed = False
    shipment_complete = False
    subtask_weights = {
        "packed": 40,
        "low_safe": 10,
        "patrol": 20,
        "closed": 10,
        "shipped": 10,
        "finish": 10,
    }
    task_id = "TRACK-PACK-01"
    instruction = instruction_template("TRACK-PACK-01")

    def __init__(self, config):
        self.track_config = source_config("TRACK-CLEAR-01")
        self.track_config.center_xy_m = [-0.46, -0.49]
        for entity in self.track_config.entities:
            if entity.entity_id not in {"panda", "table_support", "recovery"}:
                entity.position = [
                    entity.position[0] - 0.46,
                    entity.position[1] - 0.49,
                    entity.position[2],
                ]
        self.track_config.timeout_s = config.timeout_s
        self.track = _RecoveryTrack(self.track_config)
        super().__init__(config)

    def sample_pickup_poses(self, rng):
        # TRACK-CLEAR already checked the rail layout, including resting poses.
        # The parent initializes containment below; the complete source poses
        # are restored after it returns. Do not resample an unused pickup layout.
        return {
            entity.entity_id: (entity.position, 0.0)
            for entity in self.definitions
            if entity.entity_id in self.cargo_ids
        }

    def sample_episode(self, seed):
        from copy import deepcopy
        from random import Random

        # Keep eight physical obstacles, not eight candidates with some removed.
        # Unselected tall candidates become ordinary low obstacles using the
        # source task's existing low-object assets and unchanged pass clearance.
        original_track = self.track.config
        current = deepcopy(self.track_config)
        rng = Random(seed + 30501)
        high_ids = rng.sample(list(current.obstacle_placement.obstacle_ids[:5]), rng.randint(3, 4))
        by_id = {e.entity_id: e for e in current.entities}
        lows = [by_id[n] for n in current.obstacle_placement.obstacle_ids[5:]]
        replacements = {}
        for name in current.obstacle_placement.obstacle_ids[:5]:
            if name not in high_ids:
                low = deepcopy(rng.choice(lows))
                low.entity_id = name
                if "prim_path" in by_id[name]:
                    low.prim_path = by_id[name].prim_path
                else:
                    low.pop("prim_path", None)
                replacements[name] = low
        current.entities = [replacements.get(e.entity_id, e) for e in current.entities]
        current.obstacle_placement.high_count_range = None
        # A source recovery slot belongs to a tall object. After replacing that
        # object with a low obstacle, retaining its slot would invalidate the
        # source sampler even though the composite never uses the recovery bin.
        if "recovery_reserved_offsets_m" in current:
            current.recovery_reserved_offsets_m = {
                name: offset
                for name, offset in current.recovery_reserved_offsets_m.items()
                if name in high_ids
            }
        self.track.config = current
        try:
            self.track.sample_episode(seed)
        finally:
            self.track.config = original_track
        # Track assets use authored source frames, including centred and tilted
        # meshes. The carton's legacy box fallback assumes a bottom-origin box.
        # Reference the same physical models with measured containment data.
        geometry = {}
        for entity in self.track.definitions:
            if entity.entity_id in self.track.obstacle_ids:
                source = Path(entity.parameters["usd_path"]).parent
                target = source.parent / (source.name + "_packing")
                if not (target / "containment.npz").is_file():
                    raise FileNotFoundError(f"Missing measured track packing geometry: {target}")
                geometry[entity.entity_id] = {
                    "usd_path": str(target / "asset.usd"),
                    "containment_geometry": "containment.npz",
                }
        train_solver = {
            "solver_position_iteration_count": 4,
            "solver_velocity_iteration_count": 1,
        }
        physics = {
            e.entity_id: train_solver
            for e in self.track.definitions
            if e.entity_id.startswith("wheel")
        }
        physics["track"] = {"disable_visual_mesh_colliders": True}
        physics["cart"] = {**train_solver, "simplify_convex_collider": True}
        for name in self.track.obstacle_ids:
            physics[name] = {
                "solver_position_iteration_count": 2,
                "solver_velocity_iteration_count": 1,
                "simplify_convex_collider": True,
            }
        self.track.definitions = tuple(
            replace(
                e,
                parameters={
                    **e.parameters,
                    **geometry.get(e.entity_id, {}),
                    **physics.get(e.entity_id, {}),
                    **(
                        {
                            "rigid_properties": {
                                **(e.parameters.get("rigid_properties") or {}),
                                **physics[e.entity_id]["rigid_properties"],
                            }
                        }
                        if "rigid_properties" in physics.get(e.entity_id, {})
                        else {}
                    ),
                    "support_contacts": list(
                        dict.fromkeys(
                            [
                                *[
                                    n
                                    for n in e.parameters.get("support_contacts", [])
                                    if n != "recovery"
                                ],
                                *(
                                    [
                                        "base",
                                        *(n for n in self.track.obstacle_ids if n != e.entity_id),
                                    ]
                                    if e.entity_id in self.track.obstacle_ids
                                    else []
                                ),
                            ]
                        )
                    ),
                },
            )
            if e.entity_id in physics or "support_contacts" in e.parameters
            else e
            for e in self.track.definitions
        )
        source = {e.entity_id: e for e in self.track.definitions}
        config = OmegaConf.create(OmegaConf.to_container(self.config, resolve=True))
        old_cargo = set(config.packing.object_ids)
        config.entities = [e for e in config.entities if e.entity_id not in old_cargo]
        config.entities.extend(
            [
                dict(
                    entity_id=n,
                    role=source[n].role,
                    asset_id=source[n].asset_id,
                    position=list(source[n].position),
                    parameters=dict(source[n].parameters),
                    prim_path=source[n].prim_path,
                )
                for n in self.track.remove_ids
            ]
        )
        config.packing.object_ids = list(self.track.remove_ids)
        config.packing.pop("pickup_region_xy_m", None)
        original = self.config
        self.config = config
        try:
            super().sample_episode(seed)
        finally:
            self.config = original
        # Cargo starts on the rail, not in the carton task's pickup region.
        self.definitions = tuple(
            source[e.entity_id] if e.entity_id in self.cargo_ids else e for e in self.definitions
        )
        self.parts.update({n: source[n] for n in self.track.obstacle_ids})
        # Optional low objects need the same authored-root mesh geometry, but
        # never join cargo_ids, packing slots or the mandatory high-object score.
        for name in self.track.low_ids:
            path = Path(source[name].parameters["usd_path"]).parent / "containment.npz"
            points = _containment_vertices(str(path), path.stat().st_mtime_ns)
            self.cargo_corners[name] = points
            self.cargo_bounds[name] = np.asarray(tuple(product(*zip(points.min(0), points.max(0)))))
        inside = self.parts["base"].parameters["interior_half_size"]
        slots = {}
        for i, name in enumerate(self.cargo_ids):
            half = source[name].parameters["half_size"]
            x = (-1 if i % 2 == 0 else 1) * inside[0] / 2
            y = (-1 if i < 2 else 1) * inside[1] / 2
            if half[0] + 0.008 > inside[0] / 2 or half[1] + 0.008 > inside[1] / 2:
                raise ValueError(f"track obstacle cannot fit a separated carton slot: {name}")
            slots[name] = [x, y, 0]
        self.packing.slots_local_m = slots
        self.packing.slot_yaw_rad = {name: 0 for name in self.cargo_ids}
        self.track.carton = self
        self._reset_composite()
        self.sampled["track"] = self.track.sampled
        self.sampled["cargo_initial_poses"] = {
            name: {
                "position_m": source[name].position,
                "orientation_wxyz": source[name].parameters.get(
                    "initial_orientation_wxyz", (1, 0, 0, 0)
                ),
            }
            for name in self.cargo_ids
        }

    def build_scene(self, builder):
        primary = tuple(
            replace(e, parameters={**e.parameters, "robot_contact": True})
            if e.entity_id in {*self.cargo_ids, *self.corners}
            else e
            for e in self.definitions
        )
        secondary = [
            replace(e, parameters={**e.parameters, "robot_contact": True})
            if e.entity_id in {*self.track.low_ids, "cart"}
            else e
            for e in self.track.definitions
            if e.entity_id != "recovery"
        ]
        merge_scene(
            builder,
            primary,
            secondary,
            {"panda", "table_support", *self.cargo_ids},
        )

    def reset(self, context, rng):
        self.track.reset(context, rng)
        super().reset(context, rng)
        self._reset_composite()

    def scene_spec(self):
        scene = super().scene_spec()
        names = tuple(
            row["entity_id"]
            for row in scene.sampled.get("background_clutter", {}).get("objects", ())
        )
        self.track.background_collision_ids = names
        if self.config.get("refresh_batched_wrench_pose", False):
            wrench_bodies = {"cart", *self.corners}
            scene = replace(
                scene,
                entities=tuple(
                    replace(e, parameters={**e.parameters, "refresh_batched_wrench_pose": True})
                    if e.entity_id in wrench_bodies
                    else e
                    for e in scene.entities
                ),
            )
        # Background sampling occurs after build_scene, so wire the train's
        # measured contact filters only after those final entities exist.
        entities = tuple(
            replace(
                e,
                parameters={
                    **e.parameters,
                    "support_contacts": list(
                        dict.fromkeys((*e.parameters.get("support_contacts", ()), *names))
                    ),
                },
            )
            if e.entity_id in {"cart", "wheel0", "wheel1", "wheel2", "wheel3"}
            else e
            for e in scene.entities
        )
        return replace(scene, entities=entities)

    def _reset_composite(self):
        self.track_complete = False
        self.shipment_complete = False
        self._patrol_points = 0
        self._last_score_parts = dict.fromkeys(self.subtask_weights, 0)
        self.terminal = None
        self._last_eval = None
        self._substep_complete = False
        self._substep_success = False
        self._success_armed = False
        self._substep_failure_seen = False
        self._missed_shipment = False

    def subtask_scores(self):
        return dict(self._last_score_parts)

    @staticmethod
    def _released(body):
        force = (body.get("contact_force_n") or {}).get("robot_n", float("nan"))
        return body.get("grasped") is False and isfinite(force) and 0 <= force < 0.05

    @staticmethod
    def _finite_body(body):
        pos = body.get("position")
        vel = body.get("velocity")
        rot = body.get("rotation")
        if pos is None or vel is None or rot is None:
            return False
        if isinstance(pos, np.ndarray) and pos.shape != (3,):
            return False
        if isinstance(vel, np.ndarray) and vel.shape != (3,):
            return False
        if isinstance(rot, np.ndarray) and rot.shape != (3, 3):
            return False
        try:
            if len(pos) != 3 or len(vel) != 3 or len(rot) != 3:
                return False
            if not (
                isfinite(pos[0])
                and isfinite(pos[1])
                and isfinite(pos[2])
                and isfinite(vel[0])
                and isfinite(vel[1])
                and isfinite(vel[2])
            ):
                return False
            r0, r1, r2 = rot[0], rot[1], rot[2]
            return (
                len(r0) == 3
                and len(r1) == 3
                and len(r2) == 3
                and isfinite(r0[0])
                and isfinite(r0[1])
                and isfinite(r0[2])
                and isfinite(r1[0])
                and isfinite(r1[1])
                and isfinite(r1[2])
                and isfinite(r2[0])
                and isfinite(r2[1])
                and isfinite(r2[2])
            )
        except (TypeError, ValueError):
            return False

    def _cargo_inside_uncached(self, name, state, *, released=True, check_velocity=True):
        entities = state["entities"]
        # The immutable episode list is the original set of high obstacles.
        if name not in self.cargo_ids or not all(
            self._finite_body(entities[n]) for n in ("base", name)
        ):
            return False
        if released and not self._released(entities[name]):
            return False
        return super().cargo_inside(name, state, released=released, check_velocity=check_velocity)

    def cargo_inside(self, name, state, *, released=True, check_velocity=True):
        cache = getattr(self, "_tick_cargo_cache", None)
        if cache is not None and cache[0] == (state.get("sim_time_s"), id(state)):
            key = (name, released, check_velocity)
            if key in cache[1]:
                return cache[1][key]
            result = self._cargo_inside_uncached(
                name, state, released=released, check_velocity=check_velocity
            )
            cache[1][key] = result
            return result
        return self._cargo_inside_uncached(
            name, state, released=released, check_velocity=check_velocity
        )

    def low_inside_carton(self, name, state):
        """Accept optional lows only with current containment and rooted support.

        A low object may rest on other contained obstacles. Each link needs a
        measured upward contact, so wall contact, free flight and unrooted cycles
        cannot substitute for support by the carton.
        """
        if name not in self.track.low_ids:
            return False
        entities = state["entities"]
        base = entities["base"]
        if not self._finite_body(base):
            return False
        eligible = {
            n
            for n in self.track.obstacle_ids
            if n in self.cargo_corners
            and self._finite_body(entities[n])
            and self._released(entities[n])
            and CartonShipTask.cargo_inside(self, n, state)
        }
        if name not in eligible:
            return False
        # Positive force along the carton's up axis is actual load-bearing
        # evidence. Scalar contact magnitude alone also includes side impacts.
        up = np.asarray(base["rotation"], dtype=float)[:, 2]
        heights = {}
        for n in eligible:
            item = entities[n]
            points = self.cargo_corners[n] @ np.asarray(item["rotation"]).T + item["position"]
            z = points @ up
            heights[n] = (float(z.min()), float(z.max()))
        floor = (
            float(np.dot(base["position"], up)) + self.parts["base"].parameters["support_height_m"]
        )
        heights["base"] = (floor, floor)
        rooted = {"base"}
        remaining = set(eligible)
        while remaining:
            newly_supported = set()
            for n in remaining:
                item = entities[n]
                for target in rooted:
                    magnitude = item.get("support_contact_n", {}).get(target, 0)
                    force = np.asarray(
                        item.get("support_contact_force_w", {}).get(target, ()), dtype=float
                    )
                    if (
                        isfinite(magnitude)
                        and magnitude > 0.001
                        and force.shape == (3,)
                        and np.isfinite(force).all()
                        and np.dot(force, up) > 0.001
                        # Reject stale sensor reports after lifting away; allow
                        # real ledge support below a non-flat object's top.
                        and heights[n][0] <= heights[target][1] + 0.003
                    ):
                        newly_supported.add(n)
                        break
            if name in newly_supported:
                return True
            if not newly_supported:
                break
            rooted.update(newly_supported)
            remaining.difference_update(newly_supported)
        return False

    def loaded(self, state):
        entities = state["entities"]
        if not all(self._finite_body(entities[n]) for n in (*self.corners, "tray")):
            return False
        if not all(self._released(entities[n]) for n in self.corners):
            return False
        return super().loaded(state)

    def update(self, state, dt):
        memo_key = (state.get("sim_time_s"), id(state))
        self._tick_cargo_cache = (memo_key, {})
        self.track._tick_low_cache = (memo_key, None)
        try:
            commands = (*self.track.update(state, dt), *CartonShipTask.update(self, state, dt))
            self.evaluate(state)
            return commands
        finally:
            self._tick_cargo_cache = None
            self.track._tick_low_cache = None

    def step_substep_forces(self, scene, dt):
        self.track.step_substep_forces(scene, dt)
        CartonShipTask.step_substep_forces(self, scene, dt)

    def step_substep_events(self, scene, dt, sim_time_s):
        if self.terminal is None:
            self._reduce_pack_window((self._capture_pack_frame(scene, dt, sim_time_s),), dt)

    def begin_score_window(self, length):
        if getattr(self, "terminal", None) is not None:
            return None
        return ScoreWindow(self, length, self._capture_pack_frame, self._reduce_pack_window)

    def _capture_pack_frame(self, scene, dt, now):
        frame = self.track._capture_track_frame(scene, dt, now)
        if frame.state is not None:
            # Once the lap is complete, the composite evaluator needs one
            # simultaneous snapshot of the train, obstacles and carton.
            self._add_link_velocities(scene, frame.state)
            return frame, None
        return frame, self._capture_shipment(scene, dt, now)

    def _capture_shipment(self, scene, dt, now):
        from ruabench.task.shared.substep_guards import check_substep_min_z, substep_local_position

        if getattr(self, "_drop_ids", ()):
            hit = check_substep_min_z(scene, self._drop_ids, 0.6, dt)
            if hit is not None:
                return _ShipmentStep(drop=self._drop_reason(hit))
        if not hasattr(scene, "read_substep_state"):
            return None
        base = (getattr(scene, "objects", None) or {}).get("base")
        if getattr(base, "body", None) is not None and hasattr(base, "read_substep_contacts"):
            _, support = base.read_substep_contacts(getattr(scene, "_substep_robot_contacts", None))
            if not any(support.get("tray", ())):
                tray = substep_local_position(scene, "tray", dt)
                return _ShipmentStep(tray_y=tray[1] if tray is not None else None)
        _, state = self._observe_shipment(scene, dt, now)
        return _ShipmentStep(state["entities"]["tray"]["position"][1], state)

    def _reduce_pack_window(self, frames, dt):
        for frame, shipment in frames:
            if self.terminal is not None or self._substep_failure_seen or self._substep_success:
                break
            if frame.state is not None:
                if not self.track._wheels_supported(frame.state):
                    self.track._substep_wheel_support_lost = True
                self.evaluate(frame.state)
                continue
            self._substep_failure_seen = self.track._apply_track_guards(frame)
            if shipment is not None:
                self._advance_pack_shipment(frame.now, shipment)

    def _advance_pack_shipment(self, now, step):
        state = step.state
        self._substep_drop = step.drop
        if state is not None:
            self._substep_drop = self.shipment_failure(state["entities"]) or None
        self._missed_shipment = (
            not self.shipment_complete
            and step.tray_y is not None
            and step.tray_y > self.config.shipping_y_m
        )
        if self._substep_failure_seen or self._substep_drop or self._missed_shipment:
            self._substep_failure_seen = True
            return
        self._substep_complete = self._shipment_hold(now, state is not None and self.loaded(state))
        self.shipment_complete |= self._substep_complete
        self._substep_success = self._success_armed and self._substep_complete

    def evaluate(self, state):
        if self.terminal is not None:
            return self.terminal
        now = state["sim_time_s"]
        eval_key = (
            now,
            id(state),
            getattr(self.track, "_substep_cart_carried", False),
            getattr(self.track, "_substep_cart_derailed", False),
        )
        cached = getattr(self, "_last_eval", None)
        if cached is not None and cached[0] == eval_key:
            return cached[1]
        owns_memo = getattr(self, "_tick_cargo_cache", None) is None
        if owns_memo:
            memo_key = (now, id(state))
            self._tick_cargo_cache = (memo_key, {})
            self.track._tick_low_cache = (memo_key, None)
        try:
            return self._evaluate_impl(state, now, eval_key)
        finally:
            if owns_memo:
                self._tick_cargo_cache = None
                self.track._tick_low_cache = None

    def _evaluate_impl(self, state, now, eval_key):
        self._update_bottom_clearance(state)
        track = self.track.evaluate(state)
        entities = state["entities"]
        failure = track.reason if track.status == TaskStatus.FAILURE else ""
        if self.shipment_failure(entities):
            failure = failure or "carton_or_cargo_dropped"
        if self._missed_shipment:
            failure = failure or "missed_carton_shipment"
        finite = all(
            self._finite_body(entities[n])
            for n in (*self.cargo_ids, *self.corners, "tray", "cart", *self.track.low_ids)
        )
        if not finite:
            self.since = None
            self.track.since = None
            self.packing_since.clear()
        elif not failure:
            self.update_packing_progress(state)
        packed = finite and self.packed(state)
        closed = packed and self.closed(state)
        ready = finite and not failure and closed and self.loaded(state)
        held = self._shipment_hold(now, ready)
        if not failure and finite:
            self.closed_achieved |= closed
            # A full supported shipment must finish on time, not just start on time.
            if entities["tray"]["position"][1] <= self.config.shipping_y_m:
                self.shipment_complete |= held
            elif not self.shipment_complete:
                failure = "missed_carton_shipment"
        low_safe = finite and (
            self.track.low_obstacles_in_place(state)
            if self.track.collisions
            else bool(self.track.process["low_obstacles_in_place"])
        )
        patrol_safe = (
            finite
            and self._released(entities["cart"])
            and self.track._wheels_supported(state)
            and low_safe
        )
        if not failure and patrol_safe:
            self.track_complete |= track.status == TaskStatus.SUCCESS
            if self.credited_cargo:
                self._patrol_points = max(
                    self._patrol_points,
                    min(20, 2 * floor(10 * self.track.travel / self.track._lap_angle_required)),
                )
        self._success_armed = bool(
            ready and self.track_complete and patrol_safe and track.status == TaskStatus.SUCCESS
        )
        complete = self._success_armed and self.shipment_complete and held
        status = (
            TaskStatus.FAILURE
            if failure
            else TaskStatus.SUCCESS
            if complete
            else TaskStatus.RUNNING
        )
        checks = {
            "packed": len(self.credited_cargo) == len(self.cargo_ids),
            "low_safe": bool(self.credited_cargo)
            and low_safe
            and (not failure or self._last_score_parts["low_safe"] > 0),
            "patrol": self._patrol_points == 20,
            "closed": self.closed_achieved,
            "shipped": self.shipment_complete,
            "finish": status == TaskStatus.SUCCESS,
        }
        score, metrics = weighted_score(
            status,
            self.subtask_weights,
            checks,
            {
                "packed": 40 * len(self.credited_cargo) // len(self.cargo_ids),
                "patrol": self._patrol_points,
            },
        )
        self._last_score_parts = {key: metrics[f"score_{key}"] for key in self.subtask_weights}
        self._last_score_parts["completion_adjustment"] = metrics["score_completion_adjustment"]
        self.loaded_achieved = self.shipment_complete
        self.success_achieved = status == TaskStatus.SUCCESS
        metrics.update(
            packed_count=len(self.packed_cargo),
            shipment_complete=self.shipment_complete,
            track_complete=self.track_complete,
            loaded=ready,
            closed=closed,
            stable_s=0.0 if self.since is None else now - self.since,
            supported_laps=self.track.travel / self.track._lap_angle_required,
        )
        result = TaskResult(
            status, failure or ("obstacles_packed_and_shipped" if complete else ""), metrics, score
        )
        if status != TaskStatus.RUNNING:
            self.terminal = result
        self._last_eval = (eval_key, result)
        return result

    def state_fields(self):
        return {
            **super().state_fields(),
            "track": {**self.track.process, "recovery_complete": self.track.recovery_complete},
            "track_complete": self.track_complete,
            "shipment_complete": self.shipment_complete,
        }

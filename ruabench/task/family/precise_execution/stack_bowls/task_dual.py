"""Two interchangeable arms share a conveyor and an ordered bowl stack."""

from dataclasses import replace
from math import hypot

from ruabench.core.language import instruction_template
from ruabench.core.state import contact_forces_by_arm, grasping_arm_ids
from ruabench.task.family.precise_execution.stack_bowls.cooperation import Cooperation
from ruabench.task.family.precise_execution.stack_bowls.task import Task as ConveyorBowls
from ruabench.task.shared.assembly import touching
from ruabench.task.shared.background_clutter import entity_bounds
from ruabench.task.shared.scoring import score_details


class DualBowlTask(ConveyorBowls):
    clamp_receiver_clearance = True
    measure_arm_contacts = True
    max_foot_height_m = 0.052
    max_settle_drift_m = 0.012
    task_id = "W-U02-DUAL"
    instruction = instruction_template("W-U02-DUAL")

    def validate_config(self):
        super().validate_config()
        robots = [e for e in self.definitions if e.role == "robot"]
        if {e.entity_id for e in robots} != {"left", "right"} or len(robots) != 2:
            raise ValueError("the conveyor workcell needs two distinct Pandas")
        if len({e.prim_path for e in robots}) != 2:
            raise ValueError("the two robots must have distinct contact roots")

    @staticmethod
    def _substep_grasped(entity):
        return bool(entity.get("grasped") or grasping_arm_ids(entity))

    def _placement(self, state, i, j):
        name = f"part{i}"
        entity = state["entities"][name]
        if entity.get("grasped") or grasping_arm_ids(entity):
            return None
        if any(
            touching(state, self.paths[name], arm.prim_path)
            for arm in self.definitions
            if arm.role == "robot"
        ):
            return None
        return super()._placement(state, i, j)

    def sample_episode(self, seed):
        super().sample_episode(seed)
        self.audit = Cooperation()
        self._table_contact_since = {}

    def scene_spec(self):
        scene = super().scene_spec()
        feed_props = {
            prop["entity_id"]
            for prop in scene.sampled.get("background_clutter", {}).get("objects", ())
            if prop["support"] == "conveyor"
        }
        entities = []
        for entity in scene.entities:
            if entity.entity_id in feed_props:
                # The slow belt cannot wake a sleeping prop through surface velocity.
                entity = replace(entity, parameters={**entity.parameters, "allow_sleep": False})
            entities.append(entity)
        return replace(scene, entities=tuple(entities))

    def reset(self, context, rng):
        super().reset(context, rng)
        self.audit = Cooperation()
        self._table_contact_since = {}

    def staging_geometry(self):
        if not hasattr(self, "_stage_shapes"):
            shapes = {}
            for e in self.definitions:
                if e.entity_id in ("table_support", "conveyor", "carrier5"):
                    lo, hi = entity_bounds(e)
                    shapes[e.entity_id] = (lo - e.position, hi - e.position)
                elif e.role == "movable":
                    shapes[e.entity_id] = max(e.parameters["half_size"][:2])
            self._stage_shapes = shapes
        return self._stage_shapes

    def stage_bounds(self, state, name):
        lo, hi = self.staging_geometry()[name]
        fixture = state["entities"].get(name)
        p = (
            fixture["position"]
            if fixture is not None
            else next(e.position for e in self.definitions if e.entity_id == name)
        )
        return (lo[0] + p[0], hi[0] + p[0], lo[1] + p[1], hi[1] + p[1])

    def staging_fits(self, state, name, xy, margin=0.0):
        x, y = xy
        radius = self.staging_geometry()[name] + margin
        left, right, front, back = self.stage_bounds(state, "table_support")
        if min(x - left, right - x, y - front, back - y) < radius:
            return False
        for obstacle in ("conveyor", "carrier5"):
            left, right, front, back = self.stage_bounds(state, obstacle)
            if hypot(max(left - x, x - right, 0), max(front - y, y - back, 0)) <= radius:
                return False
        return True

    def seated_now(self, state, i):
        since = self.since.get(f"part_{i}_slot_0")
        return (
            since is not None
            and self.placement_good(state, i, 0)
            and state["sim_time_s"] - since >= self.config.required_dwell_s - 1e-8
        )

    def staged_now(self, state, name):
        since = self._table_contact_since.get(name)
        return since is not None and state["sim_time_s"] - since >= 0.3 - 1e-8

    def evaluate(self, state, **kwargs):
        result = super().evaluate(state, **kwargs)
        now = state["sim_time_s"]
        locations, targets = {}, {}
        for i in range(3):
            name = f"part{i}"
            item = state["entities"][name]
            xy = item["position"][:2]
            forces = item.get("contact_force_n") or {}
            table = (
                not item.get("grasped_by")
                and not item.get("grasped")
                and self.staging_fits(state, name, xy)
                and forces.get("robot_n", 0) < 0.01
                and not any(
                    touching(state, self.paths[name], e.prim_path)
                    for e in self.definitions
                    if e.role == "robot"
                )
                and (
                    touching(state, self.paths[name], self.paths["table_support"])
                    or touching(state, self.paths[name], "/World/Workcell/table_slab")
                )
                and forces.get("net_contact_n", 0) > 0.05
                and all(f.get("robot_n", 0) < 0.01 for f in contact_forces_by_arm(item).values())
                and sum(v * v for v in item["velocity"]) < 0.0025
            )
            if table:
                self._table_contact_since.setdefault(name, now)
            else:
                self._table_contact_since.pop(name, None)
            locations[name] = (
                "receiver"
                if self.seated_now(state, i)
                else "table_support"
                if self.staged_now(state, name)
                else "conveyor"
                if touching(state, self.paths[name], self.paths["conveyor"])
                else None
            )
            targets[name] = dict(
                receiver=list(state["entities"]["carrier5"]["position"][:2]), table_support=list(xy)
            )
        self.audit.observe(state, locations, targets)
        state["bowl_cooperation"] = self.audit.summary()
        details = result.metrics
        points = {
            name: details.get(f"score_{name}", 0)
            for name in (*(n for n, _ in self.placement_scores), "completion")
        }
        subtasks = {name: credit > 0 for name, credit in points.items()}
        return replace(result, metrics=score_details(details, subtasks, points, result.score))

    def state_fields(self):
        return {**super().state_fields(), "bowl_cooperation": self.audit.summary()}

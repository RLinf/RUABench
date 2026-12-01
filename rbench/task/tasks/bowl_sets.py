"""Color-set classification, real bowl nesting, and moving-tray delivery."""

from dataclasses import replace
from math import cos, hypot, sin, sqrt

from omegaconf import OmegaConf

from rbench.env.scene.scene_types import DeviceCommand, configured_entities
from rbench.task.base import BaseTask, TaskResult, TaskStatus
from rbench.task.language import instruction_template
from rbench.task.shared.background_clutter import entity_bounds, sample_background_clutter
from rbench.task.shared.progress_score import weighted_score


class BowlSetsTask(BaseTask):
    task_id = "C-BOWL-SETS"
    instruction = instruction_template("C-BOWL-SETS")
    config_fields = frozenset(
        {
            "entities",
            "belt_speed_m_s",
            "departure_y_m",
            "required_dwell_s",
            "timeout_s",
            "bowl_feed_y_m",
            "tray_feed_y_m",
            "bowl_x_m",
            "tray_x_m",
            "bowl_yaw_rad",
            "pickup_ready_y_m",
            "tray_ready_y_m",
            "tray_interior_outline_xy_m",
        }
    )
    pairs = {"blue": ("blue_large", "blue_small"), "cream": ("cream_large", "cream_small")}
    min_nesting_alignment = sqrt(0.5)
    stages = {
        "blue_small": (-0.24, -0.55),
        "blue_large": (-0.24, -0.22),
        "cream_large": (-0.24, 0.22),
        "cream_small": (-0.24, 0.55),
    }

    def __init__(self, config):
        self.config = config
        self.sample_episode(self.configured_seed)

    @property
    def subtask_weights(self):
        return {
            **{
                color + suffix: points
                for color in self.pairs
                for suffix, points in (("_bottom_placed", 20), ("_nested", 25))
            },
            "both_sets_stable": 10,
        }

    def sample_episode(self, seed):
        self.begin_episode(seed)
        entities = {e.entity_id: e for e in configured_entities(self.task_id, self.config.entities)}
        bowl_order = [name for pair in self.pairs.values() for name in pair]
        tray_order = [f"{color}_tray" for color in self.pairs]
        self.rng.shuffle(bowl_order)
        self.rng.shuffle(tray_order)

        belt = entities["conveyor"]
        belt_top = belt.position[2] + belt.parameters["half_size"][2]
        for name, band in zip(bowl_order, self.config.bowl_feed_y_m, strict=True):
            bowl = entities[name]
            low, _ = entity_bounds(bowl)
            yaw = self.rng.uniform(*self.config.bowl_yaw_rad)
            entities[name] = replace(
                bowl,
                position=(
                    self.rng.uniform(*self.config.bowl_x_m),
                    self.rng.uniform(*band),
                    float(bowl.position[2] + belt_top - low[2]) + 0.001,
                ),
                parameters={
                    **bowl.parameters,
                    "initial_orientation_wxyz": (cos(yaw / 2), 0, 0, sin(yaw / 2)),
                },
            )
        feed_tail_y = min(float(entity_bounds(entities[name])[0][1]) for name in bowl_order)
        for name, band in zip(tray_order, self.config.tray_feed_y_m, strict=True):
            tray = entities[name]
            _, high = entity_bounds(tray)
            front_offset = float(high[1] - tray.position[1])
            upper_y = min(band[1], feed_tail_y - front_offset - 0.01)
            if band[0] > upper_y:
                raise ValueError("C-BOWL-SETS feed bands leave no non-overlapping tray position")
            entities[name] = replace(
                tray,
                position=(
                    self.rng.uniform(*self.config.tray_x_m),
                    self.rng.uniform(band[0], upper_y),
                    tray.position[2],
                ),
            )
            feed_tail_y = float(entity_bounds(entities[name])[0][1])
        self.definitions = tuple(entities.values())
        self.parts = entities
        outline = tuple(tuple(point) for point in self.config.tray_interior_outline_xy_m)
        self.tray_interior_edges = tuple(zip(outline, outline[1:] + outline[:1]))
        self.sampled = {
            "seed": seed,
            "pairs": dict(self.pairs),
            "feed_order": bowl_order,
            "tray_order": tray_order,
        }
        self.since = None
        self.last_speed = None
        self.outcome = None

    def build_scene(self, builder):
        for e in self.definitions:
            builder.add(e)

    def background_clutter_spec(self):
        # The feed layout must include a distractor between the leading and last bowls.
        return None

    def scene_spec(self):
        scene = super().scene_spec()
        config = self.config.get("background_clutter")
        if config is None:
            return scene
        spec = OmegaConf.to_container(config, resolve=True)
        # Leave room for the expert's four tabletop staging poses.
        for name, (x, y) in self.stages.items():
            radius = self.parts[name].parameters["half_size"][0] + 0.02
            spec["reserved_xy_m"].append([[x - radius, y - radius], [x + radius, y + radius]])
        lead, *_, tail = self.sampled["feed_order"]
        first_y = self.parts[lead].position[1]
        last_y = self.parts[tail].position[1]

        def mixed_queue(records):
            return any(
                record["support"] == "conveyor" and last_y < record["position_m"][1] < first_y
                for record in records
            )

        entities, record = sample_background_clutter(
            scene.entities, spec, self.episode_seed, self.task_id, accept=mixed_queue
        )
        self.sampled["background_clutter"] = record
        return replace(scene, entities=entities, sampled=dict(self.sampled))

    def expert_targets(self, selector, state, completed, context):
        if selector == "collect_bowls":
            return [{"key": name, "object_id": name} for name in self.sampled["feed_order"]], True
        if selector == "ship_sets":
            targets = []
            for tray_id in self.sampled["tray_order"]:
                large_id, small_id = self.pairs[tray_id.removesuffix("_tray")]
                targets.append(
                    {"key": tray_id, "tray_id": tray_id, "large_id": large_id, "small_id": small_id}
                )
            return targets, True
        return super().expert_targets(selector, state, completed, context)

    def reset(self, context, rng):
        self.since = None
        self.last_speed = None
        self.outcome = None
        for e in self.definitions:
            if e.role in {"movable", "movable_container"}:
                context.set_initial_pose(
                    e.entity_id,
                    e.position,
                    e.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0)),
                )

    def update(self, state, dt):
        speed = self.config.belt_speed_m_s
        if speed == self.last_speed:
            return ()
        self.last_speed = speed
        return (DeviceCommand("conveyor", speed),)

    @staticmethod
    def released(item):
        return (
            not item.get("grasped", False)
            and (item.get("contact_force_n") or {}).get("robot_n", 0) < 0.05
        )

    @staticmethod
    def settled_relative_to(item, support):
        return all(
            max(
                abs(a - b)
                for a, b in zip(item.get(field, (0, 0, 0)), support.get(field, (0, 0, 0)))
            )
            < limit
            for field, limit in (("velocity", 0.04), ("angular_velocity", 0.2))
        )

    @staticmethod
    def upward_support(item, support_id):
        return item.get("support_contact_force_w", {}).get(support_id, (0, 0, 0))[2]

    def on_table(self, name, state, xy):
        item = state["entities"][name]
        return (
            self.released(item)
            and (
                self.upward_support(item, "table_support")
                + self.upward_support(item, "table_slab_support")
            )
            > 0.02
            and all(abs(item["position"][i] - xy[i]) < 0.03 for i in range(2))
            and item["rotation"][2][2] > 0.97
            and max(abs(v) for v in item["velocity"]) < 0.04
        )

    def nested(self, color, state):
        large_id, small_id = self.pairs[color]
        large, small = (state["entities"][n] for n in (large_id, small_id))
        # This backend reports normal forces, not normal + friction. Compare
        # competing measured support sources without treating normal Z as mg.
        support = self.upward_support(small, large_id)
        other_upward = sum(
            max(0.0, float(force[2]))
            for source, force in small.get("support_contact_force_w", {}).items()
            if source != large_id
        )
        if (
            not self.released(small)
            or support <= max(0.02, other_upward)
            or not self.settled_relative_to(small, large)
            or large["rotation"][2][2] <= self.min_nesting_alignment
        ):
            return False
        large_axis = tuple(row[2] for row in large["rotation"])
        small_axis = tuple(row[2] for row in small["rotation"])
        alignment = sum(a * b for a, b in zip(large_axis, small_axis))
        if alignment <= self.min_nesting_alignment:
            return False
        x, y, z = self._local_position(small["position"], large)
        rx, ry, half_height = self.parts[large_id].parameters["half_size"]
        return 0 < z <= 2 * half_height and hypot(x / rx, y / ry) < 1

    def large_on_tray(self, color, state, *, with_small=False):
        large_id, small_id = self.pairs[color]
        tray_id = color + "_tray"
        large = state["entities"][large_id]
        tray = state["entities"][tray_id]
        if (
            not self.released(large)
            or large["rotation"][2][2] <= self.min_nesting_alignment
            or tray["rotation"][2][2] < 0.98
        ):
            return False
        # The two large bowl assets place their root at the center of the foot.
        x, y, _ = self._local_position(large["position"], tray)
        mass = self.parts[large_id].parameters["mass_kg"]
        if with_small:
            mass += self.parts[small_id].parameters["mass_kg"]
        return (
            self._inside_tray(x, y)
            and self.upward_support(large, tray_id) > mass * 9.81 * 0.3
            and self.settled_relative_to(large, tray)
            and self._tray_contacts(color, state, tray, with_small=with_small)
        )

    @staticmethod
    def _local_position(point, support):
        delta = tuple(a - b for a, b in zip(point, support["position"]))
        return tuple(sum(a * b for a, b in zip(axis, delta)) for axis in zip(*support["rotation"]))

    def _inside_tray(self, x, y):
        inside = False
        for (ax, ay), (bx, by) in self.tray_interior_edges:
            cross = (bx - ax) * (y - ay) - (by - ay) * (x - ax)
            if cross == 0 and min(ax, bx) <= x <= max(ax, bx) and min(ay, by) <= y <= max(ay, by):
                return True
            if (ay > y) != (by > y) and x < ax + (bx - ax) * (y - ay) / (by - ay):
                inside = not inside
        return inside

    def _tray_contacts(self, color, state, tray, *, with_small):
        large_id, small_id = self.pairs[color]
        large_path, small_path, tray_path = (
            (self.parts[name].prim_path or "/World/Objects/" + name) + "/"
            for name in (large_id, small_id, color + "_tray")
        )
        bowls = (large_path, small_path) if with_small else (large_path,)
        allowed = (large_path, small_path, tray_path)
        supported_inside = False
        for bowl, support, point, normal in state.get("contact_points", ()):
            bowl, support = bowl + "/", support + "/"
            if not bowl.startswith(bowls):
                if support.startswith(bowls) and not bowl.startswith(allowed):
                    return False
                continue
            if not support.startswith(allowed):
                return False
            if not support.startswith(tray_path):
                continue
            floor = support.startswith(tray_path + "ContactGeometry/floor_")
            wall = support.startswith(tray_path + "ContactGeometry/wall_")
            nx, ny, nz = (
                sum(a * b for a, b in zip(axis, normal)) for axis in zip(*tray["rotation"])
            )
            if floor and nz > 0 and bowl.startswith(large_path):
                supported_inside = True
            if wall:
                x, y, _ = self._local_position(point, tray)
                radial = x * nx + y * ny
                if radial > 0:
                    return False
                if radial < 0 and bowl.startswith(large_path):
                    supported_inside = True
        return supported_inside

    def nested_on_tray(self, color, state):
        return self.nested(color, state) and self.large_on_tray(color, state, with_small=True)

    def pair_delivered(self, color, state, *, nested=None):
        if nested is None:
            nested = self.nested_on_tray(color, state)
        if not nested:
            return False
        small = state["entities"][self.pairs[color][1]]
        tray = state["entities"][color + "_tray"]
        return self.upward_support(tray, "conveyor") > 0.02 and self.settled_relative_to(
            small, tray
        )

    def evaluate(self, state):
        if self.outcome:
            return self.outcome
        now = state["sim_time_s"]
        nested = {color: self.nested_on_tray(color, state) for color in self.pairs}
        good = {
            color: self.pair_delivered(color, state, nested=nested[color]) for color in self.pairs
        }
        if all(good.values()):
            if self.since is None:
                self.since = now
        else:
            self.since = None
        bottom_placed = {color: self.large_on_tray(color, state) for color in self.pairs}
        checks = {
            **{color + "_delivered": v for color, v in good.items()},
            **{color + "_nested": v for color, v in nested.items()},
            **{color + "_bottom_placed": v for color, v in bottom_placed.items()},
        }
        if any(
            state["entities"][n]["position"][2] < 0.65 for pair in self.pairs.values() for n in pair
        ):
            status, reason = TaskStatus.FAILURE, "bowl_lost"
        elif any(
            state["entities"][c + "_tray"]["position"][1] > self.config.departure_y_m
            for c in self.pairs
        ):
            status, reason = TaskStatus.FAILURE, "shipping_window_missed"
        elif now >= self.config.timeout_s:
            status, reason = TaskStatus.FAILURE, "timeout"
        elif all(good.values()) and now - self.since >= self.config.required_dwell_s:
            status, reason = TaskStatus.SUCCESS, "both_color_sets_nested_and_shipped"
        else:
            status, reason = TaskStatus.RUNNING, ""
        score, metrics = self.calculate_score(checks, status)
        metrics["stable_s"] = 0 if self.since is None else now - self.since
        result = TaskResult(status, reason, metrics, score=score)
        if status != TaskStatus.RUNNING:
            self.outcome = result
        return result

    def check_subtasks(self, state):
        """Expose native current-state checks without changing the episode rules."""
        result = self.evaluate(state)
        self._subtask_stable_s = float(result.metrics.get("stable_s", 0.0))
        checks = {
            color + suffix: bool(result.metrics.get(color + suffix, False))
            for color in self.pairs
            for suffix in ("_delivered", "_nested", "_bottom_placed")
        }
        checks["both_sets_stable"] = result.status == TaskStatus.SUCCESS
        return checks, result.reason if result.status == TaskStatus.FAILURE else ""

    def verify(self, state, checked):
        """Use the existing checks; do not run geometry or dwell checks twice."""
        subtasks, failure = checked
        if failure:
            return TaskStatus.FAILURE, failure
        if subtasks["both_sets_stable"]:
            return TaskStatus.SUCCESS, "both_color_sets_nested_and_shipped"
        return TaskStatus.RUNNING, ""

    def calculate_score(self, subtasks, status):
        """Report the original 20/25 points per color, or 100 on native success."""
        checks = {**subtasks, "both_sets_stable": status == TaskStatus.SUCCESS}
        score, metrics = weighted_score(status, self.subtask_weights, checks)
        for color in self.pairs:
            for suffix in ("_delivered", "_nested", "_bottom_placed"):
                key = color + suffix
                metrics[key] = float(subtasks[key])
        metrics["stable_s"] = getattr(self, "_subtask_stable_s", 0.0)
        return score, metrics

    def expert_target(self, name, state, context, step):
        if name == "staging":
            xy = self.stages[step["object_id"]]
            return {
                **state["entities"]["table_support"],
                "position": [*xy, 0.8],
                "floor_z": 0.8,
                "half_size": [0.09, 0.09],
            }
        if name == "nest":
            large = state["entities"][step["target_id"]]
            return {**large, "floor_z": large["position"][2]}
        if name == "tray_center":
            return state["entities"][step["target_id"]]
        return super().expert_target(name, state, context, step)

    def expert_condition(self, name, state, context, condition):
        obj = condition.get("object_id", "")
        color = obj.split("_")[0]
        if name == "pickup_ready":
            return state["entities"][obj]["position"][1] >= self.config.pickup_ready_y_m
        if name == "tray_ready":
            return (
                state["entities"][condition["target_id"]]["position"][1]
                >= self.config.tray_ready_y_m
            )
        if name == "aligned_for_release":
            item = state["entities"][obj]
            target = self.expert_target(condition["target_query"], state, context, condition)
            z = target["floor_z"] + condition["root_height_m"] + condition["clearance_m"]
            expected = (*target["position"][:2], z)
            return (
                item["rotation"][2][2] > 0.98
                and sum((a - b) ** 2 for a, b in zip(item["position"], expected)) < 0.007**2
            )
        if name == "staged":
            return self.on_table(obj, state, self.stages[obj])
        if name == "nested":
            return self.nested(color, state)
        if name == "large_on_tray":
            return self.large_on_tray(color, state)
        if name == "pair_delivered":
            return self.pair_delivered(color, state)
        if name == "all_delivered":
            return self.outcome is not None and self.outcome.status == TaskStatus.SUCCESS
        return super().expert_condition(name, state, context, condition)

    def video_labels(self, state):
        return (
            f"Bowl sets | t={state['sim_time_s']:.1f}s | blue and cream stay separate",
            "Same color: small inside large, then matching moving tray",
            " | ".join(
                f"{c}: nested={self.nested(c, state)}, delivered={self.pair_delivered(c, state)}"
                for c in self.pairs
            ),
        )

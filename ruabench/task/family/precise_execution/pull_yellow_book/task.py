from dataclasses import replace
from itertools import product
from math import cos, isfinite, sin, sqrt

from ruabench.core.geom import quat_from_yaw
from ruabench.core.language import instruction_template
from ruabench.core.layout import Region2D
from ruabench.env.scene.scene_types import configured_entities
from ruabench.task.base import BaseTask as BaseTask
from ruabench.task.base import TaskResult as TaskResult
from ruabench.task.base import TaskStatus as TaskStatus
from ruabench.task.shared.dwell import duration_reached
from ruabench.task.shared.scoring import WeightedSubtaskScore
from ruabench.task.shared.scoring.score_window import ScoreWindow

__all__ = ["BookExtractTask"]

# Compact markers shared by the 200 Hz loss/dwell hook and the 20 Hz reduction.
# A captured frame is either one of these immutable markers or the lightweight
# substep state that the original per-step path already reads every 5 ms.
_SUBSTEP_SETTLED = ("settled",)
_SUBSTEP_NEIGHBOUR_LOST = ("neighbour_lost",)
_SUBSTEP_BOOK_LOST = ("book_lost",)
_SUBSTEP_UNREADABLE = ("unreadable",)

# Replace a book's support before extraction and flat placement on the table.


class BookExtractTaskBase(BaseTask):
    task_id = "BOOK-EXTRACT-01"
    instruction = (
        "Prevent the leaning books from falling, extract the yellow book, "
        "lay it flat on the table, and leave all other books upright and stable."
    )
    config_fields = frozenset(
        {
            "entities",
            "book_ids",
            "book_count_range",
            "target_id",
            "target_protrusion_m",
            "layout_jitter_m",
            "bookend_jitter_m",
            "distractor_ids",
            "distractor_count_range",
            "distractor_region_xy_m",
            "distractor_clearance_m",
            "operation_clearance_m",
            "max_tilt_rad",
            "upright_tilt_rad",
            "slide_physics_material",
            "target_physics_material",
            "slide_rigid_properties",
            "initial_tilt_rad",
            "required_dwell_s",
            "timeout_s",
        }
    )

    def __init__(self, config):
        self.config = config
        self.sample_episode(self.configured_seed)

    def validate_config(self):
        super().validate_config()
        angles = (
            self.config.upright_tilt_rad,
            self.config.initial_tilt_rad,
            self.config.max_tilt_rad,
        )
        if (
            not all(isfinite(v) for v in angles)
            or not 0 < angles[0] < angles[1] < angles[2] < 1.5707963267948966
        ):
            raise ValueError("book angles must satisfy 0 < upright < initial < failure < pi/2")

    def sample_episode(self, seed):
        self.begin_episode(seed)
        rng = self.rng
        count = rng.randint(*self.config.book_count_range)
        side = rng.choice((-1, 1))
        offset = [rng.uniform(-j, j) for j in self.config.layout_jitter_m]
        pickup = [rng.uniform(-j, j) for j in self.config.bookend_jitter_m]
        rng = self.rng
        offset = [rng.uniform(-j, j) for j in self.config.layout_jitter_m]
        definitions = configured_entities(self.task_id, self.config.entities)
        by_id = {e.entity_id: e for e in definitions}
        candidates = [n for n in self.config.book_ids if n != self.config.target_id]
        target = by_id[self.config.target_id]
        half = target.parameters["half_size"]
        shorter = [n for n in candidates if by_id[n].parameters["half_size"][2] < half[2]]
        taller = [n for n in candidates if n not in shorter]
        leaning_count = rng.randint(max(1, count - 1 - len(shorter)), min(len(taller), count - 2))
        target_index = count - 1 - leaning_count
        order = (
            rng.sample(shorter, target_index)
            + [self.config.target_id]
            + rng.sample(taller, leaning_count)
        )
        self.protected_ids = tuple(n for n in order if n != self.config.target_id)
        a = self.config.initial_tilt_rad
        y = [(i - target_index) * 2 * half[1] for i in range(target_index + 1)]
        lean_extent = half[2] * sin(a) + half[1] * cos(a)
        y.extend(
            half[1] + lean_extent + (i - target_index - 1) * 2 * half[1] / cos(a)
            for i in range(target_index + 1, count)
        )
        center = (min(y) - half[1] + max(y) + lean_extent) / 2
        table_z = (
            by_id["table_support"].position[2] + by_id["table_support"].parameters["half_size"][2]
        )
        row_x = target.position[0] + self.config.target_protrusion_m + offset[0]
        row_y = target.position[1] + offset[1] - side * (y[target_index] - center)
        positions, self.angles = {}, {}
        for index, name in enumerate(order):
            leaning = index > target_index
            self.angles[name] = side * a if leaning else 0
            positions[name] = (
                row_x
                - (
                    self.config.target_protrusion_m
                    if name == self.config.target_id
                    else 0.065
                    if not leaning
                    else 0
                ),
                row_y + side * (y[index] - center),
                table_z
                + (
                    by_id[name].parameters["half_size"][2] * cos(a) + half[1] * sin(a)
                    if leaning
                    else by_id[name].parameters["half_size"][2]
                ),
            )
        positions["bookend0"] = (
            row_x - 0.085,
            row_y + side * (y[0] - center - half[1] - 0.0035),
            table_z,
        )
        positions["bookend1"] = (
            by_id["bookend1"].position[0] + pickup[0],
            rng.choice((-1, 1)) * abs(by_id["bookend1"].position[1]) + pickup[1],
            table_z,
        )
        definitions = self._sample_covers(definitions, order, seed)
        self.definitions = tuple(
            replace(
                e,
                position=positions[e.entity_id],
                parameters={
                    **e.parameters,
                    "robot_contact": True,
                    "support_contacts": ["table_support", "table_slab_support"],
                    "physics_material": dict(
                        self.config.target_physics_material
                        if e.entity_id == self.config.target_id
                        else self.config.slide_physics_material
                    ),
                    **(
                        {
                            "rigid_properties": dict(self.config.slide_rigid_properties),
                        }
                        if e.entity_id != self.config.target_id
                        else {}
                    ),
                }
                if e.entity_id in order
                else {**e.parameters, "initial_orientation_wxyz": [0, 0, 0, 1]}
                if (e.entity_id == "bookend0" and side < 0)
                or (e.entity_id == "bookend1" and side < 0)
                else e.parameters,
            )
            if e.entity_id in positions
            else e
            for e in definitions
            if e.entity_id not in self.config.distractor_ids
            and (e.entity_id not in self.config.book_ids or e.entity_id in order)
        )
        self.bookend_site = [
            # Cover a broad rear section while leaving clearance from the upright books.
            row_x + 0.075,
            positions[self.config.target_id][1] - side * 0.005,
            table_z,
        ]
        self.bookend_entry_site = [
            self.bookend_site[0],
            positions[self.config.target_id][1] - side * 0.012,
            table_z,
        ]
        first = order[target_index + 1]
        self.support_book_id = first
        first_half = by_id[first].parameters["half_size"]
        self.bookend_site[1] = positions[first][1] + side * (
            first_half[2] * sin(a) - first_half[1] - 0.003
        )
        self.origins = {e.entity_id: e.position for e in self.definitions}
        self.sampled = {
            "seed": seed,
            "book_count": count,
            "book_order": order,
            "target_index": target_index,
            "leaning_side": "right" if side > 0 else "left",
            "layout_offset_xy_m": offset,
            "bookend_pickup_offset_xy_m": pickup,
            "initial_angles_rad": self.angles,
        }
        self.definitions += self._sample_distractors(definitions, seed, table_z)
        self.sampled["distractor_layout_attempts"] = self.distractor_layout_attempts
        self.sampled["selected_book_assets"] = {
            e.entity_id: str(e.parameters["usd_path"])
            for e in self.definitions
            if e.entity_id in order
        }
        self.sampled["distractors"] = [
            {
                "entity_id": e.entity_id,
                "asset": str(e.parameters["usd_path"]),
                "position_m": list(e.position),
                "orientation_wxyz": list(e.parameters["initial_orientation_wxyz"]),
            }
            for e in self.definitions
            if e.entity_id in self.config.distractor_ids
        ]
        self.since = None

    def _sample_covers(self, definitions, order, seed):
        from ruabench.env.scene.assets import apply_asset_overrides

        rng, used, result = self.rng, set(), []
        for entity in definitions:
            choices = entity.parameters.get("asset_choices")
            if entity.entity_id in order and entity.entity_id != self.config.target_id and choices:
                available = [c for c in choices if c["parameters"]["appearance_id"] not in used]
                choice = rng.choice(available)
                used.add(choice["parameters"]["appearance_id"])
                assert list(choice["parameters"]["half_size"]) == list(
                    entity.parameters["half_size"]
                )
                entity = apply_asset_overrides(
                    (entity,),
                    [
                        {
                            "entity_id": entity.entity_id,
                            "asset_id": choice["asset_id"],
                            "parameters": dict(choice["parameters"]),
                        }
                    ],
                )[0]
            result.append(entity)
        return tuple(result)

    def _extra_distractor_reservations(self):
        return ()

    def _sample_distractors(self, source, seed, table_z, packing_attempt=0):
        rng = self.rng
        candidates = [e for e in source if e.entity_id in self.config.distractor_ids]
        chosen = rng.sample(candidates, rng.randint(*self.config.distractor_count_range))
        if packing_attempt:
            chosen.sort(
                key=lambda e: e.parameters["half_size"][0] * e.parameters["half_size"][1],
                reverse=True,
            )
        reservations = []
        for e in self.definitions:
            if e.entity_id in self.config.book_ids or e.entity_id.startswith("bookend"):
                half = list(e.parameters["half_size"][:2])
                angle = self.angles.get(e.entity_id, 0)
                if angle:
                    half[1] = (
                        abs(cos(angle)) * half[1] + abs(sin(angle)) * e.parameters["half_size"][2]
                    )
                reservations.append((list(e.position[:2]), half, self.config.operation_clearance_m))
        reservations.append(([-0.12, -0.32], [0.065, 0.075], self.config.operation_clearance_m))
        reservations.extend(self._extra_distractor_reservations())
        region = [tuple(p) for p in self.config.distractor_region_xy_m]
        bounds = [[min(p[i] for p in region), max(p[i] for p in region)] for i in (0, 1)]
        sampling_region = Region2D(*bounds[0], *bounds[1])
        result = []
        for entity in chosen:
            half = list(entity.parameters["half_size"])
            for _ in range(3000):
                yaw = rng.uniform(-3.141592653589793, 3.141592653589793)
                extent = [
                    abs(cos(yaw)) * half[0] + abs(sin(yaw)) * half[1],
                    abs(sin(yaw)) * half[0] + abs(cos(yaw)) * half[1],
                ]
                xy = list(sampling_region.sample_xy(rng))
                corners = [
                    (xy[0] + sx * extent[0], xy[1] + sy * extent[1])
                    for sx, sy in product((-1, 1), repeat=2)
                ]
                if not all(_inside_region(p, region) for p in corners):
                    continue
                if any(
                    all(abs(xy[i] - center[i]) < extent[i] + size[i] + margin for i in (0, 1))
                    for center, size, margin in reservations
                ):
                    continue
                qw, _, _, qz = quat_from_yaw(yaw)
                p = {
                    **entity.parameters,
                    "initial_orientation_wxyz": [qw, 0, 0, qz],
                }
                result.append(
                    replace(entity, position=(*xy, table_z + half[2] + 0.0005), parameters=p)
                )
                reservations.append((xy, extent, self.config.distractor_clearance_m))
                break
            else:
                if packing_attempt < 8:
                    return self._sample_distractors(source, seed, table_z, packing_attempt + 1)
                raise ValueError(
                    "cannot place the declared desk distractors with operation clearance"
                )
        self.distractor_layout_attempts = packing_attempt + 1
        return tuple(result)

    def build_scene(self, builder):
        for e in self.definitions:
            builder.add(e)

    def reset(self, context, rng):
        self._substep_neighbour_lost = False
        self._substep_success = False
        self._last_dwell_step = None
        specs = {e.entity_id: e for e in self.definitions}
        table = specs["table_support"]
        floor = table.position[2] + table.parameters["half_size"][2]
        self._neighbour_limits = tuple(
            (name, floor + self.protected_height_fraction * specs[name].parameters["half_size"][2])
            for name in self.protected_ids
        )
        self.since = None
        self._substep_book_lost = False
        for e in self.definitions:
            if e.role == "movable" or e.entity_id == "bookend0":
                angle = self.angles.get(e.entity_id, 0)
                context.set_initial_pose(
                    e.entity_id,
                    e.position,
                    e.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0))
                    if e.entity_id not in self.angles
                    else (cos(angle / 2), sin(angle / 2), 0, 0),
                )

    protected_height_fraction = 0.5

    def step_substep_events(self, scene, dt, sim_time_s):
        # The per-substep path stays at 200 Hz: it observes only this step and
        # applies that observation immediately. The identical reducer runs once
        # per 20 Hz window when begin_score_window() supplies a ScoreWindow.
        self._apply_substep(self._read_substep_observation(scene, dt, sim_time_s))

    def _book_terminal(self):
        return (
            getattr(self, "_substep_success", False)
            or getattr(self, "_substep_book_lost", False)
            or getattr(self, "_substep_neighbour_lost", False)
        )

    def _read_substep_observation(self, scene, dt, sim_time_s):
        """Read one step in the original loss/dwell priority order.

        Returns an immutable marker when the original hook would return, or the
        lightweight substep state it would evaluate. No scene or view is kept.
        """
        from ruabench.task.shared.substep_guards import substep_local_position

        if self._book_terminal():
            return _SUBSTEP_SETTLED
        for name, limit in self._neighbour_limits:
            pos = substep_local_position(scene, name, dt)
            if pos is not None and pos[2] < limit:
                return _SUBSTEP_NEIGHBOUR_LOST
        target = substep_local_position(scene, self.config.target_id, dt)
        if target is not None and target[2] < 0.6:
            return _SUBSTEP_BOOK_LOST
        # Height alone misses a one-substep tilt, support or velocity dip. A
        # ready hold also has to start/restart on the exact physics step so a
        # 5 ms interruption cannot be hidden inside a 50 ms evaluation window.
        state = self._substep_scoring_state(scene, dt, sim_time_s)
        if state is None:
            return _SUBSTEP_UNREADABLE
        return state

    def _apply_substep(self, observation):
        """Apply one observation in physics order. True stops the current batch."""
        if getattr(self, "_substep_success", False) or observation is _SUBSTEP_SETTLED:
            return True
        if observation is _SUBSTEP_NEIGHBOUR_LOST:
            self._substep_neighbour_lost = True
            return True
        if observation is _SUBSTEP_BOOK_LOST:
            self._substep_book_lost = True
            return True
        if observation is _SUBSTEP_UNREADABLE:
            return False
        state = observation
        if not self.protected(state):
            self._substep_neighbour_lost = True
            return True
        self._observe_dwell(state, self.delivered(state) and self.neighbours_upright(state))
        self._last_dwell_step = state["sim_time_s"]
        if self.since is not None and duration_reached(
            state["sim_time_s"] - self.since, self.config.required_dwell_s
        ):
            # The first completed hold wins before a later dip inside the same
            # 50 ms window; the next full sample reports that saved outcome.
            self._substep_success = True
        return self._substep_success

    def _substep_scoring_state(self, scene, dt, sim_time_s):
        names = ("table_support", self.config.target_id, *self.protected_ids)
        read = getattr(scene, "read_substep_state", None)
        if read is None:
            return None
        try:
            return read(names, dt, sim_time_s)
        except KeyError:
            return None

    def protected(self, state):
        if getattr(self, "_substep_neighbour_lost", False):
            return False
        table = state["entities"]["table_support"]
        for name in self.protected_ids:
            obj = state["entities"][name]
            half = [
                sum(abs(row[i]) * obj["half_size"][i] for i in range(3)) for row in obj["rotation"]
            ]
            if (
                obj["rotation"][2][2] < cos(self.config.max_tilt_rad)
                or obj["position"][2]
                < table["floor_z"] + self.protected_height_fraction * obj["half_size"][2]
                or any(
                    abs(obj["position"][i] - table["position"][i]) + half[i] > table["half_size"][i]
                    for i in (0, 1)
                )
            ):
                return False
        return True

    @staticmethod
    def table_support_force(obj):
        # The workcell has two coincident tabletop colliders. PhysX distributes
        # their reaction; sum the measured filter vectors of the logical table.
        vectors = obj.get("support_contact_force_w")
        if vectors is None:
            return (obj.get("support_contact_n") or {}).get("table_support", 0)
        return sqrt(
            sum(
                sum(
                    vectors.get(name, (0, 0, 0))[axis]
                    for name in ("table_support", "table_slab_support")
                )
                ** 2
                for axis in range(3)
            )
        )

    def neighbours_upright(self, state):
        return all(
            state["entities"][n]["rotation"][2][2] >= cos(self.config.upright_tilt_rad)
            and sqrt(sum(v * v for v in state["entities"][n]["velocity"])) < 0.025
            and sqrt(sum(v * v for v in state["entities"][n].get("angular_velocity", (0, 0, 0))))
            < 0.12
            and not state["entities"][n].get("grasped", False)
            and (state["entities"][n].get("contact_force_n") or {}).get("robot_n", 0)
            < self.neighbour_touch_threshold
            and self.table_support_force(state["entities"][n]) > 0.02
            for n in self.protected_ids
        )

    def delivered(self, state):
        obj = state["entities"][self.config.target_id]
        table = state["entities"]["table_support"]
        half = [sum(abs(row[i]) * obj["half_size"][i] for i in range(3)) for row in obj["rotation"]]
        clear = all(
            any(
                abs(obj["position"][i] - state["entities"][n]["position"][i])
                > half[i]
                + state["entities"][n].get("extents", state["entities"][n]["half_size"])[i]
                for i in (0, 1)
            )
            for n in self.protected_ids
        )
        return (
            clear
            and all(
                abs(obj["position"][i] - table["position"][i]) + half[i] <= table["half_size"][i]
                for i in (0, 1)
            )
            and abs(obj["position"][2] - half[2] - table["floor_z"]) < 0.012
            and self.table_support_force(obj) > 0.05
            and abs(obj["rotation"][2][1]) > 0.98
            and not obj.get("grasped", False)
            and (obj.get("contact_force_n") or {}).get("robot_n", 0) < 0.1
            and sqrt(sum(v * v for v in obj["velocity"])) < 0.025
        )

    def _observe_dwell(self, state, ready):
        # A past touch breaks continuous release, but cannot veto the current
        # upright/delivery score once the robot has actually let go.
        entities = state["entities"]
        if not ready:
            self.since = None
        elif (
            self.since is None
            or (entities[self.config.target_id].get("contact_force_peak_n") or {}).get("robot_n", 0)
            >= 0.1
            or any(
                (entities[n].get("contact_force_peak_n") or {}).get("robot_n", 0)
                >= self.neighbour_touch_threshold
                for n in self.protected_ids
            )
        ):
            self.since = state["sim_time_s"]

    neighbour_touch_threshold = 0.05

    def evaluate(self, state):
        if not self.protected(state):
            return TaskResult(TaskStatus.FAILURE, "neighbour_disturbed")
        if (
            getattr(self, "_substep_book_lost", False)
            or state["entities"][self.config.target_id]["position"][2] < 0.6
        ):
            return TaskResult(TaskStatus.FAILURE, "book_lost")
        ready = self.delivered(state) and self.neighbours_upright(state)
        now = state["sim_time_s"]
        self._observe_dwell(state, ready)
        if self.since is not None and duration_reached(
            now - self.since, self.config.required_dwell_s
        ):
            return TaskResult(TaskStatus.SUCCESS, "book_extracted_and_laid_flat")
        return TaskResult(
            TaskStatus.RUNNING,
            metrics={
                "neighbours_preserved": float(self.protected(state)),
                "delivered": float(self.delivered(state)),
                "neighbours_upright": float(self.neighbours_upright(state)),
            },
        )


def _inside_region(point, polygon):
    signs = []
    for a, b in zip(polygon, polygon[1:] + polygon[:1]):
        cross = (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0])
        if abs(cross) > 1e-10:
            signs.append(cross > 0)
    return not signs or all(s == signs[0] for s in signs)


class BookExtractTask(WeightedSubtaskScore, BookExtractTaskBase):
    instruction = instruction_template("BOOK-EXTRACT-01")
    evaluate = BaseTask.evaluate

    subtask_weights = {"B1": 25, "B2": 35, "B3": 30, "B4": 10}
    subtask_credit_requires_delivery = False

    def begin_score_window(self, length):
        # Once a loss or hold is latched the remaining substeps are a no-op, so
        # let the runner use the original 200 Hz hook instead of a dead window.
        if self._book_terminal():
            return None
        return ScoreWindow(self, length, self._read_substep_observation, self._score_window)

    def _score_window(self, frames, dt):
        # One ordered pass over the captured 5 ms observations. The reducer is
        # the same one used by the 200 Hz hook, so timestamps, dwell restarts,
        # terminal latches and interruption order are unchanged.
        for observation in frames:
            if self._apply_substep(observation):
                break

    def check_subtasks(self, state):
        if getattr(self, "_substep_success", False):
            self._score_metrics = {
                "neighbours_preserved": 1.0,
                "delivered": 1.0,
                "neighbours_upright": 1.0,
            }
            return dict.fromkeys(self.subtask_weights, True), ""
        protected = self.protected(state)
        delivered = self.delivered(state)
        upright = self.neighbours_upright(state)
        book_lost = protected and (
            getattr(self, "_substep_book_lost", False)
            or state["entities"][self.config.target_id]["position"][2] < 0.6
        )
        failure = "neighbour_disturbed" if not protected else ("book_lost" if book_lost else "")
        checks = {"B1": protected, "B2": delivered, "B3": upright, "B4": False}
        if self.subtask_credit_requires_delivery:
            # The dual-arm task awards these points only after protected delivery.
            eligible = protected and delivered and not book_lost
            checks.update(B1=eligible, B2=eligible, B3=upright and eligible)
        if not failure:
            now = state["sim_time_s"]
            ready = checks["B2"] and checks["B3"]
            # A window peak includes contacts that predate the latest release.
            # Only use it if the physics hook did not already score this step.
            last_step = getattr(self, "_last_dwell_step", None)
            if not ready or last_step is None or abs(now - last_step) >= 1e-9:
                self._observe_dwell(state, ready)
            checks["B4"] = self.since is not None and duration_reached(
                now - self.since, self.config.required_dwell_s
            )
        self._score_metrics = {
            "neighbours_preserved": float(protected),
            "delivered": float(delivered),
            "neighbours_upright": float(upright),
        }
        return checks, failure

    def verify(self, state, checked):
        checks, failure = checked
        if failure:
            return TaskStatus.FAILURE, failure
        if checks["B4"]:
            return TaskStatus.SUCCESS, "book_extracted_and_laid_flat"
        return TaskStatus.RUNNING, ""

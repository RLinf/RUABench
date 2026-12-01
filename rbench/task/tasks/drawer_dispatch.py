"""Retrieve numbered drawer stock and physically dispatch exactly two parcels."""

from collections import Counter
from dataclasses import replace
from math import isfinite, sqrt
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from rbench.env.scene.scene_types import DeviceCommand
from rbench.task.base import ContinuousTask, TaskResult, TaskStatus
from rbench.task.shared.background_clutter import (
    _main_view_projection,
    bounds_after,
    sample_background_clutter,
)
from rbench.utils.config import read_document


class DrawerDispatchTask(ContinuousTask):
    task_id = "DRAWER-DISPATCH-01"
    subtask_weights = dict.fromkeys(
        ("carton_3_loaded", "cylinder_loaded", "correct_cargo_loaded", "shipment_dispatched"), 25
    )
    instruction = (
        "Find one cylindrical parcel and the rectangular parcel labelled 3 in the drawers. "
        "Place both on the conveyor tray and send them out, without shipping any other parcels."
    )
    config_fields = ContinuousTask.config_fields | {
        "stock",
        "belt_speed_m_s",
        "belt_start_s",
        "departure_y_m",
        "tray_inner_half_size_m",
        "tray_wall_height_m",
        "lost_height_m",
        "expert_drawer_open_m",
        "expert_withdraw_offset_y_m",
        "require_retrieval_history",
    }

    def _expert_drawer_open_m(self):
        threshold = self.config.get("expert_drawer_open_m", 0.27)
        if type(threshold) not in (int, float) or not isfinite(threshold) or threshold <= 0:
            raise ValueError("expert_drawer_open_m must be positive and finite")
        return float(threshold)

    def _expert_withdraw_offset_y_m(self):
        offset = self.config.get("expert_withdraw_offset_y_m", 0.46)
        if type(offset) not in (int, float) or not isfinite(offset) or offset <= 0:
            raise ValueError("expert_withdraw_offset_y_m must be positive and finite")
        return float(offset)

    def validate_config(self):
        super().validate_config()
        stock = self.config.stock
        ids = [s.entity_id for s in stock]
        if len(ids) != len(set(ids)) or len(ids) < 3:
            raise ValueError("stock requires distinct parcel identities")
        if sum(s.shape == "carton" and s.number == 3 for s in stock) != 1:
            raise ValueError("stock must contain exactly one rectangular parcel labelled 3")
        if not any(s.shape == "tube" for s in stock):
            raise ValueError("stock requires a cylindrical parcel")
        per_drawer = Counter(s.drawer_id for s in stock)
        if any(count not in (2, 3) for count in per_drawer.values()):
            raise ValueError("each stock drawer must contain two or three parcels")
        entities = {e["entity_id"]: e for e in self.config.entities}
        for s in stock:
            if s.entity_id not in entities or s.drawer_id not in entities:
                raise ValueError("stock references unknown parcel or drawer")
            if s.shape not in {"carton", "tube"} or s.number not in range(1, 7):
                raise ValueError("invalid stock shape or printed number")
            g = entities[s.entity_id]["parameters"].get("containment_geometry")
            if s.shape == "tube":
                if (
                    not g
                    or g.get("type") != "cylinder"
                    or type(g.get("axis")) is not int
                    or g["axis"] not in (0, 1, 2)
                    or any(
                        not isinstance(g.get(k), (int, float)) or not isfinite(g[k]) or g[k] <= 0
                        for k in ("radius_m", "half_length_m")
                    )
                ):
                    raise ValueError(
                        "tube requires positive finite cylinder dimensions and an axis"
                    )
                size = entities[s.entity_id]["parameters"]["half_size"]
                if any(
                    abs(size[i] - (g["half_length_m"] if i == g["axis"] else g["radius_m"])) > 1e-8
                    for i in range(3)
                ):
                    raise ValueError("cylinder dimensions must match the selected asset dimensions")
            if entities[s.drawer_id]["role"] != "mechanism":
                raise ValueError("stock drawer must be a physical mechanism")
        if not isfinite(self.config.belt_speed_m_s) or self.config.belt_speed_m_s <= 0:
            raise ValueError("belt speed must be positive and finite")
        if self.config.belt_start_s < 0 or min(self.config.tray_inner_half_size_m) <= 0:
            raise ValueError("invalid belt start or tray cavity")
        opening = self._expert_drawer_open_m()
        self._expert_withdraw_offset_y_m()
        for drawer_id in per_drawer:
            travel = entities[drawer_id]["parameters"].get("travel_m")
            if type(travel) not in (int, float) or not isfinite(travel) or opening >= travel:
                raise ValueError("expert drawer opening must be shorter than its physical travel")

    def sample_episode(self, seed):
        super().sample_episode(seed)
        specs = {e.entity_id: e for e in self.definitions}
        slots = [(s.drawer_id, specs[s.entity_id].position) for s in self.config.stock]
        self.rng.shuffle(slots)
        self.stock = {s.entity_id: (s.shape, s.number) for s in self.config.stock}
        self.geometry = {
            e.entity_id: e.parameters.get("containment_geometry") for e in self.definitions
        }
        self.drawer_for, poses = {}, {}
        for s, (drawer, pos) in zip(self.config.stock, slots):
            self.drawer_for[s.entity_id] = drawer
            poses[s.entity_id] = (
                *pos[:2],
                specs[drawer].position[2] + specs[s.entity_id].parameters["half_size"][2] + 0.003,
            )
        self.definitions = tuple(
            replace(e, position=poses[e.entity_id]) if e.entity_id in poses else e
            for e in self.definitions
        )
        self.origins = {e.entity_id: e.position for e in self.definitions}
        self.sampled.update(
            stock_drawers=dict(self.drawer_for),
            stock_positions={name: list(pos) for name, pos in poses.items()},
        )
        self.reset_state()

    def background_clutter_spec(self):
        # This task adds one pass with its declared review camera, as in bowl_sets.
        return None

    @staticmethod
    def _background_clutter_camera():
        # Keep paths relative to this task source so frozen-code runs use their
        # own task/camera snapshot even when a legacy registry is in sys.modules.
        task_root = Path(__file__).resolve().parents[1]
        camera = read_document(task_root.parent / "configs/camera.yaml")
        declaration = read_document(task_root / "config/DRAWER-DISPATCH-01/task.yaml")
        camera.update(declaration.get("overrides", {}).get("camera", {}))
        return camera

    @staticmethod
    def _background_clutter_minimum_ndc_y(camera):
        # Match recording.writers' two-line task label layout, including its
        # minimum font size, and leave two extra pixels above the rectangle.
        font_size = max(14, camera["width"] // 48)
        caption_top = camera["height"] - 2 * (font_size + 8) - 8
        return 1 - 2 * (caption_top - 2) / camera["height"]

    @staticmethod
    def _background_clutter_visible(records, assets, project, minimum_ndc_y=None):
        if minimum_ndc_y is None:
            minimum_ndc_y = DrawerDispatchTask._background_clutter_minimum_ndc_y(
                DrawerDispatchTask._background_clutter_camera()
            )
        entries = {entry["name"]: entry for entry in assets}
        for record in records:
            item = entries[record["asset"]]
            low, high = bounds_after(item["bounds_m"], record["orientation_wxyz"])
            position = record["position_m"]
            screen = project(
                [low[i] + position[i] for i in range(3)],
                [high[i] + position[i] for i in range(3)],
                contained=False,
            )
            if screen is None:
                return False
            a, b, _, _ = screen
            if a[0] < -0.96 or a[1] < minimum_ndc_y or b[0] > 0.96 or b[1] > 0.96:
                return False
        return True

    def scene_spec(self):
        scene = super().scene_spec()
        declaration = self.config.get("background_clutter")
        if declaration is None:
            return scene
        spec = (
            OmegaConf.to_container(declaration, resolve=True)
            if OmegaConf.is_config(declaration)
            else declaration
        )
        camera = self._background_clutter_camera()
        project = _main_view_projection(camera)
        minimum_ndc_y = self._background_clutter_minimum_ndc_y(camera)
        entities, record = sample_background_clutter(
            scene.entities,
            spec,
            self.episode_seed,
            self.task_id,
            accept=lambda records: self._background_clutter_visible(
                records, spec["assets"], project, minimum_ndc_y
            ),
        )
        self.sampled["background_clutter"] = record
        self.sampled["background_clutter_view"] = {
            "camera": camera,
            "minimum_ndc_xy": [-0.96, minimum_ndc_y],
            "maximum_ndc_xy": [0.96, 0.96],
        }
        return replace(scene, entities=entities, sampled=dict(self.sampled))

    def reset_state(self):
        self.loaded_since = self.terminal = self.last_speed = None
        self.retrieval = (
            DrawerRetrievalHistory(self.definitions, self.drawer_for)
            if self.config.get("require_retrieval_history", False) and hasattr(self, "drawer_for")
            else None
        )

    def retrieved(self, name):
        return self.retrieval is None or self.retrieval.extracted(name)

    def update(self, state, dt):
        speed = (
            self.config.belt_speed_m_s if state["sim_time_s"] >= self.config.belt_start_s else 0.0
        )
        if speed == self.last_speed:
            return ()
        self.last_speed = speed
        return (DeviceCommand("conveyor", speed),)

    def tray_local(self, item, tray, object_id):
        delta = [item["position"][i] - tray["position"][i] for i in range(3)]
        rotation = tray["rotation"]
        local = [sum(rotation[i][j] * delta[i] for i in range(3)) for j in range(3)]
        relative = [
            [sum(rotation[k][i] * item["rotation"][k][j] for k in range(3)) for j in range(3)]
            for i in range(3)
        ]
        extents = [sum(abs(row[j]) * item["half_size"][j] for j in range(3)) for row in relative]
        geometry = self.geometry.get(object_id)
        if geometry:
            axis = geometry["axis"]
            # Exact cylinder support function: axial roll must not inflate its radius.
            extents = [
                geometry["half_length_m"] * abs(row[axis])
                + geometry["radius_m"] * sqrt(sum(row[k] ** 2 for k in range(3) if k != axis))
                for row in relative
            ]
        return local, extents

    def in_tray(self, item, tray, object_id):
        local, extent = self.tray_local(item, tray, object_id)
        floor = tray.get("floor_z", tray["position"][2]) - tray["position"][2]
        return (
            all(abs(local[i]) + extent[i] <= self.config.tray_inner_half_size_m[i] for i in (0, 1))
            and -0.004 <= local[2] - extent[2] - floor <= 0.012
            and local[2] - extent[2] < self.config.tray_wall_height_m
        )

    @staticmethod
    def upward_support(item, support_id):
        return (item.get("support_contact_force_w") or {}).get(support_id, (0, 0, 0))[2]

    def parcel_settled(self, item, tray, object_id):
        contact = item.get("contact_force_n") or {}
        return (
            self.in_tray(item, tray, object_id)
            and not item.get("grasped", False)
            and item.get("support_contact_n", {}).get("tray", 0) > 0.1
            and self.upward_support(item, "tray") > 0.1
            and max(
                contact.get("left_finger_n", 0),
                contact.get("right_finger_n", 0),
                contact.get("robot_n", 0),
            )
            < 0.1
            and sqrt(sum((item["velocity"][i] - tray["velocity"][i]) ** 2 for i in range(3))) < 0.06
            and item.get("angular_velocity") is not None
            and tray.get("angular_velocity") is not None
            and all(
                abs(item["angular_velocity"][i] - tray["angular_velocity"][i]) < 0.2
                for i in range(3)
            )
        )

    def cargo(self, state):
        tray = state["entities"]["tray"]
        aboard = []
        # Also count held/stacked extra parcels and task-owned background props.
        candidates = dict.fromkeys(
            (*self.stock, *(n for n in state["entities"] if n.startswith("background_clutter_")))
        )
        for name in candidates:
            local, extent = self.tray_local(state["entities"][name], tray, name)
            overlaps = all(
                abs(local[i]) < self.config.tray_inner_half_size_m[i] + extent[i] for i in (0, 1)
            )
            if overlaps and local[2] + extent[2] >= 0 and local[2] - extent[2] < 0.22:
                aboard.append(name)
        correct = (
            len(aboard) == 2
            and sum(self.stock.get(n, (None, None))[0] == "tube" for n in aboard) == 1
            and sum(self.stock.get(n) == ("carton", 3) for n in aboard) == 1
        )
        return aboard, correct and all(
            self.retrieved(n) and self.parcel_settled(state["entities"][n], tray, n) for n in aboard
        )

    def subtask_metrics(self, state, aboard, ready, stable, dispatched=False):
        """Read current progress without changing scoring, timers or physical state.

        ``ready`` is the evaluator's full cargo-and-conveyor predicate. ``stable``
        comes from its original dwell timer. ``dispatched`` is supplied only from
        the original overall SUCCESS decision, never inferred from tray position.
        The evaluator freezes these values with its existing terminal result.
        """
        entities = state["entities"]
        tray = entities["tray"]
        carton_loaded = any(
            self.stock.get(name) == ("carton", 3)
            and self.retrieved(name)
            and self.parcel_settled(entities[name], tray, name)
            for name in aboard
        )
        cylinders = [name for name in aboard if self.stock.get(name, (None, None))[0] == "tube"]
        return {
            "carton_3_loaded": bool(carton_loaded),
            "cylinder_loaded": bool(
                len(cylinders) == 1
                and self.retrieved(cylinders[0])
                and self.parcel_settled(entities[cylinders[0]], tray, cylinders[0])
            ),
            "correct_cargo_loaded": bool(ready and stable >= self.config.required_dwell_s),
            "shipment_dispatched": bool(dispatched),
        }

    @classmethod
    def subtask_score_metrics(cls, progress):
        """Expose four equal current-state rewards without accumulating history.

        The caller supplies dispatch only after the original overall SUCCESS
        decision, so the fourth 25 points cannot bypass any failure gate.
        """
        scores = {
            f"score_{name}": float(cls.subtask_weights[name]) if complete else 0.0
            for name, complete in progress.items()
        }
        return {
            **{f"subtask_{name}": float(complete) for name, complete in progress.items()},
            **scores,
            "score_total": sum(scores.values()),
            "score_max": 100.0,
        }

    def evaluate(self, state):
        """Publish existing subtask points through PR144's native score field."""
        if self.terminal:
            return self.terminal
        result = self._evaluate_dispatch(state)
        scored = replace(result, score=int(result.metrics.get("score_total", 0)))
        if self.terminal is result:
            self.terminal = scored
        return scored

    def _evaluate_dispatch(self, state):
        if self.terminal:
            return self.terminal
        now, entities = state["sim_time_s"], state["entities"]
        if self.retrieval is not None:
            self.retrieval.observe(state)
        if any(
            entities[n]["position"][2] < self.config.lost_height_m for n in (*self.stock, "tray")
        ):
            # Preserve loss precedence while exposing the surviving partial goals.
            # A current cargo predicate is not a successful shipment after any loss.
            aboard, ready = self.cargo(state)
            tray = entities["tray"]
            contact = tray.get("contact_force_n") or {}
            ready = (
                ready
                and not tray.get("grasped", False)
                and tray.get("support_contact_n", {}).get("conveyor", 0) > 0.1
                and self.upward_support(tray, "conveyor") > 0.1
                and contact.get("robot_n", 0) < 0.1
            )
            stable = now - self.loaded_since if ready and self.loaded_since is not None else 0
            progress = self.subtask_metrics(state, aboard, ready, stable)
            self.terminal = TaskResult(
                TaskStatus.FAILURE,
                "parcel_or_tray_lost",
                self.subtask_score_metrics(progress),
            )
            return self.terminal
        aboard, ready = self.cargo(state)
        tray = entities["tray"]
        contact = tray.get("contact_force_n") or {}
        ready = (
            ready
            and not tray.get("grasped", False)
            and tray.get("support_contact_n", {}).get("conveyor", 0) > 0.1
            and self.upward_support(tray, "conveyor") > 0.1
            and contact.get("robot_n", 0) < 0.1
        )
        self.loaded_since = (
            (now if self.loaded_since is None else self.loaded_since) if ready else None
        )
        stable = 0 if self.loaded_since is None else now - self.loaded_since
        metrics = {"aboard_count": len(aboard), "stable_s": stable, "tray_y_m": tray["position"][1]}
        if self.retrieval is not None:
            metrics["retrieved_stock_count"] = sum(self.retrieved(n) for n in self.stock)
        progress = self.subtask_metrics(state, aboard, ready, stable)
        metrics.update(self.subtask_score_metrics(progress))
        if tray["position"][1] >= self.config.departure_y_m:
            success = (
                now <= self.config.timeout_s
                and ready
                and stable >= self.config.required_dwell_s
                and tray["velocity"][1] > 0.001
            )
            progress["shipment_dispatched"] = bool(success)
            metrics.update(self.subtask_score_metrics(progress))
            self.terminal = TaskResult(
                TaskStatus.SUCCESS if success else TaskStatus.FAILURE,
                (
                    "dispatch_timeout"
                    if now > self.config.timeout_s
                    else "correct_parcels_dispatched"
                    if success
                    else "incorrect_or_unstable_shipment"
                ),
                metrics,
            )
        elif now >= self.config.timeout_s:
            self.terminal = TaskResult(TaskStatus.FAILURE, "dispatch_timeout", metrics)
        return self.terminal or TaskResult(TaskStatus.RUNNING, metrics=metrics)

    def expert_targets(self, selector, state, completed, context):
        if selector.startswith("prepare_dispatch_drawer:"):
            drawer_id = selector.partition(":")[2]
            opening = self._expert_drawer_open_m()
            if state["entities"][drawer_id]["displacement_m"] >= opening:
                # The next parcel may share the drawer just used. Reuse its
                # measured opening without a redundant close/open handle cycle.
                return [], True
            return [
                {
                    "key": drawer_id,
                    "drawer_id": drawer_id,
                    "clear_selector": "clear_open_drawers_except:" + drawer_id,
                    "open_threshold_m": opening,
                }
            ], True
        if selector == "clear_open_drawers" or selector.startswith("clear_open_drawers_except:"):
            excluded = selector.partition(":")[2]
            return [
                {"key": e.entity_id, "close_drawer_id": e.entity_id}
                for e in self.definitions
                if e.role == "mechanism"
                and e.entity_id != excluded
                and state["entities"][e.entity_id]["displacement_m"] > 0.03
            ], True
        if selector != "dispatch_stock":
            return super().expert_targets(selector, state, completed, context)
        tube = min(
            (n for n, tag in self.stock.items() if tag[0] == "tube"),
            key=lambda n: (
                self.origins[n][2],
                sum((self.origins[n][i] - self.origins["panda"][i]) ** 2 for i in (0, 1)),
            ),
        )
        carton = next(n for n, tag in self.stock.items() if tag == ("carton", 3))
        # Retrieve lower stock first so an open upper drawer cannot obstruct
        # the subsequent top-down grasp. This is an expert route, not a task rule.
        targets = sorted(
            ((tube, -0.065), (carton, 0.065)), key=lambda item: self.origins[item[0]][2]
        )
        return [
            dict(
                key=n,
                object_id=n,
                drawer_id=self.drawer_for[n],
                prepare_selector="prepare_dispatch_drawer:" + self.drawer_for[n],
                place_y=y,
                withdraw_position=[
                    self.origins[n][0],
                    self.origins[self.drawer_for[n]][1] - self._expert_withdraw_offset_y_m(),
                    self.origins[self.drawer_for[n]][2] + 0.27,
                ],
            )
            for n, y in targets
        ], True

    def expert_step(self, step, state):
        if step.get("skill") == "grasp" and step.get("object_id") in self.drawer_for:
            floor = self.origins[self.drawer_for[step["object_id"]]][2]
            step = {
                **step,
                "settings": {
                    **step.get("settings", {}),
                    "transport_height_m": floor + 0.27,
                    "retreat_height_m": floor + 0.27,
                },
            }
        return step

    def expert_condition(self, name, state, context, condition):
        if name == "dispatch_loaded":
            return self.cargo(state)[1]
        if name == "parcel_on_tray":
            return self.parcel_settled(
                state["entities"][condition["object_id"]],
                state["entities"]["tray"],
                condition["object_id"],
            )
        return super().expert_condition(name, state, context, condition)

    def video_labels(self, state):
        return (
            "Find one cylindrical parcel + rectangular parcel #3",
            f"Dispatch tray | t={state['sim_time_s']:.1f}s | success requires actual departure",
        )


class DrawerRetrievalHistory:
    """Track source-drawer support, access, and extraction in native scene snapshots."""

    def __init__(self, definitions, drawer_for):
        self.specs = {e.entity_id: e for e in definitions}
        self.drawer_for = dict(drawer_for)
        cabinet = self.specs["cabinet"]
        self.cabinet_rotation = self._rotation(cabinet)
        self.cabinet_position = np.asarray(cabinet.position)
        self.cabinet_half = np.asarray(cabinet.parameters["half_size"])
        self.progress = {
            name: {"source_supported": False, "source_accessible": False, "extracted": False}
            for name in drawer_for
        }
        self._last_time = None

    @staticmethod
    def _rotation(spec):
        from rbench.env.scene.objects import _rotation_matrix

        return np.asarray(
            _rotation_matrix(spec.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0)))
        )

    def _extents(self, name, rotation, directions, half):
        relative = directions.T @ rotation
        geometry = self.specs[name].parameters.get("containment_geometry")
        if geometry and geometry.get("type") == "cylinder":
            axis = geometry["axis"]
            return np.asarray(
                [
                    geometry["half_length_m"] * abs(row[axis])
                    + geometry["radius_m"] * np.linalg.norm(np.delete(row, axis))
                    for row in relative
                ]
            )
        return np.abs(relative) @ np.asarray(half)

    def observe(self, state):
        now = float(state["sim_time_s"])
        if not isfinite(now) or now < 0 or (self._last_time is not None and now < self._last_time):
            raise ValueError(
                "Retrieval history needs monotonic episode time; reset starts a new history"
            )
        if now == self._last_time:
            return
        self._last_time = now
        for name, drawer_id in self.drawer_for.items():
            progress = self.progress[name]
            if progress["extracted"]:
                continue
            item, drawer = (state["entities"][key] for key in (name, drawer_id))
            spec = self.specs[drawer_id]
            position = np.asarray(item["position"], dtype=float)
            rotation = np.asarray(item["rotation"], dtype=float)
            drawer_rotation = np.asarray(drawer["rotation"], dtype=float)
            center = (position - np.asarray(drawer["position"])) @ drawer_rotation
            extents = self._extents(name, rotation, drawer_rotation, item["half_size"])
            half = np.asarray(spec.parameters["half_size"][:2])
            if not all(np.all(np.isfinite(v)) for v in (center, extents, half)):
                continue
            inside_xy = bool(np.all(np.abs(center[:2]) + extents[:2] <= half + 0.003))
            floor = float(spec.parameters.get("support_height_m", 0.0))
            support = (item.get("support_contact_n") or {}).get(drawer_id)
            force = np.asarray((item.get("support_contact_force_w") or {}).get(drawer_id, []))
            supported = (
                inside_xy
                and floor - 0.008 <= center[2] - extents[2] <= floor + 0.016
                and isinstance(support, (int, float))
                and isfinite(support)
                and support > 0.05
                and force.shape == (3,)
                and np.all(np.isfinite(force))
                and float(force @ drawer_rotation[:, 2]) > 0.05
            )
            progress["source_supported"] |= bool(supported)
            local_axis = np.asarray(spec.parameters["axis"], dtype=float)
            axis = self._rotation(spec) @ local_axis
            axis /= np.linalg.norm(axis)
            front = float(
                self.cabinet_position @ axis
                + np.abs(self.cabinet_rotation.T @ axis) @ self.cabinet_half
            )
            item_radius = float(self._extents(name, rotation, axis[:, None], item["half_size"])[0])
            opening = drawer.get("displacement_m")
            envelope = spec.parameters["moving_parts"]
            top = max(p["position"][2] + p["half_size"][2] for p in envelope)
            exposed = (
                isinstance(opening, (int, float))
                and isfinite(opening)
                and opening > 0
                and inside_xy
                and float(position @ axis) - item_radius > front
                and center[2] - extents[2] >= floor - 0.008
                # The object must still intersect the drawer's opening height.
                # Opening a drawer underneath an already extracted hovering item
                # cannot retroactively establish passage through its cavity.
                and center[2] - extents[2] <= top + 0.002
            )
            progress["source_accessible"] |= bool(progress["source_supported"] and exposed)
            clear = bool(
                center[2] - extents[2] > top + 0.002
                or np.any(np.abs(center[:2]) - extents[:2] > half + 0.002)
            )
            support_gone = (
                isinstance(support, (int, float)) and isfinite(support) and 0 <= support < 0.05
            )
            progress["extracted"] |= bool(progress["source_accessible"] and clear and support_gone)

    def extracted(self, name):
        return self.progress[name]["extracted"]

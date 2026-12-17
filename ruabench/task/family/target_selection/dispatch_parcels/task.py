"""Retrieve numbered drawer stock and physically dispatch exactly two parcels."""

from collections import Counter
from dataclasses import replace
from math import isfinite, sqrt
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from ruabench.core.config import read_document
from ruabench.core.language import instruction_template
from ruabench.env.scene.scene_types import DeviceCommand
from ruabench.task.base import ContinuousTask, TaskResult, TaskStatus
from ruabench.task.shared.background_clutter import (
    bounds_after,
    main_view_projection,
    sample_background_clutter,
)
from ruabench.task.shared.scoring.score_window import ScoreWindow


class DrawerDispatchTask(ContinuousTask):
    task_id = "DRAWER-DISPATCH-01"
    subtask_weights = dict.fromkeys(
        ("carton_3_loaded", "cylinder_loaded", "correct_cargo_loaded", "shipment_dispatched"), 25
    )
    instruction = instruction_template("DRAWER-DISPATCH-01")
    config_fields = ContinuousTask.config_fields | {
        "stock",
        "belt_speed_m_s",
        "belt_start_s",
        "departure_y_m",
        "tray_inner_half_size_m",
        "tray_wall_height_m",
        "lost_height_m",
        "require_retrieval_history",
    }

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
                    or (
                        not isinstance((axis := g.get("axis")), (int, np.integer))
                        or isinstance(axis, (bool, np.bool_))
                    )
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
        task_root = Path(__file__).resolve().parents[3]
        camera = read_document(task_root.parent / "configs/cameras/standard.yaml")
        declaration = read_document(
            task_root / "config/target_selection/dispatch_parcels_single/task.yaml"
        )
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
        project = main_view_projection(camera)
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
        self._dispatch_substep = None
        self._substep_plan = None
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
        pos = item["position"]
        tpos = tray["position"]
        dx = pos[0] - tpos[0]
        dy = pos[1] - tpos[1]
        dz = pos[2] - tpos[2]
        tr = tray["rotation"]
        tr00, tr01, tr02 = tr[0][0], tr[0][1], tr[0][2]
        tr10, tr11, tr12 = tr[1][0], tr[1][1], tr[1][2]
        tr20, tr21, tr22 = tr[2][0], tr[2][1], tr[2][2]
        local = [
            tr00 * dx + tr10 * dy + tr20 * dz,
            tr01 * dx + tr11 * dy + tr21 * dz,
            tr02 * dx + tr12 * dy + tr22 * dz,
        ]
        ir = item["rotation"]
        ir00, ir01, ir02 = ir[0][0], ir[0][1], ir[0][2]
        ir10, ir11, ir12 = ir[1][0], ir[1][1], ir[1][2]
        ir20, ir21, ir22 = ir[2][0], ir[2][1], ir[2][2]
        m00 = tr00 * ir00 + tr10 * ir10 + tr20 * ir20
        m01 = tr00 * ir01 + tr10 * ir11 + tr20 * ir21
        m02 = tr00 * ir02 + tr10 * ir12 + tr20 * ir22
        m10 = tr01 * ir00 + tr11 * ir10 + tr21 * ir20
        m11 = tr01 * ir01 + tr11 * ir11 + tr21 * ir21
        m12 = tr01 * ir02 + tr11 * ir12 + tr21 * ir22
        m20 = tr02 * ir00 + tr12 * ir10 + tr22 * ir20
        m21 = tr02 * ir01 + tr12 * ir11 + tr22 * ir21
        m22 = tr02 * ir02 + tr12 * ir12 + tr22 * ir22
        geometry = self.geometry.get(object_id)
        if geometry:
            axis = geometry["axis"]
            hl = geometry["half_length_m"]
            rad = geometry["radius_m"]
            # Exact cylinder support function: axial roll must not inflate its radius.
            if axis == 0:
                extents = [
                    hl * abs(m00) + rad * sqrt(m01 * m01 + m02 * m02),
                    hl * abs(m10) + rad * sqrt(m11 * m11 + m12 * m12),
                    hl * abs(m20) + rad * sqrt(m21 * m21 + m22 * m22),
                ]
            elif axis == 1:
                extents = [
                    hl * abs(m01) + rad * sqrt(m00 * m00 + m02 * m02),
                    hl * abs(m11) + rad * sqrt(m10 * m10 + m12 * m12),
                    hl * abs(m21) + rad * sqrt(m20 * m20 + m22 * m22),
                ]
            else:
                extents = [
                    hl * abs(m02) + rad * sqrt(m00 * m00 + m01 * m01),
                    hl * abs(m12) + rad * sqrt(m10 * m10 + m11 * m11),
                    hl * abs(m22) + rad * sqrt(m20 * m20 + m21 * m21),
                ]
        else:
            hx, hy, hz = item["half_size"]
            extents = [
                abs(m00) * hx + abs(m01) * hy + abs(m02) * hz,
                abs(m10) * hx + abs(m11) * hy + abs(m12) * hz,
                abs(m20) * hx + abs(m21) * hy + abs(m22) * hz,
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
        entities = state["entities"]
        tray = entities["tray"]
        inner_x, inner_y = self.config.tray_inner_half_size_m
        aboard = []
        # Also count held/stacked extra parcels and task-owned background props.
        for name in self.stock:
            local, extent = self.tray_local(entities[name], tray, name)
            if (
                abs(local[0]) < inner_x + extent[0]
                and abs(local[1]) < inner_y + extent[1]
                and local[2] + extent[2] >= 0
                and local[2] - extent[2] < 0.22
            ):
                aboard.append(name)
        for name, ent in entities.items():
            if name.startswith("background_clutter_") and name not in self.stock:
                local, extent = self.tray_local(ent, tray, name)
                if (
                    abs(local[0]) < inner_x + extent[0]
                    and abs(local[1]) < inner_y + extent[1]
                    and local[2] + extent[2] >= 0
                    and local[2] - extent[2] < 0.22
                ):
                    aboard.append(name)
        correct = (
            len(aboard) == 2
            and sum(self.stock.get(n, (None, None))[0] == "tube" for n in aboard) == 1
            and sum(self.stock.get(n) == ("carton", 3) for n in aboard) == 1
        )
        return aboard, correct and all(
            self.retrieved(n) and self.parcel_settled(entities[n], tray, n) for n in aboard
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

    def step_substep_events(self, scene, dt, sim_time_s):
        previous = self._dispatch_substep
        if self.terminal or (previous is not None and previous[4] != TaskStatus.RUNNING):
            return
        state = self._read_dispatch(scene, dt, sim_time_s)
        self._dispatch_substep = self._observe_dispatch(state)

    def _read_dispatch(self, scene, dt, sim_time_s):
        plan = getattr(self, "_substep_plan", None)
        plan_key = (id(self.retrieval), len(self.stock))
        if plan is None or plan[0] != plan_key:
            drawers = (
                tuple(dict.fromkeys(self.retrieval.drawer_for.values())) if self.retrieval else ()
            )
            # Background clutter rests outside the conveyor/drawer workspace; checked at 20Hz.
            names = ("tray", *self.stock, *drawers)
            joints = tuple((name, "displacement_m") for name in drawers)
            plan = (plan_key, names, joints)
            self._substep_plan = plan
        _, names, joints = plan
        return scene.read_substep_state(names, dt, sim_time_s, joints=joints)

    def begin_score_window(self, length):
        if self.terminal:
            return None
        return ScoreWindow(self, length, self._read_dispatch, self._dispatch_window)

    def _dispatch_window(self, frames, dt):
        import numpy as np

        names = (*self.stock, "tray")
        heights = np.asarray(
            [[s["entities"][n]["position"][2] for n in names] for s in frames], dtype=np.float64
        )
        dropped = (heights < self.config.lost_height_m).any(axis=1)
        for state, lost in zip(frames, dropped, strict=True):
            self._dispatch_substep = self._observe_dispatch(state, lost=bool(lost))
            if self._dispatch_substep[4] != TaskStatus.RUNNING:
                break

    def _observe_dispatch(self, state, *, lost=None):
        now, entities = state["sim_time_s"], state["entities"]
        if self.retrieval is not None:
            self.retrieval.observe(state)
        if lost is None:
            lost = any(
                entities[n]["position"][2] < self.config.lost_height_m
                for n in (*self.stock, "tray")
            )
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
        if not lost:
            self.loaded_since = (
                (now if self.loaded_since is None else self.loaded_since) if ready else None
            )
        stable = now - self.loaded_since if ready and self.loaded_since is not None else 0
        if lost:
            status, reason = TaskStatus.FAILURE, "parcel_or_tray_lost"
        elif tray["position"][1] >= self.config.departure_y_m:
            if now > self.config.timeout_s:
                status, reason = TaskStatus.FAILURE, "dispatch_timeout"
            elif ready and stable >= self.config.required_dwell_s and tray["velocity"][1] > 0.001:
                status, reason = TaskStatus.SUCCESS, "correct_parcels_dispatched"
            else:
                status, reason = TaskStatus.FAILURE, "incorrect_or_unstable_shipment"
        elif now >= self.config.timeout_s:
            status, reason = TaskStatus.FAILURE, "dispatch_timeout"
        else:
            status, reason = TaskStatus.RUNNING, ""
        return state, aboard, ready, stable, status, reason

    def _evaluate_dispatch(self, state):
        if self.terminal:
            return self.terminal
        observation = self._dispatch_substep
        if observation is None or (
            observation[4] == TaskStatus.RUNNING
            and state["sim_time_s"] - observation[0]["sim_time_s"] > 1e-9
        ):
            observation = self._observe_dispatch(state)
        elif observation[4] == TaskStatus.RUNNING:
            sub_entities = observation[0]["entities"]
            entities = state["entities"]
            tray_pos = entities["tray"]["position"]
            inner_x, inner_y = self.config.tray_inner_half_size_m
            for name, ent in entities.items():
                if name.startswith("background_clutter_") and name not in sub_entities:
                    pos = ent["position"]
                    if (
                        abs(pos[0] - tray_pos[0]) < inner_x + 0.25
                        and abs(pos[1] - tray_pos[1]) < inner_y + 0.25
                    ):
                        observation = self._observe_dispatch(state)
                        break
        state, aboard, ready, stable, status, reason = observation
        metrics = {}
        if reason != "parcel_or_tray_lost":
            metrics.update(
                aboard_count=len(aboard),
                stable_s=stable,
                tray_y_m=state["entities"]["tray"]["position"][1],
            )
            if self.retrieval is not None:
                metrics["retrieved_stock_count"] = sum(self.retrieved(n) for n in self.stock)
        progress = self.subtask_metrics(
            state, aboard, ready, stable, dispatched=status == TaskStatus.SUCCESS
        )
        metrics.update(self.subtask_score_metrics(progress))
        result = TaskResult(status, reason, metrics)
        if status != TaskStatus.RUNNING:
            self.terminal = result
        return result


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
        self._drawer_geom = {}
        for drawer_id in dict.fromkeys(self.drawer_for.values()):
            spec = self.specs[drawer_id]
            half_x = float(spec.parameters["half_size"][0])
            half_y = float(spec.parameters["half_size"][1])
            floor = float(spec.parameters.get("support_height_m", 0.0))
            local_axis = np.asarray(spec.parameters["axis"], dtype=float)
            axis_arr = self._rotation(spec) @ local_axis
            axis_arr = axis_arr / np.linalg.norm(axis_arr)
            front = float(
                self.cabinet_position @ axis_arr
                + np.abs(self.cabinet_rotation.T @ axis_arr) @ self.cabinet_half
            )
            envelope = spec.parameters["moving_parts"]
            top = max(float(p["position"][2]) + float(p["half_size"][2]) for p in envelope)
            self._drawer_geom[drawer_id] = (
                half_x,
                half_y,
                floor,
                top,
                (float(axis_arr[0]), float(axis_arr[1]), float(axis_arr[2])),
                front,
            )
        self._cyl_geom = {}
        for name in self.drawer_for:
            geom = self.specs[name].parameters.get("containment_geometry")
            if geom and geom.get("type") == "cylinder":
                self._cyl_geom[name] = (
                    int(geom["axis"]),
                    float(geom["half_length_m"]),
                    float(geom["radius_m"]),
                )
            else:
                self._cyl_geom[name] = None

    @staticmethod
    def _rotation(spec):
        from ruabench.env.scene.objects import rotation_matrix

        return np.asarray(
            rotation_matrix(spec.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0)))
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
        entities = state["entities"]
        for name, drawer_id in self.drawer_for.items():
            progress = self.progress[name]
            if progress["extracted"]:
                continue
            item = entities[name]
            drawer = entities[drawer_id]
            half_x, half_y, floor, top, (ax0, ax1, ax2), front = self._drawer_geom[drawer_id]
            if not (isfinite(half_x) and isfinite(half_y)):
                continue
            ipos = item["position"]
            dpos = drawer["position"]
            px, py, pz = float(ipos[0]), float(ipos[1]), float(ipos[2])
            dx = px - float(dpos[0])
            dy = py - float(dpos[1])
            dz = pz - float(dpos[2])
            dr = drawer["rotation"]
            dr00, dr01, dr02 = float(dr[0][0]), float(dr[0][1]), float(dr[0][2])
            dr10, dr11, dr12 = float(dr[1][0]), float(dr[1][1]), float(dr[1][2])
            dr20, dr21, dr22 = float(dr[2][0]), float(dr[2][1]), float(dr[2][2])
            cx = dx * dr00 + dy * dr10 + dz * dr20
            cy = dx * dr01 + dy * dr11 + dz * dr21
            cz = dx * dr02 + dy * dr12 + dz * dr22
            ir = item["rotation"]
            r00, r01, r02 = float(ir[0][0]), float(ir[0][1]), float(ir[0][2])
            r10, r11, r12 = float(ir[1][0]), float(ir[1][1]), float(ir[1][2])
            r20, r21, r22 = float(ir[2][0]), float(ir[2][1]), float(ir[2][2])
            m00 = dr00 * r00 + dr10 * r10 + dr20 * r20
            m01 = dr00 * r01 + dr10 * r11 + dr20 * r21
            m02 = dr00 * r02 + dr10 * r12 + dr20 * r22
            m10 = dr01 * r00 + dr11 * r10 + dr21 * r20
            m11 = dr01 * r01 + dr11 * r11 + dr21 * r21
            m12 = dr01 * r02 + dr11 * r12 + dr21 * r22
            m20 = dr02 * r00 + dr12 * r10 + dr22 * r20
            m21 = dr02 * r01 + dr12 * r11 + dr22 * r21
            m22 = dr02 * r02 + dr12 * r12 + dr22 * r22
            cyl = self._cyl_geom[name]
            if cyl is not None:
                c_axis, half_len, rad = cyl
                if c_axis == 0:
                    ex = half_len * abs(m00) + rad * sqrt(m01 * m01 + m02 * m02)
                    ey = half_len * abs(m10) + rad * sqrt(m11 * m11 + m12 * m12)
                    ez = half_len * abs(m20) + rad * sqrt(m21 * m21 + m22 * m22)
                elif c_axis == 1:
                    ex = half_len * abs(m01) + rad * sqrt(m00 * m00 + m02 * m02)
                    ey = half_len * abs(m11) + rad * sqrt(m10 * m10 + m12 * m12)
                    ez = half_len * abs(m21) + rad * sqrt(m20 * m20 + m22 * m22)
                else:
                    ex = half_len * abs(m02) + rad * sqrt(m00 * m00 + m01 * m01)
                    ey = half_len * abs(m12) + rad * sqrt(m10 * m10 + m11 * m11)
                    ez = half_len * abs(m22) + rad * sqrt(m20 * m20 + m21 * m21)
                hx = hy = hz = 0.0
            else:
                ihalf = item["half_size"]
                hx, hy, hz = float(ihalf[0]), float(ihalf[1]), float(ihalf[2])
                ex = abs(m00) * hx + abs(m01) * hy + abs(m02) * hz
                ey = abs(m10) * hx + abs(m11) * hy + abs(m12) * hz
                ez = abs(m20) * hx + abs(m21) * hy + abs(m22) * hz
            if not (
                isfinite(cx)
                and isfinite(cy)
                and isfinite(cz)
                and isfinite(ex)
                and isfinite(ey)
                and isfinite(ez)
            ):
                continue
            inside_xy = abs(cx) + ex <= half_x + 0.003 and abs(cy) + ey <= half_y + 0.003
            bottom = cz - ez
            support = (item.get("support_contact_n") or {}).get(drawer_id)
            support_valid = isinstance(support, (int, float)) and isfinite(support)
            if not progress["source_supported"]:
                if (
                    inside_xy
                    and floor - 0.008 <= bottom <= floor + 0.016
                    and support_valid
                    and support > 0.05
                ):
                    force = (item.get("support_contact_force_w") or {}).get(drawer_id)
                    if force is not None and len(force) == 3:
                        fx, fy, fz = float(force[0]), float(force[1]), float(force[2])
                        if (
                            isfinite(fx)
                            and isfinite(fy)
                            and isfinite(fz)
                            and (fx * dr02 + fy * dr12 + fz * dr22) > 0.05
                        ):
                            progress["source_supported"] = True
            if progress["source_supported"] and not progress["source_accessible"]:
                opening = drawer.get("displacement_m")
                if (
                    isinstance(opening, (int, float))
                    and isfinite(opening)
                    and opening > 0
                    and inside_xy
                    and bottom >= floor - 0.008
                    # The object must still intersect the drawer's opening height.
                    # Opening a drawer underneath an already extracted hovering item
                    # cannot retroactively establish passage through its cavity.
                    and bottom <= top + 0.002
                ):
                    a0 = ax0 * r00 + ax1 * r10 + ax2 * r20
                    a1 = ax0 * r01 + ax1 * r11 + ax2 * r21
                    a2 = ax0 * r02 + ax1 * r12 + ax2 * r22
                    if cyl is not None:
                        c_axis, half_len, rad = cyl
                        if c_axis == 0:
                            item_radius = half_len * abs(a0) + rad * sqrt(a1 * a1 + a2 * a2)
                        elif c_axis == 1:
                            item_radius = half_len * abs(a1) + rad * sqrt(a0 * a0 + a2 * a2)
                        else:
                            item_radius = half_len * abs(a2) + rad * sqrt(a0 * a0 + a1 * a1)
                    else:
                        item_radius = abs(a0) * hx + abs(a1) * hy + abs(a2) * hz
                    if (px * ax0 + py * ax1 + pz * ax2) - item_radius > front:
                        progress["source_accessible"] = True
            if progress["source_accessible"]:
                clear = (
                    bottom > top + 0.002
                    or abs(cx) - ex > half_x + 0.002
                    or abs(cy) - ey > half_y + 0.002
                )
                if clear and support_valid and 0 <= support < 0.05:
                    progress["extracted"] = True

    def extracted(self, name):
        return self.progress[name]["extracted"]

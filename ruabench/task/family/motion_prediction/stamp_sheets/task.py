from math import pi, sqrt
from typing import ClassVar

from ruabench.core.config import as_float, as_vec
from ruabench.core.language import instruction_template
from ruabench.env.scene.objects.substep import read_substep_kinematics_batch
from ruabench.env.scene.physics.contacts import is_contact_grasped
from ruabench.task.base import TaskResult, TaskStatus, copy_state_fields
from ruabench.task.family.motion_prediction.stamp_sheets import layout as _layout
from ruabench.task.family.motion_prediction.stamp_sheets import print_mark as _print
from ruabench.task.family.motion_prediction.stamp_sheets import scoring as _scoring
from ruabench.task.family.motion_prediction.stamp_sheets.layout import (
    PaperState,
    resolve_w_u08_asset,
    sample_document,
    stamp_bundle,
    stamp_metadata,
)
from ruabench.task.family.motion_prediction.stamp_sheets.print_mark import (
    DOCUMENTS,
    EDGE_M,
    PAPER_HALF_M,
    PICKUP_REGION_M,
    STAMP_CODES,
    TARGET_EXTENT_M,
    TARGET_SIZE_M,
    evidence,
    ink_command,
    ink_coverage,
    ink_pattern,
    print_frame,
    relative,
    rotate,
    wrap,
)
from ruabench.task.family.motion_prediction.stamp_sheets.scoring import evaluate_stamp
from ruabench.task.shared.assembly import AssemblyTask
from ruabench.task.shared.scoring import progress_result, weighted_score
from ruabench.task.shared.scoring.score_window import ScoreWindow

_clip_ink = _print.clip_ink
_print_frame = _print.compute_print_frame
_stamp_world_geometry = _print.stamp_world_geometry
_distractor_pose = _layout.distractor_pose
_dual_stamp_evidence = _scoring.dual_stamp_evidence
_evaluate_dual_stamp = _scoring.evaluate_dual_stamp

__all__ = [
    "DOCUMENTS",
    "DualStampTask",
    "EDGE_M",
    "PAPER_HALF_M",
    "PICKUP_REGION_M",
    "PaperState",
    "STAMP_CODES",
    "TARGET_EXTENT_M",
    "TARGET_SIZE_M",
    "Task",
    "_clip_ink",
    "evaluate_stamp",
    "evidence",
    "ink_command",
    "ink_coverage",
    "ink_pattern",
    "print_frame",
    "relative",
    "rotate",
    "sample_document",
    "stamp_bundle",
    "stamp_metadata",
    "wrap",
]


class Task(AssemblyTask):
    task_id = "W-U08"
    instruction = instruction_template("W-U08")
    subtask_weights = {"blank_paper_1": 45, "blank_paper_2": 45, "completion": 10}
    kind_choices: ClassVar[set[str]] = {"stamp"}
    document_pickup_limits = (-0.34, -0.10, -0.55, 0.55)
    config_fields = AssemblyTask.config_fields | {
        "stamp_variant",
        "press_dwell_s",
        "lift_clearance_m",
        "lift_dwell_s",
        "target_xy_extent_m",
        "pickup_region_xy_m",
        "max_ink_outside_fraction",
        "target_size_xy_m",
        "paper_asset",
        "paper_count",
        "prestamped_count",
        "paper_spacing_m",
        "first_paper_y_m",
        "clutter_assets",
        "clutter_count",
    }

    @property
    def stamp_info(self):
        return stamp_metadata(self.config.stamp_variant)

    def paper_asset_bundle(self):
        return resolve_w_u08_asset(self.config.paper_asset).parent

    def stamp_target(self, paper_id="carrier0"):
        return self.papers[paper_id].target

    def validate_config(self):
        super().validate_config()
        if self.config.stamp_variant not in STAMP_CODES:
            raise ValueError("Select a reviewed stamp")
        for key, lo, hi in [
            ("press_dwell_s", 0.2, 1),
            ("lift_clearance_m", 0.03, 0.1),
            ("lift_dwell_s", 0.1, 1),
            ("max_ink_outside_fraction", 0, 1),
        ]:
            try:
                as_float(self.config[key], key, min_value=lo, max_value=hi)
            except ValueError:
                raise ValueError("invalid stamp gate " + key) from None
        region = self.config.pickup_region_xy_m
        limits = self.document_pickup_limits
        if len(region) != 4 or not (
            limits[0] <= region[0] < region[1] <= limits[1]
            and limits[2] <= region[2] < region[3] <= limits[3]
        ):
            raise ValueError("stamp pickup region exceeds clear desk")
        try:
            extent = as_vec(tuple(self.config.target_xy_extent_m), 2, "target_xy_extent_m")
            for value, limit in zip(extent, (0.072, 0.041), strict=True):
                as_float(value, "target extent", min_value=0, max_value=limit + 1e-12)
        except (TypeError, ValueError):
            raise ValueError("invalid target range") from None
        if list(self.config.target_size_xy_m) != list(TARGET_SIZE_M):
            raise ValueError("W-U08 requires a 56mm square target")
        if self.config.paper_count != 5 or self.config.prestamped_count != 3:
            raise ValueError("W-U08 requires five sheets, three already stamped")
        if not 0.18 <= self.config.paper_spacing_m <= 0.25:
            raise ValueError("Paper spacing must prevent carrier overlap")

    def sample_episode(self, seed):
        return _layout.sample_episode(self, seed)

    def scene_spec(self):
        return _layout.scene_spec(self)

    def reset(self, context, rng):
        super().reset(context, rng)
        self._robot_contact_metadata = getattr(context, "robot_contact_metadata", None)
        self._substep_stamp_results = None
        self._stamp_contacts = None
        for entity in self.definitions:
            if entity.entity_id.startswith("clutter"):
                context.set_initial_pose(
                    entity.entity_id, entity.position, entity.parameters["initial_orientation_wxyz"]
                )
        self.papers = {
            name: PaperState(
                target=paper.target,
                document=paper.document,
                prestamped=paper.prestamped,
                mark_count=int(paper.prestamped),
            )
            for name, paper in self.papers.items()
        }
        self._static_paper_state = None
        self.preset_ink_sent = set()
        for name, paper in self.papers.items():
            if paper.prestamped:
                context.get(name).apply_visual(ink_command(self.preset_ink(name), name))
                self.preset_ink_sent.add(name)

    def _sample_clutter(self, seed):
        return _layout.sample_clutter(self, seed)

    def preset_ink(self, name):
        cx, cy = self.papers[name].target["xy_m"]
        hx, hy = [s / 2 for s in print_frame(self.stamp_info)["size_xy_m"]]
        return dict(
            center_xy_m=[cx, cy],
            yaw_rad=0.0,
            footprint_paper_xy_m=[
                [cx + x, cy + y] for x, y in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))
            ],
        )

    def update(self, state, dt):
        commands = list(AssemblyTask.update(self, state, dt))
        for name, attempt in self.papers.items():
            if attempt.prestamped and name not in self.preset_ink_sent:
                commands.append(ink_command(self.preset_ink(name), name))
                self.preset_ink_sent.add(name)
            if attempt.ink and not attempt.ink_sent:
                part = "moving/ink_mark" if attempt.mark_count == 1 else "moving/ink_repeat"
                commands.append(ink_command(attempt.ink, name, part))
                attempt.ink_sent = True
        return tuple(commands)

    def step_substep_events(self, scene, dt, sim_time_s):
        if self.outcome:
            return
        previous = self._substep_stamp_results
        if previous is not None and (
            previous[0] or previous[1] == self.config.paper_count - self.config.prestamped_count
        ):
            return
        state = self._read_stamp(scene, dt, sim_time_s)
        self._substep_stamp_results = self._advance_stamps(state)

    def begin_score_window(self, length):
        if self.task_id != "W-U08" or self.outcome:
            return None
        return ScoreWindow(self, length, self._read_stamp, self._stamp_window)

    def _stamp_window(self, frames, dt):
        import numpy as np

        items = [state["entities"]["part0"] for state in frames]
        frame = print_frame(self.stamp_info)
        # Transform all face corners in a single operation. Keep press,
        # imprint and release transitions ordered by physics time.
        points = np.asarray((frame["center_m"], *frame["corners_m"]), dtype=np.float64)
        pos = np.asarray([item["position"] for item in items], dtype=np.float64)
        rot = np.asarray([item["rotation"] for item in items], dtype=np.float64)
        offset = (rot[:, None, :, :] * points[None, :, None, :]).sum(axis=3)
        world = (pos[:, None, :] + offset).tolist()
        centers = offset[:, 0, :].tolist()
        count = self.config.paper_count - self.config.prestamped_count
        from math import cos, sin

        yaw = frame["yaw_rad"]
        axis = [cos(yaw), sin(yaw), 0.0]
        targets = {
            n: dict(a.target, size_xy_m=tuple(a.target["size_xy_m"]))
            for n, a in self.papers.items()
        }
        for i, state in enumerate(frames):
            item = items[i]
            xaxis = rotate(item["rotation"], axis)
            velocity = item["velocity"]
            omega = item["angular_velocity"]
            center = centers[i]
            face_velocity = [
                velocity[k]
                + omega[(k + 1) % 3] * center[(k + 2) % 3]
                - omega[(k + 2) % 3] * center[(k + 1) % 3]
                for k in range(3)
            ]
            geometry = (frame, world[i][0], world[i][1:], xaxis, face_velocity)
            result = self._advance_stamps(state, geometry, targets)
            self._substep_stamp_results = result
            if result[0] or result[1] == count:
                break

    def _read_stamp(self, scene, dt, sim_time_s):
        stamp = scene.get("part0")
        offset = scene.loader.offset
        robot = self._robot_contact_metadata
        entities = {}
        paths = {}
        names = ("part0", *self.papers)
        rows = read_substep_kinematics_batch((scene.get(name) for name in names), dt)
        for name, (position, _, rotation, velocity, angular_velocity) in zip(
            names, rows, strict=True
        ):
            entities[name] = dict(
                position=tuple(p - delta for p, delta in zip(position, offset, strict=True)),
                rotation=rotation,
                velocity=velocity,
                angular_velocity=angular_velocity,
            )
            paths[name] = scene.entity_specs[name].prim_path + (
                "/moving" if name in self.papers else ""
            )
        entities["part0"].update(
            grasped=is_contact_grasped(stamp.read_substep_contact_force(robot)),
            support_contact_n={
                name: stamp.read_substep_support_contact(name, robot) for name in self.papers
            },
        )
        return dict(
            sim_time_s=sim_time_s,
            entities=entities,
            assembly=dict(paths=paths),
            contact_pairs=tuple(scene.contact_pairs.get_pairs()),
        )

    def _print_contacts(self, state, info):
        """Reuse only path matches. Forces and press evidence are sampled every step."""
        paths = state["assembly"]["paths"]
        layout = (
            paths["part0"],
            tuple(info["print_colliders"]),
            tuple((name, paths[name]) for name in self.papers),
        )
        pairs = tuple(state.get("contact_pairs", ()))
        cached = getattr(self, "_stamp_contacts", None)
        same_layout = cached is not None and cached[0] == layout
        if same_layout and cached[1] == pairs:
            return cached[2]
        # Keep the fast tuple comparison above for live PhysX snapshots.
        # JSON replay rows are lists. Freeze them before comparing or retaining them.
        pairs = tuple(map(tuple, pairs))
        if same_layout and cached[1] == pairs:
            return cached[2]

        # Scan the scene once. touching_paths still checks exact path boundaries,
        # descendants, both orientations and print collider order on this subset.
        surfaces = tuple(paths[name] + "/paper_surface" for name in self.papers)
        root = paths["part0"] + "/"
        candidates = [
            (a, b)
            for a, b in pairs
            if (a.startswith(surfaces) and b.startswith(root))
            or (b.startswith(surfaces) and a.startswith(root))
        ]
        if candidates:
            snapshot = {"assembly": state["assembly"], "contact_pairs": candidates}
            matches = {
                name: tuple(_print.print_contacts(snapshot, info, name)) for name in self.papers
            }
        else:
            matches = dict.fromkeys(self.papers, ())
        self._stamp_contacts = layout, pairs, matches
        return matches

    def _advance_stamps(self, state, geometry=None, targets=None):
        failures, successes = [], 0
        stamp_info = self.stamp_info
        contacts = self._print_contacts(state, stamp_info)
        stamp_geometry = geometry or _stamp_world_geometry(state["entities"]["part0"], stamp_info)
        for name, attempt in self.papers.items():
            result = evaluate_stamp(
                attempt,
                state,
                self.config,
                stamp_info,
                targets[name] if targets is not None else self.papers[name].target,
                name,
                pattern=self.ink_pattern,
                required=not attempt.prestamped,
                stamp_geometry=stamp_geometry,
                contact_names=contacts[name],
            )
            if result.status == TaskStatus.FAILURE:
                failures.append((name, result))
            if not attempt.prestamped:
                successes += result.status == TaskStatus.SUCCESS
        return failures, successes

    def evaluate(self, state):
        if self.outcome:
            return self.outcome
        results = getattr(self, "_substep_stamp_results", None)
        if results is None:
            results = self._advance_stamps(state)
        self._substep_stamp_results = None
        failures, successes = results
        metrics = {}
        if failures:
            name, result = failures[0]
            status, reason = TaskStatus.FAILURE, result.reason
            metrics["paper_index"] = int(name[7:])
        elif successes == self.config.paper_count - self.config.prestamped_count:
            status, reason = TaskStatus.SUCCESS, "all_blank_papers_stamped_and_lifted"
        else:
            status, reason = TaskStatus.RUNNING, ""
        # Number the two blank papers in scene order, independent of stamping order.
        checks = {"completion": status == TaskStatus.SUCCESS}
        for i, (name, attempt) in enumerate(
            ((name, attempt) for name, attempt in self.papers.items() if not attempt.prestamped), 1
        ):
            checks[f"blank_paper_{i}"] = "lift" in attempt.completed
            metrics[f"blank_{i}_paper_index"] = int(name[7:])
        score, breakdown = weighted_score(status, self.subtask_weights, checks)
        result = TaskResult(status, reason, {**metrics, **breakdown}, score=score)
        if status != TaskStatus.RUNNING:
            self.outcome = result
        return result

    def state_fields(self):
        static_papers = getattr(self, "_static_paper_state", None)
        if static_papers is None or set(static_papers) != set(self.papers):
            static_papers = {
                name: (copy_state_fields(p.target), copy_state_fields(p.document))
                for name, p in self.papers.items()
            }
            self._static_paper_state = static_papers
        papers_out = {}
        for name, p in self.papers.items():
            target_cp, doc_cp = static_papers[name]
            ev = p.stamp_evidence
            if ev:
                ev_cp = {
                    **ev,
                    "face_center_paper_m": list(ev["face_center_paper_m"]),
                    "footprint_paper_xy_m": [list(pt) for pt in ev["footprint_paper_xy_m"]],
                    "print_contact_colliders": list(ev["print_contact_colliders"]),
                }
            else:
                ev_cp = {}
            papers_out[name] = dict(
                target=target_cp,
                document=doc_cp,
                prestamped=p.prestamped,
                imprint=p.imprint,
                ink=p.ink,
                mark_count=p.mark_count,
                complete=bool(p.outcome and p.outcome.status == TaskStatus.SUCCESS),
                evidence=ev_cp,
            )
        result = super().state_fields()
        result["operation"] = dict(kind="stamp", papers=papers_out)
        return result

    def subtask_progress(self, state, result):
        if not getattr(self, "dual_stamps", False):
            return None
        blank = [name for name, paper in self.papers.items() if not paper.prestamped]
        stages = {}
        for name, imprint, lift in _blank_paper_weights(blank):
            attempt = self.papers[name]
            stages[f"{name}_imprinted"] = (imprint, attempt.imprint)
            stages[f"{name}_lifted"] = (lift, "lift" in attempt.completed)
        return stages


def _blank_paper_weights(names):
    """Split the imprint and lift budgets in the sampled blank-paper order."""
    blank = list(names)
    if not blank:
        return
    imprint, imprint_remainder = divmod(54, len(blank))
    lift, lift_remainder = divmod(36, len(blank))
    for i, name in enumerate(blank):
        yield name, imprint + int(i < imprint_remainder), lift + int(i < lift_remainder)


class DualStampTask(Task):
    task_id = "W-U08-DUAL"
    config_fields = Task.config_fields | {"dual_stamps"}

    # The same instruction is supplied by the dual task's language resource.
    instruction = "Stamp each unstamped sheet inside its marked box."

    @property
    def dual_stamps(self):
        return getattr(self.config, "dual_stamps", False)

    @property
    def subtask_weights(self):
        if not self.dual_stamps:
            return super().subtask_weights
        papers = getattr(self, "papers", None) or {}
        blank_names = [name for name, paper in papers.items() if not paper.prestamped]
        if not blank_names:
            count = max(
                1,
                int(getattr(self.config, "paper_count", 2))
                - int(getattr(self.config, "prestamped_count", 0)),
            )
            blank_names = [f"carrier{i}" for i in range(count)]
        weights = {}
        for name, imprint, lift in _blank_paper_weights(blank_names):
            weights[f"{name}_imprinted"] = imprint
            weights[f"{name}_lifted"] = lift
        weights["native"] = 100 - sum(weights.values())
        return weights

    @property
    def stamp_ids(self):
        return ("part0", "part1") if self.dual_stamps else ("part0",)

    def sample_episode(self, seed):
        return _layout.dual_sample_episode(self, seed)

    def scene_spec(self):
        return _layout.dual_scene_spec(self)

    def reset(self, context, rng):
        AssemblyTask.reset(self, context, rng)
        self._robot_contact_metadata = getattr(context, "robot_contact_metadata", None)
        self._substep_stamp_results = None
        self.unassigned_press_since = {}
        self.simultaneous_press_since = None
        self.simultaneous_press_s = 0.0
        for entity in self.definitions:
            if entity.entity_id.startswith("clutter"):
                context.set_initial_pose(
                    entity.entity_id, entity.position, entity.parameters["initial_orientation_wxyz"]
                )
        self.papers = {
            name: PaperState(
                target=paper.target,
                document=paper.document,
                prestamped=paper.prestamped,
                mark_count=int(paper.prestamped),
            )
            for name, paper in self.papers.items()
        }
        self._static_paper_state = None
        self.preset_ink_sent = set()
        for name, paper in self.papers.items():
            if paper.prestamped:
                context.get(name).apply_visual(ink_command(self.preset_ink(name), name))
                self.preset_ink_sent.add(name)

    def _is_stamp_aligned(self, state, paper_id, *, pos_tol_m=0.0035):
        paper = self.papers[paper_id]
        region = paper.target
        stamp_id = self.stamp_assignments.get(paper_id, "part0")
        d = _dual_stamp_evidence(state, self.stamp_info, region, paper_id, stamp_id=stamp_id)
        error = sqrt(sum((d["face_center_paper_m"][i] - region["xy_m"][i]) ** 2 for i in (0, 1)))
        return bool(
            state["entities"][stamp_id].get("grasped")
            and error <= pos_tol_m
            and 0.004 <= d["face_height_m"] <= 0.014
            and d["tilt_rad"] <= pi / 60
            and d["yaw_error_rad"] <= pi / 60
            and d["footprint_inside_target"]
        )

    def _sample_clutter(self, seed):
        return _layout.dual_sample_clutter(self, seed)

    def update(self, state, dt):
        commands = list(AssemblyTask.update(self, state, dt))
        for name, attempt in self.papers.items():
            if attempt.prestamped and name not in self.preset_ink_sent:
                commands.append(ink_command(self.preset_ink(name), name))
                self.preset_ink_sent.add(name)
            if attempt.ink and not attempt.ink_sent:
                part = "moving/ink_mark" if attempt.mark_count == 1 else "moving/ink_repeat"
                commands.append(ink_command(attempt.ink, name, part))
                attempt.ink_sent = True
        return tuple(commands)

    def step_substep_events(self, scene, dt, sim_time_s):
        if self.outcome:
            return
        previous = getattr(self, "_substep_stamp_results", None)
        if previous is not None and (
            previous[0]
            or previous[2] is not None
            or previous[1] == self.config.paper_count - self.config.prestamped_count
        ):
            return
        offset = scene.loader.offset
        robot = getattr(self, "_robot_contact_metadata", None)
        entities = {}
        paths = {}
        names = (*self.stamp_ids, *self.papers)
        rows = read_substep_kinematics_batch((scene.get(name) for name in names), dt)
        for name, (position, _, rotation, velocity, angular_velocity) in zip(
            names, rows, strict=True
        ):
            entities[name] = dict(
                position=tuple(p - delta for p, delta in zip(position, offset, strict=True)),
                rotation=rotation,
                velocity=velocity,
                angular_velocity=angular_velocity,
            )
            paths[name] = scene.entity_specs[name].prim_path + (
                "/moving" if name in self.papers else ""
            )
        for stamp_id in self.stamp_ids:
            stamp = scene.get(stamp_id)
            entities[stamp_id].update(
                grasped=is_contact_grasped(stamp.read_substep_contact_force(robot)),
                support_contact_n={
                    name: stamp.read_substep_support_contact(name, robot) for name in self.papers
                },
            )
        state = dict(
            sim_time_s=sim_time_s,
            entities=entities,
            assembly=dict(paths=paths),
            contact_pairs=scene.contact_pairs.get_pairs(),
        )
        self._substep_stamp_results = self._advance_stamps(state)

    def begin_score_window(self, length):
        if self.task_id != "W-U08-DUAL" or self.outcome:
            return None
        previous = getattr(self, "_substep_stamp_results", None)
        if previous is not None and (
            previous[0]
            or previous[2] is not None
            or previous[1] == self.config.paper_count - self.config.prestamped_count
        ):
            return None
        return ScoreWindow(self, length, self._read_dual_stamp, self._dual_stamp_window)

    def _read_dual_stamp(self, scene, dt, sim_time_s):
        loader = getattr(scene, "loader", None)
        ox, oy, oz = loader.offset if loader is not None else (0.0, 0.0, 0.0)
        robot = getattr(self, "_robot_contact_metadata", None)
        dual = self.dual_stamps
        stamp_ids = self.stamp_ids
        paper_names = tuple(self.papers)
        specs = getattr(scene, "entity_specs", None)
        entities = {}
        paths = {}
        for name in stamp_ids:
            stamp = scene.get(name)
            position, _, rotation, velocity, angular_velocity = stamp.read_substep_kinematics(dt)
            entry = dict(
                position=(position[0] - ox, position[1] - oy, position[2] - oz),
                rotation=tuple(tuple(row) for row in rotation),
                velocity=tuple(velocity),
                angular_velocity=tuple(angular_velocity),
                support_contact_n={
                    paper: float(stamp.read_substep_support_contact(paper, robot))
                    for paper in paper_names
                },
            )
            if not dual:
                entry["grasped"] = is_contact_grasped(stamp.read_substep_contact_force(robot))
            entities[name] = entry
            if specs is not None and name in specs:
                paths[name] = specs[name].prim_path
            else:
                paths[name] = self.paths[name]
        for name in paper_names:
            obj = scene.get(name)
            position, _, rotation, velocity, angular_velocity = obj.read_substep_kinematics(dt)
            entities[name] = dict(
                position=(position[0] - ox, position[1] - oy, position[2] - oz),
                rotation=tuple(tuple(row) for row in rotation),
                velocity=tuple(velocity),
                angular_velocity=tuple(angular_velocity),
            )
            if specs is not None and name in specs:
                paths[name] = specs[name].prim_path + "/moving"
            else:
                paths[name] = self.paths[name]
        contact_pairs = getattr(scene, "contact_pairs", None)
        return dict(
            sim_time_s=sim_time_s,
            entities=entities,
            assembly=dict(paths=paths),
            contact_pairs=tuple(contact_pairs.get_pairs()) if contact_pairs is not None else (),
        )

    def _dual_stamp_window(self, frames, dt):
        if self.outcome or not frames:
            return
        count = self.config.paper_count - self.config.prestamped_count
        previous = getattr(self, "_substep_stamp_results", None)
        if previous is not None and (
            previous[0] or previous[2] is not None or previous[1] == count
        ):
            return
        from math import cos, sin

        import numpy as np

        stamp_ids = self.stamp_ids
        papers = self.papers
        paper_names = tuple(papers)
        dual = self.dual_stamps
        all_idle = (not dual or bool(self.stamp_assignments)) and all(
            attempt.outcome is None
            and not attempt.pending_failure
            and not attempt.imprint
            and "press" not in attempt.since
            for attempt in papers.values()
        )
        first_active = 0
        if all_idle:
            stamp_z = np.asarray(
                [[s["entities"][sid]["position"][2] for sid in stamp_ids] for s in frames],
                dtype=np.float64,
            )
            paper_y = np.asarray(
                [[s["entities"][p]["position"][1] for p in paper_names] for s in frames],
                dtype=np.float64,
            )
            support = np.asarray(
                [
                    [
                        [
                            s["entities"][sid].get("support_contact_n", {}).get(p, 0.0)
                            for p in paper_names
                        ]
                        for sid in stamp_ids
                    ]
                    for s in frames
                ],
                dtype=np.float64,
            )
            required_mask = np.asarray([not papers[p].prestamped for p in paper_names], dtype=bool)
            active_mask = (
                (~(stamp_z >= 0.65)).any(axis=1)
                | ((paper_y > self.config.departure_y_m) & required_mask[None, :]).any(axis=1)
                | (~(support <= 0.02)).any(axis=(1, 2))
            )
            active_indices = np.flatnonzero(active_mask)
            if len(active_indices) == 0:
                last_state = frames[-1]
                for name, attempt in papers.items():
                    if dual:
                        self._select_active_stamp(last_state, name, attempt)
                    attempt.stamp_evidence = {"physical_press": False}
                if dual:
                    self.simultaneous_press_since = None
                    for name, paper in papers.items():
                        if paper.prestamped:
                            for sid in stamp_ids:
                                self.unassigned_press_since.pop((sid, name), None)
                self._substep_stamp_results = ([], 0, None)
                return
            first_active = int(active_indices[0])
            if first_active > 0 and dual:
                self.simultaneous_press_since = None
                for name, paper in papers.items():
                    if paper.prestamped:
                        for sid in stamp_ids:
                            self.unassigned_press_since.pop((sid, name), None)

        active_frames = frames[first_active:]
        frame = print_frame(self.stamp_info)
        yaw = frame["yaw_rad"]
        local_vecs = np.asarray(
            (frame["center_m"], *frame["corners_m"], (cos(yaw), sin(yaw), 0.0)),
            dtype=np.float64,
        )
        pos = np.asarray(
            [[s["entities"][sid]["position"] for sid in stamp_ids] for s in active_frames],
            dtype=np.float64,
        )
        rot = np.asarray(
            [[s["entities"][sid]["rotation"] for sid in stamp_ids] for s in active_frames],
            dtype=np.float64,
        )
        vel = np.asarray(
            [
                [
                    s["entities"][sid].get("link_velocity", s["entities"][sid]["velocity"])
                    for sid in stamp_ids
                ]
                for s in active_frames
            ],
            dtype=np.float64,
        )
        omega = np.asarray(
            [
                [s["entities"][sid].get("angular_velocity", (0.0, 0.0, 0.0)) for sid in stamp_ids]
                for s in active_frames
            ],
            dtype=np.float64,
        )
        # Transform face center, corners, and local x-axis for all active steps and stamps at once.
        rotated = np.einsum("tsij,pj->tspi", rot, local_vecs)
        centers_off = rotated[:, :, 0, :]
        world = (pos[:, :, None, :] + rotated[:, :, :5, :]).tolist()
        xaxes = rotated[:, :, 5, :].tolist()
        face_vels = (vel + np.cross(omega, centers_off)).tolist()
        targets = {
            n: dict(a.target, size_xy_m=tuple(a.target["size_xy_m"]), xy_m=tuple(a.target["xy_m"]))
            for n, a in papers.items()
        }
        for i, state in enumerate(active_frames):
            geometries = {
                sid: (frame, world[i][s][0], world[i][s][1:], xaxes[i][s], face_vels[i][s])
                for s, sid in enumerate(stamp_ids)
            }
            result = self._advance_stamps(state, geometries, targets)
            self._substep_stamp_results = result
            if result[0] or result[2] is not None or result[1] == count:
                break

    def _select_active_stamp(self, state, paper_id, attempt):
        return _scoring.dual_select_active_stamp(self, state, paper_id, attempt)

    def _advance_stamps(self, state, geometry=None, targets=None):
        return _scoring.dual_advance_stamps(self, state, geometry=geometry, targets=targets)

    def evaluate(self, state):
        if self.outcome is not None:
            return self.outcome
        result = _scoring.dual_evaluate(self, state)
        self._substep_stamp_results = None
        scored = progress_result(result, self.subtask_progress(state, result))
        if scored.status != TaskStatus.RUNNING:
            self.outcome = scored
        return scored

    def _track_dual_contacts(self, state, info, geometry):
        return _scoring.dual_track_dual_contacts(self, state, info, geometry)

    def state_fields(self):
        def _copy_flat_map(m):
            return {k: list(v) if isinstance(v, list) else v for k, v in m.items()}

        def _copy_evidence(ev):
            if not ev:
                return dict(ev)
            out = dict(ev)
            if "face_center_paper_m" in out:
                out["face_center_paper_m"] = list(out["face_center_paper_m"])
            if "footprint_paper_xy_m" in out:
                out["footprint_paper_xy_m"] = [list(pt) for pt in out["footprint_paper_xy_m"]]
            if "print_contact_colliders" in out:
                out["print_contact_colliders"] = list(out["print_contact_colliders"])
            pf = out.get("print_frame_local")
            if isinstance(pf, dict):
                pf_copy = dict(pf)
                if "center_m" in pf_copy:
                    pf_copy["center_m"] = list(pf_copy["center_m"])
                if "size_xy_m" in pf_copy:
                    pf_copy["size_xy_m"] = list(pf_copy["size_xy_m"])
                if "corners_m" in pf_copy:
                    pf_copy["corners_m"] = [list(c) for c in pf_copy["corners_m"]]
                out["print_frame_local"] = pf_copy
            return out

        static_papers = getattr(self, "_static_paper_state", None)
        if static_papers is None or set(static_papers) != set(self.papers):
            static_papers = {
                name: (_copy_flat_map(p.target), _copy_flat_map(p.document))
                for name, p in self.papers.items()
            }
            self._static_paper_state = static_papers
        result = dict(
            assembly=dict(
                kind=self.config.assembly_kind,
                slots=[_copy_flat_map(s) for s in self.slots],
                goals=list(self.goals),
                items=list(self.items),
                paths=dict(self.paths),
                robot_path=self.robot_path,
            ),
            assembly_progress=dict(
                current=dict(self.current),
                completed=dict(self.completed),
                accepted=dict(self.accepted),
            ),
            operation=dict(
                kind="stamp",
                papers={
                    name: dict(
                        target=static_papers[name][0],
                        document=static_papers[name][1],
                        prestamped=p.prestamped,
                        imprint=p.imprint,
                        ink=p.ink,
                        mark_count=p.mark_count,
                        complete=bool(p.outcome and p.outcome.status == TaskStatus.SUCCESS),
                        evidence=_copy_evidence(p.stamp_evidence),
                    )
                    for name, p in self.papers.items()
                },
            ),
        )
        if self.dual_stamps:
            result["operation"]["stamp_assignments"] = dict(self.stamp_assignments)
            result["operation"]["simultaneous_press_s"] = self.simultaneous_press_s
        return result

from dataclasses import replace
from math import cos, radians

import numpy as np

from ruabench.core.config import as_float
from ruabench.core.language import instruction_template
from ruabench.env.scene.physics.contacts import is_contact_grasped
from ruabench.task.base import TaskResult as TaskResult
from ruabench.task.base import TaskStatus as TaskStatus
from ruabench.task.shared.rules import RuleInstance, digit_readable, item_resting, tile_in_slot
from ruabench.task.shared.rules import RuleTask as RuleTask
from ruabench.task.shared.scoring import weighted_score
from ruabench.task.shared.scoring.score_window import ScoreWindow
from ruabench.task.shared.substep_guards import substep_local_position

__all__ = ["Task"]


class DigitArrangementTask(RuleTask):
    task_id = "W-U15"
    instruction = instruction_template("W-U15")
    config_fields = RuleTask.config_fields | {
        "inspection_dwell_s",
        "inspection_tilt_tolerance_deg",
        "inspection_outward_y_offset_m",
    }

    def validate_config(self):
        super().validate_config()
        if not 0 < self.config.inspection_dwell_s <= 2:
            raise ValueError("inspection_dwell_s must be in (0, 2]")
        inspect_tol = self.config.get("inspection_tilt_tolerance_deg")
        if inspect_tol is not None and not 0 < float(inspect_tol) < 85:
            raise ValueError("inspection_tilt_tolerance_deg must be in (0, 85)")
        try:
            as_float(
                self.config.inspection_outward_y_offset_m,
                "inspection_outward_y_offset_m",
                min_value=0,
                max_value=0.25,
            )
        except ValueError:
            raise ValueError("inspection_outward_y_offset_m must be in [0, 0.25]") from None

    def sample_episode(self, seed):
        super().sample_episode(seed)
        definitions = []
        for entity in self.definitions:
            if entity.entity_id.startswith("part"):
                params = dict(entity.parameters)
                params["initial_orientation_wxyz"] = (0, 0, 1, 0)
                # Use a world-up grasp anchor on either side of the symmetric tile.
                params.pop("grasp_local_offset_m", None)
                params["support_contacts"] = [
                    *params.get("support_contacts", []),
                    "table_support",
                    "table_slab_support",
                ]
                entity = replace(entity, parameters=params)
            elif entity.entity_id == "carrier0":
                # This task's 4 mm/s velocity drive must remain active throughout
                # inspection; the carrier's motion is part of the task itself.
                entity = replace(entity, parameters={**entity.parameters, "disable_sleep": True})
            definitions.append(entity)
        self.definitions = tuple(definitions)
        self.revealed, self.inspection_since = {}, {}
        self.early_since, self.early_placements = {}, set()
        self.sampled["initial_tile_orientation_wxyz"] = [0, 0, 1, 0]

    def reset(self, context, rng):
        super().reset(context, rng)
        self._lost_tile = None
        self._tile_ids = tuple(f"part{i}" for i in range(len(self.instance["labels"])))
        self._tile_halves = {
            entity.entity_id: entity.parameters["half_size"]
            for entity in self.definitions
            if entity.entity_id in self._tile_ids
        }
        self.revealed.clear()
        self._pending_reveals = {}
        self.inspection_since.clear()
        self.early_since.clear()
        self.early_placements.clear()
        for entity in self.definitions:
            if entity.entity_id.startswith("part"):
                context.set_initial_pose(entity.entity_id, entity.position, (0, 0, 1, 0))

    def _publish_inspections(self):
        # update() consumes the pre-physics pose. A tile seen on the exit tick
        # can therefore only earn inspection credit on the following tick.
        if not hasattr(self, "_pending_reveals"):
            self._pending_reveals = {}
        elif self._pending_reveals:
            self.revealed.update(self._pending_reveals)
            self._pending_reveals.clear()

    def step_substep_events(self, scene, dt, sim_time_s):
        if self._lost_tile is not None or getattr(self, "outcome", None) is not None:
            return
        self._publish_inspections()
        threshold, front_view = self._inspection_limits()
        offset_z = scene.loader.offset[2]
        for i, name in enumerate(self._tile_ids):
            obj = scene.get(name)
            if name in self.revealed:
                height = obj.read_substep_position(dt)[2] - offset_z
            else:
                position, _, rotation, _, _ = obj.read_substep_kinematics(dt)
                height = position[2] - offset_z
                self._inspect(
                    i, name, height, rotation, sim_time_s, threshold, front_view, pending=True
                )
            if height < 0.65:
                self._lost_tile = name, height
                return

        bindings = getattr(self, "bindings", None)
        if bindings and self._exit_due(scene, dt):
            names = (*self._tile_ids, *dict.fromkeys(b["entity_id"] for b in self.bindings))
            snapshot = scene.read_substep_state(names, dt, sim_time_s, contacts=True)
            snapshot["rule"] = self.state_fields()["rule"]
            self.evaluate(snapshot)
            return

        if bindings and (
            self.since
            or self.early_since
            or self.early_placements
            or len(self.revealed) == len(self._tile_ids)
        ):
            self._check_placement_holds(scene, dt, sim_time_s)

    def _exit_due(self, scene, dt):
        # Several trays can share one moving root. Check each tray's own exit line.
        positions = {}
        for j, binding in enumerate(self.bindings):
            if j in self.accepted:
                continue
            carrier = binding["entity_id"]
            if carrier not in positions:
                positions[carrier] = substep_local_position(scene, carrier, dt)
            pos = positions[carrier]
            if pos is not None and pos[1] + binding["offset"][1] > self.config.departure_y_m:
                return True
        return False

    def _check_placement_holds(self, scene, dt, now):
        """Track interrupted placements, including the first step of recovery."""
        revealed = len(self.revealed) == len(self._tile_ids)
        entities = {}
        state = {
            "entities": entities,
            "rule": {
                "labels": self.instance["labels"],
                "upright_tolerance_deg": self.config.upright_tolerance_deg,
                "tray_style": self.tray_style,
            },
        }
        for j, binding in enumerate(self.bindings):
            carrier = binding["entity_id"]
            for name in self._tile_ids:
                key = f"{name}_slot{j}"
                pair = (name, j)
                if (
                    key not in self.since
                    and pair not in self.early_since
                    and pair not in self.early_placements
                    and (
                        not revealed
                        or scene.get(name).read_substep_support_contact(carrier) <= 0.01
                    )
                ):
                    continue

                # Relative geometry uses one world frame, including the moving carrier.
                for body in (carrier, name):
                    if body not in entities:
                        pos, _, rot, vel, _ = scene.get(body).read_substep_kinematics(dt)
                        entities[body] = dict(position=pos, rotation=rot, velocity=vel)
                tile = entities[name]
                tile["half_size"] = self._tile_halves[name]
                if pair in self.early_placements:
                    if not tile_in_slot(state, name, binding, overlap=True):
                        self.early_placements.remove(pair)
                    continue

                obj = scene.get(name)
                force = obj.read_substep_contact_force()
                tile.update(
                    contact_force_n=force,
                    grasped=is_contact_grasped(force),
                    support_contact_n={carrier: obj.read_substep_support_contact(carrier)},
                )
                if not item_resting(state, name, binding):
                    self.early_since.pop(pair, None)
                    self.since.pop(key, None)
                elif not digit_readable(state, name):
                    self.since.pop(key, None)
                elif revealed and pair not in self.early_since:
                    self.since.setdefault(key, now)

        if not revealed or not self.since or not hasattr(scene, "read_substep_state"):
            return
        if all(
            now - self.since.get(f"part{i}_slot{j}", now) >= self.config.required_dwell_s - 1e-8
            for i, j in RuleInstance.solve(self.instance)
        ):
            # Recheck the arrangement, contact pairs and spare tile together.
            names = (*self._tile_ids, *(b["entity_id"] for b in self.bindings))
            snapshot = scene.read_substep_state(names, dt, now, contacts=True)
            snapshot["rule"] = state["rule"]
            self.evaluate(snapshot)

    def begin_score_window(self, length):
        if self.task_id not in ("W-U15", "W-U15-DUAL"):
            return None
        if (
            getattr(self, "_lost_tile", None) is not None
            or getattr(self, "outcome", None) is not None
        ):
            return None
        tile_ids = getattr(self, "_tile_ids", None)
        if tile_ids is None:
            tile_ids = tuple(f"part{i}" for i in range(len(self.instance["labels"])))
        tile_halves = getattr(self, "_tile_halves", None)
        if tile_halves is None:
            tile_halves = {
                entity.entity_id: entity.parameters["half_size"]
                for entity in self.definitions
                if entity.entity_id in tile_ids
            }
        bindings = tuple(getattr(self, "bindings", None) or ())
        carrier_ids = tuple(dict.fromkeys(b["entity_id"] for b in bindings))
        solved = tuple(RuleInstance.solve(self.instance))
        unrevealed_at_start = tuple(name for name in tile_ids if name not in self.revealed)
        unrevealed_set = frozenset(unrevealed_at_start)
        early_placement_tiles = frozenset(name for name, _ in self.early_placements)
        tracked_tiles = frozenset(
            name
            for j in range(len(bindings))
            for name in tile_ids
            if f"{name}_slot{j}" in self.since or (name, j) in self.early_since
        )
        has_tracked = bool(self.since or self.early_since or self.early_placements)
        threshold, front_view = self._inspection_limits()
        inspect_dwell = float(self.config.inspection_dwell_s)
        required_dwell = float(self.config.required_dwell_s)
        state_names = (*tile_ids, *carrier_ids)

        # Track window span bounds on capture without retaining any scene or view.
        timing = [0, None, None, None, False, False, False]

        def _update_regime(scene, dt, now):
            idx = timing[0]
            rem_dt = (length - 1 - idx) * dt
            if idx == 0:
                start_now = now
                window_end = now + rem_dt
                window_span = rem_dt
                recompute = True
            else:
                start_now = timing[1]
                window_end = timing[2]
                window_span = timing[3]
                new_end = now + rem_dt
                new_span = (now - start_now) + rem_dt
                if new_end > window_end + 1e-9 or new_span > window_span + 1e-9:
                    window_end = max(window_end, new_end)
                    window_span = max(window_span, new_span)
                    recompute = True
                else:
                    recompute = False
            timing[0] = idx + 1
            if recompute:
                timing[1] = start_now
                timing[2] = window_end
                timing[3] = window_span
                if not unrevealed_at_start:
                    can_reveal_all = True
                else:
                    can_reveal_all = all(
                        (
                            (since := self.inspection_since.get(name)) is not None
                            and window_end - since >= inspect_dwell - 1e-8
                        )
                        or window_span >= inspect_dwell - 1e-8
                        for name in unrevealed_at_start
                    )
                need_holds = bool(bindings) and (has_tracked or can_reveal_all)
                can_finish_eval = (
                    need_holds
                    and can_reveal_all
                    and hasattr(scene, "read_substep_state")
                    and all(
                        (
                            (since := self.since.get(f"part{i}_slot{j}")) is not None
                            and window_end - since >= required_dwell - 1e-8
                        )
                        or window_span >= required_dwell - 1e-8
                        for i, j in solved
                    )
                )
                timing[4] = can_reveal_all
                timing[5] = need_holds
                timing[6] = can_finish_eval
            return timing[4], timing[5], timing[6]

        def observe(scene, dt, now):
            can_reveal_all, need_holds, can_finish_eval = _update_regime(scene, dt, now)
            has_get = hasattr(scene, "get")
            if can_finish_eval or (
                hasattr(scene, "read_substep_state") and (not has_get or self._exit_due(scene, dt))
            ):
                snapshot = scene.read_substep_state(state_names, dt, now, contacts=True)
                snapshot = dict(
                    snapshot, entities={n: dict(v) for n, v in snapshot["entities"].items()}
                )
                ents = snapshot["entities"]
                tile_obs = tuple(
                    (
                        ents[name]["position"][2],
                        ents[name]["rotation"][2][2],
                        ents[name]["rotation"][0][2],
                        ents[name]["rotation"][0][0],
                    )
                    if name in unrevealed_set
                    else (ents[name]["position"][2], None, None, None)
                    for name in tile_ids
                )
                hold_forces = None
                if has_get:
                    forces = {}
                    for name in tile_ids:
                        obj = scene.get(name)
                        if hasattr(obj, "read_substep_contact_force"):
                            forces[name] = obj.read_substep_contact_force()
                    if forces:
                        hold_forces = forces
                return (now, tile_obs, hold_forces, None, snapshot)

            offset_z = getattr(getattr(scene, "loader", None), "offset", (0.0, 0.0, 0.0))[2]
            if not need_holds:
                tile_obs = []
                for name in tile_ids:
                    obj = scene.get(name)
                    if name in unrevealed_set:
                        pos, _, rot, _, _ = obj.read_substep_kinematics(dt)
                        tile_obs.append((pos[2] - offset_z, rot[2][2], rot[0][2], rot[0][0]))
                    else:
                        pos = (
                            obj.read_substep_position(dt)
                            if hasattr(obj, "read_substep_position")
                            else obj.read_substep_kinematics(dt)[0]
                        )
                        tile_obs.append((pos[2] - offset_z, None, None, None))
                return (now, tuple(tile_obs), None, None, None)

            tile_obs = []
            hold_tiles = {}
            for name in tile_ids:
                obj = scene.get(name)
                unrevealed = name in unrevealed_set
                supports = None
                has_support = False
                if can_reveal_all or name in tracked_tiles:
                    supports = {c: obj.read_substep_support_contact(c) for c in carrier_ids}
                    has_support = any(val > 0.01 for val in supports.values())
                need_kin = unrevealed or has_support or (name in early_placement_tiles)
                if need_kin:
                    pos, _, rot, vel, _ = obj.read_substep_kinematics(dt)
                    height = pos[2] - offset_z
                else:
                    pos = (
                        obj.read_substep_position(dt)
                        if hasattr(obj, "read_substep_position")
                        else obj.read_substep_kinematics(dt)[0]
                    )
                    height = pos[2] - offset_z
                    rot = vel = None
                tile_obs.append(
                    (height, rot[2][2], rot[0][2], rot[0][0])
                    if unrevealed
                    else (height, None, None, None)
                )
                if has_support or name in early_placement_tiles:
                    force = obj.read_substep_contact_force() if has_support else None
                    hold_tiles[name] = (pos, rot, vel, force, supports or {})
            carrier_kin = None
            if hold_tiles:
                carrier_kin = {}
                for carrier in carrier_ids:
                    cpos, _, crot, cvel, _ = scene.get(carrier).read_substep_kinematics(dt)
                    carrier_kin[carrier] = (cpos, crot, cvel)
            return (now, tuple(tile_obs), hold_tiles or None, carrier_kin, None)

        return ScoreWindow(
            self,
            length,
            observe,
            lambda frames, dt: self._digit_window(
                frames,
                tile_ids,
                tile_halves,
                bindings,
                solved,
                unrevealed_set,
                threshold,
                front_view,
            ),
        )

    def _digit_window(
        self,
        frames,
        tile_ids,
        tile_halves,
        bindings,
        solved,
        unrevealed_set,
        threshold,
        front_view,
    ):
        if not frames:
            return
        n_frames = len(frames)
        heights = np.asarray([[obs[0] for obs in frame[1]] for frame in frames], dtype=np.float64)
        dropped_mask = heights < 0.65
        any_drop = dropped_mask.any(axis=1)
        first_drop_frame = int(np.flatnonzero(any_drop)[0]) if any_drop.any() else n_frames

        vis_len = min(first_drop_frame + 1, n_frames)
        vis_by_tile = {}
        if unrevealed_set and vis_len > 0:
            labels = self.instance["labels"]
            for i, name in enumerate(tile_ids):
                if name not in unrevealed_set:
                    continue
                z = heights[:vis_len, i]
                r22 = np.asarray([frames[t][1][i][1] for t in range(vis_len)], dtype=np.float64)
                vis = (z > 0.8) & (r22 >= threshold)
                if front_view:
                    r02 = np.asarray([frames[t][1][i][2] for t in range(vis_len)], dtype=np.float64)
                    vis |= (z > 0.85) & ((0.94 * r02 + 0.34 * r22) >= 0.5)
                elif labels[i] in {"6", "9"}:
                    r00 = np.asarray([frames[t][1][i][3] for t in range(vis_len)], dtype=np.float64)
                    vis &= r00 >= threshold
                vis_by_tile[i] = vis.tolist()

        inspect_dwell = self.config.inspection_dwell_s - 1e-8
        required_dwell = self.config.required_dwell_s - 1e-8
        rule_dict = {
            "labels": self.instance["labels"],
            "upright_tolerance_deg": self.config.upright_tolerance_deg,
            "tray_style": self.tray_style,
        }
        tile_count = len(tile_ids)

        for t, (now, tile_obs, hold_data, carrier_kin, snapshot) in enumerate(frames):
            self._publish_inspections()
            if any_drop[t] or len(self.revealed) < tile_count:
                for i, name in enumerate(tile_ids):
                    if name not in self.revealed:
                        if vis_by_tile[i][t]:
                            since = self.inspection_since.setdefault(name, now)
                            if now - since >= inspect_dwell:
                                self._pending_reveals.setdefault(name, now)
                        else:
                            self.inspection_since.pop(name, None)
                    if dropped_mask[t, i]:
                        self._lost_tile = name, tile_obs[i][0]
                        return

            if not bindings:
                continue
            revealed = len(self.revealed) == tile_count
            if snapshot is not None and any(
                j not in self.accepted
                and snapshot["entities"][b["entity_id"]]["position"][1] + b["offset"][1]
                > self.config.departure_y_m
                for j, b in enumerate(bindings)
            ):
                snapshot["rule"] = rule_dict
                self.evaluate(snapshot)
                if self.outcome is not None:
                    return
                continue
            if not (self.since or self.early_since or self.early_placements or revealed):
                continue

            if snapshot is not None:
                ents = snapshot["entities"]
                hold_ents = dict(ents)
                for name in tile_ids:
                    tile_ent = ents[name]
                    if "half_size" not in tile_ent and name in tile_halves:
                        tile_ent["half_size"] = tile_halves[name]
                    if hold_data is not None and name in hold_data:
                        force = hold_data[name]
                        hold_ents[name] = {
                            **tile_ent,
                            "contact_force_n": force,
                            "grasped": is_contact_grasped(force),
                        }
                hold_state = {"entities": hold_ents, "rule": rule_dict}
                for j, binding in enumerate(bindings):
                    carrier = binding["entity_id"]
                    for name in tile_ids:
                        key = f"{name}_slot{j}"
                        pair = (name, j)
                        sup_n = hold_ents[name].get("support_contact_n", {}).get(carrier, 0.0)
                        if (
                            key not in self.since
                            and pair not in self.early_since
                            and pair not in self.early_placements
                            and (not revealed or sup_n <= 0.01)
                        ):
                            continue
                        if pair in self.early_placements:
                            if not tile_in_slot(hold_state, name, binding, overlap=True):
                                self.early_placements.remove(pair)
                            continue
                        if not item_resting(hold_state, name, binding):
                            self.early_since.pop(pair, None)
                            self.since.pop(key, None)
                        elif not digit_readable(hold_state, name):
                            self.since.pop(key, None)
                        elif revealed and pair not in self.early_since:
                            self.since.setdefault(key, now)
                if (
                    revealed
                    and self.since
                    and all(
                        now - self.since.get(f"part{i}_slot{j}", now) >= required_dwell
                        for i, j in solved
                    )
                ):
                    snapshot["rule"] = rule_dict
                    self.evaluate(snapshot)
                    if self.outcome is not None:
                        return
                continue

            if not hold_data:
                if self.early_since:
                    self.early_since.clear()
                if self.since:
                    self.since.clear()
                continue

            hold_ents = {
                carrier: {"position": cpos, "rotation": crot, "velocity": cvel}
                for carrier, (cpos, crot, cvel) in carrier_kin.items()
            }
            hold_state = {"entities": hold_ents, "rule": rule_dict}
            for j, binding in enumerate(bindings):
                carrier = binding["entity_id"]
                for name in tile_ids:
                    key = f"{name}_slot{j}"
                    pair = (name, j)
                    entry = hold_data.get(name)
                    if entry is None:
                        self.early_since.pop(pair, None)
                        self.since.pop(key, None)
                        continue
                    pos, rot, vel, force, supports = entry
                    sup_n = supports.get(carrier, 0.0)
                    if (
                        key not in self.since
                        and pair not in self.early_since
                        and pair not in self.early_placements
                        and (not revealed or sup_n <= 0.01)
                    ):
                        continue
                    if name not in hold_ents:
                        hold_ents[name] = {
                            "position": pos,
                            "rotation": rot,
                            "velocity": vel,
                            "half_size": tile_halves[name],
                        }
                    if pair in self.early_placements:
                        if not tile_in_slot(hold_state, name, binding, overlap=True):
                            self.early_placements.remove(pair)
                        continue
                    if sup_n <= 0.01:
                        self.early_since.pop(pair, None)
                        self.since.pop(key, None)
                        continue
                    tile_ent = hold_ents[name]
                    tile_ent["contact_force_n"] = force
                    tile_ent["grasped"] = is_contact_grasped(force)
                    tile_ent["support_contact_n"] = {carrier: sup_n}
                    if not item_resting(hold_state, name, binding):
                        self.early_since.pop(pair, None)
                        self.since.pop(key, None)
                    elif not digit_readable(hold_state, name):
                        self.since.pop(key, None)
                    elif revealed and pair not in self.early_since:
                        self.since.setdefault(key, now)

    def _tile_loss(self, state):
        if getattr(self, "_lost_tile", None) is not None:
            name, height = self._lost_tile
        else:
            for i in range(len(self.instance["labels"])):
                name = f"part{i}"
                height = state["entities"][name]["position"][2]
                if height < 0.65:
                    break
            else:
                return None
        return TaskResult(
            TaskStatus.FAILURE, "object_lost", metrics={"object_id": name, "height_m": height}
        )

    def _inspection_limits(self):
        inspect_tol = self.config.get("inspection_tilt_tolerance_deg")
        tilt_limit = (
            self.config.upright_tolerance_deg if inspect_tol is None else float(inspect_tol)
        )
        return cos(radians(tilt_limit)), inspect_tol is not None

    def _inspect(self, i, name, z_pos, rot, now, threshold, front_view, *, pending=False):
        visible = z_pos > 0.8 and rot[2][2] >= threshold
        if front_view:
            # A raised tile can face the dual-arm workspace camera.
            visible |= z_pos > 0.85 and (0.94 * rot[0][2] + 0.34 * rot[2][2]) >= 0.5
        elif self.instance["labels"][i] in {"6", "9"}:
            visible &= rot[0][0] >= threshold
        if visible:
            since = self.inspection_since.setdefault(name, now)
            if now - since >= self.config.inspection_dwell_s - 1e-8:
                reveals = self._pending_reveals if pending else self.revealed
                reveals.setdefault(name, now)
        else:
            self.inspection_since.pop(name, None)

    def update(self, state, dt):
        if getattr(self, "_lost_tile", None) is None:
            self._publish_inspections()
            threshold, front_view = self._inspection_limits()
            for i in range(len(self.instance["labels"])):
                name = f"part{i}"
                obj = state["entities"][name]
                self._inspect(
                    i,
                    name,
                    obj["position"][2],
                    obj["rotation"],
                    state["sim_time_s"],
                    threshold,
                    front_view,
                )
        return super().update(state, dt)

    def scoring_seat(self, state, item_id, slot_index):
        binding = self.bindings[slot_index]
        key = (item_id, slot_index)
        if key in self.early_placements:
            # A tap or momentary loss of support does not remove a tile.
            if not tile_in_slot(state, item_id, binding, overlap=True):
                self.early_placements.remove(key)
            return False
        if not item_resting(state, item_id, binding):
            self.early_since.pop(key, None)
            return False
        if len(self.revealed) < len(self.instance["labels"]) or key in self.early_since:
            # A release before the final reveal may finish settling just after it.
            now = state["sim_time_s"]
            since = self.early_since.setdefault(key, now)
            if now - since >= self.config.required_dwell_s - 1e-8:
                self.early_placements.add(key)
                self.early_since.pop(key)
            return False
        return digit_readable(state, item_id)

    def evaluate(self, state):
        if self.outcome is not None:
            return self.outcome
        if lost := self._tile_loss(state):
            self.outcome = lost
            return lost
        # Scoring retains ground truth; exposed labels are gated by inspection.
        score_state = {**state, "rule": {**state["rule"], "labels": self.instance["labels"]}}
        return super().evaluate(score_state)

    def state_fields(self):
        fields = super().state_fields()
        fields["rule"]["labels"] = [
            label if f"part{i}" in self.revealed else None
            for i, label in enumerate(self.instance["labels"])
        ]
        fields["inspection"] = {"revealed_tiles": dict(self.revealed)}
        return fields


class Task(DigitArrangementTask):
    run_to_task_terminal = True
    subtask_weights = {"revealed": 20, "selected": 15, "positions": 45, "success": 20}

    def evaluate(self, state):
        if self.outcome is not None:
            return self.outcome
        # Use the same timed seat check for partial credit and native success.
        # The public observation only exposes labels already revealed to the agent.
        score_state = {**state, "rule": {**state["rule"], "labels": self.instance["labels"]}}
        result, arrangement = self.evaluate_placements(score_state, score_failure_frame=True)
        result = self._tile_loss(state) or result

        expected = {slot: item for item, slot in RuleInstance.solve(self.instance)}
        selected = set(arrangement.values()).intersection(expected.values())
        correct = {slot for slot, item in expected.items() if arrangement.get(slot) == item}
        weights = self.subtask_weights
        tile_count = len(self.instance["labels"])
        score, points = weighted_score(
            result.status,
            weights,
            {
                "revealed": len(self.revealed) == tile_count,
                "selected": len(selected) == len(expected),
                "positions": len(correct) == len(expected),
                "success": result.status == TaskStatus.SUCCESS,
            },
            {
                "revealed": weights["revealed"] * len(self.revealed) // tile_count,
                "selected": weights["selected"] * len(selected) // len(expected),
                "positions": weights["positions"] * len(correct) // len(expected),
            },
        )
        details = dict(result.metrics)
        for i in range(len(self.instance["labels"])):
            details[f"part{i}_revealed"] = f"part{i}" in self.revealed
            details[f"part{i}_selected"] = i in selected
        for slot in expected:
            details[f"slot{slot}_item_index"] = arrangement.get(slot, -1)
            details[f"slot{slot}_correct"] = slot in correct
        scored = TaskResult(result.status, result.reason, {**details, **points}, score)
        if scored.status != TaskStatus.RUNNING:
            self.outcome = scored
        return scored

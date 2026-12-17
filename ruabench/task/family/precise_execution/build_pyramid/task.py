"""A dual-arm pyramid task on a single, continuously running feed conveyor."""

import json
from collections import Counter
from dataclasses import replace
from math import hypot
from pathlib import Path

from ruabench.core.config import as_float
from ruabench.core.language import instruction_template
from ruabench.core.types import Pose
from ruabench.task.base import TaskStatus
from ruabench.task.family.precise_execution.build_pyramid.base import (
    CONNECTIONS,
    IDENTITY,
    SEAMS,
    SITES,
    LegoPyramidTask,
)
from ruabench.task.family.precise_execution.build_pyramid.carry import BrickCarry
from ruabench.task.family.precise_execution.build_pyramid.clutch import brick_pose, peg_measurements
from ruabench.task.family.precise_execution.build_pyramid.mixed_stock import (
    MAX_PICK_X_M,
    MIN_PICK_X_M,
    sample_mixed_stock,
)
from ruabench.task.family.precise_execution.build_pyramid.stock import (
    DECK_Z_M,
    PICK_Y_M,
    ContinuousStock,
)
from ruabench.task.shared.dwell import duration_reached
from ruabench.task.shared.scoring import fraction, measured_progress
from ruabench.task.shared.scoring.score_window import ScoreWindow

TASK_ID = "B-LEGO-PYRAMID-CONVEYOR-01"


class LegoConveyorPyramidTask(LegoPyramidTask):
    task_id = TASK_ID
    use_paired_state_snapshot = True
    single_set_instruction = (
        "Build the four-layer pyramid shown on the screen. Select matching bricks from "
        "the conveyor and install at least five bricks with each arm. Unneeded parts "
        "continue past the work area."
    )
    instruction = instruction_template("B-LEGO-PYRAMID-CONVEYOR-01")

    def sample_episode(self, seed):
        super().sample_episode(seed)
        feed = next((e.parameters for e in self.definitions if e.entity_id == "feed"), {})
        if feed.get("mixed_stock") and not (
            feed.get("resume_snapshot_path") or feed.get("fixed_preload")
        ):
            outer = tuple(e for e in self.definitions if e.parameters.get("outer_stock"))
            inner = tuple(e for e in self.definitions if not e.parameters.get("outer_stock"))
            self.definitions = sample_mixed_stock(
                inner,
                seed,
                DECK_Z_M,
                x_range=feed.get("stock_x_range_m", (MIN_PICK_X_M, MAX_PICK_X_M)),
                wide=feed.get("wide_stock", False),
            ) + sample_mixed_stock(outer, seed + 71, DECK_Z_M, wide=True, outer_only=True)
            self.origins = {e.entity_id: e.position for e in self.definitions}
            self.reset_state()

    def reset_state(self):
        fixture = next(e for e in self.definitions if e.entity_id == "assembly_locators")
        ox, oy, _ = fixture.position
        self.sites = {
            name: {
                **site,
                "position": (
                    site["position"][0] + ox,
                    site["position"][1] + oy,
                    site["position"][2],
                ),
            }
            for name, site in SITES.items()
        }
        self.seams = tuple(
            (a, b, axis, tuple(at + (oy if axis == 0 else ox) for at in locations))
            for a, b, axis, locations in SEAMS
        )
        super().reset_state()
        self.picks = {}
        self.pipeline_parts = {}
        feed = next(e.parameters for e in self.definitions if e.entity_id == "feed")
        self.carry = (
            BrickCarry(
                transport_only=feed.get("carry_transport_only", False),
                stiffness_scale=float(feed.get("carry_stiffness_scale", 1.0)),
                masses={
                    e.entity_id: float(e.parameters.get("mass_kg", 0.001166181))
                    for e in self.definitions
                    if e.role == "movable"
                    and (
                        feed.get("damped_carry_rotation")
                        or e.parameters.get("pyramid_kind") in feed.get("damped_carry_kinds", ())
                    )
                },
            )
            if feed.get("compliant_carry")
            else None
        )
        self.locator_capture_angle_rad = float(feed.get("locator_capture_angle_rad", 0.15))
        self.restrict_belt_neighbors = feed.get("restrict_belt_neighbors", False)
        self.first_pass_only = feed.get("first_pass_only", False)
        self.single_set_only = feed.get("single_set_only", False)
        self.instruction = (
            self.single_set_instruction if self.single_set_only else type(self).instruction
        )
        self.fixed_pick_y = feed.get("fixed_pick_y_m", {})
        self.fixed_pick_y_by_site = feed.get("fixed_pick_y_by_site_m", {})
        self.moving_pick_windows = feed.get("moving_pick_windows_m", {})
        self.first_pass_missed = set()
        inner = tuple(e for e in self.definitions if not e.parameters.get("outer_stock"))
        outer = tuple(e for e in self.definitions if e.parameters.get("outer_stock"))
        self.stock = ContinuousStock(inner, self.episode_seed)
        self.primary_pick_arms = {
            e.entity_id: e.parameters["grasp_arm_id"]
            for e in inner
            if e.entity_id in SITES and e.parameters.get("grasp_arm_id")
        }
        self.outer_stock = None
        if outer:
            outer_feed = next(e for e in inner if e.entity_id == "feed")
            outer_feed = replace(
                outer_feed,
                parameters={**outer_feed.parameters, "wide_stock": True, "outer_only": True},
            )
            self.outer_stock = ContinuousStock((*outer, outer_feed), self.episode_seed + 71)
        self.category = {
            e.entity_id: e.parameters.get("pyramid_kind", e.entity_id.rstrip("0123456789"))
            for e in self.definitions
            if e.entity_id in SITES or e.parameters.get("pyramid_kind")
        }
        self.sites_by_kind = {
            kind: tuple(
                (name, site["position"])
                for name, site in self.sites.items()
                if name.startswith(kind)
            )
            for kind in set(self.category.values())
        }
        # A kind with no interchangeable spare has a fixed set of physical targets.
        kind_counts = Counter(self.category.values())
        self._required_stock = {
            name
            for name in SITES
            if self.single_set_only
            or len(self.sites_by_kind[self.category[name]]) == kind_counts[self.category[name]]
        }
        self._assembly_targets = set()
        xs = [site["position"][0] for site in self.sites.values()]
        self._sites_x_bounds = (min(xs) - 0.036, max(xs) + 0.036)
        self.pick_candidates = {}
        for entity in self.definitions:
            name = entity.entity_id
            arm = entity.parameters.get("grasp_arm_id")
            if name in self.category and arm:
                self.pick_candidates.setdefault((arm, self.category[name]), []).append(name)
        self.assignment = {}
        self.receipts = {}
        self.pick_times = {}
        self.seen_on_belt = set()
        self.reached_work_area = set()
        self.pick_x_range = (0.139, 0.193) if self.stock.wide else None
        self.belt_speed = self.stock.speed_m_s
        try:
            as_float(self.belt_speed, "belt_speed", positive=True)
        except ValueError:
            raise ValueError("The assembly conveyor requires positive belt speed.") from None
        self.assignment_at = None
        self._assembly_cache = None
        self._reached_metrics_cache = None
        self._eval_cache = None
        self._state_fields_cache = None
        self._terminal_result = None
        self._window_pre_steps = None
        self.screen_page_applied = 1
        self._substep_aliases = {}
        self._substep_assembly_meta = {}
        self._substep_clutch_active = False
        self._substep_carry_half_sizes = {}
        self._substep_carry_hands = {}
        self._stock_scan_rows = tuple(
            (
                name,
                self.primary_pick_arms.get(name),
                (
                    self.moving_pick_windows[self.primary_pick_arms[name]][1] + 0.01
                    if self.primary_pick_arms.get(name) in self.moving_pick_windows
                    else (
                        self.fixed_pick_y_by_site.get(
                            name, self.fixed_pick_y[self.primary_pick_arms[name]]
                        )
                        + 0.065
                        if self.primary_pick_arms.get(name) in self.fixed_pick_y
                        else None
                    )
                ),
            )
            for name in self.category
        )

        if feed.get("resume_snapshot_path"):
            self._restore_saved_contacts(
                Path(feed["resume_snapshot_path"]),
                next_order=int(feed.get("resume_next_order", 11)),
                pending=feed.get("resume_pending_sites", ()),
            )

    def _restore_saved_contacts(self, path, *, next_order, pending):
        saved = json.loads(path.read_text())
        saved_conveyor = saved["conveyor"]
        aliases = saved_conveyor["assembly_parts"]
        self.pipeline_parts.update(
            (site, item)
            for site, item in saved_conveyor["pipeline_part_choices"].items()
            if site not in pending
        )
        self.receipts.update(saved_conveyor["pick_arms"])
        self.pick_times.update(saved_conveyor["pick_times_s"])
        self.seen_on_belt.update(self.receipts)
        self.reached_work_area.update(self.receipts)
        self.page = 4 if next_order == 12 else 3
        active = set(saved["stud_connections"])
        for pair in self.clutch.connections:
            if pair.key not in active:
                continue
            lower = brick_pose(saved["entities"][aliases[pair.lower]])
            upper = brick_pose(saved["entities"][aliases[pair.upper]])
            if not all(stud[3] for stud in peg_measurements(pair, lower, upper)):
                raise ValueError(f"Saved clutch {pair.key} is no longer seated")
            self.clutch.engaged[pair.key] = upper.relative_to(lower)

    def state_fields(self):
        return {
            **super().state_fields(),
            "conveyor": {
                "speed_m_s": self.belt_speed,
                "infeed_count": len(self.stock.arrivals),
                "return_count": getattr(self.stock, "total_returns", 0),
                "assembly_parts": self.assignment,
                "pick_arms": self.receipts,
                "pick_times_s": self.pick_times,
                "assembly_center_intervals": [],
                "pipeline_part_choices": self.pipeline_parts,
                **(
                    {
                        "compliant_pickups_s": self.carry.pickups,
                        "compliant_retention": self.carry.retained,
                    }
                    if self.carry
                    else {}
                ),
                **(
                    {"station_footprints_cm_bins": self.stock.station_mix}
                    if self.stock.mixed_stock
                    else {}
                ),
            },
        }

    def _assembly_state(self, state):
        pieces = state["entities"]
        now = state["sim_time_s"]
        cached = getattr(self, "_assembly_cache", None)
        if cached is not None and cached[0] == now and cached[1] == id(pieces):
            return cached[2], cached[3]
        # Physical inventory is distinct from site aliases. A missing site may
        # later be represented by an artificial row below the floor.
        if not self.process.get("failure"):
            self._assembly_targets.update(self.receipts)
            for name in self.category:
                if name in self._required_stock or name in self._assembly_targets:
                    _, y, z = pieces[name]["position"]
                    if self._target_dropped(name, y, z):
                        break
        if self.assignment_at != now:
            matches = []
            min_sx, max_sx = self._sites_x_bounds
            for entity, kind in self.category.items():
                row = pieces[entity]
                x, y, z = row["position"]
                if min_sx <= x <= max_sx and not row.get("grasped"):
                    for name, (sx, sy, sz) in self.sites_by_kind[kind]:
                        if abs(x - sx) > 0.036 or abs(z - sz) > 0.015:
                            continue
                        planar = hypot(x - sx, y - sy)
                        if planar <= 0.036:
                            matches.append((planar + abs(z - sz), name, entity))
            assigned, used = {}, set()
            for _, name, entity in sorted(matches):
                if name not in assigned and entity not in used:
                    assigned[name] = entity
                    used.add(entity)
            self._assembly_targets.update(assigned.values())
            self.assignment = assigned
            self.assignment_at = now
        if not self.assignment:
            aliases = getattr(self, "_identity_site_aliases", None)
            if aliases is None:
                aliases = self._identity_site_aliases = {name: name for name in SITES}
            rows = {name: pieces[name] for name in SITES}
            out_state = {**state, "entities": rows}
            self._assembly_cache = (now, id(pieces), out_state, aliases)
            return out_state, aliases
        used = set(self.assignment.values())
        aliases = {**{name: name for name in SITES if name not in used}, **self.assignment}
        inverse = {actual: name for name, actual in aliases.items()}
        rows = {}
        for name in SITES:
            if name not in aliases:
                rows[name] = {**pieces[name], "position": (0.0, 0.0, -1.0), "support_contact_n": {}}
                continue
            actual = aliases[name]
            row = pieces[actual]
            contacts = row.get("support_contact_n", {})
            rows[name] = {
                **row,
                "support_contact_n": {inverse.get(n, n): f for n, f in contacts.items()},
            }
        out_state = {**state, "entities": rows}
        self._assembly_cache = (now, id(pieces), out_state, aliases)
        return out_state, aliases

    def _target_dropped(self, name, y, z):
        # ContinuousStock returns unselected stock at either end of the belt.
        if z >= 0.70 or (abs(y) > 1.02 and name not in self._assembly_targets):
            return False
        self.process["failure"] = f"{name}_dropped"
        return True

    def _observe(self, state):
        # Drops are checked on physical pieces before building the aliased state.
        pass

    def update(self, state, dt):
        entities = state["entities"]
        if self.stock.rows:
            single_set = self.single_set_only
            receipts = self.receipts
            seen = self.seen_on_belt
            reached = self.reached_work_area
            moving_win = self.moving_pick_windows
            for name, prim_arm, exit_y in self._stock_scan_rows:
                row = entities[name]
                supp = row.get("support_contact_n")
                on_feed = supp is not None and supp.get("feed", 0.0) > 0.001
                pos = row["position"]
                if on_feed:
                    seen.add(name)
                    py = pos[1]
                    if -0.48 <= py <= 0.48:
                        reached.add(name)
                    if single_set and exit_y is not None and py > exit_y and name not in receipts:
                        self.first_pass_missed.add(name)
                arm = row.get("grasped_by")
                if (
                    arm is not None
                    and name in seen
                    and arm in PICK_Y_M
                    and row.get("grasped_source") == "bilateral_contact"
                    and pos[2] >= 0.856
                    and pos[0] >= 0.089
                    and (arm in moving_win or abs(pos[1] - PICK_Y_M[arm]) <= 0.32)
                ):
                    receipts.setdefault(name, arm)
                    self.pick_times.setdefault(name, round(state["sim_time_s"], 3))
        assembly, aliases = self._assembly_state(state)
        clutch_cmds = self._step_clutch(assembly)
        wrenches = (
            tuple(
                replace(command, entity_id=aliases[command.entity_id])
                for command in clutch_cmds
                if command.entity_id in aliases
            )
            if (clutch_cmds and self.assignment)
            else clutch_cmds
        )
        page = self.page
        visuals = ()
        if page != self.screen_page_applied:
            from ruabench.env.scene.scene_types import VisualCommand

            page_clamped = min(max(int(page), 1), len(self.page_textures))
            visuals = (
                VisualCommand(
                    "screen",
                    "page",
                    material_mode="texture",
                    texture_path=self.page_textures[page_clamped - 1],
                    color=(1.0, 1.0, 1.0),
                ),
            )
            self.screen_page_applied = page
        substeps = getattr(self, "_ruabench_decimated_substeps", 1)
        carry_wrenches = (
            ()
            if self.carry is None
            else tuple(
                self.carry.update(
                    state,
                    dt,
                    self.picks,
                    step_wrenches=(substeps <= 1),
                )
            )
        )
        self._substep_sim_time_s = float(state["sim_time_s"])
        self._substep_aliases = aliases
        self._substep_clutch_active = bool(self.clutch.engaged or self.assignment)
        if self._substep_clutch_active:
            asm_entities = assembly["entities"]
            self._substep_assembly_meta = {
                name: (
                    asm_entities[name].get("support_contact_n") or {},
                    bool(asm_entities[name].get("grasped", False)),
                )
                for name in SITES
                if name in asm_entities
            }
        else:
            self._substep_assembly_meta = {}
        if self.carry is not None and self.carry.holds:
            self._substep_carry_half_sizes = {
                hold.name: entities[hold.name]["half_size"]
                for hold in self.carry.holds.values()
                if hold.name in entities
            }
            self._substep_carry_hands = {
                arm: Pose(
                    tuple(state["robots"][arm]["hand_position"]),
                    tuple(state["robots"][arm]["hand_quaternion"]),
                )
                for arm in self.carry.holds
                if arm in state["robots"]
            }
        else:
            self._substep_carry_half_sizes = {}
            self._substep_carry_hands = {}
        outer_commands = self.outer_stock.update(state) if self.outer_stock else ()
        return (*wrenches, *carry_wrenches, *visuals, *self.stock.update(state), *outer_commands)

    def _active_event_names(self):
        required, targets = self._required_stock, self._assembly_targets
        return tuple(name for name in self.category if name in required or name in targets)

    def _read_event_sample(self, scene, dt, sim_time_s, *, track_hold=None):
        if track_hold is None:
            track_hold = bool(
                getattr(self, "_substep_clutch_active", False) or self.since is not None
            )
        offset = tuple(scene.loader.offset)
        active = self._active_event_names()
        positions = {}
        for name in active:
            obj = scene.get(name)
            try:
                positions[name] = obj.read_substep_position(dt)
            except (AttributeError, KeyError, TypeError, ValueError):
                positions[name] = None
        forces = {}
        if track_hold and self.assignment:
            for name in dict.fromkeys(self.assignment.values()):
                obj = scene.get(name)
                reader = getattr(obj, "read_substep_arm_contact_forces", None)
                if reader is not None:
                    try:
                        forces[name] = reader()
                    except (AttributeError, KeyError, TypeError, ValueError):
                        forces[name] = None
        return {
            "sim_time_s": sim_time_s,
            "offset": offset,
            "active": active,
            "positions": positions,
            "forces": forces,
            "hold": self._read_hold_rows(scene, dt, offset) if track_hold else None,
            "engaged": (
                dict(getattr(self, "clutch", None).engaged or ())
                if track_hold and getattr(self, "clutch", None) is not None
                else None
            ),
        }

    def step_substep_events(self, scene, dt, sim_time_s):
        self._apply_event_sample(self._read_event_sample(scene, dt, sim_time_s), dt)

    def _apply_event_sample(self, sample, dt):
        if self.process.get("failure") or getattr(self, "_terminal_result", None) is not None:
            return
        ox, oy, oz = sample["offset"]
        positions, forces = sample["positions"], sample["forces"]
        for name in sample["active"]:
            pos = positions.get(name)
            if pos is None:
                continue
            _, y, z = pos
            if self._target_dropped(name, y - oy, z - oz):
                return
        # A live grasp must prevent starting a new hold on the same step,
        # even if the last full assembly snapshot still said "released".
        rows = sample["hold"]
        for site, name in self.assignment.items():
            arm_forces = forces.get(name)
            if not arm_forces:
                continue
            grasped = any(
                min(hand["left_finger_n"], hand["right_finger_n"]) > 0.1
                for hand in arm_forces.values()
            )
            if grasped:
                self.since = None
            if rows is not None:
                rows[site]["grasped"] = grasped
        self._track_substep_hold_rows(rows, sample["sim_time_s"], sample.get("engaged"))

    def begin_score_window(self, length):
        if self.process.get("failure") or getattr(self, "_terminal_result", None) is not None:
            return None
        track_hold = bool(getattr(self, "_substep_clutch_active", False) or self.since is not None)

        # _installed mutates base_contact_confirmed. Defer that scoring
        # operation alongside the post-step observation, never the wrench.
        self._window_pre_steps = []

        def observe(scene, dt, now):
            sample = self._read_event_sample(scene, dt, now, track_hold=track_hold)
            sample["pre_step"] = self._window_pre_steps.pop() if self._window_pre_steps else None
            return sample

        return ScoreWindow(self, length, observe, self._event_window)

    def _check_pre_step(self, assembly, engaged=None):
        if not all(self._installed(assembly, name, engaged) for name in self.sites):
            self.since = None

    def _event_window(self, frames, dt):
        self._window_pre_steps = None
        for sample in frames:
            if sample["pre_step"] is not None:
                self._check_pre_step(*sample["pre_step"])
            self._apply_event_sample(sample, dt)
            if self.process.get("failure") or self._terminal_result is not None:
                break

    def _substep_ready(self, assembly):
        installed = {name: self._installed(assembly, name) for name in self.sites}
        effective = set(self.clutch.engaged)
        for pair in CONNECTIONS:
            if installed.get(pair.upper) and installed.get(pair.lower):
                effective.add(pair.key)
        if not (
            all(installed.values())
            and self._connected(effective) == set(self.sites)
            and len(effective) == len(CONNECTIONS)
        ):
            return False
        # Measure the just-completed 5 ms substep so the dwell epoch starts on
        # the same physics step as the 200 Hz evaluation. The regular evaluate
        # path only refreshes this cache at the decimated sampling rate, which
        # would shift the earliest completion by a whole evaluation interval.
        measured = self.clutch.measure(assembly["entities"])
        self._cached_seated_studs = float(
            sum(ok or (key in effective) for key, rows in measured.items() for _, _, _, ok in rows)
        )
        return self._cached_seated_studs == self._expected_studs

    def _read_hold_rows(self, scene, dt, offset):
        aliases = self._substep_aliases or {}
        meta = self._substep_assembly_meta or {}
        ox, oy, oz = offset
        rows = {}
        try:
            for name in self.sites:
                obj = scene.get(aliases.get(name, name))
                wpos, quat, rot, lin, ang = obj.read_substep_kinematics(dt)
                support, grasped = meta.get(name, ({}, False))
                rows[name] = {
                    "position": (wpos[0] - ox, wpos[1] - oy, wpos[2] - oz),
                    "orientation_wxyz": quat,
                    "rotation": rot,
                    "velocity": lin,
                    "angular_velocity": ang,
                    "support_contact_n": support,
                    "grasped": grasped,
                }
        except (AttributeError, KeyError, TypeError, ValueError):
            return None
        return rows

    def _track_substep_hold(self, scene, dt, sim_time_s, offset):
        """Compatibility wrapper for callers that have a live scene substep."""
        self._track_substep_hold_rows(self._read_hold_rows(scene, dt, offset), sim_time_s)

    def _track_substep_hold_rows(self, rows, sim_time_s, engaged=None):
        """Latch the first 200 Hz completion before a later 5 ms disturbance."""
        if not (self._substep_clutch_active or self.since is not None) or rows is None:
            return
        clutch = getattr(self, "clutch", None)
        previous = clutch.engaged if clutch is not None and engaged is not None else None
        if previous is not None:
            clutch.engaged = engaged
        try:
            assembly = {"entities": rows, "sim_time_s": sim_time_s}
            if not self._substep_ready(assembly):
                self.since = None
                return
            if self.since is None:
                self.since = sim_time_s
            if not duration_reached(sim_time_s - self.since, float(self.config.required_dwell_s)):
                return
            result = self._evaluate_full(assembly, assembly)
            if result.status == TaskStatus.SUCCESS:
                self._terminal_result = result
        finally:
            if previous is not None:
                clutch.engaged = previous

    def step_substep_forces(self, scene, dt):
        """Apply StudClutch, locator, and compliant BrickCarry wrenches at 200Hz."""
        now = getattr(self, "_substep_sim_time_s", 0.0)
        self._substep_sim_time_s = now + dt
        ox, oy, oz = getattr(scene.loader, "offset", (0.0, 0.0, 0.0))
        if getattr(self, "_substep_clutch_active", False):
            aliases = getattr(self, "_substep_aliases", None) or {}
            meta = getattr(self, "_substep_assembly_meta", None) or {}
            rows = {}
            for name in SITES:
                actual = aliases.get(name)
                if actual is None:
                    rows[name] = {
                        "position": (0.0, 0.0, -1.0),
                        "orientation_wxyz": IDENTITY,
                        "rotation": ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
                        "velocity": (0.0, 0.0, 0.0),
                        "angular_velocity": (0.0, 0.0, 0.0),
                        "support_contact_n": {},
                        "grasped": False,
                    }
                    continue
                obj = scene.get(actual)
                wpos, quat, rot, lin, ang = obj.read_substep_kinematics(dt)
                support, grasped = meta.get(name, ({}, False))
                rows[name] = {
                    "position": (wpos[0] - ox, wpos[1] - oy, wpos[2] - oz),
                    "orientation_wxyz": quat,
                    "rotation": rot,
                    "velocity": lin,
                    "angular_velocity": ang,
                    "support_contact_n": support,
                    "grasped": grasped,
                }
            # Reuse the measured poses and velocities already needed by the
            # clutch. Do not bridge a brief disturbance between two snapshots.
            assembly = {"entities": rows, "sim_time_s": now}
            if getattr(self, "_window_pre_steps", None) is None:
                self._check_pre_step(assembly)
            else:
                self._window_pre_steps.append((assembly, frozenset(self.clutch.engaged)))
            for cmd in self._step_clutch(assembly):
                target_id = aliases.get(cmd.entity_id, cmd.entity_id)
                scene.get(target_id).apply_wrench(cmd.force_n, cmd.torque_nm)
        if self.carry is not None and self.carry.holds:
            robots = getattr(scene, "_ruabench_robots", None) or {}
            half_sizes = getattr(self, "_substep_carry_half_sizes", None) or {}
            cached_hands = getattr(self, "_substep_carry_hands", None) or {}
            for arm, hold in list(self.carry.holds.items()):
                robot = robots.get(arm)
                hand_pose = None
                if robot is not None and hasattr(robot, "read_substep_hand_pose"):
                    live = robot.read_substep_hand_pose()
                    if live is not None:
                        hpos, hquat = live
                        hand_pose = Pose(
                            (hpos[0] - ox, hpos[1] - oy, hpos[2] - oz),
                            hquat,
                        )
                if hand_pose is None:
                    hand_pose = cached_hands.get(arm)
                if hand_pose is None:
                    continue
                obj = scene.get(hold.name)
                wpos, quat, rot, lin, ang = obj.read_substep_kinematics(dt)
                part = {
                    "position": (wpos[0] - ox, wpos[1] - oy, wpos[2] - oz),
                    "orientation_wxyz": quat,
                    "rotation": rot,
                    "velocity": lin,
                    "angular_velocity": ang,
                    "half_size": half_sizes.get(hold.name, (0.016, 0.008, 0.0048)),
                }
                cmd = self.carry.step_hold_wrench(arm, hand_pose, part, dt)
                if cmd is not None:
                    obj.apply_wrench(cmd.force_n, cmd.torque_nm)

    subtask_weights = {
        "bricks_installed": 45,
        "interfaces_engaged": 25,
        "studs_seated": 20,
        "native": 10,
    }

    def subtask_progress(self, state, result):
        m = result.metrics
        return {
            "bricks_installed": (45, fraction(m.get("placed", 0), len(SITES))),
            "interfaces_engaged": (
                25,
                fraction(m.get("engaged_pairs", 0), m.get("expected_pairs", 0)),
            ),
            "studs_seated": (20, fraction(m.get("seated_studs", 0), m.get("expected_studs", 0))),
        }

    def _reached_stock_metrics(self):
        n_r = len(self.reached_work_area)
        cached = getattr(self, "_reached_metrics_cache", None)
        if cached is not None and cached[0] == n_r:
            return cached[1]
        d = {
            "required_stock_reached": float(len(self.reached_work_area.intersection(SITES))),
            "spare_stock_reached": float(len(self.reached_work_area.difference(SITES))),
        }
        self._reached_metrics_cache = (n_r, d)
        return d

    def evaluate(self, state):
        terminal = getattr(self, "_terminal_result", None)
        if terminal is not None:
            return terminal
        assembly, _ = self._assembly_state(state)
        now = float(assembly["sim_time_s"])
        if (
            self.stock.rows
            and not self.assignment
            and not self.clutch.engaged
            and not self.first_pass_missed
            and not self.process.get("failure")
            and self.since is None
            and now < self.next_peg_measurement_s
        ):
            # Fast-path when no brick is assigned to any assembly site yet: verify no default site brick is installed
            any_inst = False
            for name in self.sites:
                if self._installed(assembly, name):
                    any_inst = True
                    break
            if not any_inst:
                key = (
                    len(self.stock.arrivals),
                    getattr(self.stock, "total_returns", 0),
                    len(self.reached_work_area),
                    self._cached_seated_studs,
                    self._cached_max_seam_gap,
                )
                cached = self._eval_cache
                if cached is not None and cached[0] == key:
                    return cached[1]
                res = self._evaluate_full(state, assembly)
                self._eval_cache = (key, res)
                return res
        return self._evaluate_full(state, assembly)

    @measured_progress
    def _evaluate_full(self, state, assembly):
        result = super().evaluate(assembly)
        if not self.stock.rows:
            return result
        counts = dict.fromkeys(PICK_Y_M, 0)
        for name, piece in self.assignment.items():
            arm = self.receipts.get(piece)
            if arm in counts and result.metrics[name]:
                counts[arm] += 1
        metrics = {
            **result.metrics,
            "left_installed": float(counts["left"]),
            "right_installed": float(counts["right"]),
            "belt_speed_m_s": self.belt_speed,
            "pieces_fed": float(len(self.stock.arrivals)),
            "pieces_returned": float(getattr(self.stock, "total_returns", 0)),
            **self._reached_stock_metrics(),
        }
        if self.single_set_only:
            metrics["first_pass_missed"] = float(len(self.first_pass_missed))
        return replace(result, metrics=metrics)

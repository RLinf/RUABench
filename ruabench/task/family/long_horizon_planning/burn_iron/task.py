"""Success and scoring rules for the standalone R-IRON-OXYGEN-01 task."""

from dataclasses import replace
from math import hypot

import numpy as np

from ruabench.core.language import instruction_template
from ruabench.env.scene.physics.contacts import contact_source, is_contact_grasped
from ruabench.task.base import TaskResult, TaskStatus
from ruabench.task.family.long_horizon_planning.burn_iron.base import IronOxygenTask
from ruabench.task.family.long_horizon_planning.burn_iron.handling import IronHandlingGuard
from ruabench.task.shared.predicates import measured_bilateral_grasp
from ruabench.task.shared.scoring import (
    LedgerRule,
    ViolationEvent,
    fact_boolean,
    fact_number,
    reset_scoring,
    scored_evaluation,
)
from ruabench.task.shared.scoring.score_window import ScoreWindow
from ruabench.task.shared.substep_guards import substep_local_position

_DEFAULT_HANDLING = {"gauze_dwell_s": 0.3}
_EYE3 = np.eye(3, dtype=np.float64)
_COIL_SIGNS = np.array(
    [[sx, sy, sz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)],
    dtype=np.float64,
)


def _handling_evidence(task):
    guard = getattr(task, "handling", None)
    if guard is None:
        return (), None
    events = ()
    if guard.violation is not None:
        events = (ViolationEvent(**guard.violation, confirmed=True),)
    return events, "Native held-wire/lid-opening detector plus external certificates."


def _score_facts(task, state):
    fields = task.state_fields()
    facts = {}
    process = fields.get("process", {})
    fixture = state.get("entities", {}).get("fixture", {})
    if "grasped" in fixture:
        facts["fixture_grasped"] = measured_bilateral_grasp(fixture)
    facts["native_heating_observed"] = task.model.flame_energy_j > 0
    if "handling" in fields:
        facts["gauze_rest_completed"] = fields["handling"]["gauze_rest_completed"]
    if "in_jar" in process:
        facts["native_in_jar"] = bool(process["in_jar"])
    if "jar_conversion_fraction" in process:
        facts["jar_conversion_fraction"] = process["jar_conversion_fraction"]
    facts["required_jar_conversion_fraction"] = task.model.config[
        "required_jar_conversion_fraction"
    ]
    return facts


def _score_fractions(facts, missing):
    conversion = fact_number(facts, "jar_conversion_fraction", missing)
    conversion_target = fact_number(facts, "required_jar_conversion_fraction", missing, 0.15)
    if conversion_target <= 0:
        raise ValueError("Iron conversion target must be positive")
    return {
        "r1": float(fact_boolean(facts, "fixture_grasped", missing)),
        "r2": float(fact_boolean(facts, "native_heating_observed", missing)),
        "gauze": float(fact_boolean(facts, "gauze_rest_completed", missing)),
        "r3": float(fact_boolean(facts, "native_in_jar", missing)),
        "r4": float(conversion >= conversion_target)
        if "required_jar_conversion_fraction" in facts
        else 0.0,
    }


class StandaloneIronOxygenTask(IronOxygenTask):
    instruction = instruction_template("R-IRON-OXYGEN-01")
    ledger_rule = LedgerRule(
        weights={"r1": 15, "r2": 20, "gauze": 15, "r3": 20, "r4": 20, "native": 10},
        modes={
            "r1": "historical",
            "r2": "historical",
            "r3": "current",
            "r4": "current",
            "gauze": "historical",
        },
        read=_score_facts,
        fractions=_score_fractions,
        extra_violations=frozenset({"wire_used_to_open_lid"}),
        evidence=_handling_evidence,
    )
    config_fields = IronOxygenTask.config_fields | {"handling_rules"}
    # Archive the refreshed jar check together with the score.
    evaluate_before_state_fields = True

    def _describe_instruction(self):
        text = super()._describe_instruction()
        if self.config.get("handling_rules", _DEFAULT_HANDLING):
            text = text.replace(
                "You can rest the holder on the ceramic-center wire gauze to free the hand for the lid. ",
                "Release and stably rest the holder on the ceramic-center wire gauze at least once. ",
            )
            text += " Open the lid separately; do not use the held wire assembly to push it open."
        return text

    def _reset_process(self):
        self._substep_lost = False
        self._pending_substeps = 0
        self._substep_stopped = False
        self._grasp_recorded = False
        super()._reset_process()
        rules = self.config.get("handling_rules", _DEFAULT_HANDLING)
        self.handling = (
            IronHandlingGuard(
                next(e.parameters for e in self.definitions if e.entity_id == "stand"),
                gauze_dwell_s=rules["gauze_dwell_s"],
            )
            if rules
            else None
        )

    @reset_scoring
    def sample_episode(self, seed):
        super().sample_episode(seed)
        if self.handling is None:
            return
        fixture = next(entity for entity in self.definitions if entity.entity_id == "fixture")
        contacts = fixture.parameters.get("support_contacts", ())
        if "lid" not in contacts:
            # Add the measurement to this episode's fixture, preserving the shared recipe.
            fixture_with_lid_contact = replace(
                fixture, parameters={**fixture.parameters, "support_contacts": [*contacts, "lid"]}
            )
            self.definitions = tuple(
                fixture_with_lid_contact if entity is fixture else entity
                for entity in self.definitions
            )

    @reset_scoring
    def reset(self, context, rng):
        super().reset(context, rng)

    def step_substep_events(self, scene, dt, sim_time_s):
        from ruabench.task.shared.substep_guards import check_substep_min_z

        if self._substep_stopped:
            return
        if self._pending_substeps <= 0:
            if not self._substep_lost:
                self._substep_lost = check_substep_min_z(scene, ("fixture",), 0.65, dt) is not None
            return
        self._pending_substeps -= 1
        state = scene.read_substep_state(("fixture", "jar", "lid", "lamp", "stand"), dt, sim_time_s)
        fixture = state["entities"]["fixture"]
        # Object substep snapshots include measured forces and grasped, but
        # omit the source label present on a full scene snapshot.
        contact = fixture.get("contact_force_n")
        if contact and "grasped" in fixture:
            fixture.setdefault("grasped_source", contact_source(contact))
        self._substep_lost = fixture["position"][2] < 0.65
        # Heating and gauze completion persist in the process. A grasp can
        # disappear before the next sampling boundary, so settle it once.
        if self.handling is not None:
            entities = state["entities"]
            self.handling.observe(
                state, lid_open=self.lid_is_open(entities["jar"], entities["lid"])
            )
        if (
            self._substep_lost
            or (self.handling is not None and self.handling.violation is not None)
            or self.latest["success"]
            or sim_time_s >= self.config.timeout_s
            or (not self._grasp_recorded and fixture.get("grasped"))
        ):
            result = self.evaluate(state)
            if result.status != TaskStatus.RUNNING:
                self._substep_stopped = True
                return
            self._grasp_recorded = bool(result.metrics.get("score_r1"))
        tick = self.visual_tick
        self._advance_process(state, dt)
        # Only update() can publish legacy visual commands.
        self.visual_tick = tick

    @staticmethod
    def _freeze_val(value):
        if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
            value, (bool, np.bool_)
        ):
            return float(value)
        return value

    def begin_score_window(self, length):
        if self._substep_stopped:
            return None
        budget = self._pending_substeps
        idx = 0
        static_cache = {}
        use_native = None

        def read_static_or_dyn(name, obj, dt, ox, oy, oz):
            cached = static_cache.get(name)
            if cached is not None:
                return cached
            if getattr(obj, "body", True) is None:
                st = obj.get_state()
                p = st["position"]
                pos = (float(p[0]) - ox, float(p[1]) - oy, float(p[2]) - oz)
                rot = st.get("rotation")
                rot_t = None if rot is None else tuple(tuple(float(v) for v in row) for row in rot)
                pose = (pos, rot_t)
                static_cache[name] = pose
                return pose
            p, _, r, _, _ = obj.read_substep_kinematics(dt)
            return ((float(p[0]) - ox, float(p[1]) - oy, float(p[2]) - oz), r)

        def observe(scene, dt, now):
            nonlocal idx, use_native
            if idx >= budget:
                idx += 1
                pos = substep_local_position(scene, "fixture", dt)
                return ("tail", None if pos is None else float(pos[2]))
            if use_native is None:
                use_native = False
                if self.spark_display is None and hasattr(scene, "get"):
                    try:
                        f_obj = scene.get("fixture")
                        l_obj = scene.get("lid")
                        scene.get("jar")
                        scene.get("lamp")
                        scene.get("stand")
                    except KeyError:
                        f_obj = l_obj = None
                    if (
                        getattr(f_obj, "body", None) is not None
                        and hasattr(f_obj, "read_substep_kinematics")
                        and hasattr(f_obj, "read_substep_contacts")
                        and getattr(l_obj, "body", None) is not None
                        and hasattr(l_obj, "read_substep_kinematics")
                        and hasattr(l_obj, "read_substep_support_contact")
                    ):
                        use_native = True
            if use_native:
                loader = getattr(scene, "loader", None)
                ox, oy, oz = getattr(loader, "offset", (0.0, 0.0, 0.0))
                robot = getattr(scene, "_substep_robot_contacts", None)
                f_obj = scene.get("fixture")
                l_obj = scene.get("lid")
                fp, _, f_rot, f_vel, f_ang = f_obj.read_substep_kinematics(dt)
                f_pos = (float(fp[0]) - ox, float(fp[1]) - oy, float(fp[2]) - oz)
                contact, support = f_obj.read_substep_contacts(robot)
                f_grasped = bool(is_contact_grasped(contact))
                f_grasped_source = contact_source(contact) if contact else None
                f_contact = (
                    None
                    if contact is None
                    else tuple((k, self._freeze_val(v)) for k, v in contact.items())
                )
                stand_vec = support.get("stand")
                f_stand_w = None if stand_vec is None else tuple(float(v) for v in stand_vec)
                f_stand_n = None if f_stand_w is None else hypot(*f_stand_w)
                lid_vec = support.get("lid")
                f_lid_n = None if lid_vec is None else hypot(*lid_vec)
                lp, _, l_rot, _, _ = l_obj.read_substep_kinematics(dt)
                l_pos = (float(lp[0]) - ox, float(lp[1]) - oy, float(lp[2]) - oz)
                lid_jar_n = float(l_obj.read_substep_support_contact("jar", robot))
                jar_pose = read_static_or_dyn("jar", scene.get("jar"), dt, ox, oy, oz)
                lamp_pose = read_static_or_dyn("lamp", scene.get("lamp"), dt, ox, oy, oz)
                stand_pose = read_static_or_dyn("stand", scene.get("stand"), dt, ox, oy, oz)
                raw_state = None
            else:
                state = scene.read_substep_state(
                    ("fixture", "jar", "lid", "lamp", "stand"), dt, now
                )
                entities = state["entities"]
                fixture = entities["fixture"]
                contact = fixture.get("contact_force_n")
                if contact and "grasped" in fixture:
                    fixture.setdefault("grasped_source", contact_source(contact))
                f_pos = tuple(float(v) for v in fixture["position"])
                fr = fixture.get("rotation")
                f_rot = None if fr is None else tuple(tuple(float(v) for v in row) for row in fr)
                fv = fixture.get("velocity")
                f_vel = None if fv is None else tuple(float(v) for v in fv)
                fa = fixture.get("angular_velocity")
                f_ang = None if fa is None else tuple(float(v) for v in fa)
                f_grasped = fixture["grasped"] if "grasped" in fixture else None
                f_grasped_source = fixture.get("grasped_source")
                f_contact = (
                    None
                    if contact is None
                    else tuple((k, self._freeze_val(v)) for k, v in contact.items())
                )
                sup_n = fixture.get("support_contact_n") or {}
                sup_w = fixture.get("support_contact_force_w") or {}
                f_stand_n = self._freeze_val(sup_n["stand"]) if "stand" in sup_n else None
                f_stand_w = tuple(float(v) for v in sup_w["stand"]) if "stand" in sup_w else None
                f_lid_n = self._freeze_val(sup_n["lid"]) if "lid" in sup_n else None
                lid = entities["lid"]
                l_pos = tuple(float(v) for v in lid["position"])
                lr = lid.get("rotation")
                l_rot = None if lr is None else tuple(tuple(float(v) for v in row) for row in lr)
                lid_jar_n = float((lid.get("support_contact_n") or {}).get("jar", 0.0))

                def freeze_pose(ent):
                    rot = ent.get("rotation")
                    return (
                        tuple(float(v) for v in ent["position"]),
                        None if rot is None else tuple(tuple(float(v) for v in row) for row in rot),
                    )

                jar_pose = freeze_pose(entities["jar"])
                lamp_pose = freeze_pose(entities["lamp"])
                stand_pose = freeze_pose(entities["stand"])
                raw_state = state if self.spark_display is not None else None
            idx += 1
            return (
                "step",
                float(now),
                f_pos,
                f_rot,
                f_vel,
                f_ang,
                f_grasped,
                f_grasped_source,
                f_contact,
                f_stand_n,
                f_stand_w,
                f_lid_n,
                l_pos,
                l_rot,
                lid_jar_n,
                jar_pose,
                lamp_pose,
                stand_pose,
                raw_state,
            )

        return ScoreWindow(self, length, observe, self._iron_window)

    @staticmethod
    def _build_iron_state(step):
        (
            _,
            now,
            f_pos,
            f_rot,
            f_vel,
            f_ang,
            f_grasped,
            f_grasped_source,
            f_contact,
            f_stand_n,
            f_stand_w,
            f_lid_n,
            l_pos,
            l_rot,
            lid_jar_n,
            jar_pose,
            lamp_pose,
            stand_pose,
            raw_state,
        ) = step
        if raw_state is not None:
            return raw_state
        fixture = {"position": f_pos}
        if f_rot is not None:
            fixture["rotation"] = f_rot
        if f_vel is not None:
            fixture["velocity"] = f_vel
        if f_ang is not None:
            fixture["angular_velocity"] = f_ang
        if f_grasped is not None:
            fixture["grasped"] = f_grasped
        if f_grasped_source is not None:
            fixture["grasped_source"] = f_grasped_source
        if f_contact is not None:
            fixture["contact_force_n"] = dict(f_contact)
        sup_n = {}
        if f_stand_n is not None:
            sup_n["stand"] = f_stand_n
        if f_lid_n is not None:
            sup_n["lid"] = f_lid_n
        if sup_n:
            fixture["support_contact_n"] = sup_n
        if f_stand_w is not None:
            fixture["support_contact_force_w"] = {"stand": f_stand_w}
        lid = {"position": l_pos, "support_contact_n": {"jar": lid_jar_n}}
        if l_rot is not None:
            lid["rotation"] = l_rot

        def pose_dict(pose):
            d = {"position": pose[0]}
            if pose[1] is not None:
                d["rotation"] = pose[1]
            return d

        return {
            "sim_time_s": now,
            "entities": {
                "fixture": fixture,
                "lid": lid,
                "jar": pose_dict(jar_pose),
                "lamp": pose_dict(lamp_pose),
                "stand": pose_dict(stand_pose),
            },
        }

    def _iron_window(self, frames, dt):
        if self._substep_stopped:
            return
        steps = [f for f in frames if f is not None and f[0] == "step"]
        tails = [f[1] for f in frames if f is not None and f[0] == "tail"]
        if steps:
            m = len(steps)
            f_pos = np.asarray([s[2] for s in steps], dtype=np.float64)
            f_rot = np.asarray([_EYE3 if s[3] is None else s[3] for s in steps], dtype=np.float64)
            l_pos = np.asarray([s[12] for s in steps], dtype=np.float64)
            l_rot = np.asarray([_EYE3 if s[13] is None else s[13] for s in steps], dtype=np.float64)
            lid_jar = np.fromiter((float(s[14] or 0.0) for s in steps), dtype=np.float64, count=m)
            j_pos = np.asarray([s[15][0] for s in steps], dtype=np.float64)
            j_rot = np.asarray(
                [_EYE3 if s[15][1] is None else s[15][1] for s in steps], dtype=np.float64
            )
            lamp_pos = np.asarray([s[16][0] for s in steps], dtype=np.float64)
            lamp_rot = np.asarray(
                [_EYE3 if s[16][1] is None else s[16][1] for s in steps], dtype=np.float64
            )
            dropped = f_pos[:, 2] < 0.65
            on_gauze = np.fromiter(
                (
                    bool(
                        isinstance(s[9], (int, float))
                        and not isinstance(s[9], bool)
                        and s[9] > 0.02
                    )
                    for s in steps
                ),
                dtype=bool,
                count=m,
            )
            cw = f_pos + f_rot[:, :, 0] * 0.122 + f_rot[:, :, 2] * 0.014
            hp = lamp_pos + lamp_rot[:, :, 2] * 0.133
            in_flame = ((cw[:, 0] - hp[:, 0]) ** 2 + (cw[:, 1] - hp[:, 1]) ** 2 < 0.018 * 0.018) & (
                np.abs(cw[:, 2] - hp[:, 2]) < 0.022
            )
            cc = f_pos + f_rot[:, :, 0] * 0.121 + f_rot[:, :, 2] * 0.014 - j_pos
            lc = np.einsum("nji,nj->ni", j_rot, cc)
            in_jar = np.zeros(m, dtype=bool)
            broad = (
                (lc[:, 0] ** 2 + lc[:, 1] ** 2 < 0.090 * 0.090)
                & (lc[:, 2] > -0.005)
                & (lc[:, 2] < 0.270)
            )
            if broad.any():
                cand = np.flatnonzero(broad)
                rel = np.einsum("nji,njk->nik", j_rot[cand], f_rot[cand])
                ax = rel[:, :, 0] * 0.0185
                ay = rel[:, :, 1] * 0.012
                az = rel[:, :, 2] * 0.012
                ez = np.abs(ax[:, 2]) + np.abs(ay[:, 2]) + np.abs(az[:, 2])
                z_ok = (lc[cand, 2] - ez > 0.024) & (lc[cand, 2] + ez < 0.239)
                cx = (
                    lc[cand, 0:1]
                    + ax[:, 0:1] * _COIL_SIGNS[:, 0]
                    + ay[:, 0:1] * _COIL_SIGNS[:, 1]
                    + az[:, 0:1] * _COIL_SIGNS[:, 2]
                )
                cy = (
                    lc[cand, 1:2]
                    + ax[:, 1:2] * _COIL_SIGNS[:, 0]
                    + ay[:, 1:2] * _COIL_SIGNS[:, 1]
                    + az[:, 1:2] * _COIL_SIGNS[:, 2]
                )
                in_jar[cand] = z_ok & np.all(cx * cx + cy * cy < 0.060 * 0.060, axis=1)
            lid_open = np.ones(m, dtype=bool)
            seated = lid_jar > 0.02
            if seated.any():
                sc = np.flatnonzero(seated)
                cap = np.einsum("nji,nj->ni", j_rot[sc], l_pos[sc] - j_pos[sc])
                lz = l_rot[sc, :, 2]
                jz = j_rot[sc, :, 2]
                align = np.sum(lz * jz, axis=1)
                n = np.einsum("nji,nj->ni", j_rot[sc], lz)
                nz = np.where(n[:, 2] > 1e-9, n[:, 2], 1e-9)
                center_gap = cap[:, 2] - 0.240 + (n[:, 0] * cap[:, 0] + n[:, 1] * cap[:, 1]) / nz
                rim_gap = np.abs(center_gap) + 0.061 * np.sqrt(n[:, 0] ** 2 + n[:, 1] ** 2) / nz
                lid_open[sc] = (
                    (cap[:, 0] ** 2 + cap[:, 1] ** 2 > 0.008 * 0.008)
                    | (align < 0.9998)
                    | (rim_gap > 0.0015)
                )

            timeout_s = self.config.timeout_s
            for k, step in enumerate(steps):
                if self._substep_stopped or self._pending_substeps <= 0:
                    break
                self._pending_substeps -= 1
                sim_time_s = step[1]
                f_grasped = step[6]
                self._substep_lost = bool(dropped[k])
                state = None
                if self.handling is not None:
                    state = self._build_iron_state(step)
                    self.handling.observe(state, lid_open=bool(lid_open[k]))
                if (
                    self._substep_lost
                    or (self.handling is not None and self.handling.violation is not None)
                    or self.latest["success"]
                    or sim_time_s >= timeout_s
                    or (not self._grasp_recorded and f_grasped)
                ):
                    if state is None:
                        state = self._build_iron_state(step)
                    result = self.evaluate(state)
                    if result.status != TaskStatus.RUNNING:
                        self._substep_stopped = True
                        break
                    self._grasp_recorded = bool(result.metrics.get("score_r1"))
                self.flags = {
                    "in_flame": bool(in_flame[k]),
                    "in_jar": bool(in_jar[k]),
                    "lid_open": bool(lid_open[k]),
                    "on_gauze": bool(on_gauze[k]),
                }
                self.latest = self.model.step(dt, **self.flags)
                if self.spark_display is not None:
                    if state is None:
                        state = self._build_iron_state(step)
                    self.spark_display.advance(state, dt, self.latest["reaction_rate_g_s"])
        if not self._substep_stopped and not self._substep_lost:
            for z in tails:
                if z is not None and z < 0.65:
                    self._substep_lost = True
                    break

    def _advance_process(self, state, dt):
        commands = super().update(state, dt)
        if self.handling is not None:
            self.handling.observe(state, lid_open=self.flags["lid_open"])
        return commands

    def update(self, state, dt):
        count = max(1, int(getattr(self, "_ruabench_decimated_substeps", 1)))
        self._pending_substeps = count - 1
        self._substep_stopped = False
        # The first substep is advanced here; hooks supply the remaining ones.
        return self._advance_process(state, dt / count)

    def state_fields(self):
        fields = super().state_fields()
        if self.handling is not None:
            fields["handling"] = self.handling.state_fields()
        return fields

    @scored_evaluation
    def evaluate(self, state):
        current = self.geometric_conditions(state)
        # The model has already advanced using the earlier pose. Score the ending pose.
        self.flags["in_jar"] = current["in_jar"]
        handling = self.handling
        if handling is not None:
            handling.observe(state, lid_open=current["lid_open"])

        result = super().evaluate(state)
        if handling is not None:
            metrics = {**result.metrics, "gauze_rest_completed": float(handling.gauze_completed)}
            if handling.violation is not None:
                return TaskResult(TaskStatus.FAILURE, "wire_used_to_open_lid", metrics)
            result = replace(result, metrics=metrics)
        if (
            getattr(self, "_substep_lost", False)
            or state["entities"]["fixture"]["position"][2] < 0.65
        ):
            return TaskResult(TaskStatus.FAILURE, "sample_dropped", result.metrics)
        if result.status != TaskStatus.SUCCESS:
            return result
        now, deadline = state["sim_time_s"], self.config.timeout_s
        needs_rest = handling is not None and not handling.gauze_completed
        if now > deadline or (needs_rest and now >= deadline):
            return TaskResult(TaskStatus.FAILURE, "reaction_target_not_reached", result.metrics)
        if needs_rest:
            return TaskResult(TaskStatus.RUNNING, "gauze_rest_required", result.metrics)
        return result

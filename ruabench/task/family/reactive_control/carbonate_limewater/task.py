import math
from dataclasses import dataclass, replace
from math import cos, exp, sin

import numpy as np

from ruabench.core.language import instruction_template
from ruabench.core.layout import Region2D
from ruabench.env.scene.scene_types import VisualCommand, configured_entities
from ruabench.task.base import BaseTask as BaseTask
from ruabench.task.base import TaskResult as TaskResult
from ruabench.task.base import TaskStatus as TaskStatus
from ruabench.task.shared.dwell import continuous_hold
from ruabench.task.shared.scoring import weighted_score

__all__ = [
    "Carbonation",
    "LimewaterEndpointTask",
    "LimewaterProcessTrialTask",
    "LimewaterTrialTask",
    "Parameters",
    "Task",
    "bubble_position",
    "configure_materials",
]

# Conserved sequential-carbonation prototype; not an equilibrium solver.


@dataclass(frozen=True)
class Parameters:
    initial_calcium_mmol: float = 0.3
    full_flow_ml_min: float = 60.0
    absorbed_fraction: float = 0.6
    molar_volume_ml_per_mmol: float = 24.0
    line_response_s: float = 0.4
    reaction_response_s: float = 0.5


class Carbonation:
    def __init__(self, parameters=Parameters()):
        self.p = parameters
        self.hydroxide = parameters.initial_calcium_mmol
        self.solid = self.bicarbonate = self.pending = self.excess = 0.0
        self.inlet_ml = self.outlet_ml = self.absorbed = self.vented = 0.0
        self.outlet_flow_ml_s = 0.0

    def step(self, relative_flow, dt):
        p = self.p
        inlet = max(0.0, min(1.0, relative_flow)) * p.full_flow_ml_min / 60
        decay = exp(-dt / p.line_response_s)
        volume = inlet * dt + (self.outlet_flow_ml_s - inlet) * p.line_response_s * (1 - decay)
        self.outlet_flow_ml_s = inlet + (self.outlet_flow_ml_s - inlet) * decay
        self.inlet_ml += inlet * dt
        self.outlet_ml += volume
        carbon = volume / p.molar_volume_ml_per_mmol
        self.absorbed += carbon * p.absorbed_fraction
        self.vented += carbon * (1 - p.absorbed_fraction)
        self.pending += carbon * p.absorbed_fraction
        reacted = self.pending * (1 - exp(-dt / p.reaction_response_s))
        self.pending -= reacted
        precipitated = min(self.hydroxide, reacted)
        self.hydroxide -= precipitated
        self.solid += precipitated
        dissolved = min(self.solid, reacted - precipitated)
        self.solid -= dissolved
        self.bicarbonate += dissolved
        self.excess += reacted - precipitated - dissolved

    @property
    def cloudiness(self):
        return self.solid / self.p.initial_calcium_mmol

    def balances(self):
        return {
            "calcium_mmol": self.hydroxide
            + self.solid
            + self.bicarbonate
            - self.p.initial_calcium_mmol,
            "absorbed_carbon_mmol": self.solid
            + 2 * self.bicarbonate
            + self.pending
            + self.excess
            - self.absorbed,
            "line_gas_ml": self.inlet_ml
            - self.outlet_ml
            - self.p.line_response_s * self.outlet_flow_ml_s,
        }


def bubble_position(age, serial, liquid_top):
    """A representative bubble detaches below the downward tube before rising."""
    detach_s = 0.12
    birth_z = 0.012 - 0.0025
    up_age = max(0.0, age - detach_s)
    side = 0.0065 * min(1.0, age / detach_s) + 0.0035 * min(1.0, up_age / 0.35)
    swirl = (0.0004 + min(up_age, 0.8) * 0.0015) if up_age else 0.0
    phase = serial * 2.399 + up_age * 0.7
    front_x, front_y = 0.733160, 0.680056
    return (
        front_x * side + swirl * cos(phase),
        front_y * side + swirl * sin(phase),
        min(liquid_top + 0.00045, birth_z + 0.055 * up_age),
    )


# Contact-driven valve calibration; not the complete carbonation benchmark.


def configure_materials(scene):
    """Use the installed Isaac glass library in both native preview and trial."""
    import numpy as np
    from isaacsim.core.api.materials import OmniGlass
    from pxr import Sdf, Usd, UsdGeom, UsdLux, UsdShade

    stage = scene.get("beaker").sim.stage
    glass = OmniGlass(
        prim_path="/World/LimewaterMaterials/Glass",
        color=np.array([1.0, 1.0, 1.0]),
        ior=1.47,
        depth=0.002,
        thin_walled=True,
    )
    glass.shaders_list[0].CreateInput("frosting_roughness", Sdf.ValueTypeNames.Float).Set(0.015)
    UsdShade.MaterialBindingAPI.Apply(
        stage.GetPrimAtPath(scene.get("beaker").prim_path + "/glass/geometry")
    ).Bind(glass.material)
    stage.GetPrimAtPath(scene.get("beaker").prim_path + "/glass/geometry").CreateAttribute(
        "primvars:doNotCastShadows", Sdf.ValueTypeNames.Bool
    ).Set(True)
    for entity_id in ["cylinder", "flowmeter", "stand", "tubing"]:
        for prim in list(Usd.PrimRange(stage.GetPrimAtPath(scene.get(entity_id).prim_path))):
            if prim.IsA(UsdGeom.Gprim):
                material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
                if material and "ClearTube" in str(material.GetPath()):
                    UsdShade.MaterialBindingAPI.Apply(prim).Bind(glass.material)
                    prim.CreateAttribute("primvars:doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(
                        True
                    )
    # RTX can treat the double glass base as an opaque shadow caster.
    # Explicit mesh membership preserves all other shadows, including the
    # opaque suspension and instanced robot meshes.
    beaker_leaf = "/" + scene.get("beaker").prim_path.rsplit("/", 1)[-1] + "/"
    glass_marker = beaker_leaf + "glass/"
    casters = [
        prim.GetPath()
        for prim in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies())
        if prim.IsA(UsdGeom.Gprim) and glass_marker not in str(prim.GetPath())
    ]
    for prim in stage.Traverse():
        if prim.HasAPI(UsdLux.LightAPI):
            links = UsdLux.LightAPI(prim).GetShadowLinkCollectionAPI()
            links.CreateIncludeRootAttr(False)
            links.CreateExcludesRel().ClearTargets(True)
            links.CreateIncludesRel().SetTargets(casters)


class LimewaterTrialTask(BaseTask):
    task_id = "L-CARBONATE-01"
    instruction = "Calibration trial: grasp the red lever, turn the passive gas valve clockwise by 90 degrees to close it, release and withdraw. The suspension is preset for this manipulation trial."
    config_fields = frozenset({"entities", "timeout_s", "required_dwell_s", "liquid_top_m"})

    def __init__(self, config):
        self.config = config
        self._reset_fields()

    def _reset_fields(self):
        self.quiet_since = None
        self.bilateral_contact = False
        self.angle = 0
        self.flow = 1
        self.tail = 0
        self._last_visual = -1
        self.births = []
        self.next_birth = 0
        self.max_contact = 0
        self.pad_contact = False
        self.pad_offset = 0

    def build_scene(self, builder):
        for entity in configured_entities(self.task_id, self.config.entities):
            builder.add(entity)

    def reset(self, context, rng):
        self._reset_fields()
        configure_materials(context)

    def state_fields(self):
        return {
            "process": {
                "calibration_only": True,
                "valve_angle_rad": self.angle,
                "relative_inlet_flow": self.flow,
                "bilateral_contact_seen": self.bilateral_contact,
            }
        }

    def update(self, state, dt):
        now = state["sim_time_s"]
        v = state["entities"]["valve"]
        self.angle = v["angle_rad"]
        self.flow = 0 if self.angle <= -math.pi / 2 + 0.025 else math.cos(self.angle) ** 2
        force = v.get("contact_force_n") or {}
        left = force.get("left_finger_n", 0)
        right = force.get("right_finger_n", 0)
        self.bilateral_contact |= min(left, right) > 0.1
        self.max_contact = max(self.max_contact, left, right)
        robot = state["robot"]
        w, x, y, z = robot["hand_quaternion"]
        axis = (2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y))
        offset = [v["handle_position"][i] - robot["finger_mid_position"][i] for i in range(3)]
        self.pad_offset = sum(a * b for a, b in zip(axis, offset))
        lateral = math.sqrt(sum((offset[i] - self.pad_offset * axis[i]) ** 2 for i in range(3)))
        # Panda finger_mid is the joint origin. RubberGray occupies local
        # z=36.09..53.90 mm; keep the 7 mm handle inside that actual pad.
        self.pad_contact |= (
            min(left, right) > 0.1 and 0.040 <= self.pad_offset <= 0.050 and lateral < 0.014
        )
        clear = (
            robot["finger_gap"] > 0.075
            and robot["finger_mid_position"][2] > 1.06
            and min(left, right) < 0.1
        )
        if self.flow == 0 and clear and self.bilateral_contact and self.pad_contact:
            if self.quiet_since is None:
                self.quiet_since = now
        else:
            self.quiet_since = None
        if now - self._last_visual < 0.04:
            return ()
        self._last_visual = now
        top = self.config.liquid_top_m
        lifetime = (top - 0.013) / 0.055
        self.births = [b for b in self.births if now - b < lifetime]
        if self.flow > 0.05 and now >= self.next_birth:
            self.births.append(now)
            self.next_birth = now + 0.065 / max(0.1, self.flow)
        self.births = self.births[-18:]
        commands = [VisualCommand("beaker", "liquid", color=(0.88, 0.91, 0.93), opacity=1.0)]
        for i in range(18):
            active = i < len(self.births)
            age = now - self.births[i] if active else 0
            z = 0.012 + 0.055 * age
            commands.append(
                VisualCommand(
                    "beaker",
                    "bubble_" + str(i),
                    translation=(0.0006 * math.sin(i * 2.4), 0.0006 * math.cos(i * 2.4), z),
                    opacity=0.15 if active else 0,
                )
            )
        commands.append(
            VisualCommand("flowmeter", "float", translation=(0, 0, 0.080 + 0.08 * self.flow))
        )
        return tuple(commands)

    def evaluate(self, state):
        metrics = {
            "calibration_only": 1.0,
            "valve_angle_rad": self.angle,
            "relative_inlet_flow": self.flow,
            "bilateral_contact_seen": float(self.bilateral_contact),
            "black_pad_alignment_seen": float(self.pad_contact),
            "max_finger_contact_n": self.max_contact,
        }
        if (
            self.quiet_since is not None
            and state["sim_time_s"] - self.quiet_since >= self.config.required_dwell_s
        ):
            return TaskResult(
                TaskStatus.SUCCESS, "Physical valve closure and withdrawal demonstrated", metrics
            )
        return TaskResult(TaskStatus.RUNNING, "Contact-driven valve calibration", metrics)


# Flow-coupled visual process prototype with actual contact-driven valve closure.


class LimewaterProcessTrialTask(LimewaterTrialTask):
    instruction = "Process prototype: bubble CO2 through clear limewater to form a milky calcium carbonate suspension. Grasp and turn the red valve clockwise to stop the gas, release, withdraw and observe the remaining bubbles disappear. Excess CO2 can consume the solid."
    config_fields = LimewaterTrialTask.config_fields | {"process_parameters"}

    def _reset_fields(self):
        super()._reset_fields()
        self.process = Carbonation(Parameters(**dict(self.config.process_parameters)))
        self.gas_births = []
        self.bubble_credit = 0.0
        self.bubble_serial = 0
        self._hidden_beaker_parts = set()

    def reset(self, context, rng):
        if not context.get("beaker").sim.has_rtx_sensors():
            self._reset_fields()
            return
        super().reset(context, rng)
        import numpy as np
        from isaacsim.core.api.materials import OmniGlass
        from pxr import Usd, UsdGeom, UsdLux, UsdShade

        beaker = context.get("beaker")
        stage = beaker.sim.stage
        bubble = OmniGlass(
            prim_path="/World/LimewaterMaterials/GasBubble",
            color=np.array([1.0, 1.0, 1.0]),
            ior=1.12,
            depth=0.003,
            thin_walled=False,
        )
        for i in range(18):
            UsdShade.MaterialBindingAPI.Apply(
                stage.GetPrimAtPath(beaker.prim_path + f"/bubble_{i}/geometry")
            ).Bind(bubble.material)
        # A stable optical approximation throughout the process: omit only
        # transparent process visuals from direct shadows, never switch the
        # shadow model at first precipitation. Hardware shadows stay enabled.
        beaker_leaf = "/" + beaker.prim_path.rsplit("/", 1)[-1] + "/"
        excluded_markers = tuple(
            beaker_leaf + suffix for suffix in ("glass/", "liquid/", "bubble_", "ripple_")
        )
        casters = [
            p.GetPath()
            for p in Usd.PrimRange.Stage(stage, Usd.TraverseInstanceProxies())
            if p.IsA(UsdGeom.Gprim)
            and not any(marker in str(p.GetPath()) for marker in excluded_markers)
        ]
        for p in stage.Traverse():
            if p.HasAPI(UsdLux.LightAPI):
                links = UsdLux.LightAPI(p).GetShadowLinkCollectionAPI()
                links.CreateIncludeRootAttr(False)
                links.CreateExcludesRel().ClearTargets(True)
                links.CreateIncludesRel().SetTargets(casters)

    def state_fields(self):
        fields = super().state_fields()
        fields["process"].update(self.process_fields())
        return fields

    def process_fields(self):
        return {
            "process_prototype": True,
            "solid_mmol": self.process.solid,
            "remaining_hydroxide_mmol": self.process.hydroxide,
            "bicarbonate_calcium_mmol": self.process.bicarbonate,
            "pending_carbon_mmol": self.process.pending,
            "excess_carbon_mmol": self.process.excess,
            "absorbed_carbon_mmol": self.process.absorbed,
            "cloudiness": self.process.cloudiness,
            "outlet_flow_ml_min": self.process.outlet_flow_ml_s * 60,
        }

    def update(self, state, dt):
        last = self._last_visual
        super().update(state, dt)
        self.process.step(self.flow, dt)
        self.bubble_credit += self.process.outlet_flow_ml_s * 10 * dt
        if self._last_visual == last:
            return ()
        now = state["sim_time_s"]
        top = self.config.liquid_top_m
        rise = 0.12 + (top - 0.0095) / 0.055
        self.gas_births = [(t, i) for t, i in self.gas_births if now - t < rise + 0.45]
        while self.bubble_credit >= 1:
            self.gas_births.append((now, self.bubble_serial))
            self.bubble_serial += 1
            self.bubble_credit -= 1
        self.gas_births = self.gas_births[-18:]
        cloud = max(0, min(1, self.process.cloudiness))
        commands = [
            VisualCommand(
                "beaker", "liquid", color=(0.92, 0.94, 0.95), opacity=0.012 + 0.94 * cloud
            )
        ]
        for i in range(18):
            part = f"bubble_{i}"
            if i < len(self.gas_births):
                t, serial = self.gas_births[i]
                age = now - t
                if 0 <= age < rise + 0.18:
                    self._hidden_beaker_parts.discard(part)
                    after = age - rise
                    x, y, z = bubble_position(age, serial, top)
                    flatten = max(0.2, 1 - max(0, after) / 0.18)
                    commands.append(
                        VisualCommand(
                            "beaker",
                            part,
                            translation=(x, y, z),
                            scale=(1, 1, flatten),
                            opacity=1.0,
                        )
                    )
                    continue
            if part not in self._hidden_beaker_parts:
                self._hidden_beaker_parts.add(part)
                commands.append(VisualCommand("beaker", part, opacity=0.0))
        bursting = [(t, serial) for t, serial in self.gas_births if 0 <= now - t - rise < 0.45][-4:]
        for i in range(4):
            part = f"ripple_{i}"
            if i < len(bursting):
                t, serial = bursting[i]
                age = now - t - rise
                if 0 <= age < 0.45:
                    self._hidden_beaker_parts.discard(part)
                    x, y, _ = bubble_position(rise, serial, top)
                    scale = 0.4 + 4.0 * min(0.45, age)
                    commands.append(
                        VisualCommand(
                            "beaker",
                            part,
                            translation=(x, y, top + 0.00035 + i * 0.00004),
                            scale=(scale, scale, 1),
                            opacity=0.45 * (1 - age / 0.45),
                        )
                    )
                    continue
            if part not in self._hidden_beaker_parts:
                self._hidden_beaker_parts.add(part)
                commands.append(VisualCommand("beaker", part, opacity=0.0))
        # The rotameter is upstream of the valve. Residual downstream bubbles
        # may continue after its float has reached zero.
        commands.append(
            VisualCommand(
                "flowmeter",
                "float",
                translation=(
                    0,
                    0,
                    0.080 + 0.170 * self.flow * self.process.p.full_flow_ml_min / 100,
                ),
            )
        )
        return tuple(commands)

    def evaluate(self, state):
        result = super().evaluate(state)
        metrics = {
            **result.metrics,
            "process_prototype": 1.0,
            "solid_mmol": self.process.solid,
            "outlet_flow_ml_min": self.process.outlet_flow_ml_s * 60,
            "pending_carbon_mmol": self.process.pending,
            **{f"balance_error_{key}": value for key, value in self.process.balances().items()},
        }
        if result.status == TaskStatus.SUCCESS and (
            self.process.outlet_flow_ml_s > 0.005 or self.process.pending > 0.001
        ):
            return TaskResult(TaskStatus.RUNNING, "Observing finite gas and reaction tail", metrics)
        return TaskResult(result.status, "Flow-coupled process preview; " + result.reason, metrics)


# A latched terminal hold makes later substep work both impossible and unnecessary.
_HOLD_SKIP = object()


# Closed-start carbonation task with a retained-product endpoint.


class LimewaterEndpointTask(LimewaterProcessTrialTask):
    instruction = "Start with the gas valve closed and clear limewater. Open the valve and produce a distinctly milky calcium carbonate suspension: the black-and-white stripes behind the liquid should become visibly faded and blurred, rather than stopping at the first faint cloudiness. Begin closing before excess CO2 removes the precipitate, allowing for the time needed to turn the valve and the gas remaining in the line. Finish with the milky suspension retained, gas stopped, and gripper released and withdrawn. Observe the stopped sample for at least four seconds, within 90 seconds overall."
    config_fields = LimewaterProcessTrialTask.config_fields | {
        "target_solid_mmol",
        "target_finish_solid_mmol",
        "episode_timeout_s",
        "closed_flow_ml_s",
        "pending_carbon_limit_mmol",
        "solid_rate_limit_mmol_s",
        "closure_duration_s",
        "optical_reference_mmol",
        "optical_gain",
        "optical_gamma",
    }

    def _reset_fields(self):
        super()._reset_fields()
        self.angle = -math.pi / 2
        self.flow = 0.0
        self.quality_since = None
        self.solid_rate = 0.0
        self.predicted_finish_solid = 0.0
        self.goal_conditions = {}
        self.opened_seen = False
        self.gas_and_solid_seen = False
        self._latched_success = None
        self._provisional_hold_at = None

    def reset(self, context, rng):
        super().reset(context, rng)
        valve = context.get("valve")
        valve_spec = context.entity_specs["valve"]
        # Initialization only. All subsequent turns are actual contact-driven motion.
        context.set_initial_pose(
            "valve",
            valve_spec.position,
            valve_spec.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0)),
        )
        self.angle = valve.get_state()["angle_rad"]
        self.flow = 0.0
        beaker = context.get("beaker")
        from ruabench.env.scene.scene_types import VisualCommand

        hidden_parts = [*(f"bubble_{i}" for i in range(18)), *(f"ripple_{i}" for i in range(4))]
        for name in hidden_parts:
            beaker.apply_visual(VisualCommand("beaker", name, opacity=0.0))
        self._hidden_beaker_parts.update(hidden_parts)
        beaker.apply_visual(
            VisualCommand("beaker", "liquid", color=(0.92, 0.94, 0.95), opacity=0.012)
        )
        context.get("flowmeter").apply_visual(
            VisualCommand("flowmeter", "float", translation=(0, 0, 0.080))
        )

    def state_fields(self):
        fields = super().state_fields()
        fields["process"].update(
            {
                "calibration_only": False,
                "goal_solid_mmol": self.config.target_solid_mmol,
                "quality_conditions": self.goal_conditions,
                "quality_since_s": self.quality_since,
                "solid_rate_mmol_s": self.solid_rate,
            }
        )
        return fields

    def update(self, state, dt):
        before = self.process.solid
        commands = super().update(state, dt)
        self.solid_rate = abs(self.process.solid - before) / dt
        self.opened_seen |= self.flow > 0.05
        self.gas_and_solid_seen |= (
            self.opened_seen and self.process.outlet_ml > 0 and self.process.solid > 0
        )
        fraction = max(0.0, min(1.0, self.process.solid / self.config.optical_reference_mmol))
        opacity = 0.012 + self.config.optical_gain * fraction**self.config.optical_gamma
        return tuple(
            replace(c, opacity=opacity) if c.entity_id == "beaker" and c.part_id == "liquid" else c
            for c in commands
        )

    @staticmethod
    def _valve_conditions(valve, finger_mid):
        forces = valve.get("contact_force_n") or {}
        released = all(
            math.isfinite(forces.get(k, 0)) and forces.get(k, 0) < 0.1
            for k in ("left_finger_n", "right_finger_n")
        )
        distance = math.dist(finger_mid, valve["position"])
        return valve["angle_rad"] <= -math.pi / 2 + 0.025, released and distance >= 0.12, distance

    def _substep_process_conditions(self):
        p = self.process.p
        remaining_carbon = self.process.pending + (
            p.line_response_s
            * self.process.outlet_flow_ml_s
            * p.absorbed_fraction
            / p.molar_volume_ml_per_mmol
        )
        retained_bound = max(0.0, self.process.solid - remaining_carbon)
        return {
            "product_enough": retained_bound >= self.config.target_solid_mmol,
            "gas_stopped": self.process.outlet_flow_ml_s <= self.config.closed_flow_ml_s,
            "reaction_tail_small": self.process.pending <= self.config.pending_carbon_limit_mmol,
            "solid_stable": self.solid_rate <= self.config.solid_rate_limit_mmol_s,
        }

    def begin_score_window(self, length):
        """Batch the 5 ms valve reads and reduce the hold once per 20 Hz tick."""
        if getattr(self, "_latched_success", None) is not None:
            return None
        from ruabench.task.shared.scoring.score_window import ScoreWindow

        return ScoreWindow(self, length, self._read_hold_observation, self._hold_window)

    def _read_hold_observation(self, scene, dt, sim_time_s):
        """Capture the owned valve/release observation needed by one substep."""
        if getattr(self, "_latched_success", None) is not None:
            return _HOLD_SKIP
        # Process-side conditions only change at control ticks, so the hold uses
        # the same valve/release observations as evaluate().
        if not all(self._substep_process_conditions().values()):
            return None
        state = dict(scene.read_substep_state(("valve",), dt, sim_time_s), sim_time_s=sim_time_s)
        valve = state["entities"]["valve"]
        if "angle_rad" not in valve:
            valve["angle_rad"] = scene.get("valve").read_substep_hinge(dt)[0]
        finger_mid = state.get("robot", {}).get("finger_mid_position")
        if finger_mid is None:
            read_mid = getattr(scene, "read_substep_finger_mid_position", None)
            world_mid = read_mid() if read_mid is not None else None
            if world_mid is None:
                return None
            finger_mid = tuple(a - b for a, b in zip(world_mid, scene.loader.offset, strict=True))
        state.setdefault("robot", {})["finger_mid_position"] = finger_mid
        return sim_time_s, state

    def _apply_hold_observation(self, observation):
        if observation is None:
            self.quality_since = None
            return
        now, state = observation
        valve = state["entities"]["valve"]
        closed, clear, _ = self._valve_conditions(valve, state["robot"]["finger_mid_position"])
        # A hold first seen inside this interval needs continuous evidence to
        # carry its start time into the next full observation.
        new_hold = getattr(self, "quality_since", None) is None
        self.quality_since, held = continuous_hold(
            self.quality_since, now, closed and clear, self.config.required_dwell_s
        )

        if self.quality_since is None:
            self._provisional_hold_at = None
        elif new_hold or getattr(self, "_provisional_hold_at", None) is not None:
            self._provisional_hold_at = state["sim_time_s"]
        if held:
            result = self.evaluate(state)
            if result.status == TaskStatus.SUCCESS:
                self._latched_success = result

    @staticmethod
    def _possibly_ready(observations):
        """Conservative vector precheck; a True row still uses exact per-frame logic."""
        angles, left, right, gap = [], [], [], []
        for _, state in observations:
            valve = state["entities"]["valve"]
            forces = valve.get("contact_force_n") or {}
            angles.append(float(valve["angle_rad"]))
            left.append(float(forces.get("left_finger_n", 0)))
            right.append(float(forces.get("right_finger_n", 0)))
            gap.append(math.dist(state["robot"]["finger_mid_position"], valve["position"]))
        angles, left, right, gap = map(np.asarray, (angles, left, right, gap))
        return (
            np.isfinite(angles)
            & np.isfinite(left)
            & np.isfinite(right)
            & (left < 0.1 + 1e-12)
            & (right < 0.1 + 1e-12)
            & (angles <= -math.pi / 2 + 0.025 + 1e-12)
            & (gap >= 0.12 - 1e-9)
        )

    def _hold_window(self, frames, dt):
        """Replay the interrupted valve hold in one ordered 20 Hz reduction."""
        if _HOLD_SKIP in frames:
            return
        states = [state for state in frames if state is not None]
        if len(states) != len(frames) or not states:
            # Missing observations reset the hold; replay each frame in order.
            for state in frames:
                self._apply_hold_observation(state)
                if getattr(self, "_latched_success", None) is not None:
                    return
            return
        if self._possibly_ready(states).any():
            for state in states:
                self._apply_hold_observation(state)
                if getattr(self, "_latched_success", None) is not None:
                    return
            return
        # No substep can hold, so a single exact reset reproduces every frame.
        self._apply_hold_observation(states[0])

    def step_substep_events(self, scene, dt, sim_time_s):
        state = self._read_hold_observation(scene, dt, sim_time_s)
        if state is not _HOLD_SKIP:
            self._apply_hold_observation(state)

    def evaluate(self, state):
        latched = getattr(self, "_latched_success", None)
        if latched is not None:
            return latched
        last = getattr(self, "_provisional_hold_at", None)
        if last is not None and state["sim_time_s"] > last + 1e-9:
            self.quality_since = None
        self._provisional_hold_at = None
        now = state["sim_time_s"]
        valve = state["entities"]["valve"]
        forces = valve.get("contact_force_n") or {}
        closed, clear, valve_distance = self._valve_conditions(
            valve, state["robot"]["finger_mid_position"]
        )
        # Even after apparent shutoff, finite line inventory and dissolved CO2
        # can consume more solid. Score the conservative retained endpoint.
        p = self.process.p
        remaining_carbon = self.process.pending + (
            p.line_response_s
            * self.process.outlet_flow_ml_s
            * p.absorbed_fraction
            / p.molar_volume_ml_per_mmol
        )
        retained_bound = max(0.0, self.process.solid - remaining_carbon)
        self.goal_conditions = {
            "product_enough": retained_bound >= self.config.target_solid_mmol,
            "valve_closed": closed,
            "gas_stopped": self.process.outlet_flow_ml_s <= self.config.closed_flow_ml_s,
            "reaction_tail_small": self.process.pending <= self.config.pending_carbon_limit_mmol,
            "solid_stable": self.solid_rate <= self.config.solid_rate_limit_mmol_s,
            "released_and_withdrawn": clear,
        }
        self.quality_since, held = continuous_hold(
            self.quality_since,
            now,
            all(self.goal_conditions.values()),
            self.config.required_dwell_s,
        )
        metrics = {
            "solid_mmol": self.process.solid,
            "retained_solid_lower_bound_mmol": retained_bound,
            "target_solid_mmol": self.config.target_solid_mmol,
            "solid_fraction": self.process.cloudiness,
            "outlet_flow_ml_min": self.process.outlet_flow_ml_s * 60,
            "pending_carbon_mmol": self.process.pending,
            "stable_hold_s": 0.0 if self.quality_since is None else now - self.quality_since,
            "actual_valve_angle_rad": valve["angle_rad"],
            "opened_seen": self.opened_seen,
            "gas_and_solid_seen": self.gas_and_solid_seen,
            "solid_rate_mmol_s": self.solid_rate,
            "valve_finger_distance_m": valve_distance,
            "valve_left_finger_n": forces.get("left_finger_n", 0),
            "valve_right_finger_n": forces.get("right_finger_n", 0),
            **{f"balance_error_{k}": v for k, v in self.process.balances().items()},
        }
        if held and now <= self.config.episode_timeout_s:
            status = TaskStatus.SUCCESS
            reason = "Retained calcium carbonate sample with gas stopped and stable post-close observation"
        elif now >= self.config.episode_timeout_s:
            missing = ", ".join(k for k, v in self.goal_conditions.items() if not v)
            status = TaskStatus.FAILURE
            reason = "Endpoint not achieved before deadline: " + (
                missing or "stable hold incomplete"
            )
        else:
            status = TaskStatus.RUNNING
            reason = "Open, observe, close and retain the precipitate"
        checks = self.goal_conditions
        subtasks = {
            "gas_and_solid": self.gas_and_solid_seen,
            "retained_solid": checks["product_enough"],
            "closed_and_settled": self.opened_seen
            and checks["valve_closed"]
            and checks["gas_stopped"]
            and checks["reaction_tail_small"]
            and checks["solid_stable"],
            "withdrawn": self.opened_seen and checks["released_and_withdrawn"],
        }
        score, breakdown = self.calculate_score(subtasks, status)
        return TaskResult(status, reason, metrics | breakdown, score)

    subtask_weights = {
        "gas_and_solid": 15,
        "retained_solid": 35,
        "closed_and_settled": 25,
        "withdrawn": 15,
        "native": 10,
    }

    def calculate_score(self, subtasks, status):
        checks = {**subtasks, "native": status == TaskStatus.SUCCESS}
        return weighted_score(status, self.subtask_weights, checks)


# Carbonation endpoint with an unobstructed sample view.


class Task(LimewaterEndpointTask):
    run_to_task_terminal = True
    config_fields = LimewaterEndpointTask.config_fields | {"core_randomization"}
    rig_entities = frozenset({"cylinder", "flowmeter", "stand", "tubing", "valve", "beaker"})

    instruction = instruction_template("L-CARBONATE-01")

    def validate_config(self):
        super().validate_config()
        settings = self.config.get("core_randomization")
        if settings is None:
            return
        fields = {"translation_x_m", "translation_y_m", "yaw_rad", "full_flow_ml_min"}
        if set(settings) != fields:
            raise ValueError("core_randomization requires XY translation, yaw and full-flow ranges")
        for name, bounds in settings.items():
            if (
                len(bounds) != 2
                or any(
                    (
                        not isinstance(v, (int, float, np.integer, np.floating))
                        or isinstance(v, (bool, np.bool_))
                    )
                    or not math.isfinite(v)
                    for v in bounds
                )
                or bounds[0] > bounds[1]
            ):
                raise ValueError(f"core_randomization.{name} requires finite [min, max]")
        if settings.full_flow_ml_min[0] <= 0:
            raise ValueError("core_randomization full flow must be positive")

    def sample_episode(self, seed):
        self.begin_episode(seed)
        self.rig_translation = (0.0, 0.0)
        self.rig_yaw = 0.0
        self.episode_full_flow = None
        self.sampled = {"seed": seed}
        settings = self.config.get("core_randomization")
        if settings is None:
            return
        translation_region = Region2D(*settings.translation_x_m, *settings.translation_y_m)
        self.rig_translation = translation_region.sample_xy(self.rng)
        self.rig_yaw = self.rng.uniform(*settings.yaw_rad)
        self.episode_full_flow = self.rng.uniform(*settings.full_flow_ml_min)
        self.sampled["core_randomization"] = {
            "schema": "limewater_connected_rig.v1",
            "translation_xy_m": list(self.rig_translation),
            "yaw_rad": self.rig_yaw,
            "process_parameters": {
                **dict(self.config.process_parameters),
                "full_flow_ml_min": self.episode_full_flow,
            },
        }
        self._reset_fields()

    def _reset_fields(self):
        super()._reset_fields()
        if getattr(self, "episode_full_flow", None) is not None:
            self.process = Carbonation(
                replace(self.process.p, full_flow_ml_min=self.episode_full_flow)
            )

    def _rig_point(self, point):
        angle = getattr(self, "rig_yaw", 0.0)
        dx, dy = getattr(self, "rig_translation", (0.0, 0.0))
        c, s = math.cos(angle), math.sin(angle)
        return (c * point[0] - s * point[1] + dx, s * point[0] + c * point[1] + dy, *point[2:])

    def build_scene(self, builder):
        # The baked tubing follows the same world transform as every connected
        # component. Independent position jitter would disconnect its endpoints.
        from ruabench.task.shared.quat_math import multiply

        yaw = getattr(self, "rig_yaw", 0.0)
        rotation = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
        positions = {}
        for entity in configured_entities(self.task_id, self.config.entities):
            if entity.entity_id in self.rig_entities:
                parameters = dict(entity.parameters)
                parameters["initial_orientation_wxyz"] = multiply(
                    rotation, parameters.get("initial_orientation_wxyz", (1, 0, 0, 0))
                )
                entity = replace(
                    entity, position=self._rig_point(entity.position), parameters=parameters
                )
                positions[entity.entity_id] = list(entity.position)
            builder.add(entity)
        if "core_randomization" in getattr(self, "sampled", {}):
            self.sampled["core_randomization"]["core_positions_m"] = positions

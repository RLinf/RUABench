from math import isfinite, pi, sqrt
from struct import pack

from ruabench.core.config import as_vec3
from ruabench.core.language import instruction_template
from ruabench.core.types import Pose
from ruabench.task.base import BaseTask
from ruabench.task.base import TaskResult as TaskResult
from ruabench.task.base import TaskStatus as TaskStatus
from ruabench.task.family.reactive_control.separate_layers.base import (
    RECIPE_CONDITIONS as RECIPE_CONDITIONS,
)
from ruabench.task.family.reactive_control.separate_layers.base import (
    REFINEMENT_DESIGNS as REFINEMENT_DESIGNS,
)
from ruabench.task.family.reactive_control.separate_layers.base import (
    ExtractionModel as ExtractionModel,
)
from ruabench.task.family.reactive_control.separate_layers.base import (
    ExtractionTask as ExtractionTask,
)
from ruabench.task.family.reactive_control.separate_layers.base import (
    is_refinement_valve as is_refinement_valve,
)
from ruabench.task.family.reactive_control.separate_layers.base import (
    measured_outlet,
    measured_rotation,
)
from ruabench.task.family.reactive_control.separate_layers.base import (
    profile_level as profile_level,
)
from ruabench.task.family.reactive_control.separate_layers.base import (
    receiver_internal_height as receiver_internal_height,
)
from ruabench.task.family.reactive_control.separate_layers.base import (
    refinement_instruction as refinement_instruction,
)
from ruabench.task.family.reactive_control.separate_layers.base import (
    work_liquid_visual_command as work_liquid_visual_command,
)
from ruabench.task.family.reactive_control.titrate_solution.task import (
    WINDOW_RESET,
    WINDOW_SKIP,
    copy_model_checkpoint,
    restore_model_checkpoint,
)
from ruabench.task.shared.liquids import (
    cylindrical_retained_capacity_ml as cylindrical_retained_capacity_ml,
)
from ruabench.task.shared.liquids import ray_enters_cup, ray_enters_cylinder
from ruabench.task.shared.liquids import retained_capacity_ml as retained_capacity_ml
from ruabench.task.shared.process import ProcessTask as ProcessTask
from ruabench.task.shared.scoring import WeightedSubtaskScore
from ruabench.task.shared.scoring.score_window import ScoreWindow

__all__ = [
    "ExtractionModel",
    "ExtractionTask",
    "RECIPE_CONDITIONS",
    "REFINEMENT_DESIGNS",
    "Task",
    "is_refinement_valve",
    "profile_level",
    "receiver_internal_height",
    "refinement_instruction",
]

_measured_rotation = measured_rotation
_measured_outlet = measured_outlet


class Task(WeightedSubtaskScore, ExtractionTask):
    task_id = "L-EXTRACT-01"
    instruction = instruction_template("L-EXTRACT-01")
    # Publish process fields only after evaluation settles spills from the measured pose.
    evaluate_before_state_fields = True
    _receiver_separator_pose = None

    def sample_episode(self, seed):
        super().sample_episode(seed)
        self._receiver_geometry_previous = None
        self._receiver_separator_pose = None
        if self._extraction_config is not None:
            self._receiver_separator_pose = self._authored_separator_pose(
                self._extraction_config.separator_id
            )

    def reset(self, context, rng):
        self._substep_lost = None
        self._substep_terminal = None
        super().reset(context, rng)
        self._receiver_geometry_previous = None
        # Pickup jitter belongs to the source sample, not the receiving assembly.
        receiver = context.entity_specs[self.config.receiver_id]
        context.set_initial_pose(
            self.config.receiver_id,
            receiver.position,
            tuple(receiver.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0))),
        )

    def receiver_geometry(self, state):
        """Measured opening and retention; a ray's object label alone is insufficient."""
        invalid = dict(accepts=False, stable=False, capacity_ml=0.0, outlet=None)
        fixed_ids = getattr(self, "_fixed_receiver_ids", None)
        receiver_id, separator_id = fixed_ids or (self.config.receiver_id, self.config.separator_id)
        cup = state["entities"].get(receiver_id, {})
        separator = state["entities"].get(separator_id, {})
        poses = []
        cacheable = fixed_ids is not None
        for obj in (cup, separator):
            if not all(key in obj for key in ("position", "orientation_wxyz")):
                return invalid
            values = (*obj["position"], *obj["orientation_wxyz"])
            if not all(isfinite(v) for v in values):
                return invalid
            if abs(sum(v * v for v in obj["orientation_wxyz"]) - 1) > 1e-3:
                return invalid
            if cacheable:
                cacheable = len(obj["position"]) == 3 and len(obj["orientation_wxyz"]) == 4
                poses.extend(values)
        key = None
        if cacheable and all(v.__class__ is float for v in poses):
            # Preserve every position/quaternion bit, including signed zero.
            key = pack("14d", *poses)
        previous = self._receiver_geometry_previous if key is not None else None
        if previous is not None and previous[0] == key:
            accepts, capacity, outlet = previous[1]
        else:
            accepts, capacity, outlet = self._receiver_aperture(
                cup, separator, receiver_id, separator_id
            )
            if key is not None:
                self._receiver_geometry_previous = key, (accepts, capacity, outlet)
        stable = not cup.get("grasped", True) and all(
            key in cup
            and len(cup[key]) == 3
            and all(isfinite(v) and abs(v) < limit for v in cup[key])
            for key, limit in (("velocity", 0.03), ("angular_velocity", 0.1))
        )
        return dict(accepts=bool(accepts), stable=bool(stable), capacity_ml=capacity, outlet=outlet)

    def _authored_separator_pose(self, separator_id):
        from ruabench.task.shared.sampling import entity_pose

        definition = next(e for e in self.definitions if e.entity_id == separator_id)
        return entity_pose(definition)

    def _receiver_aperture(self, cup, separator, receiver_id, separator_id):
        rotation = measured_rotation(Pose(tuple(cup["position"]), tuple(cup["orientation_wxyz"])))
        outlet = measured_outlet(
            self._receiver_separator_pose or self._authored_separator_pose(separator_id),
            as_vec3(tuple(self.outlet_world()), "outlet_world"),
            Pose(tuple(separator["position"]), tuple(separator["orientation_wxyz"])),
        )
        vessel = self.vessel_geometry(receiver_id)
        if "rim_m" in vessel:
            rim = vessel["rim_m"]
        else:
            params = getattr(self, "_receiver_parameters", None)
            if params is None:
                params = next(
                    e["parameters"] for e in self.config.entities if e["entity_id"] == receiver_id
                )
                self._receiver_parameters = params
            rim = 2 * params["half_size"][2]
        if vessel.get("shape") == "box":
            half = (*vessel["inner_half_xy_m"], (rim - vessel["floor_m"]) / 2)
            accepts = ray_enters_cup(
                outlet, cup["position"], rotation, half=half, bottom=vessel["floor_m"]
            )
            capacity = retained_capacity_ml(rotation, half=half)
        else:
            radius = vessel["access_radius_m"]
            accepts = ray_enters_cylinder(outlet, cup["position"], rotation, radius=radius, rim=rim)
            capacity = cylindrical_retained_capacity_ml(
                rotation,
                radius=sqrt(vessel["section_area_m2"] / pi),
                height=rim - vessel["floor_m"],
            )
        return accepts, capacity, outlet

    def sample(self, state, *, detect_presses=False):
        return self._sample_with_receiver(state, detect_presses=detect_presses)

    def _sample_with_receiver(self, state, *, detect_presses=False, geometry=None):
        sample = super().sample(state, detect_presses=detect_presses)
        if geometry is None:
            geometry = self.receiver_geometry(state)
        sample["valve_hits_receiver"] = sample["valve_hits_receiver"] and geometry["accepts"]
        if geometry["outlet"] is not None:
            sample["outlet"] = list(geometry["outlet"])
        return sample

    def _spill_receiver(self, state, *, geometry=None):
        # Collected target and impurity are contents, not irreversible achievements.
        # Spill the excess of a well-mixed receiver and preserve liquid mass.
        if geometry is None:
            geometry = self.receiver_geometry(state)
        m = self.model
        before = m.volumes["receiver"]
        spilled = m.move("receiver", "waste", max(0.0, before - geometry["capacity_ml"]))
        if before > 0 and spilled > 0:
            fraction = max(0.0, 1 - spilled / before)
            m.target *= fraction
            m.impurity *= fraction
        return geometry

    def update(self, state, dt):
        substeps = getattr(self, "_ruabench_decimated_substeps", 1)
        geometry = self._spill_receiver(state)
        if (
            self.__class__ is Task
            and self._extraction_config is not None
            and self.model.__class__ is ExtractionModel
            and getattr(self.sample, "__func__", None) is Task.sample
        ):
            # The measured bodies do not move during the fluid advance.
            sample = self._sample_with_receiver(state, detect_presses=True, geometry=geometry)
            if substeps > 1:
                step_dt = dt / substeps
                self._substep_base_sample = sample
                commands = self._advance_extraction(state, step_dt, sample)
                self._substep_extract_pending = substeps - 1
                self._substep_extract_skip_first = True
            else:
                self._substep_extract_pending = 0
                self._substep_extract_skip_first = False
                commands = self._advance_extraction(state, dt, sample)
        else:
            self._substep_extract_pending = 0
            self._substep_extract_skip_first = False
            commands = super().update(state, dt)
            geometry = None
        before = self.model.volumes["receiver"]
        if geometry is None:
            self._spill_receiver(state)
        else:
            self._spill_receiver(state, geometry=geometry)
        if commands and self.model.volumes["receiver"] < before:
            return self.visual_commands()
        return commands

    def step_substep_events(self, scene, dt, sim_time_s):
        from ruabench.task.shared.substep_guards import check_substep_min_z

        if self._substep_lost is None:
            config = self._extraction_config or self.config
            self._substep_lost = check_substep_min_z(
                scene, (config.work_ids[0], config.receiver_id), 0.6, dt
            )

        if self._substep_lost or getattr(self, "_substep_terminal", None) is not None:
            return
        read_state = getattr(scene, "read_substep_state", None)
        if read_state is None or config.variant == 3:
            return
        # Only collect the outlet and receiver evidence near a possible dwell.
        # The liquid process itself still advances in step_substep_forces.
        if self.model.target <= 0.72 or self.model.impurity >= 2 or self.model.volumes["work"] >= 1:
            self.since = None
            return
        valve = scene.get(config.valve_id)
        field = "angle_rad" if hasattr(valve, "read_substep_hinge") else "displacement_m"
        state = read_state(
            (config.work_ids[0], config.receiver_id, config.separator_id, config.valve_id),
            dt,
            sim_time_s,
            joints=((config.valve_id, field),),
        )
        geometry = self._spill_receiver(state)
        ready = (
            geometry["accepts"]
            and geometry["stable"]
            and self.model.ready(self._completion_sample(state))
        )
        if not ready:
            self.since = None
        elif self.since is None:
            self.since = sim_time_s
        elif sim_time_s - self.since >= config.required_dwell_s - 1e-8:
            result = BaseTask.evaluate(self, state)
            if result.status != TaskStatus.RUNNING:
                self._substep_terminal = result

    def begin_score_window(self, length):
        config = self._extraction_config or self.config
        if (
            getattr(self, "_substep_terminal", None) is not None
            or getattr(self, "_substep_lost", None) is not None
            or config.variant == 3
        ):
            return None
        return ScoreWindow(self, length, self._read_extract_window, self._extract_window)

    def _read_extract_window(self, scene, dt, sim_time_s):
        from ruabench.task.shared.substep_guards import check_substep_min_z

        config = self._extraction_config or self.config
        if getattr(self, "_substep_lost", None) is None:
            self._substep_lost = check_substep_min_z(
                scene, (config.work_ids[0], config.receiver_id), 0.6, dt
            )
        lost = getattr(self, "_substep_lost", None)
        if lost or getattr(self, "_substep_terminal", None) is not None:
            return (WINDOW_SKIP, lost)
        read_state = getattr(scene, "read_substep_state", None)
        if read_state is None:
            return (WINDOW_SKIP, lost)
        if self.model.target <= 0.72 or self.model.impurity >= 2 or self.model.volumes["work"] >= 1:
            return (WINDOW_RESET, lost)
        valve = scene.get(config.valve_id)
        field = "angle_rad" if hasattr(valve, "read_substep_hinge") else "displacement_m"
        state = read_state(
            (config.work_ids[0], config.receiver_id, config.separator_id, config.valve_id),
            dt,
            sim_time_s,
            joints=((config.valve_id, field),),
        )
        geometry = self._spill_receiver(state)
        ready = (
            geometry["accepts"]
            and geometry["stable"]
            and self.model.ready(self._completion_sample(state))
        )
        return (
            dict(state, sim_time_s=sim_time_s),
            lost,
            ready,
            config.required_dwell_s,
            copy_model_checkpoint(self.model, skip=("config", "last_sample")),
        )

    def _extract_window(self, frames, dt):
        final = copy_model_checkpoint(self.model, skip=("config", "last_sample"))
        final_lost = getattr(self, "_substep_lost", None)
        try:
            for frame in frames:
                self._substep_lost = frame[1]
                if frame[0] is WINDOW_SKIP:
                    continue
                if getattr(self, "_substep_terminal", None) is not None:
                    break
                if frame[0] is WINDOW_RESET:
                    self.since = None
                    continue
                state, _, ready, required, checkpoint = frame
                if not ready:
                    self.since = None
                elif self.since is None:
                    self.since = state["sim_time_s"]
                elif state["sim_time_s"] - self.since >= required - 1e-8:
                    restore_model_checkpoint(self.model, checkpoint)
                    result = BaseTask.evaluate(self, state)
                    if result.status != TaskStatus.RUNNING:
                        self._substep_terminal = result
                        break
        finally:
            restore_model_checkpoint(self.model, final)
            self._substep_lost = final_lost

    def step_substep_forces(self, scene, dt):
        """Advance extraction pouring, drainage, and receiver spill causally at 200Hz."""
        if getattr(self, "_substep_extract_skip_first", False):
            self._substep_extract_skip_first = False
            return
        pending = getattr(self, "_substep_extract_pending", 0)
        if pending <= 0:
            return
        self._substep_extract_pending = pending - 1
        c = self._extraction_config or self.config
        ox, oy, oz = getattr(scene.loader, "offset", (0.0, 0.0, 0.0))
        _, rpos, rquat, _, _ = self._read_substep_entity_local(scene, c.receiver_id, dt, ox, oy, oz)
        _, spos, squat, _, _ = self._read_substep_entity_local(
            scene, c.separator_id, dt, ox, oy, oz
        )
        accepts, capacity, outlet = self._receiver_aperture(
            {"position": rpos, "orientation_wxyz": rquat},
            {"position": spos, "orientation_wxyz": squat},
            c.receiver_id,
            c.separator_id,
        )
        geom = {"accepts": bool(accepts), "capacity_ml": capacity, "outlet": outlet}
        self._spill_receiver(None, geometry=geom)
        sample = self._build_substep_extraction_sample(scene, dt, receiver_geom=geom)
        self.model.advance(dt, sample)
        self._spill_receiver(None, geometry=geom)

    subtask_weights = {"E1": 20, "E2": 50, "E3": 20, "E4": 10}

    def evaluate(self, state):
        if getattr(self, "_substep_terminal", None) is not None:
            return self._substep_terminal
        return BaseTask.evaluate(self, state)

    def check_subtasks(self, state):
        config = self._extraction_config or self.config
        dropped = getattr(self, "_substep_lost", None)
        source_lost = (
            dropped == config.work_ids[0]
            or state["entities"][config.work_ids[0]]["position"][2] < 0.6
        )
        geometry = self.receiver_geometry(state) if source_lost else self._spill_receiver(state)
        cup = state["entities"].get(config.receiver_id, {})
        if not source_lost and (
            dropped == config.receiver_id or cup.get("position", (0, 0, 0))[2] < 0.6
        ):
            self.model.failure = "extraction_receiver_lost"
        sample = self._completion_sample(state)
        m = self.model
        checks = {
            "E1": m.volumes["work"] < 1 and m.received >= 79 and m.pour_spilled_ml <= 1,
            "E2": m.target > 0.72 and m.impurity < 2,
            "E3": geometry["accepts"]
            and geometry["stable"]
            and m.volumes["work"] < 1
            and sample["valve"] < 0.002,
            "E4": False,
        }
        failure = "object_lost" if source_lost else m.failure
        ready = (
            geometry["accepts"]
            and geometry["stable"]
            and m.ready(sample)
            and (config.variant != 3 or sample["cleared"])
        )
        if not source_lost:
            if not ready:
                self.since = None
            elif not failure and self.since is None:
                self.since = state["sim_time_s"]
            checks["E4"] = (
                not failure
                and ready
                and self.since is not None
                and state["sim_time_s"] - self.since >= config.required_dwell_s - 1e-8
            )
        self._score_metrics = {
            "process_time_s": m.time,
            "target_recovered": m.target,
            "impurity_ml": m.impurity,
            "receiver_accepts": geometry["accepts"],
            "receiver_stable": geometry["stable"],
        }
        return checks, failure

    def _subtask_points(self, subtasks):
        points = super()._subtask_points(subtasks)
        # Keep the native strict recovery predicate unchanged. Progress is
        # continuous below its threshold, floored to integer points.
        target = self._score_metrics["target_recovered"]
        impurity = self._score_metrics["impurity_ml"]
        points["E2"] = int(50 * max(0.0, min(target / 0.72, 1.0))) if impurity < 2 else 0
        return points

    def verify(self, state, checked):
        checks, failure = checked
        if failure:
            return TaskStatus.FAILURE, failure
        if checks["E4"]:
            return TaskStatus.SUCCESS, "process_complete"
        return TaskStatus.RUNNING, ""

    @property
    def _language_enabled(self):
        return self.config.get("initial_extracted", 0.0) == 0.95

    def __init__(self, config):
        super().__init__(config)
        self._fixed_receiver_ids = None
        self._receiver_geometry_previous = None
        if getattr(self, "_sample_config", config) is not config:
            self._fixed_receiver_ids = config.receiver_id, config.separator_id
        premixed = config.get("initial_extracted", 0.0) == 0.95
        if premixed:
            self.instruction = self.instructions[0]
            return
        entities = {e["entity_id"]: e for e in config.entities}
        valve = entities.get(config.valve_id, {})
        valve_parameters = valve.get("parameters", {})
        if is_refinement_valve(valve):
            receiver = entities[config.receiver_id]["parameters"]
            fraction = (
                21e-6
                / receiver["liquid_vessel"]["section_area_m2"]
                / receiver_internal_height(self)
            )
            self.instruction = refinement_instruction(fraction, premixed=False)
            return
        if (
            valve.get("asset_id") != "template/hinge"
            or "/separation_stopcock/" not in str(valve_parameters.get("usd_path", ""))
            or "/bar_molded_polymer_white/" not in str(valve_parameters.get("usd_path", ""))
        ):
            return
        receiver = entities[config.receiver_id]["parameters"]
        vessel = receiver["liquid_vessel"]
        internal_height = 2 * receiver["half_size"][2] - vessel["floor_m"]
        fraction = 21e-6 / vessel["section_area_m2"] / internal_height
        self.instruction = (
            "Keep the open cup upright at least 15 cm above the worktop and make "
            "12 slow horizontal loops about 5 cm wide and 4 cm deep. Pour over the "
            "funnel, holding the cup at about 99 degrees for six seconds once tilted. "
            "Return it upright to check for remaining liquid, then place it on its mat. "
            "Wait at least 20 seconds after replacing the cup and check for a clear "
            "purple lower layer and cyan upper layer. Open the quarter-turn valve "
            "and keep hold of the handle. Begin closing when the purple liquid reaches "
            f"about {fraction:.0%} of the receiver's internal height from its inner floor "
            "(nominally 21 mL, roughly a quarter of the cup). Closing takes about "
            "9.5 seconds, during which liquid keeps flowing. Finish with the valve "
            "closed, flow stopped and some purple liquid still in the funnel. "
            "Closing too early loses recovery; closing too late collects the cyan layer."
        )

    def _completion_sample(self, state):
        config = self._extraction_config or self.config
        if config.variant == 3:
            return super()._completion_sample(state)
        valve = state["entities"][config.valve_id]
        return {"valve": self._valve_opening(valve)}

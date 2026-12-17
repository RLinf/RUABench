"""Open the cabinet from the right and retrieve the drink from the left."""

from dataclasses import replace
from math import cos, dist, isfinite, radians, sin, sqrt

from ruabench.core.geom import quat_mul as multiply
from ruabench.core.language import instruction_template
from ruabench.core.state import contact_forces_by_arm, grasping_arm_ids
from ruabench.core.types import Pose
from ruabench.task.base import BaseTask, TaskStatus
from ruabench.task.family.reactive_control.fetch_iced_drink.task import ColdRetrieveTaskBase
from ruabench.task.shared.dwell import duration_reached
from ruabench.task.shared.scoring import CumulativeSubtaskScore

_ARX5_CABINET_HALF_YAW = radians(-7.0) / 2
_ARX5_CABINET_POSE = Pose(
    (0.129, 0.522, 0.855),
    (cos(_ARX5_CABINET_HALF_YAW), 0.0, 0.0, sin(_ARX5_CABINET_HALF_YAW)),
)
_ARX5_HINGE_OFFSET_M = (-0.204, -0.159, 0.200)
_ARX5_DELIVERY_POS = (0.205, -0.050, 0.800)


class ColdRetrieveDualTask(CumulativeSubtaskScore, ColdRetrieveTaskBase):
    task_id = "COLD-RETRIEVE-DUAL-01"
    evaluate = BaseTask.evaluate
    subtask_weights = {"r1": 10, "r2": 25, "r3": 30, "r4": 15, "r5": 10, "native": 10}
    instruction = instruction_template("COLD-RETRIEVE-DUAL-01")
    config_fields = ColdRetrieveTaskBase.config_fields | {
        "door_robot_id",
        "retrieve_robot_id",
        "door_access_angle_rad",
        "cabinet_food_rotation_rad",
        "decoy_reference_cabinet_y_offset_m",
    }

    def _is_arx5_config(self):
        return any(
            e.get("role") == "robot" and e.get("position", (-1.0,))[0] > -0.45
            for e in self.config.entities
        )

    def sample_episode(self, seed):
        self._arx5_layout = self._is_arx5_config()
        if self._arx5_layout and not getattr(self, "_arx5_config_adapted", False):
            from omegaconf import OmegaConf

            # Clone the read-only OmegaConf config for ARX5 while leaving dual_panda untouched.
            raw = OmegaConf.to_container(self.config, resolve=True)
            for entity in raw.get("entities", ()):
                eid = entity.get("entity_id")
                if eid == "cabinet":
                    entity["position"] = list(_ARX5_CABINET_POSE.position_m)
                    entity.setdefault("parameters", {})["initial_orientation_wxyz"] = list(
                        _ARX5_CABINET_POSE.orientation_wxyz
                    )
                elif eid == "cold_door":
                    entity["position"] = list(_ARX5_CABINET_POSE.apply(_ARX5_HINGE_OFFSET_M))
                    entity.setdefault("parameters", {})["initial_orientation_wxyz"] = list(
                        _ARX5_CABINET_POSE.orientation_wxyz
                    )
                elif eid == "delivery":
                    entity["position"] = list(_ARX5_DELIVERY_POS)
            raw["decoy_reference_cabinet_y_offset_m"] = -0.1
            raw["delivery_jitter_m"] = [0.04, 0.04]
            raw["cabinet_jitter_m"] = [0.0, 0.0]
            raw["target_slot_ids"] = [1]
            # Keep the front-center drink inside the overlap of reach and door clearance.
            target_x_ranges = raw.get("target_slot_x_ranges_m")
            if target_x_ranges is not None:
                target_x_ranges[1] = [-0.008, 0.003]
            if (
                isinstance(raw.get("food_slot_depth_ranges_m"), list)
                and len(raw["food_slot_depth_ranges_m"]) >= 2
            ):
                raw["food_slot_depth_ranges_m"][1] = [0.028, 0.042]
            for choice in (raw.get("asset_pool") or {}).get("cabinet", {}).values():
                if isinstance(choice, dict):
                    cp = choice.get("parameters") or {}
                    if (
                        isinstance(cp.get("food_slot_depth_ranges_m"), list)
                        and len(cp["food_slot_depth_ranges_m"]) >= 2
                    ):
                        cp["food_slot_depth_ranges_m"][1] = [0.028, 0.042]
                    if "target_slot_ids" in cp:
                        cp["target_slot_ids"] = [1]
            dl = raw.get("decoy_layout")
            if isinstance(dl, dict):
                dl["x_bounds_m"] = [0.06, 0.34]
                dl["y_bounds_m"] = [-0.85, 0.25]
                dl["central_x_bounds_m"] = [0.06, 0.22]
                dl["central_y_bounds_m"] = [-0.28, 0.04]
            cfg = OmegaConf.create(raw)
            OmegaConf.set_readonly(cfg, True)
            self.config = cfg
            self._arx5_config_adapted = True
        super().sample_episode(seed)
        door_arm = self.config.door_robot_id
        retrieve_arm = self.config.retrieve_robot_id
        roles = {
            self.config.target_id: retrieve_arm,
            **dict.fromkeys(self.config.door_ids, door_arm),
        }
        yaw = -self.config.cabinet_food_rotation_rad
        inverse_turn = (cos(yaw / 2), 0, 0, sin(yaw / 2))
        entities = []
        for entity in self.definitions:
            params = dict(entity.parameters)
            if entity.entity_id in roles:
                params.update(
                    grasp_arm_id=roles[entity.entity_id],
                    grasp_arm_ids=[door_arm, retrieve_arm],
                )
            if entity.entity_id == "thermal_display":
                # Lift the display with the cabinet, retaining the original
                # camera-facing orientation of the temperature readout.
                params["initial_orientation_wxyz"] = multiply(
                    inverse_turn, params["initial_orientation_wxyz"]
                )
            entities.append(replace(entity, parameters=params))
        self.definitions = tuple(entities)

    def validate_config(self):
        super().validate_config()
        roles = {self.config.door_robot_id, self.config.retrieve_robot_id}
        if len(roles) != 2 or roles != {e.entity_id for e in self.definitions if e.role == "robot"}:
            raise ValueError("cold retrieval requires two independently assigned arms")
        angle = self.config.door_access_angle_rad
        if not isfinite(angle) or not self.config.door_closed_angle_rad < angle < 1.92:
            raise ValueError(
                "door access angle must be between the closed threshold and hinge limit"
            )

    def reset_state(self):
        super().reset_state()
        self.opened = False
        self.retrieved = False
        self.reset_scores()
        self.started_closed = False
        self.picked_inside = False
        self.cooperation = dict(
            door_opened_by_door_arm=False,
            bottle_retrieved_by_retrieve_arm=False,
            door_closed_by_door_arm=False,
        )

    def begin_score_window(self, length):
        # The shared 5 ms capture and ordered 20 Hz reduction evaluate this
        # task's overridden delivered/doors_closed/retained predicates.
        return super().begin_score_window(length)

    @staticmethod
    def _held_by(entity, arm):
        return set(grasping_arm_ids(entity)) == {arm}

    def update(self, state, dt):
        lost = self._observe_cabinet_progress(state)
        commands = super().update(state, dt)
        door = state["entities"][self.config.door_ids[0]]
        bottle = state["entities"][self.config.target_id]
        right_holds_door = self._held_by(door, self.config.door_robot_id)
        left_holds_bottle = self._held_by(bottle, self.config.retrieve_robot_id)
        angle = abs(door["angle_rad"])
        inside = self.in_cabinet(state, self.config.target_id)
        self.started_closed |= angle <= self.config.door_closed_angle_rad
        if self.started_closed and right_holds_door and angle >= self.config.door_access_angle_rad:
            self.cooperation["door_opened_by_door_arm"] = True
        if self.cooperation["door_opened_by_door_arm"] and left_holds_bottle:
            self.picked_inside |= inside
            self.cooperation["bottle_retrieved_by_retrieve_arm"] |= (
                self.picked_inside and not inside and not lost
            )
        if self.cooperation["bottle_retrieved_by_retrieve_arm"] and right_holds_door:
            self.cooperation["door_closed_by_door_arm"] |= (
                angle <= self.config.door_closed_angle_rad
            )
        return commands

    def doors_closed(self, state):
        doors = [state["entities"][n] for n in self.config.get("door_ids", ["cold_door"])]
        closed_lim = max(float(self.config.door_closed_angle_rad), 0.12)
        return all(
            abs(door["angle_rad"]) < closed_lim
            if "angle_rad" in door
            else abs(door["displacement_m"]) < 0.025
            for door in doors
        )

    def delivered(self, state):
        obj, pad = state["entities"][self.config.target_id], state["entities"]["delivery"]
        bottle_rotation = obj.get("rotation")
        min_up_dot = cos(radians(20.0))
        offset = [obj["position"][i] - pad["position"][i] for i in range(3)]
        pad_rotation = pad.get("rotation")
        if pad_rotation is not None:
            offset = [sum(pad_rotation[j][i] * offset[j] for j in range(3)) for i in range(3)]
        pad_half = pad.get("half_size", (0.08, 0.08, 0.005))
        inside = all(abs(offset[i]) <= pad_half[i] + 0.025 for i in range(2)) or (
            dist(obj["position"][:2], pad["position"][:2]) < max(pad_half[:2]) + 0.025
        )
        force = obj.get("contact_force_n") or {}
        hand_touch = max(
            force.get("left_finger_n", 0.0), force.get("right_finger_n", 0.0)
        ) >= 0.12 or any(
            max((r or {}).get(k, 0.0) for k in ("left_finger_n", "right_finger_n")) >= 0.12
            for r in contact_forces_by_arm(obj).values()
        )
        z_err = abs(obj["position"][2] - obj.get("extents", obj["half_size"])[2] - pad["floor_z"])
        has_support = obj.get("support_contact_n", {}).get("delivery", 0.0) > 0.02 or z_err < 0.015
        return (
            (bottle_rotation is None or bottle_rotation[2][2] >= min_up_dot)
            and inside
            and z_err < 0.022
            and has_support
            and not obj.get("grasped", False)
            and not grasping_arm_ids(obj)
            and not hand_touch
            and sqrt(sum(v * v for v in obj["velocity"])) < 0.05
        )

    def check_subtasks(self, state):
        peak = max(self.peak_temperatures[n] for n in self.config.retained_ids)
        lost = self._observe_cabinet_progress(state)
        delivered = not lost and self.delivered(state)
        closed = not lost and self.doors_closed(state)
        retained = not lost and self.retained_food_supported(state)
        failure = ""
        if peak > self.config.temperature_limit_c:
            failure = "remaining_food_overheated"
        elif lost:
            failure = "food_lost"
        latched = getattr(self, "_substep_complete", False)
        if latched:
            # The dense 200 Hz trace already succeeded inside this window.
            failure = ""
            self._watch_delivery = True
        else:
            self._watch_delivery = not failure and delivered and closed and retained
            self._track_delivery(state["sim_time_s"], self._watch_delivery)
        complete = latched or (
            not failure
            and self.since is not None
            and duration_reached(state["sim_time_s"] - self.since, self.config.required_dwell_s)
        )
        self._score_metrics = {
            "open_time_s": self.open_time_s,
            "remaining_peak_c": peak,
            **{key: float(value) for key, value in self.cooperation.items()},
        }
        return {
            "r1": self.opened,
            "r2": self.retrieved,
            "r3": delivered,
            "r4": self.retrieved and closed,
            "r5": self.retrieved and retained and peak <= self.config.temperature_limit_c,
            "native": complete,
        }, failure

    def verify(self, state, checked):
        checks, failure = checked
        if failure:
            return TaskStatus.FAILURE, failure
        if checks["native"]:
            return TaskStatus.SUCCESS, "food_retrieved_and_cabinet_closed"
        return TaskStatus.RUNNING, ""

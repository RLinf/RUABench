"""Physical hotplate-to-refrigerator transfer with continuous crystallization."""

from math import isfinite

from rbench.env.scene.scene_types import VisualCommand
from rbench.task.base import ContinuousTask, TaskResult, TaskStatus
from rbench.task.shared.cold_crystallization import ColdCrystallization


class ColdCrystallizeTask(ContinuousTask):
    task_id = "L-COLD-CRYSTALLIZE-01"
    instruction = "Concentrate the blue copper sulfate solution until crystallization begins, retaining mother liquor. Once the sample is near room temperature, place it in the small refrigerator and close the door to cool it further and grow more crystals."
    config_fields = ContinuousTask.config_fields | {
        "process_rate",
        "final_temperature_c",
        "additional_crystal_g",
    }

    def validate_config(self):
        super().validate_config()
        for name in ("process_rate", "final_temperature_c", "additional_crystal_g"):
            if not isfinite(self.config[name]) or self.config[name] <= 0:
                raise ValueError(f"{name} must be finite and positive")

    def reset_state(self):
        self.model = ColdCrystallization(self.config.process_rate)
        self.process = self.model.observe()

    def in_cabinet(self, state):
        obj, cabinet = (state["entities"][n] for n in ("sample", "cabinet"))
        rot = cabinet["rotation"]
        delta = [obj["position"][i] - cabinet["position"][i] for i in range(3)]
        center = [sum(rot[i][j] * delta[i] for i in range(3)) for j in range(3)]
        relative = [
            [sum(rot[k][i] * obj["rotation"][k][j] for k in range(3)) for j in range(3)]
            for i in range(3)
        ]
        extent = [
            sum(abs(relative[i][j]) * obj["half_size"][j] for j in range(3)) for i in range(3)
        ]
        spec = next(e for e in self.definitions if e.entity_id == "cabinet")
        lo, hi = spec.parameters["storage_bounds_m"]
        return all(
            center[i] - extent[i] >= lo[i] - 0.003 and center[i] + extent[i] <= hi[i]
            for i in range(3)
        )

    def door_closed(self, state):
        return abs(state["entities"]["cold_door"]["angle_rad"]) < 0.05

    def settled(self, state, support):
        obj = state["entities"]["sample"]
        contact = obj.get("contact_force_n") or {}
        return (
            not obj.get("grasped", False)
            and obj.get("support_contact_n", {}).get(support, 0) > 0.1
            and max(
                contact.get("robot_n", 0),
                contact.get("left_finger_n", 0),
                contact.get("right_finger_n", 0),
            )
            < 0.1
            and sum(v * v for v in obj["velocity"]) < 0.03**2
            and obj["rotation"][2][2] > 0.98
        )

    def update(self, state, dt):
        obj = state["entities"]["sample"]
        heating = obj.get("support_contact_n", {}).get("hotplate", 0) > 0.1
        self.model.advance(
            dt, heating=heating, inside=self.in_cabinet(state), closed=self.door_closed(state)
        )
        self.process = self.model.observe()
        return self.visual_commands()

    def visual_commands(self):
        m = self.model
        fraction = max(0.002, m.free_water_g / 20)
        commands = [
            VisualCommand(
                "sample",
                "solution",
                scale=(1, 1, fraction),
                translation=(0, 0, -0.041 + 0.026 * fraction),
            )
        ]
        for j in range(24):
            onset = 0.1 + j * 0.4
            growth = max(0, min(1, (m.crystal_g - onset) / (12 - onset)))
            size = max(0.001, growth ** (1 / 3))
            commands.append(
                VisualCommand(
                    "sample",
                    f"crystal{j}",
                    scale=(size, size, size),
                    color=(0.015, 0.20, 0.90),
                    opacity=1 if growth else 0,
                )
            )
        digits = f"{min(999.9, max(0, m.temp)):05.1f}".replace(".", "")
        # Fixed opaque digit quads avoid RTX residue from toggled segment geometry.
        for i, n in enumerate(digits):
            left, right = int(n) / 10, (int(n) + 1) / 10
            commands.append(
                VisualCommand(
                    "sample_display",
                    f"readout_digit{i}",
                    mesh_uvs=((left, 0), (right, 0), (right, 1), (left, 1)),
                )
            )
        return tuple(commands)

    def evaluate(self, state):
        obj = state["entities"]["sample"]
        failure = self.model.failure
        if obj["position"][2] < 0.65:
            failure = "sample_dropped"
        if obj["rotation"][2][2] < 0.7:
            failure = "sample_tipped"
        if state["sim_time_s"] >= self.config.timeout_s:
            failure = failure or "crystallization_timeout"
        if failure:
            return TaskResult(TaskStatus.FAILURE, failure)
        m = self.model
        ready = (
            m.concentrated
            and m.entry_crystal_g is not None
            and m.temp <= self.config.final_temperature_c
            and m.crystal_g - m.entry_crystal_g >= self.config.additional_crystal_g
            and m.free_water_g >= 1
            and self.in_cabinet(state)
            and self.door_closed(state)
            and self.settled(state, "cabinet")
        )
        return self.held_success(
            state,
            ready,
            "cold_crystallization_complete",
            {"temperature_c": m.temp, "crystal_g": m.crystal_g, "mother_liquor_g": m.free_water_g},
        )

    def expert_condition(self, name, state, context, condition):
        if name == "concentrated":
            return self.model.concentrated
        if name == "cooled_for_entry":
            return self.model.temp <= 29
        if name == "sample_supported":
            return self.settled(state, condition["target_id"])
        return super().expert_condition(name, state, context, condition)

    def expert_target(self, name, state, context, step):
        if name == "cabinet_floor":
            cabinet = state["entities"]["cabinet"]
            local = (0, -0.11, 0)
            p = [
                cabinet["position"][i] + sum(cabinet["rotation"][i][j] * local[j] for j in range(3))
                for i in range(3)
            ]
            return {
                **cabinet,
                "position": p,
                "floor_z": cabinet["position"][2] + 0.014,
            }
        return super().expert_target(name, state, context, step)

    def video_labels(self, state):
        m = self.model
        return (
            "Concentrate copper sulfate, cool, and refrigerate for further crystallization",
            f"Sample {m.temp:.1f} C | crystals {m.crystal_g:.2f} g | mother liquor {m.free_water_g:.2f} g",
            f"Qualitative process x{m.rate:g}; real robot contacts; not a lab recipe",
        )

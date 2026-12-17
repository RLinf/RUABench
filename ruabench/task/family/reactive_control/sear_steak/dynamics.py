"""Contact and heat updates, serving geometry and scoring."""

from dataclasses import replace
from functools import lru_cache
from math import exp, isfinite, pi

from ruabench.core.types import Pose
from ruabench.task.base import TaskResult, TaskStatus
from ruabench.task.shared.predicates import supported
from ruabench.task.shared.scoring import weighted_score


def polygon_area(points):
    if len(points) < 3:
        return 0.0
    return abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(points, points[1:] + points[:1]))) / 2


def clip_convex(subject, boundary):
    """Clip a polygon against a counter-clockwise convex plate outline."""
    result = list(subject)
    for a, b in zip(boundary, boundary[1:] + boundary[:1]):

        def side(p):
            return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])

        clipped = []
        for p, q in zip(result, result[1:] + result[:1]):
            dp, dq = side(p), side(q)
            if dp >= 0:
                clipped.append(p)
            if (dp >= 0) != (dq >= 0):
                u = dp / (dp - dq)
                clipped.append((p[0] + u * (q[0] - p[0]), p[1] + u * (q[1] - p[1])))
        result = clipped
        if not result:
            break
    return result


def plate_fraction(food, plate, food_outline, plate_outline):
    """Project the asset-specific convex outlines into the plate's local plane."""
    position, rot = food["position"], food["rotation"]
    target, axes = plate["position"], plate["rotation"]
    projected = []
    for x, y in food_outline:
        delta = [position[i] + rot[i][0] * x + rot[i][1] * y - target[i] for i in range(3)]
        projected.append(tuple(sum(axes[j][i] * delta[j] for j in range(3)) for i in (0, 1)))
    area = polygon_area(projected)
    if area <= 1e-12:
        return 0.0
    return min(1.0, polygon_area(clip_convex(projected, list(plate_outline))) / area)


def steak_on_hotplate(food, hotplate, surface_xy, radius_squared, support_height, half_height):
    if not (
        food.get("support_contact_force_w", {}).get("hotplate", (0, 0, 0))[2] > 0.02
        and abs(food["rotation"][2][2]) > 0.85
    ):
        return False
    offset = [food["position"][i] - hotplate["position"][i] for i in range(3)]
    local = [sum(hotplate["rotation"][j][i] * offset[j] for j in range(3)) for i in range(3)]
    return (
        sum((local[i] - surface_xy[i]) ** 2 for i in (0, 1)) < radius_squared
        and abs(local[2] - support_height - half_height) < 0.005
    )


def step_single_side_cooking(config, temperature, cook, contact, dt):
    target = config.hotplate_temperature_c if contact else 25.0
    temperature += (target - temperature) * (1 - exp(-dt / config.heating_time_constant_s))
    return temperature, cook + max(temperature - 70, 0) * dt / config.cooking_scale


@lru_cache(maxsize=1)
def food_table_contacts(pairs, food_id="pancake"):
    """Reuse the pure predicate only when the complete current contact snapshot matches."""
    food = f"/World/Objects/{food_id}"
    tables = ("/World/Workcell/table_slab", "/World/Workcell/TableSupport")
    food_descendant = food + "/"
    table_descendants = tuple(table + "/" for table in tables)
    for pair in pairs:
        if len(pair) != 2:
            continue
        left, right = pair
        if (left == food or left.startswith(food_descendant)) and (
            right in tables or right.startswith(table_descendants)
        ):
            return True
        if (right == food or right.startswith(food_descendant)) and (
            left in tables or left.startswith(table_descendants)
        ):
            return True
    return False


def food_touches_table(state, food_id="pancake"):
    """Only report clear when collider contact data is available."""
    if "contact_pairs" not in state:
        return None
    return food_table_contacts(tuple(map(tuple, state["contact_pairs"])), food_id)


def seat_utensil(entities):
    """Compose the validated tool pose with its actual sampled rest pose."""
    tool, rest = entities["spatula"], entities["tool_pad"]
    seating = rest.parameters.get("metadata", {}).get("utensil_seating")
    if not seating:
        return None
    pose = Pose(tuple(rest.position), tuple(rest.parameters["initial_orientation_wxyz"])).compose(
        Pose(tuple(seating["position_m"]), tuple(seating["orientation_wxyz"]))
    )
    entities["spatula"] = replace(
        tool,
        position=pose.position_m,
        parameters={**tool.parameters, "initial_orientation_wxyz": list(pose.orientation_wxyz)},
    )
    return dict(position_m=list(pose.position_m), orientation_wxyz=list(pose.orientation_wxyz))


def physically_served(task, state):
    geometry = task.config.get("physical_serving_geometry")
    if not geometry or food_touches_table(state) is not False:
        return False
    food = state["entities"]["pancake"]
    force = food.get("contact_force_n") or {}
    if not (
        food.get("support_contact_n", {}).get("plate", 0) > 0.005
        and food.get("support_contact_n", {}).get("spatula", 0) < 0.005
        and not food.get("grasped", False)
        and max(force.get("left_finger_n", 0), force.get("right_finger_n", 0)) < 0.08
        and sum(v * v for v in food["velocity"]) < 0.025**2
    ):
        return False
    plate = state["entities"]["plate"]
    return plate_fraction(food, plate, *task.serving_outlines(geometry)) > 0.5


def on_hotplate(task, state):
    return steak_on_hotplate(
        state["entities"]["pancake"],
        state["entities"]["hotplate"],
        task._hotplate_surface_xy,
        task._hotplate_radius_squared,
        task._hotplate_support_height,
        task._food_half_height,
    )


def update_table_contact(task, state):
    dwell = task.config.get("table_contact_dwell_s", 0.10)
    if (
        not isinstance(dwell, (int, float))
        or isinstance(dwell, bool)
        or not isfinite(dwell)
        or dwell <= 0
    ):
        raise ValueError("table_contact_dwell_s must be finite and positive")
    now = state["sim_time_s"]
    if food_touches_table(state) is True:
        if task.table_contact_since is None:
            task.table_contact_since = now
        duration = max(0.0, now - task.table_contact_since)
        if duration + 1e-9 >= dwell:
            task.table_contact_failed = True
    else:
        task.table_contact_since = None
        duration = 0.0
    task.table_contact_duration_s = duration


def update(task, state, dt):
    if getattr(task, "_latched_result", None) is not None:
        return ()
    task._observe_steak_grasp(state)
    task.update_table_contact(state)
    task.update_utensil_home(state)
    pancake = state["entities"]["pancake"]
    support = pancake.get("support_contact_n", {})
    contact = task.on_hotplate(state)
    floor = state["entities"]["hotplate"]["position"][2] + task._hotplate_support_height
    if (
        state["entities"]["spatula"].get("grasped", False)
        and pancake.get("support_contact_force_w", {}).get("spatula", (0, 0, 0))[2]
        > 0.5 * task._food_mass * 9.81
        and support.get("hotplate", 0) < 0.005
        and support.get("plate", 0) < 0.005
        and pancake["position"][2] > floor + task._food_half_height + 0.015
    ):
        task.scooped = True
    # One task-level doneness state drives every visible surface.
    temperature, cook = step_single_side_cooking(
        task.config, task.temperatures[0], task.cook[0], contact, dt
    )
    task.temperatures[:] = [temperature, temperature]
    task.cook[:] = [cook, cook]
    appearance = task.steak_visual_model()
    if appearance is not None:
        appearance.step(task.temperatures, dt)
    task.process = {
        "cook": task.cook[0],
        "temperature_c": task.temperatures[0],
        "scooped": task.scooped,
        "table_contact_s": task.table_contact_duration_s,
        "table_contact_failed": task.table_contact_failed,
    }
    # Continuous vertex materials need smoother visual updates; the thermal
    # integration and all task thresholds still run at the physics rate.
    tick = int(state["sim_time_s"] * (5 if appearance is not None else 2))
    if tick == task.color_step:
        return ()
    task.color_step = tick
    return task.thermal_visuals()


def serving_conditions(task, state):
    """Current food placement and utensil return, shared by the normal and substep checks."""
    served = (
        task.physically_served(state)
        if task.config.get("physical_serving_geometry")
        else supported(state, "pancake", "plate", radius=0.08, height=0.06)
    )
    returned = task.scooped and task.utensil_return_ready(state, released=True)
    return served, returned


def evaluate(task, state):
    return task._evaluate_steak(state)


def evaluate_steak(task, state):
    if getattr(task, "_latched_result", None) is not None:
        return task._latched_result
    food = state["entities"]["pancake"]
    task._observe_steak_grasp(state)
    if task.direct_grasp_first_s is not None:
        # Keep precisely the last legal frame, including when grasp and delivery coincide.
        result = TaskResult(TaskStatus.FAILURE, "direct_pancake_grasp")
    else:
        lo, hi = task.config.cooked_range
        tool = state["entities"]["spatula"]
        task.steak_manipulated |= task.scooped or (
            tool.get("grasped", False)
            and food.get("support_contact_n", {}).get("spatula", 0) > 0.01
        )
        served, returned = serving_conditions(task, state)
        doneness_in_range = lo <= task.cook[0] <= hi
        task._legal_steak_checks = {
            "cooked": task.steak_manipulated and doneness_in_range,
            "scooped": task.scooped,
            "served": served,
            "utensil_returned": returned,
        }
        if max(task.cook) > hi:
            result = TaskResult(TaskStatus.FAILURE, "steak_overcooked")
        elif task.table_contact_failed:
            result = TaskResult(TaskStatus.FAILURE, "steak_touched_table")
        elif getattr(task, "pancake_dropped_substep", False) or food["position"][2] < 0.78:
            result = TaskResult(TaskStatus.FAILURE, "pancake_dropped")
        else:
            result = task.held_success(
                state,
                task.scooped and doneness_in_range and served and returned,
                "steak_cooked_and_served",
            )

    score, breakdown = task.calculate_score(task._legal_steak_checks, result.status)
    metrics = {
        "cook": task.cook[0],
        "scooped": float(task.scooped),
        "steak_manipulated": task.steak_manipulated,
        "direct_grasp_seen": task.direct_grasp_first_s is not None,
        **breakdown,
    }
    if task.direct_grasp_first_s is not None:
        metrics.update(
            direct_grasp_first_s=task.direct_grasp_first_s,
            direct_grasp_left_n=task.direct_grasp_left_n,
            direct_grasp_right_n=task.direct_grasp_right_n,
        )
    if result.status != TaskStatus.FAILURE:
        error, angle = task.utensil_return_errors(state)
        metrics.update(utensil_position_error_m=error, utensil_angle_error_deg=angle * 180 / pi)
    return TaskResult(result.status, result.reason, metrics, score)


def calculate_score(task, subtasks, status):
    checks = {**subtasks, "native": status == TaskStatus.SUCCESS}
    return weighted_score(status, task.subtask_weights, checks)

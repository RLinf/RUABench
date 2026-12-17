"""Stamp contact evidence and press-cycle scoring."""

from math import acos, atan2, cos, hypot, sin, sqrt

from ruabench.task.base import TaskResult, TaskStatus
from ruabench.task.shared.assembly import touching_paths
from ruabench.task.shared.scoring import weighted_score

from .print_mark import (
    evidence,
    ink_coverage,
    relative,
    stamp_world_geometry,
    wrap,
)


def evaluate_stamp(
    attempt,
    state,
    config,
    info,
    target,
    paper_id="carrier0",
    *,
    pattern,
    required=True,
    stamp_geometry=None,
    contact_names=None,
):
    """One imprint per continuous press/lift cycle; grade visible ink, not angle or drift."""
    if attempt.outcome and attempt.outcome.status == TaskStatus.FAILURE:
        return attempt.outcome
    now = state["sim_time_s"]
    item, paper = state["entities"]["part0"], state["entities"][paper_id]
    d = evidence(
        state, info, target, paper_id, stamp_geometry=stamp_geometry, contact_names=contact_names
    )
    attempt.stamp_evidence = d
    if attempt.pending_failure:
        if attempt.ink_sent and now >= attempt.pending_failure["time_s"] + 0.08:
            attempt.outcome = TaskResult(TaskStatus.FAILURE, attempt.pending_failure["reason"])
        return (
            TaskResult(TaskStatus.RUNNING)
            if attempt.outcome is None or attempt.outcome.status == TaskStatus.SUCCESS
            else attempt.outcome
        )
    if item["position"][2] < 0.65:
        attempt.outcome = TaskResult(TaskStatus.FAILURE, "object_lost")
        return attempt.outcome
    if required and not attempt.outcome and paper["position"][1] > config.departure_y_m:
        attempt.outcome = TaskResult(TaskStatus.FAILURE, "missed_window")
        return attempt.outcome
    if d["physical_press"] and attempt.press_armed:
        attempt.since.setdefault("press", now)
        if now - attempt.since["press"] >= config.press_dwell_s:
            area = ink_coverage(d["footprint_paper_xy_m"], target, pattern)
            if area["visible_ink_area_m2"] > 1e-10:
                duplicate = attempt.mark_count > 0
                attempt.mark_count += 1
                attempt.press_armed = False
                reason = (
                    "duplicate_stamp"
                    if duplicate
                    else "stamp_outside_paper"
                    if area["outside_paper_fraction"] > 1e-9
                    else "stamp_outside_target"
                    if area["outside_fraction"] > config.max_ink_outside_fraction + 1e-9
                    else None
                )
                attempt.ink = dict(
                    center_xy_m=d["face_center_paper_m"][:2],
                    yaw_rad=d["yaw_rad"],
                    footprint_paper_xy_m=[list(q) for q in d["footprint_paper_xy_m"]],
                    time_s=now,
                    valid=reason is None,
                    **area,
                )
                attempt.ink_sent = False
                if reason:
                    attempt.pending_failure = dict(reason=reason, time_s=now)
                else:
                    attempt.imprint = True
                    attempt.completed.setdefault("imprint", now)
    elif not d["physical_press"]:
        attempt.since.pop("press", None)
    if attempt.imprint and attempt.ink and d["physical_press"]:
        slip = max(
            sqrt(sum((a[i] - b[i]) ** 2 for i in (0, 1)))
            for a, b in zip(d["footprint_paper_xy_m"], attempt.ink["footprint_paper_xy_m"])
        )
        attempt.maximum_imprint_slip_m = max(attempt.maximum_imprint_slip_m, slip)
    lifted = (
        attempt.imprint
        and d["face_height_m"] >= config.lift_clearance_m
        and not d["print_face_contact"]
        and item.get("grasped", False)
    )
    if lifted:
        attempt.since.setdefault("lift", now)
        if now - attempt.since["lift"] >= config.lift_dwell_s:
            attempt.press_armed = True
            attempt.completed.setdefault("lift", now)
            attempt.outcome = TaskResult(
                TaskStatus.SUCCESS,
                "target_imprint_and_lift",
                dict(
                    outside_ink_fraction=attempt.ink["outside_fraction"],
                    maximum_post_imprint_slip_m=attempt.maximum_imprint_slip_m,
                ),
            )
    else:
        attempt.since.pop("lift", None)
    attempt.current = dict(physical_press=d["physical_press"], lifted=lifted)
    return attempt.outcome or TaskResult(TaskStatus.RUNNING)


def dual_stamp_evidence(
    state, info, target, paper_id="carrier0", *, stamp_geometry=None, stamp_id="part0"
):
    item, paper = (state["entities"][k] for k in (stamp_id, paper_id))
    paths = state["assembly"]["paths"]
    if stamp_geometry is None:
        stamp_geometry = stamp_world_geometry(item, info)
    frame, center_world, corners, xaxis_world, face_velocity = stamp_geometry
    center = relative(paper["rotation"], [center_world[i] - paper["position"][i] for i in range(3)])
    projected = []
    paper_points = []
    c, s = cos(target["yaw_rad"]), sin(target["yaw_rad"])
    for point in corners:
        q = relative(paper["rotation"], [point[i] - paper["position"][i] for i in range(3)])
        paper_points.append(q[:2])
        dx, dy = q[0] - target["xy_m"][0], q[1] - target["xy_m"][1]
        projected.append([c * dx + s * dy, -s * dx + c * dy])
    margins = [target["size_xy_m"][i] / 2 - abs(p[i]) for p in projected for i in (0, 1)]
    on_paper = all(abs(p[0]) <= 0.105 and abs(p[1]) <= 0.074 for p in paper_points)
    stamp_root = paths[stamp_id] + "/"
    paper_surface = paths[paper_id] + "/paper_surface"
    paper_surface_desc = paper_surface + "/"
    pairs = state.get("contact_pairs", ())
    has_stamp_paper_pair = False
    for a, b in pairs:
        if (a == paper_surface or a.startswith(paper_surface_desc)) and b.startswith(stamp_root):
            has_stamp_paper_pair = True
            break
        if (b == paper_surface or b.startswith(paper_surface_desc)) and a.startswith(stamp_root):
            has_stamp_paper_pair = True
            break
    if has_stamp_paper_pair:
        contact_names = [
            path.removeprefix(stamp_root)
            for path in touching_paths(
                state,
                (stamp_root + name for name in info["print_colliders"]),
                paper_surface,
            )
        ]
    else:
        contact_names = []
    normal = relative(paper["rotation"], [item["rotation"][i][2] for i in range(3)])
    tilt = acos(max(-1, min(1, normal[2])))
    xaxis = relative(paper["rotation"], xaxis_world)
    yaw = atan2(xaxis[1], xaxis[0])
    v = relative(paper["rotation"], [face_velocity[i] - paper["velocity"][i] for i in range(3)])
    force = item.get("support_contact_n", {}).get(paper_id, 0.0)
    data = dict(
        face_center_paper_m=center,
        footprint_paper_xy_m=paper_points,
        print_frame_local=frame,
        face_height_m=center[2] - 0.005,
        footprint_inside_paper=on_paper,
        footprint_inside_target=min(margins) >= 0,
        minimum_target_margin_m=min(margins),
        tilt_rad=tilt,
        yaw_rad=yaw,
        yaw_error_rad=abs(wrap(yaw - target["yaw_rad"])),
        relative_xy_speed_m_s=sqrt(v[0] ** 2 + v[1] ** 2),
        paper_contact_n=force,
        print_contact_colliders=contact_names,
        print_face_contact=bool(contact_names),
    )
    data["physical_press"] = bool(
        contact_names and force > 0.02 and -0.002 <= data["face_height_m"] <= 0.003
    )
    data["center_error_m"] = hypot(
        *(data["face_center_paper_m"][i] - target["xy_m"][i] for i in (0, 1))
    )
    return data


def evaluate_dual_stamp(
    attempt,
    state,
    config,
    info,
    target,
    paper_id="carrier0",
    *,
    pattern,
    required=True,
    stamp_geometry=None,
    stamp_id="part0",
):
    """One imprint per continuous press/lift cycle; grade visible ink, not angle or drift."""
    if attempt.outcome and attempt.outcome.status == TaskStatus.FAILURE:
        return attempt.outcome
    now = state["sim_time_s"]
    item, paper = state["entities"][stamp_id], state["entities"][paper_id]
    dual_stamps = getattr(config, "dual_stamps", False)
    if (
        not attempt.pending_failure
        and item["position"][2] >= 0.65
        and not (required and not attempt.outcome and paper["position"][1] > config.departure_y_m)
        and not attempt.imprint
        and "press" not in attempt.since
        and item.get("support_contact_n", {}).get(paper_id, 0.0) <= 0.02
    ):
        attempt.stamp_evidence = {"physical_press": False}
        return attempt.outcome or TaskResult(TaskStatus.RUNNING)
    d = dual_stamp_evidence(
        state, info, target, paper_id, stamp_geometry=stamp_geometry, stamp_id=stamp_id
    )
    attempt.stamp_evidence = d
    if attempt.pending_failure:
        if attempt.ink_sent and now >= attempt.pending_failure["time_s"] + 0.08:
            attempt.outcome = TaskResult(TaskStatus.FAILURE, attempt.pending_failure["reason"])
        return (
            TaskResult(TaskStatus.RUNNING)
            if attempt.outcome is None or attempt.outcome.status == TaskStatus.SUCCESS
            else attempt.outcome
        )
    if item["position"][2] < 0.65:
        attempt.outcome = TaskResult(TaskStatus.FAILURE, "object_lost")
        return attempt.outcome
    if required and not attempt.outcome and paper["position"][1] > config.departure_y_m:
        attempt.outcome = TaskResult(TaskStatus.FAILURE, "missed_window")
        return attempt.outcome
    if d["physical_press"] and attempt.press_armed:
        attempt.since.setdefault("press", now)
        if now - attempt.since["press"] >= config.press_dwell_s:
            area = ink_coverage(d["footprint_paper_xy_m"], target, pattern)
            if area["visible_ink_area_m2"] > 1e-10:
                duplicate = attempt.mark_count > 0
                attempt.mark_count += 1
                attempt.press_armed = False
                max_outside_target = float(config.max_ink_outside_fraction)
                max_outside_paper = 1e-9
                if dual_stamps:
                    max_outside_target = max(max_outside_target, 0.25)
                    max_outside_paper = 0.02
                reason = (
                    "duplicate_stamp"
                    if duplicate
                    else "stamp_outside_paper"
                    if area["outside_paper_fraction"] > max_outside_paper
                    else "stamp_outside_target"
                    if area["outside_fraction"] > max_outside_target + 1e-9
                    else None
                )
                attempt.ink = dict(
                    center_xy_m=d["face_center_paper_m"][:2],
                    yaw_rad=d["yaw_rad"],
                    footprint_paper_xy_m=[list(q) for q in d["footprint_paper_xy_m"]],
                    time_s=now,
                    **({"stamp_id": stamp_id} if getattr(config, "dual_stamps", False) else {}),
                    valid=reason is None,
                    **area,
                )
                attempt.ink_sent = False
                if reason:
                    attempt.pending_failure = dict(reason=reason, time_s=now)
                else:
                    attempt.imprint = True
                    attempt.completed.setdefault("imprint", now)
    elif not d["physical_press"]:
        attempt.since.pop("press", None)
    if attempt.imprint and attempt.ink and d["physical_press"]:
        slip = max(
            sqrt(sum((a[i] - b[i]) ** 2 for i in (0, 1)))
            for a, b in zip(d["footprint_paper_xy_m"], attempt.ink["footprint_paper_xy_m"])
        )
        attempt.maximum_imprint_slip_m = max(attempt.maximum_imprint_slip_m, slip)
    lift_clearance = float(config.lift_clearance_m)
    if dual_stamps:
        lift_clearance = min(lift_clearance, 0.025)
    lifted = (
        attempt.imprint
        and d["face_height_m"] >= lift_clearance
        and not d["print_face_contact"]
        and (dual_stamps or item.get("grasped", False))
    )
    if lifted:
        attempt.since.setdefault("lift", now)
        if now - attempt.since["lift"] >= config.lift_dwell_s:
            attempt.press_armed = True
            attempt.completed.setdefault("lift", now)
            attempt.outcome = TaskResult(
                TaskStatus.SUCCESS,
                "target_imprint_and_lift",
                dict(
                    outside_ink_fraction=attempt.ink["outside_fraction"],
                    maximum_post_imprint_slip_m=attempt.maximum_imprint_slip_m,
                ),
            )
    else:
        attempt.since.pop("lift", None)
    attempt.current = dict(physical_press=d["physical_press"], lifted=lifted)
    return attempt.outcome or TaskResult(TaskStatus.RUNNING)


def dual_select_active_stamp(task, state, paper_id, attempt):
    if not task.dual_stamps:
        return "part0"
    if attempt.active_stamp_id in task.stamp_ids and ("press" in attempt.since or attempt.imprint):
        return attempt.active_stamp_id

    entities = state["entities"]
    paper_x, paper_y, _ = entities[paper_id]["position"]

    def contact_priority(stamp_id):
        item = entities[stamp_id]
        x, y, _ = item["position"]
        is_touching = item.get("support_contact_n", {}).get(paper_id, 0.0) > 0.02
        return not is_touching, hypot(x - paper_x, y - paper_y)

    attempt.active_stamp_id = min(task.stamp_ids, key=contact_priority)
    return attempt.active_stamp_id


def dual_advance_stamps(task, state, *, geometry=None, targets=None):
    failures, successes = [], 0
    stamp_info = task.stamp_info
    geometry = {} if geometry is None else dict(geometry)
    entities = state["entities"]
    for name, attempt in task.papers.items():
        stamp = task._select_active_stamp(state, name, attempt)
        stamp_geom = geometry.get(stamp)
        if stamp_geom is None and (
            attempt.pending_failure
            or attempt.imprint
            or "press" in attempt.since
            or entities[stamp].get("support_contact_n", {}).get(name, 0.0) > 0.02
        ):
            stamp_geom = geometry[stamp] = stamp_world_geometry(entities[stamp], stamp_info)
        result = evaluate_dual_stamp(
            attempt,
            state,
            task.config,
            stamp_info,
            targets[name] if targets is not None else task.papers[name].target,
            name,
            pattern=task.ink_pattern,
            required=not attempt.prestamped,
            stamp_geometry=stamp_geom,
            stamp_id=stamp,
        )
        if result.status == TaskStatus.FAILURE:
            other_paper_reachable = (
                task.dual_stamps
                and result.reason == "missed_window"
                and any(
                    not paper.prestamped
                    and paper.outcome is None
                    and entities[paper_id]["position"][1] <= task.config.departure_y_m
                    for paper_id, paper in task.papers.items()
                )
            )
            if not other_paper_reachable:
                failures.append((name, result))
        if not attempt.prestamped:
            successes += result.status == TaskStatus.SUCCESS
    dual_failure = (
        task._track_dual_contacts(state, stamp_info, geometry) if task.dual_stamps else None
    )
    return failures, successes, dual_failure


def dual_evaluate(task, state):
    if task.outcome:
        return task.outcome
    results = getattr(task, "_substep_stamp_results", None)
    if results is None:
        results = task._advance_stamps(state)
    failures, successes, dual_failure = results
    metrics = {}
    if dual_failure is not None:
        return dual_failure
    if failures:
        name, result = failures[0]
        status, reason = TaskStatus.FAILURE, result.reason
        metrics["paper_index"] = int(name[7:])
    elif successes == task.config.paper_count - task.config.prestamped_count:
        if task.dual_stamps:
            impressions = [
                task.papers[name].ink
                for name, p in task.papers.items()
                if not p.prestamped and p.ink
            ]
            metrics = {
                "simultaneous_press_s": task.simultaneous_press_s,
                "imprint_time_difference_s": (
                    abs(impressions[0]["time_s"] - impressions[1]["time_s"])
                    if len(impressions) >= 2
                    else 0.0
                ),
                "max_ink_outside_fraction": (
                    max(ink["outside_fraction"] for ink in impressions) if impressions else 0.0
                ),
            }
            return TaskResult(TaskStatus.SUCCESS, "all_blank_papers_stamped_and_lifted", metrics)
        status, reason = TaskStatus.SUCCESS, "all_blank_papers_stamped_and_lifted"
    else:
        status, reason = TaskStatus.RUNNING, ""
    if task.dual_stamps:
        return TaskResult(status, reason, metrics)
    # Number the two blank papers in scene order, independent of stamping order.
    checks = {"completion": status == TaskStatus.SUCCESS}
    for i, (name, attempt) in enumerate(
        ((name, attempt) for name, attempt in task.papers.items() if not attempt.prestamped), 1
    ):
        checks[f"blank_paper_{i}"] = "lift" in attempt.completed
        metrics[f"blank_{i}_paper_index"] = int(name[7:])
    score, breakdown = weighted_score(status, task.subtask_weights, checks)
    result = TaskResult(status, reason, {**metrics, **breakdown}, score=score)
    if status != TaskStatus.RUNNING:
        task.outcome = result
    return result


def dual_track_dual_contacts(task, state, info, geometry):
    now = state["sim_time_s"]
    if all(
        task.papers[name].stamp_evidence.get("physical_press", False)
        for name in task.stamp_assignments
    ):
        if task.simultaneous_press_since is None:
            task.simultaneous_press_since = now
        task.simultaneous_press_s = max(
            task.simultaneous_press_s, now - task.simultaneous_press_since
        )
    else:
        task.simultaneous_press_since = None
    pairs = state.get("contact_pairs", ())
    entities = state["entities"]
    for name, paper in task.papers.items():
        if not paper.prestamped:
            continue
        for stamp in task.stamp_ids:
            key = (stamp, name)
            if not pairs or entities[stamp].get("support_contact_n", {}).get(name, 0.0) <= 0.02:
                task.unassigned_press_since.pop(key, None)
                continue
            stamp_geom = geometry.get(stamp)
            if stamp_geom is None:
                stamp_geom = geometry[stamp] = stamp_world_geometry(entities[stamp], info)
            d = dual_stamp_evidence(
                state, info, paper.target, name, stamp_geometry=stamp_geom, stamp_id=stamp
            )
            if not d["physical_press"]:
                task.unassigned_press_since.pop(key, None)
            elif (
                now - task.unassigned_press_since.setdefault(key, now) >= task.config.press_dwell_s
            ):
                return TaskResult(
                    TaskStatus.FAILURE, "duplicate_stamp", {"paper_index": int(name[7:])}
                )
    return None

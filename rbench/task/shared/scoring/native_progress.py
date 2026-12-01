"""Read evaluator-private native facts after update/evaluate, without advancing it.

No geometry predicate is reimplemented. W-U14 uses its original placement_good,
initial-order completion flag and order_revealed; electro release calls its helper. Missing
data is omitted so settlement reports the gap instead of inventing progress.
"""

from math import isfinite


def _confirmed_fixture_grasp(fixture):
    forces = fixture.get("contact_force_n") or {}
    return (
        fixture.get("grasped") is True
        and fixture.get("grasped_source") == "bilateral_contact"
        and all(
            type(forces.get(side)) in (int, float) and isfinite(forces[side]) and forces[side] > 0.1
            for side in ("left_finger_n", "right_finger_n")
        )
    )


def collect_native_facts(task, state):
    task_id = task.task_id
    fields = task.state_fields()
    process = fields.get("process", {})
    facts = {}
    if task_id == "W-U14":
        from rbench.task.tasks.w_u14 import order_revealed

        initial = list(task.initial_goals)
        facts["initial_order_complete"] = task.initial_order_completed_at is not None
        view = {**state, **fields}
        revealed = order_revealed(view)
        full_state = "robot" in state and "contact_pairs" in state

        def native_stable(pair):
            key = f"part_{pair[0]}_slot_{pair[1]}"
            since = task.since.get(key)
            # Read timing already accumulated by original AssemblyTask.evaluate;
            # never start or maintain a second scoring clock.
            return (
                bool(task.placement_good(view, *pair))
                and key in task.completed
                and since is not None
                and state["sim_time_s"] - since >= task.config.required_dwell_s - 1e-8
            )

        if facts["initial_order_complete"]:
            facts["initial_stable_count"] = len(initial)
        elif full_state:
            facts["initial_stable_count"] = (
                sum(native_stable(pair) for pair in initial) if not revealed else 0
            )
        if not revealed:
            facts["obsolete_item_returned"] = False
            facts["revised_stable_count"] = 0
        elif full_state:
            # Call the original predicate on THIS state; completed/current
            # snapshots alone can be stale when native evaluate fails early.
            facts["obsolete_item_returned"] = bool(task.placement_good(view, 1, 2))
            facts["revised_stable_count"] = sum(native_stable(pair) for pair in task.goals)
    elif task_id == "R-FOAM-01":
        for source, destination in [
            ("metered_ml", "metered_dose_ml"),
            ("time_s", "process_time_s"),
        ]:
            if source in process:
                facts[destination] = process[source]
        facts["duration_s"] = task.model.config.duration_s
        facts["metering_valid"] = task.model.failure is None
        if "events" in process:
            events = process["events"]
            facts["first_safety_event_s"] = min(events.values()) if events else None
    elif task_id == "R-PICKLE-01":
        if "patch_wet_time_s" in process:
            facts["ever_immersed"] = any(value > 0 for value in process["patch_wet_time_s"])
        for source, destination in [
            ("material_ready", "material_ready"),
            ("clear_of_acid", "clear_of_acid"),
            ("delivered", "native_delivered"),
        ]:
            if source in process:
                facts[destination] = bool(process[source])
    elif task_id == "R-ELECTRORECOVERY-01":
        facts["circuit_opened_once"] = any(
            event.get("closed") is False for event in task.switch_events
        )
        quality = task.model.quality()
        facts["native_amount_ok"] = bool(quality["amount_ok"])
        facts["native_quality_ok"] = bool(quality["quality_ok"])
        facts["native_released_open"] = not task.circuit_closed and task._released_open(state)
    elif task_id == "R-IRON-OXYGEN-01":
        fixture = state.get("entities", {}).get("fixture", {})
        if "grasped" in fixture:
            facts["fixture_grasped"] = _confirmed_fixture_grasp(fixture)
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
    else:
        raise ValueError("This native reader supports the five audited tasks only")
    return facts


def native_violation_events(task):
    """Only the task-owned measured detector can certify this added prohibition."""
    if task.task_id != "R-IRON-OXYGEN-01":
        return ()
    guard = getattr(task, "handling", None)
    if guard is None or guard.violation is None:
        return ()
    from .settlement_adapter import ViolationEvent

    return (ViolationEvent(**guard.violation, confirmed=True),)

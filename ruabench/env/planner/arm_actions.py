"""Route named arms through the existing ActionController."""


def arm_state(state, name):
    return {**state, "robot": state["robots"][name]}


def pending_chunk_ids(actions):
    """Return caller chunk IDs that are still pending on at least one arm."""
    if isinstance(actions, ArmActions):
        return {key for controller in actions.members.values() for key in controller.chunks}
    return set(actions.chunks)


class ArmActions:
    def __init__(self, members):
        self.members = members
        self.frame_error = None
        self._motion_error = None
        self._items = tuple(members.items())
        self._controllers = tuple(members.values())
        self._arm_view_cache = None

    def _views_for(self, state):
        entities = state.get("entities")
        robots = state.get("robots")
        token = (
            id(state),
            state.get("sim_time_s"),
            id(robots),
            id(entities),
            len(entities) if isinstance(entities, dict) else None,
        )
        cached = self._arm_view_cache
        if cached is not None and cached[0] == token and cached[1] is state:
            return cached[2]
        views = {name: {**state, "robot": robots[name]} for name, _ in self._items}
        self._arm_view_cache = (token, state, views)
        return views

    @property
    def allow_joint_abs_outside_limits(self):
        return any(member.allow_joint_abs_outside_limits for member in self.members.values())

    @property
    def joint_limit_statistics(self):
        stats = [
            member.joint_limit_statistics
            for member in self.members.values()
            if member.allow_joint_abs_outside_limits
        ]
        return {
            "out_of_limit_count": sum(item["out_of_limit_count"] for item in stats),
            "max_limit_violation": max(
                (item["max_limit_violation"] for item in stats), default=0.0
            ),
        }

    @property
    def started(self):
        for c in self._controllers:
            if c.started:
                return True
        return False

    @property
    def chunks(self):
        # The environment waits on the submitted string chunk_id. Keep it
        # present until EVERY participating controller has completed that ID.
        result = {}
        for controller in self._controllers:
            if controller.chunks:
                for key, remaining in controller.chunks.items():
                    result[key] = result.get(key, 0) + remaining
        return result

    @property
    def active(self):
        for c in self._controllers:
            if c.active is not None:
                return c.active
        return None

    @property
    def has_tactile_hold(self):
        for c in self._controllers:
            if getattr(c, "has_tactile_hold", False):
                return True
        return False

    @property
    def pending(self):
        for c in self._controllers:
            if c.pending is not None:
                return c.pending
        return None

    def _arm_failure(self):
        # A timeout invalidates the run. Otherwise a fatal rejection must take
        # precedence over a recoverable IK miss, regardless of arm order.
        failure = None
        for name, controller in self._items:
            if not controller.error:
                continue
            code = getattr(controller, "error_code", None)
            if code == "infrastructure":
                return name, controller, code
            if code != "ik_no_solution":
                failure = name, controller, None
            elif failure is None:
                failure = name, controller, code
        return failure

    @property
    def error(self):
        failure = self._arm_failure()
        if failure is None:
            return self._motion_error
        name, controller, _ = failure
        return f"{name}: {controller.error}"

    @error.setter
    def error(self, value):
        if value is not None:
            raise ValueError("only reset may clear all arm errors")
        self._motion_error = None
        for controller in self._controllers:
            controller.error = None

    @property
    def error_code(self):
        failure = self._arm_failure()
        if failure is None:
            return "motion_conflict" if self._motion_error else None
        return failure[2]

    @error_code.setter
    def error_code(self, value):
        if value is not None:
            raise ValueError("only reset may clear all arm error codes")
        for controller in self._controllers:
            controller.error_code = None

    @property
    def ready_for_observation(self):
        for c in self._controllers:
            if not c.ready_for_observation:
                return False
        return True

    @property
    def can_accept_chunk(self):
        for c in self._controllers:
            if not c.can_accept_chunk:
                return False
        return True

    @property
    def max_chunk_actions(self):
        return min(c.max_chunk_actions for c in self.members.values())

    @property
    def completed_sim_time_s(self):
        return max(
            (
                c.completed_sim_time_s
                for c in self.members.values()
                if c.completed_sim_time_s is not None
            ),
            default=None,
        )

    def validate_chunk(self, payload, state, *, chunk_id):
        arms = payload.get("arms", {})
        if not arms or set(arms) - self.members.keys():
            raise ValueError("dual-arm actions must name configured arms")
        return {
            name: self.members[name].validate_chunk(body, arm_state(state, name), chunk_id=chunk_id)
            for name, body in arms.items()
        }

    def _enqueue_chunk(self, resolved, state, *, chunk_id, payload):
        for name, rows in resolved.items():
            reference = payload["arms"][name].get("delta_reference", payload.get("delta_reference"))
            self.members[name]._enqueue_chunk(
                rows, arm_state(state, name), chunk_id=chunk_id, delta_reference=reference
            )

    def accept_chunk(self, payload, state, *, chunk_id, validate_motion=None):
        resolved = self.validate_chunk(payload, state, chunk_id=chunk_id)
        if validate_motion is not None:
            validate_motion(resolved)
        self._enqueue_chunk(resolved, state, chunk_id=chunk_id, payload=payload)

    def _prepare(self, state):
        views = None
        for name, controller in self._items:
            if controller.pending is None and controller.prepared is None and controller.queue:
                if views is None:
                    views = self._views_for(state)
                controller._prepare(views[name])

    def update(self, state, *, control_boundary):
        views = self._views_for(state)
        has_err = False
        for name, controller in self._items:
            controller.update(views[name], control_boundary=False)
            if controller.error:
                has_err = True
        if control_boundary and not has_err:
            ready = True
            for controller in self._controllers:
                if controller.active is not None or (
                    controller.chunks and controller.prepared is None
                ):
                    ready = False
                    break
            if ready and self.frame_error is not None:
                frame = {}
                for name, controller in self._items:
                    item = controller.prepared
                    if item is not None:
                        action = item["action"]
                        frame[name] = (
                            action,
                            item["target_positions_rad"],
                            item["hand_target"],
                            action.duration_s * controller.fraction,
                        )
                if frame:
                    self._motion_error = self.frame_error(frame)
                    ready = not self._motion_error
            if ready:
                # Commit this frame only after every participating arm has its next
                # target, even when only one arm needs IK.
                for name, controller in self._items:
                    if controller.prepared is not None:
                        controller.start_prepared(views[name])
                        if controller.error:
                            has_err = True
                            break
        if has_err or self.error:
            self.cancel(preserve_grip=self.error_code in {"ik_no_solution", "motion_conflict"})

    def step_substep_targets(self, now):
        """Interpolate every arm's joint, gripper, and hand targets on inner physics substeps."""
        for controller in self._controllers:
            controller.step_substep_targets(now)

    def cancel(self, *, preserve_grip=False):
        for controller in self._controllers:
            controller.cancel(preserve_grip=preserve_grip)

    def reset(self):
        self._motion_error = None
        self._arm_view_cache = None
        for controller in self._controllers:
            controller.reset()

    def feedback(self):
        rows = {n: c.feedback() for n, c in self.members.items()}
        return {
            "error": self.error,
            "arms": rows,
            "executed_actions": sum(r["executed_actions"] for r in rows.values()),
            "buffered_actions": sum(r["buffered_actions"] for r in rows.values()),
            "buffered_chunks": len(self.chunks),
            "can_accept_chunk": self.can_accept_chunk,
            "underruns": sum(r["underruns"] for r in rows.values()),
            "stale_replies": sum(r["stale_replies"] for r in rows.values()),
        }

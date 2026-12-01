import copy
import weakref
from contextlib import contextmanager
from importlib import import_module
from math import hypot, isfinite
from warnings import warn

_STAGE_DISPATCHERS = weakref.WeakKeyDictionary()


class _StageContactDispatcher:
    """Share one PhysX contact report subscription across multi-environment slots on a stage."""

    def __init__(self, contact_lost_type):
        self._contact_lost_type = contact_lost_type
        self.owners = []
        self.routes = {}
        self._colliders = {}
        self.subscription = None
        self._subscribed = False

    def register(self, owner, interface):
        if not self._subscribed:
            self.subscription = interface.subscribe_contact_report_events(self._dispatch)
            self._subscribed = True
        if owner not in self.owners:
            self.owners.append(owner)
            self.routes.clear()

    def unregister(self, owner):
        if owner in self.owners:
            self.owners.remove(owner)
            self.routes.clear()
        if not self.owners:
            self._colliders.clear()
            self.subscription = None
            self._subscribed = False

    def clear_cache(self):
        self.routes.clear()
        self._colliders.clear()

    def _resolve_collider(self, encoded):
        entry = self._colliders.get(encoded)
        if entry is not None:
            return entry
        for owner in self.owners:
            entry = owner.colliders.get(encoded)
            if entry is not None:
                if len(entry) == 1:
                    entry = (entry[0], 0)
                self._colliders[encoded] = entry
                return entry
        from pxr import PhysicsSchemaTools

        path = str(PhysicsSchemaTools.intToSdfPath(encoded))
        if not path:
            raise ValueError("active contact report has an empty collider path")
        prim = self.owners[0].stage.GetPrimAtPath(path)
        if not prim:
            raise ValueError(f"active contact report has an invalid collider prim: {path}")
        offset = (
            prim.GetAttribute("physxCollision:restOffset").Get()
            if "PhysxCollisionAPI" in prim.GetAppliedSchemas()
            else 0
        )
        entry = (path, offset or 0)
        self._colliders[encoded] = entry
        return entry

    def _resolve(self, key):
        c0, c1 = key
        path0, off0 = self._resolve_collider(c0)
        path1, off1 = self._resolve_collider(c1)
        ordered = (path0, path1) if path0 <= path1 else (path1, path0)
        rest_distance = off0 + off1
        a_slash = path0 + "/"
        b_slash = path1 + "/"
        pair_targets = []
        point_targets = []
        for owner in self.owners:
            details = owner._pair_details.get(key)
            if details is None:
                details = owner._describe_resolved_pair(ordered, rest_distance)
                if details[1] == details[1]:
                    owner._pair_details[key] = details
            names, threshold, entities = details
            if not (threshold == threshold):
                continue
            if owner._native_reader is None:
                pair_targets.append((owner, names, threshold, entities))
            if owner.point_pairs or owner.loaded_point_paths:
                selection = owner._point_directions.get(key)
                if selection is None:
                    selection = owner._point_directions[key] = owner._point_selection_paths(
                        a_slash, b_slash
                    )
                sign, loaded_only = selection
                if sign and isfinite(threshold):
                    target_path, support_path = (path0, path1) if sign > 0 else (path1, path0)
                    point_targets.append(
                        (owner, sign, loaded_only, threshold, target_path, support_path)
                    )
        route = (
            (tuple(pair_targets), tuple(point_targets)) if (pair_targets or point_targets) else ()
        )
        self.routes[key] = route
        return route

    def _dispatch(self, headers, data):
        if not headers:
            return
        owners = self.owners
        if not owners or all(owner._paused for owner in owners):
            return
        data_seq = data if hasattr(data, "__getitem__") else None
        routes_cache = self.routes
        lost_type = self._contact_lost_type
        check_lost = None
        isfin = isfinite
        for header in headers:
            key = (header.collider0, header.collider1)
            route = routes_cache.get(key)
            if route is not None:
                if not route:
                    continue
                count = header.num_contact_data
                if count == 0:
                    continue
                if lost_type is not None:
                    if check_lost is None:
                        check_lost = hasattr(header, "type")
                    if check_lost and header.type == lost_type:
                        continue
            else:
                count = header.num_contact_data
                if count == 0:
                    continue
                if lost_type is not None:
                    if check_lost is None:
                        check_lost = hasattr(header, "type")
                    if check_lost and header.type == lost_type:
                        continue
                route = self._resolve(key)
                if not route:
                    continue
            pair_targets, point_targets = route
            if data_seq is None:
                data_seq = tuple(data)
            start = header.contact_data_offset
            end = start + count
            if not point_targets:
                minimum = data_seq[start].separation
                touching_min = minimum
                for index in range(start + 1, end):
                    separation = data_seq[index].separation
                    if separation < minimum:
                        minimum = separation
                    if touching_min != touching_min or separation < touching_min:
                        touching_min = separation
                for owner, names, threshold, entities in pair_targets:
                    if not owner._paused and touching_min <= threshold:
                        owner.pairs.add(names)
                        owner._record_pair_contact(names, minimum)
                        if entities:
                            owner._record_robot_contact(names, entities)
            elif pair_targets and len(point_targets) == 1:
                owner_pt, sign, loaded_only, pt_threshold, target_path, support_path = (
                    point_targets[0]
                )
                if owner_pt._paused:
                    minimum = data_seq[start].separation
                    touching_min = minimum
                    for index in range(start + 1, end):
                        separation = data_seq[index].separation
                        if separation < minimum:
                            minimum = separation
                        if touching_min != touching_min or separation < touching_min:
                            touching_min = separation
                elif loaded_only:
                    out_append = owner_pt.points.append
                    pt = data_seq[start]
                    minimum = pt.separation
                    touching_min = minimum
                    if sign > 0:
                        if isfin(minimum):
                            imp = pt.impulse
                            if imp[0] or imp[1] or imp[2]:
                                p = pt.position
                                n = pt.normal
                                out_append(
                                    (
                                        target_path,
                                        support_path,
                                        (p[0], p[1], p[2]),
                                        (n[0], n[1], n[2]),
                                    )
                                )
                        for index in range(start + 1, end):
                            pt = data_seq[index]
                            separation = pt.separation
                            if separation < minimum:
                                minimum = separation
                            if touching_min != touching_min or separation < touching_min:
                                touching_min = separation
                            if isfin(separation):
                                imp = pt.impulse
                                if imp[0] or imp[1] or imp[2]:
                                    p = pt.position
                                    n = pt.normal
                                    out_append(
                                        (
                                            target_path,
                                            support_path,
                                            (p[0], p[1], p[2]),
                                            (n[0], n[1], n[2]),
                                        )
                                    )
                    else:
                        if isfin(minimum):
                            imp = pt.impulse
                            if imp[0] or imp[1] or imp[2]:
                                p = pt.position
                                n = pt.normal
                                out_append(
                                    (
                                        target_path,
                                        support_path,
                                        (p[0], p[1], p[2]),
                                        (-n[0], -n[1], -n[2]),
                                    )
                                )
                        for index in range(start + 1, end):
                            pt = data_seq[index]
                            separation = pt.separation
                            if separation < minimum:
                                minimum = separation
                            if touching_min != touching_min or separation < touching_min:
                                touching_min = separation
                            if isfin(separation):
                                imp = pt.impulse
                                if imp[0] or imp[1] or imp[2]:
                                    p = pt.position
                                    n = pt.normal
                                    out_append(
                                        (
                                            target_path,
                                            support_path,
                                            (p[0], p[1], p[2]),
                                            (-n[0], -n[1], -n[2]),
                                        )
                                    )
                else:
                    out_append = owner_pt.points.append
                    pt = data_seq[start]
                    minimum = pt.separation
                    touching_min = minimum
                    if minimum <= pt_threshold:
                        p = pt.position
                        n = pt.normal
                        out_append(
                            (
                                target_path,
                                support_path,
                                (p[0], p[1], p[2]),
                                (n[0], n[1], n[2]) if sign > 0 else (-n[0], -n[1], -n[2]),
                            )
                        )
                    for index in range(start + 1, end):
                        pt = data_seq[index]
                        separation = pt.separation
                        if separation < minimum:
                            minimum = separation
                        if touching_min != touching_min or separation < touching_min:
                            touching_min = separation
                        if separation <= pt_threshold:
                            p = pt.position
                            n = pt.normal
                            out_append(
                                (
                                    target_path,
                                    support_path,
                                    (p[0], p[1], p[2]),
                                    (n[0], n[1], n[2]) if sign > 0 else (-n[0], -n[1], -n[2]),
                                )
                            )
                for owner, names, threshold, entities in pair_targets:
                    if not owner._paused and touching_min <= threshold:
                        owner.pairs.add(names)
                        owner._record_pair_contact(names, minimum)
                        if entities:
                            owner._record_robot_contact(names, entities)
            else:
                if pair_targets:
                    minimum = data_seq[start].separation
                    touching_min = minimum
                    for index in range(start + 1, end):
                        separation = data_seq[index].separation
                        if separation < minimum:
                            minimum = separation
                        if touching_min != touching_min or separation < touching_min:
                            touching_min = separation
                    for owner, names, threshold, entities in pair_targets:
                        if not owner._paused and touching_min <= threshold:
                            owner.pairs.add(names)
                            owner._record_pair_contact(names, minimum)
                            if entities:
                                owner._record_robot_contact(names, entities)
                for (
                    owner,
                    sign,
                    loaded_only,
                    threshold,
                    target_path,
                    support_path,
                ) in point_targets:
                    if owner._paused:
                        continue
                    out = owner.points
                    if loaded_only:
                        if sign > 0:
                            for index in range(start, end):
                                pt = data_seq[index]
                                if isfin(pt.separation):
                                    imp = pt.impulse
                                    if imp[0] or imp[1] or imp[2]:
                                        p = pt.position
                                        n = pt.normal
                                        out.append(
                                            (
                                                target_path,
                                                support_path,
                                                (p[0], p[1], p[2]),
                                                (n[0], n[1], n[2]),
                                            )
                                        )
                        else:
                            for index in range(start, end):
                                pt = data_seq[index]
                                if isfin(pt.separation):
                                    imp = pt.impulse
                                    if imp[0] or imp[1] or imp[2]:
                                        p = pt.position
                                        n = pt.normal
                                        out.append(
                                            (
                                                target_path,
                                                support_path,
                                                (p[0], p[1], p[2]),
                                                (-n[0], -n[1], -n[2]),
                                            )
                                        )
                    else:
                        if sign > 0:
                            for index in range(start, end):
                                pt = data_seq[index]
                                if pt.separation <= threshold:
                                    p = pt.position
                                    n = pt.normal
                                    out.append(
                                        (
                                            target_path,
                                            support_path,
                                            (p[0], p[1], p[2]),
                                            (n[0], n[1], n[2]),
                                        )
                                    )
                        else:
                            for index in range(start, end):
                                pt = data_seq[index]
                                if pt.separation <= threshold:
                                    p = pt.position
                                    n = pt.normal
                                    out.append(
                                        (
                                            target_path,
                                            support_path,
                                            (p[0], p[1], p[2]),
                                            (-n[0], -n[1], -n[2]),
                                        )
                                    )


PANDA_CONTACT_LINKS = ("panda_leftfinger", "panda_rightfinger")


def hand_contact_count(robot_state):
    """Number of leading sensor filters occupied by the robot's actual hand links."""
    return len((robot_state or {}).get("contact_link_names", PANDA_CONTACT_LINKS))


def _engagement_force(groups):
    # Multiple links on one finger are not two independent grasping digits.
    # This is contact engagement only, not a claim of force closure or stable holding.
    # Generalize Panda's min(left, right) to any two distinct anatomical groups.
    peaks = sorted(groups.values(), reverse=True)
    return peaks[1] if len(peaks) >= 2 else 0.0


def measure_hand_contacts(vectors, net_vector, robot_state=None, *, robot_filter_count=0):
    """Decode actual sensor filters without treating extra fingers as table supports.

    Hand filters come first, followed by named supports and optional other robot
    bodies. Panda retains its historical fields. Dexterous hands expose real link
    names instead of manufacturing left/right finger measurements.
    """
    robot = robot_state or {}
    names = tuple(robot.get("contact_link_names", PANDA_CONTACT_LINKS))
    if len(names) != len(set(names)) or len(vectors) < len(names) + robot_filter_count:
        raise ValueError("contact filters do not match the declared hand links")
    forces = [hypot(*value) for value in vectors[: len(names)]]
    if names == PANDA_CONTACT_LINKS:
        result = {
            "left_finger_n": forces[0],
            "right_finger_n": forces[1],
            "net_contact_n": hypot(*net_vector),
        }
    else:
        groups = robot.get("contact_link_groups", {})
        if not names or any(name not in groups for name in names):
            raise ValueError("dexterous contact links require explicit semantic groups")
        group_forces = {}
        for name, force in zip(names, forces, strict=True):
            group = groups[name]
            group_forces[group] = max(group_forces.get(group, 0.0), force)
        result = {
            "by_link_n": dict(zip(names, forces, strict=True)),
            "by_link_force_w": {
                name: list(vector)
                for name, vector in zip(names, vectors[: len(names)], strict=True)
            },
            "by_group_n": group_forces,
            "hand_n": sum(forces),
            "hand_max_n": max(forces, default=0.0),
            "engagement_n": _engagement_force(group_forces),
            "net_contact_n": hypot(*net_vector),
        }
    if robot_filter_count:
        result["robot_n"] = sum(forces) + sum(
            hypot(*force) for force in vectors[-robot_filter_count:]
        )
    return result


def contact_engagement_n(contact):
    if contact is None:
        return 0.0
    if "engagement_n" in contact:
        return contact["engagement_n"]
    return min(contact.get("left_finger_n", 0.0), contact.get("right_finger_n", 0.0))


def contact_source(contact):
    return (
        "multi_link_contact"
        if contact is not None and "by_link_n" in contact
        else "bilateral_contact"
    )


def merge_hand_contacts(own, part):
    """Aggregate a body's graspable attachment while retaining its own support force."""
    if "by_link_n" not in own and "by_link_n" not in part:
        return {
            **own,
            **{
                key: own.get(key, 0.0) + part.get(key, 0.0)
                for key in ("left_finger_n", "right_finger_n", "robot_n")
            },
        }
    if "by_link_n" not in own or "by_link_n" not in part:
        raise ValueError("cannot merge contact observations from different hand models")
    links = {
        name: own["by_link_n"].get(name, 0.0) + part["by_link_n"].get(name, 0.0)
        for name in own["by_link_n"] | part["by_link_n"]
    }
    groups = {
        name: own["by_group_n"].get(name, 0.0) + part["by_group_n"].get(name, 0.0)
        for name in own["by_group_n"] | part["by_group_n"]
    }
    return {
        **own,
        "by_link_n": links,
        "by_link_force_w": {
            name: [
                own["by_link_force_w"].get(name, (0, 0, 0))[i]
                + part["by_link_force_w"].get(name, (0, 0, 0))[i]
                for i in range(3)
            ]
            for name in links
        },
        "by_group_n": groups,
        "hand_n": sum(links.values()),
        "hand_max_n": max(links.values(), default=0.0),
        "engagement_n": _engagement_force(groups),
        "robot_n": own.get("robot_n", own["hand_n"]) + part.get("robot_n", part["hand_n"]),
    }


class ContactPairs:
    def __init__(
        self,
        stage,
        *,
        entity_paths=None,
        robot_paths=(),
        namespace=None,
        tracked_paths=None,
        point_pairs=(),
        loaded_point_paths=(),
        movable_paths=None,
        motion_reader=None,
        static_paths=(),
    ):
        self.stage = stage
        self.namespace = namespace
        self._env_prefix = (namespace + "/") if namespace else None
        self._env_root = (namespace.rsplit("/", 1)[0] + "/") if namespace else None
        self.point_pairs = tuple(point_pairs)
        loaded_point_paths = tuple(loaded_point_paths)
        self.loaded_point_paths = tuple(path + "/" for path in loaded_point_paths)
        self.tracked_paths = (
            None
            if tracked_paths is None
            else (
                *tracked_paths,
                *(target for target, _ in self.point_pairs),
                *loaded_point_paths,
            )
        )
        self.subscription = None
        self._dispatcher = None
        self._point_subscription = None
        self._native_reader = None
        self._point_directions = {}
        self.points = []
        self.pairs = set()
        self.colliders = {}
        self._pair_details = {}
        self._contact_lost_type = None
        self.entity_paths = dict(entity_paths or {})
        self.robot_paths = tuple(robot_paths)
        self.movable_paths = dict(movable_paths or {})
        self.motion_reader = motion_reader
        self.static_paths = tuple(static_paths)
        self._moving_tools = {}
        self._paused = False
        self.robot_indirect_contacts = {}
        self._indirect_snapshot = None
        self.robot_contacts = {}
        self.pair_history = {}
        self.time_s = 0.0
        self._sorted_pair_set = set()
        self._sorted_pairs = []

    def bind(self):
        from omni.physx import get_physx_simulation_interface
        from omni.physx.bindings._physx import ContactEventType

        self._contact_lost_type = ContactEventType.CONTACT_LOST
        interface = get_physx_simulation_interface()
        module_name = __package__ + "._contact_reader"
        try:
            native = import_module(module_name)
        except ModuleNotFoundError as exc:
            if exc.name != module_name:
                raise
            native = None
        api = getattr(native, "CONTACT_READER_API", None)
        if api == 3 or (api == 2 and not self.movable_paths):
            reader = native.Reader()
            try:
                reader.subscribe()
                self._native_reader = reader
                if self.point_pairs or self.loaded_point_paths:
                    self._bind_stage_dispatcher(interface, fallback=self._receive_points)
            except BaseException:
                self._native_reader = None
                reader.close()
                raise
            self.subscription = reader
            return
        if native is not None:
            warn(
                "Rebuild the native contact reader for this checkout. Using Python contact reports.",
                RuntimeWarning,
                stacklevel=2,
            )
        self._bind_stage_dispatcher(interface, fallback=self._receive)

    def _bind_stage_dispatcher(self, interface, *, fallback):
        try:
            dispatcher = _STAGE_DISPATCHERS.get(self.stage)
        except TypeError:
            sub = interface.subscribe_contact_report_events(fallback)
            if self._native_reader is not None:
                self._point_subscription = sub
            else:
                self.subscription = sub
            return
        if dispatcher is None:
            dispatcher = _StageContactDispatcher(self._contact_lost_type)
        dispatcher.register(self, interface)
        _STAGE_DISPATCHERS[self.stage] = self._dispatcher = dispatcher
        if self._native_reader is not None:
            self._point_subscription = dispatcher.subscription
        else:
            self.subscription = dispatcher.subscription

    def begin_step(self, time_s=0.0):
        if self._paused:
            return
        # Flush the complete previous physics step, including contacts that no
        # controller/render snapshot read. Never merge edges across timestamps.
        self._record_indirect_contacts()
        if self._native_reader is not None:
            self._accumulate_native()
            self._native_reader.begin_step()
        self.pairs.clear()
        self.points.clear()
        self.time_s = time_s

    @contextmanager
    def paused(self):
        """Ignore speculative physics while preserving genuine episode evidence.

        Flush pending native reports before pausing. Native callbacks must be
        disabled at their source: begin_step alone does not drain that buffer.
        Keep current pairs too, since non-reset worlds restore their old pose.
        """
        if self._paused:
            yield
            return
        self._record_indirect_contacts()
        if self._native_reader is not None:
            self._accumulate_native()
            self._native_reader.set_recording(False)
        self._paused = True
        try:
            yield
        finally:
            if self._native_reader is not None:
                self._native_reader.set_recording(True)
            self._paused = False

    def reset_history(self):
        if self._native_reader is not None:
            self._native_reader.reset_history()
        if self._dispatcher is not None:
            self._dispatcher.clear_cache()
        self.colliders.clear()
        self._pair_details.clear()
        self._point_directions.clear()
        self.pairs.clear()
        self.points.clear()
        self.robot_contacts.clear()
        self.robot_indirect_contacts.clear()
        self._moving_tools.clear()
        self._indirect_snapshot = None
        self.pair_history.clear()
        self._sorted_pair_set.clear()
        self._sorted_pairs.clear()
        self.time_s = 0.0

    def _record_robot_contact(self, names, entities):
        for entity in entities:
            record = self.robot_contacts.get(entity)
            if record is None:
                self.robot_contacts[entity] = dict(
                    first_time_s=self.time_s,
                    last_time_s=self.time_s,
                    physics_steps=1,
                    last_pair=list(names),
                )
            else:
                if record["last_time_s"] != self.time_s:
                    record["physics_steps"] += 1
                record.update(last_time_s=self.time_s, last_pair=list(names))

    def get_robot_contacts(self):
        if self._native_reader is not None:
            self._accumulate_native()
            return self._native_reader.robot_history()
        return copy.deepcopy(self.robot_contacts)

    def _record_indirect_contacts(self):
        if self._paused or not self.movable_paths:
            return
        from rbench.env.scene.contact_chains import robot_contact_chains

        pairs = self.get_pairs()
        snapshot = (self.time_s, tuple(tuple(pair) for pair in pairs))
        if snapshot == self._indirect_snapshot:
            return
        self._indirect_snapshot = snapshot
        chains = robot_contact_chains(
            pairs, self.entity_paths, self.robot_paths, self.movable_paths
        )
        if self.motion_reader is not None:
            # Previously robot-driven bodies remain causal sources after release.
            # Evaluate impact before retiring a body: the impact itself may stop it.
            delayed = robot_contact_chains(
                pairs,
                self.entity_paths,
                (),
                self.movable_paths,
                sources={name: record["via"] for name, record in self._moving_tools.items()},
            )
            for name, via in delayed.items():
                chains.setdefault(name, via)
            self._track_moving_tools(pairs, delayed)
        for entity, via in chains.items():
            record = self.robot_indirect_contacts.get(entity)
            if record is None:
                record = self.robot_indirect_contacts[entity] = dict(
                    first_time_s=self.time_s,
                    last_time_s=self.time_s,
                    physics_steps=1,
                )
            elif record["last_time_s"] != self.time_s:
                record["physics_steps"] += 1
            record.update(last_time_s=self.time_s, via_entity_id=via[0], via_entity_ids=list(via))

    def _track_moving_tools(self, pairs, delayed):
        from rbench.env.scene.contact_chains import below, robot_contact_chains

        driven = robot_contact_chains(
            pairs, self.entity_paths, self.robot_paths, self.movable_paths, include_direct=True
        )
        reached = {**delayed, **driven}
        for name in set(reached) | set(self._moving_tools):
            state = self.motion_reader(name)
            linear = state.get("velocity", ())
            angular = state.get("angular_velocity", ())
            valid = len(linear) == len(angular) == 3 and all(
                isfinite(v) for v in (*linear, *angular)
            )
            moving = valid and (hypot(*linear) > 0.001 or hypot(*angular) > 0.01)
            if name in reached and (moving or state.get("grasped") is True):
                via = tuple(reached[name])
                if name not in via:
                    via += (name,)
                self._moving_tools[name] = dict(via=via, rest_since=None)
            record = self._moving_tools.get(name)
            if record is None:
                continue
            root = self.movable_paths[name]
            supported = any(
                (below(a, root) and any(below(b, fixed) for fixed in self.static_paths))
                or (below(b, root) and any(below(a, fixed) for fixed in self.static_paths))
                for a, b in pairs
            )
            # A flight apex, missing measurement, or brief wall bounce cannot
            # clear provenance. Require 0.1 s of released, supported low motion.
            if (
                valid
                and not moving
                and supported
                and name not in driven
                and not state.get("grasped")
            ):
                if record["rest_since"] is None:
                    record["rest_since"] = self.time_s
                elif self.time_s - record["rest_since"] >= 0.1:
                    del self._moving_tools[name]
            else:
                record["rest_since"] = None

    def get_robot_indirect_contacts(self):
        self._record_indirect_contacts()
        return copy.deepcopy(self.robot_indirect_contacts)

    def get_pair_history(self):
        """Retain brief contacts between recorded states, including mechanisms."""
        if self._native_reader is not None:
            self._accumulate_native()
            return self._native_reader.pair_history()
        # History records contain scalar measurements and one mutable path list.
        return [
            {**self.pair_history[pair], "pair": list(pair)} for pair in sorted(self.pair_history)
        ]

    def _record_pair_contact(self, pair, separation):
        record = self.pair_history.get(pair)
        if record is None:
            self.pair_history[pair] = dict(
                pair=list(pair),
                first_time_s=self.time_s,
                last_time_s=self.time_s,
                physics_steps=1,
                min_separation_m=float(separation),
            )
        else:
            if record["last_time_s"] != self.time_s:
                record["physics_steps"] += 1
            record["last_time_s"] = self.time_s
            record["min_separation_m"] = min(record["min_separation_m"], float(separation))

    def _receive(self, headers, data):
        if self._paused:
            return
        if not hasattr(data, "__getitem__"):
            data = tuple(data)
        if self.point_pairs or self.loaded_point_paths:
            self._receive_points(headers, data)
        for header in headers:
            key = (header.collider0, header.collider1)
            details = self._pair_details.get(key)
            if details is not None and not (details[1] == details[1]):
                continue
            # Removed/disabled shapes can emit LOST with null collider handles.
            # Such events carry no current contact; do not dereference their paths.
            count = header.num_contact_data
            if count == 0 or (
                self._contact_lost_type is not None
                and getattr(header, "type", None) == self._contact_lost_type
            ):
                continue
            if details is None:
                details = self._pair_details[key] = self._describe_pair(key)
            names, threshold, entities = details
            if not (threshold == threshold):
                continue
            start = header.contact_data_offset
            minimum = data[start].separation
            touching = minimum <= threshold
            for index in range(start + 1, start + count):
                separation = data[index].separation
                if separation < minimum:
                    minimum = separation
                touching = touching or separation <= threshold
            if touching:
                self.pairs.add(names)
                self._record_pair_contact(names, minimum)
                if entities:
                    self._record_robot_contact(names, entities)

    def _point_selection_paths(self, a, b):
        if self.loaded_point_paths:
            if a.startswith(self.loaded_point_paths):
                return 1, True
            if b.startswith(self.loaded_point_paths):
                return -1, True
        for target, support in self.point_pairs:
            if a.startswith(target + "/") and b.startswith(support + "/"):
                return 1, False
            if b.startswith(target + "/") and a.startswith(support + "/"):
                return -1, False
        return 0, False

    def _point_selection(self, key):
        from pxr import PhysicsSchemaTools

        a, b = (str(PhysicsSchemaTools.intToSdfPath(handle)) + "/" for handle in key)
        return self._point_selection_paths(a, b)

    def _receive_points(self, headers, data):
        if self._paused:
            return
        # The recorded normal points from the support surface toward the selected body.
        isfin = isfinite
        out = self.points
        for header in headers:
            count = header.num_contact_data
            if not count or (
                self._contact_lost_type is not None
                and getattr(header, "type", None) == self._contact_lost_type
            ):
                continue
            key = header.collider0, header.collider1
            selection = self._point_directions.get(key)
            if selection is None:
                selection = self._point_directions[key] = self._point_selection(key)
            sign, loaded_only = selection
            if not sign:
                continue
            details = self._pair_details.get(key)
            if details is None:
                details = self._pair_details[key] = self._describe_pair(key)
            _, threshold, _ = details
            if loaded_only and not isfin(threshold):
                # The dispatcher marks pairs outside this environment with a NaN threshold.
                continue
            target, support = key if sign > 0 else key[::-1]
            target_path = self.colliders[target][0]
            support_path = self.colliders[support][0]
            start = header.contact_data_offset
            for index in range(start, start + count):
                point = data[index]
                if loaded_only:
                    # A solved impulse can carry load outside the proximity cutoff.
                    if not isfin(point.separation):
                        continue
                    imp = point.impulse
                    if not (imp[0] or imp[1] or imp[2]):
                        continue
                elif not (point.separation <= threshold):
                    continue
                p = point.position
                n = point.normal
                out.append(
                    (
                        target_path,
                        support_path,
                        (p[0], p[1], p[2]),
                        (n[0], n[1], n[2]) if sign > 0 else (-n[0], -n[1], -n[2]),
                    )
                )

    def _accumulate_native(self):
        try:
            self._native_reader.accumulate(self._describe_pair, self.time_s)
        except Exception as exc:
            raise RuntimeError("native contact report failed") from exc

    def _describe_resolved_pair(self, ordered, rest_distance):
        if self._env_prefix is not None:
            inside = (
                ordered[0].startswith(self._env_prefix),
                ordered[1].startswith(self._env_prefix),
            )
            if not (inside[0] or inside[1]) or (
                (not inside[0] and ordered[0].startswith(self._env_root))
                or (not inside[1] and ordered[1].startswith(self._env_root))
            ):
                return ordered, float("nan"), ()
        entities = ()
        is_robot = any(
            path == root or path.startswith(root + "/")
            for path in ordered
            for root in self.robot_paths
        )
        if (
            self.tracked_paths is not None
            and not is_robot
            and not any(
                path == root or path.startswith(root + "/")
                for path in ordered
                for root in self.tracked_paths
            )
        ):
            return ordered, float("nan"), ()
        if is_robot:
            entities = tuple(
                entity
                for entity, root in self.entity_paths.items()
                if any(path == root or path.startswith(root + "/") for path in ordered)
            )
        # Rest offsets define the solved contact distance; contactOffset does not.
        return ordered, max(0, rest_distance) + 0.0001, entities

    def _describe_pair(self, key):
        names = []
        rest_distance = 0.0
        for encoded in key:
            if encoded not in self.colliders:
                from pxr import PhysicsSchemaTools

                path = str(PhysicsSchemaTools.intToSdfPath(encoded))
                if not path:
                    raise ValueError("active contact report has an empty collider path")
                prim = self.stage.GetPrimAtPath(path)
                if not prim:
                    raise ValueError(f"active contact report has an invalid collider prim: {path}")
                offset = (
                    prim.GetAttribute("physxCollision:restOffset").Get()
                    if "PhysxCollisionAPI" in prim.GetAppliedSchemas()
                    else 0
                )
                self.colliders[encoded] = (path, offset or 0)
            path, offset = self.colliders[encoded]
            names.append(path)
            rest_distance += offset
        ordered = (names[0], names[1]) if names[0] <= names[1] else (names[1], names[0])
        return self._describe_resolved_pair(ordered, rest_distance)

    def get_pairs(self):
        if self._native_reader is not None:
            self._accumulate_native()
            return self._native_reader.current_pairs()
        if self.pairs != self._sorted_pair_set:
            self._sorted_pair_set = self.pairs.copy()
            self._sorted_pairs = sorted(self.pairs)
        return list(self._sorted_pairs)

    def close(self):
        if self._dispatcher is not None:
            self._dispatcher.unregister(self)
            if not self._dispatcher.owners:
                _STAGE_DISPATCHERS.pop(self.stage, None)
            self._dispatcher = None
        self._point_subscription = None
        self.subscription = None
        if self._native_reader is not None:
            self._native_reader.close()
            self._native_reader = None
        self._pair_details.clear()
        self._point_directions.clear()
        self.points.clear()
        self.pairs.clear()
        self.robot_contacts.clear()
        self.robot_indirect_contacts.clear()
        self._moving_tools.clear()
        self._indirect_snapshot = None
        self.pair_history.clear()
        self._sorted_pair_set.clear()
        self._sorted_pairs.clear()

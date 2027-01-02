import copy
import weakref
from contextlib import contextmanager
from importlib import import_module
from math import hypot, isfinite
from warnings import warn

from ruabench.core.state import local_prim_path

_STAGE_DISPATCHERS = weakref.WeakKeyDictionary()


def _local_pair(pair, namespace, prefix, root):
    """Keep contacts within this environment or between it and the shared stage."""
    belongs = False
    for path in pair:
        if path.startswith(prefix):
            belongs = True
        elif path.startswith(root):
            return None
    if belongs:
        return tuple(local_prim_path(path, namespace) for path in pair)
    return None


def _local_pairs(raw_pairs, namespace, cache, version):
    # The SDK publishes lists of immutable path tuples. Reuse only a matching snapshot.
    reusable = isinstance(raw_pairs, list)
    previous = cache.get(None)
    if reusable and previous is not None and previous[0] == namespace:
        if (version is not None and previous[3] == version) or raw_pairs == previous[1]:
            return list(previous[2])

    prefix = namespace + "/"
    root = namespace.rsplit("/", 1)[0] + "/"
    pairs = []
    snapshot = []
    for contact in raw_pairs:
        pair = tuple(contact)
        snapshot.append(pair)
        if pair not in cache:
            cache[pair] = _local_pair(pair, namespace, prefix, root)
        local = cache[pair]
        if local is not None:
            pairs.append(local)
    if reusable:
        cache[None] = (namespace, snapshot, tuple(pairs), version)
    else:
        cache.pop(None, None)
    return pairs


def local_contact_points(points, offset, namespace, cache=None):
    """Map contact positions and paths while preserving the original surface normals."""
    if not points:
        return []
    if cache is None:
        cache = {}
    x, y, z = offset
    result = []
    for target, support, point, normal in points:
        if namespace:
            if target not in cache:
                cache[target] = local_prim_path(target, namespace)
            if support not in cache:
                cache[support] = local_prim_path(support, namespace)
            target, support = cache[target], cache[support]
        result.append((target, support, (point[0] - x, point[1] - y, point[2] - z), normal))
    return result


def localize_contacts(state, offset, namespace, contact_pair_cache, pairs_ver=None):
    """Convert the contact fields of a fresh snapshot to one environment's namespace."""
    if not namespace and not any(offset):
        return
    if namespace and "robot_indirect_contact_history" in state and "contact_pair_history" in state:
        prefix = namespace + "/"
        root = namespace.rsplit("/", 1)[0] + "/"
        history = []
        for record in state["contact_pair_history"]:
            pair = record.get("pair", ())
            if len(pair) != 2 or not all(isinstance(path, str) for path in pair):
                continue
            local = _local_pair(pair, namespace, prefix, root)
            if local is not None:
                history.append({**record, "pair": list(local)})
        state["contact_pair_history"] = history

    cache = {} if contact_pair_cache is None else contact_pair_cache
    if "contact_points" in state:
        state["contact_points"] = local_contact_points(
            state["contact_points"], offset, namespace, cache
        )
    if namespace and "contact_pairs" in state:
        state["contact_pairs"] = _local_pairs(state["contact_pairs"], namespace, cache, pairs_ver)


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
            names, threshold, entities = details[:3]
            is_rob = details[3] if len(details) > 3 else bool(entities)
            if not (threshold == threshold):
                continue
            if owner._native_reader is None:
                pair_targets.append((owner, names, threshold, entities, is_rob))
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
                for owner, names, threshold, entities, is_rob in pair_targets:
                    if not owner._paused and touching_min <= threshold:
                        if is_rob:
                            owner._step_has_robot_contact = True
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
                for owner, names, threshold, entities, is_rob in pair_targets:
                    if not owner._paused and touching_min <= threshold:
                        if is_rob:
                            owner._step_has_robot_contact = True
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
                    for owner, names, threshold, entities, is_rob in pair_targets:
                        if not owner._paused and touching_min <= threshold:
                            if is_rob:
                                owner._step_has_robot_contact = True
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


def measure_sharpa_arm_contacts(vectors, net_vector, hand):
    """Preserve the authored thumb, palm, and opposition evidence for ARX5 tasks."""
    row = measure_hand_contacts(vectors, net_vector, hand)
    groups = hand["contact_link_groups"]
    totals = {}
    for link, force in row["by_link_n"].items():
        digit = groups[link]
        totals[digit] = totals.get(digit, 0.0) + force
    thumb = totals.get("thumb", 0.0)
    palm = totals.get("palm", 0.0)
    opposition = sum(totals.get(digit, 0.0) for digit in ("index", "middle", "ring", "pinky"))
    primary = max(thumb, palm if opposition > 0.1 else 0.0)
    row.update(
        left_finger_n=primary,
        right_finger_n=opposition,
        thumb_n=thumb,
        opposing_finger_n=opposition,
        palm_n=palm,
        hand_total_n=row["hand_n"],
        active_finger_count=sum(
            force > 0.05 for digit, force in row["by_group_n"].items() if digit != "palm"
        ),
        finger_forces_n=row["by_link_n"],
        engagement_n=min(primary, opposition),
    )
    return row


_DEXTEROUS_HAND_SPEC_CACHE = {}
_LAST_DEXTEROUS_SPEC = None


def dexterous_hand_spec(robot_state):
    """Return cached (names, link_groups, zero_by_link_n, zero_by_group_n) for a dexterous hand."""
    global _LAST_DEXTEROUS_SPEC
    robot = robot_state or {}
    raw_names = robot.get("contact_link_names", PANDA_CONTACT_LINKS)
    groups = robot.get("contact_link_groups", {})
    last = _LAST_DEXTEROUS_SPEC
    if last is not None and last[0] is raw_names and last[1] is groups:
        return last[2]
    names = tuple(raw_names)
    if len(names) != len(set(names)):
        raise ValueError("contact filters do not match the declared hand links")
    if not names or any(name not in groups for name in names):
        raise ValueError("dexterous contact links require explicit semantic groups")
    key = (names, tuple((name, groups[name]) for name in names))
    spec = _DEXTEROUS_HAND_SPEC_CACHE.get(key)
    if spec is None:
        link_groups = tuple(groups[name] for name in names)
        zero_by_link_n = dict.fromkeys(names, 0.0)
        zero_by_group_n = {}
        for group in link_groups:
            zero_by_group_n[group] = 0.0
        spec = (names, link_groups, zero_by_link_n, zero_by_group_n)
        if len(_DEXTEROUS_HAND_SPEC_CACHE) >= 64:
            _DEXTEROUS_HAND_SPEC_CACHE.clear()
        _DEXTEROUS_HAND_SPEC_CACHE[key] = spec
    _LAST_DEXTEROUS_SPEC = (raw_names, groups, spec)
    return spec


def zero_dexterous_hand_contacts(
    robot_state, net_contact_n=0.0, *, robot_filter_count=0, num_filters=None
):
    """Build a zero-hand dexterous contact dict from cached templates with fresh vector lists."""
    names, _, zero_by_link_n, zero_by_group_n = dexterous_hand_spec(robot_state)
    if num_filters is not None and num_filters < len(names) + robot_filter_count:
        raise ValueError("contact filters do not match the declared hand links")
    result = {
        "by_link_n": zero_by_link_n.copy(),
        "by_link_force_w": {name: [0.0, 0.0, 0.0] for name in names},
        "by_group_n": zero_by_group_n.copy(),
        "hand_n": 0.0,
        "hand_max_n": 0.0,
        "engagement_n": 0.0,
        "net_contact_n": float(net_contact_n),
    }
    if robot_filter_count:
        result["robot_n"] = 0.0
    return result


def measure_dexterous_hand_contacts_np(
    row_mat, norms_row, net_contact_n, robot_state, *, robot_filter_count=0
):
    """Decode dexterous contacts directly from precomputed NumPy rows without full tolist()."""
    names, link_groups, zero_by_link_n, zero_by_group_n = dexterous_hand_spec(robot_state)
    n_hand = len(names)
    n_cols = len(norms_row)
    if n_cols < n_hand + robot_filter_count:
        raise ValueError("contact filters do not match the declared hand links")
    by_link_n = zero_by_link_n.copy()
    by_link_force_w = {name: [0.0, 0.0, 0.0] for name in names}
    by_group_n = zero_by_group_n.copy()
    hand_n = 0.0
    hand_max_n = 0.0
    for i in range(n_hand):
        raw_f = norms_row[i]
        if raw_f:
            f = float(raw_f)
            name = names[i]
            by_link_n[name] = f
            v = row_mat[i]
            by_link_force_w[name] = [float(v[0]), float(v[1]), float(v[2])]
            hand_n += f
            if f > hand_max_n:
                hand_max_n = f
            grp = link_groups[i]
            if f > by_group_n[grp]:
                by_group_n[grp] = f
    if hand_max_n == 0.0 or len(by_group_n) < 2:
        engagement_n = 0.0
    else:
        top1 = 0.0
        top2 = 0.0
        for val in by_group_n.values():
            if val > top1:
                top2 = top1
                top1 = val
            elif val > top2:
                top2 = val
        engagement_n = top2
    result = {
        "by_link_n": by_link_n,
        "by_link_force_w": by_link_force_w,
        "by_group_n": by_group_n,
        "hand_n": hand_n,
        "hand_max_n": hand_max_n,
        "engagement_n": engagement_n,
        "net_contact_n": float(net_contact_n),
    }
    if robot_filter_count:
        extra = 0.0
        for i in range(n_cols - robot_filter_count, n_cols):
            val = norms_row[i]
            if val:
                extra += float(val)
        result["robot_n"] = hand_n + extra
    return result


def measure_sharpa_arm_contacts_np(row_mat, norms_row, channels, net_contact_n, hand):
    """Decode per-arm Sharpa contacts directly from precomputed NumPy rows without full tolist()."""
    names, link_groups, zero_by_link_n, zero_by_group_n = dexterous_hand_spec(hand)
    n_hand = len(names)
    if len(channels) < n_hand:
        raise ValueError("contact filters do not match the declared hand links")
    by_link_n = zero_by_link_n.copy()
    by_link_force_w = {name: [0.0, 0.0, 0.0] for name in names}
    by_group_n = zero_by_group_n.copy()
    totals = zero_by_group_n.copy()
    hand_n = 0.0
    hand_max_n = 0.0
    for i in range(n_hand):
        ch = channels[i]
        raw_f = norms_row[ch]
        if raw_f:
            f = float(raw_f)
            name = names[i]
            by_link_n[name] = f
            v = row_mat[ch]
            by_link_force_w[name] = [float(v[0]), float(v[1]), float(v[2])]
            hand_n += f
            if f > hand_max_n:
                hand_max_n = f
            grp = link_groups[i]
            totals[grp] += f
            if f > by_group_n[grp]:
                by_group_n[grp] = f
    thumb = totals.get("thumb", 0.0)
    palm = totals.get("palm", 0.0)
    opposition = (
        totals.get("index", 0.0)
        + totals.get("middle", 0.0)
        + totals.get("ring", 0.0)
        + totals.get("pinky", 0.0)
    )
    primary = max(thumb, palm if opposition > 0.1 else 0.0)
    active_finger_count = sum(
        force > 0.05 for digit, force in by_group_n.items() if digit != "palm"
    )
    return {
        "by_link_n": by_link_n,
        "by_link_force_w": by_link_force_w,
        "by_group_n": by_group_n,
        "hand_n": hand_n,
        "hand_max_n": hand_max_n,
        "engagement_n": min(primary, opposition),
        "net_contact_n": float(net_contact_n),
        "left_finger_n": primary,
        "right_finger_n": opposition,
        "thumb_n": thumb,
        "opposing_finger_n": opposition,
        "palm_n": palm,
        "hand_total_n": hand_n,
        "active_finger_count": active_finger_count,
        "finger_forces_n": by_link_n,
    }


GRASP_ENGAGEMENT_THRESHOLD_N = 0.1


def contact_engagement_n(contact):
    if contact is None:
        return 0.0
    if "engagement_n" in contact:
        return contact["engagement_n"]
    return min(contact.get("left_finger_n", 0.0), contact.get("right_finger_n", 0.0))


def is_contact_grasped(contact):
    """Unified contact-based grasp engagement check shared by snapshots and 200Hz substeps."""
    return contact is not None and contact_engagement_n(contact) > GRASP_ENGAGEMENT_THRESHOLD_N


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
        substep_motion_reader=None,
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
        self._robot_prefixes = tuple(p + "/" for p in self.robot_paths)
        self._robot_path_cache = {}
        self.movable_paths = dict(movable_paths or {})
        self._entity_or_movable_paths = tuple(
            dict.fromkeys((*self.entity_paths.values(), *self.movable_paths.values()))
        )
        self._entity_or_movable_prefixes = tuple(p + "/" for p in self._entity_or_movable_paths)
        self._entity_or_movable_cache = {}
        self.motion_reader = motion_reader
        self.substep_motion_reader = substep_motion_reader
        self.static_paths = tuple(static_paths)
        self._moving_tools = {}
        self._step_has_robot_contact = False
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
        module_name = "ruabench_native._contact_reader"
        try:
            native = import_module(module_name)
        except ModuleNotFoundError as exc:
            if exc.name not in {"ruabench_native", module_name}:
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
        if self._native_reader is not None:
            self._accumulate_native()
        self._record_indirect_contacts(_native_accumulated=True)
        if self._native_reader is not None:
            self._native_reader.begin_step()
        self.pairs.clear()
        self.points.clear()
        self._step_has_robot_contact = False
        self.time_s = time_s

    def advance_substep(self, next_time_s, *, dt=None):
        """Flush and clear the finished 200Hz substep without merging edges across timestamps."""
        if self._paused:
            return
        if self._native_reader is not None:
            self._accumulate_native()
        self._record_indirect_contacts(substep_dt=dt, _native_accumulated=True)
        if self._native_reader is not None:
            self._native_reader.begin_step()
        self.pairs.clear()
        self.points.clear()
        self._step_has_robot_contact = False
        self.time_s = next_time_s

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
        if self._native_reader is not None:
            self._accumulate_native()
        self._record_indirect_contacts(_native_accumulated=True)
        if self._native_reader is not None:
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
        self._robot_path_cache.clear()
        self._entity_or_movable_cache.clear()
        self.pairs.clear()
        self.points.clear()
        self.robot_contacts.clear()
        self.robot_indirect_contacts.clear()
        self._moving_tools.clear()
        self._step_has_robot_contact = False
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
        return copy.deepcopy(self.robot_contacts) if self.robot_contacts else {}

    def _has_robot_pair(self, pairs):
        rpaths = self.robot_paths
        if not rpaths or not pairs:
            return False
        cache = getattr(self, "_robot_path_cache", None)
        if cache is None:
            cache = self._robot_path_cache = {}
        rprefs = getattr(self, "_robot_prefixes", None)
        if rprefs is None:
            rprefs = self._robot_prefixes = tuple(p + "/" for p in rpaths)
        em_cache = getattr(self, "_entity_or_movable_cache", None)
        if em_cache is None:
            em_cache = self._entity_or_movable_cache = {}
        em_paths = getattr(self, "_entity_or_movable_paths", None)
        if em_paths is None:
            em_paths = self._entity_or_movable_paths = tuple(
                dict.fromkeys((*self.entity_paths.values(), *self.movable_paths.values()))
            )
            self._entity_or_movable_prefixes = tuple(p + "/" for p in em_paths)
        em_prefs = self._entity_or_movable_prefixes
        if not em_paths:
            return False
        for a, b in pairs:
            hit_a = cache.get(a)
            if hit_a is None:
                hit_a = any(a == rp or a.startswith(rpre) for rp, rpre in zip(rpaths, rprefs))
                cache[a] = hit_a
            hit_b = cache.get(b)
            if hit_b is None:
                hit_b = any(b == rp or b.startswith(rpre) for rp, rpre in zip(rpaths, rprefs))
                cache[b] = hit_b
            if hit_a == hit_b:
                continue
            other = b if hit_a else a
            is_em = em_cache.get(other)
            if is_em is None:
                is_em = any(
                    other == ep or other.startswith(epre) for ep, epre in zip(em_paths, em_prefs)
                )
                em_cache[other] = is_em
            if is_em:
                return True
        return False

    def _record_indirect_contacts(self, *, substep_dt=None, _native_accumulated=False):
        if self._paused or not self.movable_paths:
            return
        # Fast path: when no previously robot-driven tools are active and no pair in this
        # physics step touches any robot prim, no indirect chain or driven tool can exist.
        if self._native_reader is not None:
            if not _native_accumulated:
                self._accumulate_native()
            pairs = self._native_reader.current_pairs()
            if not pairs and not self._moving_tools:
                return
            has_robot = self._has_robot_pair(pairs)
            if not has_robot and not self._moving_tools:
                return
        else:
            if not self._moving_tools:
                if not self.pairs or not self._has_robot_pair(self.pairs):
                    return
                has_robot = True
                pairs = self.get_pairs()
            else:
                pairs = self.get_pairs()
                has_robot = self._has_robot_pair(pairs)
        from ruabench.env.scene.physics.contact_chains import robot_contact_chains

        snapshot = (self.time_s, tuple(tuple(pair) for pair in pairs))
        if snapshot == self._indirect_snapshot:
            return
        self._indirect_snapshot = snapshot
        chains = (
            robot_contact_chains(pairs, self.entity_paths, self.robot_paths, self.movable_paths)
            if has_robot
            else {}
        )
        if self.motion_reader is not None:
            # Previously robot-driven bodies remain causal sources after release.
            # Evaluate impact before retiring a body: the impact itself may stop it.
            delayed = (
                robot_contact_chains(
                    pairs,
                    self.entity_paths,
                    (),
                    self.movable_paths,
                    sources={name: record["via"] for name, record in self._moving_tools.items()},
                )
                if self._moving_tools
                else {}
            )
            for name, via in delayed.items():
                chains.setdefault(name, via)
            self._track_moving_tools(
                pairs, delayed, substep_dt=substep_dt, has_robot_pair=has_robot
            )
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

    def _track_moving_tools(self, pairs, delayed, *, substep_dt=None, has_robot_pair=True):
        from ruabench.env.scene.physics.contact_chains import below, robot_contact_chains

        driven = (
            robot_contact_chains(
                pairs, self.entity_paths, self.robot_paths, self.movable_paths, include_direct=True
            )
            if has_robot_pair
            else {}
        )
        reached = {**delayed, **driven}
        for name in set(reached) | set(self._moving_tools):
            if substep_dt is not None and self.substep_motion_reader is not None:
                state = self.substep_motion_reader(name, substep_dt)
            else:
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
        return copy.deepcopy(self.robot_indirect_contacts) if self.robot_indirect_contacts else {}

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
            t = self.time_s
            if record["last_time_s"] != t:
                record["physics_steps"] += 1
                record["last_time_s"] = t
            if separation < record["min_separation_m"]:
                record["min_separation_m"] = float(separation)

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
            names, threshold, entities = details[:3]
            is_rob = details[3] if len(details) > 3 else bool(entities)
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
                if is_rob:
                    self._step_has_robot_contact = True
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
            threshold = details[1]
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
                return ordered, float("nan"), (), False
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
            return ordered, float("nan"), (), False
        if is_robot:
            entities = tuple(
                entity
                for entity, root in self.entity_paths.items()
                if any(path == root or path.startswith(root + "/") for path in ordered)
            )
        # Rest offsets define the solved contact distance; contactOffset does not.
        return ordered, max(0, rest_distance) + 0.0001, entities, is_robot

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
            self._sorted_pairs_ver = getattr(self, "_sorted_pairs_ver", 0) + 1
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
        self._robot_path_cache.clear()
        self._entity_or_movable_cache.clear()
        self.points.clear()
        self.pairs.clear()
        self.robot_contacts.clear()
        self.robot_indirect_contacts.clear()
        self._moving_tools.clear()
        self._step_has_robot_contact = False
        self._indirect_snapshot = None
        self.pair_history.clear()
        self._sorted_pair_set.clear()
        self._sorted_pairs.clear()

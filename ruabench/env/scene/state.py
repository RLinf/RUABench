"""Entity state, contact attribution, and scene ray queries."""

import math
import os
import sys

from ruabench.core.state import local_prim_path, set_arm_contact_evidence
from ruabench.env.scene.objects import SceneObject, translate_entity_state
from ruabench.env.scene.physics.contacts import (
    contact_source,
    is_contact_grasped,
    merge_hand_contacts,
)


class _LazyRays(dict):
    """Lazily evaluates PhysX rays on demand while preserving full dict semantics."""

    __slots__ = ("_pending", "_eval", "_post")

    def __init__(self, keys, evaluator):
        super().__init__()
        self._pending = set(keys)
        self._eval = evaluator
        self._post = None

    def set_postprocess(self, fn):
        self._post = fn
        for val in super().values():
            fn(val)

    def __getitem__(self, key):
        if key in self._pending:
            self._pending.remove(key)
            val = self._eval(key)
            if self._post is not None:
                self._post(val)
            super().__setitem__(key, val)
            return val
        return super().__getitem__(key)

    def get(self, key, default=None):
        if key in self._pending:
            return self[key]
        return super().get(key, default)

    def __contains__(self, key):
        return key in self._pending or super().__contains__(key)

    def __len__(self):
        return len(self._pending) + super().__len__()

    def __bool__(self):
        return bool(self._pending) or super().__len__() > 0

    def _materialize(self):
        if self._pending:
            for k in tuple(self._pending):
                self[k]

    def keys(self):
        self._materialize()
        return super().keys()

    def values(self):
        self._materialize()
        return super().values()

    def items(self):
        self._materialize()
        return super().items()

    def __iter__(self):
        self._materialize()
        return super().__iter__()

    def copy(self):
        self._materialize()
        return dict(self)

    def __eq__(self, other):
        self._materialize()
        return super().__eq__(other)

    def __repr__(self):
        self._materialize()
        return super().__repr__()


def localize_rays(rays, offset, namespace):
    """Localize cached and future ray hits without forcing a physics query."""
    if not rays:
        return
    has_offset = any(offset)
    if not namespace and not has_offset:
        return

    def localize_ray(ray):
        if namespace:
            ray["collision_path"] = local_prim_path(ray["collision_path"], namespace)
        if has_offset:
            x, y, z = offset
            for key in ("position", "origin"):
                p = ray[key]
                ray[key] = [p[0] - x, p[1] - y, p[2] - z]

    if hasattr(rays, "set_postprocess"):
        rays.set_postprocess(localize_ray)
    else:
        for ray in rays.values():
            localize_ray(ray)


def contact_forces_by_robot(forces, net, filters, robot_paths):
    """Map sensor columns to robot identities; absent body filters add no force."""
    indices = {path: i for i, path in enumerate(filters)}
    result = {}
    for name, paths in robot_paths.items():
        fingers = paths["finger"]
        if len(fingers) != 2 or any(path not in indices for path in fingers):
            raise ValueError("both fingers must have explicit measured contact filters")
        left, right = (math.hypot(*forces[indices[path]]) for path in fingers)
        body = sum(math.hypot(*forces[indices[path]]) for path in paths["body"] if path in indices)
        result[name] = {
            "left_finger_n": left,
            "right_finger_n": right,
            "robot_n": left + right + body,
            "net_contact_n": net,
        }
    return result


class SceneStateReads:
    def _robot_contacts(self, obj, state):
        """Attribute measured contacts without combining fingers from different arms."""
        if obj.contact is None:
            return
        from ruabench.env.scene.objects import shared_contact_rows

        index = obj.contact_index
        np_cache = getattr(obj.contact, "_ruabench_contact_np", None)
        if np_cache is not None:
            matrix, norm_rows, net_norms, indices = np_cache[:4]
            row = indices[index]
            forces = matrix[row]
            norms = norm_rows[row] if norm_rows is not None else None
            net = net_norms[row]
        else:
            rows = getattr(obj.contact, "_ruabench_state_cache", None)
            if rows is None:
                rows = shared_contact_rows(obj.contact)
                obj.contact._ruabench_state_cache = rows
            forces = rows[0][index][0]
            net = math.hypot(*rows[1][index][0])
            norm_cache = getattr(obj.contact, "_ruabench_contact_norms", None)
            norms = norm_cache[0][index] if norm_cache is not None else None
        compiled = getattr(obj, "_ruabench_robot_filter_indices", None)
        if compiled is None:
            idx_map = {p: i for i, p in enumerate(obj.contact.cfg.filter_prim_paths_expr)}
            compiled_list = []
            valid_compiled = True
            for rname, rpaths in self.robot_contact_paths_by_id.items():
                fingers = rpaths["finger"]
                if len(fingers) != 2 or any(p not in idx_map for p in fingers):
                    valid_compiled = False
                    break
                compiled_list.append(
                    (
                        rname,
                        idx_map[fingers[0]],
                        idx_map[fingers[1]],
                        tuple(idx_map[p] for p in rpaths["body"] if p in idx_map),
                    )
                )
            compiled = tuple(compiled_list) if valid_compiled else False
            obj._ruabench_robot_filter_indices = compiled
        if compiled:
            by_robot = {}
            any_robot = False
            for rname, li, ri, body_idxs in compiled:
                if norms is not None:
                    left_n = norms[li]
                    right_n = norms[ri]
                    body_n = 0.0
                    for bi in body_idxs:
                        body_n += norms[bi]
                else:
                    fl = forces[li]
                    fr = forces[ri]
                    left_n = math.hypot(fl[0], fl[1], fl[2])
                    right_n = math.hypot(fr[0], fr[1], fr[2])
                    body_n = 0.0
                    for bi in body_idxs:
                        fb = forces[bi]
                        body_n += math.hypot(fb[0], fb[1], fb[2])
                tot_r = left_n + right_n + body_n
                if tot_r > 0.0:
                    any_robot = True
                by_robot[rname] = {
                    "left_finger_n": left_n,
                    "right_finger_n": right_n,
                    "robot_n": tot_r,
                    "net_contact_n": net,
                }
            if not any_robot:
                state["contact_force_by_arm_n"] = by_robot
                state["arm_contact_force_n"] = {
                    rname: {"left_finger_n": 0.0, "right_finger_n": 0.0} for rname, *_ in compiled
                }
                state["grasped_by_arms"] = ()
                state["contact_force_by_robot"] = by_robot
                state["grasped_by"] = []
                state["grasped"] = False
                state["grasped_source"] = "bilateral_contact"
                state["contact_force_n"] = {
                    "left_finger_n": 0.0,
                    "right_finger_n": 0.0,
                    "robot_n": 0.0,
                    "net_contact_n": net,
                }
                return
        else:
            filters = list(obj.contact.cfg.filter_prim_paths_expr)
            by_robot = contact_forces_by_robot(forces, net, filters, self.robot_contact_paths_by_id)
        set_arm_contact_evidence(state, by_robot)
        state["contact_force_by_robot"] = by_robot
        state["grasped_by"] = list(state["grasped_by_arms"])
        state["grasped"] = bool(state["grasped_by"])
        state["grasped_source"] = "bilateral_contact"
        state["contact_force_n"] = {
            "left_finger_n": max(v["left_finger_n"] for v in by_robot.values()),
            "right_finger_n": max(v["right_finger_n"] for v in by_robot.values()),
            "robot_n": sum(v["robot_n"] for v in by_robot.values()),
            "net_contact_n": net,
        }

    @staticmethod
    def _apply_grasp_entity_contact(own, part, source):
        own_contact = own.get("contact_force_n")
        part_contact = part.get("contact_force_n")
        own["grasp_entity"] = source
        own["grasp_position"] = part.get("grasp_position", part["position"])
        own["own_contact_force_n"] = own_contact
        if own_contact is not None and part_contact is not None:
            own["jointed_part_contact_force_n"] = part_contact
            own["contact_force_n"] = merge_hand_contacts(own_contact, part_contact)
            own["grasped"] = own.get("grasped", False) or is_contact_grasped(part_contact)
            own["grasped_source"] = "jointed_part_" + contact_source(part_contact)

    def get_state(self, robot_state):
        states = {}
        has_joints = self.connections is not None and bool(self.connections.joints)
        for name, obj in self.objects.items():
            if obj.spec.role != "conveyor":
                # Object snapshots are already owned; do not copy every dict again.
                state = obj.get_state(robot_state)
                if obj.spec.role == "movable" and getattr(self, "robot_contact_paths_by_id", None):
                    self._robot_contacts(obj, state)
                state["role"] = obj.spec.role
                parameters = getattr(obj.spec, "parameters", None) or {}
                arm = parameters.get("grasp_arm_id")
                contact = state.get("contact_force_n")
                if arm and "grasped_by" not in state and contact is not None:
                    state["grasped_by"] = (
                        arm
                        if min(contact["left_finger_n"], contact["right_finger_n"]) > 0.1
                        else None
                    )
                if has_joints:
                    connections = self.connections.state(name)
                    if connections:
                        state["connections"] = connections
                states[name] = state
        for name, source in self.grasp_entities.items():
            self._apply_grasp_entity_contact(states[name], states[source], source)
        if self.state_reader is not None:
            self.state_reader(self, states, robot_state)
        return states

    def get_state_pair(self, robot_state, offset, *, _local_only_zero=False):
        refs = getattr(self, "_scene_obj_fn_refs3", None)
        if refs is None:
            from ruabench.env.scene.objects import (
                SceneObject,
                rotation_matrix,
                translate_entity_state,
            )

            refs = self._scene_obj_fn_refs3 = (
                SceneObject,
                translate_entity_state,
                rotation_matrix,
            )
        SceneObject, translate_entity_state, rotation_matrix = refs

        has_joints = self.connections is not None and bool(self.connections.joints)
        if self.state_reader is not None:
            world_entities = self.get_state(robot_state)
            local_entities = {
                name: translate_entity_state(entity, offset)
                for name, entity in world_entities.items()
            }
            return world_entities, local_entities
        has_robot_contacts = bool(getattr(self, "robot_contact_paths_by_id", None))
        grasp_special = (
            (set(self.grasp_entities.keys()) | set(self.grasp_entities.values()))
            if self.grasp_entities
            else ()
        )
        if has_robot_contacts or grasp_special:
            grasp_own_map = self.grasp_entities
            split_pack = self.__dict__.get("_dual_state_pair_split")
            if split_pack is None or split_pack[0] != len(self.objects):
                st_list = []
                dy_list = []
                for name, obj in self.objects.items():
                    if obj.spec.role == "conveyor":
                        continue
                    is_sc = obj.__class__ is SceneObject
                    arm = (getattr(obj.spec, "parameters", None) or {}).get("grasp_arm_id")
                    in_go = bool(grasp_own_map and name in grasp_own_map)
                    has_c0 = bool(has_joints and self.connections.state(name))
                    if (
                        is_sc
                        and obj.body is None
                        and obj.contact is None
                        and not in_go
                        and not has_c0
                    ):
                        st_list.append((name, obj))
                    else:
                        dy_list.append((name, obj, is_sc, arm))
                split_pack = self._dual_state_pair_split = (
                    len(self.objects),
                    tuple(st_list),
                    tuple(dy_list),
                )
                self._static_state_pair_tmpl = None
            _, static_entries, entries = split_pack
            st_tmpl = self.__dict__.get("_static_state_pair_tmpl")
            if (
                st_tmpl is not None
                and st_tmpl[0] == offset
                and all(o._visual_revision == rv for o, rv in st_tmpl[1])
            ):
                world_entities = dict(st_tmpl[2])
                local_entities = dict(st_tmpl[3])
            else:
                st_w = {}
                st_loc = {}
                revs = []
                for s_name, s_obj in static_entries:
                    w_s, l_s = s_obj.get_state_pair(robot_state, offset)
                    st_w[s_name] = w_s
                    st_loc[s_name] = l_s
                    revs.append((s_obj, s_obj._visual_revision))
                self._static_state_pair_tmpl = (offset, tuple(revs), st_w, st_loc)
                world_entities = dict(st_w)
                local_entities = dict(st_loc)
            for name, obj, is_scene_obj, arm in entries:
                conn = self.connections.state(name) if has_joints else None
                in_grasp_own = bool(grasp_own_map and name in grasp_own_map)
                needs_rc = (
                    has_robot_contacts and obj.spec.role == "movable" and obj.contact is not None
                )
                if is_scene_obj and not needs_rc:
                    w, loc = obj.get_state_pair(robot_state, offset)
                    if conn:
                        w = {**w, "connections": conn}
                        if not in_grasp_own:
                            loc = {**loc, "connections": dict(conn)}
                    elif in_grasp_own:
                        w = dict(w)
                    world_entities[name] = w
                    if not in_grasp_own:
                        local_entities[name] = loc
                else:
                    if is_scene_obj and needs_rc and obj.body is not None:
                        sc = obj.body.__dict__.get("_ruabench_state_cache")
                        cc = (
                            obj.contact.__dict__.get("_ruabench_state_cache")
                            if obj.contact is not None
                            else None
                        )
                        nc = (
                            obj.contact.__dict__.get("_ruabench_contact_norms")
                            if obj.contact is not None
                            else None
                        )
                        if sc is not None and cc is not None and nc is not None:
                            vis_rev = obj._visual_revision
                            pos_r = sc[0][obj.body_index]
                            vel_r = sc[1][obj.body_index]
                            quat_r = sc[2][obj.body_index]
                            c_vecs = cc[0][obj.contact_index][0]
                            c_net = nc[1][obj.contact_index]
                            rc_cached = obj.__dict__.get("_cached_rc_pair")
                            if (
                                rc_cached is not None
                                and rc_cached[0] == offset
                                and len(rc_cached) > 9
                                and rc_cached[9] == vis_rev
                                and rc_cached[8] == conn
                            ):
                                same_q = rc_cached[3] is quat_r or rc_cached[3] == quat_r
                                same_c = rc_cached[4] == c_net and (
                                    rc_cached[5] is c_vecs or rc_cached[5] == c_vecs
                                )
                                if (
                                    same_q
                                    and same_c
                                    and (rc_cached[1] is pos_r or rc_cached[1] == pos_r)
                                    and (rc_cached[2] is vel_r or rc_cached[2] == vel_r)
                                ):
                                    world_entities[name] = (
                                        dict(rc_cached[6]) if in_grasp_own else rc_cached[6]
                                    )
                                    if not in_grasp_own:
                                        local_entities[name] = rc_cached[7]
                                    continue
                                compiled_rc = obj.__dict__.get("_ruabench_robot_filter_indices")
                                single_s = obj.__dict__.get("_compiled_support_single")
                                supp_specs = obj.__dict__.get("_compiled_support_specs")
                                norms_r = nc[0][obj.contact_index]
                                prev_cfn = rc_cached[6].get("contact_force_n")
                                rc_zero = True
                                if compiled_rc:
                                    zr_p = obj.contact.__dict__.get("_ruabench_contact_zero_rows")
                                    if not (
                                        zr_p is not None
                                        and zr_p[0] is cc
                                        and zr_p[1][obj.contact_index]
                                    ):
                                        flat_rc = obj.__dict__.get("_ruabench_rc_flat")
                                        if flat_rc is None:
                                            flat_rc = obj._ruabench_rc_flat = tuple(
                                                ridx
                                                for _, li, ri, bidxs in compiled_rc
                                                for ridx in (li, ri, *bidxs)
                                            )
                                        for ridx in flat_rc:
                                            if norms_r[ridx] != 0.0:
                                                rc_zero = False
                                                break
                                if (
                                    rc_zero
                                    and not rc_cached[6].get("grasped", False)
                                    and (prev_cfn is None or prev_cfn.get("robot_n", 0.0) == 0.0)
                                    and (compiled_rc or (same_c and c_net == 0.0))
                                    and (
                                        (
                                            not obj.support_names
                                            or (single_s is not None and single_s is not False)
                                            or (supp_specs is not None and supp_specs is not False)
                                        )
                                        or (
                                            same_c
                                            and c_net == 0.0
                                            and not rc_cached[6].get("on_support", False)
                                        )
                                    )
                                    and obj._support_height_m is None
                                    and not obj._is_movable_container
                                ):
                                    if (
                                        same_q
                                        and getattr(obj, "_cached_rotation", None) is not None
                                    ):
                                        rot = obj._cached_rotation
                                        ext = obj._cached_extent
                                    else:
                                        rot = rotation_matrix(quat_r)
                                        r0, r1, r2 = rot[0], rot[1], rot[2]
                                        half = rc_cached[6]["half_size"]
                                        h0, h1, h2 = half[0], half[1], half[2]
                                        ext = (
                                            abs(r0[0]) * h0 + abs(r0[1]) * h1 + abs(r0[2]) * h2,
                                            abs(r1[0]) * h0 + abs(r1[1]) * h1 + abs(r1[2]) * h2,
                                            abs(r2[0]) * h0 + abs(r2[1]) * h1 + abs(r2[2]) * h2,
                                        )
                                        obj._cached_quat = quat_r
                                        obj._cached_rotation = rot
                                        obj._cached_extent = ext
                                    pos = [pos_r[0], pos_r[1], pos_r[2]]
                                    vel = vel_r[:3]
                                    lvel = sc[3][obj.body_index][:3]
                                    avel = vel_r[3:6]
                                    ox, oy, oz = offset
                                    has_off = bool(ox or oy or oz)
                                    w = dict(rc_cached[6])
                                    w["position"] = pos
                                    w["velocity"] = vel
                                    w["link_velocity"] = lvel
                                    w["angular_velocity"] = avel
                                    w["orientation_wxyz"] = quat_r
                                    w["rotation"] = rot
                                    w["extents"] = ext
                                    loc_off = obj._grasp_local_offset
                                    gp = None
                                    if loc_off is not None:
                                        r0, r1, r2 = rot[0], rot[1], rot[2]
                                        lx, ly, lz = loc_off[0], loc_off[1], loc_off[2]
                                        gp = [
                                            pos[0] + r0[0] * lx + r0[1] * ly + r0[2] * lz,
                                            pos[1] + r1[0] * lx + r1[1] * ly + r1[2] * lz,
                                            pos[2] + r2[0] * lx + r2[1] * ly + r2[2] * lz,
                                        ]
                                        w["grasp_position"] = gp
                                    if not same_c:
                                        sv, sf = {}, {}
                                        if single_s:
                                            for sname, sidx in single_s:
                                                nv = norms_r[sidx]
                                                if nv == 0.0:
                                                    sv[sname] = [0.0, 0.0, 0.0]
                                                    sf[sname] = 0.0
                                                else:
                                                    fv = c_vecs[sidx]
                                                    sv[sname] = [fv[0], fv[1], fv[2]]
                                                    sf[sname] = nv
                                        elif supp_specs:
                                            for sname, sidxs in supp_specs:
                                                if len(sidxs) == 1:
                                                    sidx = sidxs[0]
                                                    nv = norms_r[sidx]
                                                    if nv == 0.0:
                                                        sv[sname] = [0.0, 0.0, 0.0]
                                                        sf[sname] = 0.0
                                                    else:
                                                        fv = c_vecs[sidx]
                                                        sv[sname] = [fv[0], fv[1], fv[2]]
                                                        sf[sname] = nv
                                                else:
                                                    tx = ty = tz = 0.0
                                                    any_s = False
                                                    for sidx in sidxs:
                                                        if norms_r[sidx] != 0.0:
                                                            any_s = True
                                                            fv = c_vecs[sidx]
                                                            tx += fv[0]
                                                            ty += fv[1]
                                                            tz += fv[2]
                                                    if any_s:
                                                        sv[sname] = [tx, ty, tz]
                                                        sf[sname] = math.hypot(tx, ty, tz)
                                                    else:
                                                        sv[sname] = [0.0, 0.0, 0.0]
                                                        sf[sname] = 0.0
                                        cfn = {
                                            "left_finger_n": 0.0,
                                            "right_finger_n": 0.0,
                                            "robot_n": 0.0,
                                            "net_contact_n": c_net,
                                        }
                                        cfbr = {
                                            rn: {
                                                "left_finger_n": 0.0,
                                                "right_finger_n": 0.0,
                                                "robot_n": 0.0,
                                                "net_contact_n": c_net,
                                            }
                                            for rn, *_ in compiled_rc
                                        }
                                        if obj.support_names:
                                            w["support_contact_force_w"] = sv
                                            w["support_contact_n"] = sf
                                        w["contact_force_n"] = cfn
                                        w["contact_force_by_arm_n"] = cfbr
                                        w["contact_force_by_robot"] = cfbr
                                    if conn:
                                        w["connections"] = conn
                                    if has_off:
                                        loc = dict(w)
                                        loc["position"] = [pos[0] - ox, pos[1] - oy, pos[2] - oz]
                                        if gp is not None:
                                            loc["grasp_position"] = [
                                                gp[0] - ox,
                                                gp[1] - oy,
                                                gp[2] - oz,
                                            ]
                                        if conn:
                                            loc["connections"] = dict(conn)
                                    elif _local_only_zero:
                                        loc = w
                                    else:
                                        loc = dict(w)
                                        loc["position"] = list(pos)
                                        if gp is not None:
                                            loc["grasp_position"] = list(gp)
                                        if conn:
                                            loc["connections"] = dict(conn)
                                    obj._cached_rc_pair = (
                                        offset,
                                        pos_r,
                                        vel_r,
                                        quat_r,
                                        c_net,
                                        c_vecs,
                                        w,
                                        loc,
                                        dict(conn) if conn else conn,
                                        vis_rev,
                                    )
                                    world_entities[name] = dict(w) if in_grasp_own else w
                                    if not in_grasp_own:
                                        local_entities[name] = loc
                                    continue
                            w = obj.get_state(robot_state)
                            self._robot_contacts(obj, w)
                            w["role"] = obj.spec.role
                            if (
                                arm
                                and "grasped_by" not in w
                                and w.get("contact_force_n") is not None
                            ):
                                w["grasped_by"] = (
                                    arm
                                    if min(
                                        w["contact_force_n"]["left_finger_n"],
                                        w["contact_force_n"]["right_finger_n"],
                                    )
                                    > 0.1
                                    else None
                                )
                            if conn:
                                w["connections"] = conn
                            loc = translate_entity_state(w, offset)
                            if not w.get("grasped", False):
                                obj._cached_rc_pair = (
                                    offset,
                                    pos_r,
                                    vel_r,
                                    quat_r,
                                    c_net,
                                    c_vecs,
                                    w,
                                    loc,
                                    dict(conn) if conn else conn,
                                    vis_rev,
                                )
                            else:
                                obj._cached_rc_pair = None
                            world_entities[name] = dict(w) if in_grasp_own else w
                            if not in_grasp_own:
                                local_entities[name] = loc
                            continue
                    w = obj.get_state(robot_state)
                    if needs_rc:
                        self._robot_contacts(obj, w)
                    w["role"] = obj.spec.role
                    contact = w.get("contact_force_n")
                    if arm and "grasped_by" not in w and contact is not None:
                        w["grasped_by"] = (
                            arm
                            if min(contact["left_finger_n"], contact["right_finger_n"]) > 0.1
                            else None
                        )
                    if conn:
                        w["connections"] = conn
                    world_entities[name] = w
                    if name not in self.grasp_entities:
                        local_entities[name] = translate_entity_state(w, offset)
            for name, source in self.grasp_entities.items():
                own, part = world_entities[name], world_entities[source]
                own_contact, part_contact = own.get("contact_force_n"), part.get("contact_force_n")
                own["grasp_entity"] = source
                own["grasp_position"] = part.get("grasp_position", part["position"])
                own["own_contact_force_n"] = own_contact
                if own_contact is not None and part_contact is not None:
                    own["jointed_part_contact_force_n"] = part_contact
                    own["contact_force_n"] = merge_hand_contacts(own_contact, part_contact)
                    own["grasped"] = own.get("grasped", False) or is_contact_grasped(part_contact)
                    own["grasped_source"] = "jointed_part_" + contact_source(part_contact)
                local_entities[name] = translate_entity_state(own, offset)
            return world_entities, local_entities
        world_entities = {}
        local_entities = {}
        entries = getattr(self, "_state_pair_entries", None)
        if entries is None or len(entries) > len(self.objects):
            entries = self._state_pair_entries = tuple(
                (name, obj, obj.__class__ is SceneObject)
                for name, obj in self.objects.items()
                if obj.spec.role != "conveyor"
            )
        for name, obj, is_scene_obj in entries:
            conn = self.connections.state(name) if has_joints else None
            if is_scene_obj:
                w, loc = obj.get_state_pair(robot_state, offset)
                if conn:
                    w = {**w, "connections": conn}
                    loc = {**loc, "connections": dict(conn)}
            else:
                w = obj.get_state(robot_state)
                w["role"] = obj.spec.role
                if conn:
                    w["connections"] = conn
                loc = translate_entity_state(w, offset)
            world_entities[name] = w
            local_entities[name] = loc
        if self.grasp_entities:
            for name, source in self.grasp_entities.items():
                w_own = dict(world_entities[name])
                w_part = world_entities[source]
                l_own = dict(local_entities[name])
                l_part = local_entities[source]
                self._apply_grasp_entity_contact(w_own, w_part, source)
                self._apply_grasp_entity_contact(l_own, l_part, source)
                world_entities[name] = w_own
                local_entities[name] = l_own
        return world_entities, local_entities

    def get_state_local(self, robot_state, offset):
        if getattr(self, "robot_contact_paths_by_id", None):
            _, local_entities = self.get_state_pair(
                robot_state, offset, _local_only_zero=not self.grasp_entities and not any(offset)
            )
            return local_entities
        has_joints = self.connections is not None and bool(self.connections.joints)
        if self.state_reader is not None:
            world_entities = self.get_state(robot_state)
            return {
                name: translate_entity_state(entity, offset)
                for name, entity in world_entities.items()
            }
        local_entities = {}
        entries = getattr(self, "_state_pair_entries", None)
        if entries is None or len(entries) > len(self.objects):
            entries = self._state_pair_entries = tuple(
                (name, obj, obj.__class__ is SceneObject)
                for name, obj in self.objects.items()
                if obj.spec.role != "conveyor"
            )
        if not has_joints:
            for name, obj, is_scene_obj in entries:
                if is_scene_obj:
                    local_entities[name] = obj._get_local_state(robot_state, offset)
                else:
                    w = obj.get_state(robot_state)
                    w["role"] = obj.spec.role
                    local_entities[name] = translate_entity_state(w, offset)
        else:
            for name, obj, is_scene_obj in entries:
                conn = self.connections.state(name)
                if is_scene_obj and not conn:
                    local_entities[name] = obj._get_local_state(robot_state, offset)
                else:
                    w = obj.get_state(robot_state)
                    w["role"] = obj.spec.role
                    if conn:
                        w["connections"] = conn
                    local_entities[name] = translate_entity_state(w, offset)
        if self.grasp_entities:
            for name, source in self.grasp_entities.items():
                l_own = dict(local_entities[name])
                self._apply_grasp_entity_contact(l_own, local_entities[source], source)
                local_entities[name] = l_own
        return local_entities

    def get_ray_results(self, entities=None, robot_state=None, *, ray_ids=None, lazy=False):
        if not self.rays:
            return {}
        physx_mod = sys.modules.get("omni.physx")
        if physx_mod is None:
            from omni import physx

            physx_mod = physx
        if physx_mod is not getattr(self, "_physx_mod", None):
            self._physx_mod = physx_mod
            self._physx_query = physx_mod.get_physx_scene_query_interface()
            self._ray_scene_snap = None
        query = self._physx_query
        namespace = getattr(self.loader, "namespace", None)
        ns_prefix = namespace + "/" if namespace else None
        path_index = getattr(self, "_ray_path_index", None)
        if path_index is None or path_index[0] != (len(self.objects), self.rays):
            entries = tuple(
                (obj.prim_path, obj.prim_path + "/", name, len(obj.prim_path))
                for name, obj in self.objects.items()
            )
            ray_meta = tuple(
                (
                    ray,
                    tuple(ray.direction),
                    tuple(
                        (self.objects[name].prim_path, self.objects[name].prim_path + "/")
                        for name in ray.exclude_entities
                    )
                    if ray.exclude_entities
                    else (),
                    bool(ray.origin_entity and ray.origin_entity in ray.exclude_entities),
                )
                for ray in self.rays
            )
            dyn_names = tuple(
                name
                for name, obj in self.objects.items()
                if getattr(obj, "body", None) is not None
                or getattr(obj, "moving", None) is not None
            )
            path_index = self._ray_path_index = (
                (len(self.objects), self.rays),
                entries,
                ray_meta,
                dyn_names,
            )
        _, entries, ray_meta, dyn_names = path_index
        defer = (
            lazy
            and ray_ids is None
            and len(ray_meta) > 1
            and os.environ.get("RUABENCH_FAST_SIM_CPU", "1") != "0"
        )
        # Cache full snapshots with stationary bodies and robot joints. Exact
        # substep queries and deferred rays must bypass the snapshot cache.
        if not defer and ray_ids is None and entities is not None and robot_state is not None:
            joints = robot_state.get("joint_pos")
            if joints is None:
                joints = robot_state.get("joint_positions")
            if joints is not None:
                prev_snap = getattr(self, "_ray_scene_snap", None)
                cur_dyn = tuple(
                    (
                        entities[n]["position"][0],
                        entities[n]["position"][1],
                        entities[n]["position"][2],
                        entities[n]["orientation_wxyz"][0],
                        entities[n]["orientation_wxyz"][1],
                        entities[n]["orientation_wxyz"][2],
                        entities[n]["orientation_wxyz"][3],
                    )
                    for n in dyn_names
                    if n in entities and "orientation_wxyz" in entities[n]
                )
                cur_j = tuple(float(v) for v in joints)
                if (
                    prev_snap is not None
                    and len(prev_snap[0]) == len(cur_j)
                    and len(prev_snap[1]) == len(cur_dyn)
                    and all(abs(a - b) <= 5e-5 for a, b in zip(prev_snap[0], cur_j))
                    and all(
                        all(abs(a - b) <= 5e-5 for a, b in zip(r0, r1))
                        for r0, r1 in zip(prev_snap[1], cur_dyn)
                    )
                ):
                    return {
                        k: {
                            **v,
                            "position": list(v["position"]),
                            "origin": list(v["origin"]),
                            **(
                                {"footprint_entities": list(v["footprint_entities"])}
                                if "footprint_entities" in v
                                else {}
                            ),
                        }
                        for k, v in prev_snap[2].items()
                    }
            else:
                cur_dyn = cur_j = None
        else:
            cur_dyn = cur_j = None
        if ray_ids is not None:
            requested = frozenset(ray_ids)
            ray_meta = tuple(meta for meta in ray_meta if meta[0].ray_id in requested)

        def evaluate_ray(meta):
            ray, dir_t, paths, origin_in_excluded = meta
            origin = ray.origin
            if ray.origin_entity:
                ent = entities[ray.origin_entity]
                ep = ent["position"]
                er = ent["rotation"]
                lx, ly, lz = origin[0], origin[1], origin[2]
                origin_t = (
                    ep[0] + er[0][0] * lx + er[0][1] * ly + er[0][2] * lz,
                    ep[1] + er[1][0] * lx + er[1][1] * ly + er[1][2] * lz,
                    ep[2] + er[2][0] * lx + er[2][1] * ly + er[2][2] * lz,
                )
            else:
                origin_t = tuple(origin)

            def cast(start_t, force_all=False, _dir_t=dir_t, _ray=ray, _paths=paths, _ns=ns_prefix):
                if force_all:
                    need_all = True
                    hit_val = {"hit": False}
                else:
                    # Fast path: try C++ raycast_closest first; only fall back to raycast_all
                    # when the closest hit is outside this env namespace or inside exclude_entities.
                    hit_val = query.raycast_closest(start_t, _dir_t, _ray.distance_m)
                    need_all = False
                    if hit_val.get("hit") and (_paths or _ns is not None):
                        c0 = str(hit_val.get("collision", ""))
                        owned0 = _ns is None or c0.startswith(_ns)
                        excluded0 = bool(
                            _paths and any(c0 == p or c0.startswith(pp) for p, pp in _paths)
                        )
                        need_all = not owned0 or excluded0
                if need_all:
                    hits = []

                    def report(item, _ns=_ns, _paths=_paths, _hits=hits):
                        collision_path = str(item.collision)
                        if (_ns is None or collision_path.startswith(_ns)) and (
                            not _paths
                            or not any(
                                collision_path == p or collision_path.startswith(pp)
                                for p, pp in _paths
                            )
                        ):
                            _hits.append(
                                {
                                    "collision": collision_path,
                                    "distance": float(item.distance),
                                    "position": (
                                        item.position.x,
                                        item.position.y,
                                        item.position.z,
                                    ),
                                }
                            )
                        return True

                    query.raycast_all(start_t, _dir_t, _ray.distance_m, report)
                    hit_val = min(hits, key=lambda h: h["distance"]) if hits else {"hit": False}
                    if hits:
                        hit_val["hit"] = True
                return hit_val

            hit = cast(origin_t, force_all=origin_in_excluded)
            has_hit = bool(hit.get("hit"))
            collision = str(hit.get("collision", "")) if has_hit else ""
            entity_id, part_id = "", ""
            if collision:
                for p, pp, name, plen in entries:
                    if collision == p or collision.startswith(pp):
                        entity_id = name
                        tail = collision[plen:].strip("/")
                        part_id = tail.split("/", 1)[0] if tail else ""
                        break
            entry = {
                "hit": has_hit,
                "collision_path": collision,
                "entity_id": entity_id,
                "part_id": part_id,
                "position": list(hit["position"])
                if has_hit
                else [origin_t[i] + dir_t[i] * ray.distance_m for i in range(3)],
                "origin": list(origin_t),
                "distance_m": float(hit["distance"]) if has_hit else ray.distance_m,
            }
            if ray.footprint_targets:
                from ruabench.env.scene.physics.ray_footprint import witness_origins

                # Only identity evidence crosses the state/localization boundary.
                # Each witness casts independently: a partially covered center
                # ray must not truncate the whole finite-width stream.
                wetted = []
                for name in ray.footprint_targets:
                    if entities is None or name not in entities:
                        raise ValueError("ray footprint requires current target geometry")
                    target_path = self.objects[name].prim_path
                    target_prefix = target_path + "/"
                    for start in witness_origins(
                        origin_t, ray.footprint_half_size_m, ray.distance_m, entities[name]
                    ):
                        witness = cast(tuple(start))
                        path = str(witness.get("collision", "")) if witness.get("hit") else ""
                        if path == target_path or path.startswith(target_prefix):
                            wetted.append(name)
                            break
                entry["footprint_entities"] = wetted
            return entry

        if defer:
            descriptors = {meta[0].ray_id: meta for meta in ray_meta}
            return _LazyRays(descriptors, lambda ray_id: evaluate_ray(descriptors[ray_id]))
        result = {meta[0].ray_id: evaluate_ray(meta) for meta in ray_meta}
        if cur_j is not None and cur_dyn is not None:
            self._ray_scene_snap = (
                cur_j,
                cur_dyn,
                {
                    k: {
                        **v,
                        "position": tuple(v["position"]),
                        "origin": tuple(v["origin"]),
                        **(
                            {"footprint_entities": tuple(v["footprint_entities"])}
                            if "footprint_entities" in v
                            else {}
                        ),
                    }
                    for k, v in result.items()
                },
            )
        return result

"""Optional native batching for scene substep reads with live CPU sensor rows."""

import sys

from ruabench.core.native import load_optional
from ruabench.env.scene.objects import cpu_contacts
from ruabench.env.scene.objects.contacts import uses_gripper_contacts
from ruabench.env.scene.objects.geometry import translate_entity_state
from ruabench.env.scene.objects.model import SceneObject

_FAST_CONTACTS = load_optional("_fast_contacts")


def _build_substep_v2_plan(scene, names, joints):
    """Build a validated fused C++17 batch plan for read_substep_state (V2 opt-in)."""
    from ruabench.env.scene.objects.contacts import ObjectContacts
    from ruabench.env.scene.objects.mechanisms import Hinge, Slider
    from ruabench.env.scene.objects.state_extractors import ObjectStateReader, RigidStateBatch

    objs = scene.objects
    base_state = SceneObject.read_substep_state
    base_kin = ObjectStateReader.read_substep_kinematics
    base_con = ObjectContacts.read_substep_contacts
    base_get = SceneObject.get_state

    joint_map = {}
    extra_joints = []
    for jname, jfield in joints:
        if jname not in joint_map:
            joint_map[jname] = jfield
        else:
            extra_joints.append((jname, jfield))

    batch = None
    dyn_specs = []
    dyn_checks = []
    body_rot_map = {}
    unique_lives = []
    seen_live_ids = set()
    static_objs = []
    fallback_joints = list(extra_joints)
    handled_joint_names = set()

    for name in names:
        obj = objs[name]
        if not isinstance(obj, SceneObject):
            return False
        # Contact routing may change on the same object. Recheck the next sample.
        if getattr(obj, "dexterous_contact_arms", None):
            return None
        od = obj.__dict__
        if (
            "read_substep_state" in od
            or "read_substep_kinematics" in od
            or "read_substep_contacts" in od
            or getattr(obj.read_substep_state, "__func__", None) is not base_state
            or getattr(obj.read_substep_kinematics, "__func__", None) is not base_kin
            or getattr(obj.read_substep_contacts, "__func__", None) is not base_con
        ):
            return False
        body = obj.body
        if body is None:
            if "get_state" in od or getattr(obj.get_state, "__func__", None) is not base_get:
                return False
            static_objs.append((sys.intern(str(name)), obj))
            if name in joint_map:
                fallback_joints.append((name, joint_map[name]))
            continue
        fast = getattr(body, "_ruabench_fast_cache", None)
        if (
            not getattr(body, "_ruabench_batched", False)
            or getattr(body, "device", None) != "cpu"
            or getattr(body, "root_physx_view", None) is None
            or fast is None
            or len(fast) < 3
            or not isinstance(fast[2], RigidStateBatch)
            or (batch is not None and fast[2] is not batch)
        ):
            return False
        batch = fast[2]
        if not 0 <= obj.body_index < len(fast[1]):
            return None
        body_row = int(fast[1][obj.body_index])
        if body_row < 0:
            return None
        half = obj._cached_half_size
        if half is None:
            half = obj._cached_half_size = obj._half_size()
        if not isinstance(half, tuple):
            return False
        floor_mode = (
            1 if obj._support_height_m is not None else (2 if obj._is_movable_container else 0)
        )
        floor_param = (
            float(obj._support_height_m)
            if floor_mode == 1
            else (float(obj._floor_half_height) if floor_mode == 2 else 0.0)
        )
        sensor = obj.contact
        if sensor is None:
            live_ref = None
            live_list = None
            contact_idx = 0
            contact_row = 0
            robot_fc = 0
            s_names = ()
            s_idxs = ()
            layout = None
        else:
            ref = getattr(sensor, "_ruabench_live_view", None)
            if ref is None or len(ref[0]) < 7:
                # Live view not yet bound on first substep; retry next substep without caching False.
                return None
            live_ref = ref
            live_list, indices = ref
            contact_idx = int(obj.contact_index)
            if not 0 <= contact_idx < len(indices):
                return None
            metadata = cpu_contacts.row_metadata(obj, live_list, indices[contact_idx])
            if metadata is None:
                return None
            contact_row = int(indices[contact_idx])
            robot_fc = int(obj.robot_filter_count)
            s_names, s_idxs = metadata[:2]
            layout = metadata[2] if len(metadata) > 2 else None
            lid = id(live_list)
            if lid not in seen_live_ids:
                seen_live_ids.add(lid)
                unique_lives.append((live_list, live_list[4].shape[:2]))

        jfield = joint_map.get(name)
        jparams = None
        jfield_intern = None
        if jfield is not None:
            if (
                jfield == "angle_rad"
                and getattr(obj, "parent_body", None) is None
                and "read_substep_hinge" not in od
                and getattr(getattr(obj, "read_substep_hinge", None), "__func__", None)
                is Hinge.read_substep_hinge
            ):
                bw, bx, by, bz = obj.spec.parameters.get("initial_orientation_wxyz", (1, 0, 0, 0))
                inv_norm2 = 1.0 / (bw * bw + bx * bx + by * by + bz * bz)
                jfield_intern = sys.intern(jfield)
                jparams = (
                    bw * inv_norm2,
                    -bx * inv_norm2,
                    -by * inv_norm2,
                    -bz * inv_norm2,
                    float(obj.axis[0]),
                    float(obj.axis[1]),
                    float(obj.axis[2]),
                )
                handled_joint_names.add(name)
            elif (
                jfield != "angle_rad"
                and isinstance(obj, Slider)
                and obj.__class__.read_substep_displacement is Slider.read_substep_displacement
                and "read_substep_displacement" not in obj.__dict__
            ):
                jfield_intern = sys.intern(jfield)
                sp = obj.spec.position
                jparams = (
                    float(sp[0]),
                    float(sp[1]),
                    float(sp[2]),
                    float(obj.axis[0]),
                    float(obj.axis[1]),
                    float(obj.axis[2]),
                )
                handled_joint_names.add(name)
            else:
                fallback_joints.append((name, jfield))

        iname = sys.intern(str(name))
        dyn_specs.append(
            (
                iname,
                obj,
                body_row,
                half,
                floor_mode,
                floor_param,
                live_list,
                contact_row,
                robot_fc,
                s_names,
                s_idxs,
                jfield_intern,
                jparams,
                *((layout,) if layout else ()),
            )
        )
        dyn_checks.append(
            (
                name,
                obj,
                body,
                fast,
                int(obj.body_index),
                body_row,
                sensor,
                live_ref,
                contact_idx,
                contact_row,
                robot_fc,
                s_names,
                {
                    k: v[:] if isinstance(v, list) else v
                    for k, v in obj.support_filter_indices.items()
                }
                if sensor is not None
                else None,
                getattr(obj, "parent_body", None),
                dict(obj.arm_contact_indices),
                dict(obj.grasp_arm_filter_indices)
                if getattr(obj, "grasp_arm_filter_indices", None) is not None
                else None,
                obj.finger_filter_count,
                len(getattr(obj, "grasp_contact_paths", ()) or ()),
                obj.spec.parameters.get("grasp_arm_id"),
            )
        )
        body_rot_map.setdefault(id(body), (body, []))[1].append(obj)

    for jname, jfield in joint_map.items():
        if jname not in handled_joint_names and (jname, jfield) not in fallback_joints:
            fallback_joints.append((jname, jfield))

    if len(dyn_specs) < 2 or batch is None:
        return False

    body_rot_groups = tuple((b, tuple(olist)) for b, olist in body_rot_map.values())
    return (
        batch,
        getattr(batch, "view", None),
        getattr(batch, "_entries_key", None),
        tuple(dyn_specs),
        max(spec[2] for spec in dyn_specs),
        tuple(dyn_checks),
        body_rot_groups,
        tuple(unique_lives),
        tuple(static_objs),
        tuple(fallback_joints),
        [None, 0, None, None, 0, None],
    )


def batch_substep_entities(scene, names, joints, dt, robot, offset, has_offset):
    """Return native entity rows when every live binding is eligible, or fall back as a group."""
    entities = None
    if (
        _FAST_CONTACTS is not None
        and hasattr(_FAST_CONTACTS, "build_substep_entities_batch_fast")
        and isinstance(names, (tuple, list))
        and uses_gripper_contacts(robot)
    ):
        v2_cache = getattr(scene, "_substep_v2_plan_cache", None)
        if v2_cache is None:
            v2_cache = scene._substep_v2_plan_cache = {}
        key = (tuple(names), tuple(joints), len(scene.objects))
        plan = v2_cache.get(key)
        objs = scene.objects

        def _plan_matches(candidate):
            if candidate[0] == "__false__":
                return all(objs.get(n) is o for n, o in candidate[1])
            (
                p_batch,
                p_batch_view,
                p_entries_key,
                _,
                _,
                p_dyn_checks,
                _,
                _,
                p_static_objs,
                _,
                _,
            ) = candidate
            if (
                getattr(p_batch, "view", None) is not p_batch_view
                or getattr(p_batch, "_entries_key", None) != p_entries_key
            ):
                return False
            for (
                n,
                o,
                b,
                fc,
                bidx,
                brow,
                sensor,
                live_ref,
                cidx,
                crow,
                robot_fc,
                support_names,
                support_indices,
                parent,
                arms,
                handoff,
                finger_count,
                path_count,
                preferred,
            ) in p_dyn_checks:
                od = o.__dict__
                if (
                    objs.get(n) is not o
                    or getattr(o, "dexterous_contact_arms", None)
                    or o.body is not b
                    or not getattr(b, "_ruabench_batched", False)
                    or getattr(b, "device", None) != "cpu"
                    or getattr(b, "root_physx_view", None) is None
                    or getattr(b, "_ruabench_fast_cache", None) is not fc
                    or o.body_index != bidx
                    or not (0 <= bidx < len(fc[1]))
                    or fc[1][bidx] != brow
                    or o.contact is not sensor
                    or getattr(o, "parent_body", None) is not parent
                    or "read_substep_state" in od
                    or "read_substep_kinematics" in od
                    or "read_substep_contacts" in od
                    or "read_substep_hinge" in od
                    or "read_substep_displacement" in od
                    or (
                        sensor is not None
                        and (
                            getattr(sensor, "_ruabench_live_view", None) is not live_ref
                            or o.contact_index != cidx
                            or o.robot_filter_count != robot_fc
                            or o.arm_contact_indices != arms
                            or od.get("grasp_arm_filter_indices") != handoff
                            or o.finger_filter_count != finger_count
                            or len(od.get("grasp_contact_paths") or ()) != path_count
                            or (handoff and o.spec.parameters.get("grasp_arm_id") != preferred)
                            or tuple(o.support_names) != support_names
                            or o.support_filter_indices != support_indices
                            or not (0 <= cidx < len(live_ref[1]))
                            or live_ref[1][cidx] != crow
                        )
                    )
                ):
                    return False
            for n, o in p_static_objs:
                if objs.get(n) is not o or o.body is not None or "get_state" in o.__dict__:
                    return False
            return True

        if plan is None or not _plan_matches(plan):
            built = _build_substep_v2_plan(scene, names, joints)
            if built is False:
                plan = ("__false__", tuple((n, objs.get(n)) for n in names))
                v2_cache[key] = plan
            elif built is not None:
                plan = built
                v2_cache[key] = plan
            else:
                plan = None
                v2_cache.pop(key, None)
        if plan is not None and plan[0] != "__false__":
            (
                batch,
                _,
                _,
                dyn_specs,
                last_body_row,
                _,
                body_rot_groups,
                unique_lives,
                static_objs,
                fallback_joints,
                tc,
            ) = plan
            for live, shape in unique_lives:
                if cpu_contacts.live_shape(live) != shape:
                    v2_cache.pop(key, None)
                    return None
            tf_t = batch.view.get_transforms()
            vel_t = batch.view.get_velocities()
            if not hasattr(tf_t, "data_ptr"):
                poses = tf_t.numpy()
            elif tf_t is tc[0] and tf_t.data_ptr() == tc[1]:
                poses = tc[2]
            else:
                poses = tf_t.numpy()
                tc[0], tc[1], tc[2] = tf_t, tf_t.data_ptr(), poses
            if not hasattr(vel_t, "data_ptr"):
                velocities = vel_t.numpy()
            elif vel_t is tc[3] and vel_t.data_ptr() == tc[4]:
                velocities = tc[5]
            else:
                velocities = vel_t.numpy()
                tc[3], tc[4], tc[5] = vel_t, vel_t.data_ptr(), velocities
            if (
                cpu_contacts.supported(poses)
                and cpu_contacts.supported(velocities)
                and poses.ndim == 2
                and poses.shape[1] == 7
                and velocities.shape == (poses.shape[0], 6)
                and poses.shape[0] > last_body_row
            ):
                ox, oy, oz = (
                    (float(offset[0]), float(offset[1]), float(offset[2]))
                    if has_offset
                    else (0.0, 0.0, 0.0)
                )
                res_entities = _FAST_CONTACTS.build_substep_entities_batch_fast(
                    poses,
                    velocities,
                    dyn_specs,
                    1 if has_offset else 0,
                    ox,
                    oy,
                    oz,
                )
                if res_entities is not None:
                    for body, rot_objs in body_rot_groups:
                        sub_objs = getattr(body, "_ruabench_substep_rot_objs", None)
                        if sub_objs is None:
                            body._ruabench_substep_rot_objs = list(rot_objs)
                        elif not sub_objs:
                            sub_objs.extend(rot_objs)
                        else:
                            for ro in rot_objs:
                                if ro not in sub_objs:
                                    sub_objs.append(ro)
                    for sname, sobj in static_objs:
                        st = sobj.get_state()
                        res_entities[sname] = (
                            translate_entity_state(st, offset) if has_offset else st
                        )
                    for jname, jfield in fallback_joints:
                        jobj = objs[jname]
                        query = (
                            jobj.read_substep_hinge
                            if jfield == "angle_rad"
                            else jobj.read_substep_displacement
                        )
                        res_entities[jname][jfield] = query(dt)[0]
                    entities = res_entities
    return entities

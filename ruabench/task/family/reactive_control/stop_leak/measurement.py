"""Faucet wet-contact evidence and causal leak integration between task snapshots."""

from math import exp, pi, sqrt

import numpy as np

from ruabench.env.scene.objects import translate_entity_state
from ruabench.env.scene.physics.contacts import is_contact_grasped
from ruabench.env.scene.physics.ray_footprint import witness_origins
from ruabench.env.scene.scene_manager import SceneManager
from ruabench.task.base import TaskResult, TaskStatus
from ruabench.task.shared.scoring.score_window import ScoreWindow


def sample_leak_evidence(self, state, sample, ray, origin, *, box_vertices, placement_ready):
    config = self._measurement_config
    entities = state["entities"]
    origin_key = tuple(origin)
    floor_z = entities[config.catchsite_id]["floor_z"]
    angle = float(entities[config.valve_id]["angle_rad"])
    sig = (
        state.get("sim_time_s"),
        origin_key,
        ray.get("entity_id"),
        tuple(ray.get("footprint_entities", ())),
        floor_z,
        angle,
        tuple(
            (
                name,
                tuple(entities[name]["position"]),
                tuple(tuple(row) for row in entities[name]["rotation"]),
                tuple(entities[name].get("velocity", ())),
                entities[name].get("grasped"),
                (entities[name].get("contact_force_n") or {}).get("robot_n"),
                (entities[name].get("support_contact_n") or {}).get(dest),
                tuple((entities[name].get("support_contact_force_w") or {}).get(dest, ())),
                tuple(entities[dest]["position"]),
                tuple(tuple(row) for row in entities[dest]["rotation"]),
            )
            for name, dest in zip(
                self._sample_config.work_ids, self._sample_config.destination_ids, strict=True
            )
        ),
    )
    cached = getattr(self, "_cached_leak_evidence", None)
    if cached is not None and cached[0] == sig:
        pool_z, pool_xy, item_data, checks_map, opening = cached[1]
        sample["pool_surface_z"] = pool_z
        sample["pool_origin_xy"] = list(pool_xy)
        self._delivery_checks = dict(checks_map)
        for item, (delivered, verts, hit) in zip(sample["items"], item_data, strict=True):
            item["delivered"] = delivered
            item["pool_vertices"] = verts
            item["stream_hit"] = hit
        sample["valve_angle_rad"] = angle
        sample["valve_opening"] = opening
        return sample
    sample["pool_surface_z"] = floor_z
    sample["pool_origin_xy"] = list(origin_key[:2])
    self._delivery_checks = {}
    item_cache = []
    for name, destination, item in zip(
        self._sample_config.work_ids,
        self._sample_config.destination_ids,
        sample["items"],
        strict=True,
    ):
        parcel = entities[name]
        checks = self._parcel_placement_checks(parcel, entities[destination], name, destination)
        delivered = placement_ready(checks)
        verts = box_vertices(parcel).tolist()
        hit = ray["entity_id"] == name or name in ray.get("footprint_entities", ())
        item["delivered"] = delivered
        item["pool_vertices"] = verts
        item["stream_hit"] = hit
        self._delivery_checks[name] = checks
        item_cache.append((delivered, verts, hit))
    opening = self._valve_opening(angle)
    sample["valve_angle_rad"] = angle
    sample["valve_opening"] = opening
    self._cached_leak_evidence = (
        sig,
        (
            sample["pool_surface_z"],
            tuple(sample["pool_origin_xy"]),
            tuple(item_cache),
            dict(self._delivery_checks),
            opening,
        ),
    )
    return sample


def advance_leak_substep(self, scene, dt, *, box_vertices, hypot):
    if getattr(self, "_substep_leak_skip_first", False):
        self._substep_leak_skip_first = False
        return
    pending = getattr(self, "_substep_leak_pending", 0)
    if pending <= 0:
        return
    self._substep_leak_pending = pending - 1
    model = self.model
    if model.failure:
        return
    from ruabench.env.scene.physics.ray_footprint import witness_origins
    from ruabench.task.shared.liquids import (
        cylindrical_retained_capacity_ml,
        ray_enters_cup,
        ray_enters_cylinder,
        retained_capacity_ml,
    )

    config = self._measurement_config
    origin = tuple(config.flow_origin_m)
    ox, oy, oz = getattr(scene.loader, "offset", (0.0, 0.0, 0.0))
    base = self._substep_base_sample or model.last_sample or {}
    floor_z = base.get("pool_surface_z")
    if floor_z is None:
        catchsite = scene.get(config.catchsite_id)
        floor_z = (
            catchsite.spec.position[2] - oz + catchsite.spec.parameters.get("support_height_m", 0.0)
        )
    valve_obj = scene.objects.get(config.valve_id) if hasattr(scene, "objects") else None
    if valve_obj is None and hasattr(scene, "get"):
        try:
            valve_obj = scene.get(config.valve_id)
        except KeyError:
            valve_obj = None
    if valve_obj is not None and hasattr(valve_obj, "read_substep_hinge"):
        angle = float(valve_obj.read_substep_hinge(dt)[0])
    else:
        angle = float(base.get("valve_angle_rad", config.valve_closed_rad))
    opening = self._valve_opening(angle)
    stream_active = model.flow > 0 or opening > 0
    need_pool_verts = model.pool > 0 or stream_active
    stream_half_xy = self._stream_half_xy() if stream_active else None
    supply_ray = next(
        (r for r in (getattr(scene, "rays", None) or ()) if getattr(r, "ray_id", None) == "supply"),
        None,
    )
    # Never truncate finite-width footprint witness rays by the center ray's flow_end_z:
    # a partially covered center ray must not mask an uncovered parcel below it.
    stream_distance = (
        float(supply_ray.distance_m)
        if supply_ray is not None and hasattr(supply_ray, "distance_m")
        else max(1e-6, origin[2] - floor_z)
    )

    items = []
    world_stubs = {}
    stream_candidates = {}
    for name in self._sample_config.work_ids:
        obj = scene.get(name)
        wpos, _, rot, _, _ = obj.read_substep_kinematics(dt)
        pos = (wpos[0] - ox, wpos[1] - oy, wpos[2] - oz)
        half = getattr(obj, "_cached_half_size", None) or obj.spec.parameters["half_size"]
        world_stubs[name] = {"position": wpos, "rotation": rot, "half_size": half}
        stub = {"position": pos, "rotation": rot, "half_size": half}
        entry = {
            "p": pos,
            "distance_to_leak": hypot(pos[0] - origin[0], pos[1] - origin[1]),
            "stream_hit": False,
        }
        if need_pool_verts:
            entry["pool_vertices"] = box_vertices(stub).tolist()
        if stream_active and witness_origins(origin, stream_half_xy, stream_distance, stub):
            stream_candidates[name] = len(items)
        items.append(entry)

    has_catch = self.has_catch_vessel()
    caught = False
    catch_capacity = 90
    flow_end = list(base.get("flow_end", (origin[0], origin[1], floor_z)))
    supply = None
    if stream_active and (stream_candidates or has_catch):
        if hasattr(scene, "get_ray_results") and getattr(scene, "rays", None):
            # Populate ALL footprint targets required by scene.get_ray_results with current
            # substep kinematics so partial target sets never raise or falsely mark wet.
            if supply_ray is not None:
                for extra in getattr(supply_ray, "footprint_targets", ()):
                    if extra not in world_stubs:
                        eobj = scene.get(extra)
                        epos, _, erot, _, _ = eobj.read_substep_kinematics(dt)
                        ehalf = (
                            getattr(eobj, "_cached_half_size", None)
                            or eobj.spec.parameters["half_size"]
                        )
                        world_stubs[extra] = {
                            "position": epos,
                            "rotation": erot,
                            "half_size": ehalf,
                        }
            rays = scene.get_ray_results(world_stubs, ray_ids=("supply",))
            supply = rays.get("supply")
            if supply is not None:
                flow_end = list(supply["position"])
                ray_confirmed = set(supply.get("footprint_entities", ()))
                if supply.get("entity_id"):
                    ray_confirmed.add(supply["entity_id"])
                for name, idx in stream_candidates.items():
                    if name in ray_confirmed:
                        items[idx]["stream_hit"] = True
        else:
            for idx in stream_candidates.values():
                items[idx]["stream_hit"] = True

    if has_catch:
        catch_obj = scene.get(self.config.catch_id)
        cpos, _, crot, _, _ = catch_obj.read_substep_kinematics(dt)
        c_local = (cpos[0] - ox, cpos[1] - oy, cpos[2] - oz)
        vessel = self.vessel_geometry(self.config.catch_id)
        cylindrical = vessel.get("shape") == "cylinder"
        capacity = (
            cylindrical_retained_capacity_ml(
                crot,
                radius=vessel["inner_radius_m"],
                height=vessel["rim_m"] - vessel["floor_m"],
            )
            if cylindrical
            else retained_capacity_ml(crot)
        )
        catch_capacity = min(90, capacity)
        if supply is not None:
            caught = (
                supply.get("entity_id") == self.config.catch_id
                and supply.get("part_id") == ("collision_floor" if cylindrical else "floor")
                and (
                    ray_enters_cylinder(
                        origin,
                        c_local,
                        crot,
                        radius=vessel["inner_radius_m"],
                        rim=vessel["rim_m"],
                    )
                    if cylindrical
                    else ray_enters_cup(origin, c_local, crot)
                )
            )
            if caught:
                flow_end[2] += model.caught * 1e-6 / vessel.get("section_area_m2", 0.048**2)
    flow_end[2] = min(origin[2], flow_end[2])
    substep_sample = {
        "items": items,
        "valve_angle_rad": angle,
        "valve_opening": opening,
        "caught": caught,
        "catch_capacity_ml": catch_capacity,
        "pool_surface_z": floor_z,
        "pool_origin_xy": list(origin[:2]),
        "flow_start": list(origin),
        "flow_end": flow_end,
    }
    model.advance(dt, substep_sample)


def _is_native_scene(scene):
    return (
        getattr(scene.__class__, "read_substep_state", None) is SceneManager.read_substep_state
        and "read_substep_state" not in scene.__dict__
        and hasattr(scene, "objects")
    )


def _fast_box_overlaps_stream(pos, rot, half, origin, half_xy, distance_m):
    """Conservative float AABB rejector matching witness_origins bounds."""
    hx, hy, hz = half
    r0, r1, r2 = rot
    ez = abs(r2[0]) * hx + abs(r2[1]) * hy + abs(r2[2]) * hz
    pz, oz = pos[2], origin[2]
    if pz - ez >= oz + 1e-9 or pz + ez <= oz - distance_m - 1e-9:
        return False
    ex = abs(r0[0]) * hx + abs(r0[1]) * hy + abs(r0[2]) * hz
    px, ox, shx = pos[0], origin[0], half_xy[0] + 1e-9
    if px - ex >= ox + shx or px + ex <= ox - shx:
        return False
    ey = abs(r1[0]) * hx + abs(r1[1]) * hy + abs(r1[2]) * hz
    py, oy, shy = pos[1], origin[1], half_xy[1] + 1e-9
    if py - ey >= oy + shy or py + ey <= oy - shy:
        return False
    return True


def _tuple_vec3(vec):
    return (float(vec[0]), float(vec[1]), float(vec[2]))


def _tuple_rot3(rot):
    return (
        (float(rot[0][0]), float(rot[0][1]), float(rot[0][2])),
        (float(rot[1][0]), float(rot[1][1]), float(rot[1][2])),
        (float(rot[2][0]), float(rot[2][1]), float(rot[2][2])),
    )


def _snapshot_dest_dict(dstate):
    return {
        "position": _tuple_vec3(dstate["position"]),
        "rotation": _tuple_rot3(dstate["rotation"]),
        "half_size": _tuple_vec3(dstate["half_size"]),
        "floor_z": float(dstate.get("floor_z", dstate["position"][2])),
        "velocity": _tuple_vec3(dstate.get("velocity", (0.0, 0.0, 0.0))),
        "angular_velocity": _tuple_vec3(dstate.get("angular_velocity", (0.0, 0.0, 0.0))),
    }


def _snapshot_mock_entity(ent):
    snap = {
        "position": _tuple_vec3(ent["position"]),
        "rotation": _tuple_rot3(ent["rotation"]),
        "half_size": _tuple_vec3(ent["half_size"]),
        "velocity": _tuple_vec3(ent.get("velocity", (0.0, 0.0, 0.0))),
        "angular_velocity": _tuple_vec3(ent.get("angular_velocity", (0.0, 0.0, 0.0))),
    }
    if "floor_z" in ent:
        snap["floor_z"] = float(ent["floor_z"])
    if "grasped" in ent:
        snap["grasped"] = bool(ent["grasped"])
    cf = ent.get("contact_force_n")
    if cf is not None:
        snap["contact_force_n"] = {
            k: dict(v) if isinstance(v, dict) else float(v) for k, v in cf.items()
        }
    cfp = ent.get("contact_force_peak_n")
    if cfp is not None:
        snap["contact_force_peak_n"] = {
            k: dict(v) if isinstance(v, dict) else float(v) for k, v in cfp.items()
        }
    sn = ent.get("support_contact_n")
    if sn is not None:
        snap["support_contact_n"] = {k: float(v) for k, v in sn.items()}
    sw = ent.get("support_contact_force_w")
    if sw is not None:
        snap["support_contact_force_w"] = {k: _tuple_vec3(v) for k, v in sw.items()}
    return snap


def _query_supply_ray(
    scene, dt, work_ids, work_wpos, work_rot, half_sizes, supply_ray_spec, native
):
    world_stubs = {
        work_ids[i]: {
            "position": work_wpos[i],
            "rotation": work_rot[i],
            "half_size": half_sizes[i],
        }
        for i in range(len(work_ids))
    }
    if supply_ray_spec is not None:
        objects = scene.objects if native else None
        for extra in getattr(supply_ray_spec, "footprint_targets", ()):
            if extra not in world_stubs:
                eobj = objects[extra] if objects is not None else scene.get(extra)
                epos, _, erot, _, _ = eobj.read_substep_kinematics(dt)
                ehalf = (
                    getattr(eobj, "_cached_half_size", None) or eobj.spec.parameters["half_size"]
                )
                world_stubs[extra] = {
                    "position": epos,
                    "rotation": erot,
                    "half_size": ehalf,
                }
    ray_map = scene.get_ray_results(world_stubs, ray_ids=("supply",))
    supply = ray_map.get("supply") if ray_map else None
    if supply is None:
        return None
    pos_raw = supply.get("position")
    return (
        supply.get("entity_id", ""),
        supply.get("part_id", ""),
        _tuple_vec3(pos_raw) if pos_raw is not None else None,
        tuple(supply.get("footprint_entities", ())),
    )


def begin_leak_score_window(
    task,
    length,
    *,
    box_vertices,
    hypot,
    placement_ready,
    supports_postchecked_dry=True,
):
    """Build a process-only ScoreWindow for FaucetLeakTask and DualFaucetLeakTask."""
    cfg = task._sample_config
    work_ids = tuple(cfg.work_ids)
    dest_ids = tuple(cfg.destination_ids)
    n_work = len(work_ids)
    required_dwell_s = float(cfg.required_dwell_s)
    mcfg = task._measurement_config
    valve_id = mcfg.valve_id
    catchsite_id = mcfg.catchsite_id
    valve_closed_rad = float(mcfg.valve_closed_rad)
    origin = _tuple_vec3(mcfg.flow_origin_m)
    has_catch = bool(task.has_catch_vessel())
    catch_id = task.config.catch_id if has_catch else None
    catch_vessel = task.vessel_geometry(catch_id) if has_catch else None
    require_catch = bool(task.model.require_catch)
    initial_pending = int(getattr(task, "_substep_leak_pending", 0))
    max_adv_frames = min(initial_pending, length - 1)
    initial_failure = bool(task.model.failure)
    start_since = task.since
    base_sample = getattr(task, "_substep_base_sample", None) or task.model.last_sample or {}
    raw_floor_z = base_sample.get("pool_surface_z")
    base_flow_end_raw = base_sample.get("flow_end")
    base_flow_end = _tuple_vec3(base_flow_end_raw) if base_flow_end_raw is not None else None
    base_valve_angle = float(base_sample.get("valve_angle_rad", valve_closed_rad))
    mock_read_names = (*work_ids, *dest_ids, valve_id)

    shared = {
        "frame_idx": 0,
        "flow_possible": bool(task.model.flow > 0),
        "first_closed_now": None,
        "floor_z": float(raw_floor_z) if raw_floor_z is not None else None,
        "half_sizes": None,
        "static_dests": None,
        "stream_half_xy": None,
    }

    def observe(scene, dt, now):
        idx = shared["frame_idx"]
        shared["frame_idx"] = idx + 1
        loader = getattr(scene, "loader", None)
        offset = getattr(loader, "offset", (0.0, 0.0, 0.0))
        ox, oy, oz = float(offset[0]), float(offset[1]), float(offset[2])
        has_offset = bool(ox or oy or oz)
        native = _is_native_scene(scene)
        direct = native or (not hasattr(scene, "read_substep_state") and hasattr(scene, "get"))

        mock_entities = None
        catch_pose = None
        if direct:
            objects = scene.objects if native else None
            robot_contacts = getattr(scene, "_substep_robot_contacts", None)
            if shared["floor_z"] is None:
                catchsite = (
                    objects[catchsite_id] if objects is not None else scene.get(catchsite_id)
                )
                shared["floor_z"] = float(
                    catchsite.spec.position[2]
                    - oz
                    + catchsite.spec.parameters.get("support_height_m", 0.0)
                )
            if shared["static_dests"] is None and not require_catch:
                dests = []
                for dname in dest_ids:
                    dobj = objects[dname] if objects is not None else scene.get(dname)
                    dstate = dobj.get_state()
                    if has_offset:
                        dstate = translate_entity_state(dstate, (ox, oy, oz))
                    dests.append(_snapshot_dest_dict(dstate))
                shared["static_dests"] = tuple(dests)

            valve_obj = objects.get(valve_id) if objects is not None else None
            if valve_obj is None and objects is None and hasattr(scene, "get"):
                try:
                    valve_obj = scene.get(valve_id)
                except KeyError:
                    valve_obj = None
            if valve_obj is not None and hasattr(valve_obj, "read_substep_hinge"):
                angle = float(valve_obj.read_substep_hinge(dt)[0])
            else:
                angle = base_valve_angle

            half_sizes = shared["half_sizes"]
            if half_sizes is None:
                resolved_halves = []
                for name in work_ids:
                    obj = objects[name] if objects is not None else scene.get(name)
                    raw_half = (
                        getattr(obj, "_cached_half_size", None) or obj.spec.parameters["half_size"]
                    )
                    resolved_halves.append(_tuple_vec3(raw_half))
                half_sizes = shared["half_sizes"] = tuple(resolved_halves)

            need_contacts = not require_catch
            work_pos = []
            work_wpos = []
            work_rot = []
            work_vel = []
            work_ang = []
            work_contacts = [] if need_contacts else None
            for name in work_ids:
                obj = objects[name] if objects is not None else scene.get(name)
                wpos, _, rot, lin, ang = obj.read_substep_kinematics(dt)
                wpos_t = _tuple_vec3(wpos)
                pos_t = (wpos_t[0] - ox, wpos_t[1] - oy, wpos_t[2] - oz) if has_offset else wpos_t
                work_wpos.append(wpos_t)
                work_pos.append(pos_t)
                work_rot.append(_tuple_rot3(rot))
                work_vel.append(_tuple_vec3(lin))
                work_ang.append(_tuple_vec3(ang))
                if need_contacts:
                    if hasattr(obj, "read_substep_contacts"):
                        contact, support = obj.read_substep_contacts(robot_contacts)
                    else:
                        contact, support = None, {}
                    work_contacts.append((contact, support))
            if has_catch and idx < max_adv_frames and not initial_failure:
                cobj = objects[catch_id] if objects is not None else scene.get(catch_id)
                cpos, _, crot, _, _ = cobj.read_substep_kinematics(dt)
                cw = _tuple_vec3(cpos)
                c_local = (cw[0] - ox, cw[1] - oy, cw[2] - oz) if has_offset else cw
                catch_pose = (c_local, _tuple_rot3(crot))
        else:
            state = scene.read_substep_state(
                mock_read_names,
                dt,
                now,
                joints=((valve_id, "angle_rad"),),
            )
            entities = state["entities"]
            if shared["floor_z"] is None:
                if hasattr(scene, "get"):
                    try:
                        cs = scene.get(catchsite_id)
                        shared["floor_z"] = float(
                            cs.spec.position[2]
                            - oz
                            + cs.spec.parameters.get("support_height_m", 0.0)
                        )
                    except (KeyError, AttributeError):
                        shared["floor_z"] = 0.0
                else:
                    shared["floor_z"] = 0.0
            valve_ent = entities.get(valve_id)
            if valve_ent is not None and "angle_rad" in valve_ent:
                angle = float(valve_ent["angle_rad"])
            else:
                angle = base_valve_angle
            work_pos = []
            work_wpos = []
            work_rot = []
            work_vel = []
            work_ang = []
            work_contacts = None
            w_ents = []
            d_ents = (
                tuple(_snapshot_mock_entity(entities[dname]) for dname in dest_ids)
                if not require_catch
                else ()
            )
            if shared["half_sizes"] is None:
                shared["half_sizes"] = tuple(
                    _tuple_vec3(entities[name]["half_size"]) for name in work_ids
                )
            half_sizes = shared["half_sizes"]
            for name in work_ids:
                ent = entities[name]
                snap = _snapshot_mock_entity(ent)
                pos_t = snap["position"]
                wpos_t = (pos_t[0] + ox, pos_t[1] + oy, pos_t[2] + oz) if has_offset else pos_t
                work_pos.append(pos_t)
                work_wpos.append(wpos_t)
                work_rot.append(snap["rotation"])
                work_vel.append(snap["velocity"])
                work_ang.append(snap["angular_velocity"])
                w_ents.append(snap)
            mock_entities = (tuple(w_ents), d_ents)
            if has_catch and idx < max_adv_frames and not initial_failure:
                if hasattr(scene, "get"):
                    cobj = scene.get(catch_id)
                    cpos, _, crot, _, _ = cobj.read_substep_kinematics(dt)
                    cw = _tuple_vec3(cpos)
                    c_local = (cw[0] - ox, cw[1] - oy, cw[2] - oz) if has_offset else cw
                    catch_pose = (c_local, _tuple_rot3(crot))
                elif catch_id in entities:
                    cent = entities[catch_id]
                    catch_pose = (_tuple_vec3(cent["position"]), _tuple_rot3(cent["rotation"]))

        opening = float(task._valve_opening(angle))
        closed = opening == 0.0
        flow_before_adv = shared["flow_possible"]
        stream_active_for_adv = (
            idx < max_adv_frames and not initial_failure and (flow_before_adv or opening > 0.0)
        )
        if closed and shared["first_closed_now"] is None:
            shared["first_closed_now"] = now
        earliest_since = start_since if start_since is not None else shared["first_closed_now"]
        need_delivery_ray = (
            not require_catch
            and closed
            and flow_before_adv
            and earliest_since is not None
            and (now - earliest_since >= required_dwell_s - 1e-8)
        )

        stream_candidates = ()
        supply_ray_data = None
        has_ray_query = False
        if stream_active_for_adv or need_delivery_ray:
            rays_attr = getattr(scene, "rays", None)
            has_ray_query = bool(hasattr(scene, "get_ray_results") and rays_attr)
            supply_ray_spec = next(
                (r for r in (rays_attr or ()) if getattr(r, "ray_id", None) == "supply"),
                None,
            )
            if stream_active_for_adv:
                sh_xy = shared["stream_half_xy"]
                if sh_xy is None:
                    sh_xy = shared["stream_half_xy"] = task._stream_half_xy()
                stream_distance = (
                    float(supply_ray_spec.distance_m)
                    if supply_ray_spec is not None and hasattr(supply_ray_spec, "distance_m")
                    else max(1e-6, origin[2] - shared["floor_z"])
                )
                cands = []
                for i in range(n_work):
                    if _fast_box_overlaps_stream(
                        work_pos[i], work_rot[i], half_sizes[i], origin, sh_xy, stream_distance
                    ):
                        stub = {
                            "position": work_pos[i],
                            "rotation": work_rot[i],
                            "half_size": half_sizes[i],
                        }
                        if witness_origins(origin, sh_xy, stream_distance, stub):
                            cands.append(i)
                if cands:
                    stream_candidates = tuple(cands)

            need_adv_ray = (
                stream_active_for_adv and (bool(stream_candidates) or has_catch) and has_ray_query
            )
            need_del_ray = need_delivery_ray and hasattr(scene, "get_ray_results")
            if need_adv_ray or need_del_ray:
                supply_ray_data = _query_supply_ray(
                    scene,
                    dt,
                    work_ids,
                    work_wpos,
                    work_rot,
                    half_sizes,
                    supply_ray_spec,
                    native,
                )

        if idx < max_adv_frames and not initial_failure and opening > 0.0:
            shared["flow_possible"] = True

        return (
            float(now),
            angle,
            opening,
            tuple(work_pos),
            tuple(work_rot),
            tuple(work_vel),
            tuple(work_ang),
            tuple(work_contacts) if work_contacts is not None else None,
            stream_candidates,
            has_ray_query,
            supply_ray_data,
            catch_pose,
            mock_entities,
        )

    def reduce(frames, dt):
        from ruabench.task.shared.liquids import (
            cylindrical_retained_capacity_ml,
            ray_enters_cup,
            ray_enters_cylinder,
            retained_capacity_ml,
        )

        if getattr(task, "_substep_leak_skip_first", False):
            task._substep_leak_skip_first = False

        n_frames = len(frames)
        model = task.model
        half_sizes = shared["half_sizes"]
        floor_z = shared["floor_z"] if shared["floor_z"] is not None else 0.0
        default_flow_end = (
            base_flow_end if base_flow_end is not None else (origin[0], origin[1], floor_z)
        )
        static_dests = shared["static_dests"]

        pos_arr = np.asarray([f[3] for f in frames], dtype=np.float64)
        rot_arr = np.asarray([f[4] for f in frames], dtype=np.float64)
        vel_arr = np.asarray([f[5] for f in frames], dtype=np.float64)
        ang_arr = np.asarray([f[6] for f in frames], dtype=np.float64)
        half_arr = np.asarray(half_sizes, dtype=np.float64)

        ox_f, oy_f, oz_f = origin
        lost_any = (pos_arr[:, :, 2] < 0.60).any(axis=1).tolist()
        dist_to_leak = np.hypot(pos_arr[:, :, 0] - ox_f, pos_arr[:, :, 1] - oy_f).tolist()

        pending_at_start = int(getattr(task, "_substep_leak_pending", 0))
        adv_count = min(pending_at_start, n_frames - 1)
        last_adv_idx = adv_count - 1

        frame_pool_dry = None
        if (
            supports_postchecked_dry
            and adv_count > 0
            and not model.failure
            and not any(it["wet"] > 0 or it["wet_contact"] for it in model.items)
        ):
            max_opening = max((frames[k][2] for k in range(adv_count)), default=0.0)
            window_h = adv_count * dt * model.rate
            max_emit = max(2.0 * max_opening, model.flow) * window_h
            max_pool = max(0.0, model.pool) + max_emit
            if max_pool == 0.0:
                frame_pool_dry = [True] * n_frames
            else:
                r_eq_max = sqrt(max_pool * 1e-6 / (pi * 0.0012))
                max_radius = max(model.radius, r_eq_max)
                radius_lb = model.radius * exp(-window_h / 5.0)
                depth_ub = (
                    max_pool * 1e-6 / (pi * radius_lb * radius_lb)
                    if radius_lb > 0.0
                    else float("inf")
                )
                ext_arr = (np.abs(rot_arr) * half_arr[None, :, None, :]).sum(axis=3)
                min_x = pos_arr[:, :, 0] - ext_arr[:, :, 0]
                max_x = pos_arr[:, :, 0] + ext_arr[:, :, 0]
                min_y = pos_arr[:, :, 1] - ext_arr[:, :, 1]
                max_y = pos_arr[:, :, 1] + ext_arr[:, :, 1]
                min_z = pos_arr[:, :, 2] - ext_arr[:, :, 2]
                max_z = pos_arr[:, :, 2] + ext_arr[:, :, 2]
                dx = np.maximum(np.maximum(min_x - ox_f, ox_f - max_x), 0.0)
                dy = np.maximum(np.maximum(min_y - oy_f, oy_f - max_y), 0.0)
                r_safe = max_radius + 1e-7
                dry_mask = (
                    (dx * dx + dy * dy >= r_safe * r_safe)
                    | (max_z < floor_z - 0.001 - 1e-7)
                    | (min_z > floor_z + depth_ub + 1e-7)
                )
                finite_pose = np.isfinite(pos_arr).all(axis=2) & np.isfinite(rot_arr).all(
                    axis=(2, 3)
                )
                frame_pool_dry = (dry_mask & finite_pose).all(axis=1).tolist()

        if not require_catch and static_dests is not None:
            dest_pos = np.asarray([d["position"] for d in static_dests], dtype=np.float64)
            dest_frame = np.asarray([d["rotation"] for d in static_dests], dtype=np.float64)
            dest_half_xy = np.asarray([d["half_size"][:2] for d in static_dests], dtype=np.float64)
            dest_vel = np.asarray([d["velocity"] for d in static_dests], dtype=np.float64)
            dest_ang = np.asarray([d["angular_velocity"] for d in static_dests], dtype=np.float64)
            dest_fzz = dest_frame[:, 2, 2]
            valid_fzz = np.abs(dest_fzz) > 1e-12
            dest_floor_m = np.where(
                valid_fzz,
                (
                    np.asarray([d["floor_z"] for d in static_dests], dtype=np.float64)
                    - dest_pos[:, 2]
                )
                / np.where(valid_fzz, dest_fzz, 1.0),
                0.0,
            )
            rel_vel = vel_arr - dest_vel[None, :, :]
            rel_ang = ang_arr - dest_ang[None, :, :]
            speed_ok = (rel_vel * rel_vel).sum(axis=2) < (0.06 + 1e-7) ** 2
            spin_ok = (rel_ang * rel_ang).sum(axis=2) < (0.3 + 1e-7) ** 2
            delta = pos_arr - dest_pos[None, :, :]
            center = np.einsum("kji,mkj->mki", dest_frame, delta)
            inside_ok = (np.abs(center[:, :, :2]) <= dest_half_xy[None, :, :] + (0.001 + 1e-6)).all(
                axis=2
            )
            rel_z = np.einsum("ka,mkab->mkb", dest_frame[:, :, 2], rot_arr)
            ext_z = (np.abs(rel_z) * half_arr[None, :, :]).sum(axis=2)
            floor_ok = np.where(
                valid_fzz[None, :],
                np.abs((center[:, :, 2] - ext_z) - dest_floor_m[None, :]) <= (0.012 + 1e-6),
                True,
            )
            candidate_ready = (speed_ok & spin_ok & inside_ok & floor_ok).all(axis=1).tolist()
        else:
            candidate_ready = [True] * n_frames

        for idx, frame in enumerate(frames):
            (
                now,
                angle,
                opening,
                work_pos,
                work_rot,
                work_vel,
                work_ang,
                work_contacts,
                stream_candidates,
                has_ray_query,
                supply_ray_data,
                catch_pose,
                mock_entities,
            ) = frame

            def _build_delivery():
                delivery_map = {}
                for i in range(n_work):
                    name = work_ids[i]
                    dest = dest_ids[i]
                    if mock_entities is not None:
                        parcel = mock_entities[0][i]
                        pad = mock_entities[1][i]
                    else:
                        contact, support = work_contacts[i]
                        parcel = {
                            "position": work_pos[i],
                            "rotation": work_rot[i],
                            "velocity": work_vel[i],
                            "angular_velocity": work_ang[i],
                            "half_size": half_sizes[i],
                            "grasped": is_contact_grasped(contact),
                            "contact_force_n": contact,
                            "support_contact_n": {
                                sname: hypot(*vec) for sname, vec in support.items()
                            },
                            "support_contact_force_w": support,
                        }
                        pad = static_dests[i]
                    delivery_map[name] = task._parcel_placement_checks(parcel, pad, name, dest)
                return delivery_map

            # 1. Post-physics delivery / terminal event check at `now` (matches step_substep_events).
            if not require_catch and getattr(task, "_delivery_terminal", None) is None:
                closed = opening == 0.0
                if model.on and not model.failure:
                    task.since = None
                elif not model.failure:
                    if not closed or not candidate_ready[idx]:
                        task.since = None
                    else:
                        delivery = _build_delivery()
                        if not all(map(placement_ready, delivery.values())):
                            task.since = None
                        else:
                            if task.since is None:
                                task.since = now
                            if now - task.since >= required_dwell_s - 1e-8:
                                if model.flow > 0 or model.pool > 0:
                                    base = model.last_sample
                                    ray_eid = (
                                        supply_ray_data[0]
                                        if (model.flow > 0 and supply_ray_data is not None)
                                        else ""
                                    )
                                    ray_fp = (
                                        supply_ray_data[3]
                                        if (model.flow > 0 and supply_ray_data is not None)
                                        else ()
                                    )
                                    water_sample = {
                                        "pool_surface_z": base["pool_surface_z"],
                                        "pool_origin_xy": base["pool_origin_xy"],
                                        "items": [
                                            {
                                                "pool_vertices": box_vertices(
                                                    {
                                                        "position": work_pos[i],
                                                        "rotation": work_rot[i],
                                                        "half_size": half_sizes[i],
                                                    }
                                                ).tolist(),
                                                "stream_hit": (
                                                    work_ids[i] == ray_eid or work_ids[i] in ray_fp
                                                ),
                                            }
                                            for i in range(n_work)
                                        ],
                                    }
                                    model.record_water_contacts(model.water_contacts(water_sample))
                                    if (
                                        model.failure
                                        and idx > 0
                                        and idx - 1 <= last_adv_idx
                                        and model.last_sample
                                    ):
                                        prev_pos = frames[idx - 1][3]
                                        prev_rot = frames[idx - 1][4]
                                        last_items = model.last_sample.get("items", ())
                                        for i, item in enumerate(last_items):
                                            if "pool_vertices" not in item:
                                                item["pool_vertices"] = box_vertices(
                                                    {
                                                        "position": prev_pos[i],
                                                        "rotation": prev_rot[i],
                                                        "half_size": half_sizes[i],
                                                    }
                                                ).tolist()
                                if model.failure:
                                    result = TaskResult(TaskStatus.FAILURE, model.failure)
                                else:
                                    result = TaskResult(TaskStatus.SUCCESS, "process_complete")
                                task._delivery_terminal = task._delivery_result(
                                    result, delivery, closed, now
                                )
                else:
                    delivery = _build_delivery()
                    result = TaskResult(TaskStatus.FAILURE, model.failure)
                    task._delivery_terminal = task._delivery_result(result, delivery, closed, now)

            done_terminal = require_catch or getattr(task, "_delivery_terminal", None) is not None
            if done_terminal and model.failure:
                remaining_adv = max(0, (n_frames - 1) - idx)
                pending_now = getattr(task, "_substep_leak_pending", 0)
                if pending_now > 0 and remaining_adv > 0:
                    task._substep_leak_pending = max(0, pending_now - remaining_adv)
                break

            # 2. Causal leak advance before substep `idx + 1` (matches advance_leak_substep).
            if idx < n_frames - 1:
                pending = getattr(task, "_substep_leak_pending", 0)
                if pending > 0:
                    task._substep_leak_pending = pending - 1
                    if not model.failure:
                        stream_active = model.flow > 0 or opening > 0.0
                        need_pool_verts = model.pool > 0 or stream_active
                        is_dry = bool(
                            frame_pool_dry is not None
                            and frame_pool_dry[idx]
                            and not stream_candidates
                            and not lost_any[idx]
                        )
                        need_verts_now = need_pool_verts and (
                            not is_dry or idx == last_adv_idx or lost_any[idx]
                        )
                        items = []
                        for i in range(n_work):
                            entry = {
                                "p": work_pos[i],
                                "distance_to_leak": dist_to_leak[idx][i],
                                "stream_hit": False,
                            }
                            if need_verts_now:
                                entry["pool_vertices"] = box_vertices(
                                    {
                                        "position": work_pos[i],
                                        "rotation": work_rot[i],
                                        "half_size": half_sizes[i],
                                    }
                                ).tolist()
                            items.append(entry)

                        caught = False
                        catch_capacity = 90
                        flow_end = list(default_flow_end)
                        supply = supply_ray_data if (stream_active and has_ray_query) else None
                        if stream_active and (stream_candidates or has_catch):
                            if has_ray_query:
                                if supply is not None:
                                    if supply[2] is not None:
                                        flow_end = list(supply[2])
                                    ray_confirmed = set(supply[3])
                                    if supply[0]:
                                        ray_confirmed.add(supply[0])
                                    for ci in stream_candidates:
                                        if work_ids[ci] in ray_confirmed:
                                            items[ci]["stream_hit"] = True
                            else:
                                for ci in stream_candidates:
                                    items[ci]["stream_hit"] = True

                        if has_catch and catch_pose is not None:
                            c_local, crot = catch_pose
                            cylindrical = catch_vessel.get("shape") == "cylinder"
                            capacity = (
                                cylindrical_retained_capacity_ml(
                                    crot,
                                    radius=catch_vessel["inner_radius_m"],
                                    height=catch_vessel["rim_m"] - catch_vessel["floor_m"],
                                )
                                if cylindrical
                                else retained_capacity_ml(crot)
                            )
                            catch_capacity = min(90, capacity)
                            if supply is not None:
                                caught = (
                                    supply[0] == catch_id
                                    and supply[1] == ("collision_floor" if cylindrical else "floor")
                                    and (
                                        ray_enters_cylinder(
                                            origin,
                                            c_local,
                                            crot,
                                            radius=catch_vessel["inner_radius_m"],
                                            rim=catch_vessel["rim_m"],
                                        )
                                        if cylindrical
                                        else ray_enters_cup(origin, c_local, crot)
                                    )
                                )
                                if caught:
                                    flow_end[2] += (
                                        model.caught
                                        * 1e-6
                                        / catch_vessel.get("section_area_m2", 0.048**2)
                                    )
                        flow_end[2] = min(oz_f, flow_end[2])
                        substep_sample = {
                            "items": items,
                            "valve_angle_rad": angle,
                            "valve_opening": opening,
                            "caught": caught,
                            "catch_capacity_ml": catch_capacity,
                            "pool_surface_z": floor_z,
                            "pool_origin_xy": [ox_f, oy_f],
                            "flow_start": [ox_f, oy_f, oz_f],
                            "flow_end": flow_end,
                        }
                        if is_dry:
                            model.advance(
                                dt, substep_sample, prechecked_dry=True, postchecked_dry=True
                            )
                        else:
                            model.advance(dt, substep_sample)

    return ScoreWindow(task, length, observe, reduce, process_only=True)

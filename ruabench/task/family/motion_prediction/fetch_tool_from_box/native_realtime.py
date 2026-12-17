"""Realtime visual raycasting and per-slot toolbox measurements."""

import numpy as np

from ruabench.core.state import contact_forces_by_arm
from ruabench.core.types import Pose

from .bridge import MissingCapability, numbers
from .schema import MEASUREMENT_SCHEMA, lid_angle


def rotation(pose):
    w, x, y, z = pose.orientation_wxyz
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


class _VisualMeshRaycaster:
    """Exact Moller-Trumbore USD visual-mesh raycaster for B-TOOLBOX-01 realtime mode."""

    def __init__(self, world, camera_cfg, paths, offset=(0.0, 0.0, 0.0)):
        import math

        from pxr import Usd, UsdGeom

        self.world = world
        self.paths = dict(paths)
        self.offset = np.asarray(offset, dtype=float)
        self.cam_pos = np.asarray(camera_cfg.position_m, dtype=float)
        target_m = camera_cfg.get("target_m")
        if target_m is not None:
            fwd = np.asarray(target_m, dtype=float) - self.cam_pos
            fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-12)
            up_ref = np.array([0.0, 0.0, 1.0])
            if abs(float(fwd @ up_ref)) > 0.999:
                up_ref = np.array([0.0, 1.0, 0.0])
            right = np.cross(fwd, up_ref)
            right = right / max(float(np.linalg.norm(right)), 1e-12)
            up = np.cross(right, fwd)
        else:
            cam_pose = Pose(tuple(camera_cfg.position_m), tuple(camera_cfg.orientation_wxyz))
            rot = rotation(cam_pose)
            right, up, fwd = rot[:, 0], rot[:, 1], -rot[:, 2]
        self.cam_right = right
        self.cam_up = up
        self.cam_fwd = fwd
        self.tan_half_vfov = math.tan(math.radians(float(camera_cfg.vertical_fov_degrees)) * 0.5)
        aspect = float(camera_cfg.width) / max(1.0, float(camera_cfg.height))
        self.tan_half_hfov = self.tan_half_vfov * aspect

        stage = world.sim.stage
        cache = UsdGeom.XformCache()
        self.entity_bvh: dict[str, tuple] = {}
        self.entity_slabs: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
        self.entity_local_aabb: dict[str, np.ndarray] = {}
        self.tool_sample_points: dict[str, np.ndarray] = {}
        self.robot_link_bvh: dict[tuple[str, str], tuple[int, np.ndarray, tuple]] = {}

        def collect_inscribed_slabs(root_path: str) -> list[tuple[np.ndarray, np.ndarray]]:
            # Axis-aligned opaque sheet-metal slabs authored as Cube prims under box/lid
            root = stage.GetPrimAtPath(root_path)
            if not root.IsValid():
                return []
            root_inv = cache.GetLocalToWorldTransform(root).GetInverse()
            slabs = []
            for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
                if not prim.IsA(UsdGeom.Cube):
                    continue
                half_s = 0.5 * float(UsdGeom.Cube(prim).GetSizeAttr().Get() or 2.0)
                rel_tf = np.array(cache.GetLocalToWorldTransform(prim) * root_inv, dtype=np.float64)
                lin = rel_tf[:3, :3]
                off = np.abs(lin - np.diag(np.diag(lin))).max()
                if off > 1e-5:
                    continue
                ext = np.abs(np.diag(lin)) * half_s
                cen = rel_tf[3, :3]
                # Inset 0.5 mm in X/Y so slab stays strictly inside rolled edges of the visual mesh
                inset = np.array([min(0.0005, ext[0] * 0.1), min(0.0005, ext[1] * 0.1), 0.0])
                slabs.append((cen - ext + inset, cen + ext - inset))
            return slabs

        def collect_tris(root_path: str) -> np.ndarray:
            root = stage.GetPrimAtPath(root_path)
            if not root.IsValid():
                return np.zeros((0, 3, 3), dtype=np.float64)
            root_inv = cache.GetLocalToWorldTransform(root).GetInverse()
            tris_list = []
            for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
                if not prim.IsA(UsdGeom.Mesh):
                    continue
                img = UsdGeom.Imageable(prim)
                purpose = img.ComputePurpose()
                if purpose not in (UsdGeom.Tokens.default_, UsdGeom.Tokens.render):
                    continue
                if img.ComputeVisibility() == UsdGeom.Tokens.invisible:
                    continue
                mesh = UsdGeom.Mesh(prim)
                pts = mesh.GetPointsAttr().Get()
                counts = mesh.GetFaceVertexCountsAttr().Get()
                indices = mesh.GetFaceVertexIndicesAttr().Get()
                if not pts or not counts or not indices:
                    continue
                rel_tf = cache.GetLocalToWorldTransform(prim) * root_inv
                mat = np.array(rel_tf, dtype=np.float64)
                pts_np = np.asarray(pts, dtype=np.float64)
                verts = pts_np @ mat[:3, :3] + mat[3, :3]
                counts_np = np.asarray(counts, dtype=np.int32)
                idx_np = np.asarray(indices, dtype=np.int32)
                if np.all(counts_np == 3):
                    faces = idx_np.reshape(-1, 3)
                else:
                    cursor = 0
                    faces_l = []
                    for c in counts_np:
                        f = idx_np[cursor : cursor + c]
                        cursor += c
                        for k in range(1, c - 1):
                            faces_l.append((f[0], f[k], f[k + 1]))
                    faces = (
                        np.asarray(faces_l, dtype=np.int32)
                        if faces_l
                        else np.zeros((0, 3), dtype=np.int32)
                    )
                if len(faces):
                    tris_list.append(verts[faces])
            if not tris_list:
                return np.zeros((0, 3, 3), dtype=np.float64)
            return np.concatenate(tris_list, axis=0)

        # Test lid BEFORE toolbox so closed-lid rays terminate immediately on the 13k-tri lid!
        ordered_names = [n for n in ("lid", "toolbox", "wrench", "pliers") if n in self.paths]
        for name in self.paths:
            if name not in ordered_names:
                ordered_names.append(name)

        for name in ordered_names:
            rpath = self.paths[name]
            tris = collect_tris(rpath)
            if name in ("wrench", "pliers"):
                if len(tris):
                    centroids = tris.mean(axis=1)
                    n_samples = min(64, len(centroids))
                    idx = np.linspace(0, len(centroids) - 1, n_samples, dtype=int)
                    center = centroids.mean(axis=0)
                    pts = centroids[idx] * 0.98 + center * 0.02
                    self.tool_sample_points[name] = pts
                else:
                    self.tool_sample_points[name] = np.zeros((1, 3), dtype=np.float64)
                # Bound tool-vs-tool mutual occlusion mesh size without punching holes in box/lid
                if len(tris) > 4096:
                    tris = tris[:: max(1, len(tris) // 4096)]
            if len(tris):
                flat = tris.reshape(-1, 3)
                lo, hi = flat.min(axis=0), flat.max(axis=0)
                corners = np.array(
                    [
                        [x, y, z]
                        for x in (lo[0], hi[0])
                        for y in (lo[1], hi[1])
                        for z in (lo[2], hi[2])
                    ],
                    dtype=np.float64,
                )
                self.entity_local_aabb[name] = corners
                self.entity_bvh[name] = self._build_bvh(tris, leaf_size=96)
                if name in ("lid", "toolbox"):
                    self.entity_slabs[name] = collect_inscribed_slabs(rpath)

        for arm_id, arm in world.robots.items():
            body_names = list(arm.articulation.body_names)
            for link_idx, link_name in enumerate(body_names):
                lpath = f"{arm.prim_path}/{link_name}"
                tris = collect_tris(lpath)
                if len(tris) == 0:
                    continue
                flat = tris.reshape(-1, 3)
                lo, hi = flat.min(axis=0), flat.max(axis=0)
                corners = np.array(
                    [
                        [x, y, z]
                        for x in (lo[0], hi[0])
                        for y in (lo[1], hi[1])
                        for z in (lo[2], hi[2])
                    ],
                    dtype=np.float64,
                )
                self.robot_link_bvh[(arm_id, link_name)] = (
                    link_idx,
                    corners,
                    self._build_bvh(tris, leaf_size=96),
                )

    @staticmethod
    def _build_bvh(tris: np.ndarray, leaf_size: int = 96) -> tuple:
        tri_min = tris.min(axis=1)
        tri_max = tris.max(axis=1)
        tri_cen = 0.5 * (tri_min + tri_max)
        v0 = np.ascontiguousarray(tris[:, 0])
        e1 = np.ascontiguousarray(tris[:, 1] - tris[:, 0])
        e2 = np.ascontiguousarray(tris[:, 2] - tris[:, 0])
        nodes_bmin, nodes_bmax, nodes_left, nodes_right, nodes_leaf, leaves = [], [], [], [], [], []

        def build(idxs: np.ndarray) -> int:
            nid = len(nodes_bmin)
            bmin = tri_min[idxs].min(axis=0)
            bmax = tri_max[idxs].max(axis=0)
            nodes_bmin.append(bmin)
            nodes_bmax.append(bmax)
            nodes_left.append(-1)
            nodes_right.append(-1)
            nodes_leaf.append(-1)
            if len(idxs) <= leaf_size:
                nodes_leaf[nid] = len(leaves)
                leaves.append((v0[idxs], e1[idxs], e2[idxs]))
                return nid
            axis = int(np.argmax(bmax - bmin))
            order = idxs[np.argsort(tri_cen[idxs, axis])]
            mid = len(order) // 2
            nodes_left[nid] = build(order[:mid])
            nodes_right[nid] = build(order[mid:])
            return nid

        build(np.arange(len(tris), dtype=np.int32))
        return (
            np.asarray(nodes_bmin, dtype=np.float64),
            np.asarray(nodes_bmax, dtype=np.float64),
            np.asarray(nodes_left, dtype=np.int32),
            np.asarray(nodes_right, dtype=np.int32),
            np.asarray(nodes_leaf, dtype=np.int32),
            leaves,
        )

    @staticmethod
    def _segments_hit_aabb(
        origin: np.ndarray, dirs: np.ndarray, aabb_min: np.ndarray, aabb_max: np.ndarray
    ) -> np.ndarray:
        inv_d = np.where(
            np.abs(dirs) > 1e-12, 1.0 / np.where(np.abs(dirs) > 1e-12, dirs, 1.0), np.inf
        )
        t1 = (aabb_min - origin) * inv_d
        t2 = (aabb_max - origin) * inv_d
        tmin = np.maximum(np.minimum(t1, t2).max(axis=1), 1e-4)
        tmax = np.minimum(np.maximum(t1, t2).min(axis=1), 1.0 - 1e-4)
        zero_out = (np.abs(dirs) <= 1e-12) & ((origin < aabb_min) | (origin > aabb_max))
        return (tmax >= tmin) & (~np.any(zero_out, axis=1))

    @staticmethod
    def _rays_occluded_by_bvh(origin: np.ndarray, dirs: np.ndarray, bvh: tuple) -> np.ndarray:
        m = len(dirs)
        blocked = np.zeros(m, dtype=bool)
        if m == 0 or bvh is None:
            return blocked
        nbmin, nbmax, nleft, nright, nleaf, leaves = bvh
        inv_dirs = np.where(
            np.abs(dirs) > 1e-12, 1.0 / np.where(np.abs(dirs) > 1e-12, dirs, 1.0), np.inf
        )
        zero_mask = np.abs(dirs) <= 1e-12
        stack = [(0, np.arange(m, dtype=np.int32))]
        while stack:
            nid, r_idxs = stack.pop()
            r_idxs = r_idxs[~blocked[r_idxs]]
            if len(r_idxs) == 0:
                continue
            bmin = nbmin[nid]
            bmax = nbmax[nid]
            inv_d = inv_dirs[r_idxs]
            t1 = (bmin - origin) * inv_d
            t2 = (bmax - origin) * inv_d
            tmin = np.maximum(np.minimum(t1, t2).max(axis=1), 1e-4)
            tmax = np.minimum(np.maximum(t1, t2).min(axis=1), 0.998)
            z_out = zero_mask[r_idxs] & ((origin < bmin) | (origin > bmax))
            hit = (tmax >= tmin) & (~np.any(z_out, axis=1))
            if not np.any(hit):
                continue
            hit_r = r_idxs[hit]
            leaf_id = nleaf[nid]
            if leaf_id >= 0:
                v0, e1, e2 = leaves[leaf_id]
                s = origin - v0  # [T, 3]
                q_all = np.cross(s, e1)  # [T, 3] - ray-independent!
                t_num = np.einsum("tj,tj->t", e2, q_all)  # [T] - ray-independent!
                d_sub = dirs[hit_r]  # [R, 3]
                # h = d x e2 -> a = e1 . (d x e2) = d . (e2 x e1) = -d . (e1 x e2)
                n_tri = np.cross(e2, e1)  # [T, 3]
                a = d_sub @ n_tri.T  # [R, T]
                inv_a = np.where(np.abs(a) > 1e-12, 1.0 / np.where(np.abs(a) > 1e-12, a, 1.0), 0.0)
                t = t_num[None, :] * inv_a  # [R, T]
                # Filter (R, T) pairs that actually hit t in (1e-4, 0.998) BEFORE computing u, v!
                rt_cand = (np.abs(a) > 1e-12) & (t > 1e-4) & (t < 0.998)
                if np.any(rt_cand):
                    ri, ti = np.nonzero(rt_cand)
                    ia = inv_a[ri, ti]
                    v = ia * np.einsum("ij,ij->i", d_sub[ri], q_all[ti])
                    kv = (v >= 0.0) & (v <= 1.0)
                    if np.any(kv):
                        ri2, ti2, ia2, v2 = ri[kv], ti[kv], ia[kv], v[kv]
                        # u = ia * (s . (d x e2)) = ia * (d . (e2 x s))
                        u = ia2 * np.einsum("ij,ij->i", d_sub[ri2], np.cross(e2[ti2], s[ti2]))
                        hit_mask = (u >= 0.0) & (u + v2 <= 1.0)
                        if np.any(hit_mask):
                            blocked[hit_r[ri2[hit_mask]]] = True
            else:
                # Push farther child first so nearer child is popped first!
                lc, rc = nleft[nid], nright[nid]
                dl = np.linalg.norm(0.5 * (nbmin[lc] + nbmax[lc]) - origin)
                dr = np.linalg.norm(0.5 * (nbmin[rc] + nbmax[rc]) - origin)
                if dl <= dr:
                    stack.append((rc, hit_r))
                    stack.append((lc, hit_r))
                else:
                    stack.append((lc, hit_r))
                    stack.append((rc, hit_r))
        return blocked

    def compute_visibility(self, state: dict) -> dict:
        entities = state["entities"]
        occluders: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for ename, corners in self.entity_local_aabb.items():
            ent = entities[ename]
            rot = np.asarray(ent["rotation"], dtype=np.float64)
            pos = np.asarray(ent["position"], dtype=np.float64)
            w_corners = corners @ rot.T + pos
            occluders.append((ename, w_corners.min(axis=0), w_corners.max(axis=0), rot, pos))

        robot_occluders: (
            list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple]] | None
        ) = None

        counts: dict[str, int] = {}
        for tool_name in ("wrench", "pliers"):
            ent = entities[tool_name]
            t_rot = np.asarray(ent["rotation"], dtype=np.float64)
            t_pos = np.asarray(ent["position"], dtype=np.float64)
            pts_w = self.tool_sample_points[tool_name] @ t_rot.T + t_pos
            rel = pts_w - self.cam_pos
            z_cam = rel @ self.cam_fwd
            x_cam = rel @ self.cam_right
            y_cam = rel @ self.cam_up
            in_frustum = (
                (z_cam > 0.02)
                & (np.abs(x_cam) <= z_cam * self.tan_half_hfov)
                & (np.abs(y_cam) <= z_cam * self.tan_half_vfov)
            )
            active_dirs = rel[in_frustum]
            if len(active_dirs) == 0:
                counts[tool_name] = 0
                continue
            alive = np.ones(len(active_dirs), dtype=bool)
            for ename, bmin, bmax, rot, pos in occluders:
                if ename == tool_name or not np.any(alive):
                    continue
                cand_idx = np.flatnonzero(alive)
                sub_dirs = active_dirs[cand_idx]
                hit_box = self._segments_hit_aabb(self.cam_pos, sub_dirs, bmin, bmax)
                if not np.any(hit_box):
                    continue
                test_idx = cand_idx[hit_box]
                local_origin = (self.cam_pos - pos) @ rot
                local_dirs = active_dirs[test_idx] @ rot
                slabs = self.entity_slabs.get(ename)
                if slabs:
                    slab_hit = np.zeros(len(test_idx), dtype=bool)
                    for smin, smax in slabs:
                        rem = np.flatnonzero(~slab_hit)
                        if len(rem) == 0:
                            break
                        slab_hit[rem] = self._segments_hit_aabb(
                            local_origin, local_dirs[rem], smin, smax
                        )
                    alive[test_idx[slab_hit]] = False
                    rem_mask = ~slab_hit
                    if not np.any(rem_mask):
                        continue
                    test_idx = test_idx[rem_mask]
                    local_dirs = local_dirs[rem_mask]
                occ = self._rays_occluded_by_bvh(local_origin, local_dirs, self.entity_bvh[ename])
                alive[test_idx[occ]] = False
            if np.any(alive):
                if robot_occluders is None:
                    robot_occluders = []
                    for arm_id, arm in self.world.robots.items():
                        art = arm.articulation
                        raw_tf = getattr(art, "_ruabench_link_transforms", None)
                        if raw_tf is not None:
                            link_rows = raw_tf[arm.env_index]
                            is_xyzw = True
                        else:
                            link_rows = (
                                art.data.body_link_pose_w[arm.env_index].detach().cpu().numpy()
                            )
                            is_xyzw = False
                        for (aid, _lname), (lidx, corners, lbvh) in self.robot_link_bvh.items():
                            if aid != arm_id:
                                continue
                            row = link_rows[lidx]
                            pos = np.array(
                                [
                                    float(row[0]) - self.offset[0],
                                    float(row[1]) - self.offset[1],
                                    float(row[2]) - self.offset[2],
                                ],
                                dtype=np.float64,
                            )
                            if is_xyzw:
                                qx, qy, qz, qw = (
                                    float(row[3]),
                                    float(row[4]),
                                    float(row[5]),
                                    float(row[6]),
                                )
                            else:
                                qw, qx, qy, qz = (
                                    float(row[3]),
                                    float(row[4]),
                                    float(row[5]),
                                    float(row[6]),
                                )
                            rot = rotation(Pose((0.0, 0.0, 0.0), (qw, qx, qy, qz)))
                            w_corners = corners @ rot.T + pos
                            robot_occluders.append(
                                (w_corners.min(axis=0), w_corners.max(axis=0), rot, pos, lbvh)
                            )
                for bmin, bmax, rot, pos, lbvh in robot_occluders:
                    if not np.any(alive):
                        break
                    cand_idx = np.flatnonzero(alive)
                    sub_dirs = active_dirs[cand_idx]
                    hit_box = self._segments_hit_aabb(self.cam_pos, sub_dirs, bmin, bmax)
                    if not np.any(hit_box):
                        continue
                    test_idx = cand_idx[hit_box]
                    local_origin = (self.cam_pos - pos) @ rot
                    local_dirs = active_dirs[test_idx] @ rot
                    occ = self._rays_occluded_by_bvh(local_origin, local_dirs, lbvh)
                    alive[test_idx[occ]] = False
            counts[tool_name] = int(alive.sum())

        return {
            "time_s": float(state["sim_time_s"]),
            "visible_tools": [name for name, cnt in counts.items() if cnt >= 3],
            "pixel_counts": counts,
        }


class RealtimeToolboxSlotObserver:
    """Per-slot observer populating toolbox_measurements via usd_visual_mesh_raycast."""

    def __init__(self, slot, camera_cfg, grasp_offset: Pose, drop_bindings: dict | None):
        from pxr import UsdPhysics

        self.slot = slot
        self.world = slot.world
        self.task = slot.task
        self.grasp_offset = grasp_offset
        self.drop_bindings = drop_bindings
        self.paths = {
            name: self.world.scene.objects[name].prim_path
            for name in ("toolbox", "lid", "wrench", "pliers")
        }
        box_parent = self.paths["toolbox"].rsplit("/", 1)[0]
        joint_prim = self.world.sim.stage.GetPrimAtPath(box_parent + "/lid_joint")
        if not joint_prim.IsValid():
            joint_prim = self.world.sim.stage.GetPrimAtPath("/World/Toolbox/Asset/lid_joint")
        self.joint = UsdPhysics.RevoluteJoint(joint_prim)
        if not self.joint:
            raise MissingCapability("native passive lid joint is absent")
        self.local_pos0 = np.asarray(self.joint.GetLocalPos0Attr().Get(), dtype=np.float64)
        self.local_pos1 = np.asarray(self.joint.GetLocalPos1Attr().Get(), dtype=np.float64)
        body_paths = [
            str(self.joint.GetBody0Rel().GetTargets()[0]),
            str(self.joint.GetBody1Rel().GetTargets()[0]),
        ]
        self.unbreakable_and_bound = bool(
            self.joint.GetBreakForceAttr().Get() > 1e30
            and self.joint.GetBreakTorqueAttr().Get() > 1e30
            and body_paths == [self.paths["toolbox"], self.paths["lid"]]
        )
        self.enabled_attr = self.joint.GetJointEnabledAttr()
        self.raycaster = _VisualMeshRaycaster(
            self.world, camera_cfg, self.paths, offset=slot.offset
        )
        self.last_vis: dict | None = None
        self.last_lid_angle: float | None = None

    def read_substep_grasp_position(self):
        """Use the same calibrated left grasp frame as the full observation."""
        hand = self.world.robots["left"].read_substep_hand_pose()
        if hand is None:
            return None
        return Pose(*hand).compose(self.grasp_offset).position_m

    def invalidate_visibility(self):
        self.last_vis = None
        self.last_lid_angle = None

    def augment_state(self, state: dict) -> dict:
        box_state = state["entities"]["toolbox"]
        if len(box_state.get("half_size", ())) == 4:
            box_state["floor_half_height_m"] = box_state["half_size"][3]
            box_state["half_size"] = box_state["half_size"][:3]

        now = float(state["sim_time_s"])
        box, lid = state["entities"]["toolbox"], state["entities"]["lid"]
        cur_angle = lid_angle(box, lid)
        if (
            self.last_vis is None
            or now < self.last_vis["time_s"]
            or (now - self.last_vis["time_s"]) >= 0.075
            or self.last_lid_angle is None
            or abs(cur_angle - self.last_lid_angle) >= 0.025
        ):
            self.last_vis = self.raycaster.compute_visibility(state)
            self.last_lid_angle = cur_angle

        contacts = {name: {} for name in ("left", "right")}
        for name in ("lid", "wrench", "pliers"):
            raw = contact_forces_by_arm(state["entities"][name]) or None
            if not isinstance(raw, dict) or set(raw) != {"left", "right"}:
                raise MissingCapability(f"four measured finger contacts missing for {name}")
            for arm in contacts:
                values = numbers([raw[arm]["left_finger_n"], raw[arm]["right_finger_n"]], (2,))
                if min(values) < 0:
                    raise MissingCapability("negative contact magnitude")
                contacts[arm][name] = values.tolist()

        anchor0 = np.asarray(box["position"]) + np.asarray(box["rotation"]) @ self.local_pos0
        anchor1 = np.asarray(lid["position"]) + np.asarray(lid["rotation"]) @ self.local_pos1
        anchor_error = float(np.linalg.norm(anchor0 - anchor1))
        connected = bool(
            self.unbreakable_and_bound
            and self.enabled_attr.Get() is not False
            and anchor_error < 0.005
        )
        state["toolbox_measurements"] = {
            "schema": MEASUREMENT_SCHEMA,
            "finger_contacts_n": contacts,
            "joint_connected": connected,
            "joint_anchor_error_m": anchor_error,
            "joint_evidence": "enabled unbreakable body-to-body constraint and measured anchors",
            "visibility_checked": True,
            "visibility_source": "usd_visual_mesh_raycast",
            "visibility_time_s": self.last_vis["time_s"],
            "visible_tools": list(self.last_vis["visible_tools"]),
            "visible_pixel_counts": dict(self.last_vis["pixel_counts"]),
        }
        if "delivery_pad" in state["entities"]:
            robot = state["robots"]["left"]
            grasp = Pose(tuple(robot["hand_position"]), tuple(robot["hand_quaternion"])).compose(
                self.grasp_offset
            )
            state["toolbox_measurements"]["delivery"] = {
                "schema": "b_toolbox.delivery.v1",
                "arm_id": "left",
                "grasp_position_world_m": list(grasp.position_m),
                "gripper_width_m": float(robot["finger_gap"]),
            }
        if self.drop_bindings is not None:
            surfaces = [dict(s) for s in self.drop_bindings["surfaces"]]
            surfaces.append(
                {
                    "name": "toolbox",
                    "paths": [self.paths["toolbox"]],
                    "position": box["position"],
                    "rotation": box["rotation"],
                    "half_size": box["half_size"],
                    "top_local_z_m": float(self.task.config.floor_height_m),
                    "velocity": box["velocity"],
                }
            )
            forces = state["entities"]["wrench"].get("support_contact_n", {})
            for surface in surfaces:
                value = forces.get(surface["name"])
                if (
                    (
                        not isinstance(value, (int, float, np.integer, np.floating))
                        or isinstance(value, (bool, np.bool_))
                    )
                    or not np.isfinite(value)
                    or value < 0
                ):
                    raise MissingCapability(
                        "missing measured non-delivery support channel: " + surface["name"]
                    )
                surface["force_n"] = float(value)
            state["toolbox_measurements"]["drop_supports"] = {
                "schema": "b_toolbox.drop_supports.v1",
                "time_s": state["sim_time_s"],
                "source": "named_physx_contact_matrix",
                "surfaces": surfaces,
            }
        return state

    def read_task_state(self) -> dict:
        raw = self.world.get_state()
        if any(self.slot.offset):
            local = self.slot.world.scene.get_state_pair(raw["robot"], self.slot.offset)[1]
            ox, oy, oz = self.slot.offset
            local_robots = {}
            for name, r in raw["robots"].items():
                hp = r["hand_position"]
                local_robots[name] = {
                    **r,
                    "hand_position": [hp[0] - ox, hp[1] - oy, hp[2] - oz],
                }
            state = {
                **raw,
                "entities": local,
                "robots": local_robots,
                "robot": local_robots[self.world.robot.robot_id],
            }
        else:
            state = raw
        if self.slot.start_step:
            state["sim_time_s"] -= self.slot.start_step / self.world.physics_hz
        return self.augment_state(state)

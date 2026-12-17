"""Check synchronized ARX5 trajectories and finger interpolation in world coordinates."""

from xml.etree import ElementTree

import numpy as np
from scipy.spatial.transform import Rotation

from ruabench.core.native import load_optional
from ruabench.core.types import EEGoal, clamp_measured_positions, ordered_positions

_native_bounds = getattr(load_optional("_fast_kinematics"), "swept_link_bounds", None)

# Recovery applies only to an existing sub-millimetre sphere overlap. New
# contacts still use the full sphere radius.
_MAX_RECOVERY_DEPTH_M = 0.0005


class MotionConflict(ValueError):
    """An otherwise valid interactive command needs a new path or hand target."""

    code = "motion_conflict"


class OutOfReach(MotionConflict):
    """An EE target outside the maximum reach of its kinematic chain."""

    code = "ik_no_solution"


class SharpaArm:
    """Use the same URDF, link spheres and joint order as the cuRobo worker."""

    def __init__(self, robot, kin):
        self.robot = robot
        self.arm_names = tuple(robot.joint_names)
        self.hand_names = tuple(robot.hand_joint_names)
        names = self.arm_names + self.hand_names
        base = robot.description()["base_pose"]
        self.root = np.eye(4)
        self.root[:3, 3] = base["position_m"]
        self.root[:3, :3] = Rotation.from_quat(np.roll(base["orientation_wxyz"], -1)).as_matrix()
        self.base_link = kin["base_link"]
        self.joints = []
        self.axes = np.zeros((len(names), 3))
        self.reach = {self.base_link: 0.0}
        for joint in ElementTree.parse(kin["urdf_path"]).findall("joint"):
            parent = joint.find("parent").get("link")
            child = joint.find("child").get("link")
            origin = joint.find("origin")
            pose = np.eye(4)
            pose[:3, 3] = np.fromstring(origin.get("xyz"), sep=" ")
            pose[:3, :3] = Rotation.from_euler(
                "xyz", np.fromstring(origin.get("rpy"), sep=" ")
            ).as_matrix()
            index = None
            if joint.get("type") != "fixed":
                index = names.index(joint.get("name"))
                self.axes[index] = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
            self.joints.append((parent, child, pose, index))
            # The triangle inequality bounds the TCP for every rotation, even
            # before IK has been loaded. A translating joint invalidates the bound.
            if joint.get("type") in ("fixed", "revolute", "continuous") and parent in self.reach:
                self.reach[child] = self.reach[parent] + np.linalg.norm(pose[:3, 3])
        self.links = {}
        for link in kin["collision_link_names"]:
            rows = [row for row in kin["collision_spheres"].get(link, ()) if row["radius"] > 0]
            if rows:
                self.links[link] = np.array([[*r["center"], r["radius"]] for r in rows])
        self.radii = np.concatenate([v[:, 3] for v in self.links.values()])
        counts = [len(v) for v in self.links.values()]
        self.labels = np.repeat(list(self.links), counts)
        self.sphere_links = np.repeat(np.arange(len(self.links)), counts)
        # A rigid link's bounding ball contains every collision sphere, including
        # its radius. The swept bounds below also contain all interpolated chords.
        centers = np.array([v[:, :3].mean(axis=0) for v in self.links.values()])
        self.link_centers = centers[:, :, None]
        self.link_radii = np.array(
            [
                (np.linalg.norm(v[:, :3] - c, axis=1) + v[:, 3]).max()
                for c, v in zip(centers, self.links.values(), strict=True)
            ]
        )[:, None]

        # Pack once for the optional CPU extension. Link 0 is the robot base.
        ids = {self.base_link: 0}
        upstream = {self.base_link: np.zeros(len(names))}
        self.tree = np.zeros((len(self.joints) + 1, 21))
        self.tree[0, :2] = -1
        self.tree[0, 5:17] = self.root[:3].ravel()
        for i, (parent, child, origin, index) in enumerate(self.joints, start=1):
            ids[child] = i
            self.tree[i, :2] = ids[parent], -1 if index is None else index
            upstream[child] = upstream[parent].copy()
            if index is not None:
                self.tree[i, 2:5] = self.axes[index]
                upstream[child][index] = np.linalg.norm(self.axes[index])
            self.tree[i, 5:17] = origin[:3].ravel()
        self.link_ids = [ids[link] for link in self.links]
        self.tree[self.link_ids, 17:20] = centers
        self.tree[self.link_ids, 20:] = self.link_radii
        self.meshes = {}
        self.upstream_axes = np.stack([upstream[link] for link in self.links])
        self.center_reach = np.array(
            [
                self.reach[link] + np.linalg.norm(v[:, :3], axis=1).max()
                for link, v in self.links.items()
            ]
        )

    def chord_error(self, joint_step):
        """Bound each link's sphere-center deviation from one interpolated chord."""
        # A rotated offset has acceleration at most its length times the
        # squared sum of upstream angular speeds. Parameterize each step on
        # [0, 1], then its maximum deviation from the chord is at most M/8.
        angles = self.upstream_axes @ np.abs(joint_step)
        return self.center_reach * angles**2 / 8

    def load_collision_meshes(self, stage):
        """Snapshot enabled convex colliders in link coordinates before stepping."""
        from pxr import Usd, UsdGeom, UsdPhysics

        cache = UsdGeom.XformCache()
        for link in self.links.keys() & self.reach.keys():
            body = stage.GetPrimAtPath(f"{self.robot.prim_path}/{link}")
            if not body or not body.HasAPI(UsdPhysics.RigidBodyAPI):
                continue
            parts = []
            for prim in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
                if not prim.HasAPI(UsdPhysics.CollisionAPI):
                    continue
                if not UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get():
                    continue
                # Only a complete set of known colliders can prove separation.
                if (
                    not prim.IsA(UsdGeom.Mesh)
                    or prim.GetAttribute("physics:approximation").Get() != "convexHull"
                ):
                    break
                matrix, reset = cache.ComputeRelativeTransform(prim, body)
                points = UsdGeom.Mesh(prim).GetPointsAttr().Get()
                if reset or not points:
                    break
                matrix = np.asarray(matrix)
                parts.append(np.asarray(points) @ matrix[:3, :3] + matrix[3, :3])
            else:
                if parts:
                    # Indexed triangle corners can repeat the same support point.
                    vertices = np.unique(np.concatenate(parts), axis=0)
                    radius = self.reach[link] + np.linalg.norm(vertices, axis=1).max()
                    self.meshes[link] = vertices, radius

    def measured(self):
        hand = clamp_measured_positions(
            self.robot.hand_positions(), self.robot.hand_joint_limits, tolerance=0.35
        )
        return np.array([*self.robot.arm_positions(), *hand])

    def poses(self, q):
        rotations = Rotation.from_rotvec((q[:, :, None] * self.axes).reshape(-1, 3))
        matrices = rotations.as_matrix().reshape(len(q), -1, 3, 3)
        poses = {self.base_link: np.broadcast_to(self.root, (len(q), 4, 4))}
        for parent, child, origin, index in self.joints:
            pose = poses[parent] @ origin
            if index is not None:
                pose[:, :3, :3] = pose[:, :3, :3] @ matrices[:, index]
            poses[child] = pose
        return poses

    def swept_bounds(self, samples):
        if _native_bounds is not None:
            bounds = np.empty((len(self.tree), 6))
            if _native_bounds(self.tree, np.ascontiguousarray(samples, dtype=float), bounds):
                links = bounds[self.link_ids]
                return links[:, :3], links[:, 3:]
        poses = self.poses(samples)
        transforms = np.stack([poses[link] for link in self.links], axis=1)
        centers = (transforms[:, :, :3, :3] @ self.link_centers)[..., 0] + transforms[:, :, :3, 3]
        return centers.min(0) - self.link_radii - 1e-10, centers.max(0) + self.link_radii + 1e-10

    def centers(self, q):
        return self.sphere_centers(self.poses(q))

    def sphere_centers(self, poses):
        return np.concatenate(
            [
                points[None, :, :3] @ poses[link][:, :3, :3].transpose(0, 2, 1)
                + poses[link][:, None, :3, 3]
                for link, points in self.links.items()
            ],
            axis=1,
        )


def _mesh_separated(left, right, step):
    """Prove separation along a common axis over the whole interpolation interval."""
    if left is None or right is None:
        return False
    paths, axes = [], []
    error = 0.0
    for (vertices, reach), poses, angle in (left, right):
        pair = poses[step : step + 2] if len(poses) > 1 else poses
        rotation = pair[:, :3, :3].transpose(0, 2, 1)
        paths.append((vertices @ rotation + pair[:, None, :3, 3]).reshape(-1, 3))
        axes.extend(rotation)
        # For revolute joints, each link offset's second derivative is bounded
        # by its length times the squared sum of the upstream angle changes.
        # Linear interpolation deviates from that arc by at most M / 8.
        error += reach * angle**2 / 8
    directions = np.concatenate(axes).T
    x, y = (path @ directions for path in paths)
    gap = np.maximum(x.min(0) - y.max(0), y.min(0) - x.max(0))
    return bool(np.any(gap > error + 1e-9))


def swept_pair(left, right, a, b, *, meshes=None, radii=None):
    """Closest approach of linearly swept sphere pairs, after broad-phase culling."""
    from scipy.spatial import cKDTree

    # Exclude spheres whose swept boxes cannot reach the other arm, even at
    # different times. Narrow phase uses the same instant on both paths.
    def bounds(x, radii):
        return x.min(axis=0) - radii[:, None], x.max(axis=0) + radii[:, None]

    left_radii, right_radii = radii if radii is not None else (left.radii, right.radii)
    la, ha = bounds(a, left_radii)
    lb, hb = bounds(b, right_radii)
    ia = np.flatnonzero(((ha >= lb.min(0)) & (la <= hb.max(0))).all(1))
    if not len(ia):
        return
    ib = np.flatnonzero(((hb >= la.min(0)) & (lb <= ha.max(0))).all(1))
    if not len(ib):
        return
    for k in range(len(a) - 1):
        a0, a1 = a[k, ia], a[k + 1, ia]
        b0, b1 = b[k, ib], b[k + 1, ib]
        da, db = a1 - a0, b1 - b0
        ra = left_radii[ia] + np.linalg.norm(da, axis=1) * 0.5
        rb = right_radii[ib] + np.linalg.norm(db, axis=1) * 0.5
        pairs = cKDTree((a0 + a1) * 0.5).sparse_distance_matrix(
            cKDTree((b0 + b1) * 0.5), ra.max() + rb.max(), output_type="ndarray"
        )
        if not pairs.size:
            continue
        i, j = pairs["i"], pairs["j"]
        rel = a0[i] - b0[j]
        vel = da[i] - db[j]
        t = np.clip(-np.sum(rel * vel, axis=1) / np.maximum(np.sum(vel * vel, axis=1), 1e-20), 0, 1)
        gap = (
            np.linalg.norm(rel + t[:, None] * vel, axis=1) - left_radii[ia[i]] - right_radii[ib[j]]
        )
        if gap.min() >= 0:
            continue
        checked = set()
        for index in np.argsort(gap):
            if gap[index] >= 0:
                break
            links = left.labels[ia[i[index]]], right.labels[ib[j[index]]]
            if links in checked:
                continue
            if meshes and _mesh_separated(meshes[0].get(links[0]), meshes[1].get(links[1]), k):
                checked.add(links)
                continue
            raise MotionConflict(f"inter-arm collision: {links[0]} with {links[1]}")


def _box_conflicts(centers, radii, low, high, error):
    """Return intervals and spheres that still cannot be separated from the box."""
    lo = np.minimum(centers[:-1], centers[1:])
    hi = np.maximum(centers[:-1], centers[1:])
    d = np.maximum(np.maximum(low - hi, lo - high), 0)
    step, sphere = np.nonzero(np.sum(d * d, axis=2) < (radii + error) ** 2)
    if not len(step):
        return step, sphere
    start = centers[step, sphere]
    motion = centers[step + 1, sphere] - start
    normal = start - np.clip(start, low, high)
    distance = np.linalg.norm(normal, axis=1)
    depth = radii[sphere] - distance
    # The initial tangent can differ from the chord by at most M/2. A
    # recovering arc must stay outside its starting support plane throughout.
    separating = np.sum(normal * motion, axis=1) > 4 * error[sphere] * distance
    stationary = (motion == 0).all(axis=1) & (error[sphere] == 0)
    shallow = (depth > 0) & (depth <= _MAX_RECOVERY_DEPTH_M)
    recover = shallow & (stationary | separating)

    # A diagonal chord can skirt an edge even when its bounding box overlaps.
    # Project both endpoints onto the box support plane nearest the midpoint.
    # Separating the whole chord plus the arc error certifies the entire sweep.
    middle = start + 0.5 * motion
    axis = middle - np.clip(middle, low, high)
    length = np.linalg.norm(axis, axis=1)
    projection = length**2 - 0.5 * np.abs(np.sum(axis * motion, axis=1))
    clear = (length > 0) & (projection >= (radii[sphere] + error[sphere]) * length)
    uncertain = ~(recover | clear)
    return step[uncertain], sphere[uncertain]


def _unresolved_surface_hit(arm, poses, indices, top, joint_step):
    """Clear a sphere overlap only when the complete collider stays above the slab."""
    if poses is None:
        return indices[0]
    checked = set()
    for index in indices:
        link = arm.labels[index]
        if link in checked:
            continue
        if link not in arm.meshes:
            return index
        vertices, reach = arm.meshes[link]
        pose = poses[link]
        # Every point of a convex hull lies above its lowest vertex. Bound
        # each vertex's deviation below its chord between consecutive poses.
        angle = arm.upstream_axes[arm.sphere_links[index]] @ joint_step
        minimum = (vertices @ pose[:, 2, :3].T).min(axis=0) + pose[:, 2, 3]
        if not np.all(minimum > top + reach * angle**2 / 8 + 1e-9):
            return index
        checked.add(link)
    return None


def _surface_conflict(arm, samples, centers, error, low, high, poses):
    steps, spheres = _box_conflicts(centers, arm.radii, low, high, error)
    if not len(steps):
        return None
    if len(samples) == 1:
        return _unresolved_surface_hit(arm, poses, spheres, high[2], np.zeros_like(samples[0]))
    # Refine only ambiguous intervals once. The angular error shrinks
    # quadratically. If separation still cannot be proved, reject the path.
    subdivisions = 8
    for step in np.unique(steps):
        indices = spheres[steps == step]
        subpath = np.linspace(samples[step], samples[step + 1], subdivisions + 1)
        subposes = None if poses is None else arm.poses(subpath)
        refined = arm.centers(subpath) if subposes is None else arm.sphere_centers(subposes)
        _, hits = _box_conflicts(
            refined[:, indices], arm.radii[indices], low, high, error[indices] / subdivisions**2
        )
        if len(hits):
            joint_step = np.abs(subpath[-1] - subpath[0]) / subdivisions
            hit = _unresolved_surface_hit(arm, subposes, indices[hits], high[2], joint_step)
            if hit is not None:
                return hit
    return None


class DualSharpaMotion:
    """Validate synchronized paths, including a stationary peer and hand-only moves."""

    def __init__(self, arms, boxes, max_start_error):
        self.arms = arms
        self.boxes = boxes
        self.max_start_error = max_start_error

    def check_reach(self, resolved):
        """Reject only provably out-of-reach first poses before lazy IK startup."""
        for name, rows in resolved.items():
            arm = self.arms[name]
            _, goal, _ = rows[0]
            if isinstance(goal, EEGoal) and goal.tool_frame in arm.reach:
                distance = np.linalg.norm(goal.pose.position_m - arm.root[:3, 3])
                # Leave 1 cm slack for the native IK positional tolerance (5 mm).
                if distance > arm.reach[goal.tool_frame] + 0.01:
                    raise OutOfReach(f"{name}: IK target has no accepted solution")

    def check_plan(self, resolved, plans):
        """Preflight the actual resampled path before committing its first command."""
        if not isinstance(plans, dict) or set(plans) != set(resolved):
            raise ValueError("planned paths must name the commanded arms")
        current = {name: arm.measured() for name, arm in self.arms.items()}
        paths = {}
        for name, plan in plans.items():
            arm = self.arms[name]
            q = current[name]
            start = ordered_positions(
                plan["joint_names"], plan["start"], arm.arm_names, arm.robot.joint_limits
            )
            if np.max(np.abs(q[:6] - start)) > self.max_start_error:
                raise MotionConflict(f"{name} moved away from planned start")
            locked = plan["locked_hand"]
            if set(locked) != set(arm.hand_names) or not all(
                abs(q[6 + i] - locked[n]) <= 0.05 for i, n in enumerate(arm.hand_names)
            ):
                raise MotionConflict(f"{name} hand configuration changed during planning")
            if not 1 <= len(plan["positions"]) <= 25:
                raise ValueError("invalid sampled path length")
            paths[name] = [
                ordered_positions(plan["joint_names"], row, arm.arm_names, arm.robot.joint_limits)
                for row in plan["positions"]
            ]
            action, goal, hand = resolved[name][0]
            if (
                len(resolved[name]) != 1
                or action.kind != "joint_abs"
                or hand is not None
                or len(goal.positions_rad) != len(paths[name][0])
                or not np.allclose(goal.positions_rad, paths[name][0], rtol=0, atol=1e-7)
            ):
                raise ValueError("first path sample must match the submitted arm command")
            paths[name][0] = goal.positions_rad
        if len({len(p) for p in paths.values()}) != 1:
            raise ValueError("synchronized paths must have equal length")
        for i in range(len(next(iter(paths.values())))):
            target = {
                **current,
                **{name: np.r_[rows[i], current[name][6:]] for name, rows in paths.items()},
            }
            self.check_segment(current, target)
            current = target

    def frame_error(self, prepared):
        """Recheck measured starts and resolved IK goals before either arm moves."""
        start = {name: arm.measured() for name, arm in self.arms.items()}
        goals, durations = {}, {}
        for name, (action, positions, hand, duration) in prepared.items():
            q = start[name]
            goals[name] = np.r_[
                q[:6] if action.kind.startswith("hand") else positions,
                q[6:] if hand is None else hand,
            ]
            durations[name] = max(0.0, duration)
        # One controller may finish interpolating and hold before the other.
        current = start
        try:
            for time in sorted(set(durations.values())):
                target = start.copy()
                for name, goal in goals.items():
                    # Sweep instantaneous commands at t=0 before the peer moves.
                    fraction = 1.0 if time >= durations[name] else time / durations[name]
                    target[name] = start[name] + (goal - start[name]) * fraction
                self.check_segment(current, target)
                current = target
        except MotionConflict as exc:
            return str(exc)
        return None

    def check_segment(self, start, end):
        # Subdivide in joint space before sweeping the chords. The hand-only
        # controller interpolates all fingers concurrently, just like joint_abs.
        steps = 1
        for name, q in start.items():
            delta = np.abs(end[name] - q)
            steps = max(
                steps, int(np.ceil(delta[:6].sum() / 0.04)), int(np.ceil(delta[6:].max() / 0.025))
            )
        left, right = self.arms.values()
        samples = {
            name: start[name][None, :]
            if np.array_equal(start[name], end[name])
            else np.linspace(start[name], end[name], steps + 1)
            for name in self.arms
        }
        # Prove separation using all links over the entire sweep. Near a
        # surface or a peer, retain the full sphere-by-sphere narrow phase.
        errors = {}
        if all(isinstance(arm, SharpaArm) for arm in self.arms.values()):
            bounds = []
            for name, arm in self.arms.items():
                error = arm.chord_error((end[name] - start[name]) / steps)
                errors[name] = error[arm.sphere_links]
                low, high = arm.swept_bounds(samples[name])
                bounds.append((low - error[:, None], high + error[:, None]))
            (la, ha), (lb, hb) = bounds
            apart = np.any((ha.max(0) < lb.min(0)) | (hb.max(0) < la.min(0)))
            if apart and all(
                np.any((high < lo) | (low > hi), axis=1).all()
                for low, high in bounds
                for lo, hi in self.boxes.values()
            ):
                return
        paths, meshes, radii = [], [], []
        for name, arm in self.arms.items():
            if isinstance(arm, SharpaArm) and arm.meshes:
                poses = arm.poses(samples[name])
                centers = arm.sphere_centers(poses)
                angle = np.abs(end[name] - start[name]).sum() / steps
                meshes.append(
                    {link: (mesh, poses[link], angle) for link, mesh in arm.meshes.items()}
                )
            else:
                poses = None
                centers = arm.centers(samples[name])
                meshes.append({})
            if len(centers) == 1:
                centers = np.broadcast_to(centers, (steps + 1, *centers.shape[1:]))
            error = errors[name] if name in errors else np.zeros_like(arm.radii)
            for label, (low, high) in self.boxes.items():
                conflict = _surface_conflict(arm, samples[name], centers, error, low, high, poses)
                if conflict is not None:
                    link = arm.labels[conflict]
                    raise MotionConflict(f"{name} {link} collides with {label}")
            paths.append(centers)
            radii.append(arm.radii + error)
        swept_pair(left, right, *paths, meshes=meshes, radii=radii)

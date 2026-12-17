"""Tray-relative ball geometry, measured contact, and clear-hand predicates."""

from ruabench.core.types import Pose


def pose(item):
    return Pose(tuple(item["position"]), tuple(item["orientation_wxyz"]))


def ball_in_tray(state, ball_id="ball"):
    """Position and velocity in the moving tray frame, including its angular velocity."""
    tray, ball = (state["entities"][n] for n in ("tray", ball_id))
    frame = pose(tray)
    local = frame.inverse().apply(ball["position"])
    offset = tuple(b - a for a, b in zip(tray["position"], ball["position"]))
    wx, wy, wz = tray["angular_velocity"]
    x, y, z = offset
    spin = (wy * z - wz * y, wz * x - wx * z, wx * y - wy * x)
    ball_velocity = ball.get("link_velocity", ball["velocity"])
    velocity = tuple(
        ball_velocity[i] - tray.get("link_velocity", tray["velocity"])[i] - spin[i]
        for i in range(3)
    )
    inverse_rotation = Pose((0, 0, 0), frame.inverse().orientation_wxyz)
    return local, inverse_rotation.apply(velocity)


def start_local_xy(spec, p):
    """Coordinates in the directional start well: forward toward its matched goal."""
    ux, uy = spec["start_direction_xy"]
    x, y = (p[i] - spec["initial_xy_m"][i] for i in range(2))
    return (x * ux + y * uy, -x * uy + y * ux)


def bilateral_contacts(state, object_id, arm_ids):
    """Use current PhysX collider pairs, requiring both fingers of each named arm."""
    fingers = {name: set() for name in arm_ids}
    for pair in state["contact_pairs"]:
        for object_path, robot_path in (pair, pair[::-1]):
            if f"/Objects/{object_id}/" not in object_path + "/":
                continue
            for name in arm_ids:
                for finger in ("link7", "link8"):
                    if f"/Robots/{name}/{finger}/" in robot_path + "/":
                        fingers[name].add(finger)
    return {name: len(parts) == 2 for name, parts in fingers.items()}


def arm_contacts(state, object_id, arm_ids):
    """True per arm when any finger or palm collider of that arm contacts object_id."""
    touched = {name: False for name in arm_ids}
    needle = f"/Objects/{object_id}/"
    for pair in state["contact_pairs"]:
        for object_path, robot_path in (pair, pair[::-1]):
            if needle not in object_path + "/":
                continue
            for name in arm_ids:
                if f"/Robots/{name}/" in robot_path + "/":
                    touched[name] = True
    return touched


def robot_contact(state, object_id):
    needle = f"/Objects/{object_id}/"
    for p0, p1 in state["contact_pairs"]:
        if ("/Robots/" in p0 and needle in p1 + "/") or ("/Robots/" in p1 and needle in p0 + "/"):
            return True
    return False


def hands_clear(state, clearance):
    tray_z = state["entities"]["tray"]["position"][2]
    for name in ("left", "right"):
        r = state["robots"][name]
        tip = Pose(r["hand_position"], r["hand_quaternion"]).apply((0.145, 0, 0))
        if tip[2] < tray_z + 0.030 + clearance:
            return False
    return True

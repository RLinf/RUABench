"""Live rigid-body snapshots for tasks that inspect several objects per physics step."""

from ruabench.env.scene.objects.model import SceneObject
from ruabench.env.scene.objects.state_extractors import ObjectStateReader, RigidStateBatch
from ruabench.env.scene.objects.window_kinematics import live_batch_rows

_DIRECT_READER = ObjectStateReader.read_substep_kinematics


def read_live_scene_rows(objects, names):
    """Read current PhysX data using the batch's validated path mapping, never its old values."""
    moving = []
    batch = None
    for name in names:
        obj = objects[name]
        if (
            not isinstance(obj, SceneObject)
            or getattr(obj.read_substep_state, "__func__", None)
            is not SceneObject.read_substep_state
            or getattr(obj.read_substep_kinematics, "__func__", None) is not _DIRECT_READER
            or getattr(obj.read_substep_contacts, "__func__", None)
            is not SceneObject.read_substep_contacts
        ):
            # An ordered custom read may change subsequent poses.
            return {}
        body = obj.body
        if body is None:
            if getattr(obj.get_state, "__func__", None) is not SceneObject.get_state:
                return {}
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
            return {}
        batch = fast[2]
        moving.append((name, obj, fast[1][obj.body_index]))
    if len(moving) < 2:
        return {}
    cached = live_batch_rows(batch)
    if cached is not None:
        poses, velocities = cached
    else:
        poses = batch.view.get_transforms().numpy()
        velocities = batch.view.get_velocities().numpy()
    return {
        name: obj.decode_substep_kinematics(poses[row], velocities[row])
        for name, obj, row in moving
    }


def read_substep_kinematics_batch(objects, dt):
    """Read one coherent CPU snapshot in request order, including repeated objects."""
    objects = tuple(objects)
    views = []
    for obj in objects:
        body = getattr(obj, "body", None)
        view = getattr(body, "root_physx_view", None)
        if (
            view is None
            or getattr(body, "device", None) != "cpu"
            or not getattr(body, "_ruabench_batched", False)
            or getattr(obj.read_substep_kinematics, "__func__", None) is not _DIRECT_READER
        ):
            # Preserve SDK refreshes and custom readers in their original order.
            return [item.read_substep_kinematics(dt) for item in objects]
        views.append(view)

    snapshots = {}
    result = []
    for obj, view in zip(objects, views, strict=True):
        binding = getattr(obj.body, "_ruabench_fast_cache", None)
        if binding is not None and len(binding) == 3:
            cached = live_batch_rows(binding[2])
            if cached is not None:
                row = binding[1][obj.body_index]
                result.append(obj.decode_substep_kinematics(cached[0][row], cached[1][row]))
                continue
        key = id(view)
        if key not in snapshots:
            poses = view.get_transforms()
            velocities = view.get_velocities()
            # Convert whole rows in one call instead of extracting 13 tensor scalars.
            # Avoid copying a large multi-environment view for a small request.
            if (
                len(poses) <= len(objects)
                and hasattr(poses, "tolist")
                and hasattr(velocities, "tolist")
            ):
                poses, velocities = poses.tolist(), velocities.tolist()
            snapshots[key] = poses, velocities
        poses, velocities = snapshots[key]
        idx = obj.body_index
        result.append(obj.decode_substep_kinematics(poses[idx], velocities[idx]))
    return result

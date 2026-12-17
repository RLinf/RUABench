"""Read live CPU transforms once per scoring substep, in PhysX view row order."""

from contextvars import ContextVar

# The active map is scoped to a single call of ScoreWindow.capture. It holds
# owned scalar rows, never live views or the scene's previous full snapshot.
active_rows = ContextVar("substep_kinematics", default=None)


def live_batch_transforms(batch):
    rows = active_rows.get()
    if rows is None:
        return None
    key = id(batch)
    pair = rows.get(key)
    if pair is None:
        poses = batch.view.get_transforms().tolist()
        rows[key] = (poses, None)
        return poses
    return pair[0]


def live_batch_rows(batch):
    rows = active_rows.get()
    if rows is None:
        return None
    key = id(batch)
    pair = rows.get(key)
    if pair is None:
        pair = (batch.view.get_transforms().tolist(), batch.view.get_velocities().tolist())
        rows[key] = pair
        return pair
    if pair[1] is None:
        pair = (pair[0], batch.view.get_velocities().tolist())
        rows[key] = pair
    return pair


def live_transform(body, view, index):
    if getattr(body, "device", None) == "cpu":
        binding = getattr(body, "_ruabench_fast_cache", None)
        if binding is not None and len(binding) == 3:
            _, indices, batch = binding
            poses = live_batch_transforms(batch)
            if poses is not None:
                return poses[indices[index]]
    return view.get_transforms()[index]


def live_kinematics(body, view, index):
    if getattr(body, "device", None) == "cpu":
        binding = getattr(body, "_ruabench_fast_cache", None)
        if binding is not None and len(binding) == 3:
            _, indices, batch = binding
            pair = live_batch_rows(batch)
            if pair is not None:
                row = indices[index]
                return pair[0][row], pair[1][row]
    return view.get_transforms()[index], view.get_velocities()[index]

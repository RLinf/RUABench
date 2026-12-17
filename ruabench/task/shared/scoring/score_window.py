"""Small, single-use batches of scene-local scoring observations."""

from ruabench.env.scene.objects.window_kinematics import active_rows


class ScoreWindow:
    """Own one preallocated, bounded batch. Never keep a scene or a tensor view."""

    def __init__(self, task, length, observe, reduce, *, process_only=False):
        if not 1 <= length <= 10:
            raise ValueError("Window must contain 1 to 10 steps")
        self.frames = [None] * length
        self.task = task
        self.used = 0
        self.observe = observe
        self.reduce = reduce
        # Only for process simulation that never sends a command to a physical body.
        self.process_only = process_only

    def capture(self, scene, dt, now):
        token = active_rows.set({})
        try:
            self.frames[self.used] = self.observe(scene, dt, now)
            self.used += 1
        finally:
            active_rows.reset(token)

    def finish(self, dt):
        if self.used != len(self.frames):
            raise RuntimeError("Incomplete scoring window")
        self.reduce(self.frames, dt)

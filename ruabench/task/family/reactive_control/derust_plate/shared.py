"""Local-to-world point transforms for the pickling task."""

import numpy as np


def transform(points, body):
    return np.asarray(points) @ np.asarray(body["rotation"]).T + np.asarray(body["position"])

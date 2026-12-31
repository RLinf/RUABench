"""Projection of captured images and robot state into observations."""

from .projection import capture_view, local_prim_path, observation_spec, state_json

__all__ = ["capture_view", "local_prim_path", "observation_spec", "state_json"]

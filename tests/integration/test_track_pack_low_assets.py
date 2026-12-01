"""Installed-source sampling contracts; no robot completion is claimed."""

from pathlib import Path

import numpy as np
import pytest

from tests.unit.test_track_pack_asset_contracts import packing_geometry_paths


def test_optional_low_geometry_and_contacts_follow_seed_and_reset():
    if any(not (p / "containment.npz").is_file() for p in packing_geometry_paths()):
        pytest.skip("Install all measured track packing assets first")
    from rbench.runner import resolve_episode
    from rbench.task.registry import create_task

    config = resolve_episode("TRACK-PACK-01")
    task = create_task("TRACK-PACK-01", config.task)
    first = None
    for seed in (0, 8, 31, 0):
        task.sample_episode(seed)
        highs, lows = set(task.cargo_ids), set(task.track.low_ids)
        assert len(highs) in (3, 4)
        assert highs.isdisjoint(lows)
        assert highs | lows == set(task.track.obstacle_ids)
        assert set(task.cargo_corners) == set(task.cargo_bounds) == highs | lows
        assert set(task.packing.slots_local_m) == highs
        for name in highs | lows:
            parameters = task.parts[name].parameters
            contacts = parameters["support_contacts"]
            assert len(contacts) == len(set(contacts))
            assert set(contacts) == {"track", "base", "table_support", *(highs | lows - {name})} - {
                name
            }
            path = Path(parameters["usd_path"]).parent / "containment.npz"
            with np.load(path, allow_pickle=False) as data:
                assert np.array_equal(task.cargo_corners[name], data["vertices"])
        snapshot = (
            task.cargo_ids,
            task.track.low_ids,
            {name: task.cargo_corners[name].copy() for name in highs | lows},
        )
        if first is None:
            first = snapshot
        elif seed == 0:
            assert snapshot[:2] == first[:2]
            assert all(np.array_equal(snapshot[2][n], first[2][n]) for n in snapshot[2])

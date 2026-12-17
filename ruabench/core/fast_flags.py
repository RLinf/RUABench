"""Scoped per-tick cache for 200 Hz runtime optimization flags.

All seven fast-path flags default to ON. Set ``RUABENCH_FAST=0`` to disable all
of them at once, or set an individual ``RUABENCH_FAST_*`` variable to ``"0"``
or ``"1"`` to override the master switch.

When ``RUABENCH_FAST_SUBSTEP_200HZ_V2`` is enabled, ``RolloutRunner.step_physics()``
refreshes these flags once per 20 Hz control tick (20 Hz) instead of calling
``os.environ.get`` ~14 times on every 200 Hz physics substep (2,800 Hz).

Outside ``step_physics()`` (or when ``RUABENCH_FAST_SUBSTEP_200HZ_V2`` is OFF),
every helper reads ``os.environ`` live so dynamic tests using
``monkeypatch.setenv`` continue to observe environment changes immediately.
"""

from __future__ import annotations

import os
from collections.abc import Mapping

_ACTIVE = False
_DEPTH = 0
_FAST_SUBSTEP_200HZ = False
_FAST_SUBSTEP_200HZ_V2 = False
_FAST_ACC_CONTACTS = False
_FAST_ARTICULATION_WRITE = False
_FAST_TACTILE_CPP = False
_FAST_SNAPSHOT_200HZ = False
_FAST_TICK_20HZ = False


def _env_enabled(env: Mapping[str, str], name: str) -> bool:
    raw = env.get(name)
    if raw is not None:
        return raw == "1"
    return env.get("RUABENCH_FAST", "1") != "0"


def begin_step_physics_flags() -> bool:
    """Snapshot fast-path flags for one ``step_physics`` call when V2 is enabled."""
    global _ACTIVE, _DEPTH
    global _FAST_SUBSTEP_200HZ
    global _FAST_SUBSTEP_200HZ_V2
    global _FAST_ACC_CONTACTS
    global _FAST_ARTICULATION_WRITE
    global _FAST_TACTILE_CPP
    global _FAST_SNAPSHOT_200HZ
    global _FAST_TICK_20HZ

    env = os.environ
    if not _env_enabled(env, "RUABENCH_FAST_SUBSTEP_200HZ_V2"):
        return False
    _DEPTH += 1
    if _DEPTH == 1:
        _FAST_SUBSTEP_200HZ_V2 = True
        _FAST_SUBSTEP_200HZ = _env_enabled(env, "RUABENCH_FAST_SUBSTEP_200HZ")
        _FAST_ACC_CONTACTS = _env_enabled(env, "RUABENCH_FAST_ACC_CONTACTS")
        _FAST_ARTICULATION_WRITE = _env_enabled(env, "RUABENCH_FAST_ARTICULATION_WRITE")
        _FAST_TACTILE_CPP = _env_enabled(env, "RUABENCH_FAST_TACTILE_CPP")
        _FAST_SNAPSHOT_200HZ = _env_enabled(env, "RUABENCH_FAST_SNAPSHOT_200HZ")
        _FAST_TICK_20HZ = _env_enabled(env, "RUABENCH_FAST_TICK_20HZ")
        _ACTIVE = True
    return True


def end_step_physics_flags() -> None:
    """Disable scoped flag caching after ``step_physics`` completes."""
    global _ACTIVE, _DEPTH
    if _DEPTH > 0:
        _DEPTH -= 1
    if _DEPTH == 0:
        _ACTIVE = False


def fast_substep_200hz() -> bool:
    if _ACTIVE:
        return _FAST_SUBSTEP_200HZ
    return _env_enabled(os.environ, "RUABENCH_FAST_SUBSTEP_200HZ")


def fast_substep_200hz_v2() -> bool:
    if _ACTIVE:
        return _FAST_SUBSTEP_200HZ_V2
    return _env_enabled(os.environ, "RUABENCH_FAST_SUBSTEP_200HZ_V2")


def fast_acc_contacts() -> bool:
    if _ACTIVE:
        return _FAST_ACC_CONTACTS
    return _env_enabled(os.environ, "RUABENCH_FAST_ACC_CONTACTS")


def fast_articulation_write() -> bool:
    if _ACTIVE:
        return _FAST_ARTICULATION_WRITE
    return _env_enabled(os.environ, "RUABENCH_FAST_ARTICULATION_WRITE")


def fast_tactile_cpp() -> bool:
    if _ACTIVE:
        return _FAST_TACTILE_CPP
    return _env_enabled(os.environ, "RUABENCH_FAST_TACTILE_CPP")


def fast_snapshot_200hz() -> bool:
    if _ACTIVE:
        return _FAST_SNAPSHOT_200HZ
    return _env_enabled(os.environ, "RUABENCH_FAST_SNAPSHOT_200HZ")


def fast_tick_20hz() -> bool:
    if _ACTIVE:
        return _FAST_TICK_20HZ
    return _env_enabled(os.environ, "RUABENCH_FAST_TICK_20HZ")

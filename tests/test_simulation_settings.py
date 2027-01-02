"""Verify SimulationSettings USD writeback guards without Isaac or a GPU."""

import sys
from types import ModuleType, SimpleNamespace

from omegaconf import OmegaConf

from ruabench.env.simulation import SimulationSettings


def _install_fake_isaaclab(monkeypatch):
    class _FakeSimulationCfg:
        def __init__(self):
            self.device = "cpu"
            self.use_fabric = True
            self.dt = 0.0
            self.render_interval = 1
            self.enable_scene_query_support = False
            self.physx = SimpleNamespace()
            self.render = SimpleNamespace(carb_settings={})

    isaaclab_mod = ModuleType("isaaclab")
    sim_mod = ModuleType("isaaclab.sim")
    sim_mod.SimulationCfg = _FakeSimulationCfg
    isaaclab_mod.sim = sim_mod
    monkeypatch.setitem(sys.modules, "isaaclab", isaaclab_mod)
    monkeypatch.setitem(sys.modules, "isaaclab.sim", sim_mod)


def _make_config(*, device="cpu", camera_enabled=True):
    return OmegaConf.create(
        {
            "simulation": {
                "device": device,
                "solver_batch_size": None,
                "physics_hz": 200,
                "physx": {"solver_type": 1},
            },
            "camera": {"enabled": camera_enabled, "frequency_hz": 20},
            "rendering": {"settings": {"carb_settings": {"/rtx/test": 1}}},
        }
    )


def test_disables_physx_usd_writeback_for_split_process_cpu_physics(monkeypatch):
    _install_fake_isaaclab(monkeypatch)
    cfg = SimulationSettings.build(
        _make_config(device="cpu", camera_enabled=True), configure_renderer=False
    )
    assert cfg.use_fabric is False
    for key, expected in SimulationSettings.NO_USD_WRITEBACK.items():
        assert cfg.render.carb_settings[key] is expected


def test_disables_physx_usd_writeback_for_headless_no_camera_cpu_physics(monkeypatch):
    _install_fake_isaaclab(monkeypatch)
    cfg = SimulationSettings.build(
        _make_config(device="cpu", camera_enabled=False), configure_renderer=False
    )
    assert cfg.use_fabric is False
    for key, expected in SimulationSettings.NO_USD_WRITEBACK.items():
        assert cfg.render.carb_settings[key] is expected
    assert "/rtx/test" not in cfg.render.carb_settings


def test_keeps_default_usd_settings_when_renderer_or_gpu_uses_fabric(monkeypatch):
    _install_fake_isaaclab(monkeypatch)
    local_render_cfg = SimulationSettings.build(
        _make_config(device="cpu", camera_enabled=True), configure_renderer=True
    )
    assert local_render_cfg.use_fabric is True
    for key in SimulationSettings.NO_USD_WRITEBACK:
        assert key not in local_render_cfg.render.carb_settings

    gpu_cfg = SimulationSettings.build(
        _make_config(device="cuda:0", camera_enabled=True), configure_renderer=False
    )
    assert gpu_cfg.use_fabric is True
    for key in SimulationSettings.NO_USD_WRITEBACK:
        assert key not in gpu_cfg.render.carb_settings

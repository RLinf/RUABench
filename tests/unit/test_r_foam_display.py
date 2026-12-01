"""Tests for R-FOAM-01 cached-mask _FoamDisplay (one-shot seg capture + immediate detach)."""

import sys
import types
from random import Random
from types import SimpleNamespace

import numpy as np
from omegaconf import OmegaConf

from rbench.env.camera import CameraManager
from rbench.runtime.environment import EnvironmentSlot, RBenchEnvironment
from rbench.task.tasks.r_foam_01 import ProcessTask, Task, _FoamDisplay


class _FakeAnnotator:
    def __init__(self, packet):
        self.packet = packet
        self.attached = []
        self.detached = []
        self.get_data_calls = 0

    def attach(self, paths):
        self.attached.append(paths)

    def detach(self, paths):
        self.detached.append(paths)

    def get_data(self):
        self.get_data_calls += 1
        return self.packet


def _install_fake_replicator(monkeypatch, packet):
    created = []

    class _Registry:
        @staticmethod
        def get_annotator(name, init_params=None, device=None):
            ann = _FakeAnnotator(packet)
            created.append((name, init_params, device, ann))
            return ann

    omni_mod = types.ModuleType("omni")
    rep_mod = types.ModuleType("omni.replicator")
    core_mod = types.ModuleType("omni.replicator.core")
    core_mod.AnnotatorRegistry = _Registry
    monkeypatch.setitem(sys.modules, "omni", omni_mod)
    monkeypatch.setitem(sys.modules, "omni.replicator", rep_mod)
    monkeypatch.setitem(sys.modules, "omni.replicator.core", core_mod)
    return created


def _synthetic_scene():
    # 32x32 frame: meter screen occupies [8:24, 8:24]; segment do_digit0_a occupies [10:13, 10:18];
    # segment do_digit0_b occupies [14:19, 16:19].
    ids = np.zeros((32, 32), dtype=np.uint32)
    ids[8:24, 8:24] = 10  # screen
    ids[10:13, 10:18] = 11  # do_digit0_a
    ids[14:19, 16:19] = 12  # do_digit0_b
    labels = {
        "10": "/World/Task_foam_meter/screen/geometry",
        "11": "/World/Task_foam_meter/do_digit0_a/geometry",
        "12": "/World/Task_foam_meter/do_digit0_b/geometry",
    }
    packet = {"data": ids, "info": {"idToLabels": labels}}
    bg_rgb = np.full((32, 32, 3), 140, dtype=np.uint8)
    return packet, bg_rgb


def test_foam_display_attaches_only_static_view_caches_once_and_detaches(monkeypatch):
    packet, bg_rgb = _synthetic_scene()
    created = _install_fake_replicator(monkeypatch, packet)

    display = _FoamDisplay("/World/Task_foam_meter")
    display.update_state({"active_parts": ["do_digit0_a"]})
    display.attach({"main": ["/Render/Main"], "wrist": ["/Render/Wrist"]})

    # Wrist view must never attach a Replicator segmentation annotator.
    assert len(created) == 1
    ann = created[0][3]
    assert ann.attached == [["/Render/Main"]]
    assert ann.detached == []

    # Frame 0: reads segmentation once, detaches immediately, and darkens do_digit0_a.
    frame0 = bg_rgb.copy()
    display.process("main", frame0)
    assert ann.get_data_calls == 1
    assert ann.detached == [["/Render/Main"]]
    assert frame0[11, 14].mean() < 20  # active do_digit0_a painted dark
    assert frame0[16, 17].mean() == 140  # inactive do_digit0_b untouched

    # Frame 1 with changed digits: zero get_data calls, updates cleanly from ROI cache.
    display.update_state({"active_parts": ["do_digit0_b"]})
    frame1 = bg_rgb.copy()
    display.process("main", frame1)
    assert ann.get_data_calls == 1
    assert frame1[11, 14].mean() == 140
    assert frame1[16, 17].mean() < 20

    # Wrist frame is a fast no-op.
    wrist = bg_rgb.copy()
    display.process("wrist", wrist)
    assert np.array_equal(wrist, bg_rgb)


def test_foam_display_preserves_foreground_occluders_without_seg_readback(monkeypatch):
    packet, bg_rgb = _synthetic_scene()
    _install_fake_replicator(monkeypatch, packet)

    display = _FoamDisplay("/World/Task_foam_meter")
    display.update_state({"active_parts": ["do_digit0_a"]})
    display.attach({"main": ["/Render/Main"]})
    display.process("main", bg_rgb.copy())

    # Simulate a foreground white robot link (RGB=220) passing over half of do_digit0_a.
    occluded_frame = bg_rgb.copy()
    occluded_frame[10:13, 10:14] = 220
    display.process("main", occluded_frame)

    assert np.all(occluded_frame[11, 11] == 220)  # occluder untouched
    assert occluded_frame[11, 16].mean() < 20  # unoccluded part of segment still painted


def test_foam_display_batch(monkeypatch):
    packet, bg_rgb = _synthetic_scene()
    # Two tiles stacked horizontally: tile 0 has meter, tile 1 is empty.
    atlas = np.concatenate([packet["data"], np.zeros_like(packet["data"])], axis=1)
    batch_packet = {"data": atlas, "info": packet["info"]}
    created = _install_fake_replicator(monkeypatch, batch_packet)

    display = _FoamDisplay("/World/Task_foam_meter")

    display.update_state({"active_parts": ["do_digit0_a"]})
    display.attach({"batch": ["/Render/Batch"], "wrist_batch": ["/Render/WristBatch"]})
    assert len(created) == 1
    ann = created[0][3]

    batch_rgb = np.stack([bg_rgb.copy(), bg_rgb.copy()], axis=0)
    display.process("batch", batch_rgb)
    assert ann.get_data_calls == 1
    assert ann.detached == [["/Render/Batch"]]
    assert batch_rgb[0, 11, 14].mean() < 20
    assert batch_rgb[1, 11, 14].mean() == 140

    # Second batch frame uses cache without touching annotator.
    batch_rgb2 = np.stack([bg_rgb.copy(), bg_rgb.copy()], axis=0)
    display.process("batch", batch_rgb2)
    assert ann.get_data_calls == 1
    assert batch_rgb2[0, 11, 14].mean() < 20


def test_foam_display_refreshes_cache_after_two_hot_resets(monkeypatch, tmp_path):
    packet, bg_rgb = _synthetic_scene()
    original_ids = packet["data"]
    annotators = _install_fake_replicator(monkeypatch, packet)
    camera = CameraManager(SimpleNamespace(frequency_hz=20))
    camera.camera = SimpleNamespace(render_product_paths=["/Render/Main"])
    scene_spec = SimpleNamespace(entities=[])

    def reset_process(task, context, rng):
        task._liquid = {}
        task.model = SimpleNamespace(config=SimpleNamespace(initial_do_fraction=0.35))

    def create_task(seed, config):
        task = object.__new__(Task)
        task.rng = Random(seed)
        task.sampled = {}
        task._language_enabled = False
        task.scene_spec = lambda: scene_spec

        def visual_commands():
            task._display_number = "333"
            return ()

        task.visual_commands = visual_commands
        return task

    monkeypatch.setattr(ProcessTask, "reset", reset_process)
    monkeypatch.setattr(
        "rbench.task.shared.background_clutter.reset_background_clutter", lambda *args: None
    )
    meter = SimpleNamespace(prim_path="/World/Task_foam_meter")
    scene = SimpleNamespace(objects={}, entity_specs={}, get=lambda name: meter, select=lambda: ())
    settings = OmegaConf.create(
        {
            "scene": {},
            "rendering": {"appearance": {}},
            "camera": {"enabled": False, "width": 32, "height": 32, "wrist": {"enabled": False}},
        }
    )
    config = SimpleNamespace(environment=settings, run=OmegaConf.create({}))
    world = SimpleNamespace(
        config=settings,
        scene=scene,
        appearance=None,
        reset=lambda: None,
        reset_appearance=lambda: None,
        apply_devices=lambda commands: None,
    )
    slot = EnvironmentSlot(0, 0, create_task(0, config), world, scene_spec, tmp_path, None, config)
    env = object.__new__(RBenchEnvironment)
    env._client, env._initialized, env.profiled = False, True, False
    env.steps, env.epoch, env.renderer = 0, None, None
    env.slots, env.seeds, env.config = [slot], (0,), config
    env.interactive_scene = SimpleNamespace()
    env._policy_router = env.factory = env.command_bridge = None
    env.expert_enabled = env._manual = False
    env._create_task = create_task
    env._settle_worlds = env.snapshot_slot = env._save_reset_sample = lambda *args: None
    env._capture_eval_layout = lambda slot: None
    env._project_reset_visuals = lambda slot: None
    env.observe = env._info = lambda: {}

    # The initial task receives both setup resets, then each hot reset creates a fresh task.
    env._reset_task(slot)
    env._reset_task(slot)
    episodes = []
    for offset in (0, 6, 12):
        if offset:
            previous = slot.task
            env.reset(seeds=[0])
            assert slot.task is not previous
        packet["data"] = np.roll(original_ids, offset, axis=1)
        snapshots = env.render_frame_processors()
        episodes.append((slot.episode_id, snapshots))
        for _ in range(2):
            camera.set_frame_processor_snapshots(snapshots)
            frame = bg_rgb.copy()
            camera._frame_processors[0].process("main", frame)
            assert frame[11, 14 + offset].mean() < 20
            if offset:
                assert frame[11, 14 + offset - 6].mean() == 140

    assert len({episode_id for episode_id, _ in episodes}) == 3
    assert all(
        snapshots[0]["config"]["episode_id"] == episode_id for episode_id, snapshots in episodes
    )
    assert [annotator.get_data_calls for _, _, _, annotator in annotators] == [1, 1, 1]
    camera._close_frame_processors()

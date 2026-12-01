"""Exercise actual reset settling with callback-backed contact histories."""

import sys
from copy import deepcopy
from types import SimpleNamespace as NS

import pytest

from rbench.env.scene import contacts
from rbench.env.scene.contacts import ContactPairs
from rbench.runtime.environment import RBenchEnvironment
from tests.unit.test_routing_thrown_tool import tracked_reader


class BufferedNativeReader:
    """Model native buffering: begin_step does not discard pending callbacks."""

    def __init__(self, reader):
        self.backend = ContactPairs(
            object(), entity_paths=reader.entity_paths, robot_paths=reader.robot_paths
        )
        self.pending = []
        self.recording = True

    def emit(self, pairs):
        if self.recording:
            self.pending.extend(pairs)

    def set_recording(self, enabled):
        self.recording = enabled

    def accumulate(self, describe, now):
        self.backend.time_s = now
        for pair in self.pending:
            self.backend.pairs.add(pair)
            self.backend._record_pair_contact(pair, 0.0)
        self.pending.clear()

    def current_pairs(self):
        return self.backend.get_pairs()

    def pair_history(self):
        return self.backend.get_pair_history()

    def robot_history(self):
        return self.backend.get_robot_contacts()

    def begin_step(self):
        self.backend.pairs.clear()

    def reset_history(self):
        self.pending.clear()
        self.backend.reset_history()


def test_ordinary_contact_reader_keeps_using_existing_native_api(monkeypatch):
    native = NS(subscribe=lambda: None)
    monkeypatch.setattr(
        contacts, "import_module", lambda name: NS(CONTACT_READER_API=2, Reader=lambda: native)
    )
    monkeypatch.setitem(sys.modules, "omni.physx", NS(get_physx_simulation_interface=lambda: NS()))
    monkeypatch.setitem(
        sys.modules, "omni.physx.bindings._physx", NS(ContactEventType=NS(CONTACT_LOST=object()))
    )
    reader = ContactPairs(object())

    reader.bind()

    assert reader._native_reader is native


@pytest.mark.parametrize(
    ("loaded_only", "expected_positions"),
    [(False, [1, 3]), (True, [1, 2])],
)
def test_contact_points_discard_nan_distances(loaded_only, expected_positions):
    reader = ContactPairs(object())
    key = (1, 2)
    threshold = 0.0001
    reader.colliders = {1: ("/World/bowl",), 2: ("/World/tray",)}
    reader._pair_details[key] = (None, threshold, ())
    reader._point_directions[key] = (1, loaded_only)
    samples = [
        (float("nan"), (0, 0, 1)),
        (threshold, (0, 0, 1)),
        (0.001, (0, 0, 1)),
        (threshold, (0, 0, 0)),
    ]
    data = [
        NS(separation=distance, impulse=impulse, position=(index, 0, 0), normal=(0, 0, 1))
        for index, (distance, impulse) in enumerate(samples)
    ]
    header = NS(collider0=1, collider1=2, num_contact_data=len(data), contact_data_offset=0)

    reader._receive_points([header], data)

    assert [position[0] for _, _, position, _ in reader.points] == expected_positions


@pytest.mark.parametrize("native_api", [None, 3], ids=["python", "native"])
def test_loaded_point_subscription_keeps_contacts_within_its_slot(monkeypatch, native_api):
    class Stage:
        pass

    callbacks = []
    interface = NS(subscribe_contact_report_events=callbacks.append)
    native = (
        NS(
            CONTACT_READER_API=native_api,
            Reader=lambda: NS(subscribe=lambda: None, close=lambda: None),
        )
        if native_api
        else None
    )
    monkeypatch.setattr(contacts, "import_module", lambda name: native)
    monkeypatch.setitem(
        sys.modules, "omni.physx", NS(get_physx_simulation_interface=lambda: interface)
    )
    monkeypatch.setitem(
        sys.modules, "omni.physx.bindings._physx", NS(ContactEventType=NS(CONTACT_LOST=object()))
    )
    root = "/World/envs/env_0"
    bowl = root + "/Objects/bowl"
    paths = {
        1: bowl + "/collision",
        2: root + "/Static/tray/collision",
        3: "/World/envs/env_1/Static/tray/collision",
        4: "/World/Shared/table/collision",
    }
    monkeypatch.setitem(
        sys.modules, "pxr", NS(PhysicsSchemaTools=NS(intToSdfPath=paths.__getitem__))
    )
    stage = Stage()
    reader = ContactPairs(stage, namespace=root, tracked_paths=(), loaded_point_paths=[bowl])
    reader.colliders = {handle: (path, 0.0) for handle, path in paths.items()}
    reader.bind()
    assert callbacks == [reader._dispatcher._dispatch]
    peer = ContactPairs(
        stage,
        namespace="/World/envs/env_1",
        tracked_paths=(),
        loaded_point_paths=["/World/envs/env_1/Objects/bowl"],
    )
    peer.bind()
    assert len(callbacks) == 1
    headers = [
        NS(collider0=1, collider1=handle, num_contact_data=1, contact_data_offset=i)
        for i, handle in enumerate((2, 3, 4))
    ]
    data = [NS(separation=0.001, impulse=(0, 0, 1), position=(0, 0, 0), normal=(0, 0, 1))] * 3

    callbacks[0](headers, data)

    assert [support for _, support, _, _ in reader.points] == [paths[2], paths[4]]
    assert peer.points == []
    peer.close()
    reader.close()


def emit(reader, pairs):
    if reader._native_reader:
        reader._native_reader.emit(pairs)
        return
    headers = []
    for index, pair in enumerate(pairs):
        # Use the real Python callback, with pre-resolved SDK collider handles.
        key = pair
        reader._pair_details[key] = (tuple(sorted(pair)), 0.0001, ())
        headers.append(
            NS(collider0=key[0], collider1=key[1], num_contact_data=1, contact_data_offset=index)
        )
    reader._receive(headers, [NS(separation=0.0) for _ in pairs])


def snapshot(reader):
    return deepcopy(
        dict(
            pairs=reader.get_pairs(),
            history=reader.get_pair_history(),
            indirect=reader.get_robot_indirect_contacts(),
            moving=reader._moving_tools,
            time=reader.time_s,
        )
    )


def reset_fixture(native, fail=False):
    readers, states, slots, restored = [], [], [], []
    for i in range(2):
        reader, motion = tracked_reader(root=f"/World/envs/env_{i}")
        if native:
            reader._native_reader = BufferedNativeReader(reader)
        readers.append(reader)
        states.append(motion)
        world = NS(
            config=NS(simulation=NS(initial_settle_s=0.01)),
            scene=NS(contact_pairs=reader),
            robot=NS(control=lambda **kwargs: None),
            capture_physics=lambda: {"original": True},
            restore_physics=lambda saved, index=i: restored.append((index, saved)),
        )
        slots.append(NS(index=i, world=world))
    root = "/World/envs/env_1"
    edges = [
        (root + "/Robot/finger", root + "/Objects/tool/handle"),
        (root + "/Objects/tool/tip", root + "/Objects/ball/sphere"),
    ]
    count = 0

    def physics_step(**kwargs):
        nonlocal count
        # Reset physics temporarily drives the non-reset tool too.
        states[1]["tool"]["velocity"] = [3.0, 0.0, 0.0]
        emit(readers[1], [edges[count % 2]])
        emit(
            readers[0],
            [(p.replace("env_1", "env_0"), q.replace("env_1", "env_0")) for p, q in edges],
        )
        count += 1
        if fail:
            raise RuntimeError("settling failed")

    env = NS(
        slots=slots,
        sim=NS(
            get_physics_dt=lambda: 0.005, step=physics_step, forward=lambda: emit(readers[1], edges)
        ),
        interactive_scene=NS(write_data_to_sim=lambda: None),
        _update_state=lambda *args, **kwargs: None,
    )
    return env, readers, states, restored, edges


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("fail", [False, True])
def test_partial_reset_preserves_nonreset_evidence_and_discards_settling_callbacks(native, fail):
    env, readers, states, restored, edges = reset_fixture(native, fail)
    reader = readers[1]
    states[1]["tool"]["velocity"] = [1.0, 0.0, 0.0]
    reader.begin_step(9.0)
    emit(reader, edges)  # Genuine violation must not be wiped by another reset.
    reader.get_robot_indirect_contacts()
    reader.begin_step(10.0)
    emit(reader, [edges[0]])
    before = snapshot(reader)
    if fail:
        with pytest.raises(RuntimeError, match="settling failed"):
            RBenchEnvironment._settle_worlds(env, [env.slots[0]])
    else:
        RBenchEnvironment._settle_worlds(env, [env.slots[0]])
    assert snapshot(reader) == before
    assert restored == [(1, {"original": True})]
    assert readers[0].get_pair_history() == []
    assert readers[0].get_robot_indirect_contacts() == {}
    assert not any(r._paused for r in readers)
    if native:
        assert reader._native_reader.pending == []
        assert reader._native_reader.recording
    # The genuine in-flight tool is still tracked after the unrelated reset.
    reader.begin_step(10.005)
    emit(reader, [edges[1]])
    assert reader.get_robot_indirect_contacts()["ball"]["physics_steps"] == 2


@pytest.mark.parametrize("native", [False, True])
def test_separate_settling_edges_never_create_a_false_ball_violation(native):
    env, readers, states, restored, edges = reset_fixture(native)
    readers[1].begin_step(10.0)
    RBenchEnvironment._settle_worlds(env, [env.slots[0]])
    assert readers[1].get_robot_indirect_contacts() == {}
    assert readers[1]._moving_tools == {}
    assert readers[1].get_pair_history() == []
    readers[1].begin_step(10.005)
    emit(readers[1], [edges[1]])
    assert readers[1].get_robot_indirect_contacts() == {}


@pytest.mark.parametrize("native", [False, True])
def test_zero_settling_does_not_pause_or_change_other_environment(native):
    env, readers, _, restored, _ = reset_fixture(native)
    env.slots[0].world.config.simulation.initial_settle_s = 0.0
    before = snapshot(readers[1])
    RBenchEnvironment._settle_worlds(env, [env.slots[0]])
    assert snapshot(readers[1]) == before
    assert restored == []


@pytest.mark.parametrize("native", [False, True])
def test_nested_pause_and_resume_preserve_pending_real_contacts(native):
    env, readers, _, _, edges = reset_fixture(native)
    reader = readers[1]
    reader.begin_step(2.0)
    emit(reader, edges)
    with reader.paused():
        before = snapshot(reader)
        with reader.paused():
            emit(reader, [("/World/Unknown/a", "/World/Unknown/b")])
            reader.begin_step(999.0)
        assert reader._paused
        assert snapshot(reader) == before
    assert snapshot(reader) == before
    reader.begin_step(2.005)
    emit(reader, edges)
    assert reader.get_robot_indirect_contacts()["ball"]["physics_steps"] == 2


@pytest.mark.parametrize("native", [False, True])
def test_pause_preserves_direct_robot_and_point_history(native):
    _, readers, _, _, edges = reset_fixture(native)
    reader = readers[1]
    reader.begin_step(3.0)
    backend = reader._native_reader.backend if native else reader
    backend.time_s = 3.0
    backend._record_robot_contact(edges[0], ["tool"])
    reader.points = [("ball", "bin", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))]
    history = deepcopy(reader.get_robot_contacts())
    points = deepcopy(reader.points)
    with reader.paused():
        # Paused point callbacks must return before dereferencing SDK handles.
        reader._receive_points([NS(num_contact_data=1)], [])
        emit(reader, edges)
        assert reader.get_robot_contacts() == history
        assert reader.points == points
    assert reader.get_robot_contacts() == history
    assert reader.points == points

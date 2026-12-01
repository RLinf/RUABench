"""Finite faucet drainage: conservation, real wetting, reopening and timestep edges."""

from copy import deepcopy
from math import ceil, exp

import pytest

from rbench.task.base import TaskStatus
from rbench.task.tasks.d_leak_02 import FaucetLeakModel
from tests.unit.test_leak_stream_footprint import episode as episode


def dry_sample(*, opening=0.0, caught=True):
    return dict(
        valve_opening=opening,
        caught=caught,
        catch_capacity_ml=90.0,
        items=[
            dict(p=[0, 0, 1.1], distance_to_leak=1.0, delivered=False, stream_hit=False)
            for _ in range(2)
        ],
    )


@pytest.mark.parametrize("rate", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("dt", [0.001, 0.005, 0.02, 0.31, 3.0])
def test_tail_runs_out_and_conserves_its_full_inventory_across_time_steps(rate, dt):
    model = FaucetLeakModel(rate=rate, require_catch=False)
    model.flow = 2.0
    sample = dry_sample()
    for _ in range(ceil((model.tail_end_s / rate + 0.01) / dt)):
        model.advance(dt, sample)
    assert model.flow == 0.0
    # The original exponential's full integral is q0*tau = 0.7 mL.
    assert model.total_out == pytest.approx(0.7, abs=1e-12)
    assert model.caught == pytest.approx(0.7, abs=1e-12)
    assert model.pool == model.spill == model.absorbed == 0.0
    emitted = model.total_out
    model.advance(60.0, sample)
    assert model.flow == 0.0 and model.total_out == emitted


def test_early_tail_preserves_existing_flow_response_and_completion_timing():
    model = FaucetLeakModel(require_catch=False)
    model.flow = 2.0
    sample = dry_sample()
    for _ in range(120):
        model.advance(0.005, sample)
    assert model.flow == pytest.approx(2.0 * exp(-0.6 / 0.35))
    assert model.flow > 0.3
    assert not model.on


@pytest.mark.parametrize("elapsed", [0.1, 1.8, 2.44])
@pytest.mark.parametrize("parcel", [0, 1])
def test_any_actual_tail_contact_still_fails_including_final_linear_segment(elapsed, parcel):
    model = FaucetLeakModel(require_catch=False)
    model.flow = 2.0
    sample = dry_sample()
    model.advance(elapsed, sample)
    assert model.flow > 0.0
    sample["items"][parcel]["stream_hit"] = True
    model.advance(0.005, sample)
    assert model.failure == "quality_failure"
    assert model.items[parcel]["wet_contact"]
    assert model.items[parcel]["wet_source"] == "stream"
    sample["items"][parcel]["stream_hit"] = False
    model.ready(sample)
    assert model.failure == "quality_failure"


def test_contact_during_step_that_finishes_the_tail_is_not_lost():
    model = FaucetLeakModel(require_catch=False)
    model.flow = 2.0
    sample = dry_sample()
    model.advance(2.449, sample)
    sample["items"][0]["stream_hit"] = True
    model.advance(0.01, sample)
    assert model.flow == 0.0
    assert model.failure == "quality_failure"


@pytest.mark.parametrize("reopen_at", [0.5, 2.2, 3.0])
def test_reopening_and_reclosing_creates_a_new_tail_from_current_flow(reopen_at):
    model = FaucetLeakModel(require_catch=False)
    model.flow = 2.0
    sample = dry_sample()
    model.advance(reopen_at, sample)
    sample["valve_opening"] = 0.4
    model.advance(0.1, sample)
    assert model.on and model.flow > 0.0
    start_flow, before = model.flow, model.total_out
    sample["valve_opening"] = 0.0
    model.advance(3.0, sample)
    assert model.flow == 0.0
    assert model.total_out - before == pytest.approx(start_flow * 0.35, abs=1e-12)
    sample["valve_opening"] = 1.0
    sample["items"][0]["stream_hit"] = True
    model.advance(0.005, sample)
    assert model.flow > 0.0 and model.failure == "quality_failure"


def test_stopped_stream_does_not_remove_existing_puddle_or_its_wetting():
    model = FaucetLeakModel(require_catch=False)
    model.flow = 2.0
    sample = dry_sample(caught=False)
    model.advance(3.0, sample)
    assert model.flow == 0.0 and model.pool == pytest.approx(0.7)
    remaining = model.pool
    model.advance(10.0, sample)
    assert model.pool == remaining
    sample["items"][0].update(p=[0, 0, 0.82], distance_to_leak=0.0)
    model.advance(0.005, sample)
    assert model.failure == "quality_failure"
    assert model.items[0]["wet_source"] == "pool"
    assert model.total_out == pytest.approx(model.pool + model.absorbed + model.caught)


@pytest.mark.parametrize("parcel", [0, 1])
def test_sixty_seconds_closed_then_geometrically_confirmed_hit_stays_dry(episode, parcel):
    task, state = episode
    model = task.model
    model.flow = 2.0
    item = state["entities"][f"work{parcel}"]
    item.update(
        position=[-0.15, 0.5, 1.0], grasped=True, support_contact_n={}, support_contact_force_w={}
    )
    # Keep the episode active, not delivered, while the actual model drains.
    for i in range(1200):
        state["sim_time_s"] = (i + 1) * 0.05
        model.advance(0.05, task.sample(state))
        assert task.evaluate(state).status == TaskStatus.RUNNING
    before = deepcopy(model.items)
    item["position"] = [*task.config.flow_origin_m[:2], 1.0]
    sample = task.sample(state)
    assert sample["items"][parcel]["stream_hit"]  # Query oracle matches actual geometry.
    assert model.flow == 0.0
    assert task.evaluate(state).status == TaskStatus.RUNNING
    assert model.items == before and not model.failure


def test_never_opened_faucet_does_not_invent_tail_water():
    model = FaucetLeakModel(require_catch=False)
    sample = dry_sample()
    sample["items"][0]["stream_hit"] = True
    model.advance(3.0, sample)
    assert model.flow == model.total_out == 0.0
    assert not model.failure


def test_small_real_opening_keeps_flowing_and_wetting_until_actually_closed():
    model = FaucetLeakModel(require_catch=False)
    sample = dry_sample(opening=1e-6)
    model.advance(60.0, sample)
    assert model.flow == pytest.approx(2e-6)
    sample["items"][0]["stream_hit"] = True
    model.advance(0.005, sample)
    assert model.failure == "quality_failure"

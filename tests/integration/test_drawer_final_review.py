"""History boundary tests using controlled CPU states, not physics exploit evidence."""

from copy import deepcopy

import pytest

from tests.integration.test_drawer_retrieval_native import (
    create,
    extract,
    initial,
    load_and_dispatch,
    open_source,
    targets,
)


@pytest.fixture(scope="module")
def template():
    return create()


@pytest.mark.parametrize("target_index", [0, 1])
def test_opening_after_closed_drawer_exit_while_hovering_cannot_create_retrieval(
    template, target_index
):
    task = deepcopy(template)
    s = initial(task)
    task.evaluate(s)
    name = targets(task)[target_index]
    extract(task, s, name, lift=0.25)
    assert not task.retrieval.extracted(name)
    # Separate episodes: both targets may share one source drawer.
    # Controlled re-position above the opened drawer; no passage through its cavity.
    open_source(task, s, name)
    assert not task.retrieval.extracted(name)
    result = load_and_dispatch(task, s)
    assert str(result.status) == "failure" and result.score < 100


def test_physical_reset_clears_successful_retrieval_not_only_resampling(template):
    task = deepcopy(template)
    s = initial(task)
    task.evaluate(s)
    name = targets(task)[0]
    open_source(task, s, name)
    extract(task, s, name)
    assert task.retrieval.extracted(name)
    task.reset_state()
    assert not any(any(p.values()) for p in task.retrieval.progress.values())
    assert task.terminal is None and task.loaded_since is None


def test_repeated_observation_cannot_invent_another_source_phase(template):
    task = deepcopy(template)
    s = initial(task)
    task.evaluate(s)
    before = deepcopy(task.retrieval.progress)
    for _ in range(10):
        task.evaluate(deepcopy(s))
    assert task.retrieval.progress == before

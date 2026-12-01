"""Manifest registration, legacy imports and invalid external records."""

from copy import deepcopy

import pytest

from rbench.evaluation.summary import summarize


def episode(mode="offline", seed=0, method="gr00t"):
    return {
        "schema_version": 1,
        "environment": "rbench",
        "method": method,
        "run_id": f"run-{mode}-{seed}",
        "trial_id": f"task/warehouse/{seed}",
        "task": "task",
        "scene": "warehouse",
        "seed": seed,
        "budget": {"mode": mode},
        "status": "failure",
        "native_verdict": False,
        "task_score": {"total": 15, "points": {"reach": 15}},
        "token_ledger": {"coverage": "unknown", "entries": []},
        "timing": {"run_s": 3, "stop_s": 2, "tail_s": 1, "observed_s": 3, "success_s": None},
    }


def plan(record, **extra):
    return {**{k: record[k] for k in ("method", "trial_id", "task", "scene", "seed")}, **extra}


def test_same_method_task_scene_seed_can_register_both_modes():
    offline, realtime = episode(), episode("realtime")
    realtime.update(native_verdict=True, status="success", task_score={"total": 100})
    trials = [plan(offline, mode="offline"), plan(realtime, budget=realtime["budget"])]
    result = summarize(trials, [realtime, offline])
    assert {r["mode"]: r["native_sr_macro"] for r in result["methods"]} == {
        "offline": 0,
        "realtime": 1,
    }
    for group in ("cells", "tasks"):
        assert {r["mode"]: r["valid"] for r in result[group]} == {"offline": 1, "realtime": 1}
        assert all(r["token_usage"] == "-" for r in result[group])


def test_legacy_manifest_resolves_mode_and_keeps_different_seeds_separate():
    records = [episode("offline", 0), episode("realtime", 1)]
    trials = list(map(plan, records))
    results = summarize(trials, records)
    assert {r["mode"] for r in results["tasks"]} == {"offline", "realtime"}
    missing = plan(episode("offline", 2))
    with pytest.raises(ValueError, match="Specify mode"):
        summarize([*trials, missing], records)
    assert summarize([trials[0], missing], records[:1])["methods"] == [
        {
            "method": "gr00t",
            "environment": "rbench",
            "mode": "offline",
            "method_kind": "vla",
            "complete": False,
            "native_sr_macro": None,
        }
    ]


def test_shared_trial_id_is_scoped_to_benchmark_and_mode():
    native = episode()
    other = dict(
        native,
        environment="libero",
        run_id="libero-run",
        status="success",
        native_verdict=True,
        task_score={"total": 100},
    )
    native_plan = plan(native, environment="rbench", mode="offline")
    other_plan = plan(other, environment="libero", mode="offline")
    trials = [native_plan, other_plan]
    result = summarize(trials, [other, native])
    assert {r["environment"]: r["native_sr_macro"] for r in result["methods"]} == {
        "rbench": 0,
        "libero": 1,
    }
    with pytest.raises(ValueError, match="Duplicate manifest"):
        summarize([*trials, native_plan], [])
    with pytest.raises(ValueError, match="Ambiguous manifest"):
        summarize([*trials, plan(native)], [])
    with pytest.raises(ValueError, match="Unplanned"):
        summarize([native_plan], [other])


def test_mode_metadata_cannot_certify_an_ambiguous_or_mismatched_trial():
    record = episode()
    with pytest.raises(ValueError, match="conflicts with budget.mode"):
        summarize([plan(record, mode="realtime", budget=record["budget"])], [])
    with pytest.raises(ValueError, match="Ambiguous manifest"):
        summarize([plan(record), plan(record, mode="offline")], [])
    with pytest.raises(ValueError, match="Unplanned mode"):
        summarize([plan(record, mode="realtime")], [record])
    with pytest.raises(ValueError, match="register each mode"):
        summarize([plan(record)], [record, episode("realtime")])


@pytest.mark.parametrize(
    "kind, status",
    [("vla", "-"), ("wam", "-"), ("baseline", "-"), ("unclassified", "unclassified")],
)
def test_token_applicability_even_for_old_metered_records(kind, status):
    record = episode(method="custom-method")
    record["token_ledger"] = {
        "coverage": "complete",
        "entries": [{"input_tokens": 75, "output_tokens": 9, "model": "archived-model"}],
    }
    result = summarize([plan(record, method_kind=kind)], [record])
    for group in ("cells", "tasks"):
        assert result[group][0]["method_kind"] == kind
        assert result[group][0]["token_usage"] == status
        assert result[group][0]["task_scores"]["total"]["mean"] == 15


def test_agent_usage_preserves_counts_and_corrects_legacy_all_unknown_partial():
    missing = episode(seed=1, method="custom")
    missing["token_ledger"] = {
        "coverage": "partial",
        "entries": [
            {"input_tokens": None, "output_tokens": None},
            {"input_tokens": None, "output_tokens": None},
        ],
    }
    measured = episode(method="custom")
    measured["token_ledger"] = {
        "coverage": "complete",
        "entries": [{"input_tokens": 0, "output_tokens": 9}],
    }
    records = [missing, measured]
    result = summarize([plan(r, method_kind="agent") for r in records], records)["tasks"][0]
    usage = result["token_usage"]
    assert usage["episode_counts"] == {
        "complete": 1,
        "partial": 0,
        "unknown": 1,
        "not_applicable": 0,
    }
    assert [(r["input_tokens"], r["output_tokens"]) for r in usage["observed_totals"]] == [
        (None, None),
        (0, 9),
    ]
    assert missing["token_ledger"]["coverage"] == "partial"


def test_manifest_checks_specified_execution_fields_and_method_kind():
    r = episode()
    r.update(execution={"physics_hz": 200, "control_hz": 20}, method_kind="vla")
    assert summarize([plan(r, execution={"control_hz": 20})], [r])["methods"][0]["complete"]
    with pytest.raises(ValueError, match="Mismatched execution.control_hz"):
        summarize([plan(r, execution={"control_hz": 10})], [r])
    with pytest.raises(ValueError, match="Mismatched method_kind"):
        summarize([plan(r, method_kind="agent")], [r])


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("native_verdict", True, "native verdict"),
        ("native_verdict", 0, "native verdict"),
        ("task_score.total", 125, "out of range"),
        ("task_score.total", float("nan"), "finite number"),
        ("task_score.total", False, "finite number"),
        ("task_score.total", 100, "Invalid RBench score"),
        ("task_score.points.reach", -1, "out of range"),
        ("timing.run_s", -1, "out of range"),
        ("timing.run_s", float("inf"), "finite number"),
        ("timing.stop_s", 3.5, "Out-of-order"),
        ("timing.observed_s", 1, "Out-of-order"),
        ("timing.tail_s", 0.5, "tail_s"),
        ("timing.success_s", 0.5, "successful episode"),
    ],
)
def test_malformed_external_record_is_rejected(field, value, error):
    record = episode()
    current = record
    *parents, final = field.split(".")
    for key in parents:
        current = current[key]
    current[final] = value
    with pytest.raises(ValueError, match=error):
        summarize([plan(record)], [record])


def test_preserves_unknown_score_and_uncertified_clock_with_known_local_elapsed():
    record = episode()
    record["task_score"] = None
    record["timing"].update(run_s=None, tail_s=None, executor_run_s=2.5)
    cell = summarize([plan(record)], [record])["cells"][0]
    assert cell["valid"] == 1 and cell["run_s"]["missing"] == 1
    assert cell["task_scores"]["total"] == {"mean": None, "measured": 0, "missing": 1}
    invalid = deepcopy(record)
    invalid["timing"]["executor_run_s"] = 4
    with pytest.raises(ValueError, match="Out-of-order executor"):
        summarize([plan(invalid)], [invalid])


def test_duplicate_seed_alias_cannot_inflate_success_rate():
    success = dict(episode(), status="success", native_verdict=True, task_score={"total": 100})
    failure = episode(seed=1)
    alias = dict(success, trial_id="alias", run_id="copy")
    trials = [plan(success), plan(failure)]
    assert summarize(trials, [success, failure])["cells"][0]["native_sr"] == 0.5
    with pytest.raises(ValueError, match="Duplicate trial condition"):
        summarize([*trials, plan(alias, mode="offline")], [success, failure, alias])
    invalid = dict(success, run_id="startup", status="infra_invalid", native_verdict=None)
    cell = summarize(trials, [invalid, success, failure])["cells"][0]
    assert (cell["valid"], cell["infra_invalid_attempts"], cell["native_sr"]) == (2, 1, 0.5)


def test_validate_verdict_source_and_weight():
    record = episode()
    spec = plan(record)
    record.update(verdict_source="RBench.method_failure", native_task_status="running")
    assert summarize([spec], [record])["cells"][0]["task_scores"]["points"]["reach"]["mean"] == 15
    record.update(
        status="success",
        native_verdict=True,
        native_task_status="failure",
        verdict_source="RBench.TaskResult.status",
    )
    with pytest.raises(ValueError, match="Native task status"):
        summarize([spec], [record])
    record.update(status="failure", native_verdict=False)
    for source in ("RBench.method_failure", "RBench.runtime_outcome"):
        with pytest.raises(ValueError, match="native task success"):
            summarize([spec], [dict(record, verdict_source=source, native_task_status="success")])
    record["task_score"] = {"total": 95, "weights": {"reach": 10}, "points": {"reach": 95}}
    with pytest.raises(ValueError, match="reach.*95.*10"):
        summarize([spec], [record])


def test_imported_usage_counts_each_request_once():
    record = episode(method="agent")
    entry = dict(
        provider="p", module="planner", request_id="first", input_tokens=100, output_tokens=10
    )
    ledger = record["token_ledger"] = {"coverage": "complete", "entries": [entry, dict(entry)]}

    def usage():
        return summarize([plan(record)], [record])["tasks"][0]["token_usage"]

    def counters():
        (row,) = usage()["observed_totals"]
        return row["input_tokens"], row["output_tokens"]

    assert counters() == (100, 10)
    ledger["entries"].append(dict(entry, request_id="retry"))
    assert counters() == (200, 20)
    ledger["entries"].append(dict(entry, output_tokens=11))
    with pytest.raises(ValueError, match="Conflicting.*first"):
        usage()
    ledger["entries"] = []
    assert usage()["episode_counts"]["unknown"] == 1
    ledger["entries"] = [dict(entry, input_tokens=0, output_tokens=0)]
    assert counters() == (0, 0)
    assert usage()["episode_counts"]["complete"] == 1

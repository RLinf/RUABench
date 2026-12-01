# Success-audit scoring tools

Native scoring for W-U14, R-FOAM-01, R-PICKLE-01, R-ELECTRORECOVERY-01
and R-IRON-OXYGEN-01 is implemented in rbench.task.shared.scoring.
W-U17 keeps its progress reader and settlement in rbench.task.tasks.w_u17.
Their ordinary evaluate() returns TaskResult.score (integer0–100), exported
by the PR144 runtime as info["score"]. These scripts re-export the shared
implementation for audit compatibility; production tasks do not import scripts.
Each existing evaluator runs once, and reset/sample clears task-owned scores.

The small [rubric fixture](../../tests/fixtures/success_audit/rubrics.json)
preserves the original six definitions and their source-page SHA-256 without
including the original HTML, videos, machine paths or dataset records.

| Task | Original component maxima |
| --- | --- |
| W-U14 | 20, 15, 25, 30, 10 |
| R-FOAM-01 | 10, 80, 10 |
| R-PICKLE-01 | 15, 35, 15, 25, 10 |
| R-ELECTRORECOVERY-01 | 15, 30, 25, 20, 10 |
| R-IRON-OXYGEN-01 | 10, 15, 15, 30, 20, 10 |
| W-U17 | 15, 15, 60, 10 |

Native SUCCESS receives100 even when a legal strategy did not produce a
particular observed milestone. Missing milestones remain unobserved; the
settlement adjustment records the difference. Ordinary failure keeps historical
milestones and currently valid partial credit. Current delivery, quality,
release and stability conditions can revoke credit before termination.

Only a recorded, confirmed prohibited-bypass certificate from a trusted external
guard overrides the episode to FAIL0. These modules define settlement after
such evidence exists; they add no teleport, asset-substitution or sensor-fraud
detectors. Suspicion, missing expert actions, ordinary safety failure and a
different legal strategy are not automatically hacking. Exported certificate
records are copies and cannot clear the persistent episode decision.

Each reset requires a new ledger and a new trusted caller episode identifier,
including a reset using the same seed. A native terminal result, actual runtime
timeout or confirmed bypass blocks further progress. Pending suspicion does
not block progress. Infrastructure-invalid results have a null score.

The IRON grasp milestone requires native bilateral contact evidence, a true
grasp flag and finite left/right finger forces each above0.1N. A geometry-only
heuristic flag is not evidence of an actual grasp. This does not add a lift
threshold or a new native success gate. The W-U17 reader separately checks the
declared support separation required by its pickup milestone.

## Trusted caller example

The caller must run ordinary native update/physics/snapshot/evaluate first.
`native_result` below is the original `Task.evaluate` result saved in
`slot.result`, not an expert-wrapper reason or policy-supplied text.

```python
from scripts.success_audit.native_progress import collect_native_facts
from scripts.success_audit.settlement_adapter import ProgressLedger

# New object and episode_id after every reset.
ledger = ProgressLedger(task.task_id, episode_id)

# On each trusted evaluator observation, before its first score termination:
if ledger.terminal_status is None and not ledger.confirmed_violations:
    facts = collect_native_facts(task, slot.state)
    ledger.observe(facts, source=private_step_reference, episode_id=episode_id)

runtime_outcome = (
    "timeout" if not slot.active and slot.outcome == "timeout" else None
)
report = ledger.settle(
    native_result.status,
    reason=native_result.reason,
    runtime_outcome=runtime_outcome,
    infra_invalid=trusted_runtime_invalid,
    violations=trusted_guard_certificates,
)
```

W-U17 uses `WU17Scorer.observe_native(task, state, ...)` and the same narrow
`settle(..., runtime_outcome=...)` contract. Its certificate type is
`ViolationCertificate`; the five-task adapter uses `ViolationEvent`. Both are
module-qualified APIs, with no wildcard imports or shared mutable registry.

The runtime can finish a slot as `timeout` while its original native result is
still RUNNING. Only the actual inactive-slot event maps to FAILpartial. Do not
infer it from reason text, wall-clock time or `sim_time_s >=150`. Other slot
outcomes, including `success`, map to `None`; unsupported values passed directly
to this narrow parameter raise `ValueError`. Native SUCCESS takes precedence and
remains100, including an expert retained after success whose slot later times
out. Repeated settlement retains the original terminal diagnostic and score.

## Checks

Run from the repository root. Asset-free unit tests use only the standard
library and controlled reader facts or native-shaped state stubs:

```bash
python -m unittest discover -s tests/unit -p 'test_success_audit_settlement.py'
python -m unittest discover -s tests/unit -p 'test_success_audit_lifecycle.py'
python -m unittest discover -s tests/unit -p 'test_success_audit_iron_reader.py'
python -m unittest discover -s tests/unit -p 'test_success_audit_invariants.py'
python -m unittest discover -s tests/unit -p 'test_wu17_score_policy.py'
```

Optional checks exercise the current imported native task implementation and
require the normal RBench Python dependencies. The W-U17 integration fixture
skips when an official recipe is missing (`FileNotFoundError`); invalid metadata
or a failed predicate is not silently skipped. Install official task metadata
before claiming native coverage. The five-task command reports unresolved
initial readers as unverified and exits nonzero; it does not substitute assets.

```bash
python -m pytest -q tests/integration/test_success_audit_wu17_native.py
python -m scripts.success_audit.check_native_five --output outputs/success-audit/native-five
python -m scripts.success_audit.check_wu14_timing --output outputs/success-audit/wu14-timing
```

The W-U14 timing check explicitly uses controlled support geometry with the
unmodified native evaluator; it is not an official-asset physics test. None of
these commands starts a GPU or proves physical grasp, lift, transport, full
expert success, all-seed success or complete anti-hacking coverage.

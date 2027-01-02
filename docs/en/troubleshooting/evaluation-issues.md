> [Docs Home](../README.md) · [Troubleshooting](README.md) · [Online Version ↗](https://ruabench.github.io/docs/evaluation-issues.html) · [Chinese](../../zh/troubleshooting/evaluation-issues.md)

# Evaluation issues

Start with the first error in the episode output, then check the policy endpoint or runtime clock.

<a id="evaluation-issues-platform"></a>
## Preview fails with `No module named 'fcntl'`

The evaluation launcher imports Linux file locking even for a command preview. Run `ruabench eval` in a Linux environment. For a check on native Windows, the Python 3.11 CLI can still list the task registry and the [mock server](../usage/policy-integration.md#policy-mock) can answer metadata requests.

<a id="evaluation-issues-output"></a>
## The output directory must be empty

For a single episode, choose a fresh path for each attempt, including a preview. Keep the previous directory if you need its layouts or metrics.

<a id="evaluation-issues-the-policy-probe-fails"></a>
## The policy probe fails

Run the metadata request from the simulator machine. If the connection is refused, check that the server is running and the host and port match your endpoint. For the [Panda example](../usage/policy-integration.md#policy-mock), look for `protocol` equal to `ruabench.pi05.v1` and `contract.control_hz` equal to `20`. If `backend` is `mock`, start a trained server before running a suite.

```bash
curl -fsS http://127.0.0.1:8780/metadata | python -m json.tool
```

<a id="evaluation-issues-an-action-fails-at-the-first-step"></a>
## An action fails at the first step

Inspect `env_0/events.jsonl`. Check the action shape, joint ordering and finite values. A Panda single-arm contract expects 8 values, dual-ARX5 gripper expects 14, FR3 + Sharpa expects 29, and dual-ARX5 + Sharpa expects 56. Check the [embodiment contract](../usage/policy-integration.md#embodiment-contracts) and your adapter’s joint definition in `policy/common/embodiment.py`.

<a id="late-actions"></a>
## The policy misses a moving target

If the timing checks pass, a long inference call or a sequence of observation queries can leave less time to act. Compare the same checkpoint and layout in Offline and at 1×. A missed target with a valid clock is a method outcome and counts toward the score. Inspect the recorded timing before rerunning the trial. [Compare with the published results across timing modes](https://ruabench.github.io/leaderboard/).

<a id="evaluation-issues-an-online-trial-is-infrastructure-invalid"></a>
## An online trial is infrastructure-invalid

For `realtime_clock_overrun`, verify that the Linux CPU governor is on `performance` (not `powersave` or container CPU throttling), that each worker has enough physical cores inside one NUMA node, and that GPUs are not contended. For `realtime_image_timeout`, check that the [real-time rendering preset](../usage/configuration.md#offline-and-realtime-settings) is active, that caches are [prewarmed and isolated per worker](../simulation/parallel-environments.md#parallel-prewarm), and whether dual-arm dexterous + cuRobo runs need a separate planner GPU. Retain the failed output, then rerun the affected trial on an uncontended host.

Fixed-layout suites do not retry automatically. Inspect `incomplete.json` in the trial directory and `failed_trials.tsv` in the tier directory. After fixing the issue, rerun with the same arguments and output directory. The runner preserves the interrupted attempt. The [protocol & timing section](../usage/evaluation.md#evaluation-protocol-interpret-invalid-trials) describes the recorded clock and frame-age checks.

<a id="evaluation-issues-report-a-reproducible-issue"></a>
## Report a reproducible issue

Include the repository commit, task ID, embodiment, layout ID or seed, timing mode, command and first relevant error when filing a [repository issue](https://github.com/RLinf/RUABench/issues).

---

← Previous: [Installation Issues](installation-issues.md) &nbsp;|&nbsp; Next: [Community](../community.md) →

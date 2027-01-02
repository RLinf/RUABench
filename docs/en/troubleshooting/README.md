> [Docs Home](../README.md) · [Online Version ↗](https://ruabench.github.io/docs/common-issues.html) · [Chinese](../../zh/troubleshooting/README.md)

# Common issues overview

Start with the first command that failed. If you can list the tasks but an episode will not start, check the scene assets and simulator before reinstalling the CLI.

<a id="setup"></a>
## Installation and assets

| Symptom | What to check |
| --- | --- |
| The task list will not load | [Check the active Python environment and the installed package.](installation-issues.md#installation-issues-registry) |
| Hugging Face returns 401, 403 or 404 | [Check account access, repository ID and revision.](installation-issues.md#installation-issues-access) |
| Missing `parameters.yaml` | [Verify the asset directory and its marker file.](installation-issues.md#installation-issues-the-task-registry-works-but-assets-are-missing) |
| Headless startup stalls | [Check the simulator startup log.](installation-issues.md#installation-issues-headless-startup-stalls) |

<a id="runs"></a>
## Evaluation runs

| Symptom | What to check |
| --- | --- |
| Preview cannot import `fcntl` | [Check the operating system used by the launcher.](evaluation-issues.md#evaluation-issues-platform) |
| The policy server does not respond | [Test the endpoint from the simulator host.](evaluation-issues.md#evaluation-issues-the-policy-probe-fails) |
| The first action fails | [Match the action dimensions and embodiment contract to the robot.](evaluation-issues.md#evaluation-issues-an-action-fails-at-the-first-step) |
| An online run is invalid | [Check for clock overruns or delayed camera frames.](evaluation-issues.md#evaluation-issues-an-online-trial-is-infrastructure-invalid) |

<a id="report"></a>
## Report a problem

Keep the original output directory. Include the command, first error, code revision, task ID, robot, layout ID or seed and timing mode in your [issue report](evaluation-issues.md#evaluation-issues-report-a-reproducible-issue).

---

← Previous: [Target Selection Tasks](../simulation/tasks/target-selection.md) &nbsp;|&nbsp; Next: [Installation Issues](installation-issues.md) →

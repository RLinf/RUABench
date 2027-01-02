> [Docs Home](../README.md) · [Usage](README.md) · [Online Version ↗](https://ruabench.github.io/docs/submission.html) · [Chinese](../../zh/usage/submission.md)

<a id="content"></a>
# RUABench Submission

[Reference layouts](evaluation.md#reference-layouts) are now available for local testing from [RLinf/RUABench](https://huggingface.co/datasets/RLinf/RUABench/tree/main/layouts) on Hugging Face. Only **official evaluations on non-public layouts** count toward the leaderboard.

<a id="submission-checklist"></a>
## Submit local results and reproduction steps

Participating teams should follow the [evaluation guide](evaluation.md#leaderboard-evaluate-a-pinned-suite) to test locally and include setup instructions plus the commands to start and evaluate the model so the RUABench team can reproduce the run and publish official scores on the [leaderboard](https://ruabench.github.io/leaderboard/).

<a id="submission-materials"></a>
## Submission Package

1. **Model and run metadata.** Participating teams may apply per embodiment track, and each selected embodiment track must be evaluated across all four timing modes **(`offline`, `low`, `medium`, `realtime`)**. Specify the model name, policy kind and adapter, checkpoint tag, and selected embodiment track.

   Within each submission, **all tasks and all four timing modes for a given robot embodiment must use a single fixed policy system**: model weights, the agent harness, prompt-generation rules, memory modules, tools, and skill library must be frozen before official evaluation and must not be switched by task or timing mode.

   The **10 single-arm gripper compositional tasks** are held out strictly for evaluation, and this restriction applies equally to **robot-use agents** and **end-to-end policies** (VLA, WAM, RL, etc.): on the single-arm gripper track, teams may train models or accumulate reusable memories and atomic skills only on the 32 atomic tasks, and **must not** use trajectories or rollouts from the 10 compositional tasks to train or fine-tune model weights, nor author task-specific descriptions, prompts, memory entries, **task-specific skills**, or hardcoded scripts for those 10 tasks (models may rely only on the public task instructions and descriptions returned by the environment and decompose steps online during evaluation).

2. **Reproduction instructions.** Participating teams should provide setup steps, the model server startup command, and evaluation commands (including the suite or layout source used).

3. **Local run artifacts.** Participating teams should provide `summary_table.md`, `summary_table.csv`, per-tier `summary.json`, and `completed.json` from the suite output directory, along with per-trial `result.json`, `episode_metrics.json`, and recorded videos (`review.mp4`, `wrist.mp4`) for verification (or per-trial results and videos if testing on a single layout).

<a id="submission-process"></a>
## Apply through the website

Participating teams can complete the [official evaluation form](https://ruabench.github.io/eval/) as follows.

1. Select an access method such as a model API, a policy server, or a checkpoint.
2. Enter the team, organization, policy name, email, submission type, and robot embodiment, and choose a preferred contact channel.
3. Review and acknowledge the evaluation protocol, then submit the application. The RUABench team will contact the participating team through the preferred channel (such as email) to arrange model access.

<a id="submission-privacy"></a>
## Code, weights and privacy

Participating teams decide whether to open-source their code and weights and can apply for official evaluation without making those materials public. To ensure reproducible runs and accurate inference-latency measurement across timing tiers, participating teams must provide reproducible inference code and the necessary model weights (or a mutually agreed private deployment or model interface) for official evaluation.

The RUABench team respects the privacy of participating teams and uses private materials strictly within the agreed access scope for evaluation. The public leaderboard displays only official scores and model information agreed for publication. Without authorization from the participating team, the RUABench team will not disclose or redistribute private code, weights, or credentials.

Participating teams should apply through the website and share private code, weights, and credentials via email or the channel arranged with the team.

---

← Previous: [Evaluation](evaluation.md) &nbsp;|&nbsp; Next: [Simulation Tasks](../simulation/README.md) →

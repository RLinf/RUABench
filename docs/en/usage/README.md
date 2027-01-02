> [Docs Home](../README.md) · [Online Version ↗](https://ruabench.github.io/docs/usage.html) · [Chinese](../../zh/usage/README.md)

# Usage Overview

Install the simulator and assets, connect a policy server, test your model and apply for official evaluation.

<a id="documentation"></a>
<a id="start"></a>
## Getting Started

1. **Install & Download.** Set up [Isaac Sim and Isaac Lab](installation.md#installation-simulator), verify the C++ extensions, and [download the scene assets](installation.md#installation-download-the-assets).
2. **Policy Integration.** Start a [built-in policy service](policy-integration.md#supported-baselines) or register a [custom adapter](policy-integration.md#policy-integration-register-a-custom-policy), and match your output to the [embodiment contract](policy-integration.md#embodiment-contracts).
3. **Evaluation and Submission.** Start with a [single-episode check](evaluation.md#quick-evaluation), then run the [full four-tier suite](evaluation.md#leaderboard-evaluate-a-pinned-suite). [Reference layouts](evaluation.md#reference-layouts) are now available for comparing timing tiers from the same initial state. Follow the [submission checklist](submission.md#submission-checklist) to prepare results and reproduction steps before [applying for official evaluation](https://ruabench.github.io/eval/).

<a id="guides"></a>
## Guide Directory

| Guide | What you can do |
| --- | --- |
| [Install & Download](installation.md) | Install the simulator runtime, verify C++ extensions, and download or point to scene assets. |
| [Policy Integration](policy-integration.md) | Launch baseline servers, wire a custom `--spec` adapter, and inspect [action dimensions and cameras](policy-integration.md#embodiment-contracts). |
| [Simulation Console](interactive-console.md) | Set up the Linux host and open the browser console locally or over SSH from Linux, macOS, or Windows. |
| [Configurations](configuration.md) | Inspect resolved YAMLs, tune rendering or GPU placement, and look up [CLI flags](configuration.md#cli-reference). |
| [Evaluation](evaluation.md) | Read the four-tier protocol and metrics, run a single-episode check, and launch a full suite. |
| [RUABench Submission](submission.md) | Check submission materials, application steps and privacy safeguards. |
| [Common Issues](../troubleshooting/README.md) | Troubleshoot [installation and asset errors](../troubleshooting/installation-issues.md) or [policy and timing failures](../troubleshooting/evaluation-issues.md). |
| [Task Gallery](../simulation/README.md) | Browse all 73 task configurations and watch reference rollout recordings. |
| [Leaderboard ↗](https://ruabench.github.io/leaderboard/) | Compare published results across embodiments and timing tiers. |

---

Next: [Install & Download](installation.md) →

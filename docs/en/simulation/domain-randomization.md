> [Docs Home](../README.md) · [Simulation](README.md) · [Online Version ↗](https://ruabench.github.io/docs/domain-randomization.html) · [Chinese](../../zh/simulation/domain-randomization.md)

# Domain Randomization

Using [Fetch Iced Drink](tasks/reactive-control.md#fetch-iced-drink-dual-arm) as an example, the same task switches scene backgrounds, surface textures, and tabletop distractors across randomized layouts.

<a id="domain-randomization-demo"></a>
<a id="domain-randomization-video"></a>

*▶ [Watch the domain randomization example (`random.mp4`)](https://ruabench.github.io/docs/media/random.mp4)*

<a id="what-can-be-randomized"></a>
## What can be randomized

| Aspect | Description |
| :--- | :--- |
| Surface textures | Random materials on surfaces, from deterministic seeds |
| Distractors | Extra objects around the workspace vary in type and position across layouts |
| Scene background | **Home**, **Warehouse**, or **Laboratory** |

<a id="environments-per-task"></a>
## Environments per task

| **3** | **5** | **15** | **1,095** |
| :---: | :---: | :---: | :---: |
| Scenes | Frozen layouts per scene | Environments per task | Evaluation instances (73 × 15) |

This example uses five layouts per scene. By default, a local suite runs the trials listed in your manifest. Pick a subset with `--scene` (`home`, `warehouse`, `laboratory`) and `--layout-index` (`0`–`4`).

---

← Previous: [Embodiments & Splits](embodiments.md) &nbsp;|&nbsp; Next: [Parallel Environments](parallel-environments.md) →

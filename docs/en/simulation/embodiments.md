> [Docs Home](../README.md) · [Simulation](README.md) · [Online Version ↗](https://ruabench.github.io/docs/embodiments.html) · [Chinese](../../zh/simulation/embodiments.md)

# Embodiments & Splits

RUABench spans four robot platforms. Shared workflows run on several morphologies under identical dynamics, while dedicated tasks target bimanual coordination and multi-finger dexterity.

<a id="platforms"></a>
## Platforms

For the single-arm FR3 with a Sharpa Wave W01 hand, we collected demonstrations via VR teleoperation and expanded them with MimicGen. Scripted experts generated all remaining training trajectories for the single-arm Panda and dual-arm ARX5 grippers using cuRobo for motion planning.

| Embodiment | Icon | Expert trajectories for training |
| :--- | :---: | ---: |
| Single-arm Franka Panda + parallel gripper | `1G` | 3,840 |
| Single-arm FR3 + Sharpa Wave W01 hand | `1D` | 864 |
| Dual ARX5 + parallel grippers | `2G` | 1,560 |
| Dual ARX5 + Sharpa Wave W01 hands | `2D` | 0 |

<a id="task-splits"></a>
## Task splits

| Task type | Icon | Purpose |
| :--- | :---: | :--- |
| Atomic Task | `Atomic` | Test core manipulation skills in a standalone task with timing constraints. |
| Compositional Task | `Compositional` | Test whether familiar skills transfer to unseen sequences as physical state and elapsed time carry over between stages. |
| Cross-Embodiment Task | `Cross-Embodiment` | Isolate the effect of embodiment by repeating the same single-arm gripper tasks on other platforms under identical dynamics. |
| Dedicated Task | `Dedicated` | Evaluate tasks that require coordination between two arms or precise control of multiple fingers. |

<a id="compositional-workflows"></a>
### Compositional workflows

| Task | Components |
| :--- | :--- |
| [Pack Order](tasks/target-selection.md#pack-order) | [Reload Order](tasks/target-selection.md#reload-order) + [Pack and Ship Carton](tasks/long-horizon-planning.md#pack-and-ship-carton) |
| [Dispatch Parcels](tasks/target-selection.md#dispatch-parcels) | Drawer Search + Dispatch Parcels |
| [Rack Two Mugs](tasks/precise-execution.md#rack-two-mugs) | Cup Rescue + [Hang Mug](tasks/motion-prediction.md#hang-mug) |
| [Nest Bowl Sets](tasks/precise-execution.md#nest-bowl-sets) | [Stack Bowls](tasks/precise-execution.md#stack-bowls) + Color-Matched Tray |
| [Bank Hidden Ball](tasks/motion-prediction.md#bank-hidden-ball) | [Find Ball](tasks/target-selection.md#find-ball) + [Bank Ball](tasks/motion-prediction.md#bank-ball) |
| [Process Iron Wire](tasks/long-horizon-planning.md#process-iron-wire) | [Derust Plate](tasks/reactive-control.md#derust-plate) + [Burn Iron](tasks/long-horizon-planning.md#burn-iron) |
| [Prop and Sort Tools](tasks/long-horizon-planning.md#prop-and-sort-tools) | [Fetch Wrench](tasks/precise-execution.md#fetch-wrench) + [Slot Tools](tasks/precise-execution.md#slot-tools) |
| [Fetch and Serve Steak](tasks/long-horizon-planning.md#fetch-and-serve-steak) | [Fetch Iced Drink](tasks/reactive-control.md#fetch-iced-drink) + [Sear Steak](tasks/reactive-control.md#sear-steak) |
| [Clear and Pack Obstacles](tasks/long-horizon-planning.md#clear-and-pack-obstacles) | [Clear Track](tasks/motion-prediction.md#clear-track) + [Pack and Ship Carton](tasks/long-horizon-planning.md#pack-and-ship-carton) |
| [Separate and Assay Sample](tasks/long-horizon-planning.md#separate-and-assay-sample) | [Separate Layers](tasks/reactive-control.md#separate-layers) + [Titrate Solution](tasks/reactive-control.md#titrate-solution) |

<a id="skills"></a>
## Manipulation Skills

RUABench covers **36 skills**, grouped by the embodiment whose tasks use them.

![36 manipulation skills grouped by single-arm gripper, dual-arm grippers and dexterous hands](../../readme_assets/skills_fig4-dark.png)

---

← Previous: [Task IDs and Names](task-id-map.md) &nbsp;|&nbsp; Next: [Domain Randomization](domain-randomization.md) →

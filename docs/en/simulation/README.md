> [Docs Home](../README.md) · [Online Version ↗](https://ruabench.github.io/docs/simulation.html) · [Chinese](../../zh/simulation/README.md)

# Simulation Tasks

RUABench spans **73 dynamic task configurations** across **5 capability dimensions** and **4 robot embodiments**. Browse by capability below, jump to the full [Task ID Lookup](task-id-map.md), or read the [Embodiments & Splits](embodiments.md), [Domain Randomization](domain-randomization.md), and [Parallel Environments](parallel-environments.md) guides.

<a id="task-catalog"></a>
## Task Catalog

[Target Selection (18)](#ts) · [Precise Execution (15)](#pe) · [Motion Prediction (11)](#mp) · [Reactive Control (21)](#rc) · [Long-Horizon Planning (8)](#lh)

| Badge | Embodiment | Configs |
| :---: | :--- | :---: |
| `1G` | Single-arm gripper (Franka Panda) | 42 |
| `1D` | Single-arm dexterous hand (FR3 + Sharpa) | 8 |
| `2G` | Dual-arm gripper (Dual ARX5) | 18 |
| `2D` | Dual-arm dexterous hands (Dual ARX5 + Sharpa) | 5 |

<a id="ts"></a>
### Target Selection (18 tasks) — [Full Specs](tasks/target-selection.md)

| No. | Task ID | Task Name | Embodiment | Split | Online Video |
| :---: | :--- | :--- | :---: | :--- | :---: |
| 01 | `C-TR-01` | [Pick Parcel](tasks/target-selection.md#pick-parcel) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/pick-parcel.html) |
| 02 | `C-TR-02` | [Sort Parcels](tasks/target-selection.md#sort-parcels) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/sort-parcels.html) |
| 03 | `W-U15` | [Build Largest Number](tasks/target-selection.md#build-largest-number) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/build-largest-number.html) |
| 05 | `W-U12` | [Probe Buttons](tasks/target-selection.md#probe-buttons) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/probe-buttons.html) |
| 14 | `W-U14` | [Reload Order](tasks/target-selection.md#reload-order) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/reload-order.html) |
| 22 | `WORD-ASSEMBLY-01` | [Spell RONDO](tasks/target-selection.md#spell-rondo) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/spell-rondo.html) |
| 26 | `CUP-SEARCH-01` | [Find Ball](tasks/target-selection.md#find-ball) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/find-ball.html) |
| 35 | `C-ORDER-CARTON-LAPTOP` | [Pack Order](tasks/target-selection.md#pack-order) | `1G` | Compositional | [Web ↗](https://ruabench.github.io/docs/pack-order.html) |
| 39 | `DRAWER-DISPATCH-01` | [Dispatch Parcels](tasks/target-selection.md#dispatch-parcels) | `1G` | Compositional | [Web ↗](https://ruabench.github.io/docs/dispatch-parcels.html) |
| 44 | `B-LABEL-UP-03` | [Flip Parcel](tasks/target-selection.md#flip-parcel) | `2G` | Dedicated | [Web ↗](https://ruabench.github.io/docs/flip-parcel.html) |
| 47 | `B-KIT-COMPLETE-01` | [Complete Kit](tasks/target-selection.md#complete-kit) | `2G` | Dedicated | [Web ↗](https://ruabench.github.io/docs/complete-kit.html) |
| 48 | `B-ORDER-KIT-01` | [Assemble Kit](tasks/target-selection.md#assemble-kit) | `2G` | Dedicated | [Web ↗](https://ruabench.github.io/docs/assemble-kit.html) |
| 54 | `W-U15-DUAL` | [Build Largest Number](tasks/target-selection.md#build-largest-number-dual-arm) | `2G` | Cross-Embodiment | [Web ↗](https://ruabench.github.io/docs/build-largest-number-dual-arm.html) |
| 56 | `B-WORD-ASSEMBLY-01` | [Spell RONDO](tasks/target-selection.md#spell-rondo-dual-arm) | `2G` | Cross-Embodiment | [Web ↗](https://ruabench.github.io/docs/spell-rondo-dual-arm.html) |
| 57 | `B-CUP-SEARCH-01` | [Find Ball](tasks/target-selection.md#find-ball-dual-arm) | `2G` | Cross-Embodiment | [Web ↗](https://ruabench.github.io/docs/find-ball-dual-arm.html) |
| 66 | `W-U15-DEX` | [Build Largest Number](tasks/target-selection.md#build-largest-number-dex) | `1D` | Cross-Embodiment | [Web ↗](https://ruabench.github.io/docs/build-largest-number-dex.html) |
| 72 | `WORD-ASSEMBLY-01-DEX` | [Spell RONDO](tasks/target-selection.md#spell-rondo-dex) | `1D` | Cross-Embodiment | [Web ↗](https://ruabench.github.io/docs/spell-rondo-dex.html) |
| 73 | `CUP-SEARCH-01-DEX` | [Find Ball](tasks/target-selection.md#find-ball-dex) | `1D` | Cross-Embodiment | [Web ↗](https://ruabench.github.io/docs/find-ball-dex.html) |

<a id="pe"></a>
### Precise Execution (15 tasks) — [Full Specs](tasks/precise-execution.md)

| No. | Task ID | Task Name | Embodiment | Split | Online Video |
| :---: | :--- | :--- | :---: | :--- | :---: |
| 04 | `W-U17` | [Match Rod and Groove](tasks/precise-execution.md#match-rod-and-groove) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/match-rod-and-groove.html) |
| 09 | `W-U01` | [Slice Banana](tasks/precise-execution.md#slice-banana) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/slice-banana.html) |
| 10 | `W-U02` | [Stack Bowls](tasks/precise-execution.md#stack-bowls) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/stack-bowls.html) |
| 11 | `W-U03` | [Slot Tools](tasks/precise-execution.md#slot-tools) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/slot-tools.html) |
| 17 | `BOOK-EXTRACT-01` | [Pull Yellow Book](tasks/precise-execution.md#pull-yellow-book) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/pull-yellow-book.html) |
| 21 | `LID-PROP-01` | [Fetch Wrench](tasks/precise-execution.md#fetch-wrench) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/fetch-wrench.html) |
| 23 | `WIND-SHIELD-01` | [Block Wind](tasks/precise-execution.md#block-wind) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/block-wind.html) |
| 36 | `C-BOWL-SETS` | [Nest Bowl Sets](tasks/precise-execution.md#nest-bowl-sets) | `1G` | Compositional | [Web ↗](https://ruabench.github.io/docs/nest-bowl-sets.html) |
| 40 | `W-CUP-RESCUE-01` | [Rack Two Mugs](tasks/precise-execution.md#rack-two-mugs) | `1G` | Compositional | [Web ↗](https://ruabench.github.io/docs/rack-two-mugs.html) |
| 50 | `B-LEGO-PYRAMID-CONVEYOR-01` | [Build Pyramid](tasks/precise-execution.md#build-pyramid) | `2G` | Dedicated | [Web ↗](https://ruabench.github.io/docs/build-pyramid.html) |
| 53 | `W-U02-DUAL` | [Stack Bowls](tasks/precise-execution.md#stack-bowls-dual-arm) | `2G` | Cross-Embodiment | [Web ↗](https://ruabench.github.io/docs/stack-bowls-dual-arm.html) |
| 55 | `BOOK-EXTRACT-DUAL-01` | [Pull Yellow Book](tasks/precise-execution.md#pull-yellow-book-dual-arm) | `2G` | Cross-Embodiment | [Web ↗](https://ruabench.github.io/docs/pull-yellow-book-dual-arm.html) |
| 58 | `B-TOMATO-CONVEYOR-01` | [Harvest Tomato](tasks/precise-execution.md#harvest-tomato) | `2G` | Dedicated | [Web ↗](https://ruabench.github.io/docs/harvest-tomato.html) |
| 68 | `W-U02-DEX` | [Stack Bowls](tasks/precise-execution.md#stack-bowls-dex) | `1D` | Cross-Embodiment | [Web ↗](https://ruabench.github.io/docs/stack-bowls-dex.html) |
| 70 | `BOOK-EXTRACT-01-DEX` | [Pull Yellow Book](tasks/precise-execution.md#pull-yellow-book-dex) | `1D` | Cross-Embodiment | [Web ↗](https://ruabench.github.io/docs/pull-yellow-book-dex.html) |

<a id="mp"></a>
### Motion Prediction (11 tasks) — [Full Specs](tasks/motion-prediction.md)

| No. | Task ID | Task Name | Embodiment | Split | Online Video |
| :---: | :--- | :--- | :---: | :--- | :---: |
| 12 | `W-U07` | [Hang Mug](tasks/motion-prediction.md#hang-mug) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/hang-mug.html) |
| 13 | `W-U08` | [Stamp Sheets](tasks/motion-prediction.md#stamp-sheets) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/stamp-sheets.html) |
| 18 | `BASKET-RECOVER-01` | [Catch Balls](tasks/motion-prediction.md#catch-balls) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/catch-balls.html) |
| 24 | `BALL-REFLECT-01` | [Bank Ball](tasks/motion-prediction.md#bank-ball) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/bank-ball.html) |
| 25 | `TRACK-CLEAR-01` | [Clear Track](tasks/motion-prediction.md#clear-track) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/clear-track.html) |
| 34 | `CUP-BOUNCE-01` | [Bank Hidden Ball](tasks/motion-prediction.md#bank-hidden-ball) | `1G` | Compositional | [Web ↗](https://ruabench.github.io/docs/bank-hidden-ball.html) |
| 43 | `B-TOOLBOX-01` | [Fetch Tool from Box](tasks/motion-prediction.md#fetch-tool-from-box) | `2G` | Dedicated | [Web ↗](https://ruabench.github.io/docs/fetch-tool-from-box.html) |
| 49 | `B-ROT-INSERT-01` | [Insert Pins](tasks/motion-prediction.md#insert-pins) | `2G` | Dedicated | [Web ↗](https://ruabench.github.io/docs/insert-pins.html) |
| 59 | `W-U08-DUAL` | [Stamp Sheets](tasks/motion-prediction.md#stamp-sheets-dual-arm) | `2G` | Cross-Embodiment | [Web ↗](https://ruabench.github.io/docs/stamp-sheets-dual-arm.html) |
| 61 | `DX-EGG-01` | [Load Eggs](tasks/motion-prediction.md#load-eggs) | `2D` | Dedicated | [Web ↗](https://ruabench.github.io/docs/load-eggs.html) |
| 69 | `W-U08-DEX` | [Stamp Sheets](tasks/motion-prediction.md#stamp-sheets-dex) | `1D` | Cross-Embodiment | [Web ↗](https://ruabench.github.io/docs/stamp-sheets-dex.html) |

<a id="rc"></a>
### Reactive Control (21 tasks) — [Full Specs](tasks/reactive-control.md)

| No. | Task ID | Task Name | Embodiment | Split | Online Video |
| :---: | :--- | :--- | :---: | :--- | :---: |
| 06 | `F-DEV-01` | [Fill Cup](tasks/reactive-control.md#fill-cup) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/fill-cup.html) |
| 07 | `D-LEAK-02` | [Stop Leak](tasks/reactive-control.md#stop-leak) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/stop-leak.html) |
| 08 | `L-DISTILL-01` | [Collect Distillate](tasks/reactive-control.md#collect-distillate) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/collect-distillate.html) |
| 15 | `L-TITRATE-01` | [Titrate Solution](tasks/reactive-control.md#titrate-solution) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/titrate-solution.html) |
| 16 | `L-EXTRACT-01` | [Separate Layers](tasks/reactive-control.md#separate-layers) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/separate-layers.html) |
| 19 | `COLD-RETRIEVE-01` | [Fetch Iced Drink](tasks/reactive-control.md#fetch-iced-drink) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/fetch-iced-drink.html) |
| 27 | `PANCAKE-FLIP-01` | [Sear Steak](tasks/reactive-control.md#sear-steak) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/sear-steak.html) |
| 28 | `R-FOAM-01` | [Dose Antifoam](tasks/reactive-control.md#dose-antifoam) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/dose-antifoam.html) |
| 29 | `R-PICKLE-01` | [Derust Plate](tasks/reactive-control.md#derust-plate) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/derust-plate.html) |
| 30 | `R-ELECTRORECOVERY-01` | [Plate Copper](tasks/reactive-control.md#plate-copper) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/plate-copper.html) |
| 32 | `L-CARBONATE-01` | [Carbonate Limewater](tasks/reactive-control.md#carbonate-limewater) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/carbonate-limewater.html) |
| 45 | `B-COFFEE-01` | [Brew Coffee](tasks/reactive-control.md#brew-coffee) | `2G` | Dedicated | [Web ↗](https://ruabench.github.io/docs/brew-coffee.html) |
| 51 | `COLD-RETRIEVE-DUAL-01` | [Fetch Iced Drink](tasks/reactive-control.md#fetch-iced-drink-dual-arm) | `2G` | Cross-Embodiment | [Web ↗](https://ruabench.github.io/docs/fetch-iced-drink-dual-arm.html) |
| 52 | `D-LEAK-02-DUAL` | [Stop Leak](tasks/reactive-control.md#stop-leak-dual-arm) | `2G` | Cross-Embodiment | [Web ↗](https://ruabench.github.io/docs/stop-leak-dual-arm.html) |
| 60 | `B-TRAY-BALL-01` | [Tilt Tray](tasks/reactive-control.md#tilt-tray) | `2G` | Dedicated | [Web ↗](https://ruabench.github.io/docs/tilt-tray.html) |
| 62 | `DX-JET-01` | [Catch Jet](tasks/reactive-control.md#catch-jet) | `2D` | Dedicated | [Web ↗](https://ruabench.github.io/docs/catch-jet.html) |
| 63 | `DX-PETRI-01` | [Pour Agar](tasks/reactive-control.md#pour-agar) | `2D` | Dedicated | [Web ↗](https://ruabench.github.io/docs/pour-agar.html) |
| 64 | `DX-TITRATE-01` | [Swirl Flask](tasks/reactive-control.md#swirl-flask) | `2D` | Dedicated | [Web ↗](https://ruabench.github.io/docs/swirl-flask.html) |
| 65 | `DX-TEA-01` | [Pour Tea](tasks/reactive-control.md#pour-tea) | `2D` | Dedicated | [Web ↗](https://ruabench.github.io/docs/pour-tea.html) |
| 67 | `D-LEAK-02-DEX` | [Stop Leak](tasks/reactive-control.md#stop-leak-dex) | `1D` | Cross-Embodiment | [Web ↗](https://ruabench.github.io/docs/stop-leak-dex.html) |
| 71 | `COLD-RETRIEVE-01-DEX` | [Fetch Iced Drink](tasks/reactive-control.md#fetch-iced-drink-dex) | `1D` | Cross-Embodiment | [Web ↗](https://ruabench.github.io/docs/fetch-iced-drink-dex.html) |

<a id="lh"></a>
### Long-Horizon Planning (8 tasks) — [Full Specs](tasks/long-horizon-planning.md)

| No. | Task ID | Task Name | Embodiment | Split | Online Video |
| :---: | :--- | :--- | :---: | :--- | :---: |
| 20 | `CARTON-SHIP-01` | [Pack and Ship Carton](tasks/long-horizon-planning.md#pack-and-ship-carton) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/pack-and-ship-carton.html) |
| 31 | `R-IRON-OXYGEN-01` | [Burn Iron](tasks/long-horizon-planning.md#burn-iron) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/burn-iron.html) |
| 33 | `TRACK-PACK-01` | [Clear and Pack Obstacles](tasks/long-horizon-planning.md#clear-and-pack-obstacles) | `1G` | Compositional | [Web ↗](https://ruabench.github.io/docs/clear-and-pack-obstacles.html) |
| 37 | `C-EXTRACT-TITRATE` | [Separate and Assay Sample](tasks/long-horizon-planning.md#separate-and-assay-sample) | `1G` | Compositional | [Web ↗](https://ruabench.github.io/docs/separate-and-assay-sample.html) |
| 38 | `C-PICKLE-IRON-OXYGEN` | [Process Iron Wire](tasks/long-horizon-planning.md#process-iron-wire) | `1G` | Compositional | [Web ↗](https://ruabench.github.io/docs/process-iron-wire.html) |
| 41 | `C-STEAK-SERVICE` | [Fetch and Serve Steak](tasks/long-horizon-planning.md#fetch-and-serve-steak) | `1G` | Compositional | [Web ↗](https://ruabench.github.io/docs/fetch-and-serve-steak.html) |
| 42 | `C-PROP-TOOL-SORT-01` | [Prop and Sort Tools](tasks/long-horizon-planning.md#prop-and-sort-tools) | `1G` | Compositional | [Web ↗](https://ruabench.github.io/docs/prop-and-sort-tools.html) |
| 46 | `B-MATCH-LAMP-01` | [Light Lamp and Recycle Match](tasks/long-horizon-planning.md#light-lamp-and-recycle-match) | `2G` | Dedicated | [Web ↗](https://ruabench.github.io/docs/light-lamp-and-recycle-match.html) |

---

← Previous: [RUABench Submission](../usage/submission.md) &nbsp;|&nbsp; Next: [Task IDs and Names](task-id-map.md) →

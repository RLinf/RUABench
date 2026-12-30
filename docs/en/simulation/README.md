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
| 01 | `pick_parcel_single` | [Pick Parcel](tasks/target-selection.md#pick-parcel) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/pick-parcel.html) |
| 02 | `sort_parcels_single` | [Sort Parcels](tasks/target-selection.md#sort-parcels) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/sort-parcels.html) |
| 03 | `build_largest_number_single` | [Build Largest Number](tasks/target-selection.md#build-largest-number) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/build-largest-number.html) |
| 05 | `probe_buttons_single` | [Probe Buttons](tasks/target-selection.md#probe-buttons) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/probe-buttons.html) |
| 14 | `reload_order_single` | [Reload Order](tasks/target-selection.md#reload-order) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/reload-order.html) |
| 22 | `spell_rondo_single` | [Spell RONDO](tasks/target-selection.md#spell-rondo) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/spell-rondo.html) |
| 26 | `find_ball_single` | [Find Ball](tasks/target-selection.md#find-ball) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/find-ball.html) |
| 35 | `pack_order_single` | [Pack Order](tasks/target-selection.md#pack-order) | `1G` | Compositional | [Web ↗](https://ruabench.github.io/docs/pack-order.html) |
| 39 | `dispatch_parcels_single` | [Dispatch Parcels](tasks/target-selection.md#dispatch-parcels) | `1G` | Compositional | [Web ↗](https://ruabench.github.io/docs/dispatch-parcels.html) |
| 44 | `flip_parcel_dual` | [Flip Parcel](tasks/target-selection.md#flip-parcel) | `2G` | Dedicated | [Web ↗](https://ruabench.github.io/docs/flip-parcel.html) |
| 47 | `complete_kit_dual` | [Complete Kit](tasks/target-selection.md#complete-kit) | `2G` | Dedicated | [Web ↗](https://ruabench.github.io/docs/complete-kit.html) |
| 48 | `assemble_kit_dual` | [Assemble Kit](tasks/target-selection.md#assemble-kit) | `2G` | Dedicated | [Web ↗](https://ruabench.github.io/docs/assemble-kit.html) |
| 54 | `build_largest_number_dual` | [Build Largest Number](tasks/target-selection.md#build-largest-number-dual-arm) | `2G` | Cross-Embodiment | [Web ↗](https://ruabench.github.io/docs/build-largest-number-dual-arm.html) |
| 56 | `spell_rondo_dual` | [Spell RONDO](tasks/target-selection.md#spell-rondo-dual-arm) | `2G` | Cross-Embodiment | [Web ↗](https://ruabench.github.io/docs/spell-rondo-dual-arm.html) |
| 57 | `find_ball_dual` | [Find Ball](tasks/target-selection.md#find-ball-dual-arm) | `2G` | Cross-Embodiment | [Web ↗](https://ruabench.github.io/docs/find-ball-dual-arm.html) |
| 66 | `build_largest_number_single_dex` | [Build Largest Number](tasks/target-selection.md#build-largest-number-dex) | `1D` | Cross-Embodiment | [Web ↗](https://ruabench.github.io/docs/build-largest-number-dex.html) |
| 72 | `spell_rondo_single_dex` | [Spell RONDO](tasks/target-selection.md#spell-rondo-dex) | `1D` | Cross-Embodiment | [Web ↗](https://ruabench.github.io/docs/spell-rondo-dex.html) |
| 73 | `find_ball_single_dex` | [Find Ball](tasks/target-selection.md#find-ball-dex) | `1D` | Cross-Embodiment | [Web ↗](https://ruabench.github.io/docs/find-ball-dex.html) |

<a id="pe"></a>
### Precise Execution (15 tasks) — [Full Specs](tasks/precise-execution.md)

| No. | Task ID | Task Name | Embodiment | Split | Online Video |
| :---: | :--- | :--- | :---: | :--- | :---: |
| 04 | `match_rod_and_groove_single` | [Match Rod and Groove](tasks/precise-execution.md#match-rod-and-groove) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/match-rod-and-groove.html) |
| 09 | `slice_banana_single` | [Slice Banana](tasks/precise-execution.md#slice-banana) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/slice-banana.html) |
| 10 | `stack_bowls_single` | [Stack Bowls](tasks/precise-execution.md#stack-bowls) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/stack-bowls.html) |
| 11 | `slot_tools_single` | [Slot Tools](tasks/precise-execution.md#slot-tools) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/slot-tools.html) |
| 17 | `pull_yellow_book_single` | [Pull Yellow Book](tasks/precise-execution.md#pull-yellow-book) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/pull-yellow-book.html) |
| 21 | `fetch_wrench_single` | [Fetch Wrench](tasks/precise-execution.md#fetch-wrench) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/fetch-wrench.html) |
| 23 | `block_wind_single` | [Block Wind](tasks/precise-execution.md#block-wind) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/block-wind.html) |
| 36 | `nest_bowl_sets_single` | [Nest Bowl Sets](tasks/precise-execution.md#nest-bowl-sets) | `1G` | Compositional | [Web ↗](https://ruabench.github.io/docs/nest-bowl-sets.html) |
| 40 | `rack_two_mugs_single` | [Rack Two Mugs](tasks/precise-execution.md#rack-two-mugs) | `1G` | Compositional | [Web ↗](https://ruabench.github.io/docs/rack-two-mugs.html) |
| 50 | `build_pyramid_dual` | [Build Pyramid](tasks/precise-execution.md#build-pyramid) | `2G` | Dedicated | [Web ↗](https://ruabench.github.io/docs/build-pyramid.html) |
| 53 | `stack_bowls_dual` | [Stack Bowls](tasks/precise-execution.md#stack-bowls-dual-arm) | `2G` | Cross-Embodiment | [Web ↗](https://ruabench.github.io/docs/stack-bowls-dual-arm.html) |
| 55 | `pull_yellow_book_dual` | [Pull Yellow Book](tasks/precise-execution.md#pull-yellow-book-dual-arm) | `2G` | Cross-Embodiment | [Web ↗](https://ruabench.github.io/docs/pull-yellow-book-dual-arm.html) |
| 58 | `harvest_tomato_dual` | [Harvest Tomato](tasks/precise-execution.md#harvest-tomato) | `2G` | Dedicated | [Web ↗](https://ruabench.github.io/docs/harvest-tomato.html) |
| 68 | `stack_bowls_single_dex` | [Stack Bowls](tasks/precise-execution.md#stack-bowls-dex) | `1D` | Cross-Embodiment | [Web ↗](https://ruabench.github.io/docs/stack-bowls-dex.html) |
| 70 | `pull_yellow_book_single_dex` | [Pull Yellow Book](tasks/precise-execution.md#pull-yellow-book-dex) | `1D` | Cross-Embodiment | [Web ↗](https://ruabench.github.io/docs/pull-yellow-book-dex.html) |

<a id="mp"></a>
### Motion Prediction (11 tasks) — [Full Specs](tasks/motion-prediction.md)

| No. | Task ID | Task Name | Embodiment | Split | Online Video |
| :---: | :--- | :--- | :---: | :--- | :---: |
| 12 | `hang_mug_single` | [Hang Mug](tasks/motion-prediction.md#hang-mug) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/hang-mug.html) |
| 13 | `stamp_sheets_single` | [Stamp Sheets](tasks/motion-prediction.md#stamp-sheets) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/stamp-sheets.html) |
| 18 | `catch_balls_single` | [Catch Balls](tasks/motion-prediction.md#catch-balls) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/catch-balls.html) |
| 24 | `bank_ball_single` | [Bank Ball](tasks/motion-prediction.md#bank-ball) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/bank-ball.html) |
| 25 | `clear_track_single` | [Clear Track](tasks/motion-prediction.md#clear-track) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/clear-track.html) |
| 34 | `bank_hidden_ball_single` | [Bank Hidden Ball](tasks/motion-prediction.md#bank-hidden-ball) | `1G` | Compositional | [Web ↗](https://ruabench.github.io/docs/bank-hidden-ball.html) |
| 43 | `fetch_tool_from_box_dual` | [Fetch Tool from Box](tasks/motion-prediction.md#fetch-tool-from-box) | `2G` | Dedicated | [Web ↗](https://ruabench.github.io/docs/fetch-tool-from-box.html) |
| 49 | `insert_pins_dual` | [Insert Pins](tasks/motion-prediction.md#insert-pins) | `2G` | Dedicated | [Web ↗](https://ruabench.github.io/docs/insert-pins.html) |
| 59 | `stamp_sheets_dual` | [Stamp Sheets](tasks/motion-prediction.md#stamp-sheets-dual-arm) | `2G` | Cross-Embodiment | [Web ↗](https://ruabench.github.io/docs/stamp-sheets-dual-arm.html) |
| 61 | `load_eggs_dual_dex` | [Load Eggs](tasks/motion-prediction.md#load-eggs) | `2D` | Dedicated | [Web ↗](https://ruabench.github.io/docs/load-eggs.html) |
| 69 | `stamp_sheets_single_dex` | [Stamp Sheets](tasks/motion-prediction.md#stamp-sheets-dex) | `1D` | Cross-Embodiment | [Web ↗](https://ruabench.github.io/docs/stamp-sheets-dex.html) |

<a id="rc"></a>
### Reactive Control (21 tasks) — [Full Specs](tasks/reactive-control.md)

| No. | Task ID | Task Name | Embodiment | Split | Online Video |
| :---: | :--- | :--- | :---: | :--- | :---: |
| 06 | `fill_cup_single` | [Fill Cup](tasks/reactive-control.md#fill-cup) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/fill-cup.html) |
| 07 | `stop_leak_single` | [Stop Leak](tasks/reactive-control.md#stop-leak) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/stop-leak.html) |
| 08 | `collect_distillate_single` | [Collect Distillate](tasks/reactive-control.md#collect-distillate) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/collect-distillate.html) |
| 15 | `titrate_solution_single` | [Titrate Solution](tasks/reactive-control.md#titrate-solution) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/titrate-solution.html) |
| 16 | `separate_layers_single` | [Separate Layers](tasks/reactive-control.md#separate-layers) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/separate-layers.html) |
| 19 | `fetch_iced_drink_single` | [Fetch Iced Drink](tasks/reactive-control.md#fetch-iced-drink) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/fetch-iced-drink.html) |
| 27 | `sear_steak_single` | [Sear Steak](tasks/reactive-control.md#sear-steak) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/sear-steak.html) |
| 28 | `dose_antifoam_single` | [Dose Antifoam](tasks/reactive-control.md#dose-antifoam) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/dose-antifoam.html) |
| 29 | `derust_plate_single` | [Derust Plate](tasks/reactive-control.md#derust-plate) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/derust-plate.html) |
| 30 | `plate_copper_single` | [Plate Copper](tasks/reactive-control.md#plate-copper) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/plate-copper.html) |
| 32 | `carbonate_limewater_single` | [Carbonate Limewater](tasks/reactive-control.md#carbonate-limewater) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/carbonate-limewater.html) |
| 45 | `brew_coffee_dual` | [Brew Coffee](tasks/reactive-control.md#brew-coffee) | `2G` | Dedicated | [Web ↗](https://ruabench.github.io/docs/brew-coffee.html) |
| 51 | `fetch_iced_drink_dual` | [Fetch Iced Drink](tasks/reactive-control.md#fetch-iced-drink-dual-arm) | `2G` | Cross-Embodiment | [Web ↗](https://ruabench.github.io/docs/fetch-iced-drink-dual-arm.html) |
| 52 | `stop_leak_dual` | [Stop Leak](tasks/reactive-control.md#stop-leak-dual-arm) | `2G` | Cross-Embodiment | [Web ↗](https://ruabench.github.io/docs/stop-leak-dual-arm.html) |
| 60 | `tilt_tray_dual` | [Tilt Tray](tasks/reactive-control.md#tilt-tray) | `2G` | Dedicated | [Web ↗](https://ruabench.github.io/docs/tilt-tray.html) |
| 62 | `catch_jet_dual_dex` | [Catch Jet](tasks/reactive-control.md#catch-jet) | `2D` | Dedicated | [Web ↗](https://ruabench.github.io/docs/catch-jet.html) |
| 63 | `pour_agar_dual_dex` | [Pour Agar](tasks/reactive-control.md#pour-agar) | `2D` | Dedicated | [Web ↗](https://ruabench.github.io/docs/pour-agar.html) |
| 64 | `swirl_flask_dual_dex` | [Swirl Flask](tasks/reactive-control.md#swirl-flask) | `2D` | Dedicated | [Web ↗](https://ruabench.github.io/docs/swirl-flask.html) |
| 65 | `pour_tea_dual_dex` | [Pour Tea](tasks/reactive-control.md#pour-tea) | `2D` | Dedicated | [Web ↗](https://ruabench.github.io/docs/pour-tea.html) |
| 67 | `stop_leak_single_dex` | [Stop Leak](tasks/reactive-control.md#stop-leak-dex) | `1D` | Cross-Embodiment | [Web ↗](https://ruabench.github.io/docs/stop-leak-dex.html) |
| 71 | `fetch_iced_drink_single_dex` | [Fetch Iced Drink](tasks/reactive-control.md#fetch-iced-drink-dex) | `1D` | Cross-Embodiment | [Web ↗](https://ruabench.github.io/docs/fetch-iced-drink-dex.html) |

<a id="lh"></a>
### Long-Horizon Planning (8 tasks) — [Full Specs](tasks/long-horizon-planning.md)

| No. | Task ID | Task Name | Embodiment | Split | Online Video |
| :---: | :--- | :--- | :---: | :--- | :---: |
| 20 | `pack_and_ship_carton_single` | [Pack and Ship Carton](tasks/long-horizon-planning.md#pack-and-ship-carton) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/pack-and-ship-carton.html) |
| 31 | `burn_iron_single` | [Burn Iron](tasks/long-horizon-planning.md#burn-iron) | `1G` | Atomic | [Web ↗](https://ruabench.github.io/docs/burn-iron.html) |
| 33 | `clear_and_pack_obstacles_single` | [Clear and Pack Obstacles](tasks/long-horizon-planning.md#clear-and-pack-obstacles) | `1G` | Compositional | [Web ↗](https://ruabench.github.io/docs/clear-and-pack-obstacles.html) |
| 37 | `separate_and_assay_sample_single` | [Separate and Assay Sample](tasks/long-horizon-planning.md#separate-and-assay-sample) | `1G` | Compositional | [Web ↗](https://ruabench.github.io/docs/separate-and-assay-sample.html) |
| 38 | `process_iron_wire_single` | [Process Iron Wire](tasks/long-horizon-planning.md#process-iron-wire) | `1G` | Compositional | [Web ↗](https://ruabench.github.io/docs/process-iron-wire.html) |
| 41 | `fetch_and_serve_steak_single` | [Fetch and Serve Steak](tasks/long-horizon-planning.md#fetch-and-serve-steak) | `1G` | Compositional | [Web ↗](https://ruabench.github.io/docs/fetch-and-serve-steak.html) |
| 42 | `prop_and_sort_tools_single` | [Prop and Sort Tools](tasks/long-horizon-planning.md#prop-and-sort-tools) | `1G` | Compositional | [Web ↗](https://ruabench.github.io/docs/prop-and-sort-tools.html) |
| 46 | `light_lamp_and_recycle_match_dual` | [Light Lamp and Recycle Match](tasks/long-horizon-planning.md#light-lamp-and-recycle-match) | `2G` | Dedicated | [Web ↗](https://ruabench.github.io/docs/light-lamp-and-recycle-match.html) |

---

← Previous: [RUABench Submission](../usage/submission.md) &nbsp;|&nbsp; Next: [Task IDs and Names](task-id-map.md) →

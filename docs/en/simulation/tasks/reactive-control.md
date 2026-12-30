> [Docs Home](../../README.md) · [Simulation](../README.md) · [Online Version ↗](https://ruabench.github.io/docs/simulation.html#rc) · [Chinese](../../../zh/simulation/tasks/reactive-control.md)

# Reactive Control Tasks (21)

Complete offline specifications (instructions, physical descriptions, 0–100 milestone scoring conditions, and online wall-clock time budgets) for all **21** `Reactive Control` task configurations.

| No. | Task ID | Task Name | Embodiment | Split |
| :---: | :--- | :--- | :---: | :--- |
| 06 | `fill_cup_single` | [Fill Cup](#fill-cup) | `1G` | Atomic |
| 07 | `stop_leak_single` | [Stop Leak](#stop-leak) | `1G` | Atomic |
| 08 | `collect_distillate_single` | [Collect Distillate](#collect-distillate) | `1G` | Atomic |
| 15 | `titrate_solution_single` | [Titrate Solution](#titrate-solution) | `1G` | Atomic |
| 16 | `separate_layers_single` | [Separate Layers](#separate-layers) | `1G` | Atomic |
| 19 | `fetch_iced_drink_single` | [Fetch Iced Drink](#fetch-iced-drink) | `1G` | Atomic |
| 27 | `sear_steak_single` | [Sear Steak](#sear-steak) | `1G` | Atomic |
| 28 | `dose_antifoam_single` | [Dose Antifoam](#dose-antifoam) | `1G` | Atomic |
| 29 | `derust_plate_single` | [Derust Plate](#derust-plate) | `1G` | Atomic |
| 30 | `plate_copper_single` | [Plate Copper](#plate-copper) | `1G` | Atomic |
| 32 | `carbonate_limewater_single` | [Carbonate Limewater](#carbonate-limewater) | `1G` | Atomic |
| 45 | `brew_coffee_dual` | [Brew Coffee](#brew-coffee) | `2G` | Dedicated |
| 51 | `fetch_iced_drink_dual` | [Fetch Iced Drink](#fetch-iced-drink-dual-arm) | `2G` | Cross-Embodiment |
| 52 | `stop_leak_dual` | [Stop Leak](#stop-leak-dual-arm) | `2G` | Cross-Embodiment |
| 60 | `tilt_tray_dual` | [Tilt Tray](#tilt-tray) | `2G` | Dedicated |
| 62 | `catch_jet_dual_dex` | [Catch Jet](#catch-jet) | `2D` | Dedicated |
| 63 | `pour_agar_dual_dex` | [Pour Agar](#pour-agar) | `2D` | Dedicated |
| 64 | `swirl_flask_dual_dex` | [Swirl Flask](#swirl-flask) | `2D` | Dedicated |
| 65 | `pour_tea_dual_dex` | [Pour Tea](#pour-tea) | `2D` | Dedicated |
| 67 | `stop_leak_single_dex` | [Stop Leak](#stop-leak-dex) | `1D` | Cross-Embodiment |
| 71 | `fetch_iced_drink_single_dex` | [Fetch Iced Drink](#fetch-iced-drink-dex) | `1D` | Cross-Embodiment |

---

<a id="fill-cup"></a>
<a id="fill_cup_single"></a>
## 06. Fill Cup (`fill_cup_single`)

- **Embodiment**: `1G` · **Split**: `Atomic` · **Online Reference & Video**: [fill-cup.html ↗](https://ruabench.github.io/docs/fill-cup.html)
- **Instruction**: Fill the cup about four-fifths full of water, stopping the dispenser early enough to allow for residual flow, then wait for the flow to end and deliver the cup upright to the tray without spilling
- **Description**: The workspace contains an empty cup, a dispenser with start and stop controls, and a fixed delivery tray. The robot’s objective is to leave the cup about four-fifths full of water after stopping the dispenser and allowing residual flow to end, then deliver it upright to the tray without spilling

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **20** | Catch water without spilling |
| **60** | Stop the flow with the target amount in the cup |
| **80** | Set the cup upright in the delivery tray |
| **100** | Keep the filled cup steady without spilling |

**Online Time Budgets**: **Online-Slow (0.125×)**: 720 s · **Online-Medium (0.25×)**: 360 s · **Online-Real-Time (1×)**: 90 s

---

<a id="stop-leak"></a>
<a id="stop_leak_single"></a>
## 07. Stop Leak (`stop_leak_single`)

- **Embodiment**: `1G` · **Split**: `Atomic` · **Online Reference & Video**: [stop-leak.html ↗](https://ruabench.github.io/docs/stop-leak.html)
- **Instruction**: Protect both packages from water damage and shut off the faucet, with the brown carton on the ivory pad and the pale flat parcel on the blue pad
- **Description**: The workspace contains a brown carton, a pale flat parcel, two pads, and a leaking faucet. The carton belongs on the ivory pad and the flat parcel on the blue pad. The robot’s objective is to protect both packages from water damage and finish with both on their assigned pads and the faucet shut off

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **30** | Release the dry brown carton on the ivory pad |
| **60** | Release the dry pale parcel on the blue pad |
| **80** | Turn the leaking faucet lever fully closed |
| **100** | Keep the brown carton dry on the ivory pad and the pale parcel dry on the blue pad with the faucet closed |

**Online Time Budgets**: **Online-Slow (0.125×)**: 880 s · **Online-Medium (0.25×)**: 440 s · **Online-Real-Time (1×)**: 110 s

---

<a id="collect-distillate"></a>
<a id="collect_distillate_single"></a>
## 08. Collect Distillate (`collect_distillate_single`)

- **Embodiment**: `1G` · **Split**: `Atomic` · **Online Reference & Video**: [collect-distillate.html ↗](https://ruabench.github.io/docs/collect-distillate.html)
- **Instruction**: Collect the blue distillate in the fixed container to the marked final level, extinguishing the alcohol lamp with its cap early enough to account for residual flow
- **Description**: The workspace contains a distillation apparatus, an alcohol lamp, a fixed container with a fill mark, and a long-handled lamp cap. The robot’s objective is to collect blue distillate in the fixed container to the marked final level, extinguishing the alcohol lamp with its cap early enough to account for residual flow after heating stops

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **50** | Collect the target volume of distillate |
| **60** | Lift the snuffer |
| **80** | Cover the wick in time to extinguish the flame |
| **90** | Release the snuffer and withdraw |
| **100** | The volume stays on target and the flame stays out |

**Online Time Budgets**: **Online-Slow (0.125×)**: 1,440 s · **Online-Medium (0.25×)**: 720 s · **Online-Real-Time (1×)**: 180 s

---

<a id="titrate-solution"></a>
<a id="titrate_solution_single"></a>
## 15. Titrate Solution (`titrate_solution_single`)

- **Embodiment**: `1G` · **Split**: `Atomic` · **Online Reference & Video**: [titrate-solution.html ↗](https://ruabench.github.io/docs/titrate-solution.html)
- **Instruction**: Add titrant gradually, close the stopcock, and allow the liquid in the beaker beneath the burette to become uniformly green
- **Description**: The workspace contains a burette with a stopcock and a beaker beneath it containing liquid that changes colour as titrant mixes in. The robot’s objective is to add titrant gradually and close the stopcock so the liquid in the beaker beneath the burette becomes uniformly green after mixing, with no further titrant added

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **25** | Center the beaker under the tip without spilling |
| **60** | Reach the target titration dose |
| **80** | Mix the solution evenly |
| **90** | Shut the stopcock and withdraw |
| **100** | Maintain the endpoint with the beaker in place and the flow stopped |

**Online Time Budgets**: **Online-Slow (0.125×)**: 1,920 s · **Online-Medium (0.25×)**: 960 s · **Online-Real-Time (1×)**: 240 s

---

<a id="separate-layers"></a>
<a id="separate_layers_single"></a>
## 16. Separate Layers (`separate_layers_single`)

- **Embodiment**: `1G` · **Split**: `Atomic` · **Online Reference & Video**: [separate-layers.html ↗](https://ruabench.github.io/docs/separate-layers.html)
- **Instruction**: Pour the liquid mixture from the transfer cup into the separating funnel, put that cup on its mat, collect only the purple liquid layer from the separating funnel in the collection beaker beneath it, and close the funnel valve
- **Description**: The workspace contains a transfer cup on its mat holding a liquid mixture, a separating funnel, a fixed collection beaker beneath the funnel, and a mat for the transfer cup. The robot’s objective is to pour the liquid mixture from the transfer cup into the funnel, return that cup to its mat, collect only the purple liquid layer from the separating funnel in the collection beaker beneath it, and close the funnel valve

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **20** | Transfer the mixture into the separating funnel |
| **70** | Recover the lower phase with sufficient yield and purity |
| **90** | Close the valve and release the centered beaker |
| **100** | Keep the collected sample stable with the valve closed |

**Online Time Budgets**: **Online-Slow (0.125×)**: 1,200 s · **Online-Medium (0.25×)**: 600 s · **Online-Real-Time (1×)**: 150 s

---

<a id="fetch-iced-drink"></a>
<a id="fetch_iced_drink_single"></a>
## 19. Fetch Iced Drink (`fetch_iced_drink_single`)

- **Embodiment**: `1G` · **Split**: `Atomic` · **Online Reference & Video**: [fetch-iced-drink.html ↗](https://ruabench.github.io/docs/fetch-iced-drink.html)
- **Instruction**: Retrieve the bottled drink from the fridge, place it on the mat, and close the fridge promptly to keep the remaining food cold
- **Description**: The workspace contains a mini fridge containing one bottled drink and other food, with a mat outside. The robot’s objective is to retrieve the bottled drink from the fridge, place it on the mat, and close the fridge promptly to keep the remaining food cold

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **10** | Open the refrigerator door |
| **35** | Remove the drink bottle completely from the refrigerator |
| **65** | Release the bottle upright on the delivery mat |
| **80** | Close the refrigerator door after retrieving the bottle |
| **90** | Keep all three remaining food items supported and cold inside the refrigerator |
| **100** | Keep the bottle upright on the mat and the refrigerator closed and cold |

**Online Time Budgets**: **Online-Slow (0.125×)**: 1,920 s · **Online-Medium (0.25×)**: 960 s · **Online-Real-Time (1×)**: 240 s

---

<a id="sear-steak"></a>
<a id="sear_steak_single"></a>
## 27. Sear Steak (`sear_steak_single`)

- **Embodiment**: `1G` · **Split**: `Atomic` · **Online Reference & Video**: [sear-steak.html ↗](https://ruabench.github.io/docs/sear-steak.html)
- **Instruction**: Use the spatula to cook one side of the steak, serve it, and return the spatula to its holder
- **Description**: The workspace contains a preheated hotplate, a steak, a serving plate, a spatula, and its holder. The robot’s objective is to use the spatula to cook one side of the steak, serve it, and return the spatula to its holder

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **25** | Sear one side of the steak to the target doneness |
| **50** | Lift the steak with the spatula without direct gripper contact |
| **75** | Place the entire steak on the serving plate |
| **90** | Release the spatula in the tool holder |
| **100** | Keep the cooked steak on the plate and the spatula in the holder |

**Online Time Budgets**: **Online-Slow (0.125×)**: 1,440 s · **Online-Medium (0.25×)**: 720 s · **Online-Real-Time (1×)**: 180 s

---

<a id="dose-antifoam"></a>
<a id="dose_antifoam_single"></a>
## 28. Dose Antifoam (`dose_antifoam_single`)

- **Embodiment**: `1G` · **Split**: `Atomic` · **Online Reference & Video**: [dose-antifoam.html ↗](https://ruabench.github.io/docs/dose-antifoam.html)
- **Instruction**: Add antifoam as needed to keep the displayed dissolved oxygen at or above 30% and below 50%
- **Description**: The workspace contains a culture vessel with visible foam, a dissolved oxygen display, and an antifoam syringe, where foam height reflects the displayed oxygen level. The robot’s objective is to keep the displayed dissolved oxygen at or above 30% and below 50% by dosing antifoam as needed

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **10** | Dispense antifoam with the syringe |
| **90** | Earn credit for time spent in the safe oxygen range |
| **100** | Finish the run without overflow, oxygen depletion or syringe misuse |

**Online Time Budgets**: **Online-Slow (0.125×)**: 1,520 s · **Online-Medium (0.25×)**: 760 s · **Online-Real-Time (1×)**: 190 s

---

<a id="derust-plate"></a>
<a id="derust_plate_single"></a>
## 29. Derust Plate (`derust_plate_single`)

- **Embodiment**: `1G` · **Split**: `Atomic` · **Online Reference & Video**: [derust-plate.html ↗](https://ruabench.github.io/docs/derust-plate.html)
- **Instruction**: Dip the iron plate in the acid bath to remove the rust, then lift it out and place it on the tray
- **Description**: The workspace contains a rusty iron plate, an acid bath for removing rust, and a tray. The robot’s objective is to dip the iron plate in the bath until the rust is removed, then lift it out and place it on the tray

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **15** | Immerse the rusty iron plate in the treatment bath |
| **50** | Remove the rust without damaging the iron plate |
| **65** | Lift the cleaned iron plate out before the treatment deadline |
| **90** | Release the iron plate on the delivery tray |
| **100** | Keep the clean, intact iron plate stable on the tray |

**Online Time Budgets**: **Online-Slow (0.125×)**: 1,440 s · **Online-Medium (0.25×)**: 720 s · **Online-Real-Time (1×)**: 180 s

---

<a id="plate-copper"></a>
<a id="plate_copper_single"></a>
## 30. Plate Copper (`plate_copper_single`)

- **Embodiment**: `1G` · **Split**: `Atomic` · **Online Reference & Video**: [plate-copper.html ↗](https://ruabench.github.io/docs/plate-copper.html)
- **Instruction**: Let enough copper deposit, then open the knife switch and leave it open
- **Description**: The workspace contains an electrolysis cell with a growing copper deposit and a knife switch with an insulated handle. The robot’s objective is to let enough copper deposit without excessive nickel impurities, then open the knife switch and leave it open

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **15** | Open the switch to cut power |
| **45** | Recover enough copper and cut power |
| **70** | Meet the copper purity requirement |
| **90** | Release the switch in the off position |
| **100** | The switch stays off with yield and purity on target |

**Online Time Budgets**: **Online-Slow (0.125×)**: 3,360 s · **Online-Medium (0.25×)**: 1,680 s · **Online-Real-Time (1×)**: 420 s

---

<a id="carbonate-limewater"></a>
<a id="carbonate_limewater_single"></a>
## 32. Carbonate Limewater (`carbonate_limewater_single`)

- **Embodiment**: `1G` · **Split**: `Atomic` · **Online Reference & Video**: [carbonate-limewater.html ↗](https://ruabench.github.io/docs/carbonate-limewater.html)
- **Instruction**: Admit carbon dioxide into the limewater and close the valve so the suspension stays milky
- **Description**: The workspace contains clear limewater, a carbon dioxide supply, and a valve for controlling the gas. The robot’s objective is to admit carbon dioxide into the limewater and close the valve so the suspension stays milky

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **15** | Admit carbon dioxide until precipitate forms |
| **50** | Keep enough precipitate after residual gas reacts |
| **75** | Close the valve and let the reaction settle |
| **90** | Release the valve and withdraw |
| **100** | Precipitate remains stable with gas off and the gripper clear |

**Online Time Budgets**: **Online-Slow (0.125×)**: 720 s · **Online-Medium (0.25×)**: 360 s · **Online-Real-Time (1×)**: 90 s

---

<a id="brew-coffee"></a>
<a id="brew_coffee_dual"></a>
## 45. Brew Coffee (`brew_coffee_dual`)

- **Embodiment**: `2G` · **Split**: `Dedicated` · **Online Reference & Video**: [brew-coffee.html ↗](https://ruabench.github.io/docs/brew-coffee.html)
- **Instruction**: Rinse the seated filter with 30 g of water, lift the filter clear to drain the rinse water into the waste cup and reseat both on the scale, add 20 g of grounds and return the dosing cup, pour water to 100 g, 200 g, and 300 g across three stages with upright pauses and full drawdown, place the used filter in the left tray, and return the kettle to its coaster
- **Description**: The workspace contains a pour-over brewer with a seated paper filter on a digital scale, a gooseneck kettle on a coaster, a dosing cup holding 20 g of coffee grounds on a stand, a waste cup, and a filter tray on the left. The robot’s objective is to rinse the filter with 30 g of water, hold the filter clear while draining the rinse water from the brewer into the waste cup and reseating both on the scale, add the 20 g of coffee grounds and return the dosing cup to its stand, pour water to 100 g, 200 g, and 300 g across three stages while pausing upright between pours and waiting for full drawdown, place the used filter into the filter tray, and leave 300 g of brewed coffee upright on the scale with the kettle returned to its coaster

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **15** | Wet the filter with the rinse dose |
| **35** | Discard the rinse water |
| **50** | Add the measured coffee grounds |
| **55** | Complete the first pour |
| **60** | Complete the second pour |
| **75** | Reach the final water target |
| **90** | Move the used filter to the waste tray |
| **100** | Return the tools and withdraw both arms |

**Online Time Budgets**: **Online-Slow (0.125×)**: 2,400 s · **Online-Medium (0.25×)**: 1,200 s · **Online-Real-Time (1×)**: 300 s

---

<a id="fetch-iced-drink-dual-arm"></a>
<a id="fetch_iced_drink_dual"></a>
## 51. Fetch Iced Drink (`fetch_iced_drink_dual`)

- **Embodiment**: `2G` · **Split**: `Cross-Embodiment` · **Online Reference & Video**: [fetch-iced-drink-dual-arm.html ↗](https://ruabench.github.io/docs/fetch-iced-drink-dual-arm.html)
- **Instruction**: Open the refrigerator door with one arm, retrieve the requested drink and set it on the table with the other arm, and close the door promptly
- **Description**: The workspace contains a closed refrigerator holding chilled drinks and food items beside a delivery zone on the worktable. The robot’s objective is to open the refrigerator door with one arm, retrieve the requested drink and place it on the table with the other arm, and close the door promptly so the remaining items stay cold

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **10** | Open the refrigerator door |
| **35** | Remove the drink bottle completely from the refrigerator |
| **65** | Release the bottle upright on the delivery mat |
| **80** | Close the refrigerator door after retrieving the bottle |
| **90** | Keep all three remaining food items supported and cold inside the refrigerator |
| **100** | Keep the bottle upright on the mat and the refrigerator closed and cold |

**Online Time Budgets**: **Online-Slow (0.125×)**: 1,920 s · **Online-Medium (0.25×)**: 960 s · **Online-Real-Time (1×)**: 240 s

---

<a id="stop-leak-dual-arm"></a>
<a id="stop_leak_dual"></a>
## 52. Stop Leak (`stop_leak_dual`)

- **Embodiment**: `2G` · **Split**: `Cross-Embodiment` · **Online Reference & Video**: [stop-leak-dual-arm.html ↗](https://ruabench.github.io/docs/stop-leak-dual-arm.html)
- **Instruction**: Rescue both target parcels dry to the safe zone and close the leaking faucet valve using both arms
- **Description**: The workspace contains a leaking faucet spreading water on the worktable, two target parcels at risk of getting wet, and a dry delivery zone. The robot’s objective is to rescue both target parcels dry to the safe zone and close the faucet valve using both arms

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **30** | Release the first dry parcel on the assigned pad |
| **60** | Keep both dry parcels released and stable on the assigned pads |
| **90** | Close the leaking faucet valve after delivering both dry parcels |
| **100** | Keep both parcels dry and stable on the assigned pads with the valve fully closed |

**Online Time Budgets**: **Online-Slow (0.125×)**: 880 s · **Online-Medium (0.25×)**: 440 s · **Online-Real-Time (1×)**: 110 s

---

<a id="tilt-tray"></a>
<a id="tilt_tray_dual"></a>
## 60. Tilt Tray (`tilt_tray_dual`)

- **Embodiment**: `2G` · **Split**: `Dedicated` · **Online Reference & Video**: [tilt-tray.html ↗](https://ruabench.github.io/docs/tilt-tray.html)
- **Instruction**: Lift the moving tray with both arms without touching either ball, tilt it to seat both balls in their marked targets, and return it to the conveyor
- **Description**: The workspace contains a moving conveyor carrying a tray with two loose balls and two marked target rings inside the tray. The robot’s objective is to lift the tray with both arms without touching either ball, tilt the tray until both balls rest inside their marked targets, and return the tray to the conveyor to travel downstream

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **10** | Wait for the tray to enter the pickup area |
| **30** | Lift the tray by both handles |
| **65** | Roll the amber and blue balls into the opposite color-matched recesses |
| **85** | Return the loaded tray to the moving belt and release both handles |
| **90** | Keep the loaded tray moving downstream without robot support |
| **100** | Move the tray past dispatch with both balls seated in the matching recesses |

**Online Time Budgets**: **Online-Slow (0.125×)**: 640 s · **Online-Medium (0.25×)**: 320 s · **Online-Real-Time (1×)**: 80 s

---

<a id="catch-jet"></a>
<a id="catch_jet_dual_dex"></a>
## 62. Catch Jet (`catch_jet_dual_dex`)

- **Embodiment**: `2D` · **Split**: `Dedicated` · **Online Reference & Video**: [catch-jet.html ↗](https://ruabench.github.io/docs/catch-jet.html)
- **Instruction**: Open the plug with the left hand and track the jet with the right-hand beaker until it holds 200 mL, then replug the tank and return the beaker
- **Description**: The workspace contains a plugged water tank with a side nozzle, a movable beaker, and a return pad on the work surface. The robot’s objective is to unplug the nozzle, hold and track the beaker beneath the shifting water jet until the target volume is caught without spilling, replug the tank, and return the upright beaker to the return pad

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **15** | Remove the outlet plug with the left hand |
| **50** | Collect the required water volume in the right-hand beaker |
| **70** | Follow the inward movement of the water stream with the beaker |
| **90** | Replace the plug and return the beaker upright |
| **100** | Seal the outlet and keep the collected volume within target without excess spillage |

**Online Time Budgets**: **Online-Slow (0.125×)**: 520 s · **Online-Medium (0.25×)**: 260 s · **Online-Real-Time (1×)**: 65 s

---

<a id="pour-agar"></a>
<a id="pour_agar_dual_dex"></a>
## 63. Pour Agar (`pour_agar_dual_dex`)

- **Embodiment**: `2D` · **Split**: `Dedicated` · **Online Reference & Video**: [pour-agar.html ↗](https://ruabench.github.io/docs/pour-agar.html)
- **Instruction**: Crack each lid at one corner with your left hand and use your right hand to pour 18 to 28 mL of agar into each dish before it gels, close each lid flush, and return the flask upright to its coaster
- **Description**: The workspace contains three covered Petri dishes and a warm flask of liquid agar resting on a yellow coaster on the laboratory bench. The robot’s objective is to slit-open each dish lid in turn, pour the target volume of agar into all three dishes before it gels without spilling, reclose every lid, and return the flask upright onto the yellow coaster with both hands clear

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **18** | Fill the first dish through a small lid opening before the agar sets |
| **36** | Fill the second dish through a small lid opening before the agar sets |
| **54** | Fill the third dish through a small lid opening before the agar sets |
| **63** | Close the first dish promptly |
| **72** | Close the second dish promptly |
| **81** | Close the third dish promptly |
| **90** | Return the flask upright to the yellow pad |
| **100** | All three dishes are filled and sealed in time with the flask parked |

**Online Time Budgets**: **Online-Slow (0.125×)**: 400 s · **Online-Medium (0.25×)**: 200 s · **Online-Real-Time (1×)**: 50 s

---

<a id="swirl-flask"></a>
<a id="swirl_flask_dual_dex"></a>
## 64. Swirl Flask (`swirl_flask_dual_dex`)

- **Embodiment**: `2D` · **Split**: `Dedicated` · **Online Reference & Video**: [swirl-flask.html ↗](https://ruabench.github.io/docs/swirl-flask.html)
- **Instruction**: Hold and swirl the upright beaker under the burette tip with one hand while operating the stopcock with the other until the solution turns green and the valve is closed
- **Description**: The workspace contains a clamped burette with a stopcock above a movable beaker of acidic sample whose indicator turns green as titrant mixes in. The robot’s objective is to operate the stopcock with one hand while holding and gently swirling the upright beaker under the burette tip with the other hand, finishing with the mixed solution green, the stopcock closed, and the beaker still held under the tip

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **10** | Hold the beaker upright beneath the tip |
| **20** | Open the stopcock with the other hand |
| **50** | Reach the target dose in the beaker |
| **70** | Swirl until the solution turns uniformly green |
| **90** | Close the stopcock and hold the beaker beneath the tip |
| **100** | Hold the green endpoint with the beaker upright and flow stopped |

**Online Time Budgets**: **Online-Slow (0.125×)**: 1,440 s · **Online-Medium (0.25×)**: 720 s · **Online-Real-Time (1×)**: 180 s

---

<a id="pour-tea"></a>
<a id="pour_tea_dual_dex"></a>
## 65. Pour Tea (`pour_tea_dual_dex`)

- **Embodiment**: `2D` · **Split**: `Dedicated` · **Online Reference & Video**: [pour-tea.html ↗](https://ruabench.github.io/docs/pour-tea.html)
- **Instruction**: Hold the teapot handle with your right hand and press the loose lid with your left while pouring tea evenly into the three cups
- **Description**: The workspace contains a teapot filled with tea, a loose lid resting on the teapot, a pot rest, and three empty teacups arranged on a serving tray. The robot’s objective is to steady the loose lid with one hand while lifting and tilting the teapot with the other to pour tea evenly across all three cups over repeated passes without spilling

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **35** | Hold the handle with the right hand and secure the lid with the left |
| **70** | Fill all three cups evenly |
| **90** | Keep the lid in place and limit spills between pours |
| **100** | Leave equal portions with the lid secure and the remaining volume on target |

**Online Time Budgets**: **Online-Slow (0.125×)**: 520 s · **Online-Medium (0.25×)**: 260 s · **Online-Real-Time (1×)**: 65 s

---

<a id="stop-leak-dex"></a>
<a id="stop_leak_single_dex"></a>
## 67. Stop Leak (`stop_leak_single_dex`)

- **Embodiment**: `1D` · **Split**: `Cross-Embodiment` · **Online Reference & Video**: [stop-leak-dex.html ↗](https://ruabench.github.io/docs/stop-leak-dex.html)
- **Instruction**: Protect both packages from water damage and shut off the faucet, with the brown carton on the ivory pad and the pale flat parcel on the blue pad
- **Description**: The workspace contains a brown carton, a pale flat parcel, two pads, and a leaking faucet. The carton belongs on the ivory pad and the flat parcel on the blue pad. The robot’s objective is to protect both packages from water damage and finish with both on their assigned pads and the faucet shut off

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **30** | Release the dry brown carton on the ivory pad |
| **60** | Release the dry pale parcel on the blue pad |
| **80** | Turn the leaking faucet lever fully closed |
| **100** | Keep the brown carton dry on the ivory pad and the pale parcel dry on the blue pad with the faucet closed |

**Online Time Budgets**: **Online-Slow (0.125×)**: 880 s · **Online-Medium (0.25×)**: 440 s · **Online-Real-Time (1×)**: 110 s

---

<a id="fetch-iced-drink-dex"></a>
<a id="fetch_iced_drink_single_dex"></a>
## 71. Fetch Iced Drink (`fetch_iced_drink_single_dex`)

- **Embodiment**: `1D` · **Split**: `Cross-Embodiment` · **Online Reference & Video**: [fetch-iced-drink-dex.html ↗](https://ruabench.github.io/docs/fetch-iced-drink-dex.html)
- **Instruction**: Retrieve the bottled drink from the fridge, place it on the mat, and close the fridge promptly to keep the remaining food cold
- **Description**: The workspace contains a mini fridge containing one bottled drink and other food, with a mat outside. The robot’s objective is to retrieve the bottled drink from the fridge, place it on the mat, and close the fridge promptly to keep the remaining food cold

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **10** | Open the refrigerator door |
| **35** | Remove the drink bottle completely from the refrigerator |
| **65** | Release the bottle upright on the delivery mat |
| **80** | Close the refrigerator door after retrieving the bottle |
| **90** | Keep all three remaining food items supported and cold inside the refrigerator |
| **100** | Keep the bottle upright on the mat and the refrigerator closed and cold |

**Online Time Budgets**: **Online-Slow (0.125×)**: 1,920 s · **Online-Medium (0.25×)**: 960 s · **Online-Real-Time (1×)**: 240 s

---

← Previous: [Motion Prediction](motion-prediction.md) &nbsp;|&nbsp; Next: [Long-Horizon Planning](long-horizon-planning.md) →

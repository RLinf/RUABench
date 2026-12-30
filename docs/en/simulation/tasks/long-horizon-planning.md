> [Docs Home](../../README.md) · [Simulation](../README.md) · [Online Version ↗](https://ruabench.github.io/docs/simulation.html#lh) · [Chinese](../../../zh/simulation/tasks/long-horizon-planning.md)

# Long-Horizon Planning Tasks (8)

Complete offline specifications (instructions, physical descriptions, 0–100 milestone scoring conditions, and online wall-clock time budgets) for all **8** `Long-Horizon Planning` task configurations.

| No. | Task ID | Task Name | Embodiment | Split |
| :---: | :--- | :--- | :---: | :--- |
| 20 | `pack_and_ship_carton_single` | [Pack and Ship Carton](#pack-and-ship-carton) | `1G` | Atomic |
| 31 | `burn_iron_single` | [Burn Iron](#burn-iron) | `1G` | Atomic |
| 33 | `clear_and_pack_obstacles_single` | [Clear and Pack Obstacles](#clear-and-pack-obstacles) | `1G` | Compositional |
| 37 | `separate_and_assay_sample_single` | [Separate and Assay Sample](#separate-and-assay-sample) | `1G` | Compositional |
| 38 | `process_iron_wire_single` | [Process Iron Wire](#process-iron-wire) | `1G` | Compositional |
| 41 | `fetch_and_serve_steak_single` | [Fetch and Serve Steak](#fetch-and-serve-steak) | `1G` | Compositional |
| 42 | `prop_and_sort_tools_single` | [Prop and Sort Tools](#prop-and-sort-tools) | `1G` | Compositional |
| 46 | `light_lamp_and_recycle_match_dual` | [Light Lamp and Recycle Match](#light-lamp-and-recycle-match) | `2G` | Dedicated |

---

<a id="pack-and-ship-carton"></a>
<a id="pack_and_ship_carton_single"></a>
## 20. Pack and Ship Carton (`pack_and_ship_carton_single`)

- **Embodiment**: `1G` · **Split**: `Atomic` · **Online Reference & Video**: [pack-and-ship-carton.html ↗](https://ruabench.github.io/docs/pack-and-ship-carton.html)
- **Instruction**: Pack all four items into the carton, close all four flaps, and set it on the moving shipping tray
- **Description**: The workspace contains four designated items, a carton with four folding flaps, and a moving shipping tray. The robot’s objective is to pack all four items into the carton, close all four flaps, and set it on the moving shipping tray

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **10** | Pack and release the first item |
| **20** | Pack and release the second item |
| **30** | Pack and release the third item |
| **40** | Pack and release the fourth item |
| **60** | Close all four flaps over the contents |
| **90** | Place the sealed carton on the tray before dispatch |
| **100** | The carton remains stable and no item falls out |

**Online Time Budgets**: **Online-Slow (0.125×)**: 2,400 s · **Online-Medium (0.25×)**: 1,200 s · **Online-Real-Time (1×)**: 300 s

---

<a id="burn-iron"></a>
<a id="burn_iron_single"></a>
## 31. Burn Iron (`burn_iron_single`)

- **Embodiment**: `1G` · **Split**: `Atomic` · **Online Reference & Video**: [burn-iron.html ↗](https://ruabench.github.io/docs/burn-iron.html)
- **Instruction**: Retrieve the coil, heat it with the lamp, then open the oxygen jar and place it inside to react
- **Description**: The workspace contains an iron-wire assembly in a drawer, an alcohol lamp, and a covered oxygen jar. The robot’s objective is to retrieve the coil, heat it with the lamp, then promptly open the oxygen jar and place the coil inside to react

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **15** | Open the drawer and grasp the wire holder |
| **35** | Heat the wire in the flame |
| **50** | Rest the holder on the mesh without prying the lid with the wire |
| **70** | Move the hot wire into the jar away from the flame |
| **90** | Reach the required iron conversion |
| **100** | Sustain combustion and meet conversion requirements without forcing the lid |

**Online Time Budgets**: **Online-Slow (0.125×)**: 2,400 s · **Online-Medium (0.25×)**: 1,200 s · **Online-Real-Time (1×)**: 300 s

---

<a id="clear-and-pack-obstacles"></a>
<a id="clear_and_pack_obstacles_single"></a>
## 33. Clear and Pack Obstacles (`clear_and_pack_obstacles_single`)

- **Embodiment**: `1G` · **Split**: `Compositional` · **Online Reference & Video**: [clear-and-pack-obstacles.html ↗](https://ruabench.github.io/docs/clear-and-pack-obstacles.html)
- **Components**: [Clear Track](motion-prediction.md#clear-track) + [Pack and Ship Carton](#pack-and-ship-carton)
- **Instruction**: Clear the tall obstacles from the track into the carton, close its flaps, and release it securely on the moving tray before the tray crosses the shipping line while letting the train complete a collision-free lap
- **Description**: The workspace contains a moving train, a circular track with tall and low obstacles, a carton, and a moving tray. The robot’s objective is to clear the tall obstacles from the track and pack those same objects into the carton, close its flaps, and release the carton securely on the tray before the tray crosses the shipping line. Let the train complete a collision-free lap on its own; clearing, packing, and the lap may overlap. Low obstacles may remain on the track, be packed into the carton, or be safely released on the table, provided they do not interfere with the train. Keep the cargo inside and the carton closed and securely supported until both delivery and the train’s lap are complete

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **40** | Clear the tall obstacles into the carton |
| **50** | Keep low objects safe |
| **70** | Let the train complete a collision-free lap unaided |
| **80** | Close all flaps with the cargo inside |
| **90** | Load the sealed carton before dispatch |
| **100** | Complete the lap and dispatch the stable carton |

**Online Time Budgets**: **Online-Slow (0.125×)**: 2,400 s · **Online-Medium (0.25×)**: 1,200 s · **Online-Real-Time (1×)**: 300 s

---

<a id="separate-and-assay-sample"></a>
<a id="separate_and_assay_sample_single"></a>
## 37. Separate and Assay Sample (`separate_and_assay_sample_single`)

- **Embodiment**: `1G` · **Split**: `Compositional` · **Online Reference & Video**: [separate-and-assay-sample.html ↗](https://ruabench.github.io/docs/separate-and-assay-sample.html)
- **Components**: [Separate Layers](reactive-control.md#separate-layers) + [Titrate Solution](reactive-control.md#titrate-solution)
- **Instruction**: Pour the two-phase sample from the source beaker into the separatory funnel and wait for separation, collect only the lower aqueous layer in the receiving beaker and close the funnel valve before the upper layer enters, carry that same receiving beaker upright to the mat beneath the burette, titrate the collected liquid with mixing pauses until the cyan endpoint, and finish with both valves closed and the beaker and valves released
- **Description**: The workspace contains a source beaker holding a two-phase liquid sample, a separatory funnel with a valve, a receiving beaker beneath the funnel, and a burette with a valve above a titration mat. The robot’s objective is to pour the sample into the separatory funnel and wait for separation, collect only the lower aqueous layer in the receiving beaker before closing the funnel valve, move that same receiving beaker upright onto the titration mat beneath the burette, titrate the collected liquid with mixing pauses to the cyan endpoint, and finish with the beaker upright on the mat, both valves closed, and the beaker and valves released

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **15** | Transfer the mixture into the separating funnel |
| **40** | Recover the aqueous phase with the required yield and purity |
| **60** | Center and release the collection beaker under the burette tip |
| **90** | Titrate the recovered sample to the endpoint |
| **100** | Close both valves and withdraw the gripper while the sample remains at the endpoint |

**Online Time Budgets**: **Online-Slow (0.125×)**: 2,400 s · **Online-Medium (0.25×)**: 1,200 s · **Online-Real-Time (1×)**: 300 s

---

<a id="process-iron-wire"></a>
<a id="process_iron_wire_single"></a>
## 38. Process Iron Wire (`process_iron_wire_single`)

- **Embodiment**: `1G` · **Split**: `Compositional` · **Online Reference & Video**: [process-iron-wire.html ↗](https://ruabench.github.io/docs/process-iron-wire.html)
- **Components**: [Derust Plate](reactive-control.md#derust-plate) + [Burn Iron](#burn-iron)
- **Instruction**: Grab the coil, strip its rust in the bath, heat it directly, then transfer it into the oxygen jar to react
- **Description**: The workspace contains a drawer holding a rusty iron coil, an acid bath, an alcohol lamp, and an oxygen jar. The robot’s objective is to retrieve the coil, remove its rust in the bath, heat it directly, and transfer it into the oxygen jar to react

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **10** | Retrieve the rusty wire holder from the drawer |
| **35** | Remove rust from the same wire without damage |
| **55** | Heat the dry wire in the flame |
| **65** | Remove the jar lid |
| **75** | Transfer the heated wire from the flame into the jar |
| **90** | Sustain combustion inside the jar |
| **100** | Complete all stages with the same wire |

**Online Time Budgets**: **Online-Slow (0.125×)**: 2,880 s · **Online-Medium (0.25×)**: 1,440 s · **Online-Real-Time (1×)**: 360 s

---

<a id="fetch-and-serve-steak"></a>
<a id="fetch_and_serve_steak_single"></a>
## 41. Fetch and Serve Steak (`fetch_and_serve_steak_single`)

- **Embodiment**: `1G` · **Split**: `Compositional` · **Online Reference & Video**: [fetch-and-serve-steak.html ↗](https://ruabench.github.io/docs/fetch-and-serve-steak.html)
- **Components**: [Fetch Iced Drink](reactive-control.md#fetch-iced-drink) + [Sear Steak](reactive-control.md#sear-steak)
- **Instruction**: Take out the prep tray, close the cabinet promptly to keep the remaining food cold, slide the steak into the skillet, sear one side, and serve it on the serving plate with the spatula
- **Description**: The workspace contains a glass-front cold cabinet holding a steak on a prep tray alongside other food, an empty skillet, a spatula, and a serving plate. The robot’s objective is to take out the tray, close the cabinet promptly to keep the remaining food cold, slide the steak into the skillet, sear one side, and serve it on the plate with the spatula

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **15** | Remove the steak tray from the refrigerator |
| **25** | Close the refrigerator door while keeping the remaining food cold |
| **45** | Slide the steak into the pan without direct gripper contact |
| **65** | Sear one side of the steak to the target doneness |
| **90** | Plate the steak with the spatula and withdraw the gripper |
| **100** | Keep the steak on the plate and the refrigerator closed and cold |

**Online Time Budgets**: **Online-Slow (0.125×)**: 960 s · **Online-Medium (0.25×)**: 480 s · **Online-Real-Time (1×)**: 120 s

---

<a id="prop-and-sort-tools"></a>
<a id="prop_and_sort_tools_single"></a>
## 42. Prop and Sort Tools (`prop_and_sort_tools_single`)

- **Embodiment**: `1G` · **Split**: `Compositional` · **Online Reference & Video**: [prop-and-sort-tools.html ↗](https://ruabench.github.io/docs/prop-and-sort-tools.html)
- **Components**: [Fetch Wrench](precise-execution.md#fetch-wrench) + [Slot Tools](precise-execution.md#slot-tools)
- **Instruction**: Open the toolbox, prop its lid with a suitable object, move the obstacle aside, uncover the conveyor slots, and insert a matching item into each of the three slots
- **Description**: The workspace contains a toolbox holding two L-shaped blocks, one elongated block, and an obstacle, rods of different lengths, and lidded boxes moving along a conveyor, some with slots inside. The robot’s objective is to open the toolbox, find a suitable object to prop its lid open, move the obstacle aside, uncover the slots, and insert matching items into all three slots

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **10** | Open the toolbox lid |
| **20** | Support the lid with the long prop |
| **30** | Release the banana on the table outside the toolbox |
| **50** | Seat the asymmetric L-shaped part in the matching recess |
| **70** | Seat the equal-arm L-shaped part in the matching recess |
| **90** | Fit the rod into the channel of matching length |
| **100** | Keep both L-shaped parts and the rod seated with the lid supported |

**Online Time Budgets**: **Online-Slow (0.125×)**: 4,800 s · **Online-Medium (0.25×)**: 2,400 s · **Online-Real-Time (1×)**: 600 s

---

<a id="light-lamp-and-recycle-match"></a>
<a id="light_lamp_and_recycle_match_dual"></a>
## 46. Light Lamp and Recycle Match (`light_lamp_and_recycle_match_dual`)

- **Embodiment**: `2G` · **Split**: `Dedicated` · **Online Reference & Video**: [light-lamp-and-recycle-match.html ↗](https://ruabench.github.io/docs/light-lamp-and-recycle-match.html)
- **Instruction**: Open the drawer, strike a match on the matchbox to light the spirit lamp, discard the used match, return the matchbox, and close the drawer
- **Description**: The workspace contains a spirit lamp, a waste collection cup, and a closed drawer holding a matchbox and a match. The robot’s objective is to retrieve the match and matchbox, strike the match to light the spirit lamp, discard the used match, return the matchbox to the drawer, and close the drawer

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **10** | Open the lower drawer |
| **15** | Remove a match |
| **20** | Remove the matchbox |
| **40** | Strike the match on the striker |
| **65** | Light the lamp before the match burns out |
| **80** | Release the spent match in the disposal area |
| **85** | Return the matchbox to the drawer |
| **90** | Close the drawer after returning the box |
| **100** | Keep the lamp lit with the match discarded and drawer closed |

**Online Time Budgets**: **Online-Slow (0.125×)**: 1,920 s · **Online-Medium (0.25×)**: 960 s · **Online-Real-Time (1×)**: 240 s

---

← Previous: [Reactive Control](reactive-control.md) &nbsp;|&nbsp; Next: [Common Issues](../../troubleshooting/README.md) →

> [Docs Home](../../README.md) · [Simulation](../README.md) · [Online Version ↗](https://ruabench.github.io/docs/simulation.html#ts) · [Chinese](../../../zh/simulation/tasks/target-selection.md)

# Target Selection Tasks (18)

Complete offline specifications (instructions, physical descriptions, 0–100 milestone scoring conditions, and online wall-clock time budgets) for all **18** `Target Selection` task configurations.

| No. | Task ID | Task Name | Embodiment | Split |
| :---: | :--- | :--- | :---: | :--- |
| 01 | `pick_parcel_single` | [Pick Parcel](#pick-parcel) | `1G` | Atomic |
| 02 | `sort_parcels_single` | [Sort Parcels](#sort-parcels) | `1G` | Atomic |
| 03 | `build_largest_number_single` | [Build Largest Number](#build-largest-number) | `1G` | Atomic |
| 05 | `probe_buttons_single` | [Probe Buttons](#probe-buttons) | `1G` | Atomic |
| 14 | `reload_order_single` | [Reload Order](#reload-order) | `1G` | Atomic |
| 22 | `spell_rondo_single` | [Spell RONDO](#spell-rondo) | `1G` | Atomic |
| 26 | `find_ball_single` | [Find Ball](#find-ball) | `1G` | Atomic |
| 35 | `pack_order_single` | [Pack Order](#pack-order) | `1G` | Compositional |
| 39 | `dispatch_parcels_single` | [Dispatch Parcels](#dispatch-parcels) | `1G` | Compositional |
| 44 | `flip_parcel_dual` | [Flip Parcel](#flip-parcel) | `2G` | Dedicated |
| 47 | `complete_kit_dual` | [Complete Kit](#complete-kit) | `2G` | Dedicated |
| 48 | `assemble_kit_dual` | [Assemble Kit](#assemble-kit) | `2G` | Dedicated |
| 54 | `build_largest_number_dual` | [Build Largest Number](#build-largest-number-dual-arm) | `2G` | Cross-Embodiment |
| 56 | `spell_rondo_dual` | [Spell RONDO](#spell-rondo-dual-arm) | `2G` | Cross-Embodiment |
| 57 | `find_ball_dual` | [Find Ball](#find-ball-dual-arm) | `2G` | Cross-Embodiment |
| 66 | `build_largest_number_single_dex` | [Build Largest Number](#build-largest-number-dex) | `1D` | Cross-Embodiment |
| 72 | `spell_rondo_single_dex` | [Spell RONDO](#spell-rondo-dex) | `1D` | Cross-Embodiment |
| 73 | `find_ball_single_dex` | [Find Ball](#find-ball-dex) | `1D` | Cross-Embodiment |

---

<a id="pick-parcel"></a>
<a id="pick_parcel_single"></a>
## 01. Pick Parcel (`pick_parcel_single`)

- **Embodiment**: `1G` · **Split**: `Atomic` · **Online Reference & Video**: [pick-parcel.html ↗](https://ruabench.github.io/docs/pick-parcel.html)
- **Instruction**: Pick out parcel {target_number}, place it in the basket, and return other inspected parcels to the conveyor
- **Description**: The workspace contains numbered parcels on a conveyor and a basket. The robot’s objective is to pick out parcel {target_number}, place it in the basket, and return other inspected parcels to the belt

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **35** | Lift the numbered target parcel off the conveyor |
| **60** | Place the entire target parcel inside the basket |
| **75** | Release the target parcel and let the parcel settle on the basket floor |
| **90** | Keep all non-target parcels on the conveyor |
| **100** | Keep the target parcel stable in the basket and the remaining parcels stable on the conveyor |

**Online Time Budgets**: **Online-Slow (0.125×)**: 1,280 s · **Online-Medium (0.25×)**: 640 s · **Online-Real-Time (1×)**: 160 s

---

<a id="sort-parcels"></a>
<a id="sort_parcels_single"></a>
## 02. Sort Parcels (`sort_parcels_single`)

- **Embodiment**: `1G` · **Split**: `Atomic` · **Online Reference & Video**: [sort-parcels.html ↗](https://ruabench.github.io/docs/sort-parcels.html)
- **Instruction**: Sort the parcels by shape, putting rectangular parcels in the right basket and cylindrical parcels in the left
- **Description**: The workspace contains a conveyor carrying rectangular and cylindrical parcels and two baskets. The robot’s objective is to sort the parcels by shape, putting rectangular parcels in the right basket and cylindrical parcels in the left

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **5** | Lift the first carton clear of the box |
| **9** | Lift the second carton clear |
| **14** | Lift the first tube clear |
| **18** | Lift the second tube clear |
| **36** | Release the first carton in the right basket |
| **54** | Release the first tube in the left basket |
| **72** | Release the second carton in the right basket |
| **90** | Release the second tube in the left basket |
| **100** | All four parcels rest in the correct baskets |

**Online Time Budgets**: **Online-Slow (0.125×)**: 1,280 s · **Online-Medium (0.25×)**: 640 s · **Online-Real-Time (1×)**: 160 s

---

<a id="build-largest-number"></a>
<a id="build_largest_number_single"></a>
## 03. Build Largest Number (`build_largest_number_single`)

- **Embodiment**: `1G` · **Split**: `Atomic` · **Online Reference & Video**: [build-largest-number.html ↗](https://ruabench.github.io/docs/build-largest-number.html)
- **Instruction**: Reveal all four number tiles, choose three, and place one in each tray to form the largest three-digit number from left to right
- **Description**: The workspace contains four face-down number tiles and three trays arranged in a row. The robot’s objective is to reveal all four tiles, select three, and place one in each tray to form the largest three-digit number from left to right

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **20** | Reveal the digits on all four tiles, earning credit per tile |
| **35** | Place the three highest digits in separate tray slots |
| **80** | Arrange the three digits in descending order from left to right |
| **100** | Release the tiles and keep the largest three-digit number readable and stable |

**Online Time Budgets**: **Online-Slow (0.125×)**: 1,920 s · **Online-Medium (0.25×)**: 960 s · **Online-Real-Time (1×)**: 240 s

---

<a id="probe-buttons"></a>
<a id="probe_buttons_single"></a>
## 05. Probe Buttons (`probe_buttons_single`)

- **Embodiment**: `1G` · **Split**: `Atomic` · **Online Reference & Video**: [probe-buttons.html ↗](https://ruabench.github.io/docs/probe-buttons.html)
- **Instruction**: Use the buttons to guide the ball into the yellow bin
- **Description**: The workspace contains buttons that control a ball diverter, a track, and a yellow bin. The robot’s objective is to use the buttons to guide the ball along the track into the yellow bin

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **20** | Trigger a button |
| **50** | Direct the diverter toward the yellow bin |
| **100** | The ball settles in the yellow bin after the gate opens |

**Online Time Budgets**: **Online-Slow (0.125×)**: 880 s · **Online-Medium (0.25×)**: 440 s · **Online-Real-Time (1×)**: 110 s

---

<a id="reload-order"></a>
<a id="reload_order_single"></a>
## 14. Reload Order (`reload_order_single`)

- **Embodiment**: `1G` · **Split**: `Atomic` · **Online Reference & Video**: [reload-order.html ↗](https://ruabench.github.io/docs/reload-order.html)
- **Instruction**: Keep the trays matched to the order on the screen and return cancelled items to their original boxes
- **Description**: The workspace contains boxes, moving trays, and a screen that displays and updates an order. The robot’s objective is to keep the trays matched to the order on the screen and return cancelled items to their original boxes

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **20** | Load the apple and red pepper into the order tray |
| **35** | Complete the initial order before the display changes |
| **60** | Return the cancelled red pepper to the original carton |
| **90** | Load the apple and green pepper for the updated order |
| **100** | Release the produce with the apple and green pepper on the tray and the red pepper in the original carton |

**Online Time Budgets**: **Online-Slow (0.125×)**: 880 s · **Online-Medium (0.25×)**: 440 s · **Online-Real-Time (1×)**: 110 s

---

<a id="spell-rondo"></a>
<a id="spell_rondo_single"></a>
## 22. Spell RONDO (`spell_rondo_single`)

- **Embodiment**: `1G` · **Split**: `Atomic` · **Online Reference & Video**: [spell-rondo.html ↗](https://ruabench.github.io/docs/spell-rondo.html)
- **Instruction**: Collect the letter blocks from the conveyor and lay them flat in a row on the table to spell RONDO from left to right
- **Description**: The workspace contains a conveyor carrying uppercase letter blocks and a tabletop for assembling a word. The robot’s objective is to collect the required letters from the conveyor and lay them flat in a row on the table to spell RONDO from left to right

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **6** | Set one letter face up |
| **12** | Set two letters face up |
| **18** | Set three letters face up |
| **24** | Set four letters face up |
| **30** | Set all five letters face up |
| **45** | Align one adjacent pair in the target order |
| **60** | Align two adjacent pairs |
| **75** | Align three adjacent pairs |
| **90** | Complete the aligned RONDO sequence |
| **100** | The word stays aligned on the table |

**Online Time Budgets**: **Online-Slow (0.125×)**: 5,200 s · **Online-Medium (0.25×)**: 2,600 s · **Online-Real-Time (1×)**: 650 s

---

<a id="find-ball"></a>
<a id="find_ball_single"></a>
## 26. Find Ball (`find_ball_single`)

- **Embodiment**: `1G` · **Split**: `Atomic` · **Online Reference & Video**: [find-ball.html ↗](https://ruabench.github.io/docs/find-ball.html)
- **Instruction**: Find the ball under the cups, catch it before it rolls off the turntable, put it in the bowl, and place each cup on its own pad
- **Description**: The workspace contains a turntable, two cups with a ball hidden under one of them, cup pads, and a bowl. The robot’s objective is to find the ball, catch it before it rolls off, put it in the bowl, and place each cup on its own pad

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **20** | Lift the covering cup to reveal the ball |
| **50** | Catch the ball before the ball rolls off the turntable |
| **60** | Place each cup on its own pad |
| **90** | Release the captured ball inside the bowl |
| **100** | Keep the ball stable in the bowl and both cups settled after release |

**Online Time Budgets**: **Online-Slow (0.125×)**: 720 s · **Online-Medium (0.25×)**: 360 s · **Online-Real-Time (1×)**: 90 s

---

<a id="pack-order"></a>
<a id="pack_order_single"></a>
## 35. Pack Order (`pack_order_single`)

- **Embodiment**: `1G` · **Split**: `Compositional` · **Online Reference & Video**: [pack-order.html ↗](https://ruabench.github.io/docs/pack-order.html)
- **Components**: [Reload Order](#reload-order) + [Pack and Ship Carton](long-horizon-planning.md#pack-and-ship-carton)
- **Instruction**: Pack the carton to match the latest screen order, return cancelled items, and deliver the closed carton to the moving tray
- **Description**: The workspace contains goods on a table, a carton, a moving delivery tray, and a laptop showing a changing order. The robot’s objective is to pack the carton to match the latest screen order, return cancelled items, and deliver the closed carton to the moving tray

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **40** | Pack and release both items shown on the order screen |
| **55** | Return cancelled items and pack the updated order |
| **70** | Close all four carton flaps over the ordered items |
| **85** | Release the upright carton on the moving tray |
| **100** | Dispatch the stable carton containing the updated order before the deadline |

**Online Time Budgets**: **Online-Slow (0.125×)**: 2,400 s · **Online-Medium (0.25×)**: 1,200 s · **Online-Real-Time (1×)**: 300 s

---

<a id="dispatch-parcels"></a>
<a id="dispatch_parcels_single"></a>
## 39. Dispatch Parcels (`dispatch_parcels_single`)

- **Embodiment**: `1G` · **Split**: `Compositional` · **Online Reference & Video**: [dispatch-parcels.html ↗](https://ruabench.github.io/docs/dispatch-parcels.html)
- **Components**: Drawer Search + Dispatch Parcels
- **Instruction**: Find one cylindrical parcel and the rectangular parcel labelled 3 from the drawers, place only these two parcels securely in the conveyor tray, and let the conveyor carry them out to the dispatch area without losing any parcels
- **Description**: The workspace contains drawers holding parcels of different shapes and labels and a tray moving along a conveyor. The robot’s objective is to retrieve one cylindrical parcel and the rectangular parcel labelled 3 from the drawers, place only these two parcels securely in the tray, and let the conveyor carry them out to the dispatch area without losing any parcels

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **25** | Retrieve rectangular parcel 3 from a drawer and settle the parcel upright in the moving tray |
| **50** | Retrieve exactly one cylindrical parcel from a drawer and settle the cylinder inside the moving tray |
| **75** | Release rectangular parcel 3 and the cylinder on the tray without extra parcels or clutter |
| **100** | Carry rectangular parcel 3 and the cylinder past the dispatch line on the moving tray |

**Online Time Budgets**: **Online-Slow (0.125×)**: 1,920 s · **Online-Medium (0.25×)**: 960 s · **Online-Real-Time (1×)**: 240 s

---

<a id="flip-parcel"></a>
<a id="flip_parcel_dual"></a>
## 44. Flip Parcel (`flip_parcel_dual`)

- **Embodiment**: `2G` · **Split**: `Dedicated` · **Online Reference & Video**: [flip-parcel.html ↗](https://ruabench.github.io/docs/flip-parcel.html)
- **Instruction**: Keep the conveyor running, pick up toys and figurines and place them in the front tabletop reject bin, flip upside-down cartons and mailers label-up back onto the belt, and leave already label-up parcels untouched
- **Description**: The workspace contains a continuously running conveyor carrying cartons, courier mailers, and plush toys or figurines past a dual-arm sorting station with a tabletop reject bin in front of the belt. The robot’s objective is to keep the conveyor running, lift toys and figurines off the belt and place them in the front reject bin, flip upside-down cartons and mailers so their shipping labels face upward and return them to the belt, and leave parcels whose labels already face upward untouched to pass downstream

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **15** | Let correctly oriented parcels pass untouched |
| **39** | Flip an inverted parcel or intercept a toy |
| **90** | Send corrected parcels along the belt and release toys in the reject bin |
| **100** | Sort every item in time without drops or misroutes |

**Online Time Budgets**: **Online-Slow (0.125×)**: 520 s · **Online-Medium (0.25×)**: 260 s · **Online-Real-Time (1×)**: 65 s

---

<a id="complete-kit"></a>
<a id="complete_kit_dual"></a>
## 47. Complete Kit (`complete_kit_dual`)

- **Embodiment**: `2G` · **Split**: `Dedicated` · **Online Reference & Video**: [complete-kit.html ↗](https://ruabench.github.io/docs/complete-kit.html)
- **Instruction**: Open the moving kit box, inspect which matching piece is missing, place the needed spare part inside, and close the lid cleanly
- **Description**: The workspace contains a moving conveyor carrying a closed kit box that holds one part, a kit screen, and candidate spare parts on the worktable. The robot’s objective is to open the moving kit box, identify and grasp the missing matching part, place it into the box, and close and release the lid

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **20** | Open the moving kit |
| **35** | Inspect the contents and pick the matching counterpart |
| **70** | Seat both parts in the box |
| **90** | Close the lid |
| **100** | The complete kit travels on the belt with the lid closed |

**Online Time Budgets**: **Online-Slow (0.125×)**: 1,440 s · **Online-Medium (0.25×)**: 720 s · **Online-Real-Time (1×)**: 180 s

---

<a id="assemble-kit"></a>
<a id="assemble_kit_dual"></a>
## 48. Assemble Kit (`assemble_kit_dual`)

- **Embodiment**: `2G` · **Split**: `Dedicated` · **Online Reference & Video**: [assemble-kit.html ↗](https://ruabench.github.io/docs/assemble-kit.html)
- **Instruction**: Read the work order on the display and pack the requested connector and washer into their matching compartments of the moving box
- **Description**: The workspace contains an order display, candidate connectors and washers on the worktable, and a moving conveyor carrying a two-compartment kit box. The robot’s objective is to read the displayed work order and place the requested connector and washer into their corresponding compartments of the moving box

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **15** | Pick the requested connector |
| **30** | Pick the requested washer |
| **60** | Seat the connector in the upstream compartment |
| **90** | Seat the washer in the downstream compartment |
| **100** | Both parts stay in the correct compartments as the kit moves |

**Online Time Budgets**: **Online-Slow (0.125×)**: 960 s · **Online-Medium (0.25×)**: 480 s · **Online-Real-Time (1×)**: 120 s

---

<a id="build-largest-number-dual-arm"></a>
<a id="build_largest_number_dual"></a>
## 54. Build Largest Number (`build_largest_number_dual`)

- **Embodiment**: `2G` · **Split**: `Cross-Embodiment` · **Online Reference & Video**: [build-largest-number-dual-arm.html ↗](https://ruabench.github.io/docs/build-largest-number-dual-arm.html)
- **Instruction**: Turn over and inspect all four digit tiles before delivering any tile, place three tiles in the trays to form the largest three-digit number, and leave the unused tile on the table
- **Description**: The workspace contains four face-down digit tiles and three ordered number trays on the worktable. The robot’s objective is to turn over and inspect all four tiles before any delivery, place three tiles in the trays to form the largest possible three-digit number, and leave the unused tile resting on the table

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **20** | Reveal the digits on all four tiles, earning credit per tile |
| **35** | Place the three highest digits in separate tray slots |
| **80** | Arrange the three digits in descending order from left to right |
| **100** | Release the tiles and keep the largest three-digit number readable and stable |

**Online Time Budgets**: **Online-Slow (0.125×)**: 1,920 s · **Online-Medium (0.25×)**: 960 s · **Online-Real-Time (1×)**: 240 s

---

<a id="spell-rondo-dual-arm"></a>
<a id="spell_rondo_dual"></a>
## 56. Spell RONDO (`spell_rondo_dual`)

- **Embodiment**: `2G` · **Split**: `Cross-Embodiment` · **Online Reference & Video**: [spell-rondo-dual-arm.html ↗](https://ruabench.github.io/docs/spell-rondo-dual-arm.html)
- **Instruction**: Collect the required uppercase letter tiles from the conveyor with both arms and arrange them from left to right on the table to spell RONDO
- **Description**: The workspace contains a moving conveyor carrying uppercase letter tiles along with distractors and a target assembly area on the worktable. The robot’s objective is to collect the required letter tiles with both arms and arrange them from left to right on the table to spell RONDO

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **6** | Set one required letter face up |
| **12** | Set two letters face up |
| **18** | Set three letters face up |
| **24** | Set four letters face up |
| **30** | Set all five letters face up |
| **45** | Align R and O |
| **60** | Align O and N |
| **75** | Align N and D |
| **90** | Align D and the final O |
| **100** | The complete word RONDO stays aligned |

**Online Time Budgets**: **Online-Slow (0.125×)**: 7,200 s · **Online-Medium (0.25×)**: 3,600 s · **Online-Real-Time (1×)**: 900 s

---

<a id="find-ball-dual-arm"></a>
<a id="find_ball_dual"></a>
## 57. Find Ball (`find_ball_dual`)

- **Embodiment**: `2G` · **Split**: `Cross-Embodiment` · **Online Reference & Video**: [find-ball-dual-arm.html ↗](https://ruabench.github.io/docs/find-ball-dual-arm.html)
- **Instruction**: Lift cups on the rotating turntable to find the hidden ball, keep the cups safely placed, and deliver the ball into the bowl
- **Description**: The workspace contains a rotating turntable holding inverted cups that conceal a target ball, cup resting pads, and a delivery bowl on the worktable. The robot’s objective is to lift cups on the moving turntable to locate the hidden ball, keep the cups safely placed, and deliver the ball into the bowl

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **20** | Lift the cup to reveal the ball |
| **50** | Catch or deliver the ball before the ball rolls off the turntable |
| **60** | Leave both cups on the matching pads or the turntable |
| **90** | Release the ball inside the bowl |
| **100** | Withdraw both grippers with the ball settled in the bowl and the cups stable |

**Online Time Budgets**: **Online-Slow (0.125×)**: 720 s · **Online-Medium (0.25×)**: 360 s · **Online-Real-Time (1×)**: 90 s

---

<a id="build-largest-number-dex"></a>
<a id="build_largest_number_single_dex"></a>
## 66. Build Largest Number (`build_largest_number_single_dex`)

- **Embodiment**: `1D` · **Split**: `Cross-Embodiment` · **Online Reference & Video**: [build-largest-number-dex.html ↗](https://ruabench.github.io/docs/build-largest-number-dex.html)
- **Instruction**: Reveal all four number tiles, choose three, and place one in each tray to form the largest three-digit number from left to right
- **Description**: The workspace contains four face-down number tiles and three trays arranged in a row. The robot’s objective is to reveal all four tiles, select three, and place one in each tray to form the largest three-digit number from left to right

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **20** | Reveal the digits on all four tiles, earning credit per tile |
| **35** | Place the three highest digits in separate tray slots |
| **80** | Arrange the three digits in descending order from left to right |
| **100** | Release the tiles and keep the largest three-digit number readable and stable |

**Online Time Budgets**: **Online-Slow (0.125×)**: 1,920 s · **Online-Medium (0.25×)**: 960 s · **Online-Real-Time (1×)**: 240 s

---

<a id="spell-rondo-dex"></a>
<a id="spell_rondo_single_dex"></a>
## 72. Spell RONDO (`spell_rondo_single_dex`)

- **Embodiment**: `1D` · **Split**: `Cross-Embodiment` · **Online Reference & Video**: [spell-rondo-dex.html ↗](https://ruabench.github.io/docs/spell-rondo-dex.html)
- **Instruction**: Collect the letter blocks from the conveyor and lay them flat in a row on the table to spell RONDO from left to right
- **Description**: The workspace contains a conveyor carrying uppercase letter blocks and a tabletop for assembling a word. The robot’s objective is to collect the required letters from the conveyor and lay them flat in a row on the table to spell RONDO from left to right

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **6** | Set one letter face up |
| **12** | Set two letters face up |
| **18** | Set three letters face up |
| **24** | Set four letters face up |
| **30** | Set all five letters face up |
| **45** | Align one adjacent pair in the target order |
| **60** | Align two adjacent pairs |
| **75** | Align three adjacent pairs |
| **90** | Complete the aligned RONDO sequence |
| **100** | The word stays aligned on the table |

**Online Time Budgets**: **Online-Slow (0.125×)**: 5,200 s · **Online-Medium (0.25×)**: 2,600 s · **Online-Real-Time (1×)**: 650 s

---

<a id="find-ball-dex"></a>
<a id="find_ball_single_dex"></a>
## 73. Find Ball (`find_ball_single_dex`)

- **Embodiment**: `1D` · **Split**: `Cross-Embodiment` · **Online Reference & Video**: [find-ball-dex.html ↗](https://ruabench.github.io/docs/find-ball-dex.html)
- **Instruction**: Find the ball under the cups, catch it before it rolls off the turntable, put it in the bowl, and place each cup on its own pad
- **Description**: The workspace contains a turntable, two cups with a ball hidden under one of them, cup pads, and a bowl. The robot’s objective is to find the ball, catch it before it rolls off, put it in the bowl, and place each cup on its own pad

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **20** | Lift the covering cup to reveal the ball |
| **50** | Catch the ball before the ball rolls off the turntable |
| **60** | Place each cup on its own pad |
| **90** | Release the captured ball inside the bowl |
| **100** | Keep the ball stable in the bowl and both cups settled after release |

**Online Time Budgets**: **Online-Slow (0.125×)**: 720 s · **Online-Medium (0.25×)**: 360 s · **Online-Real-Time (1×)**: 90 s

---

← Previous: [Parallel Environments](../parallel-environments.md) &nbsp;|&nbsp; Next: [Precise Execution](precise-execution.md) →

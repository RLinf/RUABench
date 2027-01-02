> [Docs Home](../../README.md) · [Simulation](../README.md) · [Online Version ↗](https://ruabench.github.io/docs/simulation.html#mp) · [Chinese](../../../zh/simulation/tasks/motion-prediction.md)

# Motion Prediction Tasks (11)

Complete offline specifications (instructions, physical descriptions, 0–100 milestone scoring conditions, and online wall-clock time budgets) for all **11** `Motion Prediction` task configurations.

| No. | Task ID | Task Name | Embodiment | Split |
| :---: | :--- | :--- | :---: | :--- |
| 12 | `hang_mug_single` | [Hang Mug](#hang-mug) | `1G` | Atomic |
| 13 | `stamp_sheets_single` | [Stamp Sheets](#stamp-sheets) | `1G` | Atomic |
| 18 | `catch_balls_single` | [Catch Balls](#catch-balls) | `1G` | Atomic |
| 24 | `bank_ball_single` | [Bank Ball](#bank-ball) | `1G` | Atomic |
| 25 | `clear_track_single` | [Clear Track](#clear-track) | `1G` | Atomic |
| 34 | `bank_hidden_ball_single` | [Bank Hidden Ball](#bank-hidden-ball) | `1G` | Compositional |
| 43 | `fetch_tool_from_box_dual` | [Fetch Tool from Box](#fetch-tool-from-box) | `2G` | Dedicated |
| 49 | `insert_pins_dual` | [Insert Pins](#insert-pins) | `2G` | Dedicated |
| 59 | `stamp_sheets_dual` | [Stamp Sheets](#stamp-sheets-dual-arm) | `2G` | Cross-Embodiment |
| 61 | `load_eggs_dual_dex` | [Load Eggs](#load-eggs) | `2D` | Dedicated |
| 69 | `stamp_sheets_single_dex` | [Stamp Sheets](#stamp-sheets-dex) | `1D` | Cross-Embodiment |

---

<a id="hang-mug"></a>
<a id="hang_mug_single"></a>
## 12. Hang Mug (`hang_mug_single`)

- **Embodiment**: `1G` · **Split**: `Atomic` · **Online Reference & Video**: [hang-mug.html ↗](https://ruabench.github.io/docs/hang-mug.html)
- **Instruction**: Hang the mug by its handle on the rack’s peg
- **Description**: The workspace contains a handled mug on the table and a moving rack with a peg for hanging. The robot’s objective is to hang the mug by its handle on the rack’s peg

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **15** | Lift the mug from the work surface |
| **70** | Slip the mug handle over the moving hook and release the mug |
| **100** | Keep the mug suspended from the moving hook without support from the gripper |

**Online Time Budgets**: **Online-Slow (0.125×)**: 880 s · **Online-Medium (0.25×)**: 440 s · **Online-Real-Time (1×)**: 110 s

---

<a id="stamp-sheets"></a>
<a id="stamp_sheets_single"></a>
## 13. Stamp Sheets (`stamp_sheets_single`)

- **Embodiment**: `1G` · **Split**: `Atomic` · **Online Reference & Video**: [stamp-sheets.html ↗](https://ruabench.github.io/docs/stamp-sheets.html)
- **Instruction**: Stamp each unstamped sheet inside its marked box
- **Description**: The workspace contains a stamp and a conveyor carrying sheets with marked stamping boxes. The robot’s objective is to stamp each unstamped sheet inside its marked box

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **45** | Stamp inside the first blank sheet’s target box and lift the stamp |
| **90** | Stamp inside the second blank sheet’s target box and lift the stamp |
| **100** | Keep both impressions inside the target boxes without stamping a sheet twice |

**Online Time Budgets**: **Online-Slow (0.125×)**: 1,440 s · **Online-Medium (0.25×)**: 720 s · **Online-Real-Time (1×)**: 180 s

---

<a id="catch-balls"></a>
<a id="catch_balls_single"></a>
## 18. Catch Balls (`catch_balls_single`)

- **Embodiment**: `1G` · **Split**: `Atomic` · **Online Reference & Video**: [catch-balls.html ↗](https://ruabench.github.io/docs/catch-balls.html)
- **Instruction**: Catch at least three rolling balls and put them in the upright basket
- **Description**: The workspace contains a sweeping launcher that rolls five balls across a tabletop and an upright basket. The robot’s objective is to catch at least three rolling balls and put them in the upright basket

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **30** | Catch and settle one ball in the basket |
| **60** | Retain two intercepted balls |
| **90** | Retain at least three intercepted balls |
| **100** | The basket rests upright with at least three balls inside |

**Online Time Budgets**: **Online-Slow (0.125×)**: 424 s · **Online-Medium (0.25×)**: 212 s · **Online-Real-Time (1×)**: 53 s

---

<a id="bank-ball"></a>
<a id="bank_ball_single"></a>
## 24. Bank Ball (`bank_ball_single`)

- **Embodiment**: `1G` · **Split**: `Atomic` · **Online Reference & Video**: [bank-ball.html ↗](https://ruabench.github.io/docs/bank-ball.html)
- **Instruction**: Clear the rebound area, then position a suitable board before launch to bounce the ball into the basket
- **Description**: The workspace contains a ball launcher, clutter in the rebound area, candidate rebound boards, and a basket. The robot’s objective is to clear the rebound area, then position a suitable board before launch to bounce the ball into the basket

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **30** | Move the obstacle clear of the ball path and release the obstacle |
| **70** | Redirect the launched ball with a released deflector |
| **90** | Let the ball settle inside the basket without robot contact |
| **100** | Keep the ball in the basket after the unaided rebound |

**Online Time Budgets**: **Online-Slow (0.125×)**: 760 s · **Online-Medium (0.25×)**: 380 s · **Online-Real-Time (1×)**: 95 s

---

<a id="clear-track"></a>
<a id="clear_track_single"></a>
## 25. Clear Track (`clear_track_single`)

- **Embodiment**: `1G` · **Split**: `Atomic` · **Online Reference & Video**: [clear-track.html ↗](https://ruabench.github.io/docs/clear-track.html)
- **Instruction**: Put the obstacles that block the train in the recovery box
- **Description**: The workspace contains a moving train, a circular track with obstacles, and a recovery box. The robot’s objective is to put the obstacles that block the train into the recovery box so the train completes one collision-free lap on its own

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **60** | Store the tall obstacles, earning credit per item |
| **70** | Leave the low obstacles safely in place |
| **90** | The train completes a lap unaided, earning credit by sector |
| **100** | The train stays on the rails with the track clear and obstacles secure |

**Online Time Budgets**: **Online-Slow (0.125×)**: 1,440 s · **Online-Medium (0.25×)**: 720 s · **Online-Real-Time (1×)**: 180 s

---

<a id="bank-hidden-ball"></a>
<a id="bank_hidden_ball_single"></a>
## 34. Bank Hidden Ball (`bank_hidden_ball_single`)

- **Embodiment**: `1G` · **Split**: `Compositional` · **Online Reference & Video**: [bank-hidden-ball.html ↗](https://ruabench.github.io/docs/bank-hidden-ball.html)
- **Components**: [Find Ball](target-selection.md#find-ball) + [Bank Ball](#bank-ball)
- **Instruction**: Find the hidden ball, load and release it on the ramp before the gate opens, and position and release a board to guide it into the basket, finishing with the cups on their pads and the ball settled in the basket
- **Description**: The workspace contains cups hiding a ball on a turntable, cup pads, a gated ramp, rebound boards, and a basket. The robot’s objective is to find and pick up the hidden ball, then load that same ball onto the ramp and release it before the gate opens. Position and release a suitable board to guide the ball into the basket. Finish with both cups stable and released on their respective pads and the ball settled in the basket after travelling there from the ramp on its own. Once the gate opens, do not manipulate the ball directly or through a held or thrown object

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **10** | Lift the covering cup to reveal the hidden ball |
| **20** | Catch the ball on the rotating turntable |
| **40** | Load and release the ball on the ramp before the gate opens |
| **50** | Return both cups to the matching pads |
| **70** | Let the rolling ball strike the released deflector without assistance |
| **90** | Let the rebounding ball settle inside the basket |
| **100** | Keep the cups on the matching pads and the ball inside the basket |

**Online Time Budgets**: **Online-Slow (0.125×)**: 880 s · **Online-Medium (0.25×)**: 440 s · **Online-Real-Time (1×)**: 110 s

---

<a id="fetch-tool-from-box"></a>
<a id="fetch_tool_from_box_dual"></a>
## 43. Fetch Tool from Box (`fetch_tool_from_box_dual`)

- **Embodiment**: `2G` · **Split**: `Dedicated` · **Online Reference & Video**: [fetch-tool-from-box.html ↗](https://ruabench.github.io/docs/fetch-tool-from-box.html)
- **Instruction**: Open the moving toolbox on the conveyor, retrieve the tool shown on the display, and release it securely on the delivery pad
- **Description**: The workspace contains a moving conveyor carrying a closed toolbox, a display identifying the requested tool, and a delivery pad on the worktable. The robot’s objective is to open the moving toolbox, retrieve the requested tool, and release it securely on the delivery pad

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **25** | Open the moving toolbox while the box is within reach |
| **40** | Grasp the exposed wrench |
| **70** | Lift the wrench clear of the toolbox rim |
| **90** | Release the wrench on the center pad and withdraw the gripper |
| **100** | Keep the wrench stable on the center pad after release |

**Online Time Budgets**: **Online-Slow (0.125×)**: 480 s · **Online-Medium (0.25×)**: 240 s · **Online-Real-Time (1×)**: 60 s

---

<a id="insert-pins"></a>
<a id="insert_pins_dual"></a>
## 49. Insert Pins (`insert_pins_dual`)

- **Embodiment**: `2G` · **Split**: `Dedicated` · **Online Reference & Video**: [insert-pins.html ↗](https://ruabench.github.io/docs/insert-pins.html)
- **Instruction**: Lift the bridge with both arms, align it with the two pins on the rotating turntable, seat it fully, and release it cleanly
- **Description**: The workspace contains a bridge workpiece on a stand and a continuously rotating turntable fitted with two alignment pins. The robot’s objective is to lift the bridge with both arms, align and seat it onto the two rotating pins without stalling the turntable, and release it cleanly

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **30** | Lift the bridge plate with both arms |
| **70** | Fit both holes over the rotating pins |
| **90** | Release both grippers and withdraw |
| **100** | The seated plate rotates with the pins |

**Online Time Budgets**: **Online-Slow (0.125×)**: 120 s · **Online-Medium (0.25×)**: 60 s · **Online-Real-Time (1×)**: 15 s

---

<a id="stamp-sheets-dual-arm"></a>
<a id="stamp_sheets_dual"></a>
## 59. Stamp Sheets (`stamp_sheets_dual`)

- **Embodiment**: `2G` · **Split**: `Cross-Embodiment` · **Online Reference & Video**: [stamp-sheets-dual-arm.html ↗](https://ruabench.github.io/docs/stamp-sheets-dual-arm.html)
- **Instruction**: Stamp each unstamped sheet inside its marked box
- **Description**: The scene contains two stamps, one held by each robotic arm, and a moving conveyor carrying five sheets of paper (three pre-stamped and two blank) and miscellaneous tabletop objects. The robot must coordinate both arms to identify incoming sheets on the conveyor, accurately stamp only within the marked boxes on the two blank sheets, and lift the stamps away cleanly while avoiding re-stamping any previously stamped sheets

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **27** | Stamp inside the first blank box |
| **54** | Stamp inside the second blank box |
| **72** | Lift the stamp clear of the first sheet |
| **90** | Lift the stamp clear of the second sheet |
| **100** | Both sheets are stamped correctly without duplicate marks |

**Online Time Budgets**: **Online-Slow (0.125×)**: 1,440 s · **Online-Medium (0.25×)**: 720 s · **Online-Real-Time (1×)**: 180 s

---

<a id="load-eggs"></a>
<a id="load_eggs_dual_dex"></a>
## 61. Load Eggs (`load_eggs_dual_dex`)

- **Embodiment**: `2D` · **Split**: `Dedicated` · **Online Reference & Video**: [load-eggs.html ↗](https://ruabench.github.io/docs/load-eggs.html)
- **Instruction**: Load every plain egg into a cup of the moving carton and place every red-stickered egg into the gray reject box, leaving all eggs released
- **Description**: The workspace contains a supply tray holding upright eggs, some marked with a red reject sticker, a gray reject box beside the tray, and an empty egg carton riding past on a rail without stopping. The robot’s objective is to seat every plain egg in a cup of the moving carton and place every stickered egg into the gray reject box, leaving all eggs released and undamaged before the carton exits

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **15** | Lift all five eggs gently |
| **60** | Release unmarked eggs in the moving carton |
| **90** | Release red-marked eggs in the reject bin |
| **100** | All eggs settle in the correct containers before the carton exits |

**Online Time Budgets**: **Online-Slow (0.125×)**: 1,920 s · **Online-Medium (0.25×)**: 960 s · **Online-Real-Time (1×)**: 240 s

---

<a id="stamp-sheets-dex"></a>
<a id="stamp_sheets_single_dex"></a>
## 69. Stamp Sheets (`stamp_sheets_single_dex`)

- **Embodiment**: `1D` · **Split**: `Cross-Embodiment` · **Online Reference & Video**: [stamp-sheets-dex.html ↗](https://ruabench.github.io/docs/stamp-sheets-dex.html)
- **Instruction**: Stamp each unstamped sheet inside its marked box
- **Description**: The workspace contains a stamp and a conveyor carrying sheets with marked stamping boxes. The robot’s objective is to stamp each unstamped sheet inside its marked box

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **45** | Stamp inside the first blank sheet’s target box and lift the stamp |
| **90** | Stamp inside the second blank sheet’s target box and lift the stamp |
| **100** | Keep both impressions inside the target boxes without stamping a sheet twice |

**Online Time Budgets**: **Online-Slow (0.125×)**: 1,440 s · **Online-Medium (0.25×)**: 720 s · **Online-Real-Time (1×)**: 180 s

---

← Previous: [Precise Execution](precise-execution.md) &nbsp;|&nbsp; Next: [Reactive Control](reactive-control.md) →

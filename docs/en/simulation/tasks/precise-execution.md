> [Docs Home](../../README.md) · [Simulation](../README.md) · [Online Version ↗](https://ruabench.github.io/docs/simulation.html#pe) · [Chinese](../../../zh/simulation/tasks/precise-execution.md)

# Precise Execution Tasks (15)

Complete offline specifications (instructions, physical descriptions, 0–100 milestone scoring conditions, and online wall-clock time budgets) for all **15** `Precise Execution` task configurations.

| No. | Task ID | Task Name | Embodiment | Split |
| :---: | :--- | :--- | :---: | :--- |
| 04 | `match_rod_and_groove_single` | [Match Rod and Groove](#match-rod-and-groove) | `1G` | Atomic |
| 09 | `slice_banana_single` | [Slice Banana](#slice-banana) | `1G` | Atomic |
| 10 | `stack_bowls_single` | [Stack Bowls](#stack-bowls) | `1G` | Atomic |
| 11 | `slot_tools_single` | [Slot Tools](#slot-tools) | `1G` | Atomic |
| 17 | `pull_yellow_book_single` | [Pull Yellow Book](#pull-yellow-book) | `1G` | Atomic |
| 21 | `fetch_wrench_single` | [Fetch Wrench](#fetch-wrench) | `1G` | Atomic |
| 23 | `block_wind_single` | [Block Wind](#block-wind) | `1G` | Atomic |
| 36 | `nest_bowl_sets_single` | [Nest Bowl Sets](#nest-bowl-sets) | `1G` | Compositional |
| 40 | `rack_two_mugs_single` | [Rack Two Mugs](#rack-two-mugs) | `1G` | Compositional |
| 50 | `build_pyramid_dual` | [Build Pyramid](#build-pyramid) | `2G` | Dedicated |
| 53 | `stack_bowls_dual` | [Stack Bowls](#stack-bowls-dual-arm) | `2G` | Cross-Embodiment |
| 55 | `pull_yellow_book_dual` | [Pull Yellow Book](#pull-yellow-book-dual-arm) | `2G` | Cross-Embodiment |
| 58 | `harvest_tomato_dual` | [Harvest Tomato](#harvest-tomato) | `2G` | Dedicated |
| 68 | `stack_bowls_single_dex` | [Stack Bowls](#stack-bowls-dex) | `1D` | Cross-Embodiment |
| 70 | `pull_yellow_book_single_dex` | [Pull Yellow Book](#pull-yellow-book-dex) | `1D` | Cross-Embodiment |

---

<a id="match-rod-and-groove"></a>
<a id="match_rod_and_groove_single"></a>
## 04. Match Rod and Groove (`match_rod_and_groove_single`)

- **Embodiment**: `1G` · **Split**: `Atomic` · **Online Reference & Video**: [match-rod-and-groove.html ↗](https://ruabench.github.io/docs/match-rod-and-groove.html)
- **Instruction**: Open the lids on the moving boxes to find the slots, and fit each rod into the channel of matching length
- **Description**: The workspace contains rods of different lengths and moving boxes with lids, some containing channels. The robot’s objective is to open the lids on the moving boxes to find the slots and fit each rod into a channel of matching length

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **15** | Uncover the three boxes containing matching channels |
| **30** | Lift the short, medium and long rods clear of the table |
| **90** | Align and release each rod in the channel of matching length |
| **100** | Keep the three rods seated while the boxes move |

**Online Time Budgets**: **Online-Slow (0.125×)**: 1,200 s · **Online-Medium (0.25×)**: 600 s · **Online-Real-Time (1×)**: 150 s

---

<a id="slice-banana"></a>
<a id="slice_banana_single"></a>
## 09. Slice Banana (`slice_banana_single`)

- **Embodiment**: `1G` · **Split**: `Atomic` · **Online Reference & Video**: [slice-banana.html ↗](https://ruabench.github.io/docs/slice-banana.html)
- **Instruction**: Take the banana bowl off the conveyor and place it securely on the worktable, halve the banana on the cutting board, return the knife to its cradle, and return both halves in the original bowl to the conveyor
- **Description**: The workspace contains a conveyor carrying a bowl with a banana, and a worktable with a cutting board and a knife holder. The robot’s objective is to take the bowl off the conveyor and set it down securely on the worktable, move the banana onto the board and cut it in half, return the knife, and return both halves in the same bowl to the conveyor

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **10** | Place the bowl from the moving belt on the worktop |
| **20** | Place the banana on the cutting board |
| **50** | Cut the banana in half with the knife |
| **60** | Return the first banana half to the bowl |
| **70** | Return the second banana half to the bowl |
| **80** | Return the knife to the rack |
| **100** | Place the bowl containing both banana halves back on the moving belt |

**Online Time Budgets**: **Online-Slow (0.125×)**: 960 s · **Online-Medium (0.25×)**: 480 s · **Online-Real-Time (1×)**: 120 s

---

<a id="stack-bowls"></a>
<a id="stack_bowls_single"></a>
## 10. Stack Bowls (`stack_bowls_single`)

- **Embodiment**: `1G` · **Split**: `Atomic` · **Online Reference & Video**: [stack-bowls.html ↗](https://ruabench.github.io/docs/stack-bowls.html)
- **Instruction**: Collect the three bowls from the conveyor and nest them by size in the tray on the worktable with the largest on the bottom
- **Description**: The workspace contains three bowls of different sizes on a conveyor, other objects, and a tray on the worktable. The robot’s objective is to collect the three bowls and nest them by size in the tray, with the largest on the bottom

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **20** | Place the large bowl upright on the receiving tray |
| **55** | Nest the medium bowl inside the large bowl |
| **90** | Nest the small bowl inside the medium bowl |
| **100** | Release the three nested bowls and let the stack settle upright |

**Online Time Budgets**: **Online-Slow (0.125×)**: 880 s · **Online-Medium (0.25×)**: 440 s · **Online-Real-Time (1×)**: 110 s

---

<a id="slot-tools"></a>
<a id="slot_tools_single"></a>
## 11. Slot Tools (`slot_tools_single`)

- **Embodiment**: `1G` · **Split**: `Atomic` · **Online Reference & Video**: [slot-tools.html ↗](https://ruabench.github.io/docs/slot-tools.html)
- **Instruction**: Choose the tools and parts that fit the recesses and place each in its matching recess on a moving tray
- **Description**: The workspace contains tools and parts on a table and moving trays with shaped recesses. The robot’s objective is to select the tools or parts that match the recesses in shape and place each one into its corresponding recess

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **30** | Seat the wrench in the wrench-shaped recess |
| **60** | Seat the screwdriver in the screwdriver-shaped recess |
| **90** | Orient and seat the asymmetric L-shaped part in the matching recess |
| **100** | Keep the wrench, screwdriver and L-shaped part seated after release as the trays move |

**Online Time Budgets**: **Online-Slow (0.125×)**: 1,200 s · **Online-Medium (0.25×)**: 600 s · **Online-Real-Time (1×)**: 150 s

---

<a id="pull-yellow-book"></a>
<a id="pull_yellow_book_single"></a>
## 17. Pull Yellow Book (`pull_yellow_book_single`)

- **Embodiment**: `1G` · **Split**: `Atomic` · **Online Reference & Video**: [pull-yellow-book.html ↗](https://ruabench.github.io/docs/pull-yellow-book.html)
- **Instruction**: Remove the yellow book and lay it flat on the table while keeping the others upright
- **Description**: The workspace contains a leaning row of books including a yellow book, a table, and a movable bookend. The robot’s objective is to remove the yellow book and lay it flat on the table while keeping the others upright

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **25** | Support the neighboring books during extraction |
| **60** | Lay the yellow book flat on the table |
| **90** | Keep the remaining books upright and still |
| **100** | Release the books with the yellow book flat and the remaining books upright |

**Online Time Budgets**: **Online-Slow (0.125×)**: 1,440 s · **Online-Medium (0.25×)**: 720 s · **Online-Real-Time (1×)**: 180 s

---

<a id="fetch-wrench"></a>
<a id="fetch_wrench_single"></a>
## 21. Fetch Wrench (`fetch_wrench_single`)

- **Embodiment**: `1G` · **Split**: `Atomic` · **Online Reference & Video**: [fetch-wrench.html ↗](https://ruabench.github.io/docs/fetch-wrench.html)
- **Instruction**: Use a prop to hold the toolbox lid open, retrieve the wrench from the toolbox, and place it in the delivery tray
- **Description**: The workspace contains a self-closing toolbox with a wrench, movable support props, and a delivery tray. The robot’s objective is to use a prop to hold the toolbox lid open, retrieve the wrench from the toolbox, and place it in the delivery tray

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **10** | Open the self-closing toolbox lid |
| **30** | Release the prop under the lid to keep the toolbox open |
| **55** | Remove the wrench while the prop supports the lid |
| **90** | Release the wrench on the delivery tray |
| **100** | Keep the wrench stable on the tray after retrieval with the lid propped open |

**Online Time Budgets**: **Online-Slow (0.125×)**: 2,880 s · **Online-Medium (0.25×)**: 1,440 s · **Online-Real-Time (1×)**: 360 s

---

<a id="block-wind"></a>
<a id="block_wind_single"></a>
## 23. Block Wind (`block_wind_single`)

- **Embodiment**: `1G` · **Split**: `Atomic` · **Online Reference & Video**: [block-wind.html ↗](https://ruabench.github.io/docs/block-wind.html)
- **Instruction**: Position a wind screen between the fan and the balls to keep both from being blown away
- **Description**: The workspace contains a fan facing two balls on a table and several available wind screens. The robot’s objective is to position a wind screen between the fan and the balls to keep both from being blown away

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **15** | Release an upright screen shielding one ball without contact |
| **30** | Shield both balls without contact |
| **60** | Keep one ball still in the airflow |
| **90** | Keep both balls still in the airflow |
| **100** | Both balls remain shielded and stationary without contact |

**Online Time Budgets**: **Online-Slow (0.125×)**: 960 s · **Online-Medium (0.25×)**: 480 s · **Online-Real-Time (1×)**: 120 s

---

<a id="nest-bowl-sets"></a>
<a id="nest_bowl_sets_single"></a>
## 36. Nest Bowl Sets (`nest_bowl_sets_single`)

- **Embodiment**: `1G` · **Split**: `Compositional` · **Online Reference & Video**: [nest-bowl-sets.html ↗](https://ruabench.github.io/docs/nest-bowl-sets.html)
- **Components**: [Stack Bowls](#stack-bowls) + Color-Matched Tray
- **Instruction**: Match the bowls by colour and place each nested pair on its matching tray
- **Description**: The workspace contains small and large bowls in two colours and their matching trays on a conveyor. The robot’s objective is to nest each small bowl inside the large bowl of the same colour and place each nested pair on its matching tray

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **20** | Place the large blue bowl on the blue tray |
| **45** | Nest the small blue bowl inside the large blue bowl |
| **65** | Place the large cream bowl on the cream tray |
| **90** | Nest the small cream bowl inside the large cream bowl |
| **100** | Keep both nested sets stable on the matching moving trays before the cutoff |

**Online Time Budgets**: **Online-Slow (0.125×)**: 1,760 s · **Online-Medium (0.25×)**: 880 s · **Online-Real-Time (1×)**: 220 s

---

<a id="rack-two-mugs"></a>
<a id="rack_two_mugs_single"></a>
## 40. Rack Two Mugs (`rack_two_mugs_single`)

- **Embodiment**: `1G` · **Split**: `Compositional` · **Online Reference & Video**: [rack-two-mugs.html ↗](https://ruabench.github.io/docs/rack-two-mugs.html)
- **Components**: Cup Rescue + [Hang Mug](motion-prediction.md#hang-mug)
- **Instruction**: Pick up the mugs from the moving belt in arrival order and hang them by their handles in the same order on separate hooks
- **Description**: The workspace contains a moving conveyor carrying two mugs sequentially and a fixed mug rack with hooks for hanging them by their handles. The robot’s objective is to pick up each mug before it leaves the workspace in arrival order, hang the mugs in that same order by their handles on different hooks, and leave them hanging securely

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **15** | Pick up the first mug before the mug leaves reach |
| **45** | Hang the first mug by the handle and release the mug |
| **60** | Pick up the second mug before the mug leaves reach |
| **85** | Hang the second mug on the unused hook and release the mug |
| **100** | Keep both mugs suspended on separate hooks after pickup in arrival order |

**Online Time Budgets**: **Online-Slow (0.125×)**: 960 s · **Online-Medium (0.25×)**: 480 s · **Online-Real-Time (1×)**: 120 s

---

<a id="build-pyramid"></a>
<a id="build_pyramid_dual"></a>
## 50. Build Pyramid (`build_pyramid_dual`)

- **Embodiment**: `2G` · **Split**: `Dedicated` · **Online Reference & Video**: [build-pyramid.html ↗](https://ruabench.github.io/docs/build-pyramid.html)
- **Instruction**: Pick the required bricks from the moving feed belt with both arms and assemble them into the target four-layer pyramid on the work area
- **Description**: The workspace contains a moving feed conveyor carrying required building bricks and distractors, a build guide screen, and a flat assembly area on the worktable. The robot’s objective is to pick the required bricks with both arms and assemble them into the target four-layer pyramid with all studs and interfaces seated

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **45** | Place and release all 13 bricks |
| **70** | Align the connections across all four layers |
| **90** | Engage all studs |
| **100** | The complete pyramid stays interlocked without support |

**Online Time Budgets**: **Online-Slow (0.125×)**: 1,920 s · **Online-Medium (0.25×)**: 960 s · **Online-Real-Time (1×)**: 240 s

---

<a id="stack-bowls-dual-arm"></a>
<a id="stack_bowls_dual"></a>
## 53. Stack Bowls (`stack_bowls_dual`)

- **Embodiment**: `2G` · **Split**: `Cross-Embodiment` · **Online Reference & Video**: [stack-bowls-dual-arm.html ↗](https://ruabench.github.io/docs/stack-bowls-dual-arm.html)
- **Instruction**: Collect the three bowls from the moving conveyor with both arms and nest them by size in the receiver tray with the largest bowl on the bottom
- **Description**: The workspace contains a moving conveyor carrying three bowls of different sizes along with distractor objects and a receiver tray on the worktable. The robot’s objective is to collect the three bowls with both arms and nest them by size in the receiver tray with the largest bowl on the bottom

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **20** | Place the large bowl upright on the receiving tray |
| **55** | Nest the medium bowl inside the large bowl |
| **90** | Nest the small bowl inside the medium bowl |
| **100** | Release the three nested bowls and let the stack settle upright |

**Online Time Budgets**: **Online-Slow (0.125×)**: 880 s · **Online-Medium (0.25×)**: 440 s · **Online-Real-Time (1×)**: 110 s

---

<a id="pull-yellow-book-dual-arm"></a>
<a id="pull_yellow_book_dual"></a>
## 55. Pull Yellow Book (`pull_yellow_book_dual`)

- **Embodiment**: `2G` · **Split**: `Cross-Embodiment` · **Online Reference & Video**: [pull-yellow-book-dual-arm.html ↗](https://ruabench.github.io/docs/pull-yellow-book-dual-arm.html)
- **Instruction**: Steady the neighboring books with one arm, extract the target book from the row with the other arm without disturbing its neighbors, and lay it flat on the table
- **Description**: The workspace contains a row of upright books supported by a bookend, desk distractors, and a flat placement area on the worktable. The robot’s objective is to steady the adjacent books with one arm, extract the target book from the row with the other arm without disturbing its neighbors, and lay the target book flat on the table

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **25** | Support the neighboring books during extraction |
| **60** | Lay the yellow book flat on the table |
| **90** | Keep the remaining books upright and still |
| **100** | Release the books with the yellow book flat and the remaining books upright |

**Online Time Budgets**: **Online-Slow (0.125×)**: 1,440 s · **Online-Medium (0.25×)**: 720 s · **Online-Real-Time (1×)**: 180 s

---

<a id="harvest-tomato"></a>
<a id="harvest_tomato_dual"></a>
## 58. Harvest Tomato (`harvest_tomato_dual`)

- **Embodiment**: `2G` · **Split**: `Dedicated` · **Online Reference & Video**: [harvest-tomato.html ↗](https://ruabench.github.io/docs/harvest-tomato.html)
- **Instruction**: Coordinate both arms on the moving conveyor plant to hold the ripe red tomato, snip its pedicel cleanly, withdraw the shears, and set the fruit into the basket
- **Description**: The conveyor carries a potted plant bearing one ripe red tomato and two unripe green tomatoes. The arm with the parallel gripper supports the red tomato while the other arm cuts the stem. Place the undamaged red tomato in the yellow basket and leave both green tomatoes attached

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **15** | Hold the ripe tomato gently with the right gripper |
| **40** | Cut the stem with the left shears while supporting the fruit |
| **50** | Withdraw the shears safely |
| **65** | Carry the fruit toward the basket |
| **80** | Settle the tomato in the yellow basket |
| **90** | Avoid bruising the fruit throughout |
| **100** | The intact fruit rests in the basket with the shears clear |

**Online Time Budgets**: **Online-Slow (0.125×)**: 240 s · **Online-Medium (0.25×)**: 120 s · **Online-Real-Time (1×)**: 30 s

---

<a id="stack-bowls-dex"></a>
<a id="stack_bowls_single_dex"></a>
## 68. Stack Bowls (`stack_bowls_single_dex`)

- **Embodiment**: `1D` · **Split**: `Cross-Embodiment` · **Online Reference & Video**: [stack-bowls-dex.html ↗](https://ruabench.github.io/docs/stack-bowls-dex.html)
- **Instruction**: Collect the three bowls from the conveyor and nest them by size in the tray on the worktable with the largest on the bottom
- **Description**: The workspace contains three bowls of different sizes on a conveyor, other objects, and a tray on the worktable. The robot’s objective is to collect the three bowls and nest them by size in the tray, with the largest on the bottom

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **20** | Place the large bowl upright on the receiving tray |
| **55** | Nest the medium bowl inside the large bowl |
| **90** | Nest the small bowl inside the medium bowl |
| **100** | Release the three nested bowls and let the stack settle upright |

**Online Time Budgets**: **Online-Slow (0.125×)**: 880 s · **Online-Medium (0.25×)**: 440 s · **Online-Real-Time (1×)**: 110 s

---

<a id="pull-yellow-book-dex"></a>
<a id="pull_yellow_book_single_dex"></a>
## 70. Pull Yellow Book (`pull_yellow_book_single_dex`)

- **Embodiment**: `1D` · **Split**: `Cross-Embodiment` · **Online Reference & Video**: [pull-yellow-book-dex.html ↗](https://ruabench.github.io/docs/pull-yellow-book-dex.html)
- **Instruction**: Remove the yellow book and lay it flat on the table while keeping the others upright
- **Description**: The workspace contains a leaning row of books including a yellow book, a table, and a movable bookend. The robot’s objective is to remove the yellow book and lay it flat on the table while keeping the others upright

| Score | Condition |
| :---: | :--- |
| **0** | No milestone is completed |
| **25** | Support the neighboring books during extraction |
| **60** | Lay the yellow book flat on the table |
| **90** | Keep the remaining books upright and still |
| **100** | Release the books with the yellow book flat and the remaining books upright |

**Online Time Budgets**: **Online-Slow (0.125×)**: 1,440 s · **Online-Medium (0.25×)**: 720 s · **Online-Real-Time (1×)**: 180 s

---

← Previous: [Target Selection](target-selection.md) &nbsp;|&nbsp; Next: [Motion Prediction](motion-prediction.md) →

# Task language instructions

Updated: **2026-11-18 (Asia/Shanghai)**. Language sources are
`rbench/task/config/*/language.yaml`, introduced by
[PR #132](https://github.com/Elessar123/RBench/pull/132) and, for WORD-ASSEMBLY-01,
[PR #131](https://github.com/Elessar123/RBench/pull/131).

This independent follow-up revises only W-U12, F-DEV-01, D-LEAK-02,
L-DISTILL-01 and WORD-ASSEMBLY-01. It depends on the language infrastructure
and remaining resources from those PRs; it does not duplicate their runtime
changes. Merge/rebase this follow-up after the source PRs and retain the reviewed
versions of these five YAML files when resolving overlapping additions.

The historical review covered **24 tasks and 240 instructions** using the
**2026-11-18 task numbering**: tasks 1-18 (excluding original task 3), task 24,
and tasks 37-42. Its original review scope and source filenames below retain
that historical numbering. The other task sections retain the source PR's wording. The names below describe implemented goals rather than historical
catalogue labels. W-U14 and C-ORDER-CARTON-LAPTOP use screen-based orders.


Task selection uses the current [task ID mapping](tasks/task-id-mapping.md):
32 basic tasks are numbered `01`–`32`, and composite tasks retain `36`–`47`.
These numeric aliases replace the earlier mapping; use stable task IDs for
cross-version references. Archived sections keep their historical numbers.

Descriptions are based on files `01.yaml`–`18.yaml` and `37.yaml`–`42.yaml` from
the user-provided `3.zip`, mapped to task IDs through the catalogue. Instruction
variants keep each imported sentence's action sequence and clause pattern while
using common, concrete verbs and object references. Words may repeat across
variants; unfamiliar synonyms are not added just to make every variant different.

Each `rbench/task/config/<ID>/language.yaml` contains exactly two fields:

- `description`: an objective scene summary followed by the robot's goal and
  necessary completion conditions, using "The workspace contains ..." and
  "The robot's objective is to ...". It describes the task rather than a
  grasp-by-grasp operating procedure.
- `instructions`: ten equivalent English commands for the task.

Commands use direct verbs and task-valid identifiers such as shape, colour,
relative size, or a requested printed number. Descriptions omit fixed release
times, operating durations, episode deadlines, and simulator tolerances.
Physical parameters and scoring remain in the existing configurations and task
implementations. Each instruction is one goal-oriented imperative sentence that
ends with a single English full stop and joins its sub-goals with commas and
natural conjunctions such as "then" and "and". Semicolon chains, evaluator
states such as releasing or supporting the object, and anti-cheat disclaimers
are not used. The ten commands keep one information granularity and vary only
synonymous verbs, object references, and connectors. YAML line wrapping does
not create extra sentences. Composites keep every dependent sub-goal in the
same imperative sentence. Bowl pairs may be put together before or after tray
placement.
Temporal wording is retained where the process requires it, such as waiting
for residual flow before carrying a filled cup. Independent sub-goals do not
impose an arbitrary order, such as which leaking-faucet package to rescue first.

## Language variation and scene references

The instruction revision follows two source patterns:
[RoboTwin's episode instruction generator](https://github.com/RoboTwin-Platform/RoboTwin/blob/main/description/utils/generate_episode_instructions.py)
binds task placeholders to episode object descriptions, while
[RoboDojo's description manager](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/env/description_manager/desc_manager.py)
substitutes descriptions for scene labels. This resource update applies the
writing principle to the existing tasks; it does not add either project's
asset-description generator or training/evaluation pipeline.

The ten commands vary object references and relations as well as wording:

| Reference | Examples in these tasks |
| --- | --- |
| Visible identifier | Parcel bearing `{target_number}`, numbered package |
| Shape | Rectangular parcel / box-shaped package; cylindrical parcel / mailing tube |
| Relative size and fit | Small inside medium inside large; rod and matching-length channel |
| Colour and pairing | Small bowls placed inside larger bowls of the same colour, with pairs matched to trays |
| Visible state | Blank / unstamped sheets; purple liquid layer in the separating funnel |
| Spatial or support relation | Basket on the right; mug hanging by its handle |
| Information to observe | Screen order and revision; hidden digits; button responses |

Only properties supported by the task configurations are used. No arbitrary
colour or material adjective is added, and no task outcome, future order, hidden
digit, or button mapping is substituted into the instructions. C-TR-01 retains
its existing public requested-number substitution. Other scene references use
properties that remain valid for the configurations admitted by each task.
Instructions state the goal concisely; the accompanying description first
introduces the scene, objects, and relevant observable states, then states the
robot's objective and necessary acceptance conditions. Composites keep every
dependent sub-goal in one imperative sentence without prescribing an unnecessary
grasp-by-grasp procedure.

These resources provide language and reference variation for the existing goals.
They do not by themselves establish generalization to unseen objects, new goals,
or new task combinations. At each episode reset, after the task initializes its public goal, the runtime
samples one command using an independent `Random(seed)` generator
(`rbench-language-seed-v2`). It freezes the rendered command and description for the
episode without consuming scene or global random state. Reusing the same task,
seed and language resource reproduces the choice; different seeds may choose
the same command. Reports use the episode’s existing `seed` and record the actual
instruction, zero-based `instruction_index` and `instruction_sampler`.

All 45 registered tasks have a language resource. Coverage follows the task registry.
Configurations that disable their resource retain their original instruction;
no missing paraphrases are invented. `task.instruction` and episode-facing observations and reports agree after reset;
read-only task instruction properties return the same cached selection. There is no seen/unseen split.

## Instruction writing rules

Each task has ten chronological imperative commands with the same required
subgoals in the same order. Variants change action verbs, object references,
and natural connectors such as commas, "then", and "and"; they do not reorder
subtasks or omit closing valves, returning tools, or delivering objects.
Equivalent wording is varied throughout each command, not just its opening verb:
for example, "place / put / set", "parcel / package", "conveyor / moving belt",
and "cradle / holder / rest". Substitutions must describe the same object or
action. For example, "put / place the small bowl inside the large bowl" states
the bowl goal directly. Common words may repeat across variants; ten different
verbs are not required. Where natural alternatives exist, avoid using one verb
for the same stage in all ten commands. Review later stages as well as opening
verbs; for example, use "fill / add water / dispense water" for filling and
"collect / receive / fill the container with" for distillation. Prefer concrete
actions over abstract preparation verbs and keep technical terms only where
they identify the required apparatus or process.

Instructions end in a full stop and contain no semicolons. Directions use
natural phrases such as "on the left" and "from left to right". Omit generic
action-quality modifiers such as "carefully" and "gently". Observable task goals,
such as a fill line or a titration colour endpoint, remain explicit.

In YAML, description sentences occupy separate source lines in the folded block.
Each instruction occupies one physical source line, without continuation lines
or embedded newlines. The Markdown review lists each command as one numbered item.

The guidance of 10–18 words for simple tasks and 15–25 for multi-stage tasks is
a soft target. Complete task coverage takes precedence for longer tasks such
as banana preparation or the toolbox-and-oxygen experiment. Descriptions and
commands avoid gripper-state narration, internal evaluator tolerances, and
hints about hidden process margins. Physical task settings are unchanged.

## Use in an episode

For new episodes, `env.reset(seeds=[42])` sets the public goal and selects
`Random(42).randrange(len(instructions))`. Repeated observations and policy
requests use that same text until the next reset.

Existing LeRobot datasets retain the prompt stored at collection or conversion time.
Use that saved text when comparing historical model inputs.

Selection does not consume the task RNG. Requested parcel numbers are substituted
from the public episode goal. Hidden button mappings and future release/order
schedules are excluded. VLA requests and observations expose `task_description`;
reports save that description and all candidate `instructions` alongside the
selected `instruction`. Each task implementation owns compatibility checks for
older configurations, which retain their original Python instruction.

## Configuration compatibility

- D-LEAK-02 defines the configured assignment explicitly: the brown carton
  goes on the ivory pad and the pale flat parcel on the blue pad. Candidate
  commands each state both parcel-to-pad assignments explicitly, so the
  instruction is self-contained without the description. All ten commands keep
  carton-to-ivory, flat-parcel-to-blue, protection from water damage, and faucet
  closure as final requirements without fixing a package rescue order,
  varying common verbs and names such as carton/cardboard box, parcel/package,
  pad/mat, and faucet/tap. The target parcel
  assets are fixed; layouts and background distractors are randomized. This
  language follows the current per-package destination checks.
- W-U03 asks the robot to compare objects with tray recesses and select suitable
  tools or parts without fixing the inventory to named tools or a particular
  part. Scene randomization must preserve an observable basis for the fit.

- F-DEV-01 requires a cup about four-fifths full after residual flow ends,
  stopping the dispenser early enough and waiting for flow to end before
  upright delivery without spilling. It does not depend on reading a fill mark.
  In the default large-cup configuration, geometric brim capacity is 240 mL,
  nominal fill is 200 mL, and the accepted interval remains 176-208 mL; a
  four-fifths fill is 192 mL. Existing 30 mL cup variants likewise accept a
  four-fifths fill (24 mL within 22-26 mL). This text change does not alter any
  volume thresholds or assets, and these implementation figures are not added
  to the policy-facing instructions.
- C-MOVING-CUP-WATER requires taking the cup off the conveyor and placing it
  on the dispenser platform before filling it about four-fifths full, stopping
  the dispenser, and delivering it upright to the moving tray. Neither filling
  task exposes numerical acceptance bounds.
- W-U08 requires stamping every blank sheet exactly once inside its marked area
  and leaving pre-stamped sheets untouched.
- L-EXTRACT-01 distinguishes the transfer cup, which returns to its mat, from
  the fixed collection beaker beneath the funnel, which collects the purple layer.
- L-TITRATE-01 closes the stopcock before waiting for the final uniform green;
  uniform colour is the required outcome after mixing, not a trigger for closure.
- W-U12 explicitly uses buttons to set the diverter's direction so the ball rolls
  into the yellow bin; it does not require pressing every button or moving the ball
  by hand. The button-to-direction mapping remains undisclosed.
- WORD-ASSEMBLY-01 requires the final upright row to spell RONDO from left to
  right, including two O blocks. It does not require collection or placement in
  spelling order, and "sort" is avoided because alphabetical order is incorrect.
- L-DISTILL-01 names the alcohol lamp in every instruction and makes the mark
  the final collection level after residual flow, not a trigger to start
  extinguishing the lamp. The fixed receiver and existing mark are retained.


- W-U14 requires completing the initial order and responding to the displayed
  revision. C-ORDER-CARTON-LAPTOP requires matching the latest order at handover;
  a revision is not guaranteed. Neither language resource names the ordered goods.
- W-U01 includes taking the bowl off the conveyor and placing it in the tabletop
  staging area before moving the banana onto the cutting board.
- W-U03 requires selecting tools or parts that fit the recesses in the moving
  trays, then placing the selected objects into those recesses. Some objects
  do not fit; clearing an obstruction may still be necessary.
- CONVEYOR-DISTILL-01 identifies the heptane-rich product fraction, uses the head
  thermometer to guide fraction selection, and delivers to the product stand.
- CONVEYOR-OXYGEN-01 requires continued burning in the oxygen jar, holder return
  to its stand, and used-prop recovery to clear tabletop away from the toolbox.
  It describes the lamp-supply configuration; older jar-supply configurations
  retain their own instruction.
- Other configuration compatibility checks remain in the task implementations.
  Task physics, scoring, and expert procedures are unchanged by this text update.

## Current task mapping

The IDs and numbers below follow `rbench/task/catalogue.json`. This table
covers the registered language-review subset, not the full registry; see the
[task ID mapping](tasks/task-id-mapping.md) for the complete current list.
The final column summarizes the task goal, not the historical registered name.

| Task number | Stable task ID | Current task goal |
| --- | --- | --- |
| 01 | `C-TR-01` | 按编号识别并收纳传送带包裹 |
| 02 | `C-TR-02` | 按形状分类传送带包裹 |
| 03 | `W-U15` | 翻看四张数字牌，选三张各放入一个托盘并组成最大三位数 |
| 04 | `W-U17` | 杆件与移动盒内槽道的长度匹配 |
| 05 | `W-U12` | 操作按钮，使小球沿轨道进入黄色箱子 |
| 06 | `F-DEV-01` | 接水至约八成满，停水并等待余流结束后直立交付至固定托盘 |
| 07 | `D-LEAK-02` | 抢救两件纸包裹并关闭漏水龙头 |
| 08 | `L-DISTILL-01` | 提前盖灭酒精灯，使余流结束后馏出液达到目标液位 |
| 09 | `W-U01` | 香蕉切成两段并随原碗返回传送带 |
| 10 | `W-U02` | 三只不同大小的碗套叠收纳 |
| 11 | `W-U03` | 按几何形状匹配零件或工具与移动凹槽 |
| 12 | `W-U07` | 将杯子通过杯柄挂到移动挂杆上 |
| 13 | `W-U08` | 每张空白纸在标记区内恰好盖一次，已盖章纸张保持不动 |
| 14 | `W-U14` | 读屏完成初始订单并响应订单变更 |
| 15 | `L-TITRATE-01` | 根据混合液颜色判断滴定终点 |
| 16 | `L-EXTRACT-01` | 分层并收集紫色下层液体 |
| 22 | `WORD-ASSEMBLY-01` | 取传送带上的字母块，在桌面直立排成一行，从左到右拼出 RONDO |
| 37 | `CUP-BOUNCE-01` | 旋转杯下找球并通过挡板反弹入篮 |
| 38 | `CONVEYOR-DISTILL-01` | 取传送带接收杯并分段收集馏出液 |
| 39 | `CONVEYOR-OXYGEN-01` | 取酒精灯并完成氧气瓶内铁丝反应 |
| 40 | `C-ORDER-CARTON-LAPTOP` | 按屏幕最新订单装箱并交付移动托盘 |
| 41 | `C-BOWL-SETS` | 按颜色配对套碗并交付匹配移动托盘 |

## Task 01: C-TR-01

The workspace contains numbered parcels on a conveyor and a basket. The robot's objective is to pick out parcel {target_number}, place it in the basket, and return other inspected parcels to the belt.

1. Pick out parcel {target_number}, place it in the basket, and return other inspected parcels to the conveyor.
2. Select package {target_number}, transfer it to the basket, and put other checked packages back on the belt.
3. Locate parcel {target_number}, set it in the basket, and return other examined parcels to the moving belt.
4. Find package {target_number}, move it into the basket, and put other inspected packages back on the conveyor.
5. Find parcel {target_number}, deliver it to the basket, and return other checked parcels to the belt.
6. Retrieve package {target_number}, put it in the basket, and take other examined packages back to the moving belt.
7. Pick out package {target_number}, place it in the basket, and put other inspected packages back on the conveyor.
8. Select parcel {target_number}, set it in the basket, and return other checked parcels to the moving belt.
9. Locate package {target_number}, transfer it to the basket, and put other examined packages back on the belt.
10. Find parcel {target_number}, put it in the basket, and take other inspected parcels back to the conveyor.

## Task 02: C-TR-02

The workspace contains a conveyor carrying rectangular and cylindrical parcels and two baskets. The robot's objective is to sort the parcels by shape, putting rectangular parcels in the right basket and cylindrical parcels in the left.

1. Sort the parcels by shape, putting rectangular parcels in the right basket and cylindrical parcels in the left.
2. Group the packages by shape, placing box-shaped packages in the right basket and tube-shaped packages in the left.
3. Sort the parcels by shape, putting cuboid parcels in the right basket and mailing tubes in the left.
4. Sort the packages by shape, placing rectangular packages in the right basket and cylindrical packages in the left.
5. Separate the parcels by shape, putting box-shaped parcels in the right basket and tube-shaped parcels in the left.
6. Group the packages by shape, placing cuboid packages in the right basket and mailing tubes in the left.
7. Sort the packages by shape, putting rectangular packages in the right basket and cylindrical packages in the left.
8. Group the parcels by shape, placing box-shaped parcels in the right basket and tube-shaped parcels in the left.
9. Sort the packages by shape, putting cuboid packages in the right basket and cylindrical packages in the left.
10. Separate the parcels by shape, placing rectangular parcels in the right basket and mailing tubes in the left.

## Task 03: W-U15

The workspace contains four face-down number tiles and three trays arranged in a row. The robot's objective is to reveal all four tiles, select three, and place one in each tray to form the largest three-digit number from left to right.

1. Reveal all four number tiles, choose three, and place one in each tray to form the largest three-digit number from left to right.
2. Turn over all four digit tiles, select three, and put one in each tray to build the greatest three-digit number from left to right.
3. Flip over all four number tiles, pick three, and set one in each tray to make the highest three-digit number from left to right.
4. Expose all four digit tiles, choose three, and place one in each tray to display the largest three-digit number from left to right.
5. Turn over all four number tiles, select three, and position one in each tray to form the greatest three-digit number from left to right.
6. Flip over all four digit tiles, choose three, and set one in each tray to build the highest three-digit number from left to right.
7. Turn over all four digit tiles, pick out three, and put one in each tray to display the largest three-digit number from left to right.
8. Reveal all four number tiles, select three, and place one in each tray to make the greatest three-digit number from left to right.
9. Flip over all four number tiles, choose three, and put one in each tray to form the highest three-digit number from left to right.
10. Uncover all four digit tiles, pick three, and position one in each tray to build the largest three-digit number from left to right.

## Task 04: W-U17

The workspace contains rods of different lengths and moving boxes with lids, some containing channels. The robot's objective is to open the lids on the moving boxes to find the slots and fit each rod into a channel of matching length.

1. Open the lids on the moving boxes to find the slots, and fit each rod into the channel of matching length.
2. Lift the lids on the moving boxes to reveal the slots, and insert each bar into a channel of the same length.
3. Open the lids on the moving containers to locate the slots, and place each rod in a channel of matching length.
4. Uncover the moving containers to find the slots, and fit each bar into a channel of the same length.
5. Lift the lids on the moving boxes to expose the slots, and insert each rod into a channel of matching length.
6. Open the lids on the moving boxes to reveal the slots, and place each bar in a channel of the same length.
7. Open the lids on the moving containers to find the slots, and fit each rod into a channel of the same length.
8. Uncover the moving containers to reveal the slots, and insert each bar into a channel of matching length.
9. Open the lids on the moving containers to reveal the slots, and place each rod in a channel of matching length.
10. Uncover the moving boxes to find the slots, and fit each bar into a channel of the same length.

## Archived task 6: D-ROLL-02

The workspace contains two rolling cans and a drawer cabinet with one empty drawer. The robot's objective is to find and open the empty drawer, then catch both rolling cans before they roll off the table and put them inside.

1. Find and open the empty drawer, then catch both rolling cans before they roll off the table and put them inside.
2. Locate and pull open the empty drawer, then collect both moving cans before they fall off the table and place them inside.
3. Find and open the empty drawer, then catch both rolling cans before they roll over the edge of the table and set them inside.
4. Find and pull open the empty drawer, then retrieve both moving cans before they roll off the tabletop and place them inside.
5. Locate and open the empty drawer, then catch both rolling cans before they fall off the table and set them inside.
6. Find and pull open the empty drawer, then collect both moving cans before they roll off the tabletop and put them inside.
7. Locate and pull open the empty drawer, then retrieve both rolling cans before they roll off the table and set them inside.
8. Find and open the empty drawer, then catch both moving cans before they roll over the edge of the table and place them inside.
9. Locate and open the empty drawer, then collect both rolling cans before they fall off the table and put them inside.
10. Find and pull open the empty drawer, then catch both moving cans before they roll off the tabletop and place them inside.

## Task 05: W-U12

The workspace contains buttons that control a ball diverter, a track, and a yellow bin. The robot's objective is to use the buttons to guide the ball along the track into the yellow bin.

1. Use the buttons to guide the ball into the yellow bin.
2. Operate the buttons to direct the ball along the track into the yellow bin.
3. Use the buttons to route the ball into the yellow bin.
4. Set the diverter using the buttons so the ball rolls into the yellow bin.
5. Control the diverter with the buttons to guide the ball into the yellow bin.
6. Use the buttons to send the ball along the track into the yellow bin.
7. Adjust the diverter with the buttons so the ball enters the yellow bin.
8. Operate the buttons so the ball rolls along the track into the yellow bin.
9. Use the buttons to direct the ball into the yellow bin.
10. Position the diverter using the buttons to route the ball into the yellow bin.

## Task 06: F-DEV-01

The workspace contains an empty cup, a dispenser with start and stop controls, and a fixed delivery tray. The robot's objective is to leave the cup about four-fifths full of water after stopping the dispenser and allowing residual flow to end, then deliver it upright to the tray without spilling.

1. Fill the cup about four-fifths full of water, stopping the dispenser early enough to allow for residual flow, then wait for the flow to end and deliver the cup upright to the tray without spilling.
2. Add water to the cup until it will be about four-fifths full after residual flow ends, turn off the dispenser, and once the flow stops place the cup upright on the tray without spilling.
3. Fill the drinking cup about four-fifths full, allowing for residual flow when stopping the dispenser, then wait until the flow ends and transfer the cup upright to the delivery tray without spilling.
4. Dispense water into the cup, stop early enough to leave it about four-fifths full after residual flow ends, and once the flow stops move it upright to the tray without spilling.
5. Fill the cup about four-fifths full of water, shut off the dispenser in time to account for residual flow, and after the flow stops set the cup upright on the delivery tray without spilling.
6. Add water to the drinking cup, stop the dispenser early enough for residual flow to leave it about four-fifths full, then wait for the flow to stop and deliver it upright to the tray without spilling.
7. Fill the cup about four-fifths full, accounting for residual flow when turning off the dispenser, and once the flow ends transfer the cup upright to the tray without spilling.
8. Dispense water into the drinking cup, shut off the dispenser early enough to leave it about four-fifths full after residual flow, then wait for the flow to end and place it upright on the tray without spilling.
9. Fill the cup about four-fifths full of water, allowing for residual flow when shutting off the dispenser, then wait for the flow to stop and carry the cup upright to the delivery tray without spilling.
10. Add water to the cup, turn off the dispenser in time for residual flow to leave it about four-fifths full, and after the flow ends set the cup upright on the tray without spilling.

## Task 07: D-LEAK-02

The workspace contains a brown carton, a pale flat parcel, two pads, and a leaking faucet. The carton belongs on the ivory pad and the flat parcel on the blue pad. The robot's objective is to protect both packages from water damage and finish with both on their assigned pads and the faucet shut off.

1. Protect both packages from water damage and shut off the faucet, with the brown carton on the ivory pad and the pale flat parcel on the blue pad.
2. Rescue both packages from the spreading water and close the tap, leaving the brown cardboard box on the ivory mat and the pale flat package on the blue pad.
3. Keep both packages safe from water damage and turn off the faucet, with the brown carton on the ivory pad and the light-colored flat parcel on the blue mat.
4. Save both packages from water damage and close the tap, leaving the brown box on the ivory mat and the pale flat parcel on the blue pad.
5. Protect both packages from the spreading water and shut off the faucet, with the pale flat package on the blue mat and the brown cardboard box on the ivory pad.
6. Rescue both packages before water damages them and turn off the tap, leaving the light-colored flat parcel on the blue pad and the brown carton on the ivory mat.
7. Keep both packages safe from the spreading water and close the faucet, with the brown box on the ivory pad and the pale flat parcel on the blue mat.
8. Save both packages from water damage and shut off the tap, leaving the pale flat package on the blue pad and the brown cardboard box on the ivory mat.
9. Protect both packages before water damages them and turn off the faucet, with the light-colored flat parcel on the blue mat and the brown carton on the ivory pad.
10. Rescue both packages from water damage and close the tap, leaving the brown box on the ivory mat and the pale flat package on the blue pad.

## Task 08: L-DISTILL-01

The workspace contains a distillation apparatus, an alcohol lamp, a fixed container with a fill mark, and a long-handled lamp cap. The robot's objective is to collect blue distillate in the fixed container to the marked final level, extinguishing the alcohol lamp with its cap early enough to account for residual flow after heating stops.

1. Collect the blue distillate in the fixed container to the marked final level, extinguishing the alcohol lamp with its cap early enough to account for residual flow.
2. Collect blue distillate in the fixed receiver and cap the alcohol lamp early enough that residual flow brings the liquid to the marked final level.
3. Collect the blue distilled liquid in the fixed container, putting out the alcohol lamp with its cap in time for the final liquid level to reach the mark after residual flow ends.
4. Receive the blue distillate in the fixed container and extinguish the alcohol lamp with its cap early enough to finish at the marked level after residual flow.
5. Collect blue distilled liquid in the fixed receiver, covering the alcohol lamp with its cap in time to reach the marked final level after residual flow ends.
6. Collect the blue distillate in the fixed container to its marked final level, allowing for residual flow by putting out the alcohol lamp with its cap early enough.
7. Receive blue distillate in the fixed receiver and cap the alcohol lamp in time for residual flow to bring the liquid to the marked final level.
8. Collect the blue distilled liquid in the fixed container, extinguishing the alcohol lamp with its cap early enough that the final level reaches the mark after residual flow ends.
9. Collect blue distillate in the fixed receiver to the marked final level, accounting for residual flow when covering the alcohol lamp with its cap to put it out.
10. Receive the blue distilled liquid in the fixed container and put out the alcohol lamp with its cap in time to finish at the marked level after residual flow stops.

## Task 09: W-U01

The workspace contains a banana in a conveyor bowl, a tabletop staging area, a cutting board, and a knife holder. The robot's objective is to place the bowl in the staging area, move the banana onto the board and cut it in half, return the knife, and return both halves in the same bowl to the conveyor.

1. Take the banana bowl off the conveyor and place it in the designated tabletop area, move the banana onto the cutting board, halve it, return the knife to its cradle, and return both halves in the original bowl to the conveyor.
2. Retrieve the bowl from the moving belt and set it in the designated tabletop area, put the banana on the chopping board, cut it in two, put the knife back in its holder, and return both pieces in the same bowl to the belt.
3. Collect the conveyor bowl and put it in the designated tabletop area, transfer the banana onto the cutting board, slice it into two pieces, return the knife to its holder, and send both pieces in the original bowl back to the moving belt.
4. Take the bowl off the belt and set it in the designated tabletop area, move the banana onto the chopping board, halve it, place the knife back in its cradle, and return both halves in the same bowl to the belt.
5. Pick up the banana bowl from the conveyor and place it in the designated tabletop area, put the banana on the cutting board, cut it in half, set the knife back in its holder, and return both halves in the original bowl to the conveyor.
6. Retrieve the conveyor bowl and put it in the designated tabletop area, transfer the banana onto the chopping board, halve it, put the knife back in its holder, and return both halves in the original bowl to the moving belt.
7. Collect the bowl from the belt and set it in the designated tabletop area, move the banana onto the cutting board, cut it in two, return the knife to its holder, and send both pieces in the same bowl back to the belt.
8. Take the banana bowl off the moving belt and place it in the designated tabletop area, put the banana on the chopping board, slice it into two pieces, set the knife back in its cradle, and return both pieces in the original bowl to the conveyor.
9. Pick up the bowl from the belt and put it in the designated tabletop area, transfer the banana onto the cutting board, halve it, place the knife back in its holder, and return both halves in the same bowl to the moving belt.
10. Retrieve the banana bowl from the conveyor and set it in the designated tabletop area, move the banana onto the chopping board, cut it in half, return the knife to its cradle, and send both halves in the original bowl back to the belt.

## Task 10: W-U02

The workspace contains three bowls of different sizes on a conveyor, other objects, and a designated area. The robot's objective is to collect the three bowls and put them inside one another by size at the designated area, with the largest on the bottom.

1. Collect the three bowls from the conveyor and put them inside one another by size at the designated area with the largest on the bottom.
2. Take the three moving bowls and place them inside one another by size at the designated area with the largest at the bottom.
3. Collect the three conveyor bowls and set them inside one another by size at the designated area with the largest on the bottom.
4. Retrieve the three bowls from the moving belt and put them inside one another by size at the designated area with the largest at the bottom.
5. Collect the three bowls from the belt and place them inside one another by size at the designated area with the largest on the bottom.
6. Take the three moving bowls and set them inside one another by size at the designated area with the largest at the bottom.
7. Pick up the three conveyor bowls and put them inside one another by size at the designated area with the largest on the bottom.
8. Take the three bowls from the running belt and place them inside one another by size at the designated area with the largest at the bottom.
9. Retrieve the three moving bowls and set them inside one another by size at the designated area with the largest on the bottom.
10. Collect the three bowls from the belt and put them inside one another by size at the designated area with the largest at the bottom.

## Task 11: W-U03

The workspace contains tools and parts on a table and moving trays with shaped recesses. The robot's objective is to select suitable tools or parts by comparing their shapes with the recesses and place each selected object into a matching recess.

1. Choose tools or parts that fit the recesses in the moving trays and place them into those recesses.
2. Select parts or tools that fit the moving trays' slots and put them into those slots.
3. Pick out tools or parts that match the tray recesses and fit them into those recesses.
4. Find parts or tools that fit the slots on the moving trays and place them into those slots.
5. Choose tools or parts that match the moving trays' recesses and insert them into those recesses.
6. Select parts or tools that fit the tray recesses and set them into those recesses.
7. Pick out tools or parts that fit the moving trays' slots and put them into those slots.
8. Find tools or parts that match the recesses on the moving trays and fit them into those recesses.
9. Choose parts or tools that fit the tray slots and place them into those slots.
10. Select tools or parts that match the moving trays' recesses and put them into those recesses.

## Task 12: W-U07

The workspace contains a handled mug and a moving rack with a peg for hanging. The robot's objective is to hang the mug by its handle on the moving rack's peg.

1. Hang the mug by its handle on the moving rack's peg.
2. Hang the cup by its handle on the peg of the moving rack.
3. Hook the mug by its handle onto the peg on the moving rack.
4. Put the cup's handle over the peg on the moving rack.
5. Place the mug's handle over the moving rack's peg.
6. Hang the mug by its handle from the peg on the moving rack.
7. Hook the cup by its handle onto the moving rack's peg.
8. Put the mug's handle over the peg of the moving rack.
9. Place the cup's handle over the moving rack's peg.
10. Hang the cup by its handle from the peg on the moving rack.

## Task 13: W-U08

The workspace contains a stamp and moving sheets with marked stamping areas, some already stamped. The robot's objective is to stamp each blank sheet exactly once inside its marked area as it moves along the conveyor and leave already stamped sheets untouched.

1. Stamp each blank sheet exactly once inside its marked area as it moves along the conveyor, and leave already stamped sheets untouched.
2. Mark every blank sheet exactly once with the stamp inside its target area as it passes on the belt, and leave pre-stamped sheets untouched.
3. Put a single stamp mark on each blank sheet inside its marked area as it moves along the belt, and leave already stamped sheets untouched.
4. Stamp every unstamped sheet exactly once inside its target region as it passes on the conveyor, and leave pre-stamped sheets untouched.
5. Mark each blank sheet exactly once with the stamp inside its marked area as it moves along the conveyor, and leave already stamped sheets untouched.
6. Put a single stamp mark on every blank sheet inside its marked region as it passes on the belt, and leave pre-stamped sheets untouched.
7. Stamp each blank sheet exactly once inside its target area as it passes on the conveyor, and leave already stamped sheets untouched.
8. Mark every unstamped sheet exactly once with the stamp inside its marked region as it moves along the belt, and leave pre-stamped sheets untouched.
9. Put a single stamp mark on each blank sheet inside its target area as it passes on the conveyor, and leave already stamped sheets untouched.
10. Stamp every blank sheet exactly once inside its target region as it moves along the belt, and leave pre-stamped sheets untouched.

## Task 14: W-U14

The workspace contains boxes, moving trays, and a screen that shows an order and then revises it. The robot's objective is to load the trays for the displayed order, then return cancelled goods to their source and add newly requested items.

1. Load the trays for the displayed order, then return cancelled goods to their source and add newly requested items.
2. Stock the moving trays for the screen order, then put cancelled items back at their source and add the newly requested goods.
3. Fill the trays for the displayed order, then return cancelled goods to their source boxes and load the newly requested items.
4. Load the moving trays for the screen order, then put cancelled items back at their source and place the newly requested goods.
5. Stock the trays for the displayed order, then return cancelled items to their source boxes and load the newly requested goods.
6. Fill the moving trays for the screen order, then put cancelled goods back at their source and add the newly requested items.
7. Load the trays for the displayed order, then return cancelled goods to their source boxes and place newly requested items.
8. Stock the moving trays for the screen order, then put cancelled items back at their source and add newly requested goods.
9. Fill the trays for the displayed order, then return cancelled items to their source boxes and load the newly requested goods.
10. Load the moving trays for the screen order, then put cancelled goods back at their source and place newly requested items.

## Task 15: L-TITRATE-01

The workspace contains a burette with a stopcock and a beaker beneath it containing liquid that changes colour as titrant mixes in. The robot's objective is to add titrant gradually and close the stopcock so the liquid in the beaker beneath the burette becomes uniformly green after mixing, with no further titrant added.

1. Add titrant gradually, close the stopcock, and allow the liquid in the beaker beneath the burette to become uniformly green.
2. Dispense the titrant gradually, shut the burette valve, and wait for the liquid in the beaker beneath the burette to become green throughout.
3. Add titrant in small portions, close the stopcock, and allow the liquid in the beaker beneath the burette to become evenly green.
4. Dispense the titrant gradually, shut the burette valve, and let the liquid in the beaker beneath the burette turn green throughout.
5. Dispense titrant in portions, close the stopcock, and allow the liquid in the beaker beneath the burette to become uniformly green.
6. Add the titrant in small portions, shut the burette valve, and wait for the liquid in the beaker beneath the burette to turn evenly green.
7. Add titrant gradually, close the stopcock, and allow the liquid in the beaker beneath the burette to become green throughout.
8. Dispense the titrant in portions, shut the burette valve, and let the liquid in the beaker beneath the burette turn uniformly green.
9. Add titrant in small portions, close the burette valve, and allow the liquid in the beaker beneath the burette to become evenly green.
10. Dispense the titrant gradually, shut the stopcock, and wait for the liquid in the beaker beneath the burette to turn green throughout.

## Task 16: L-EXTRACT-01

The workspace contains a transfer cup on its mat holding a liquid mixture, a separating funnel, a fixed collection beaker beneath the funnel, and a mat for the transfer cup. The robot's objective is to pour the liquid mixture from the transfer cup into the funnel, return that cup to its mat, collect only the purple liquid layer from the separating funnel in the collection beaker beneath it, and close the funnel valve.

1. Pour the liquid mixture from the transfer cup into the separating funnel, put that cup on its mat, collect only the purple liquid layer from the separating funnel in the collection beaker beneath it, and close the funnel valve.
2. Add the liquid mixture from the transfer cup to the separating funnel, set that cup on its mat, drain only the purple liquid layer from the separating funnel into the collection beaker beneath it, and shut the funnel valve.
3. Transfer the liquid mixture from the transfer cup into the separating funnel, place that cup on its mat, drain only the purple liquid layer from the separating funnel into the collection beaker beneath it, and close the funnel valve.
4. Pour the liquid mixture from the transfer cup into the separating funnel, return that cup to its mat, collect only the purple liquid layer from the separating funnel in the collection beaker beneath it, and shut the funnel valve.
5. Transfer the liquid mixture from the transfer cup into the separating funnel, put that cup on its mat, collect only the purple liquid layer from the separating funnel in the collection beaker beneath it, and close the funnel valve.
6. Add the liquid mixture from the transfer cup to the separating funnel, place that cup on its mat, drain only the purple liquid layer from the separating funnel into the collection beaker beneath it, and shut the funnel valve.
7. Pour the liquid mixture from the transfer cup into the separating funnel, set that cup on its mat, collect only the purple liquid layer from the separating funnel in the collection beaker beneath it, and close the funnel valve.
8. Transfer the liquid mixture from the transfer cup into the separating funnel, return that cup to its mat, collect only the purple liquid layer from the separating funnel in the collection beaker beneath it, and shut the funnel valve.
9. Add the liquid mixture from the transfer cup to the separating funnel, put that cup on its mat, drain only the purple liquid layer from the separating funnel into the collection beaker beneath it, and close the funnel valve.
10. Pour the liquid mixture from the transfer cup into the separating funnel, set that cup on its mat, collect only the purple liquid layer from the separating funnel in the collection beaker beneath it, and shut the funnel valve.

## Task 22: WORD-ASSEMBLY-01

The workspace contains a conveyor carrying uppercase letter blocks and a tabletop for assembling a word. The robot's objective is to collect the required letters from the conveyor and stand them upright in a row on the table to spell RONDO from left to right.

1. Collect the letter blocks from the conveyor and stand them upright in a row on the table to spell RONDO from left to right.
2. Retrieve the required letters from the belt and arrange them upright on the table to spell RONDO from left to right.
3. Pick up the letters for RONDO from the conveyor and stand them upright on the table to spell RONDO from left to right.
4. Take the required letter blocks off the belt and place them upright in a row on the table to spell RONDO from left to right.
5. Gather the letters for RONDO from the conveyor and set them upright on the table to spell RONDO from left to right.
6. Fetch the required letters from the moving belt and stand them upright in a row on the table to spell RONDO from left to right.
7. Pick up the required letter blocks from the conveyor and arrange them upright in a row on the table to spell RONDO from left to right.
8. Collect the required letters from the belt and place them upright on the table to spell RONDO from left to right.
9. Take the letters for RONDO from the conveyor and line them up upright on the table to spell RONDO from left to right.
10. Remove the required letter blocks from the belt and set them upright in a row on the table to spell RONDO from left to right.

## Task 37: CUP-BOUNCE-01

The workspace contains cups hiding a ball on a turntable, cup pads, a gated ramp, a board, and a basket. The robot's objective is to find the hidden ball, put the cups on their pads, put the ball on the ramp, and place the board to bounce the ball into the basket.

1. Find the hidden ball, put the cups on their pads, put the ball on the ramp, and place the board to bounce the ball into the basket.
2. Uncover the hidden ball, place the cups on their pads, set the ball on the ramp, and position the board to bounce the ball into the basket.
3. Retrieve the hidden ball, set the cups on their pads, place the ball on the ramp, and set the board to bounce the ball into the basket.
4. Locate the hidden ball, place the cups on their pads, put the ball on the ramp, and position the board to bounce the ball into the basket.
5. Collect the hidden ball, put the cups on their pads, set the ball on the ramp, and place the board to bounce the ball into the basket.
6. Uncover the hidden ball, set the cups on their pads, place the ball on the ramp, and position the board to bounce the ball into the basket.
7. Find the hidden ball, place the cups on their pads, put the ball on the ramp, and set the board to bounce the ball into the basket.
8. Locate the hidden ball, set the cups on their pads, place the ball on the ramp, and place the board to bounce the ball into the basket.
9. Collect the hidden ball, put the cups on their pads, set the ball on the ramp, and position the board to bounce the ball into the basket.
10. Find the hidden ball, place the cups on their pads, set the ball on the ramp, and place the board to bounce the ball into the basket.

## Task 38: CONVEYOR-DISTILL-01

The workspace contains two conveyor cups, a hexane/heptane/octane distillation setup, a head thermometer, and a product stand. The thermometer indicates when to collect the heptane-rich middle fraction rather than the earlier or later waste fractions. The robot's objective is to take both cups, collect waste separately from the heptane product, and place the product cup upright on the designated product stand.

1. Retrieve both conveyor cups, use the head thermometer to collect waste separately from the heptane product, and place the product cup upright on the designated product stand.
2. Collect both cups from the belt, follow the head thermometer to receive waste and the heptane-rich fraction in separate cups, and set the product cup upright on the product stand.
3. Take both conveyor cups, use the head thermometer to collect the heptane product separately from waste, and put the product cup upright on the designated stand.
4. Pick up both moving cups, follow the head thermometer to receive the heptane-rich fraction and waste in separate cups, and place the product cup upright on the product stand.
5. Collect both conveyor cups, use the head thermometer to collect waste and the heptane product in separate cups, and set the product cup upright on the designated stand.
6. Retrieve both cups from the moving belt, follow the head thermometer to collect the heptane-rich fraction separately from waste, and put the product cup upright on the product stand.
7. Take both cups from the belt, use the head thermometer to receive waste separately from the heptane product, and place the product cup upright on the designated stand.
8. Pick up both conveyor cups, follow the head thermometer to collect waste and the heptane-rich fraction in separate cups, and set the product cup upright on the product stand.
9. Retrieve both moving cups, use the head thermometer to receive the heptane product separately from waste, and put the product cup upright on the designated product stand.
10. Collect both cups from the conveyor, follow the head thermometer to receive waste and the heptane-rich fraction in separate cups, and place the product cup upright on the product stand.

## Task 39: CONVEYOR-OXYGEN-01

The workspace contains an alcohol lamp on a conveyor, a toolbox with an iron-coil holder, support props on the table, an oxygen jar, and a separate holder stand. The robot's objective is to place the lamp on the worktable, prop the toolbox open and retrieve the holder, heat the coil and keep it burning in the oxygen jar, return the holder to its stand and used props to clear tabletop away from the toolbox, and close the toolbox.

1. Take the lamp from the conveyor and place it on the worktable, prop the toolbox open and retrieve the coil holder, heat the coil and place it in the oxygen jar until it keeps burning, return the holder to its stand and all used props to clear tabletop away from the toolbox, and close the toolbox.
2. Retrieve the conveyor lamp and set it on the worktable, support the toolbox lid with props and take out the wire holder, heat the coil and move it into the oxygen jar until it continues burning, put the holder back on its stand and all used props on clear tabletop away from the toolbox, and shut the toolbox.
3. Collect the lamp from the moving belt and put it on the worktable, prop the toolbox lid open and collect the coil holder, use the lamp to heat the coil and put it in the oxygen jar until it keeps burning, place the holder on its stand and all used props on clear tabletop away from the toolbox, and close the toolbox.
4. Take the conveyor lamp and set it on the worktable, hold the toolbox lid open with props and retrieve the wire holder, heat the coil and transfer it into the oxygen jar until it continues burning, return the holder to its stand and all used props to clear tabletop away from the toolbox, and shut the toolbox.
5. Retrieve the lamp from the belt and place it on the worktable, prop the toolbox open and take out the coil holder, use the lamp to heat the coil and move it into the oxygen jar until it keeps burning, put the holder back on its stand and all used props on clear tabletop away from the toolbox, and close the toolbox.
6. Collect the conveyor lamp and put it on the worktable, support the open toolbox lid with props and retrieve the wire holder, heat the coil and place it in the oxygen jar until it continues burning, return the holder to its stand and all used props to clear tabletop away from the toolbox, and shut the toolbox.
7. Take the lamp from the moving belt and set it on the worktable, prop the toolbox lid open and collect the coil holder, heat the coil and transfer it into the oxygen jar until it keeps burning, place the holder on its stand and all used props on clear tabletop away from the toolbox, and close the toolbox.
8. Retrieve the conveyor lamp and place it on the worktable, hold the toolbox lid open with props and take out the wire holder, use the lamp to heat the coil and put it in the oxygen jar until it continues burning, put the holder back on its stand and all used props on clear tabletop away from the toolbox, and shut the toolbox.
9. Collect the lamp from the belt and set it on the worktable, prop the toolbox open and retrieve the coil holder, heat the coil and move it into the oxygen jar until it keeps burning, return the holder to its stand and all used props to clear tabletop away from the toolbox, and close the toolbox.
10. Take the conveyor lamp and put it on the worktable, support the toolbox lid with props and collect the wire holder, use the lamp to heat the coil and place it in the oxygen jar until it continues burning, place the holder on its stand and all used props on clear tabletop away from the toolbox, and shut the toolbox.

## Task 40: C-ORDER-CARTON-LAPTOP

A laptop shows which two of the three candidate goods belong in the carton. The order may change before handover. Match the latest screen order and return cancelled items to their original spots if needed. The final delivery is a closed carton inside the moving tray.

1. Pack only the two goods on the latest laptop order, leave the third good at its starting spot, and deliver the carton inside the moving tray with all flaps closed.
2. Match the carton to the two items currently on screen, leave the unlisted candidate where it started, and leave the carton closed inside the moving tray.
3. Load just the two goods on the latest display, leave the remaining good in its original spot, and finish with the carton closed inside the passing tray.
4. Use the latest laptop order to pack exactly two goods, return the third good to its starting spot if moved, and deliver the carton inside the moving tray with all flaps closed.
5. Pack the two items currently shown on the laptop, leave the third candidate where it started, and leave the carton inside the moving tray with all flaps closed.
6. Place only the two goods on the latest screen order in the carton, leave the unlisted good at its original spot, and finish with the carton closed inside the passing tray.
7. Follow the current laptop order for both goods, put the remaining candidate back at its starting spot if moved, and leave the packed carton closed inside the moving tray.
8. Pack exactly the two goods on the latest laptop display, leave the third good in its original spot, and leave the carton closed inside the moving tray.
9. Load the carton with only the two goods currently on screen, return the unlisted candidate to its starting spot if moved, and deliver the carton inside the moving tray with all flaps closed.
10. Use the latest screen order to select the two goods, leave the third candidate at its starting spot, and leave the carton closed inside the passing tray.

## Task 41: C-BOWL-SETS

The workspace contains small and large bowls of different colours on a conveyor with matching moving trays. The robot's objective is to put each small bowl inside the large bowl of the same colour and place each pair on its matching moving tray.

1. Put each small bowl inside the large bowl of the same colour and place each pair on its matching moving tray.
2. Place each small bowl inside the large bowl of the same colour and set each pair on its matching moving tray.
3. Set each smaller bowl inside the larger bowl of matching colour and put each pair on its matching moving tray.
4. Put each small bowl inside the large bowl of the same colour and deliver each pair to its matching delivery tray.
5. Place each smaller bowl inside the larger bowl of matching colour and move each pair onto its matching moving tray.
6. Set each small bowl inside the large bowl of the same colour and place each pair on its matching delivery tray.
7. Put each smaller bowl inside the larger bowl of matching colour and set each pair on its matching tray.
8. Place each small bowl inside the large bowl of the same colour and move each pair onto its matching tray.
9. Set each smaller bowl inside the larger bowl of matching colour and deliver each pair to its matching moving tray.
10. Put each small bowl inside the large bowl of the same colour and transfer each pair onto its matching tray.

## Archived task 42: C-MOVING-CUP-WATER

An empty cup arrives on a conveyor beside a water dispenser and a moving delivery tray. Use the dispenser platform to fill the arriving cup about four-fifths full, stop the water, and deliver the same cup upright inside the tray.

1. Set the conveyor cup on the dispenser platform, fill it about four-fifths full, stop the water, and leave it upright inside the moving tray.
2. Take the cup off the belt and set it on the dispenser platform, then fill it about four-fifths full, stop dispensing, and deliver it upright inside the moving tray.
3. Fill the arriving cup about four-fifths full after setting it on the dispenser platform, shut off the water, and leave the cup upright inside the moving tray.
4. Move the belt cup onto the dispenser platform, fill it about four-fifths full, switch off the dispenser, and set the cup upright inside the moving tray.
5. Place the cup from the conveyor on the dispenser platform, dispense water until it is about four-fifths full, stop the flow, and deliver it upright inside the moving tray.
6. Stand the conveyor cup on the dispenser platform, fill it about four-fifths full, shut off the dispenser, and leave that cup upright inside the moving tray.
7. Transfer the cup from the belt to the dispenser platform, fill it about four-fifths full, stop dispensing, and place it upright inside the passing tray.
8. Use the dispenser platform to fill the cup from the conveyor about four-fifths full, turn off the water, and deliver the cup upright inside the moving tray.
9. Set down the arriving belt cup on the dispenser platform, fill it about four-fifths full, stop the dispenser, and leave it upright inside the passing tray.
10. Bring the conveyor cup to rest on the dispenser platform, fill it about four-fifths full, shut off the water, and set it upright inside the moving delivery tray.

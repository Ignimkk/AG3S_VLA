# B11 — qualitative results (Fig. 4, Conclusion limitations)

Files in this folder:

| file | content |
|---|---|
| `examples_grid.png` (300 dpi), `examples_grid.pdf` | 10 random example frames x (RGB / AG3S target surface / external mask), third-person and wrist view each |
| `examples.csv` | the 10 frames: suite, level, task, init, seed, request, obs index, instruction, external prompt, per-method IoU / precision / recall / ID and the object each method selected |
| `limitations_merged_objects.png` (+ `_candidates.json`) | weak boundary: target and touching object in one region |
| `limitations_wrong_identity.png` (+ `.json`) | wrong initial identity kept for the whole pre-grasp phase |
| `limitations_drawer.png` (+ `.json`) | drawer task: the drawer is never the target |
| `limitations_hold.png` (+ `.json`, all HOLD requests of the Tab. 1 AG3S runs) | the recorded HOLD mechanism (see 3.5: not a narrow approach) |
| `obstacle_field_coverage.csv` | depth-gap check over all 37 AG3S SafeLIBERO collision episodes (see 3.1: no case found) |

Script: `supplyment/tools/b11_figures.py` (CPU only; reads the records only). All runs are the Tab. 1 AG3S-VLA development-workspace runs (seed 7). Request numbers are 0-based policy-call indices within the episode; "obs index" is the environment observation index of that request.

## 1. Fig. 4 provenance

| | row (a) "Touching" | row (b) "Occlusion" |
|---|---|---|
| benchmark | obstacle-free LIBERO, LIBERO-Spatial (Tab. 1 AG3S-VLA LIBERO run) | same |
| task | 5: "pick up the black bowl on the ramekin and place it on the plate" | 8: "pick up the black bowl next to the plate and place it on the plate" |
| initial state / seed | 17 / 7 | 15 / 7 |
| request (0-based) / obs index | 6 / 40 | 11 / 65 |
| grasp state at that request | latched (last request before the first `closing` with a non-empty target region) | closing (target recorded as occluded) |
| episode outcome (AG3S-VLA) | task failure (step budget) | task success |
| AG3S region | the 5 mm voxels the server removed from the collision field for the target at that request, as recorded (includes geometry kept by the object memory): 2,540 voxels | 1,029 voxels (display only: 207 voxels the third-person camera sees through to the table are not drawn) |
| external mask | Grounded-SAM-2 (GDINO base + SAM 2.1 Hiera-L, per-frame mode, top-1 box, prompt "black bowl"), run offline on CPU on the recorded RGB of **this one frame only** (both cameras), lifted with the recorded depth: 985 voxels | same, 335 voxels; no mask found in the third-person view |

**Was the external mask computed per frame?** Only for the shown frame. It was computed once, offline, on that single recorded frame; there is no closed-loop external-mask run on obstacle-free LIBERO (the closed-loop external-segmenter row of Tab. 3 exists for SafeLIBERO only), so no mask history and no object memory are involved on the external side. The AG3S side is the recorded closed-loop server state, which does include its object memory.

A three-row draft of the figure adds (c) "obstacle occlusion": SafeLIBERO-Spatial Level I, task 3 ("pick up the black bowl on the wooden cabinet"), initial state 7, seed 7, request 9 (latched); external mask computed the same way (one frame, offline).

## 2. Example grid: selection rule (fixed before drawing)

- Pool: frames of the main grounding table (`in_main_table = 1` in `ledgers/grounding_frames.csv`: pre-grasp requests with the target visible; 5,907 frames of the 160 SafeLIBERO AG3S-VLA episodes).
- `numpy.random.default_rng(20261117)`; one frame drawn uniformly per suite x level cell in the order Spatial I, Spatial II, Object I, Object II, Goal I, Goal II, Long I, Long II (8 frames); then 2 more frames drawn uniformly from the frames of episodes not yet drawn (10 rows). No frame was replaced after drawing.
- Each panel shows the region exactly as scored for Tab. 4: AG3S = observed pixels whose 5 mm voxel holds a pixel labelled target by AG3S's point representation (scene cloud and target points, nearest point within 12 mm); external mask = observed pixels whose 5 mm voxel holds a Grounded-SAM-2 mask pixel (instruction-noun prompt, per frame, recorded RGB). Robot pixels are excluded from both, as in scoring. The script recomputes every region and asserts that its IoU equals the recorded score.
- White outline = ground-truth target (simulator segmentation; used for scoring only). For two-object Long tasks each method is scored against the goal object it covers more, so both scored objects are outlined.

Result of the draw (mean over the 10 frames): AG3S IoU 0.21, external mask IoU 0.54; AG3S ID correct 4 / 10, external mask 7 / 10. In 3 frames the AG3S region lies on another object (the second black bowl, two SafeLIBERO obstacles) and in 3 frames AG3S has no region on the observed surface (its remembered geometry lies on the table or nowhere). This is a random draw of 10 frames and is not a substitute for Tab. 4 (main-table means: AG3S IoU 0.352, external mask 0.444; see B6). Frame (j) is from the episode of the wrong-identity limitation below.

## 3. Limitation cases

| limitation | episode (SafeLIBERO, seed 7) | record evidence | figure |
|---|---|---|---|
| 3.1 obstacle missing from the field because of missing depth | none found | see 3.1 | none |
| 3.2 weak boundary, objects merged | Spatial L-I task 2, init 8, request 7; Spatial L-I task 2, init 7, request 3 | grounding scores | `limitations_merged_objects.png` |
| 3.3 initial identity wrong and kept | Long L-I task 3, init 26 | grounding scores, collision record | `limitations_wrong_identity.png` |
| 3.4 drawer task | Goal L-I task 3, init 8 | grounding scores, failure classification (B10) | `limitations_drawer.png` |
| 3.5 HOLD in a narrow approach | none found; the recorded HOLD mechanism is shown instead (Long L-I task 2, init 21) | per-request verdicts | `limitations_hold.png` |

### 3.1 Missing depth -> obstacle absent from the field: not found

- How we looked: for every AG3S-VLA SafeLIBERO episode with a collision (37 episodes: 17 Level I, 20 Level II), at the last request before the first collision we took the obstacle's observed surface (its ground-truth-visible pixels in both cameras over all requests up to then, lifted with the recorded depth; the obstacle is static before the collision) and read the server's main collision field (fine ESDF, coarse ESDF outside the fine window) at those points (`obstacle_field_coverage.csv`).
- Result: the obstacle was observed in all 37 episodes and 76–99 % of its observed surface lies in the collision field (median 93 %). In the 6 Level I collisions classified as "robot contact with planned clearance >= 0" (2) or "no robot contact found" (4) in the Sec. 4.4 contact replay — the cases where an unseen surface would show up — the obstacle is also in the field (76–95 %). The recorded simulator depth has no invalid pixels (100 % valid in both cameras at every checked request).
- What the records show instead (Sec. 4.4 L-I contact replay): hand/finger contacts where the contact links were exempted from the obstacle check (10 of 17), arm links 5/6 with negative planned clearance (3), no robot contact (2), gap-boundary cases (2). None is attributable to a depth gap. A missing-depth case would need real-sensor data (not in the development workspace).
- Related depth effect that does exist: a camera that contributes no voxels makes the field "degraded" and triggers HOLD (3.5).

### 3.2 Weak boundary, objects merged

- Rule: main-table AG3S frames with touching = 1 (target within 5 mm of another object, visible surfaces) and soft precision in [0.2, 0.8] (a region holding both the target and another object), ascending precision; keep frames whose largest non-target instance in the region is a visible or contact neighbour of the target (support surfaces excluded), one per episode, first two.
- Rarity: only 10 of the 1,616 touching frames have AG3S precision in [0.2, 0.8]; when AG3S selects the right object in a touching frame its precision is at least 0.53 (median 0.99). The frequent touching-frame error of AG3S is a wrong object (ID wrong in 1,096 of 1,616), not a merged region.
- Shown: the bowl on the stove ("pick up the black bowl on the stove", task 2). Region pixels: 55 % bowl / 45 % stove (init 8, request 7, IoU 0.13) and 72 % / 28 % (init 7, request 3, IoU 0.70).
- One-line caption on the figure: "Weak boundary: the AG3S target surface covers the target and the object it touches as one region."

### 3.3 Initial identity wrong and kept

- Rule: the AG3S episode with the longest run of ID-wrong main-table frames starting at its first frame (ties: more frames).
- Long L-I task 3, init 26, "put the white mug on the plate and put the chocolate pudding to the right of the plate": from request 0 to the end of the pre-grasp phase (110 frames) the selected object is the SafeLIBERO obstacle `moka_pot_small_obstacle_1` in 107 frames; the ID is never correct.
- Consequence in the record: task failure, collision with that obstacle before the grasp (displacement 104 mm), first contact by the right finger, a contact link that was exempted near the selected "target" (Sec. 4.4 contact classification A+C); B10 cause "wrong target".
- Figure frames: requests 0, 36, 73, 109. Caption on the figure: "Wrong initial identity kept: from the first request on, AG3S selects moka_pot_small_obstacle_1 instead of a task object (107 of 110 pre-grasp frames; never corrected)."

### 3.4 Drawer task

- Rule: SafeLIBERO-Goal L-I task 3 ("open the top drawer and put the bowl inside"), the episode with the lowest AG3S ID accuracy over its main-table frames (ties: more frames).
- Init 8: the selected object is `plate_1` in 30 and `wine_rack_1` in 21 of 52 pre-grasp frames; the cabinet/drawer is selected in 0. Task failure (step budget), nothing grasped, no collision; B10 cause "wrong target". The grounding scorer uses the bowl as the target of this instruction, so the white outline marks the bowl.
- Across the development records the drawer tasks fail in the same way (B2: LIBERO-Goal task 0 5 / 5 wrong target; LIBERO-Spatial task 4 5 / 5 blocked by the drawer that contains the bowl; SafeLIBERO-Goal L-I task 3 4 / 5 wrong target). B2 has two more drawer example strips.
- Caption on the figure: "Drawer task: the drawer (cabinet) is never selected as the target; AG3S selects plate_1 30, wine_rack_1 21 of 52 pre-grasp frames."

### 3.5 HOLD in a narrow approach: not found; recorded HOLD mechanism shown

- How we looked: all 17,654 requests of the 12 Tab. 1 AG3S-VLA runs (SafeLIBERO 8 cells, LIBERO 4 suites). 214 requests are HOLD, in 11 episodes (`limitations_hold.json`). 194 of them (10 episodes) carry the verdict "geometry not certified" with the reason `esdf_dead_camera`: one camera (always the wrist camera) contributed no voxels to the field in that frame, so the field is marked degraded and the request is held. The other 20 (LIBERO-Goal task 9, init 15) follow an empty-hand detach after which no target is admissible. No HOLD in the records is caused by the optimizer failing to find a clear path in a narrow approach; a narrow-approach HOLD figure would need a new run.
- Contact-sheet check of the first HOLD request of every HOLD episode: in each the wrist camera looks at walls, the floor beyond the table, or the robot's own arm (the hand is raised or tilted), not into a narrow gap.
- Shown: Long L-I task 2, init 21 ("put the white mug on the left plate and put the yellow and white mug on the right plate"), the SafeLIBERO episode with the most such HOLDs: from request 80 (gripper closing) to the end of the episode (request 109) all 30 requests are HOLD; the episode ends at the step budget (B10 cause "wrong target"; no collision). Frames: request 79 (executed), 80 (first HOLD), 109 (last).
- Caption on the figure: "HOLD as recorded: the wrist camera sees only space outside the workspace (no voxels), the field is marked degraded and every request is held (30 requests, to the end of the episode)."

## 4. Notes

- The C3 videos (wrong identity, drawer, HOLD) are made separately; the episodes here were chosen by the rules above and may differ.
- Images: 256 x 256 simulator renders, shown upright (policy orientation). PNG text chunks and PDF document info are empty.

## 5. Selected example grid (AG3S strengths; not random)

Files: `examples_selected_grid.png` (300 dpi), `examples_selected_grid.pdf`, `examples_selected.csv` (same columns as `examples.csv`; `draw` = the step that drew the row, `ext_region_empty` = 1 if the external mask has no region on the observed surface). Same panels, colours and scoring as the random grid (section 2); each score box also gives the precision (P).

**These examples are selected; the random sample is in `examples_grid`.** They show the two measured strengths of Tab. 4 (B6): higher precision (AG3S 0.737 vs external mask 0.545) and fewer identity switches in occlusion intervals (0.281 vs 0.562). They are not representative of Tab. 4 means (AG3S IoU 0.352 vs 0.444 there).

Selection rule (fixed before drawing; applied as written, nothing relaxed):

- Candidates: main-table frames (`in_main_table = 1`) with AG3S `id_correct = 1` and AG3S `precision >= 0.8`, whose external-mask frame (same request) has `precision < 0.5` or `id_correct = 0` (another object selected; an empty external region also has `id_correct = 0`).
- Situation mix: at least 2 rows each with `similar_object_visible = 1`, `touching = 1`, `occluded = 1` (robot occlusion).
- Draw: `numpy.random.default_rng(20261117)` over the candidates sorted by (cell, task, init, request). For each situation in the order similar object, touching, occluded: draw uniformly from the candidates with that flag until the drawn rows hold at least 2 frames with it. Then draw uniformly from all candidates up to 10 rows. Every draw is only from frames whose episode is not yet drawn and whose suite x level cell holds fewer than 2 drawn rows. No frame was replaced after drawing.

Candidates: 1,205 frames of 126 episodes (of 5,907 main-table frames; 2,711 have AG3S ID correct and precision >= 0.8). With a similar object visible 172, touching 148, robot-occluded 486, so no situation was short. External side: 373 candidates with the right object but precision < 0.5, 832 with ID wrong (168 of them with no external region).

Draw result: rows (a), (b) were drawn for "similar object", (c) for "touching" (the occlusion quota was already met by (a)-(c)), (d)-(j) were filled. The 10 rows hold 3 similar-object, 2 touching and 7 robot-occluded frames, in 7 of the 8 cells (none from Object L-I) (Spatial L-I 2, Spatial L-II 1, Object L-II 1, Goal L-I 1, Goal L-II 1, Long L-I 2, Long L-II 2).

| mean over the 10 shown frames | AG3S | external mask |
|---|---|---|
| IoU | 0.555 | 0.167 |
| precision | 0.955 | 0.221 (9 frames; row (e) has no region) |
| recall | 0.581 | 0.368 |
| ID correct | 10 / 10 | 3 / 10 |

What the external mask selects in the shown frames: the other black bowl (a, b), the cabinet the bowl sits on (c), the tomato sauce instead of the alphabet soup (d), a SafeLIBERO obstacle mug instead of the cream cheese (h), the plate (j), nothing (e); in (f), (g), (i) it holds the right object but more than half of its region lies on other objects (precision 0.38-0.46). AG3S recall stays below 1 in most rows (median about 0.5): its region covers part of the target, not all of it.

Reproducibility check of the random grid: the figure option for this grid leaves the random grid unchanged (the script before and after the change gives byte-identical PNG, PDF and CSV). The stored `examples_grid.png` / `.pdf` were drawn before a later layout edit of the script, so a fresh redraw differs from them in row spacing only (rows 5 px shorter; same frames, same CSV).

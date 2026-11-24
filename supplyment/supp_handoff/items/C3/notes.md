# C3 — failure cases of AG3S-VLA (videos)

Three of the limitation cases listed for B11, each from a recorded episode of the main evaluation (nothing was re-run).

## Selection rule (fixed before rendering)

Pool: the 129 AG3S-VLA task failures of the main evaluation (SafeLIBERO 160 + obstacle-free LIBERO 200 episodes,
policy seed 7), with their automatic primary cause (B10). Per category, the candidate list is sorted by
(suite, level, task, init) and shuffled with `random.Random(20261117)`; the first candidate is rendered and kept if the
cause is visible in the video, otherwise the next one is taken.

- (a) **Wrong identity kept from the start**: primary cause "wrong target", drawer tasks excluded (they form (b)), and in
  every pre-grasp request that carries target points the object owning most of them is the same object, which is not
  the task object (simulator ground truth, used only for labelling). 2 candidates.
- (b) **Drawer task**: AG3S-VLA failures of LIBERO-Goal task 0 ("open the middle drawer of the cabinet") and
  LIBERO-Spatial task 4 (bowl in the top drawer). 10 candidates.
- (c) **Long HOLD**: primary cause "persistent HOLD" (≥ 10 HOLD requests with verdict "geometry not certified");
  all 6 also end with the step budget reached while in HOLD. 6 candidates.

A side-by-side π0.5 alone panel (same initial state and seed) is added only when π0.5 alone succeeded there.

Outcome of the rule: (a) and (b) kept their first candidate. (c): the first candidate shows the long HOLD clearly but
not at a narrow approach (see below). All 6 candidates were inspected at the HOLD frames, together with 3 of the 5
other AG3S-VLA episodes that end in HOLD (the remaining 2 have only 7 and 3 HOLD requests). In none is the hand held
in a narrow gap next to the target: during the long HOLD the arm is raised or stretched out, and in some the target
object had already been knocked over. The closest case is SafeLIBERO-Goal L-II task 1 init 6: the hand is held above
the cabinet top, but the bowl has already been dropped there, and its primary cause is "wrong target". The first
candidate is therefore kept.

## Videos

| file | benchmark | suite | level | task | init | seed | instruction | AG3S-VLA | π0.5 alone (same init) | panels | length |
|---|---|---|---|---|---|---|---|---|---|---|---|
| C3_wrong_identity.mp4 | SafeLIBERO | Spatial | I | 1 | 8 | 7 | pick up the black bowl on the ramekin and place it on the plate | task failure (step limit), collision (milk carton, at 25.9 s) | task failure, collision | AG3S-VLA only | 30.1 s |
| C3_drawer.mp4 | LIBERO (no obstacle) | Spatial | — | 4 | 17 | 7 | pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate | task failure (step limit), never grasped | task success at 11.9 s | π0.5 alone \| AG3S-VLA | 22.1 s |
| C3_hold.mp4 | LIBERO (no obstacle) | LIBERO-10 | — | 9 | 17 | 7 | put the yellow and white mug in the microwave and close it | task failure (step limit), never grasped | task success at 22.6 s | π0.5 alone \| AG3S-VLA | 52.1 s |

Step budgets (policy steps): SafeLIBERO-Spatial 300, LIBERO-Spatial 220, LIBERO-10 520. Times are video time (one frame per policy step, 10 fps). The simulator settling steps are skipped.

### Failure cause (from the recorded requests)

- **C3_wrong_identity**: two black bowls are on the table. In all 12 pre-grasp requests the target points belong to
  the second bowl, which sits on the cookie box. The task bowl is on the ramekin, behind the milk carton, and is never
  selected. The selected bowl is grasped at 6.0 s and is still held at the step limit. The collision is a contact
  with the SafeLIBERO obstacle (milk carton, 27 mm displacement) while the arm carries the wrong bowl.
- **C3_drawer**: the selected target is the plate for the first 13 requests with a target (2.0–8.5 s), then the bowl
  in the drawer. The drawer and cabinet are not a target, so they stay obstacles. The safety layer corrects the
  policy's chunk in 34 of 44 requests, and the cabinet (drawer) is the nearest obstacle in 28 of them (the bowl
  itself in 6). The hand stays above the bowl and never grasps it. Automatic cause: "blocked by the target's
  support / container".
- **C3_hold**: the target is the correct mug in every request that has target points. The mug is never grasped.
  From 38.0 s to the end (the last 28 requests) every request is HOLD with the verdict "geometry not certified".
  The executed action is zero from then on: the arm coasts about 4 cm and stops, stretched over the microwave with
  the hand out of the camera view. Automatic cause: "persistent HOLD". **This is not a "HOLD in a narrow approach"**:
  when the HOLD starts, the hand is 0.64 m from the mug (simulator ground truth) and above the microwave.

## Overlay

Same as C2 (see C2 notes): green = target surface of the most recent request (target points projected into the
camera; kept in object memory while occluded), magenta = held-object spheres (while the grasp state is `held`),
top band = recorded `stage`, `grasp` state and request result (pass / corrected / HOLD). The end-of-episode tag shows
task success / failure. On SafeLIBERO it also shows collision / no collision. Obstacle-free LIBERO has no collision
monitor, so only the task result is shown.

Captions (yellow, under the frame) state the cause. Every statement comes from the recorded requests, the recorded
actions or the automatic cause analysis. Object names and positions come from simulator ground truth, which is used
only for labelling, never by the system.

Format: agentview 256×256 per step, upscaled ×2 (bicubic). 10 fps, H.264 (libx264, CRF 20, yuv420p), no audio,
container metadata and encoder SEI removed. Single-panel video 820×696 (the panel centred), two-panel videos
1032×696.

## Other limitation cases (not rendered)

- **Obstacle missing because of missing depth**: not found. In simulation the depth is the simulator's rendered
  z-depth, so it has no holes (0 invalid pixels in the checked episode). The automatic failure analysis has no class
  for it either. The closest class is "blocked by the robot's own points left in the distance field" (7 failures), an
  extra-geometry error, not a missing obstacle.
- **Objects merged by a weak boundary**: candidates exist but were not verified visually. In the recorded requests
  of the 129 failures, 580 of 6,812 pre-grasp requests with target points have ≥ 20 % of their target points on a
  second object (owner by ground-truth proximity), and 29 episodes have ≥ 5 such requests. Examples: SafeLIBERO-Long
  L-I task 2 init 25, where the target spans the mug and the yellow-book obstacle in 47 of 90 requests, and LIBERO-10
  task 3 init 18 (cabinet + wine rack, 69 of 91). Whether the point sets are truly merged or only touch at the
  boundary was not checked.

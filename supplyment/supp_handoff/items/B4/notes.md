# B4 — real robot (Sec. 4.1, 4.2, Fig. 3): setup part

Scope: everything that does not depend on the new real-robot shoot (2026-11-21). Trial-level data (L5, per-cell collision-free counts, failure causes) is listed under "Pending" at the end.

Files: `../../config/rby1_real_ag3s.json` (AG3S server, every flag with its launcher line and resolved values), `../../config/rby1_real_pi05.json` (π0.5-alone server and client).

Provenance tags: **[measured]** read from a log, dataset file or calibration result of a past run; **[config]** read from a launcher, training config or parser default; **[document]** stated in a development document, not re-measured. "differs from manuscript" marks every disagreement with the paper or with the appendix values we were sent ("delivered values").

## 0. Summary of mismatches with the manuscript

| # | Manuscript / delivered value | Development records | Tag |
|---|---|---|---|
| M1 | Demonstrations: block about 100, cup about 500 (delivered values) | block **64** episodes (13,135 frames), cup **12** episodes (2,490 frames), of which **11** are used for training (1 held out) | [measured] |
| M2 | Attention head and stage probe re-selected on the real checkpoints (delivered values); attention is read from action queries of one action-expert head (Sec. 3.2, 4.1) | Cell `noun_target:L10H7` carried over from an earlier RB-Y1 simulation checkpoint, not re-selected. It is the prefix (VLM) attention row of the prompt's target-noun token, not an action-query map. Stage comes from the grasp latch; the loaded probe (`kv_L4_v1`, earlier simulation policy) does not feed the gate | [config] + [measured] |
| M3 | Conclusion: "the larger margin used for real depth" | Obstacle margin 10 mm, the same value as the Panda simulation configuration. No separate real-depth margin exists in the launcher | [config] |
| M4 | Sec. 3.1: arm links, contact links and held object are constrained, same representation for Panda and RB-Y1 | RB-Y1 constrains palms and fingers only (`--links gripper`, 568 spheres); no arm-link spheres. Held object is a body cover, not a point model (see A1) | [config] + [measured] |
| M5 | Fig. 3: carried object clears the obstacle "with AG3S-VLA" on the robot | The avoidance trajectory in the Fig. 3 source data on record is an **offline replay** of recorded π0.5 chunks through a task-specific lift rule (box-lift arc, `demo_avoid`), labelled "AG3S + arc". The replay does not call the AG3S server. The collision trajectories are recorded π0.5-alone rollouts (block, cup; one cup trial) | [measured] (figure script) |
| M6 | Sec. 4.1: "Each task uses a policy fine-tuned on obstacle-free demonstrations" | Cup data: all 12 episodes use one layout (same target cup, `cup_3`). Whether other objects (other cups) were on the table is not recorded in the manifest. Block data: one scene (3 sessions on one day) | [measured] |
| M7 | Sec. 3.5: refined chunk is checked over all its waypoints | Server certifies the first 8 of 16 planned rows (rows 9–16 are look-ahead only). The client executes 8 steps per AG3S request [measured]; the recorded π0.5-alone rollouts executed 10 steps per request | [config] + [measured] |
| M9 | Sec. 3.5: "A chunk whose predicted motion passes the clearance check is executed unchanged" | On the RB-Y1 launcher `--passthrough-when-clear` is off, so every chunk goes through the optimizer (the Panda configuration has it on) | [config] |
| M8 | Sec. 4.2: 80 scored trials | No trial records on the development side (lost in a server move); re-shoot 2026-11-21 | — |

## 1. Robot and hardware

| Item | Value | Tag / source |
|---|---|---|
| Robot | RB-Y1 (Model A v1.2): wheeled base (2 wheels), 6-DoF torso, two 7-DoF arms, 2-DoF head, one gripper per arm | [config] SDK joint order in `obs_bridge.py` (`JOINTS24_SDK`); [document] training config comment, calibration file (robot URDF export v1.2) |
| Arm used | right arm + right gripper only; left arm held at a constant pose, left gripper not commanded | [config] client `pi05_client.py`, training config comment |
| Fixed posture | torso [0, 45, −90, 55, 0, 0] deg, head [0, −40] deg (camera calibration valid only in this posture) | [measured] calibration v4 `head_fixed_pose` |
| Inference host | one H200 GPU on a remote server; robot PC sends observations over a websocket tunnel (no GPU on the robot) | [document] `REAL_ROBOT_INFERENCE_KO.md` §1 |
| Gripper stroke used by AG3S | max opening 71.5 mm (robot model) | [measured] server log |

## 2. Cameras

| Camera | Model | Policy input | AG3S depth | Tag / source |
|---|---|---|---|---|
| head | ZED stereo (model variant not recorded) | `cam_high` = left eye: 2560×720 side-by-side at 15 fps → left 1280×720 → crop x∈[160,1120) → 640×480 | stereo depth computed on the server side: rectify → SGBM (scale 0.5) → undistorted pinhole with the policy-crop intrinsics | [document] + [measured] bridge log |
| left wrist | RealSense D435i | `cam_left_wrist`, color 640×480 | depth aligned to color, 640×480, depth scale ×1.0172 | [measured] calibration v4 |
| right wrist | RealSense D435i | `cam_right_wrist`, color 640×480 | depth aligned to color, 640×480, depth scale ×0.9941 | [measured] calibration v4 |

- Policy images are resized to 224×224 with letterbox padding (`resize_with_pad`) on the client, as in training. AG3S places each depth image on a 640×640 canvas (80 px empty top and bottom, cy + 80) so that depth pixels align with the 16×16 attention grid of the letterboxed policy image. [config] `obs_bridge.py`
- The head image fed to the policy keeps lens distortion (k1 = −0.17); the depth is undistorted, so attention is slightly misaligned near the image border. [document] `SERVER_CONTRACT_KO.md` §4.2
- All three cameras feed both the policy and AG3S. The head depth is dropped from a request if torso or head deviate more than 1° from the calibration posture. [config] `obs_bridge.py:135-136`
- Workspace crop for depth: x 0.15–1.3 m, y −0.8–0.8 m, z 0.65–1.6 m in the robot base frame; depth kept for z 0.2–2.5 m. [config] `obs_bridge.py:134,139`
- Calibration (v4, 2026-11-15): hand-eye bundle adjustment on one fixed checkerboard, factory intrinsics. Board reprojection median: right wrist 5.4 px, left wrist 6.1 px, head 0.19 px. Table-plane offset of wrist depth, median: −0.2 mm (right), −0.05 mm (left). Wrist depth scale corrected from a table-plane fit at 0.2–0.8 m. [measured] calibration file

## 3. Control and action space

| Item | Value | Tag / source |
|---|---|---|
| Policy output | chunk of 50 × 16: [left arm 7, left gripper, right arm 7, right gripper]; arms are absolute joint positions (rad; the model is trained on joint deltas relative to the state and the server converts back), grippers 0 = closed, 1 = open | [config] training config `use_delta_joint_actions=True`, `REAL_ROBOT_INFERENCE_KO.md` §1.2 |
| Control rate | 15 Hz joint position targets (data recorded at 15 fps) | [measured] dataset `fps = 15`; [config] TrajOpt `control_hz = 15` |
| Execution | synchronous: observe → request → execute the first N steps → observe; the robot holds its last target during inference | [config] client |
| Steps per request | AG3S: 8 (= certified rows) [measured, bridge log of the 2026-11-15 sessions]. π0.5 alone: 10 in all recorded rollouts [measured]. Value for the shoot: open question Q3 | |
| Client safety | per-step joint change clipped at 0.05 rad (0.75 rad/s); stop if the first target is > 0.25 rad from the current pose | [config] client defaults |
| Speed factor | recorded π0.5-alone rollouts: 3 of 4 at half speed (`--slow 2`), 1 at full speed | [measured] client `summary.json` |
| AG3S refinement | joint-space SQP over the 14 arm joints (torso fixed at the measured value, grippers passed through), OSQP; 3 iterations, 50 ms budget; plan 16 rows, certify 8 | [config] parser-resolved TrajOpt config |
| Request round trip (π0.5 alone, tunnel) | median 210–238 ms in the recorded rollouts | [measured] client `summary.json` |
| AG3S server time per request | median 676 ms, 10th–90th percentile 200–925 ms (320 requests of the 2026-11-15 development sessions, first-request warm-ups > 5 s excluded; bridge-to-server only, tunnel not included). Not a protocol measurement | [measured] bridge log `upstream_ms` |

## 4. Policy checkpoints and fine-tuning data

| | block | cup |
|---|---|---|
| Training config | `pi05_rby1_real_red_block_16d_lora` | `pi05_rby1_real_basket_16d_lora` |
| Start weights | π0.5 base (`pi05_base`), not the simulation checkpoint | same |
| Fine-tuning | LoRA (PaliGemma 2B LoRA, action expert 300M LoRA), batch 32, cosine LR (warm-up 1,000, peak 5e-5, decay to 5e-6), **20,000** steps | LoRA, batch 32, cosine LR (warm-up 150, peak 5e-5, decay to 5e-6), **2,500** steps |
| Checkpoint served | step 19999 (final) | step 2499 (final) |
| Final training loss | 0.0014 [document, training log summary] | 0.0051 at step 2400 [measured, training console log] |
| Instruction | "Pick up the red block and place it in the basket" | "Pick up the right cup and place it in the basket" |
| Demonstrations | **64** episodes, 13,135 frames, 15 fps; length 147–270 frames (median 201); master-arm teleoperation, right arm; 3 sessions on one day; 11 source episodes excluded (8 from a first session, 3 that start from the ready posture) | **12** episodes, 2,490 frames, 15 fps; **11** used for training (2,309 frames), episode 11 held out for an offline check; one layout, target `cup_3` |
| Held-out check (cup) | — | right-arm action MAE on the held-out episode 0.038 rad at step 2499 (0.044 at step 500) [measured, checkpoint sweep] |

- **differs from manuscript (M1):** the delivered values say about 100 (block) and about 500 (cup) demonstrations.
- Both tasks place the object into a basket ("bin" in the manuscript).
- Sources: `third_party/openpi/src/openpi/training/config.py:1185-1311`; dataset `meta/info.json`, `meta/episodes.jsonl`, `conversion_manifest.json`.

## 5. AG3S configuration on the real RB-Y1 and differences from the Panda

The full flag list with launcher lines is in `config/rby1_real_ag3s.json`. Main values [config, cross-checked against the startup log of the last real server run, 2026-11-15]:

| Item | RB-Y1 real | Panda (SafeLIBERO / LIBERO) |
|---|---|---|
| Server path | `--robot rby1` (16-D joint actions, joint-space SQP) | `--robot panda` (EE-delta actions, action-space QP or joint SQP) |
| Chunk / planned / certified rows / rate | 50 / 16 / 8 / 15 Hz | 10 / 10 / 5 / 20 Hz |
| Attention | `noun_target:L10H7` (target-noun row of the prefix attention), noun rule `libero` | action query, `last:L8H2` |
| Target extent | depth-continuous attention surface (`--target-extent attention-surface --surface-no-ball`), keep-last, hold during grasp, hull fill, 10 mm contact allowance | attention seed + ownership ball (`ball-owned`, 3 voxels) |
| Stage | grasp latch (`--subtask-from-latch`) | grasp latch (`--subtask-from-latch`) |
| Constraint spheres | palms + fingers of both hands, 568 spheres (606 minus 38 right-fingertip spheres trimmed to the real finger length) | arm links + hand (`--links arms`) |
| Self-filter | 623 spheres incl. 10 measured real-hand capsules (bracket, wrist camera, longer left fingers) | robot model |
| Held object | body cover, cap 10 mm | surface point shell (20 mm spacing) |
| Fields | cuRobo TSDF/ESDF, coarse 20 mm + fine 5 mm, TSDF 5 mm | same |
| Margins | ESDF 0, obstacle 10 mm, palm shell 5 mm, neighbour contact 20 mm (fingers) / 10 mm (palm) pre-grasp | ESDF 0, obstacle 10 mm, palm shell 5 mm, destination 0 mm |
| Final check tolerance | 0.1 mm (parser default) | 100 mm (`--violation-tolerance-mm 100`) |
| Pass-through of clear chunks | not enabled (`--passthrough-when-clear` absent) | enabled |
| Contact authorization | right hand (`ee_right`, `ee_finger_r1/r2`), sent by the bridge as `active_manipulators = ["right"]` | the grasping hand |
| Target / destination pinning (real only) | `--latched-identity-hold`, `--destination-after-held`, `--destination-held-leader`, `--latch-reach-*`, `--latch-carry-from-closing`, `--latch-revoke-chunks 0` | `--latched-identity-hold`, `--destination-after-held`, `--destination-held-leader` |

- **differs from manuscript (M3):** no larger margin for real depth.
- **differs from manuscript (M4):** no arm-link spheres on the RB-Y1.
- **differs from manuscript (M7, M9):** the "all waypoints" final check covers the 8 certified rows; pass-through is disabled, so every RB-Y1 chunk goes through the optimizer.
- `--target-exclusion ball-owned` is on the command line but inactive together with `--target-extent attention-surface --surface-no-ball` (launcher comment, line 99).
- The six real AG3S server runs on record (2026-11-15) are development tests: five in shadow mode (the robot executes the policy chunk, AG3S only judges) and one in closed-loop mode on the block task. They are not evaluation trials.

## 6. Matching the initial layout between methods (protocol for the shoot)

[document] work plan for the shoot:

- Object and obstacle positions are fixed with tape marks on the table. In each layout the π0.5-alone trial is run first, then AG3S, without moving the marks.
- One photo of each layout is taken before the trials and kept with the trial sheet (layout id per trial).
- The robot starts every trial from the same start pose (mean first-frame pose of the task's training data, reached by an 8 s move before the policy starts). [config] client `rby1_real_spec.py`, [document] `REAL_ROBOT_INFERENCE_KO.md` §9.2
- The trial sheet records every attempted trial (success and failure) with task, setting (carry path / beside target), method, layout id, success, collision judged from video, failure cause and collision time.

## 7. Fig. 3 source

- The figure data on record (`traj_side_view`, side view of the held object's lowest point over the obstacle) uses two recorded π0.5-alone rollouts that collided (block; cup, the only cup trial) and an avoidance curve from an offline replay (recorded chunks, a box-lift rule, client step limit 0.05 rad/step). **differs from manuscript (M5).**
- Obstacle in those rollouts: stacked cups (17 cm; single cup 13 cm), bin height 10 cm, positions from the head image and calibration. [measured] figure script
- A Fig. 3 trajectory from a real AG3S trial can only come from the 2026-11-21 shoot.

## 8. Not recorded (open)

- ZED model variant; D435i firmware and exposure settings.
- Obstacle objects and their positions for the paper's two settings (carry path, beside target).
- Whether the cup demonstrations had other cups on the table (manifest has target and layout id only).
- AG3S serving for the cup task: the launcher fixes the block config; no AG3S run with the cup checkpoint is on record, and the target-noun lookup for "right cup" has not been checked.
- Speed factor and steps per request to be used by both methods in the shoot.

## 9. Pending: trial-level records come from the 2026-11-21 shoot

Not in this item yet, filled after the shoot:

- L5 `real_trials.csv`: one row per attempted trial (task, setting, method, layout id, trial number, task success, collision from video, failure cause, collision time, video file name). Only trials actually run will be listed.
- Per-cell collision-free counts and safe-success counts (manuscript: 9/20, 12/20, 8/20, 6/20; 64/80 collision-free; 35/80 safe), and the cause breakdown of collision-free failures. The manuscript values have no trial records on the development side.
- Layout photos (one per layout) and the server logs of the AG3S runs (refined vs. reference chunk, HOLD reasons) for the trial rows.
- Fig. 3 data from a real AG3S trial in the carry-path setting, if one succeeds.

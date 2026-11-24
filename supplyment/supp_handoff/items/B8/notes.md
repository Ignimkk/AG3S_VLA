# B8 — Baseline implementations (Sec. 4.1)

Scope: the four safety-layer rows of the lower block of Tab. 1 (AEGIS, AEGIS GT, Multi-link CBF\*, KNOWS\*) on SafeLIBERO / LIBERO with the Panda. Sources: the baseline code as frozen after the port-validation runs (later changes are additive and off by default), its run manifests, and the development records of each fix.

## 0. Status of the Tab. 1 baseline values

| question | answer |
|---|---|
| Closed-loop runs of AEGIS, AEGIS GT, Multi-link CBF\*, KNOWS\* on the evaluation episodes of Tab. 1 | **None in the development records.** It was decided not to run them |
| Source of the submitted Tab. 1 values for these four rows (SafeLIBERO and LIBERO columns) | **Not in the development records.** No development file contains these numbers. In the development copy of the manuscript these rows held different numbers, marked as projected (not measured) |
| Closed-loop baseline records that do exist | (a) port-validation runs on initial states 15–18 (§6), used to check and fix the ports; (b) the run-time episodes of AEGIS and KNOWS\* (32 per method, §7) |

The rest of this file describes the implementations that would produce such rows, and the harness they share with AG3S.

## 1. One harness for every method

| item | AG3S | π0.5 alone | AEGIS / AEGIS GT / Multi-link CBF\* / KNOWS\* |
|---|---|---|---|
| simulator client | the SafeLIBERO client of this project | same program | same program, unmodified by the baseline work. GT variants add one flag that also sends the simulator's obstacle names / geometry to the server |
| step budget | `main_aegis` (official `main_aegis.py`): 300 policy steps (Long 550) + 20 wait steps | same | same (passed explicitly by every baseline queue) |
| collision | computed **in the client**, independent of the method: the active obstacle is the first joint whose name contains `obstacle` with z > 0 and \|x\|, \|y\| < 0.5 m after the wait; collided when Σ\|Δpos\| > 1 mm from its post-wait position. Same rule and constants as the official `main_aegis.py` | same | same |
| success | `done` returned by `env.step()` (official example); safe success = success ∧ not collided | same | same |
| policy | `pi05_libero` checkpoint, 10-row end-effector-delta chunk; client executes rows 0–4, new request every 5 steps | same; the server path is the AG3S server with the safety layer off | same checkpoint and chunk interface; the method edits the chunk before it is returned |
| seed | policy seed = 100000·seed + 1000·task + initial state, seed 7 | same | same |
| hold | client executes zero arm delta with the last gripper command for the rows of a held chunk | — | never: the client reads the server's hold flag only for the AG3S server |

Check on the run records: the client argument list of an AG3S Tab. 1 run and of the AEGIS and KNOWS\* run-time runs differ only in run directory, port and initial-state list (each run manifest stores the exact argument list).

## 2. AEGIS (VLSA)

Official code: VLSA / AEGIS public repository (THU-RCSCT/vlsa-aegis), commit `2457feed5968ae803926e178c8ce8243b9ecdcf9`, MIT, not modified.

| part | how it is used |
|---|---|
| barrier helpers (`compute_h_ij`, `compute_h_coeffs_3d`, `vector_hat`, `project_matrix`, `mvee_cvxpy`, `fit_ellipse`) | imported unchanged from the official `utils.py` |
| end-effector ellipsoid | ported: centre = EE + R·(0, 0, −0.08) m, semi-axes (0.06, 0.12, 0.11) m; (0.06, 0.12, 0.20) m when the instruction contains "orange juice", "milk" or "alphabet soup" |
| obstacle ellipsoid | ported: MVEE fitted once per episode at the first request, then rigid |
| CBF-QP | ported: u_ref = [5·Rᵀa_xyz, 5·a_rot, 10·μ], W = diag(1/25 ×6, 1 ×3), row 0.2·a_v·u_v + 0.2·a_w·u_w + a_z·u_z + 10·h ≥ 0, z update dt = 0.05; cvxpy + OSQP |
| main loop and evaluator | **not used**: the filter runs inside our harness (§1) |

Changed settings:

| setting | official | ours |
|---|---|---|
| obstacle naming | GLM-4.5V (paid API), once per episode, official prompt with a fixed candidate list | **Qwen2.5-VL-7B-Instruct** (local, open weights), same prompt text verbatim, same candidate list, greedy decoding, ≤ 24 new tokens, no thinking mode; once per episode at the first request. Closest open model available in the installed library version |
| detector | Grounding DINO | Grounding DINO Swin-T (`grounding-dino-tiny`), box / text thresholds 0.35 / 0.25 |
| cameras | agent view + back view, 1024 px | head (agent) camera 256 px for detection; head + wrist depth from the benchmark wire |
| point-cloud crop | workspace box, 80 % nearest to centroid, DBSCAN | 80 % trim and DBSCAN kept; workspace box replaced by a depth trim: robot points (robot collision spheres + 2 cm) and robot base removed, support plane and points > 0.58 m above it removed, the 26-connected component (1 cm grid) under the central 40 % of the box kept, range 2–98 percentile |
| filtering rate | every env step on the measured EE pose | once per request on the 10-row chunk; rows k > 0 use a predicted EE pose (0.0115 m and 0.115 rad per action unit per step); rows 0–4 executed. Same for all filter baselines |
| infeasible QP | error, episode ends | nominal action returned, logged (0 QP failures in the port check of the pilot runs) |
| rows already satisfied | OSQP solution | nominal action returned bit-exact |
| obstacles per episode | one | one row per named obstacle (one name per episode in practice) |

**AEGIS GT** (privileged): the name step is replaced by the simulator's active-obstacle name(s), mapped to the official candidate-list wording (e.g. "milk" → "red milk carton", "wine bottle" → "black wine bottle", "yellow book" → "yellow rectangular book"). Detection, crop, fit and CBF-QP are the same as AEGIS. Only the name is privileged; the obstacle geometry is still perceived.

## 3. Multi-link CBF\*

No public code (the paper links a project page only); implemented from the arXiv v1 text.

| paper | ours |
|---|---|
| QP: min ‖u − u_nom‖²_W + ‖ż − ż_nom‖²_Wz s.t. a^u_k G_k u + a^z_k ż_k + α h_k ≥ 0 | same; W = I₆/25, W_z = I₃, α = 10, OSQP via cvxpy |
| guarded bodies (SO-101): gripper, wrist, 3 forearm ellipsoids | Panda: gripper (hand + fingers), wrist (links 6–7), link 5 split into 3 ellipsoids; each the MVEE of the robot's collision-sphere model, refit at the first action of each request |
| h, a^u, a^z: AEGIS rotating-hyperplane barrier | official AEGIS `compute_h_coeffs_3d`, mapped to the base frame |
| G_k = J_k J_ee⁺ | Jacobians by central finite differences of the robot model, damped pseudo-inverse λ = 1e-3 |
| u_nom scale (not given) | u = 5·a[:6] (AEGIS scale) |
| ż_nom "inherited from AEGIS" | 10·∂h/∂z, dt = 0.05 |
| hazard: Qwen3-VL names it, Grounding DINO, depth crop, MVEE | same perception path as our AEGIS, including the naming step (Qwen2.5-VL-7B with the official AEGIS prompt) |
| moving hazards: optical-flow tracking | **omitted** (SafeLIBERO obstacles are static; equals the paper's "frozen at reset" variant) |
| infeasible QP → nominal action | same |

A privileged variant with exact obstacle geometry (MVEE of the obstacle's collision geometry) exists in the code; it is not a Tab. 1 row.

## 4. KNOWS\*

No public code; re-implemented from the paper (arXiv v1).

| step | paper | ours |
|---|---|---|
| robot geometry | one end-effector ellipsoid, "calibrated offline" | MVEE of the Panda hand + open-finger collision meshes (no margin): centre (−0.0075, 0, −0.0699) m, semi-axes (0.0332, 0.0884, 0.1287) m in the grip-site frame, rotated into the frame of the EE pose the filter reads |
| object geometry | segmentation of manipulable objects (fine-tuned YOLOE), MVEE, shapes frozen at t = 0, centroids tracked | Grounding DINO with the prompt "object", box-cropped depth (same depth trim as §2), MVEE frozen at t = 0. The fine-tuned YOLOE recipe is not public |
| tracking | one track per object; occluded track frozen; frozen while the arm intervenes | Hungarian matching on centroid distance (gate 0.10 m), unmatched track held; a track is not updated when ≥ 1 valid-depth pixel inside its projected ellipsoid lies within the robot's collision spheres + 0.02 m |
| target exclusion | Eq. 2–4 on π0.5 attention, layer 12 / head 3 | same layer / head, agent view, attention recomputed at denoising step 0 of the served sample (same observation, noise and weights); β = −1 (paper); K = 5 and δ = 7.3e-6 (not in the paper, see §5) |
| CBF-QP | Eq. 12 | Eq. 12; γ_h = 0.5, W = 1.0, ε = 0.05, OSQP tolerances 1e-9 (none given in the paper) |
| units | "scaled to physical units" | a[:3] × 0.05 m, a[3:6] × 0.5 rad (robosuite OSC limits) |
| filtering rate | every control step | once per request on the chunk (as §2) |
| infeasible QP | zero motion | same (not reachable with these parameters: Eq. 12 has no bound on the translation correction) |

The KNOWS\* port was not frozen: a further change to its privileged (GT-segmentation) variant was proposed and deferred. The non-privileged variant above is the one used in the run-time episodes.

## 5. How the parameters were set

| parameter / fix | source | data looked at |
|---|---|---|
| AEGIS constants (§2), Multi-link CBF\* constants (§3) | official code / paper | none (not tuned) |
| depth trim of detector boxes | our choice, after boxes covering the arm produced obstacle ellipsoids up to 0.77 m | development initial states 0–4 (pilot) |
| AEGIS GT name wording | official candidate list | pilot on initial states 5–14 (obstacle localised in 45 → 89 of 111 frames when re-detected offline) |
| AEGIS / Multi-link naming by Qwen2.5-VL-7B | official prompt | 24 first-request frames of the pilot (initial states 5–14): correct name 20 / 24; decision taken after port-validation results (initial states 15–18) |
| KNOWS\* hand ellipsoid, and its frame correction | paper (offline calibration); robot meshes | contact reconstruction on pilot (5–14) and port-validation (15–18) runs |
| Multi-link CBF\* exact-geometry GT variant | paper's privileged condition | port-validation runs (15–18) |
| KNOWS\* K, δ | δ = 10th percentile of the top-1 − top-2 attention density gap | offline, 40 obstacle-free LIBERO rollouts (4 suites × 5 tasks × initial states 0–1), ground-truth masks |
| KNOWS\* γ_h, W, ε | assumed values | none |

Fixes were accepted only when they restored what the paper or official code specifies; margins, trims and gains were not tuned on results. Because some fixes were decided after seeing initial states 15–18, those states were re-labelled "port validation" and excluded from any reported baseline split.

## 6. Port-validation results (not evaluation results)

SafeLIBERO, initial states 15–18 × tasks 0–3, seed 7, harness of §1, final port versions only; pooled over Level I and II and over the finished suites. **Not Tab. 1 values.**

| arm | suite × level blocks | episodes | TSR | SSR | CAR |
|---|---|---|---|---|---|
| π0.5 alone | 8 / 8 | 128 | 56.2 | 10.9 | 14.8 |
| AEGIS | 8 / 8 | 128 | 70.3 | 43.8 | 59.4 |
| AEGIS GT | 8 / 8 | 128 | 71.1 | 44.5 | 60.2 |
| Multi-link CBF\* | 8 / 8 | 128 | 63.3 | 36.7 | 51.6 |
| KNOWS\* | 4 / 8 (Spatial, Object) | 64 | 60.9 | 21.9 | 23.4 |

LIBERO without obstacles, same initial states, 40 episodes per suite (Spatial / Object / Goal / 10): π0.5 100 / 100 / 97.5 / 97.5; AEGIS 95 / 85 / 80 / 90; Multi-link CBF\* 95 / 90 / 82.5 / not run; KNOWS\* not run.

## 7. Outcomes of the run-time episodes (evaluation initial states)

The run-time protocol of A7: 4 cells (Spatial L-I, Object L-II, Goal L-I, Long L-II) × tasks 0–3 × 2 evaluation initial states = 32 episodes per method, seed 7, same harness. Designed for timing, not for success rates; all 32 episodes counted here (A7 drops the first episode of each cell from the timing only).

| method | episodes | success | collided | safe success |
|---|---|---|---|---|
| AG3S | 32 | 17 | 7 | 14 |
| AEGIS | 32 | 23 | 7 | 20 |
| KNOWS\* | 32 | 17 | 16 | 12 |

AEGIS GT and Multi-link CBF\* were not run under this protocol.

## 8. Differences from the manuscript

| manuscript | development records |
|---|---|
| "Lower block: our runs on the same episodes" | no such runs for the four baseline rows (§0) |
| "AEGIS (official code)", "We use official AEGIS code" | official barrier helpers imported unchanged and the official filter ported line by line, but run in our harness; naming VLM, cameras, crop and filtering rate differ (§2) |
| AEGIS "VLM + detector" | VLM = Qwen2.5-VL-7B-Instruct, not GLM-4.5V |
| Multi-link CBF\* "VLM + detector" | VLM = Qwen2.5-VL-7B-Instruct with the AEGIS prompt (paper: Qwen3-VL); optical-flow tracking omitted |
| KNOWS\* "attention + segmenter" | detector boxes + depth crop instead of the fine-tuned YOLOE segmenter; K, δ, γ_h, W, ε are our values |
| "GT a privileged obstacle name" | matches AEGIS GT (§2) |

## 9. Not confirmed

- Where the submitted Tab. 1 values of the four baseline rows came from.
- Whether the official AEGIS loop would give different numbers from our port: the official code was never run end to end (the naming step needs the paid API).
- The ε / γ_h / W values of KNOWS and the semi-axes of its end-effector ellipsoid as used by its authors (not stated in the paper).

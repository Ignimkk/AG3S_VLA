# A2 — attention head selection (Sec. 3.2)

Files: `unit_scores.csv` (all 288 candidates), `fig_head_vs_mean.png/.pdf` + `.json` (selected head vs. mean over all heads).

## 0. Important: which unit the evaluated system reads

| checkpoint | unit selected by the criterion below | unit read by the evaluated system |
|---|---|---|
| π0.5-LIBERO (Panda; SafeLIBERO and LIBERO results) | `last:L12H3` | **`last:L8H2`** |
| `pi05_libero_safety` (Panda; LIBERO-Safety results) | not run on this checkpoint | **`last:L8H2`** |
| RB-Y1 simulation (earlier 16-D checkpoint) | — | `noun_target:L10H7`, chosen earlier with ground-truth masks |
| RB-Y1 real, block / cup (fine-tuned checkpoints) | **not run** | `noun_target:L10H7`, carried over without re-selection |

- `last:L8H2` is the unit carried over from the earlier RB-Y1 development, not the unit picked by the criterion. A configuration that reads `last:L12H3` was run on the Panda during development and was not adopted; all reported Panda numbers use `last:L8H2`.
- The criterion was therefore evaluated offline (sections 1–4), but it did not choose the unit used in the reported closed-loop results. The appendix statement "attention head and stage probe re-selected on the real-robot checkpoint" is not supported by our records.

## 1. Criterion (as computed)

For a candidate unit u (layer, head, pooling over action queries):

S(u) = (1/|T|) · Σ_{(t,v)∈T} log( (P/|N|) · Σ_{p∈N(Π_{t,v}(p_c))} max(A^u_{t,v}[p], 1e-8) )

- A^u_{t,v}: attention of the action queries to the image tokens of view v at policy call t, first denoising step, pooled over the 10 action queries (`last` = last action token, `mean` = mean over tokens), then normalised to sum 1 over the P = 256 patches (16 × 16) of that view.
- p_c: end-effector position at the grasp that the robot then carries, i.e. the last open → close transition before the final release, in a successful episode.
- Π_{t,v}(p_c): the patch of p_c in view v at an earlier call t, from proprioception (forward kinematics) and camera calibration only; no pixel labels.
- N: the 3 × 3 patch neighbourhood (|N| = 9). The log is relative to a uniform map (a uniform map scores 0).
- T: pre-grasp calls × views (head and wrist) in which p_c projects into the image and is not occluded (observed depth more than 30 mm in front of p_c counts as occluded).
- The unit with the highest S is kept.

## 2. Candidates and data

- Candidates: 18 layers × 8 heads × {last, mean} = **288 units**.
- Calibration (selection): LIBERO-Spatial, tasks 0–3, initial state 0 (a development initial state; evaluation uses 5–49), 3 policy sampling seeds → 12 episodes, **205 (call, view) terms**.
- Held-out check: LIBERO-Spatial tasks 4, 6–9 × 3 seeds = 15 episodes, 491 (call, view) samples, with ground-truth segmentation used only for scoring.
- Transfer check: the same criterion on SafeLIBERO-Spatial rollouts of the unmodified π0.5 (initial states 19–23, 342 terms) selects the same unit (`last:L12H3`); Spearman ρ between the two 288-unit rankings 0.92. Note: these SafeLIBERO initial states lie in the evaluation range, so this is a consistency check, not the selection.

## 3. Results of the criterion (offline, held-out LIBERO-Spatial)

| rule | selected unit | target identified (top patch on the target) [95 % CI] | confusion with the identical bowl |
|---|---|---|---|
| criterion above | last:L12H3 | 0.619 [0.555, 0.690] | 0.002 |
| ground-truth identity (upper reference) | mean:L12H3 | 0.553 [0.493, 0.613] | 0.001 |
| attention mass on GT object (KNOWS-style) | last:L8H2 | 0.254 [0.182, 0.330] | 0.083 |
| spatial entropy (Kang-style) | mean:L7H7 | 0.022 [0.004, 0.044] | 0.003 |
| unit used in evaluation | last:L8H2 | 0.254 [0.182, 0.330] | 0.083 |

CIs: episode bootstrap, 2,000 resamples. The 15 held-out episodes are 5 tasks × 3 seeds and are not independent. Rank agreement between the criterion and the ground-truth identity ranking over 288 units: Spearman ρ = 0.56.

## 4. Top patch set P

In the evaluated system the attention map is lifted onto the 3-D points of the current views, and the target seed is the set of points whose attention is at or above the **95th percentile** of the frame (`seed_percentile = 95`, no absolute threshold). The further grounding options of the evaluated configuration (`attention_split_radius_mm 12`, `graspable_hand_sized_mm 156`, `graspable_hand_sized_attention_top`) are in the configuration dump (L6) and explained in A6. Whether the pixel-share distribution over graph nodes written in the paper (λ⁺ over the retained patches P) is on the evaluated code path is checked in A6.

## 5. Figure: selected head vs. mean over all heads (`fig_head_vs_mean`)

- Frames: 5 held-out LIBERO-Spatial pre-grasp requests (tasks 4, 6–9 × 3 seeds), drawn at random (seed 20261117) after these filters fixed in advance: target ≥ 64 px in the head view, projected grasp point not occluded (same 30 mm rule as the criterion), one request per episode. Success of the episode was not used. Identifiers in `fig_head_vs_mean.json`.
- Columns: head-camera RGB with the target outline (blue), the identical-looking bowl (orange dashed) and the projected later grasp point (red); the selected unit `last:L12H3`; the mean over all 144 `last` units; the unit used in evaluation `last:L8H2`. Maps sum to 1 over the 256 head-camera patches.

| frame | 3×3 mass at the grasp patch: L12H3 | mean of all heads | L8H2 |
|---|---|---|---|
| 1 | 0.315 | 0.080 | 0.464 |
| 2 | 0.729 | 0.105 | 0.273 |
| 3 | 0.992 | 0.129 | 0.131 |
| 4 (failed episode) | 0.175 | 0.070 | 0.045 |
| 5 | 0.969 | 0.113 | 0.153 |

Top patch on the target: L12H3 4/5, mean of all heads 0/5, L8H2 1/5. A uniform map gives 0.035.

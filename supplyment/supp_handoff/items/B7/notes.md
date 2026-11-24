# B7 — stage estimation (Sec. 3.4, 4.4) and L4

Files: `stage_confusion.csv` (5 × 5 confusion matrices), `grasp_state_vs_true_stage.csv`. **Frame-level ledger (L4) not delivered** — see §5.

## 0. Important: the stage reader of the evaluated system

In the evaluated Panda configuration the probe and the filter are **off**; the stage is derived from the grasp state alone (searching / latched / closing → pick, held → place). The numbers below come from an **offline replay** of an earlier development configuration that recorded the probe output at every request. They are not measured inside the evaluated closed loop.

## 1. Stage labels from the simulator state (training labels, rule fixed before fitting)

| stage | rule |
|---|---|
| grasp | from the start of a gripper-close command (action[-1] > 0) whose close run reaches two-finger contact with the target, until lift |
| lift | both fingers touch the target and (target ≥ 2 cm above its initial height, or the target lost every contact with non-robot geometry) |
| transport | lifted and the target moved ≥ 5 cm horizontally from the lift point |
| placement | after lifting, target xy inside the destination's xy box (world AABB of its collision geometry) |
| approach | everything else (before the grasp, failed closes, drops, retries) |

The label of a request is the label of the observation it was made from.

For the replay evaluation (SafeLIBERO has no contact track), the same stages were computed from simulator poses: held = target ≥ 2 cm above its start and ≤ 8 cm from the end effector; grasp = frames of a close run that reaches held, from its start to the first held frame; lift = held and < 5 cm horizontal travel from the lift point; transport = held and ≥ 5 cm; placement = after the first held frame and target xy within 6 cm of the plate xy; approach = the rest.

## 2. Probe training

| | value |
|---|---|
| input | value projections of prefix layer 4 of the frozen π0.5, averaged separately over text and image tokens |
| model | standardisation + multinomial logistic regression (L-BFGS, max 3,000 iterations), C chosen from {0.003, 0.01, 0.03, 0.1, 0.3} by 5-fold episode cross-validation → C = 0.03 |
| data | π0.5 alone on obstacle-free LIBERO-Spatial, tasks 0–9 × development initial states 1–4 = 40 episodes, 839 requests (approach 369, grasp 99, lift 92, transport 124, placement 155) |
| cross-validated accuracy | 0.877 (macro-F1 0.825; C selected on the same folds, so optimistic) |

## 3. Evaluation (offline replay)

| | value |
|---|---|
| episodes | SafeLIBERO-Spatial Level I and II, tasks 0–3 × initial states 0–4 = 40 episodes, seed 7 (AG3S closed-loop runs of an earlier development configuration that logged the probe output). **These are development initial states (0–4), not evaluation states** |
| requests | 2,172 (approach 1,440, grasp 106, lift 55, transport 459, placement 112) |

## 4. Readers and accuracy

| reader | 3-class (approach / grasp / carry) | 5-class |
|---|---|---|
| probe argmax | **0.861** | 0.711 |
| grasp state only | **0.639** | — |
| fused | **0.875** | 0.744 |

- Paper values (0.861, 0.639, 0.875) are the **3-class** accuracies: lift, transport and placement are merged into "carry".
- Grasp state → stage (the 0.639 reader): searching / latched → approach, closing → grasp, held → carry, placed → placement (counted as carry in the 3-class score).
- Fused = forward filter (HMM): emission = probe probabilities (used as given, not divided by a prior) × P(grasp state | stage), the latter counted on the other tasks (leave-one-task-out, +1 smoothing); transition matrix fixed by hand: stay 0.85, next stage 0.10, back to approach 0.05 (from grasp … placement), placement → transport 0.03, rows renormalised; start in approach.

## 5. L4 frame-level ledger

The per-request probe outputs and grasp states of the 40 replay episodes are in the development workspace, but the simulator-state files needed to rebuild the true stage of each request are not (only the request logs of those runs were kept). The confusion matrices recorded at the time are delivered instead (`stage_confusion.csv`; rows = true stage, columns = predicted stage), together with grasp state vs. true stage (`grasp_state_vs_true_stage.csv`). The trained probe file is also not in the development workspace.

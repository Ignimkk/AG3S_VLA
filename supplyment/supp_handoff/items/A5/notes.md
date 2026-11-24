# A5 — Panda action ↔ joint conversion (Sec. 3.5)

## 1. Values in the appendix table: check

| appendix entry | evaluated configuration | verdict |
|---|---|---|
| OSC_POSE delta, position 0.05·a, rotation 0.5·a | `osc_pos_scale_m 0.05`, `osc_ori_scale_rad 0.5`, input clip 1.0, world frame (robosuite OSC) | confirmed |
| first-order lag `y_t = α y_{t-1} + β x_t` | same form, per component, world frame, shared coefficients for the 3 position and the 3 rotation components | confirmed |
| position α 0.717, β 0.071, R² 0.992 | α 0.71689, β 0.07062, R² 0.9923, RMSE 0.50 mm per step | confirmed |
| rotation α 0.875, β 0.031, R² 0.962 | α 0.87467, β 0.03114, R² 0.9623, RMSE 1.12 mrad per step | confirmed |
| damped least-squares IK, damping 1e-3, max 60 iterations | damping 1e-3, max 60 iterations, tolerances 1e-5 m / 1e-4 rad, step clip 0.2 rad per iteration, each row seeded by the previous row | confirmed (tolerances and step clip added) |
| joint → action: FK difference through the inverse lag, clip to [-1, 1], clipped amount carried to the next row; returned actions not re-checked | this is the "conversion C" path and exists as described. **In the evaluated configuration it is used only on a few corrected chunks** — see §3 | correct as a description, but not the main path |

## 2. Fit of the response model

- Data: 50 development rollouts of π0.5 alone on LIBERO-Spatial, development initial states 0–4 (no evaluation initial state), 16,023 control steps.
- Controller: robosuite 1.4.1 `OSC_POSE`, 20 Hz.
- Steady-state gain β / (1 − α): 0.249 (position), 0.248 (rotation).
- Fitted once, before evaluation, and not tuned on success.

## 3. Which conversion runs on a corrected chunk (evaluated configuration)

- **Forward (action → joints)** is always used: the response model predicts the end-effector path of the policy chunk from the current joint state, and IK turns it into the joint chunk that the clearance check reads.
- **Refinement in action space.** With the evaluated option `ee_action_qp`, a chunk that fails the clearance check is refined directly over the policy's own action rows: the optimizer solves for an action correction Δa, with Δa mapped linearly to the joint chunk through the response model and the end-effector Jacobian, under the same clearance rows and the box |a_ref + Δa| ≤ 1. Only the 3 translation components are free (`translation_only`); rotation and gripper keep the policy's values. The server sends `clip(a_ref + Δa, −1, 1)`. The final clearance check and the HOLD verdict are unchanged. Details of this problem are in A6.
- **Reverse conversion C** (FK difference through the inverse lag) is used on chunks refined by the joint-space optimizer instead, which runs when the look-ahead gate is closed (see A6 for the gate).
- Counts over the 160 SafeLIBERO AG3S episodes of the evaluation (8,923 requests): passed unchanged 6,284; corrected through the action-space solve 2,521; corrected through conversion C 23; HOLD 76 (74 after an action-space solve, 2 otherwise); action-space solve that ended with the chunk unchanged 19.
- Rows that the refinement leaves unchanged (bit-for-bit equal, together with the previous row) are returned as the policy's original action bits, so a passed chunk is executed exactly as π0.5 alone would execute it.

## 4. "G1"

- G1 is the geometric grasp module carried over from the RB-Y1 system (`--geo-grasp` with the grasp anchor and grasp-goal term). One of its effects is to **defer the policy's gripper close** on a chunk until a geometric gate is met; the Panda adapter then sends the refined, still-open gripper rows instead of the policy's close.
- **G1 is off in the evaluated Panda configuration** (none of its flags is set), so the gripper column is always the policy's own value. The deferred-close path never runs in the reported results.

## 5. Gripper column

Joint chunk column 7 = (1 − clip(a₆, −1, 1)) / 2 (1 = open). The output gripper value is the policy's `a₆` unchanged.

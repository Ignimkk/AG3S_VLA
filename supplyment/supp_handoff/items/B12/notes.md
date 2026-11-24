# B12 — Processing of one request (Panda, evaluated configuration)

Scope: the AG3S server of the evaluated SafeLIBERO / LIBERO Panda configuration (`config/libero_panda_ag3s.json`, one flag set for all 12 runs). Only the branches that the evaluated flags reach are listed. Bracketed names are the module names of A7. Rules and numbers already given elsewhere are referenced, not repeated: contact rules and pass test (A4), action ↔ joint conversion (A5), timing (A7).

## 1. Pseudocode

```
REQUEST(obs) -> (actions[10x7], safe)        # obs: head + wrist RGB-D, K, T, q, gripper, executed-rows feedback
 1  if obs.reset: clear episode state (grasp state, identity memory, destination, patience counter)
 2  fb <- OSC rows the client applied for the previous chunk -> joint rows (response model + IK)     [feedback]
 3  A_ref <- pi0.5(images, state, prompt; per-request policy seed)  # 10x7 EE-delta chunk          [VLA]
       same pass: attention of the selected unit at denoising step 0 (A2)
 4  Q_ref <- action->joint(A_ref, q_now)       # response model + damped least-squares IK (A5)   [action -> joint]
    M     <- linear map dA -> dQ for this chunk (used only by the action QP, 13d)
 5  att <- attention maps of head and wrist cameras                                               [attention map extraction]
 6  if no camera observation: skip 7-13, chunk = A_ref unverified -> reason "uncertified" (HOLD)
 7  grasp state <- update(executed gripper command, measured opening)   # A4 Sec. 4.1             [grasp state / stage]
       attach -> held-object spheres become part of the robot; detach -> removed
       stage label = f(grasp state): pick / place / home (no probe, no filter)
 8  points <- per-camera depth, minus robot (and held-object) spheres, fused; support planes      [3D scene]
 9  target <- lift att to points, ground a cluster, identity memory (keeps the target while hidden),
              admissibility gate (graspable size, not the destination); destination registered only while HELD   [target selection]
10  d, d^X <- TSDF/ESDF with and without the target surface (ownership rule, A3)                    [ESDF]
11  rows <- per sphere and step: field + margin by body, grasp state, surface class (A4 Sec. 1-2)  [link-wise constraints]
12  latch target confirmation (SEARCHING -> LATCHED); attach this request's contact exceptions (A4 Sec. 7)
    certified <- geometry certified  OR  (no target, SEARCHING, nothing exempt)  OR  (target occluded, memory kept)
13  optimizer on Q_ref                                                                            [optimizer]
    a  if the scene has no geometry: return Q_ref, status "unconstrained"
    b  gate <- steps 5-9 of Q_ref come within 20 mm of an obstacle-class row
    c  if gate closed: solve steps 0-4 only (steps 5-9 stay Q_ref):
          PASS(Q_ref[0:5]) ? return Q_ref : joint-space SQP (<= 3 iterations, 50 ms, wrist weight W_t)
    d  if gate open:
          PASS(Q_ref) ? return Q_ref
                      : action QP: min |dA|^2 + slack (+ progress term), rows linearized through M,
                        translation columns only, |A_ref + dA| <= 1, <= 4 re-linearizations; Q = Q_ref + M dA
    e  final check of the returned trajectory: exact (not linearized) clearance, steps 0-4, tolerance 100 mm
14  gripper column <- policy's value
    reasons: not certified -> "uncertified" (HOLD); status unconstrained -> "unverified" (HOLD);
             violation > 100 mm -> "allowed_contact" (execute) if every violating row is a contact link on the
             manipulated object, else "collision" (HOLD) unless "follow_to" (below); iteration cap -> "budget_only" (execute)
    safe <- no HOLD reason
15  actions <- joint->action of the returned chunk (conversion C, A5); rows equal to Q_ref keep the policy's action bits
    if 13d ran and the returned rows equal its trajectory (<= 1e-4 rad): rows <- clip(A_ref + dA, -1, 1)
16  return actions, safe        # client runs rows 0-4; if not safe: 5 rows of zero arm delta, last gripper command
```

`PASS` is the pass test of A4 Sec. 3 (certified; all rows ≥ −100 mm on steps 0–4; obstacle-object rows ≥ 15 mm, relaxed to 0 mm after 6 consecutive blocked requests; joint-limit overshoot ≤ 0.2). Perception (steps 7–12) runs on every request, including requests whose chunk then passes unchanged.

## 2. Branches and early exits

| where | condition | result |
|---|---|---|
| 6 | no camera observation in the request (perception raised) | optimizer skipped, policy chunk returned unverified, HOLD |
| 9 | no target this request | all surfaces are obstacles; in SEARCHING with nothing exempt the geometry still counts as certified (no HOLD) |
| 9 | target hidden (occluded) but kept by the identity memory | last geometry keeps its exemption; certified |
| 7 | grasp state HELD | no `d^X` rows; held-object spheres checked against the scene (A4 Sec. 2.3) |
| 13a | scene has no geometry | chunk returned, status "unconstrained" → HOLD (code path; occurrence not counted) |
| 13c / 13d | pass test passes | policy chunk returned bit for bit (no optimization) |
| 13c | pass test fails, gate closed | joint-space SQP on the 5 executed steps; actions via conversion C |
| 13d | pass test fails, gate open | action-space QP; actions = clip(A_ref + ΔA) |
| 13e / 14 | uncertified geometry, or a violation > 100 mm that is not an allowed contact | HOLD |
| 14 | "collision" rows are all inside the margin only (no penetration, d − r ≥ 0), no worse than at the current state, the returned chunk differs from the policy's, and fewer than 3 such requests in a row | executed as "follow_to" |

Counts over the 160 SafeLIBERO evaluation episodes (8,923 requests, from A5): passed unchanged 6,284; corrected by the action QP 2,521; corrected by the joint-space path (conversion C) 23; HOLD 76.

## 3. Differences from the appendix and main text

| appendix / main text | evaluated path |
|---|---|
| refinement = joint-space SQP for both robots | on the Panda, a refused chunk is refined by the action-space QP when the look-ahead gate is open (13d); the joint-space SQP runs only when the gate is closed (13c) |
| wrist weight `W_t` in the objective | applies only to the joint-space SQP (13c); the action QP has no `W_t` |
| stage from probe + HMM filter | stage label is a function of the grasp state (step 7); no probe or filter is loaded |
| final check on all waypoints; failure → HOLD | final check on steps 0–4 with a 100 mm tolerance; a violation can still execute as "allowed_contact" or "follow_to" |
| geometric grasp module "G1" defers the gripper close | off; the gripper column is always the policy's value |

## 4. Not confirmed

- How often 13a (no geometry) and the "follow_to" and "allowed_contact" verdicts occurred: not counted here.
- The action QP stops re-linearizing at iteration ≥ 2 when its slack is ≤ 1e-6 m and a whole-chunk clearance test returns true; that test compares the worst clearance (not the violation) with the 100 mm tolerance, so in practice it is true whenever any surface is within 100 mm. Effect on results not measured.
- Step 9 internals (cluster scoring, identity memory, admissibility thresholds) are given by flag values only; they were not re-traced for this item.

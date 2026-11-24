# B2 — obstacle-free LIBERO (Sec. 4.2)

Files: `libero_task_success.csv` (40 tasks), `B2_example_*.png` (5 evenly spaced frames of one AG3S-VLA episode each), rows in `../../ledgers/episodes.csv` (`benchmark = libero`).

## Protocol of the recorded runs

- 4 suites (Spatial, Object, Goal, 10) × 10 tasks × **5 initial states per task**, **1 policy sampling seed (7)** → 200 episodes per method. Initial states per suite: Spatial 15–19, Object 15–19, Goal 5 and 15–18, 10: see the CSV (all in the evaluation range 5–49).
- Step budget per episode (recorded `max_steps`, environment steps after 10 settling steps): Spatial 220, Object 280, Goal 300, LIBERO-10 520.
- Paper scale is larger; these numbers are the development-workspace subset.

## Success per method (recorded)

| | π0.5 alone | AG3S-VLA |
|---|---|---|
| all 40 tasks | 196 / 200 (98.0 %) | 142 / 200 (71.0 %) |
| 4 drawer tasks | 19 / 20 | **3 / 20 (15 %)** |
| other 36 tasks | 177 / 180 | 139 / 180 (77.2 %) |

The paper states 15 % on the drawer tasks (same as recorded) and 92.4 % on the other 36 tasks; the recorded value for the other tasks is 77.2 %.

## The four drawer tasks

| suite | task | instruction | AG3S-VLA | where the failures happen (cause class of the recorded failure analysis, see B10) |
|---|---|---|---|---|
| Goal | 0 | open the middle drawer of the cabinet | 0 / 5 | before contact: the selected target is not the drawer handle (wrong target, 5 / 5) |
| Goal | 3 | open the top drawer and put the bowl inside | 0 / 5 | before contact: wrong target (4); approach to the drawer blocked by the drawer surfaces, which stay obstacles (1) |
| Spatial | 4 | pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate | 0 / 5 | approach: the hand is blocked by the drawer that contains the bowl (the container is a non-target surface and stays an obstacle) (4 of the 4 episodes that π0.5 alone solves) |
| 10 | 3 | put the black bowl in the bottom drawer of the cabinet and close it | 3 / 5 | placing into / closing the drawer: blocked by the destination (1), by the robot's own points left in the distance field (1) |

Common reason: these tasks need contact with an articulated part (handle, drawer front or the drawer that holds the object). The target rule frees only the selected target's surface for the contact links; the drawer is either not selected as the target or remains an obstacle.

## Examples (frames of the AG3S-VLA episode, left to right, evenly spaced over the episode)

- `B2_example_goal_t0_open_drawer.png`: Goal task 0, initial state 5. The selected target was the plate in most pre-grasp requests (49 of 60), never the drawer; no grasp; 11 HOLD requests; the step budget is reached.
- `B2_example_spatial_t4_bowl_in_drawer.png`: Spatial task 4, initial state 15. The target is the bowl (26 of 44 requests), but the cabinet/drawer surfaces block the hand in 20 requests; the hand stops above the bowl and never grasps it; the step budget is reached.

# B10 — failure analysis of AG3S-VLA (Sec. 4.2, Conclusion)

Files: `ag3s_failures.csv` (one row per AG3S-VLA task failure, 129 rows), `cause_table.json`. Scale: the development-workspace runs of Tab. 1 (SafeLIBERO 160 episodes, obstacle-free LIBERO 200 episodes, seed 7).

## 1. Outcome breakdown of AG3S-VLA on SafeLIBERO (160 episodes; from `ledgers/episodes.csv`)

| outcome | episodes | termination / first-collision stage |
|---|---|---|
| safe success | 81 | — |
| task success with a collision | 8 | collision during grasp 6, pre-grasp 2 |
| task failure with a collision | 29 | step budget reached 28 (collision during approach 3, pre-grasp 10, grasp 15), budget reached while in HOLD 1 (grasp) |
| task failure without a collision | 42 | step budget reached 39, budget reached while in HOLD 3 |

"Stage" is the manipulation stage the system assigned to the last request before the collision (approach, pre-grasp, grasp, …). A SafeLIBERO episode does not end at a collision; every failure ends at the step budget.

## 2. Primary cause of each task failure (automatic, rule-based)

| primary cause | SafeLIBERO L-I | SafeLIBERO L-II | LIBERO | total |
|---|---|---|---|---|
| wrong target (the selected target is not the task object) | 19 | 14 | 17 | **50** |
| hand blocked by the target object's own surface | 5 | 6 | 7 | 18 |
| blocked by the destination | 4 | 2 | 10 | 16 |
| blocked by the SafeLIBERO obstacle | 8 | 6 | 0 | 14 |
| blocked by another scene object | 1 | 2 | 6 | 9 |
| blocked by the robot's own points left in the distance field | 0 | 0 | 7 | 7 |
| persistent HOLD (geometry not certified) | 1 | 0 | 5 | 6 |
| blocked by the target's support / container | 0 | 0 | 5 | 5 |
| grasp-state errors (repeated attach / release) | 1 | 1 | 0 | 2 |
| blocked by the held object | 1 | 0 | 0 | 1 |
| policy failure with little intervention | 0 | 0 | 1 | 1 |
| **task failures** | **40** | **31** | **58** | **129** |

Among the SafeLIBERO failures with "wrong target", 21 of 33 also collided. 16 of 71 SafeLIBERO failures and 28 of 58 LIBERO failures never grasped anything.

### Rule (first that applies, per episode)

1. **Wrong target**: in the pre-grasp requests that carry target points (≥ 3), the simulator body owning most target points is the task object in fewer than 50 % of them.
2. **Persistent HOLD**: ≥ 10 HOLD requests with the verdict "geometry not certified".
3. **Blocked by …**: ≥ 5 requests whose policy chunk failed the clearance check; each such request is labelled with the simulator body next to its worst clearance row (CPU replay of the episode: the observed surface points next to that row, or the nearest occupied voxels, matched to a body within 15–20 mm); the most frequent role gives the class: target, destination, held object, support/container, SafeLIBERO obstacle, robot, other scene object.
4. **Grasp-state errors**: fewer than 5 such requests and ≥ 2 rejected/revoked attaches, ≥ 2 attaches, or held until the end.
5. **Policy failure**: the rest.

Simulator ground truth is used only to label the cause, never by the system. Roles come from the task's BDDL goal (`On/In X Y`: X = task object, Y = destination; `Open/Close/TurnOn X`: X = task object) and the initial placement (support/container).

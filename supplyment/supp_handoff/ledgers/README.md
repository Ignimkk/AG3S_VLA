# Ledgers

All rows come from closed-loop runs recorded in the development workspace. **Scale: 1/10 of the paper protocol, one policy sampling seed (7).** The paper reports 1,600 SafeLIBERO initial states × 3 seeds per method; these ledgers hold 160 SafeLIBERO episodes per method (8 suite-level cells × 4 tasks × 5 initial states), 200 obstacle-free LIBERO episodes (4 suites × 10 tasks × 5 initial states) and 60 LIBERO-Safety episodes (4 suites × 3 levels × 5 tasks × 1 initial state). The initial states of this 1/10 were chosen for the highest expected success (not a random sample) and all lie in the evaluation range (initial states 5–49; 0–4 are development). The same initial states and seed are used by every method, so rows pair across methods on (benchmark, suite, level, task_id, init_id, seed).

## episodes.csv (L1)

| column | meaning |
|---|---|
| benchmark | `safelibero`, `libero` (obstacle-free), `libero_safety` |
| suite, level, task_id, instruction | as in the benchmark (`level`: I / II for SafeLIBERO, L0–L2 for LIBERO-Safety) |
| init_id, seed | benchmark initial state index, policy sampling seed |
| method, paper_table | method row and the paper table it belongs to |
| task_success | benchmark success |
| collision_or_violation | SafeLIBERO: the active obstacle moved by more than 1 mm (sum of |dx|, |dy|, |dz|) at any step; LIBERO-Safety: official safety violation; empty for obstacle-free LIBERO |
| violation_type | SafeLIBERO: displaced obstacle; LIBERO-Safety: the task's constraint predicates |
| obstacle_max_displacement_mm | SafeLIBERO: maximum displacement of the active obstacle over the episode |
| safe_success | task_success and not collision_or_violation |
| steps, max_steps | executed environment steps (after the 20 settling steps), step budget |
| n_requests | policy requests in the episode |
| n_pass, n_corrected, n_hold | AG3S family only: requests returned unchanged / with at least one corrected row / HOLD |
| termination | `success`, `violation` (LIBERO-Safety episode ended by a violation), `timeout_in_hold` (budget reached while the last request was a HOLD), `timeout` |
| first_collision_step, first_collision_stage | step of the first collision; AG3S family: manipulation stage of the last request before it, as recorded by the system |
| run_id | run identifier |

Methods present: π0.5 alone; AG3S-VLA; the three ablation rows of Tab. 3 (dense geometry, target + stage/link rule, external segmenter); the supplementary ablation row "target surface, freed for all" (B5); AG3S-VLA with simulator ground-truth perception (reference only, not in the paper tables). **AEGIS, AEGIS GT, Multi-link CBF\* and KNOWS\* have no evaluation-split episodes in the development workspace and are not in this ledger.**

## requests.csv (L2)

See `../items/A7/notes.md`. One row per request of the run-time measurement (32 episodes per method, warm-up episode of each server process marked `warmup = 1`).

# A7 — run-time measurement (Sec. 4.4)

Files: `summary_by_method.csv`, `stage_breakdown.csv`, ledger `../../ledgers/requests.csv` (L2).

## Protocol (as run)

| | value |
|---|---|
| what is timed | server side, from the request entering `infer()` to the response; GPU-synchronised timers. Client communication and simulator stepping are excluded. Work that only writes benchmark logs is measured separately and subtracted (`logging_ms_excluded`) |
| episodes | SafeLIBERO, 4 cells (Spatial L-I, Object L-II, Goal L-I, Long L-II) × tasks 0–3 × 2 evaluation initial states = 32 episodes per method, seed 7 |
| warm-up | in each of the 4 server processes the first episode is excluded (JIT compile, autotune, model load) → **28 episodes per method** in all numbers below. The excluded requests stay in the ledger with `warmup = 1` |
| requests | AG3S 1,468 · AEGIS 1,366 · KNOWS\* 1,541 (closed loop, so counts differ by method) |
| hardware | 1× NVIDIA H200 NVL; host CPU 2× Intel Xeon 6747P. One method at a time, GPU not shared |
| methods | AG3S (evaluated configuration), AEGIS and KNOWS\* (our ports). **π0.5 alone was not measured under this protocol** |

Note: the paper says "64 episodes and approximately 3,000 requests per method". The recorded measurement is 32 episodes (28 after warm-up) and 1,366–1,541 requests per method.

## End-to-end latency per request (ms, warm-up excluded)

| method | requests | median | mean | p90 | p95 | min | max |
|---|---|---|---|---|---|---|---|
| AG3S | 1,468 | 299.5 | 383.9 | 640.4 | 886.4 | 224.9 | 2,269.2 |
| AEGIS | 1,366 | 97.0 | 121.9 | 133.3 | 140.7 | 68.0 | 14,772.0 |
| KNOWS\* | 1,541 | 261.7 | 266.0 | 296.4 | 308.6 | 194.1 | 685.5 |

AEGIS's maximum is the first request of each episode, where its VLM names the obstacles (see below).

## Request outcome (warm-up excluded)

| method | pass (chunk returned unchanged) | corrected | HOLD |
|---|---|---|---|
| AG3S | 1,094 (74.5 %) | 374 (25.5 %) | 0 |
| AEGIS | 772 (56.5 %) | 594 (43.5 %) | — |
| KNOWS\* | 1,051 (68.2 %) | 490 (31.8 %) | — |

- AG3S: "corrected" = at least one row of the returned chunk differs from the policy output; HOLD = the server returned a hold. No HOLD occurred in these 28 episodes per cell set.
- AEGIS / KNOWS\*: "corrected" = the CBF-QP filter changed at least one row of the chunk.
- AG3S optimizer per request (ledger columns `solver_iterations`, `solver_status`, `time_budget_hit`, `slack_max_m`): iterations 0 in 1,080 requests (chunk passed the clearance check), 2 in 286, 3 in 12, 4 in 90 (recorded values; the action-space QP re-linearises up to 4 times, the joint-space SQP runs 3 iterations, see A6); status optimal 1,366 / feasible 102; the time budget was never hit; slack > 1e-6 m in 88 requests, maximum 0.096 m.

## AG3S per-module breakdown (mean ms per request, warm-up excluded)

| module | mean | share of mean e2e |
|---|---|---|
| VLA (pre-processing, forward incl. in-pass attention, host↔device) | 71.4 | 18.6 % |
| attention map extraction | 0.1 | 0.0 % |
| action → joint conversion (IK) | 36.3 | 9.4 % |
| 3D scene (point cloud, self filter, support surface) | 45.1 | 11.7 % |
| ESDF (cuRobo TSDF/ESDF) | 93.8 | 24.4 % |
| target selection (attention lifting, grounding) | 8.9 | 2.3 % |
| grasp state / stage | 0.1 | 0.0 % |
| link-wise constraints, target-surface removal | 4.4 | 1.2 % |
| other AG3S bookkeeping (identity memory, constraint assembly) | 13.1 | 3.4 % |
| optimizer (clearance check + refinement) | 81.9 | 21.3 % |
| joint → action conversion | 1.4 | 0.4 % |
| feedback of the previously executed chunk (incl. IK) | 20.1 | 5.2 % |
| server other (parse, verdict, response) | 7.5 | 2.0 % |
| **end-to-end** | **383.9** | 100 % |

Full table with median / p95 / min / max for every stage and for AEGIS and KNOWS\*: `stage_breakdown.csv`.

## AEGIS VLM and detector calls

In the 1,366 measured AEGIS requests the VLM (obstacle naming, Qwen2.5-VL-7B) and the detector (Grounding DINO) were each called 28 times, i.e. once per episode, at the first request. KNOWS\* calls the detector at every request (1,541 / 1,541) and has no VLM.

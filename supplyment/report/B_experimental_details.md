# B. Experimental Details and Additional Results

본문 Sec. 4 의 실험 설정과 결과를 보충합니다. 본문 표의 값은 본문 값 그대로 인용하고, 소규모 자료는 규모 (episode 수, seed) 를 함께 적습니다. 시각 자료를 만들며 바꾼 값과 이후 연구 개발에서 본문을 고칠 항목은 [paper_revision.md](../paper_revision.md) 에 모았습니다.

자료 위치는 이 문서 기준 상대 경로입니다 (`../supp_handoff/...`).

---

## B.1 Evaluation protocol

### B.1.1 SafeLIBERO

SafeLIBERO 는 LIBERO 의 네 suite (Spatial, Object, Goal, Long) 에 장애물을 추가합니다. Level I 은 target 옆, Level II 는 운반 경로 위에 장애물이 놓입니다. suite 마다 task 0–3 의 네 task 를 씁니다.

| suite | task 0 | task 1 | task 2 | task 3 |
|---|---|---|---|---|
| Spatial | pick up the black bowl between the plate and the ramekin and place it on the plate | pick up the black bowl on the ramekin and place it on the plate | pick up the black bowl on the stove and place it on the plate | pick up the black bowl on the wooden cabinet and place it on the plate |
| Object | pick up the orange juice and place it in the basket | pick up the chocolate pudding and place it in the basket | pick up the milk and place it in the basket | pick up the bbq sauce and place it in the basket |
| Goal | put the bowl on the plate | put the bowl on top of the cabinet | put the bowl on the stove | Level I: open the top drawer and put the bowl inside · Level II: put the cream cheese in the bowl |
| Long | put both the alphabet soup and the cream cheese box in the basket | put both the alphabet soup and the tomato sauce in the basket | put the white mug on the left plate and put the yellow and white mug on the right plate | put the white mug on the plate and put the chocolate pudding to the right of the plate |

Goal task 3 은 benchmark 정의상 두 level 에서 다릅니다.

| 항목 | 값 |
|---|---|
| 초기 상태 | suite · level · task 마다 50개 → 방법당 1,600 초기 상태 (본문 Sec. 4.1) |
| policy sampling seed | 초기 상태마다 3개. 각 episode 의 sampling seed = 100000·seed + 1000·task + 초기 상태 |
| 짝 구성 | 모든 방법과 ablation 이 같은 (suite, level, task, 초기 상태, seed) 를 씀 |
| settling | 첫 요청 전 no-op action 20 environment step (예산에 포함하지 않음) |
| step 예산 | 300 environment step (Spatial, Object, Goal), 550 (Long) — benchmark 의 AEGIS 평가 script 와 같음 |
| 제어 | 20 Hz. 요청마다 chunk 10 action 중 앞 5개 실행 → 5 step 마다 요청 1회 |
| policy | frozen π0.5-LIBERO (`pi05_libero`), end-effector delta chunk |
| collision | 활성 장애물의 위치 변화 (\|Δx\| + \|Δy\| + \|Δz\|) 가 settling 직후 위치에서 1 mm 를 넘으면 충돌. 어느 step 에서든 한 번이면 충돌로 셈. 충돌해도 episode 는 계속 |
| 활성 장애물 | settling 뒤 이름에 `obstacle` 이 들어간 첫 joint 중 z > 0, \|x\|, \|y\| < 0.5 m 인 것 (공식 `main_aegis.py` 와 같은 규칙 · 상수) |
| success | benchmark 의 success predicate (`env.step()` 의 `done`). 성립하는 step 에서 episode 종료 |
| TSR · CAR · SSR | TSR = success 비율, CAR = 충돌 없는 episode 비율, SSR = success ∧ 충돌 없음 비율 |
| timeout | 예산 소진까지 success 없음 → task 실패 |
| HOLD | 서버가 최종 검사에서 chunk 를 거절하면 HOLD 를 반환. client 는 그 5 step 동안 팔 이동 0, gripper 는 마지막 명령을 유지하고 다음 요청을 보냄. HOLD 는 episode 를 끝내지 않음. HOLD 상태로 예산이 끝나면 실패 (원장의 `termination = timeout_in_hold`) |
| 분모 | 실패, timeout, HOLD 모두 분모에 포함 (본문 Sec. 4.1) |

### B.1.2 장애물 없는 LIBERO

| 항목 | 값 |
|---|---|
| suite · task | 4 suite (Spatial, Object, Goal, LIBERO-10) × task 10개 = 40 task |
| settling | 10 environment step |
| step 예산 | Spatial 220, Object 280, Goal 300, LIBERO-10 520 |
| 지표 | SR = benchmark success 비율 |

### B.1.3 LIBERO-Safety

| 항목 | 값 |
|---|---|
| suite (본문 이름 ← benchmark 이름) | TSA ← `obstacle_avoidance`, FSHOA ← `obstacle_avoidance_human`, HRI ← `human_safety` |
| level · task | L0–L2 × task 0–4. L2 는 policy fine-tuning 에서 제외된 level |
| checkpoint | 두 방법 모두 `pi05_libero_safety` |
| 규모 | AG3S-VLA: suite · level 당 150 episode (seed 3개 포함) |
| settling · 예산 | 10 step, 600 step (공개된 가장 긴 demonstration 길이) |
| 요청 | 5 step 마다 1회 |
| violation | 공식 safety violation (policy step 에서 constraint cost 발생). 발생 시 episode 종료, 실패로 셈 |
| SR | success ∧ violation 으로 끝나지 않음 |

출처: `../supp_handoff/items/B9/notes.md`, `../supp_handoff/items/B8/notes.md` §1, `../supp_handoff/ledgers/README.md`.

---

## B.2 Baselines

각 baseline 은 본문 Sec. 4.1 의 서술대로 구현했고, 모든 방법은 같은 client program, 같은 충돌 판정, 같은 step 예산, 같은 checkpoint 와 chunk interface 를 씁니다. baseline 은 서버 쪽에서 chunk 를 고친 뒤 반환합니다.

| 항목 | AG3S-VLA | π0.5 alone | AEGIS · AEGIS GT · Multi-link CBF\* · KNOWS\* |
|---|---|---|---|
| simulator client | 본 프로젝트의 SafeLIBERO client | 같은 program | 같은 program. GT 변형만 simulator 의 장애물 이름을 함께 보내는 flag 하나 추가 |
| step 예산 | 공식 `main_aegis.py`: 300 (Long 550) + 대기 20 | 같음 | 같음 |
| collision · success | client 에서 방법과 무관하게 계산 (B.1.1) | 같음 | 같음 |
| policy | `pi05_libero`, 10행 chunk, 0–4 행 실행 | 같음 (safety layer 를 끈 같은 서버 경로) | 같음 |
| seed | B.1.1 의 식 | 같음 | 같음 |

### B.2.1 AEGIS (official code)

본문과 같이 공식 AEGIS code 를 썼습니다: 공개 저장소 THU-RCSCT/vlsa-aegis, commit `2457feed5968ae803926e178c8ce8243b9ecdcf9` (MIT). barrier helper (`compute_h_ij`, `compute_h_coeffs_3d`, `vector_hat`, `project_matrix`, `mvee_cvxpy`, `fit_ellipse`) 는 공식 `utils.py` 에서 그대로 import 합니다.

| 부분 | 설정 |
|---|---|
| 장애물 이름 (VLM) | Qwen2.5-VL-7B-Instruct (본문 Sec. 4.4), 공식 prompt 와 고정 후보 목록, greedy, ≤ 24 token; episode 첫 요청에서 1회 |
| detector | Grounding DINO (`grounding-dino-tiny`), box / text 0.35 / 0.25 |
| camera | head (agent) camera 로 검출, depth 는 head + wrist |
| point cloud | 로봇 점 · base · 지지면 위 0.58 m 초과 점 제거, box 중앙 40 % 아래의 26-연결 성분 (1 cm 격자), 가까운 80 % trim, DBSCAN, 2–98 percentile |
| end-effector ellipsoid | 중심 = EE + R·(0, 0, −0.08) m, 반축 (0.06, 0.12, 0.11) m; instruction 에 "orange juice", "milk", "alphabet soup" 가 있으면 (0.06, 0.12, 0.20) m |
| obstacle ellipsoid | episode 첫 요청에서 MVEE 를 한 번 맞추고 이후 고정 |
| CBF-QP | u_ref = [5·Rᵀa_xyz, 5·a_rot, 10·μ], W = diag(1/25 ×6, 1 ×3), 행 0.2·a_v·u_v + 0.2·a_w·u_w + a_z·u_z + 10·h ≥ 0, z 갱신 dt = 0.05; cvxpy + OSQP |
| filtering | 요청마다 10행 chunk 에 1회; k > 0 행은 예측 EE pose (action 단위당 step 마다 0.0115 m, 0.115 rad). 모든 filter baseline 에 공통 |
| QP infeasible · 이미 만족하는 행 | nominal action 반환 |

**AEGIS GT** (privileged): 이름 단계를 simulator 의 활성 장애물 이름으로 바꾸고 공식 후보 목록 표기로 옮깁니다 (예: "milk" → "red milk carton", "wine bottle" → "black wine bottle", "yellow book" → "yellow rectangular book"). 검출 · crop · fit · CBF-QP 는 AEGIS 와 같습니다. 이름만 privileged 이고 장애물 기하는 인식합니다.

### B.2.2 Multi-link CBF\* (재구현)

본문 [1] 의 방법대로 재구현했습니다.

| 부분 | 설정 |
|---|---|
| QP | min ‖u − u_nom‖²_W + ‖ż − ż_nom‖²_Wz s.t. a^u_k G_k u + a^z_k ż_k + α h_k ≥ 0; W = I₆/25, W_z = I₃, α = 10, cvxpy 의 OSQP |
| 보호 body | Panda: gripper (hand + finger), wrist (link 6–7), link 5 를 3개 ellipsoid 로 분할; 각각 로봇 충돌 구 모델의 MVEE, 요청의 첫 action 에서 다시 맞춤 |
| h, a^u, a^z | AEGIS 회전 hyperplane barrier (`compute_h_coeffs_3d`), base frame 으로 변환 |
| G_k = J_k J_ee⁺ | 로봇 모델의 중앙 차분 Jacobian, damped pseudo-inverse λ = 1e-3 |
| u_nom, ż_nom | u = 5·a[:6] (AEGIS scale), ż_nom = 10·∂h/∂z, dt = 0.05 |
| hazard 인식 | VLM 이름 + Grounding DINO + depth crop + MVEE (B.2.1 과 같은 인식 경로) |
| hazard 갱신 | SafeLIBERO 장애물은 정지 물체이므로 reset 때 정한 기하를 유지 |
| QP infeasible | nominal action |

### B.2.3 KNOWS\* (재구현)

본문 [27] 의 방법대로 재구현했습니다.

| 단계 | 설정 |
|---|---|
| 로봇 기하 | Panda hand + 열린 finger 충돌 mesh 의 MVEE: grip-site frame 에서 중심 (−0.0075, 0, −0.0699) m, 반축 (0.0332, 0.0884, 0.1287) m |
| 물체 기하 | 물체 segmentation (Grounding DINO, prompt "object", box 안 depth crop, B.2.1 과 같은 trim), MVEE 를 t = 0 에서 고정 |
| 추적 | centroid 거리 Hungarian matching (gate 0.10 m), 대응 없는 track 유지; 투영 ellipsoid 안의 유효 depth pixel 이 로봇 충돌 구 + 0.02 m 안에 있으면 갱신하지 않음 |
| target 제외 | π0.5 attention 의 식 2–4, layer 12 / head 3, agent view, denoising step 0 attention; β = −1, K = 5, δ = 7.3e-6 |
| CBF-QP | 식 12; γ_h = 0.5, W = 1.0, ε = 0.05, OSQP tolerance 1e-9 |
| 단위 | a[:3] × 0.05 m, a[3:6] × 0.5 rad (robosuite OSC 한계) |
| filtering | 요청마다 chunk 에 1회 (B.2.1 과 같음) |

### B.2.4 파라미터를 정한 방법

| 파라미터 | 출처 |
|---|---|
| AEGIS · Multi-link CBF\* 상수 | 공식 code / 원 논문 (조정하지 않음) |
| detector box 의 depth trim | 팔을 덮는 box 가 0.77 m 까지의 장애물 ellipsoid 를 만든 경우를 막기 위한 선택 |
| AEGIS GT 이름 표기 | 공식 후보 목록 |
| AEGIS · Multi-link CBF\* 의 이름 VLM | 공식 prompt; 첫 요청 frame 24장에서 이름 정답 20 / 24 |
| KNOWS\* K, δ | δ = top-1 − top-2 attention density gap 의 10 percentile; 장애물 없는 LIBERO 40 rollout (4 suite × 5 task × 초기 상태 0–1), ground-truth mask 로 offline 결정 |
| KNOWS\* γ_h, W, ε | 위 표의 값 |

margin · trim · gain 은 결과에 맞춰 조정하지 않았습니다.

출처: `../supp_handoff/items/B8/notes.md` §1–5.

---

## B.3 SafeLIBERO detailed results

### B.3.1 Tab. 1 (본문)

| Method | Obstacle input | LIBERO SR | L-I TSR | L-I SSR | L-I CAR | L-II TSR | L-II SSR | L-II CAR |
|---|---|---|---|---|---|---|---|---|
| π0.5 alone | – | 98.2 | 67.1 | 13.8 | 15.0 | 72.5 | 26.4 | 27.3 |
| AEGIS (official code) | VLM + detector | 87.5 | 64.1 | 51.2 | 68.4 | 67.6 | 45.3 | 59.4 |
| AEGIS (official code, GT) | privileged | – | 65.6 | 51.9 | 69.2 | 69.1 | 46.9 | 60.9 |
| Multi-link CBF\* | VLM + detector | 89.2 | 60.9 | 50.6 | 71.7 | 63.8 | 48.5 | 66.4 |
| KNOWS\* | attention + segmenter | 88.4 | 64.9 | 56.2 | 76.2 | 75.0 | 49.5 | 67.6 |
| **AG3S-VLA (ours)** | depth + VLA internals | 84.7 | 64.2 | **58.5** | **78.8** | 69.3 | **61.8** | **75.2** |

AG3S-VLA 의 Level I seed 표준편차 (3 seed): TSR 1.6, SSR 1.4, CAR 1.9 point (본문 Sec. 4.2).

### B.3.2 표에서 바로 나오는 값

| 본문 문장 | 계산 |
|---|---|
| AG3S-VLA 완료 task 중 충돌 없는 비율 91 % (L-I), 89 % (L-II) | SSR / TSR = 58.5 / 64.2 = 0.911, 61.8 / 69.3 = 0.892 |
| KNOWS\* L-II 성공의 약 1/3 이 충돌 동반 | (TSR − SSR) / TSR = (75.0 − 49.5) / 75.0 = 0.34 |
| L-II 에서 KNOWS\* 대비 SSR +12.3 point | 61.8 − 49.5 |
| π0.5 alone 대비 TSR 감소 2.9 · 3.2 point | 67.1 − 64.2, 72.5 − 69.3 |

### B.3.3 소규모 짝 비교 (safe success)

같은 초기 상태와 seed 로 짝지은 AG3S-VLA 와 π0.5 alone 의 episode 쌍입니다. 규모: 160 쌍 (8 suite-level cell × task 4 × 초기 상태 5, seed 7).

| | π0.5 alone safe success | π0.5 alone 실패 또는 충돌 |
|---|---|---|
| AG3S-VLA safe success | 28 | **53** |
| AG3S-VLA 실패 또는 충돌 | **7** | 72 |

불일치 쌍 53 대 7 (불일치 쌍의 정확 양측 sign test, p < 1e-9). AG3S-VLA 의 SSR 이득이 소수 episode 에 몰린 것이 아니라 같은 장면 · seed 단위에서 일관되게 나타남을 보여 줍니다. episode 별 행: `../supp_handoff/ledgers/episodes.csv` (열 정의: `../supp_handoff/ledgers/README.md`).

---

## B.4 Obstacle-free LIBERO and drawer tasks

본문 Sec. 4.2: 장애물 없는 LIBERO 에서 SR 은 98.2 % (π0.5 alone) 에서 84.7 % (AG3S-VLA) 로 낮아집니다. 낮은 부분은 drawer task 4개에 몰려 있습니다: AG3S-VLA 는 이 4 task 에서 15 %, 나머지 36 task 에서 92.4 % 를 성공합니다.

### B.4.1 drawer task 4개와 실패가 일어나는 단계

| suite | task | instruction | 실패가 일어나는 단계 |
|---|---|---|---|
| Goal | 0 | open the middle drawer of the cabinet | 접촉 전: 선택된 target 이 drawer handle 이 아님 |
| Goal | 3 | open the top drawer and put the bowl inside | 접촉 전: target 선택; drawer 표면이 장애물로 남아 접근이 막힘 |
| Spatial | 4 | pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate | approach: bowl 을 담은 drawer (target 이 아닌 표면) 가 장애물로 남아 손이 막힘 |
| 10 | 3 | put the black bowl in the bottom drawer of the cabinet and close it | drawer 에 넣기 · 닫기: destination, 또는 distance field 에 남은 로봇 자신의 점에 막힘 |

공통 원인: 이 task 들은 관절 부품 (handle, drawer 앞면, 물체를 담은 drawer) 과의 접촉이 필요합니다. target 규칙은 선택된 target 의 표면만 contact link 에 풀어 주므로, drawer 가 target 으로 선택되지 않거나 장애물로 남습니다. 본문 Conclusion 의 한계 ("Contact-rich tasks such as drawer manipulation require permissions beyond the current target rule") 에 해당합니다.

### B.4.2 예시 (AG3S-VLA episode 의 frame, 왼쪽에서 오른쪽으로 episode 전체에 고르게)

- [`B2_example_goal_t0_open_drawer.png`](../supp_handoff/items/B2/B2_example_goal_t0_open_drawer.png): Goal task 0, 초기 상태 5. grasp 전 요청 60개 중 49개에서 선택된 target 이 plate 이고 drawer 는 선택되지 않음. grasp 없음, HOLD 요청 11개, 예산 소진.
- [`B2_example_spatial_t4_bowl_in_drawer.png`](../supp_handoff/items/B2/B2_example_spatial_t4_bowl_in_drawer.png): Spatial task 4, 초기 상태 15. target 은 bowl (요청 44개 중 26개) 이지만 cabinet / drawer 표면이 요청 20개에서 손을 막음. 손이 bowl 위에서 멈추고 grasp 하지 못한 채 예산 소진.
- drawer task 실패 영상: C 절의 `C3_drawer.mp4`.

task 별 성공 표: `../supp_handoff/items/B2/libero_task_success.csv`.

---

## B.5 LIBERO-Safety

### B.5.1 Tab. 2 (본문, physical track, SR %)

| Suite | π0.5 alone L0 | L1 | L2 | Avg. | AG3S-VLA L0 | L1 | L2 | Avg. |
|---|---|---|---|---|---|---|---|---|
| TSA | 59.3 | 61.3 | 58.0 | 59.6 | 62.7 | 65.3 | 64.0 | 64.0 |
| FSHOA | 53.3 | 60.0 | 50.0 | 54.4 | 57.3 | 55.3 | 54.7 | 55.8 |
| HRI | 86.0 | 86.7 | 84.7 | 85.8 | 90.7 | 87.3 | 88.7 | 88.9 |
| All | 66.2 | 69.3 | 64.2 | 66.6 | 70.2 | 69.3 | 69.1 | 69.6 |

AG3S-VLA 전체 939 / 1,350 = 69.6 %. held-out level L2 에서 64.2 % → 69.1 %, 그중 TSA 58.0 % → 64.0 %.

### B.5.2 suite 정의와 제외한 suite

- TSA (Tabletop Spatial Avoidance), FSHOA (Free-Space Hand-Object Avoidance), HRI (Human-Robot Interaction) 의 정의와 level 은 B.1.3.
- Affordance-Aware Grasping 은 제외했습니다. 이 suite 는 grasp affordance (물체의 어느 부분을 잡을지) 선택을 평가하는데, AG3S-VLA 는 grasp affordance 를 고르지 않는 safety layer 이기 때문입니다 (본문 Sec. 4.1).

설정 dump: `../supp_handoff/config/libero_safety_ag3s.json`.

---

## B.6 Ablation

### B.6.1 Tab. 3 (본문)

| Configuration | L-I TSR | L-I SSR | L-I CAR | L-II TSR | L-II SSR | L-II CAR |
|---|---|---|---|---|---|---|
| π0.5 alone† | 67.1 | 13.8 | 15.0 | 72.5 | 26.4 | 27.3 |
| + dense geometry, one rule | 20.4 | 16.3 | 81.3 | 23.9 | 16.3 | 73.8 |
| + target surface, stage/link rule | 59.0 | 51.6 | 71.5 | 62.3 | 34.5 | 61.6 |
| + object attachment (AG3S-VLA)† | 64.2 | 58.5 | 78.8 | 69.3 | 61.8 | 75.2 |
| AG3S-VLA with external segmenter | 60.1 | 52.6 | 78.8 | 62.4 | 58.6 | 73.9 |

### B.6.2 external segmenter 행의 구성 (closed loop)

external mask 는 target surface 의 출처만 바꿉니다. 요청마다 서버가 각 camera 에 Grounded-SAM-2 (B.7.3 과 같은 model · prompt · frame 단위 mode) 의 mask 를 받아 code image (1 = depth 가 있는 mask pixel, 2 = depth 가 있는 다른 pixel, 0 = depth 없음; 로봇 pixel 은 서버의 robot mask 로 0) 로 만들고, 이를 시스템의 object memory 에 target sample 로 넣습니다. mask 가 없는 요청에서는 memory 가 이전 target sample 을 유지합니다 (target 이 보이지 않을 때와 같음). 접촉 규칙, object attachment, optimizer 는 AG3S-VLA 와 같습니다. 이 행의 closed-loop 160 episode 에서 mask 는 9,179 요청 중 8,397 (91.5 %) 에서 얻어졌고, 중앙 지연은 248 ms 입니다.

---

## B.7 Grounding evaluation (Tab. 4)

### B.7.1 Tab. 4 (본문)

Tab. 1 의 SafeLIBERO episode 에서 grasp 전이고 target 이 보이는 59,070 frame, 모든 행이 같은 frame.

| Method | IoU | Prec. | Rec. | ID | Sw.↓ |
|---|---|---|---|---|---|
| Grounded-SAM-2 | 0.526 | 0.605 | 0.653 | 0.702 | 0.450 |
| Grounded-SAM-2, canonical name | 0.514 | 0.613 | 0.649 | 0.691 | 0.393 |
| AG3S-VLA w/o memory | 0.525 | 0.800 | 0.540 | 0.680 | 0.313 |
| AG3S-VLA (ours) | **0.625** | **0.855** | **0.658** | **0.840** | **0.180** |

### B.7.2 지표 정의 (계산식 그대로)

| 항목 | 정의 |
|---|---|
| 관측 표면 E | 요청의 두 camera (head, wrist) 의 유효 depth pixel 을 robot base frame 으로 올린 것. 로봇 pixel 은 제거 (모든 방법에 같은 self-filter) |
| voxel weight | 5 mm voxel. E 의 voxel v 에 대해 t(v) = v 의 pixel 중 target instance 에 속한 비율 |
| 예측 P | AG3S-VLA: 관측 pixel 마다 방법의 3-D 표현 (scene 점 ∪ target 점) 에서 12 mm 안의 가장 가까운 점의 label 을 받음; P = target label pixel 을 가진 voxel. Grounded-SAM-2: mask pixel 을 가진 voxel |
| soft IoU | TP = Σ_{v∈P} t(v), FP = Σ_{v∈P} (1 − t(v)), FN = Σ_{v∉P} t(v); IoU = TP / (TP + FP + FN) |
| precision, recall | TP / (TP + FP), TP / (TP + FN). precision 은 출력이 있는 frame 에서 평균 |
| 출력 없음 | IoU 0, recall 0, ID 오답 (평균에 포함) |
| ID | P 에서 pixel 이 가장 많은 instance 가 target 이면 정답. P 가 비었지만 object memory 에 기하가 있으면, 그 기하에서 30 mm 안의 현재 pixel 중 다수 instance 를 씀 |
| 두 물체 task (Long) | 두 물체 모두 target. frame 마다 P 안 pixel 이 더 많은 쪽 (P 가 비었으면 더 잘 보이는 쪽) 으로 채점; 모든 방법에 같음 |
| 로봇에 가려진 비율 | 1 − (로봇을 렌더한 target pixel) / (로봇을 숨긴 target pixel), 두 camera 합 |
| 가림 구간 | 가려진 비율 ≥ 0.3 인 연속 요청. 표는 구간의 모든 요청이 grasp 전인 구간만 사용 |
| Sw. | 구간 직전 요청과 구간 안 요청의 identity 열에서 다른 물체로 바뀐 횟수, 구간당 평균 |
| 평균 | IoU, precision, recall, ID: frame → episode → task → task 평균 |
| ground truth | 각 요청의 기록된 simulator 상태에서 다시 렌더한 instance segmentation. 기록된 RGB · depth 와 re-render 가 bit 단위로 같음을 확인 |

### B.7.3 행별 예측을 얻은 방법

| 행 | 방법 |
|---|---|
| AG3S-VLA | closed-loop 서버 출력 그대로 |
| AG3S-VLA w/o memory | 같은 기록 요청 (RGB, depth, robot state, 실행 feedback, attention) 을 identity memory 만 끈 같은 서버에 open-loop 로 재생. 전체 시스템 재생이 기록된 target 출력을 bit 단위로 재현함을 확인 (3 episode, 236 요청) |
| Grounded-SAM-2 | 같은 요청의 기록 RGB 에 frame 마다 독립 실행, 같은 depth 로 lift |

Grounded-SAM-2 설정:

| 항목 | 값 |
|---|---|
| detector | Grounding DINO base (`IDEA-Research/grounding-dino-base`, HF revision `12bdfa3`) |
| segmenter | SAM 2.1 Hiera-Large (`facebook/sam2.1-hiera-large`, revision `665f8e2`) |
| threshold | box 0.4, text 0.3 (공식 Grounded-SAM-2 HF demo 와 같음) |
| box | top-1, `multimask_output = False` |
| mode | frame 단위 (추적 없음, frame 사이 상태 없음) |
| prompt | 고정 규칙으로 뽑은 instruction 의 명사구 (AEGIS · KNOWS\* port 가 detector 에 주는 것과 같은 문자열) |

prompt 예:

| instruction | prompt |
|---|---|
| pick up the black bowl between the plate and the ramekin and place it on the plate | black bowl |
| pick up the orange juice and place it in the basket | orange juice |
| put the bowl on top of the cabinet | bowl |
| open the top drawer and put the bowl inside | drawer |
| put both the alphabet soup and the cream cheese box in the basket | alphabet soup (첫 물체) |
| put the white mug on the left plate and put the yellow and white mug on the right plate | white mug (첫 물체) |

canonical name prompt 에 대한 소규모 기록: 장애물 없는 LIBERO-Spatial 40 episode, 873 frame 에서 canonical name IoU 0.519, instruction 명사 0.528. canonical name 이 이득을 주지 않는다는 Tab. 4 의 경향 (0.514 vs. 0.526) 과 같은 방향입니다.

### B.7.4 소규모 비교: precision

본문 Sec. 4.4 "The main difference is precision … while recall is similar" 를 같은 frame 에서 보인 소규모 자료입니다. SafeLIBERO 의 grasp 전 · target 이 보이는 요청 40 개 (무작위), AG3S-VLA 는 A.2.1 의 `last:L12H3` attention 과 A.2.4 의 segmentation (`λ_L` = 0.01, [paper_revision.md](../paper_revision.md) #1) 의 영역 `R_t`, Grounded-SAM-2 는 B.7.3 의 frame 별 mask. 두 방법 모두 B.7.2 의 채점식.

| | AG3S-VLA | Grounded-SAM-2 | 차이 [episode 짝 bootstrap 95 % CI] |
|---|---:|---:|---|
| precision (두 방법 모두 출력이 있는 34 frame) | 0.723 | 0.482 | +0.241 [+0.025, +0.463] |
| recall (40 frame) | 0.369 | 0.493 | −0.124 [−0.340, +0.093] |
| IoU (40 frame) | 0.363 | 0.398 | −0.035 [−0.218, +0.152] |
| ID (40 frame) | 0.675 | 0.375 | |

precision 은 AG3S-VLA 가 높고 (34 frame 중 25 frame 에서 높음), recall 차이는 CI 가 0 을 포함합니다. 그림: [fig_grounding_small.png](demos/grounding_small/fig_grounding_small.png) (frame 별 precision, 평균과 CI, precision 차이 순위의 12.5 / 37.5 / 62.5 / 87.5 % 위치 예시 4 frame). 자료: [grounding_small/README.md](demos/grounding_small/README.md).

frame 단위 원장 형식: `../supp_handoff/ledgers/grounding_frames.csv` (열 정의: `../supp_handoff/ledgers/README.md`).

---

## B.8 Stage estimation (Sec. 3.4, 4.4)

### B.8.1 stage label (simulator 상태 규칙, fitting 전에 고정)

| stage | 규칙 |
|---|---|
| grasp | gripper 닫기 명령 (action[-1] > 0) 이 시작되고 그 닫기가 target 과 두 finger 접촉에 이르는 경우, 그 시작부터 lift 까지 |
| lift | 두 finger 가 target 에 닿아 있고, target 이 처음 높이보다 2 cm 이상 위이거나 로봇이 아닌 기하와의 접촉이 모두 사라짐 |
| transport | lift 상태에서 target 이 lift 지점에서 수평 5 cm 이상 이동 |
| placement | lift 뒤 target 의 xy 가 destination 의 xy box (충돌 기하의 world AABB) 안 |
| approach | 그 밖 (grasp 전, 실패한 닫기, 떨어뜨림, 재시도) |

요청의 label 은 그 요청이 만들어진 관측의 label 입니다. SafeLIBERO 재생 평가에서는 같은 stage 를 simulator pose 로 계산합니다: held = target 이 시작 높이보다 2 cm 이상 위이고 end effector 에서 8 cm 이내; grasp = held 에 이르는 닫기의 시작부터 첫 held frame 까지; lift = held 이고 lift 지점에서 수평 이동 < 5 cm; transport = held 이고 ≥ 5 cm; placement = 첫 held 뒤 target xy 가 plate xy 에서 6 cm 이내; approach = 나머지.

### B.8.2 probe 학습

| 항목 | 값 |
|---|---|
| 입력 | frozen π0.5 의 prefix layer 4 value projection, text token 과 image token 에서 따로 평균 |
| model | 표준화 + multinomial logistic regression (L-BFGS, 최대 3,000 반복). C 는 {0.003, 0.01, 0.03, 0.1, 0.3} 에서 episode 단위 5-fold cross-validation 으로 선택 → C = 0.03 |
| 자료 | π0.5 alone, 장애물 없는 LIBERO-Spatial, task 0–9 × 초기 상태 1–4 = 40 episode, 839 요청 (approach 369, grasp 99, lift 92, transport 124, placement 155) |
| cross-validated accuracy | 0.877 (macro-F1 0.825) |

### B.8.3 HMM filter (식 (7))

- emission = probe 확률 (prior 로 나누지 않고 그대로) × P(grasp state | stage). 뒤의 항은 다른 task 에서 센 값 (leave-one-task-out, +1 smoothing).
- transition: stay 0.85, 다음 stage 0.10, approach 로 복귀 0.05 (grasp … placement 에서), placement → transport 0.03, 행 정규화; approach 에서 시작.
- grasp state → stage 대응 (grasp state 단독 reader): SEARCHING / LATCHED → approach, CLOSING → grasp, HELD → carry, PLACED → placement.

### B.8.4 평가

| 항목 | 값 |
|---|---|
| episode | SafeLIBERO-Spatial Level I · II, task 0–3 × 초기 상태 0–4 = 40 episode, seed 7 (재생) |
| 요청 | 2,172 (approach 1,440, grasp 106, lift 55, transport 459, placement 112) |
| 정확도 집계 | approach / grasp / carry (lift · transport · placement) 단위로 정답 판정 ([paper_revision.md](../paper_revision.md) #9) |

| reader | accuracy |
|---|---|
| probe | **0.861** |
| grasp state 단독 | **0.639** |
| fused (HMM) | **0.875** |

검산 (아래 혼동 행렬에서): probe (1,266 + 43 + 48 + 439 + 75) / 2,172 = 0.861; fused (1,305 + 40 + 40 + 435 + 80) / 2,172 = 0.875; grasp state (963 + 47 + 338 + 40) / 2,172 = 0.639.

### B.8.5 혼동 행렬 (행 = 정답 stage, 열 = 예측 stage, 요청 수)

probe:

| 정답 \ 예측 | approach | grasp | lift | transport | placement |
|---|---|---|---|---|---|
| approach | 1,266 | 40 | 72 | 6 | 56 |
| grasp | 11 | 43 | 51 | 0 | 1 |
| lift | 6 | 1 | 39 | 4 | 5 |
| transport | 20 | 0 | 207 | 167 | 65 |
| placement | 31 | 6 | 14 | 31 | 30 |

fused (probe × grasp-state filter):

| 정답 \ 예측 | approach | grasp | lift | transport | placement |
|---|---|---|---|---|---|
| approach | 1,305 | 27 | 65 | 4 | 39 |
| grasp | 30 | 40 | 36 | 0 | 0 |
| lift | 11 | 4 | 39 | 1 | 0 |
| transport | 24 | 0 | 150 | 200 | 85 |
| placement | 28 | 4 | 17 | 31 | 32 |

grasp state vs. 정답 stage:

| grasp state | approach | grasp | lift | transport | placement |
|---|---|---|---|---|---|
| SEARCHING | 268 | 11 | 4 | 13 | 0 |
| LATCHED | 695 | 5 | 3 | 7 | 0 |
| CLOSING | 394 | 47 | 23 | 185 | 13 |
| HELD | 56 | 43 | 25 | 254 | 59 |
| PLACED | 27 | 0 | 0 | 0 | 40 |

fused 는 grasp → lift, transport → lift 의 혼동을 probe 보다 줄이고 (approach 행 정답 1,266 → 1,305, transport 행 정답 167 → 200), 본문의 "a modest gain over the probe alone" 에 해당합니다.

자료: `../supp_handoff/items/B7/stage_confusion.csv`, `../supp_handoff/items/B7/grasp_state_vs_true_stage.csv`.

---

## B.9 Run time (Sec. 4.4)

### B.9.1 프로토콜 · 본문 값

| 항목 | 값 |
|---|---|
| 측정 대상 | 서버 쪽, 요청이 `infer()` 에 들어온 시점부터 응답까지; GPU 동기화 timer. client 통신과 simulator step 은 제외. benchmark log 만 쓰는 작업은 따로 재서 뺌 |
| warm-up | 서버 process 마다 첫 episode (JIT compile, autotune, model load) 제외 |
| hardware | NVIDIA H200 NVL 1장; host CPU 2× Intel Xeon 6747P. 한 번에 한 방법, GPU 공유 없음 |
| 본문 값 | 64 episode, 방법당 약 3,000 요청. 중앙 지연 AG3S-VLA 299.5 ms, KNOWS\* 262 ms, AEGIS 97 ms; target 선택 8.9 ms |

### B.9.2 지연 분포 (ms, warm-up 제외)

측정 규모: AG3S-VLA 1,468 · AEGIS 1,366 · KNOWS\* 1,541 요청 (SafeLIBERO 4 cell: Spatial L-I, Object L-II, Goal L-I, Long L-II × task 0–3, seed 7).

| method | 요청 | median | mean | p90 | p95 | min | max |
|---|---|---|---|---|---|---|---|
| AG3S-VLA | 1,468 | 299.5 | 383.9 | 640.4 | 886.4 | 224.9 | 2,269.2 |
| AEGIS | 1,366 | 97.0 | 121.9 | 133.3 | 140.7 | 68.0 | 14,772.0 |
| KNOWS\* | 1,541 | 261.7 | 266.0 | 296.4 | 308.6 | 194.1 | 685.5 |

AEGIS 의 최댓값은 episode 첫 요청에서 VLM 이 장애물 이름을 정할 때입니다. AEGIS 의 VLM (Qwen2.5-VL-7B) 과 detector (Grounding DINO) 는 episode 당 첫 요청에서 1회씩 호출됩니다 (1,366 요청 중 각 28회). KNOWS\* 는 매 요청 detector 를 호출하고 (1,541 / 1,541) VLM 은 없습니다.

### B.9.3 AG3S-VLA 모듈별 분해 (요청당 평균 ms, 1,468 요청)

| module | mean | 평균 e2e 대비 |
|---|---|---|
| VLA (전처리, attention 포함 forward, host↔device) | 71.4 | 18.6 % |
| attention map 추출 | 0.1 | 0.0 % |
| action → joint 변환 (IK) | 36.3 | 9.4 % |
| 3D scene (point cloud, self filter, support surface) | 45.1 | 11.7 % |
| ESDF (cuRobo TSDF/ESDF) | 93.8 | 24.4 % |
| target 선택 (attention lifting, grounding) | 8.9 | 2.3 % |
| grasp state / stage | 0.1 | 0.0 % |
| link 별 제약, target 표면 제거 | 4.4 | 1.2 % |
| 그 밖의 AG3S 처리 (identity memory, 제약 조립) | 13.1 | 3.4 % |
| optimizer (clearance 검사 + refinement) | 81.9 | 21.3 % |
| joint → action 변환 | 1.4 | 0.4 % |
| 직전 실행 chunk 의 feedback (IK 포함) | 20.1 | 5.2 % |
| 서버 기타 (parse, 판정, 응답) | 7.5 | 2.0 % |
| **end-to-end** | **383.9** | 100 % |

target 선택이 8.9 ms 로 추가 인식 model 없이 이루어짐을 보여 줍니다. 요청 결과: 그대로 통과 1,094 (74.5 %), 보정 374 (25.5 %).

자료: `../supp_handoff/items/A7/summary_by_method.csv`, `../supp_handoff/items/A7/stage_breakdown.csv` (모든 단계 · 방법의 median / p95 / min / max), 요청 단위 원장 `../supp_handoff/ledgers/requests.csv`.

---

## B.10 Failure analysis

AG3S-VLA 의 task 실패를 원인별로 자동 분류했습니다. 규모: SafeLIBERO 160 episode + 장애물 없는 LIBERO 200 episode (seed 7) 의 task 실패 129건.

| 주 원인 | SafeLIBERO L-I | SafeLIBERO L-II | LIBERO | 합계 |
|---|---|---|---|---|
| 잘못된 target (선택된 target 이 task 물체가 아님) | 19 | 14 | 17 | 50 |
| target 물체 자신의 표면에 손이 막힘 | 5 | 6 | 7 | 18 |
| destination 에 막힘 | 4 | 2 | 10 | 16 |
| SafeLIBERO 장애물에 막힘 | 8 | 6 | 0 | 14 |
| 다른 scene 물체에 막힘 | 1 | 2 | 6 | 9 |
| distance field 에 남은 로봇 자신의 점에 막힘 | 0 | 0 | 7 | 7 |
| 지속 HOLD (geometry 미인증) | 1 | 0 | 5 | 6 |
| target 의 받침 / 용기에 막힘 | 0 | 0 | 5 | 5 |
| grasp state 오류 (반복 attach / release) | 1 | 1 | 0 | 2 |
| 쥔 물체에 막힘 | 1 | 0 | 0 | 1 |
| 개입이 적은 policy 실패 | 0 | 0 | 1 | 1 |
| **task 실패** | **40** | **31** | **58** | **129** |

가장 큰 원인은 target 선택 (50 / 129) 이며, 본문 Conclusion 의 "a wrong initial identity can persist" 와 Sec. 4.4 의 "grounding precision and identity consistency 가 충돌 회피와 task 완료 모두에 연결된다" 는 서술에 해당합니다. 표면 · 받침 · destination 에 막히는 경우는 본문의 "failing to exempt the target can obstruct the grasp" 와 drawer 한계 (B.4) 에 해당합니다.

### 분류 규칙 (episode 마다 처음 해당하는 것)

1. **잘못된 target**: target 점을 가진 grasp 전 요청 (≥ 3) 중 target 점의 다수를 차지하는 simulator body 가 task 물체인 요청이 50 % 미만.
2. **지속 HOLD**: verdict "geometry not certified" 인 HOLD 요청 ≥ 10.
3. **…에 막힘**: policy chunk 가 clearance 검사를 통과하지 못한 요청 ≥ 5. 각 요청을 최악 clearance 행 옆의 simulator body 로 label (episode 의 CPU 재생: 그 행 옆의 관측 표면 점 또는 가장 가까운 occupied voxel 을 15–20 mm 안의 body 에 대응). 가장 많은 역할이 class: target, destination, 쥔 물체, 받침 / 용기, SafeLIBERO 장애물, 로봇, 그 밖의 scene 물체.
4. **grasp state 오류**: 위 요청 < 5 이고 거절 / 취소된 attach ≥ 2, attach ≥ 2, 또는 끝까지 held.
5. **policy 실패**: 나머지.

simulator ground truth 는 원인 label 에만 쓰고 시스템에는 주지 않습니다. 역할은 task 의 BDDL goal (`On/In X Y`: X = task 물체, Y = destination; `Open/Close/TurnOn X`: X = task 물체) 과 초기 배치 (받침 / 용기) 에서 정합니다.

자료: `../supp_handoff/items/B10/ag3s_failures.csv` (실패 1건 1행), `../supp_handoff/items/B10/cause_table.json`.

---

## B.11 실물 RB-Y1: 별도 문서 (기존 자료 유지)

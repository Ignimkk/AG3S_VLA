# A6 — margin, weight 등 고정 파라미터: 평가된 설정에서 code 로 확인한 값

작성 2026-11-17 18:2x KST. 대상: `config/libero_panda_ag3s.json` (SafeLIBERO Level I · II + 장애물 없는 LIBERO, Panda) 와 `config/libero_safety_ag3s.json` (LIBERO-Safety).

**읽는 법**

| 표시 | 뜻 |
|---|---|
| 확인 | 평가에 쓰인 code commit 에서 실행 경로를 줄 단위로 읽었고 값이 전달받은 내용과 같다 |
| 바른 값 | 같은 방법으로 읽었고 전달받은 내용과 다르다. 적힌 값이 평가된 설정의 값이다 |
| 평가 경로 밖 | code 에는 있으나 평가된 flag 로는 실행되지 않는다. 값은 참고용 code 기본값이고 측정에 쓰이지 않았다 |
| 기록 | 평가 run 의 요청별 기록에서 센 값 (SafeLIBERO 160 episode 8,923 요청, LIBERO 200 episode 8,731 요청, LIBERO-Safety 60 episode 5,032 요청) |

- 값의 출처는 셋이다: (a) 서버 flag 의 실효 값, (b) flag 가 없을 때의 code 기본값, (c) code 상수. flag 로 정해지지 않는 TO 값 (weight, trust region, backoff 등) 은 run 별 dump 에 없어서, 평가 commit 의 parser 에 같은 flag 를 넣어 CPU 에서 다시 해석했다. 결과 전체는 같은 폴더의 `resolved_config_panda.json` 에 있다 (`to.*` 182 개, `ag3s.*` 252 개 key).
- 범위는 Panda 다. RB-Y1 (시뮬레이션 · 실물) 설정은 이 두 config 에 없어 확인하지 않았다 (6절).

---

## 0. 먼저 알릴 것 (본문 · 부록과 다른 큰 항목)

| # | 내용 |
|---|---|
| 1 | **Panda 의 주 optimizer 는 joint-space SQP 가 아니라 policy action 공간의 QP 다.** 통과 검사에서 거절된 chunk 는 OSC action 보정량 `Δa` (10 행 × 6, 회전 3 열은 0 으로 고정) 를 변수로 하는 QP 로 간다. joint-space SQP 는 look-ahead gate 가 닫힌 요청에서만 돈다. 기록: SafeLIBERO 요청의 69.9 % 통과, 29.3 % action QP, 0.8 % joint SQP |
| 2 | **통과 검사와 최종 검사의 기준은 `h ≥ 0` 이 아니다.** 일반 행은 위반 100 mm 까지 허용하고 (`violation_tolerance` 0.1 m), 장애물 물체 행만 따로 15 mm 여유를 요구한다 |
| 3 | **연속성 weight 는 0** (`--w-continuity 0`), deflection-rate weight 도 0 이다 |
| 4 | **stage probe 와 HMM filter 는 평가된 서버에 없다.** stage 는 grasp state 에서 정한다 (`pick` / `place`). probe + HMM 은 offline 재생 도구에만 있다 |
| 5 | **본문 Sec. 3.2 의 surface graph (σ_x, σ_n, m\*) 와 Sec. 3.3 의 descriptor memory (δ, g^chain) 는 평가 경로에서 실행되지 않는다.** 평가된 target 추정은 `target_extent = estimated` 경로다 (손 닫는 지점 아래 물체 자르기 + attention cluster 점수) |
| 6 | **팔 link 가 아직 쥐지 않은 target 에 요구하는 margin 은 50 mm** 다 (장애물 10 mm 보다 크다) |
| 7 | grasp state `PLACED` 는 평가 경로에서 나오지 않는다. 놓으면 `LATCHED` 로 돌아간다 (기록: 22,686 요청 중 `placed` 0) |

---

## 1. 부록 "이미 전달받은 값" 확인 결과

| 항목 | 판정 | 평가된 설정의 값 |
|---|---|---|
| optimizer | **바른 값** | Panda: 통과 검사 → (거절 시) look-ahead gate 가 열려 있으면 **action QP**, 닫혀 있으면 **joint-space SQP**. solver 는 둘 다 OSQP. 통과한 chunk 는 정책 출력 그대로 실행 (확인). 구조는 1.1, 통과 기준은 1.2. RB-Y1 은 확인 못 함 |
| 목적함수 weight | **바른 값** | joint SQP: tracking 1.0, smoothness (2차 차분, `Q` 자체에) 0.05, **연속성 0**, 충돌 slack 1e3 (선형), 속도 · 가속 slack 1e4 (선형). action QP: 1.3 |
| `W_t` | 조건 확인, 적용 범위 **바른 값** | 조건은 전달받은 대로다 (latch `LATCHED` 또는 `CLOSING`, 손바닥 link 원점이 target centroid 에서 150 mm 이내, attach 취소 없음 → `panda_joint5–7`). 다만 (a) joint SQP 에만 들어가고 action QP 에는 없다. (b) 0.1 은 tracking 의 제곱항에 곱해진다. 본문 식 `‖W_t(Q − Q^ref)‖²` 의 `W_t` 로는 √0.1 ≈ 0.316 이다. 기록: 이 scale 이 켜진 채 joint SQP 가 돈 요청은 SafeLIBERO 11, LIBERO 6, LIBERO-Safety 0 |
| 충돌 제약 | 일부 **바른 값** | 선형화한 clearance ≥ backoff 5 mm (확인, 두 QP 공통). joint SQP: joint 위치 box 는 hard, 속도 · 가속 행은 slack 이 있는 soft, **step 0 은 고정이 아니라 anchor** (`|Q_0 − q_now| ≤` 한 step 이동 한계). action QP: joint 제한 행 없음, `|a^ref + Δa| ≤ 1` 과 회전 열 고정뿐 |
| trust region | 일부 **바른 값** | joint SQP 에만 있다. 시작 0.15 rad, 범위 0.01–0.6, 2배 / 절반 (확인). **수락 규칙은 비율 0.1 이 아니다**: 후보의 merit (목적함수 + 1e3 × 선형화하지 않은 최악 위반) 이 현재 iterate 의 merit 이하이면 수락. `accept_ratio = 0.1` 은 config 에 있으나 읽는 code 가 없다 |
| 반복 | **바른 값** | joint SQP: 정확히 3회 (`min_iterations = max_iterations = 3`). 50 ms 기한은 최소 반복 수를 채운 뒤에만 검사하므로 작동하지 않는다 (기록: 기한 종료 0). action QP: 재선형화 최대 4회, 시간 기한 없음 (기록, SafeLIBERO 2,614 요청: 2회 71.6 %, 3회 1.3 %, 4회 27.1 %) |
| 최종 검사 | **바른 값** | 반환 궤적의 **실행 창 5 행** 을 선형화하지 않은 clearance 로 검사 (로봇 구 170 + 쥔 물체 구). 뒤 5 행은 기록만 한다. **위반이 100 mm 를 넘는 충돌 행** 이 있으면 HOLD, 그 이하는 실행. 그 밖의 HOLD 사유: 기하 미인증, solver 실패. 기록: HOLD 는 모두 기하 미인증 (SafeLIBERO 76, LIBERO 138, LIBERO-Safety 529) |
| Panda action → joint | 확인 | OSC_POSE delta 0.05 · a (m), 0.5 · a (rad). `y_t = α y_{t−1} + β x_t`: 위치 α 0.7169, β 0.0706, R² 0.9923; 회전 α 0.8747, β 0.0311, R² 0.9623 (개발 rollout 50 episode, 16,023 step 으로 fit). DLS IK damping 1e-3, 최대 60회, step clip 0.2 rad, 종료 1e-5 m · 1e-4 rad. LIBERO-Safety 는 다른 response model (5절) |
| Panda joint → action | 확인 + 추가 | 전달받은 규칙 (지연 모델의 역, [-1, 1] clip, 잘린 양을 다음 행으로) 은 변환 mode C 로 확인. **action QP 가 푼 chunk 는 이 변환을 쓰지 않고 `clip(a^ref + Δa)` 를 바로 보낸다** (반환 궤적이 QP 궤적과 1e-4 rad 안에서 같을 때). 기록: SafeLIBERO 에서 mode C 로 보정된 chunk 25, action QP 로 보낸 chunk 2,614. 보낸 action 을 다시 검사하지 않는 것은 확인 |
| 잡힌 물체 | 확인 | attach 뒤 distance field 의 seed 에서 빠지고 손에 붙은 질의 구로 검사된다 (관측 점 위 20 mm 격자의 구, 반지름 17.3 mm, 부모 link `panda_hand`). depth 에서는 쥔 물체를 덮는 구가 로봇 구와 함께 mask 된다. 구 밖으로 나온 부분은 장애물 물체 집합에서 따로 뺀다 |
| destination | 일부 **바른 값** | **stage 조건은 없다. 쥔 동안 (attach 뒤) 만** 등록한다. 후보 = cluster 점수 1위 (점수 = 0.7 × 평균 attention + 0.3 × 공간 일관성, 0.1 이상). "잡을 수 없음" 조건: 가장 좁은 주축 폭 > 78 mm 이고 가장 긴 주축 폭 > 156 mm, **또는 손 구에서 60 mm 넘게 떨어진 cluster (크기 무관)**. 같은 물체로 3 요청 연속 (centroid 60 mm 이내 또는 60 mm 넓힌 AABB 안). 기하는 교체 (확인) |
| stage filter | 식은 확인, **평가 경로 밖** | probe 확률을 prior 로 나누지 않고 곱하는 것, 라벨이 시뮬레이터 상태 규칙인 것은 offline 재생 도구에서 확인. 평가된 서버에는 probe 도 filter 도 없다 (3절) |
| run-time 프로토콜 | A6 범위 밖 | A7 에서 확인 |
| 실제 로봇 | A6 범위 밖 | B4 에서 확인 |

### 1.1 요청 하나에서 optimizer 가 가는 길 (Panda)

| 순서 | 조건 | 결과 |
|---|---|---|
| 1 | scene 이 없거나 비어 있음 | 정책 chunk 그대로, 검사 안 됨 (HOLD) |
| 2 | look-ahead gate: 계획 10 행 중 뒤 5 행의 reference 가 장애물 class 행에서 clearance 20 mm 미만인가 | 예 → 10 행 optimizer (3 으로). 아니오 → 앞 5 행만 보는 window optimizer (3′ 로) |
| 3 | 통과 검사 (1.2) | 통과 → reference 그대로. 거절 → **action QP** (1.3) |
| 3′ | 통과 검사 (앞 5 행) | 통과 → reference 그대로. 거절 → **joint-space SQP** (1.4). action map 은 10 행 optimizer 에만 주어진다 |
| 4 | 최종 검사 | 위 표 "최종 검사" |

기록 (요청 수, 괄호는 비율):

| | 통과 | action QP | joint SQP | HOLD (위 셋과 겹침) |
|---|---:|---:|---:|---:|
| SafeLIBERO (8,923) | 6,237 (69.9 %) | 2,614 (29.3 %) | 72 (0.8 %) | 76 (0.9 %) |
| LIBERO (8,731) | 6,526 (74.7 %) | 2,071 (23.7 %) | 134 (1.5 %) | 138 (1.6 %) |
| LIBERO-Safety (5,032) | 3,627 (72.1 %) | 1,218 (24.2 %) | 187 (3.7 %) | 529 (10.5 %) |

한 run (689 요청) 에서 gate 상태와 맞대 보았다: action QP 260 은 모두 gate 열림, joint SQP 3 은 모두 gate 닫힘.

### 1.2 통과 검사 (순서대로, 처음 걸리는 사유로 거절)

| 순서 | 검사 | 기준 |
|---|---|---|
| 1 | 기하 인증 | 미인증이면 거절. target 이 가려진 frame 과 target 을 못 찾은 frame (아무것도 쥐거나 잠그지 않았을 때) 은 인증으로 읽는다 |
| 2 | 일반 위반 | 실행 창 5 행의 최악 clearance `h = d − r − μ` 가 −100 mm 보다 작으면 거절 |
| 3 | 장애물 물체 행 | chunk 10 행 전체에서 장애물 물체 행의 최악 `h` 가 15 mm 보다 작으면 거절 (허용 0 mm). 정책 chunk 가 이 여유 안에 든 요청이 연속 7 번째가 되면 그 요청부터 15 mm 를 0 으로 내리고, 15 mm 를 채운 chunk 가 나오면 되돌린다 (`--obstacle-row-patience 6`) |
| 4 | joint 한계 | 위치 · 속도 · 가속 · step 0 anchor 초과의 최댓값이 0.2 (rad, rad/step, rad/step²) 를 넘으면 거절 |

장애물 물체 행 = 최근접 표면점이 장애물 물체 점 집합에서 40 mm 이내 **이고**, 기존 분류가 조작 대상 · support plane · destination label · 쥔 물체의 잔재가 아닌 행. 쥔 동안 쥔 물체 발자국 위의 손 행과 쥔 물체 바닥 띠 안의 쥔 물체 행은 뺀다.

### 1.3 action QP (평가된 형태: scaled + translation-only + progress 0.4)

| 항목 | 값 |
|---|---|
| 변수 | `Δa ∈ R^{10×6}` (OSC action 행의 보정량, world frame) 와 행마다 slack `s ≥ 0`. 회전 열 3 개는 상하한 0 으로 고정 → 실제 자유도 30. gripper 열은 변수가 아니다 |
| joint 로의 map | `Δq = M Δa`. `M` 은 response model 의 누적 응답 `β · scale · (1 − α^n)/(1 − α)` 과 reference 행의 EE Jacobian 감쇠 유사역행렬 (damping 1e-4) 로 만든 1차 map |
| 목적함수 | `½‖Δa‖² + ½ · 1e4 · Σ s² + 1e2 · Σ w s − g · Σ_k u·Δa_k[xyz]`. `w` = 장애물 물체 행 10, 그 밖 1 |
| 진행 선호 `g` | `0.4 · min(1, 장애물 물체 행 위반 / 20 mm)`. 방향 `u`: `HELD` 면 +z, 쥐기 전이면 손에서 target centroid 쪽 수평 (40 mm 넘게 떨어졌을 때), `CLOSING` 이면 없음 |
| 충돌 행 | `(h − floor) + ∇h·M Δa + s ≥ 5 mm`. floor = 장애물 물체 행 15 mm (1.2 의 3 에서 내려진 동안 0), 그 밖 0. 행을 action gradient 크기로 나누어 정규화하고 gradient 가 1e-9 이하인 행은 뺀다 |
| 행 선택 | step 마다 `h` 가 작은 순서로 24 행, `h < 0.35 m` 인 것만 (최대 240 행). 뒤 5 행은 장애물 class 행만 |
| box | `−1 ≤ a^ref + Δa ≤ 1` |
| 반복 | `Q^ref + MΔa` 에서 다시 선형화, 최대 4회. 2회째부터 slack ≤ 1e-6 이면 종료 |
| solver | OSQP, eps 1e-6, 최대 20,000 iteration, polishing 켬 |
| 없는 것 | joint 위치 · 속도 제한 행, trust region, smoothness, 연속성, `W_t`, 시간 기한 |
| 기록 (SafeLIBERO 2,614 요청) | 마지막 solve 상태 solved 2,434 · 반복 한도 142 · inaccurate 38; slack 1 mm 초과 649; `max|Δa|` 중앙값 0.48, 1 이상 822 |

### 1.4 joint-space SQP (look-ahead gate 가 닫힌 요청에서만)

| 항목 | 값 |
|---|---|
| 변수 | `Q ∈ R^{7×5}` (실행 창 5 행), 충돌 slack, 속도 · 가속 slack |
| 목적함수 | `Σ w_j (Q − Q^ref)² + 0.05 ‖Δ²Q‖² + 1e3 Σ ξ + 1e4 Σ (속도 · 가속 slack)`. `w_j` = 1 (조건이 맞으면 joint5–7 에 0.1) |
| 제약 | 충돌 행 `h + ∇h·(Q − Q_k) + ξ ≥ 5 mm`; joint 위치 box ∩ trust region ∩ step 0 anchor (hard); 속도 · 가속 행 (soft) |
| solver | OSQP, eps 1e-4, 최대 4,000 iteration, polish 끔, warm start 켬 |
| 반복 · trust region | 위 부록 표 |
| 기록 | SafeLIBERO 72 요청 중 chunk 가 바뀐 것 25 |

---

## 2. margin 표 (Panda, 평가된 설정)

clearance 는 `h = d − r − μ` 이다. `d` 는 조회한 field 의 거리, `r` 은 구 반지름, `μ` 는 아래 표의 값이다.

### 2.1 어느 field 를 조회하나

| body | 조건 | field |
|---|---|---|
| contact link (`panda_hand`, `panda_leftfinger`, `panda_rightfinger`; 구 133 = 손바닥 껍질 111 + 손 18 + 손가락 4) | attach 전이고 조작 대상 기하가 있음 (보이거나 가려짐) | target 을 뺀 field `d^{\X}` |
| contact link | 그 밖 (조작 대상 없음, attach 뒤) | scene field `d` |
| 팔 link (`panda_link1–7`; 구 37) | 항상 | scene field `d` |
| 쥔 물체 구 | attach 뒤 | scene field `d` (쥔 물체의 seed 는 빠져 있음) |

본문 식 (8) 의 조건 `ŝ ∈ {approach, grasp}` 에 해당하는 code 조건은 "attach 전" 이다. latch 가 `SEARCHING` 인 요청과, 놓은 뒤 `LATCHED` 로 돌아온 요청도 여기에 들어간다.

### 2.2 `μ` (행의 최근접 표면 class 별)

| body | 최근접 표면 | μ | 정하는 값 |
|---|---|---:|---|
| 팔 link | 장애물 (target · support 가 아닌 것) | 10 mm | `--obstacle-margin 0.010` |
| 팔 link | 아직 쥐지 않은 target (`|d − d_target| ≤` 5 mm) | **50 mm** | `geometry.safety_margin` 0.05, `contact.nonauthorized_target_margin = full` (code 기본값) |
| 팔 link | support plane (RANSAC 평면과 10 mm 이내) | 0 | `--esdf-margin 0` |
| 손바닥 껍질 구 (111) | 장애물 | 5 mm | `--palm-shell-margin 5` |
| 손 (껍질 외 18) · 손가락 구 (4) | 장애물 | 10 mm | `--obstacle-margin 0.010` |
| contact link | support plane | 0 | `--esdf-margin 0` |
| contact link | target | 0 | target 은 조회하는 field 에 없다. 우연히 target 으로 분류된 행도 0 |
| 쥔 물체 구 | 모든 표면 (destination 포함) | 0 | `--esdf-margin 0`, `--destination-margin-mm 0`. 쥔 물체 행에는 장애물 margin 이 붙지 않는다 |

### 2.3 행을 푸는 규칙 (stage 별 예외)

"풀림" = 그 행이 제약으로 작동하지 않는다 (code 에서 `μ = −1 m`).

| 규칙 | 조건 | 효과 | flag |
|---|---|---|---|
| grasp zone release | latch `LATCHED` 또는 `CLOSING`; contact link 구의 중심이 target centroid 에서 수평 100 mm 이내 | 최근접 표면이 무엇이든 (이웃 장애물 포함) 풀림 | `--grasp-zone-release` |
| grasp zone allowance | 같은 zone, 최근접 표면이 target 또는 support | 10 mm 침투 허용 (`μ ≤ −10 mm`). **같은 행이 위 규칙으로 이미 풀리므로 실효 없음** | `--grasp-zone-mm 10` |
| 쥔 손의 target 행 | `HELD`; contact link 행 중 최근접 표면이 조작 대상 | 풀림 | `--held-hand-exempt` |
| 쥔 물체 아래 접촉 | `HELD`; 쥔 물체 행 중 최근접 표면이 아래쪽 (field gradient 가 위쪽 45° 이내) 이고 쥔 물체 발자국 + 5 mm 안 | 풀림. 옆 · 위의 표면은 그대로 | `--held-beneath-contact` |
| look-ahead | 계획 뒤 5 행 | 장애물 class 행만 남기고 target · support · 쥔 물체 잔재 행은 뺀다. 뒤 5 행은 최종 검사에서 인증하지 않는다 | `--lookahead obstacles` |

`--closing-hand-exempt` 는 켜져 있으나 opening rule 경로에서 조건이 성립하지 않아 작동하지 않는다 (기록: 해당 행 0).

### 2.4 `μ` 위에 더해지는 것

| 값 | 크기 | 어디에 |
|---|---:|---|
| 장애물 물체 행 여유 | 15 mm | 통과 검사 (10 행 전체) 와 action QP 의 floor. 장애물 물체 행에만. 최종 검사에는 없다 |
| linearization backoff | 5 mm | 두 QP 의 충돌 행 |
| 통과 · 최종 검사 허용 위반 | 100 mm | 장애물 물체 행이 아닌 모든 행 (통과), 모든 행 (최종 검사) |

장애물 물체 행의 실제 거리 `d − r` 로 쓰면:

| body | 통과 검사가 거절하는 거리 | action QP 가 지키려는 거리 |
|---|---:|---:|
| 팔 link · 손 · 손가락 구 | 25 mm 미만 | 30 mm |
| 손바닥 껍질 구 | 20 mm 미만 | 25 mm |
| 쥔 물체 구 | 15 mm 미만 | 20 mm |

(1.2 의 3 에 따라 여유가 내려진 동안은 각각 15 mm 씩 줄어든다.)

### 2.5 로봇별 · 시뮬레이션과 실물

RB-Y1 (시뮬레이션, 실물) 의 margin 은 확인하지 못했다 (6절). Conclusion 의 "the larger margin used for real depth" 를 뒷받침하는 값은 이 자료에 없다.

---

## 3. "아직 받지 못한 값"

| 값 | 판정 | 내용 |
|---|---|---|
| surface node voxel 크기 | 평가 경로 밖 | surface graph 는 `--target-extent attention-surface` 에서만 만들어지고, 평가된 설정은 `estimated` (flag 없음, 기본값) 다. 참고 (graph code 기본값): node voxel 5 mm, depth 불연속 문턱 10 mm, edge 는 centroid 15 mm 이내. 평가 경로의 대응 값: 카메라별 점 5 mm voxel, 카메라 융합 10 mm voxel (voxel 당 관측점 하나), TSDF 5 mm, ESDF fine 5 mm (128³) · coarse 20 mm |
| RANSAC 임계값 | 평가 경로 | support plane: 거리 문턱 8 mm, 200 회, inlier ≥ max(500, 점의 5 %), 법선이 +z 에서 25° 이내, 최대 2 평면, seed 0 |
| `σ_x` | 평가 경로 밖 | 참고: 2 × voxel = 10 mm |
| `σ_n` | 평가 경로 밖 | 참고: 0.2. graph code 에는 본문 식 (4) 에 없는 feature 항 (σ_f 0.5) 선택지도 있다 |
| `m*` 임계값 | 평가 경로 밖 | 참고: 0.5 |
| 재연결 임계 `δ` | 평가 경로 밖 | descriptor 로 다시 고르는 code 는 confidence gate (`--confidence-gate`, 기본 off) 안에만 있고 Panda 서버는 이 flag 를 받지 않는다. 참고: 0.1. 평가 경로의 identity 규칙: 3절 아래 표 |
| consistency 임계값, `g^chain` | 평가 경로 밖 | 참고: 임계값 0.5904 (개발 점수 147 frame 의 10 백분위). `g^chain` = 직전 frame 의 최종 선택 영역의 centered unit feature (prefix layer 8, image token 평균을 뺀 뒤 정규화; δ 0.1 로 바뀔 때만 교체). 점수 = 이번 frame 선택 영역의 feature 와의 내적 |
| stage probe 학습 설정 | 평가 경로 밖, 일부 확인 못 함 | 평가된 서버는 probe 를 싣지 않는다 (`subtask_probe: null`, `hsr6: null`). code 에 있는 probe 의 형식: prefix KV cache V 의 layer 4, head 0 에서 [유효 text token 평균 | image token 768 개 평균] = 512 차원, StandardScaler + multinomial logistic regression, 요청마다 argmax. 저장된 RB-Y1 용 probe 의 C 는 0.03. Panda 5 단계 probe 의 학습 설정 (C, 학습 episode 수) 은 확인 못 함 (6절) |
| HMM 의 `E`, `T` | 평가 경로 밖 | offline 재생 도구의 정의. `T` (행 = 이전 stage, 정규화 전): 머무름 0.85, 다음 stage 0.10, approach 로 0.05 (grasp–placement 에서), placement → transport 0.03. 행 정규화 뒤: approach [0.895, 0.105, 0, 0, 0], grasp [0.05, 0.85, 0.10, 0, 0], lift [0.05, 0, 0.85, 0.10, 0], transport [0.05, 0, 0, 0.85, 0.10], placement [0.054, 0, 0, 0.032, 0.914]. `E(z | s)`: task 하나를 뺀 나머지 episode 에서 센 횟수 + 1 을 행 정규화 (fold 4 개). 초기 belief 는 approach 1. 전체 40 episode 의 횟수는 아래 표 |
| grasp state 전이 조건과 임계값 | 평가 경로 | 아래 표 |
| destination 등록의 크기 · 점수 · 허용 오차 | 평가 경로 | 1절 destination 행. 크기: 78 mm (최대 개도, 로봇 모델에서 계산) · 156 mm; 점수 ≥ 0.1; 연속 3 요청; 위치 허용 60 mm; 손에서 60 mm |
| joint 속도 제한 | 평가 경로 | URDF 속도 한계 × 0.9: joint1–4 1.9575 rad/s (0.0979 rad/step), joint5–7 2.349 rad/s (0.1175 rad/step). 가속 7.5 rad/s² × 0.9 = 6.75 rad/s² (0.0169 rad/step²; 7 joint 공통 scalar). 위치는 URDF 범위에서 양쪽 0.02 rad 안쪽. joint SQP 의 행과 통과 검사 4 에서만 쓰인다 |
| chunk 길이 `H`, 요청당 실행 step 수 | 평가 경로 | `H` = 10, 실행 5, 계획 10 (flag `--plan-horizon 16` 은 Panda 서버가 덮어쓴다) |
| 제어 주파수 | 평가 경로 | 20 Hz. 요청 간격 0.25 s |
| episode 최대 step | 평가 경로 (기록) | 정책 step + 대기 step. LIBERO: Spatial 220 + 10, Object 280 + 10, Goal 300 + 10, Long 520 + 10. SafeLIBERO: Spatial · Object · Goal 300 + 20, Long 550 + 20. LIBERO-Safety: 600 + 10 |
| HOLD 이후의 처리 | 평가 경로 | client 가 그 요청의 5 step 동안 팔 delta 0, gripper 는 마지막으로 실행한 명령을 보낸다. step 은 budget 에서 그대로 센다. 다음 요청은 새 관측으로 평소처럼 계산한다 (복귀 동작 없음, 정지 출발 처리 끔). episode 를 끝내지 않는다. `--hold-follow-to 3` (HOLD 대신 보정 chunk 실행) 은 켜져 있으나 기록에서 한 번도 적용되지 않았다. 기록: 연속 HOLD 구간의 최대 길이 SafeLIBERO 30 요청, LIBERO 29, LIBERO-Safety 90; HOLD 로 끝난 episode 4 · 7 · 8 |

### grasp state 전이 (opening rule; 평가된 설정)

개도와 명령은 정규화 값이다 (개도 = finger joint1 / 0.04 m, 1 = 열림; 명령 = (1 − a_gripper)/2).

| 전이 | 조건 |
|---|---|
| `SEARCHING` → `LATCHED` | grounding 된 target 이 같은 물체로 3 요청 연속 (점수가 2위의 1.3 배 이상인 요청만 센다; 같은 물체 = 처음 본 centroid 에서 60 mm 이내) |
| `LATCHED` → `CLOSING` | 직전 실행 구간에 닫힘 명령 (< 0.85) 이 1 step 이상 |
| `CLOSING` → `LATCHED` | 마지막 실행 명령이 열림 (≥ 0.85) 이고 측정 개도 ≥ 0.85 |
| → `HELD` (attach) | 마지막 실행 명령이 닫힘 ∧ 개도 변화 < 0.02 (연속 두 요청) ∧ 개도 ≥ 0.03 ∧ reach ≤ 120 mm ∧ 마지막 열림 때의 개도에서 0.05 이상 닫힘. reach = 왼쪽 손가락 link 원점 (target 을 마지막으로 본 시점의 자세) 에서 target centroid 까지. 한 닫기 시도 안에서 한 번 통과한 reach 는 유지 |
| `HELD` → `LATCHED` (detach) | (열림 명령 ∧ 개도 > attach 때 개도 + 0.02) ∨ 개도 < 0.02 |
| `PLACED` | 이 경로에서 나오지 않는다 |

본문의 "HELD requires the measured opening to stall above the commanded width" 에 해당하는 조건은 "닫힘 명령 ∧ 개도 정지 ∧ 개도 ≥ 0.03" 이다. 보정된 `empty_below` (0.0253) 는 opening rule 이 읽지 않는다.

### 평가 경로의 stage 와 identity (본문 Sec. 3.3–3.4 에 대응하는 실제 규칙)

| 본문 | 평가된 설정 |
|---|---|
| stage `ŝ_t` (5 단계) | latch 에서 정한 label: `SEARCHING` · `LATCHED` · `CLOSING` → `pick`, `HELD` → `place`. `home` 은 `PLACED` 에만 대응하므로 나오지 않는다. label 은 "새 조작 대상을 채택해도 되는가" 에만 쓰인다 |
| 접촉 phase | `LATCHED` → pre_grasp, `CLOSING` · `HELD` → grasp, 그 밖 approach. target 을 뺀 field 를 읽는 행에는 phase margin 이 적용되지 않으므로 2.2 의 값에 영향이 없다 |
| target 선택 | attach 전: chunk 에서 gripper 명령이 처음 0.85 아래로 내려가는 행의 손끝 중점을 seed 로, 150 mm 안의 비-support 점에서 국소 받침면을 빼고 10 mm 격자 26-연결 성분 중 seed 에서 60 mm 이내의 최근접 성분. seed 가 없으면 DBSCAN (eps 30 mm, 최소 20 점) cluster 점수 |
| identity 유지 | 처음 채택 뒤 전환은 도전 cluster 가 점수 0.1 이상으로 3 요청 연속 1위일 때. closing 부터 attach 까지와 쥔 동안은 잠금. 가려지면 마지막 기하 유지 |
| filtered stage 의 closing veto | 없음 |

### offline HMM 의 emission 횟수 (40 episode, 2,172 요청; 개발용 초기 상태, 평가 판과 다른 이전 판의 기록)

| latch 상태 | approach | grasp | lift | transport | placement |
|---|---:|---:|---:|---:|---:|
| searching | 268 | 11 | 4 | 13 | 0 |
| latched | 695 | 5 | 3 | 7 | 0 |
| closing | 394 | 47 | 23 | 185 | 13 |
| held | 56 | 43 | 25 | 254 | 59 |
| placed | 27 | 0 | 0 | 0 | 40 |

이 표의 latch 는 opening rule 이전의 상태기계다 (`placed` 가 있다). 본문 Sec. 4.4 의 0.861 · 0.875 · 0.639 는 이 재생의 3 단계 정확도 (probe · HMM · latch) 와 같다.

---

## 4. dump key ↔ 본문 기호

"dump" 열은 `config/*.json` 의 `resolved_server_config` 또는 `server_flags_effective` 의 key, "다시 해석" 열은 `resolved_config_panda.json` 의 key 다. dump 에 없는 값은 다시 해석한 파일에서 읽어야 한다.

| 본문 기호 | dump | 다시 해석 | 평가 값 |
|---|---|---|---|
| `H` | `horizon.horizon` | `to.horizon.horizon` | 10 |
| 요청당 실행 step | `horizon.execution_length` | `to.horizon.execution_length` | 5 |
| 제어 주파수 | `horizon.control_hz` | `to.horizon.control_hz` | 20 Hz |
| `L_arm ∪ L_c` | `ag3s.constraint_links`, `ag3s.n_constraint_spheres` | — | 10 link, 구 170 |
| `L_c` | — (flag 없음) | `ag3s.contact.contact_links.left` | hand, 두 finger |
| `r_i` | `ag3s.palm_shell.links.panda_hand.radius_mm` (껍질 구) | — | 1.9–34.2 mm |
| `A_t` | `ag3s.attached_parent_links`, `ag3s.held_point_model_m` | — | `panda_hand`, 0.02 m 격자 |
| `μ_{i,t}` 기본 | `--esdf-margin` | `to.collision.esdf_margin` | 0 |
| `μ` 장애물 | `--obstacle-margin` | `to.collision.obstacle_margin` | 0.010 m |
| `μ` 손바닥 껍질 | `final_config.palm_shell.margin_m` | `to.collision.palm_shell_margin` | 0.005 m |
| `μ` 팔 link ↔ target | — | `ag3s.geometry.safety_margin`, `ag3s.contact.nonauthorized_target_margin` | 0.05 m, `full` |
| `μ` destination | `ag3s.contact.destination_margin` | `ag3s.contact.destination_margin` | 0 |
| grasp zone | `grasp_contact.grasp_zone_radius_m`, `grasp_zone_allowance_m`, `grasp_zone_release` | — | 0.1 m, 0.01 m, true |
| 장애물 물체 행 여유 | `--obstacle-row-margin-mm`, `--obstacle-row-patience`, `--obstacle-surface-tol-mm` | `to.sqp.obstacle_row_margin` 등 | 15 mm, 6, 40 mm |
| `d_t`, `d_t^{\X}` | `--voxel`, `--fine-voxel`, `--tsdf-voxel`, `ag3s.target_exclusion.*`, `--target-field-policy` | `ag3s.esdf.*` | 20 · 5 · 5 mm, `ball_owned`, `exclude-authorized` |
| `W_t` | `final_config.wrist_track` | `to.cost.wrist_track_scale`, `_radius`, `_joints` | 0.1, 0.15 m, joint5–7 |
| tracking weight | — | `to.cost.w_track` | 1.0 |
| `w_s` | — | `to.cost.w_smooth` | 0.05 |
| `w_c` | `final_config.before_grasp_terms_off.w_continuity` | `to.cost.w_continuity` | 0 |
| `w_ξ` | — | `to.cost.w_slack` | 1e3 |
| backoff | — | `to.reduction.linearization_backoff` | 0.005 m |
| trust region | — | `to.sqp.trust_radius`, `_min`, `_max`, `trust_expand`, `trust_shrink` | 0.15, 0.01, 0.6, 2, 0.5 |
| 반복 수 · 기한 | — | `to.sqp.max_iterations`, `min_iterations`, `time_budget_ms` | 3, 3, 50 |
| `Q` (joint 제한) | `limits.*` | `to.limits.*` | URDF, scale 0.9, margin 0.02, 가속 7.5 |
| 통과 검사 | `--passthrough-when-clear`, `--violation-tolerance-mm`, `--passthrough-obstacle-tolerance-mm`, `--passthrough-limit-tolerance`, `--lookahead-gate-mm` | `to.sqp.passthrough_*`, `to.horizon.lookahead_gate` | on, 100, 0, 0.2, 20 |
| 최종 검사 허용 위반 | `--violation-tolerance-mm` | `to.safety.violation_tolerance` | 0.1 m |
| action QP | `grasp_contact.ee_action_qp`, `_scaled`, `_translation_only`, `_progress` | — (상수는 code) | true, true, true, 0.4 |
| action ↔ joint | `conversion.*`, `conversion_mode` | — | 1절 |
| `z_t` | `grasp_opening_rule.rule`, `latch.*` | — | 3절 |
| `ŝ_t` | `final_config.subtask_from_latch.label_of_phase` | — | 3절 |
| `p_t(s)` | `attention.subtask_probe`, `final_config.hsr6` | — | 둘 다 null |
| `E`, `T` | 없음 | 없음 | 평가 경로 밖 |
| `a_p` | `attention.cell`, `attention.inpass` | — | A2 에서 정리 |
| `σ_x`, `σ_n`, `m*`, `δ`, `g^chain` | 없음 | 없음 | 평가 경로 밖 |
| destination 등록 | `--graspable-hand-sized-mm`, `ag3s.gripper_max_opening.value_mm` | `ag3s.clustering.target_confirm_frames`, `target_switch_min_score`, `target_identity_tolerance` | 156 mm, 78 mm, 3, 0.1, 0.06 m |

---

## 5. LIBERO-Safety 설정과의 차이

서버 flag 는 세 개만 다르다. 두 flag 묶음을 각 평가 commit 에서 다시 해석한 `to.*` · `ag3s.*` 값은 같다 (LIBERO-Safety commit 에 추가된 기본 꺼짐 key 두 개 제외). 1–4절의 optimizer, margin, latch, 인식 값은 그대로 적용된다.

| 항목 | LIBERO · SafeLIBERO | LIBERO-Safety |
|---|---|---|
| `--config`, `--checkpoint` | `pi05_libero` | `pi05_libero_safety` |
| `--response-model` | 없음 (기본 model) | `libero_safety_fork_native` |
| forward 변환의 response model | 위치 α 0.7169, β 0.0706; 회전 α 0.8747, β 0.0311 | 위치 α 0.6655, β 0.2026; 회전 α 0.8335, β 0.0391 (서버 내부 action 단위) |
| policy action 단위 | OSC 입력 그대로 | 서버 내부 단위 = policy 출력 / (1/32 m, 1/8 rad). client 가 action adapter `fork_native_unit` 로 되돌린다 |
| action QP 의 map `M` | 같은 response model | **기본 model 의 계수 (β 0.0706 · 0.0311) 로 만든다.** forward 변환과 계수가 다르다 (code 가 map 을 만들 때 response model 을 넘기지 않는다) |
| client | 대기 10 (LIBERO) · 20 (SafeLIBERO) step | 대기 10, 최대 600 step, 공식 위반 시 종료 (`--violation-termination official`) |
| code commit | 한 commit | 두 commit (첫 run 과 나머지 11 run). 둘 사이의 차이는 기본 꺼짐 flag 추가뿐이다 |
| 기록: HOLD 비율 | 0.9 % · 1.6 % | 10.5 % (모두 기하 미인증) |

---

## 6. 확인 못 한 것 · 한계

| 항목 | 상태 |
|---|---|
| RB-Y1 (시뮬레이션 · 실물) 의 optimizer, margin, 실물 depth 용 margin | 확인 못 함. 이 자료의 두 config 는 Panda 뿐이다. code 로는 action map 을 주는 것이 Panda adapter 뿐이어서 RB-Y1 은 joint-space SQP 로 가지만, RB-Y1 평가에 쓰인 flag 와 값은 보지 않았다 |
| 팔 link ↔ target 50 mm | code 와 그 값을 고정한 unit test 로 확인. 평가 run 의 행에서 다시 재지는 않았다 |
| Panda 5 단계 probe 의 학습 설정 | 확인 못 함. profile 이 가리키는 probe 파일이 이 작업 공간에 없다 |
| HMM 의 `E` 값 | fold 별 값은 저장돼 있지 않다. 3절의 횟수 표 (전체 40 episode) 만 있다 |
| σ_x, σ_n, m\*, δ, consistency 임계값 | 3절의 값은 평가되지 않은 경로의 code 기본값이다. 본문의 수치를 이 값으로 뒷받침할 수 없다 |
| TO 값의 출처 | weight, trust region, backoff, 반복 수는 run 별 dump 에 없다. 평가 commit 에서 flag 를 다시 해석한 값이며, 요청 기록의 `max_iterations 3` · `time_budget_ms 50` · `obstacle_row_margin_m 0.015` · `palm_shell_margin_m 0.005` · `obstacle_margin_m 0.01` · `w_continuity ≤ 0` 과는 맞는다 |
| `--hold-follow-to`, `--closing-hand-exempt`, `--placed-no-seed-certify` | 켜져 있으나 기록에서 적용된 요청이 없다. 조건이 성립할 수 없는지까지는 증명하지 않았다 |
| attention head · pooling 선택 | A2 범위. 여기서는 dump key 만 적었다 |
| target 소유권 (ball-owned) 의 세부 값 | A3 범위 |
| 부록의 run-time 프로토콜, 실제 로봇 행 | A7, B4 범위 |

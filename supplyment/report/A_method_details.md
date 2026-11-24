# A. Method Details

본문 Sec. 3 의 순서와 기호를 따른다. 본문이 "(supplement)" 라고 적은 문장마다 절차, 파라미터 값, 그림 · 표를 붙였다. 로봇은 별도 표시가 없으면 Panda (LIBERO · SafeLIBERO · LIBERO-Safety) 다. 소규모 표본으로 센 값은 표본 크기를 함께 적었다. 시각 자료를 만들며 바꾼 값과 이후 연구 개발에서 본문을 고칠 항목은 [paper_revision.md](../paper_revision.md) 에 모았다.

| 절 | 본문 위치 | 내용 |
|---|---|---|
| A.1 | Sec. 3.1 | constrained bodies, 충돌 구 모델, attached object 의 구 |
| A.2 | Sec. 3.2 | attention head 선택, point-wise score (식 3), surface graph (식 4), segmentation (식 5) |
| A.3 | Sec. 3.3 | centered region descriptor (식 6), reassociation, consistency check |
| A.4 | Sec. 3.4 | stage estimation (probe, grasp state, HMM 식 7), destination, target-removed map 과 ownership, 식 (8) 접촉 규칙, attachment · placement · release, margin |
| A.5 | Sec. 3.5 | Panda action ↔ joint 변환 |
| A.6 | Sec. 3.5 | constrained action refinement: 목적함수, `W_t`, trust region, final check, 고정 파라미터 |
| A.7 | Sec. 4.4 | run-time 측정 프로토콜 |
| A.8 | Sec. 3 전체 | 요청 하나의 처리 순서 (pseudocode) |

---

## A.1 Constrained bodies (Sec. 3.1)

> 본문: "The same representation covers the Panda and RB-Y1 (supplement)."

### A.1.1 Panda 충돌 구

구 170 개, link 10 개. base `panda_link0` 에는 구가 없다. 반지름 단위 mm (min / median / max).

| link | 구분 | 구 수 | 반지름 | 출처 |
|---|---|---|---|---|
| panda_link1 | arm (`L_arm`) | 4 | 55.0 / 60.0 / 60.0 | cuRobo `franka.yml` |
| panda_link2 | arm | 4 | 55.0 / 55.0 / 55.0 | 〃 |
| panda_link3 | arm | 4 | 50.0 / 52.0 / 60.0 | 〃 |
| panda_link4 | arm | 4 | 52.0 / 52.0 / 55.0 | 〃 |
| panda_link5 | arm | 13 | 22.0 / 22.0 / 50.0 | 〃 |
| panda_link6 | arm | 3 | 45.0 / 45.0 / 45.0 | 〃 |
| panda_link7 | arm | 5 | 20.0 / 24.0 / 45.0 | 〃 |
| panda_hand | contact (`L_c`, palm) | 18 | 22.0 / 22.0 / 23.0 | 〃 (hand 축) |
| panda_hand | contact (palm shell) | 111 | 1.89 / 13.89 / 34.19 | hand collision mesh 에 맞춘 구 |
| panda_leftfinger | contact (finger) | 2 | 11.0 | cuRobo `franka.yml` |
| panda_rightfinger | contact (finger) | 2 | 11.0 | 〃 |

합계: arm 37 + palm 129 + finger 4 = 170. contact link `L_c` = `panda_hand`, `panda_leftfinger`, `panda_rightfinger` (구 133). depth 에서 로봇 화소를 지우는 self-filter 는 별도 구 모델 (4,271 개) 을 쓴다.

그림: [Panda 구 170 개 (arm / palm / finger 색 구분, palm frame 확대)](../supp_handoff/items/A1/fig_a1_panda_spheres.png) · 구별 좌표 [spheres_panda_all.csv](../supp_handoff/items/A1/spheres_panda_all.csv)

RB-Y1 의 구 구성은 [A1 notes §2](../supp_handoff/items/A1/notes.md) 와 [그림](../supp_handoff/items/A1/fig_a1_rby1_spheres.png) 에 있다.

### A.1.2 열린 finger 사이 grasp 면을 덮지 않는 배치

> 본문: "their spheres leave the grasp-facing surfaces between the open fingers uncovered."

palm frame 에서 `u` = finger 가 닫히는 축, `tip` = fingertip 방향, `half` = 열린 finger 의 안쪽 구 면까지의 `|u·p|` 최소, `z_bot` = palm mesh 바닥면. palm shell 구를 만들 때 (`face_cos` 0.5, overflow 5 mm):

1. 덮을 대상에서 grasp 면을 뺀다: palm 겉면 표본 중 `|u·p| < half` 이고 법선 `n·tip > 0.5` 인 것.
2. keep-out: 구가 `{|u·p| ≤ half, tip·p ≥ z_bot}` (열린 finger 사이, palm 바닥면보다 fingertip 쪽) 에 들어가지 않는다. 구는 옆과 뒤로만 overflow 까지 나온다.

| | Panda |
|---|---|
| finger 를 연 값 | finger joint 0.04 m |
| `half` | 39.0 mm |
| 열린 finger 사이 간격 (2 × half) | 78.0 mm (= `gripper_max_opening`) |
| `z_bot` (palm frame) | 65.96 mm |
| grasp 면으로 빠진 겉면 표본 | 2,729 |
| palm shell 구가 keep-out 에 들어간 깊이 (최대) | 0.000 mm |
| finger 구가 keep-out 에 들어간 깊이 | 0 (구 면이 ±39.0 mm) |

### A.1.3 Attached object `A_t` 의 구

> 본문: "spheres covering its pre-closure surface form A_t and move with the hand."

1. 입력: grasp 로 가려지기 전 마지막으로 관측된 frame 의 target 표면 점 (base frame). 반경 20 mm 안 이웃이 3 개 미만인 점은 버린다.
2. support 평면 frame 에서 간격 `s` = 20 mm 격자로 나눈다.
3. 점이 있는 footprint column 마다 바닥부터 가장 높은 점까지 채운다 (바닥 = 가장 낮은 점이 support 에서 −s … 100 mm 안이면 support 평면, 아니면 가장 낮은 관측 점). footprint 안 구멍은 2-D 로 메운다.
4. 6-이웃 중 빈 칸이 있는 voxel 마다 voxel 중심에 구 하나, 반지름 `s·√3/2` = 17.32 mm.
5. 구를 palm link (`panda_hand`) frame 으로 옮겨 붙인다. 이후 hand 와 함께 움직인다.
6. support 가까이의 구는 support 법선 방향으로 들어 올려 support 의 거리장 표면 띠 위에 둔다.

구 수는 물체 크기와 격자로 정해진다. 표본 (SafeLIBERO-Spatial Level I · II, 40 episode 의 held 구간 44 개): 구 수 34 / 74 / 135 (min / median / max), 반지름 모두 17.321 mm. attached 구는 같은 구 모델로 depth 에서 함께 mask 된다.

그림: [held 요청의 로봇 구 + attached 구 71 개, image 투영](../supp_handoff/items/A1/fig_a1_held_object.png) (점 155 개 → voxel 71 개 → 구 71 개, 물체 108.5 × 107.5 × 49.5 mm) · [held_spheres_panda_example.csv](../supp_handoff/items/A1/held_spheres_panda_example.csv) · [held_spheres_panda_stats.csv](../supp_handoff/items/A1/held_spheres_panda_stats.csv)

---

## A.2 Attention-guided 3D segmentation (Sec. 3.2)

### A.2.1 Attention head 와 query pooling 선택

> 본문: "We select the head and query pooling once per policy on development rollouts, using the calibrated location of subsequent gripper closure as a self-supervised signal: the selected unit maximizes its log-likelihood relative to a uniform map (supplement)."

**기준.** 후보 unit `u` = (layer, head, action query pooling):

```
S(u) = (1/|T|) · Σ_{(t,v)∈T} log( (P/|N|) · Σ_{p∈N(Π_{t,v}(p_c))} max(A^u_{t,v}[p], 1e-8) )
```

- `A^u_{t,v}`: policy call `t`, view `v` 에서 action query 10 개의 image token attention (first denoising step), pooling 후 그 view 의 `P` = 256 patch (16 × 16) 에서 합 1 로 정규화. pooling: `last` = 마지막 action token, `mean` = token 평균.
- `p_c`: 성공 episode 에서 로봇이 운반하는 grasp 의 end-effector 위치 (마지막 release 직전의 open → close 전환).
- `Π_{t,v}(p_c)`: 그 이전 call `t` 의 view `v` 에서 `p_c` 가 놓이는 patch. proprioception (forward kinematics) 과 camera calibration 만 쓴다 (pixel label 없음).
- `N`: 3 × 3 patch 이웃 (`|N|` = 9). uniform map 의 점수는 0 이다.
- `T`: pre-grasp call × view (head, wrist) 중 `p_c` 가 image 안에 투영되고 가려지지 않은 것 (관측 depth 가 `p_c` 보다 30 mm 넘게 앞이면 가려짐).
- 점수가 가장 높은 unit 을 고른다.

**후보와 자료.**

| | 값 |
|---|---|
| 후보 | 18 layer × 8 head × {last, mean} = **288 unit** |
| 선택용 rollout | LIBERO-Spatial task 0–3, 개발용 초기 상태 0, policy sampling seed 3 개 → 12 episode, (call, view) 205 항 |
| held-out 확인 | LIBERO-Spatial task 4, 6–9 × seed 3 = 15 episode, (call, view) 491 표본; ground-truth segmentation 은 채점에만 사용 |
| 일관성 확인 | SafeLIBERO-Spatial 의 π0.5 alone rollout (342 항) 에서도 같은 unit 선택, 288 unit 순위의 Spearman ρ 0.92 |

**결과 (π0.5-LIBERO).** 기준이 고른 unit 은 **`last:L12H3`** 이다 (layer · head 는 0-based).

| 규칙 | 고른 unit | held-out target 식별 (top patch 가 target) [95 % CI] | 같은 모양 bowl 과의 혼동 |
|---|---|---|---|
| 본 기준 (S(u) 최대) | last:L12H3 | 0.619 [0.555, 0.690] | 0.002 |
| ground-truth identity 기준 (상한 참고) | mean:L12H3 | 0.553 [0.493, 0.613] | 0.001 |
| GT 물체 위 attention mass (KNOWS 방식) | last:L8H2 | 0.254 [0.182, 0.330] | 0.083 |
| spatial entropy (Kang 방식) | mean:L7H7 | 0.022 [0.004, 0.044] | 0.003 |

CI: episode bootstrap 2,000 회. 기준 순위와 ground-truth identity 순위의 Spearman ρ = 0.56 (288 unit).

후보 전체 점수표: [unit_scores.csv](../supp_handoff/items/A2/unit_scores.csv) (열: pooling, layer, head, `score_libero_cal`, `score_safelibero_cal`, `target_identification_eval`). 상위 5 개:

| pooling | layer | head | S (LIBERO 선택용) | S (SafeLIBERO 확인) | held-out 식별 |
|---|---|---|---|---|---|
| last | 12 | 3 | 2.533 | 2.080 | 0.619 |
| mean | 12 | 3 | 2.294 | 2.014 | 0.553 |
| mean | 9 | 5 | 2.120 | 1.829 | 0.467 |
| mean | 12 | 4 | 2.220 | 1.774 | 0.519 |
| last | 12 | 4 | 2.099 | 1.708 | 0.405 |

**그림.** [선택된 unit 과 전체 head 평균의 비교](figures/A2/fig_head_vs_mean_2col.png). held-out LIBERO-Spatial pre-grasp 요청 5 개 (task 4, 6–9 × seed 3 에서 seed 20261117 로 무작위 추출; 미리 정한 조건: head view 의 target ≥ 64 px, grasp 점이 가려지지 않음, episode 당 1 요청, 성공 여부 미사용). 파랑 = target, 주황 점선 = 같은 모양 bowl, 빨강 + = 이후 grasp 점, 빨간 상자 = 그 patch 의 3 × 3 이웃, 흰 점선 = top patch. map 은 head camera 256 patch 에서 합 1, color scale 은 열마다 공유. 원본 수치: [fig_head_vs_mean.json](../supp_handoff/items/A2/fig_head_vs_mean.json).

| frame | grasp patch 3 × 3 mass: L12H3 | 전체 head 평균 |
|---|---|---|
| 1 | 0.315 | 0.080 |
| 2 | 0.729 | 0.105 |
| 3 | 0.992 | 0.129 |
| 4 | 0.175 | 0.070 |
| 5 | 0.969 | 0.113 |

top patch 가 target 위: L12H3 4/5, 전체 head 평균 0/5. uniform map 의 3 × 3 mass 는 0.035.

### A.2.2 Point-wise attention score (식 3)

- attention 은 first denoising step 에서 읽는다.
- `P` (retained top-ranked patches): non-robot · non-support depth 화소가 60 개 이상인 patch (patch 1,200 px 의 5 %) 중 attention 상위 **5** 개.
- 각 seed patch 의 정규화 mass `a_p / max_{r∈P} a_r` 를 그 patch 의 retained pixel 수 `N_p` 로 나누어 node 의 pixel 수 `N_ip` 만큼 배분한다 (식 3 그대로).
- segmentation 은 seed node 주변 0.15 m ROI 에서 푼다.

### A.2.3 Unified 3D representation 과 surface graph (식 4)

| 항목 | 값 |
|---|---|
| surface node voxel | 5 mm |
| depth 사용 범위 (radial) | ≤ 2.0 m |
| edge 조건 | 같은 image 의 이웃 pixel 이 두 node 를 잇고, depth 불연속 문턱 10 mm 이하; edge 길이 ≤ 3 × voxel = 15 mm |
| `σ_x` | 2 × voxel = 10 mm |
| `σ_n` | 0.2 |
| support plane (RANSAC) | 거리 문턱 8 mm, 가설 200 개 (seed 0), 법선이 +z 에서 25° 이내, inlier ≥ max(500, 점의 5 %), 최대 2 평면, 채택 후 inlier 전체에 SVD 로 다시 맞춤 |
| robot 화소 제거 | self-filter 구 모델의 mask 화소를 버림 |

### A.2.4 Attention-guided segmentation (식 5)

| 항목 | 값 |
|---|---|
| `λ⁺` | 식 3 의 seed unary |
| `λ⁻` | support node 1, 그 외 0 (`κ_support` 1.0) |
| 풀이 | `(Λ + L_G) m* = λ⁺` 를 GPU 에서 |
| membership 문턱 | 0.5 |
| region 선택 | 문턱을 넘은 연결 영역 중 seed mass 가 가장 큰 것 하나 → `R_t` |
| unseeded component | unknown 으로 두고 면제하지 않음 |

**단계 그림 (seed → membership → 영역).** 기록된 SafeLIBERO 요청에 A.2.1 의 선택 unit `last:L12H3` attention 을 읽어 `λ⁺` seed, membership `m*`, 영역 `R_t` 를 차례로 그린 예시: [occluded](demos/fig_sec32_occluded_v3.png) · [obstacle_near](demos/fig_sec32_obstacle_near_v3.png) · [similar](demos/fig_sec32_similar_v3.png). 입력 · 설정 · 표본 수치 (무작위 40 요청) 는 [demos/README.md](demos/README.md) v3 절. 그림은 식 (5) 의 Laplacian 항에 weight `λ_L` = 0.01 을 둔 설정이다 ([paper_revision.md](../paper_revision.md) #1).

---

## A.3 Spatiotemporal 3D object memory (Sec. 3.3)

| 항목 | 값 |
|---|---|
| feature `h_{p,t}` | prefix layer 8 residual-stream feature (본문 Sec. 4.1) |
| centering | frame 의 image token 평균을 빼고 unit length 로 정규화 (식 6), region 의 pixel 수로 가중 합 후 다시 정규화 |
| 기준 `g⋆` | 첫 유효 선택 영역의 centered descriptor (고정) |
| reassociation | `R⋆_t = argmax_{R∈C_t} g_t(R)ᵀ g⋆`. `R⋆_t` 가 다른 component 이고 `g_t(R⋆_t)ᵀg⋆ − g_t(R_t)ᵀg⋆ ≥ δ` 일 때만 `R_t` 를 바꿈. 경계는 다시 그리지 않음 |
| reassociation 임계 `δ` | 0.25 ([paper_revision.md](../paper_revision.md) #16) |
| consistency 임계값 | 0.5904 (개발 frame 147 개의 consistency 점수 10 백분위) |
| `g^chain_{t-1}` | 직전 요청의 최종 target 영역의 centered descriptor |
| consistency 점수 | `g_t(T_t)ᵀ g^chain_{t-1}`. 임계값 미만이면 attachment 전의 새 target 면제를 보류 |
| 가림 | 가려진 target 은 마지막 관측 기하를 유지하고, 그 frame 은 인증된 geometry 로 처리 |
| grasp 중 | closing 부터 attach 까지와 쥔 동안 identity 를 잠그고, 쥔 target 은 닫기 전 기하를 유지 |

**예시 그림.** 손이 target 을 가리는 grasp 전 9 요청 (SafeLIBERO-Long Level II, task 2, init 18) 에서 후보 영역, `g⋆` 와의 유사도, reassociation 결정, consistency 점수: [fig_sec33_reassociation_v4.png](demos/fig_sec33_reassociation_v4.png) · [CSV](demos/sec33_reassociation_v4.csv). 9 요청 모두 선택 영역이 target 위에 있다 (target 비율 ≥ 0.982). 입력 feature 는 prefix layer 8 (GPU 추출, [demos/README.md](demos/README.md) v3 · v4 절).

---

## A.4 Task-conditioned collision constraints (Sec. 3.4)

### A.4.1 Stage probe

| 항목 | 값 |
|---|---|
| 입력 | frozen π0.5 의 prefix layer 4 value projection, text token 평균과 image token 평균을 따로 구해 이어 붙임 (512 차원) |
| 모델 | standardisation + multinomial logistic regression (L-BFGS, 최대 3,000 iteration) |
| 정규화 `C` | {0.003, 0.01, 0.03, 0.1, 0.3} 에서 episode 단위 5-fold cross-validation 으로 0.03 |
| 학습 자료 | π0.5 alone, 장애물 없는 LIBERO-Spatial, task 0–9 × 개발용 초기 상태 1–4 = 40 episode, 839 요청 (approach 369, grasp 99, lift 92, transport 124, placement 155) |
| cross-validated 정확도 | 0.877 (macro-F1 0.825) |

**stage label (simulator 상태 규칙, fitting 전에 고정).**

| stage | 규칙 |
|---|---|
| grasp | target 에 두 finger 가 닿는 닫힘 명령 (`action[-1] > 0`) 의 시작부터 lift 까지 |
| lift | 두 finger 가 target 에 닿고, (target 이 처음 높이보다 2 cm 이상 위 또는 target 이 로봇 외 모든 geometry 와 접촉을 잃음) |
| transport | lift 된 뒤 lift 지점에서 수평 5 cm 이상 이동 |
| placement | lift 뒤 target xy 가 destination 의 xy box (collision geometry 의 world AABB) 안 |
| approach | 그 밖 (grasp 전, 실패한 닫힘, 떨어뜨림, 재시도) |

요청의 label 은 그 요청이 만들어진 관측의 label 이다.

### A.4.2 Grasp state `z_t`

개도는 정규화 값 (finger joint / 0.04 m, 1 = 열림), 명령은 직전 chunk 에서 실제 실행된 마지막 gripper 명령 (`(1 − a_gripper)/2`).

| 전이 | 조건 |
|---|---|
| SEARCHING → LATCHED | 같은 target (처음 본 centroid 에서 60 mm 안) 이 3 요청 연속, 매 요청 1위 점수 ≥ 1.3 × 2위 점수 |
| LATCHED → CLOSING | 직전 실행 구간에 닫힘 명령 (< 0.85) 이 1 step 이상 |
| CLOSING → LATCHED | 명령 ≥ 0.85 ∧ 측정 개도 ≥ 0.85 (닫기 취소) |
| CLOSING → HELD (attach) | 측정 개도가 명령 폭 위에서 멈춤: 닫힘 명령 ∧ 개도 정지 (연속 두 요청의 차 < 0.02) ∧ 개도 ≥ 0.03 (명령 폭 0 보다 위) ∧ 마지막 열림 때 개도에서 0.05 이상 닫힘 ∧ reach ≤ 120 mm. filtered stage 의 veto (A.4.3) 가 없을 때만 |
| HELD → PLACED | 열림 명령 ∧ 개도 > attach 때 개도 + 0.02 (놓음) |
| HELD → LATCHED | 개도 < 0.02 (grasp 를 놓침) |

reach = finger link 원점 (target 을 마지막으로 관측한 시점의 자세) 과 target centroid 의 거리. 한 닫힘 시도 안에서 한 번 통과한 reach 조건은 닫힘 명령이 이어지는 동안 유지한다.

### A.4.3 HMM temporal filter (식 7)

- emission: probe 확률을 그대로 쓴다 (prior 로 나누지 않음) × `E(z_t | s)`.
- `E`: task 하나를 뺀 나머지 episode 에서 센 횟수 + 1 을 행 정규화 (leave-one-task-out).
- `T` (정규화 전): 머무름 0.85, 다음 stage 0.10, approach 로 복귀 0.05 (grasp–placement 에서), placement → transport 0.03, 행 정규화. 초기 belief 는 approach 1.

| 이전 \ 다음 | approach | grasp | lift | transport | placement |
|---|---|---|---|---|---|
| approach | 0.895 | 0.105 | 0 | 0 | 0 |
| grasp | 0.05 | 0.85 | 0.10 | 0 | 0 |
| lift | 0.05 | 0 | 0.85 | 0.10 | 0 |
| transport | 0.05 | 0 | 0 | 0.85 | 0.10 |
| placement | 0.054 | 0 | 0 | 0.032 | 0.914 |

`E` 를 센 grasp state × stage 횟수 (SafeLIBERO-Spatial Level I · II, task 0–3 × 개발용 초기 상태 0–4 = 40 episode, 2,172 요청):

| grasp state | approach | grasp | lift | transport | placement |
|---|---:|---:|---:|---:|---:|
| SEARCHING | 268 | 11 | 4 | 13 | 0 |
| LATCHED | 695 | 5 | 3 | 7 | 0 |
| CLOSING | 394 | 47 | 23 | 185 | 13 |
| HELD | 56 | 43 | 25 | 254 | 59 |
| PLACED | 27 | 0 | 0 | 0 | 40 |

**Stage veto.** 닫기 시도 안에서 filtered stage `ŝ_t` 가 approach 를 벗어났다가 다시 approach 로 돌아오면 그 시도의 attachment 를 막는다. 측정 개도가 명령 폭 위에서 멈춘 (물체를 쥔) 뒤에는 그 시도에서 veto 하지 않는다. 40 episode replay (닫기 시도 84 개) 에서 veto 가 걸린 9 시도 중 7 개는 attach 로 이어지지 않은 시도였고, attach 된 뒤 episode 가 성공한 시도에 걸린 veto 는 없었다: [stage_veto/README.md](demos/stage_veto/README.md) v2 절 · [그림](demos/stage_veto/fig_stage_veto_v2.png) (5 stage 를 모두 지나는 두 episode 의 `p_t`, `b_t`, `ŝ_t`, `z_t`). 규칙 세부는 [paper_revision.md](../paper_revision.md) #12, #15.

혼동 행렬 (probe argmax, fused): [stage_confusion.csv](../supp_handoff/items/B7/stage_confusion.csv), grasp state 대 정답 stage: [grasp_state_vs_true_stage.csv](../supp_handoff/items/B7/grasp_state_vs_true_stage.csv). 정확도는 B 절 (Sec. 4.4) 에 있다.

### A.4.4 Destination 등록

| 항목 | 값 |
|---|---|
| 등록 시점 | 물체를 쥔 동안 (`z_t` = HELD) 이고 `ŝ_t` ∈ {transport, placement} |
| 후보 | cluster 점수 1위 (점수 = 0.7 × 평균 attention + 0.3 × 공간 일관성, 0.1 이상) |
| "too large to be grasped" | 가장 좁은 주축 폭 > 78 mm (최대 개도) 이고 가장 긴 주축 폭 > 156 mm, 또는 hand 구에서 60 mm 넘게 떨어진 cluster |
| 지속 | 같은 물체 (centroid 60 mm 안 또는 60 mm 넓힌 AABB 안) 가 3 요청 연속 |
| 기하 | 갱신마다 교체 (누적하지 않음) |

**예시.** SafeLIBERO-Spatial Level I, task 1, init 8, 요청 23–25 (HELD, transport): 잡기에 너무 큰 후보가 3 요청 연속 유지되어 destination 으로 등록된다 (extents 97.1 × 132.8 × 212.6 mm, attention 0.231). [fig_destination.png](demos/destination/fig_destination.png) · [README](demos/destination/README.md). 이 예시의 stage 는 grasp state 와 손 이동 규칙으로 정했다 ([paper_revision.md](../paper_revision.md) #18).

### A.4.5 Target-removed map 과 ownership

> 본문: "Ownership is assigned to the nearest target or non-target surface sample; voxels assigned to neighboring surfaces remain obstacles (supplement)."

**두 field 의 생성 (요청 1 회).**

1. 두 camera (third-person, wrist) 의 robot-masked depth 를 TSDF 에 적분한다.
2. roi-carve: 관심 영역 (target · destination · hand 실행 경로의 AABB ± 0.10 m) 안에서 이번 frame 의 depth ray 가 그 뒤를 본 점유 voxel 을 free 로 쓴다.
3. fine window 를 놓는다.
4. scene field `d_t` 의 coarse · fine tier: seed → distance transform.
5. target-removed fine tier: 같은 fine TSDF 에서 seed → **ownership 으로 고른 seed `X` 삭제** → distance transform → 부호 교정. 이것이 `d_t^{\X}` 다.

**Ownership 절차** (`vs` = fine voxel 5 mm, `c` = voxel 중심).

- target sample `P_T`: target 표면 점.
- non-target sample `P_O`: 융합 point cloud (robot self-filter 뒤) 에서 support plane inlier 와 target 점 (target point index, 또는 target 점에서 5 mm 안) 을 뺀 것. 표면 sphere fit 이 받아들여진 요청에서는 target 자신의 표면으로 보이는 점 (`d_t(p) + vs ≤ d_c(p)`) 을 더 뺀다.
- 판정 범위 (exclusion ball): 중심 = target sample 의 sphere fit 중심 (fit 이 물러나면 centroid), 반지름 `R = max(중심에서 target sample 까지 최대 거리, fit 반지름) + vs`, floor `z_min` = 받치는 support plane z + vs.
- ball 안 · floor 위의 seed voxel 마다 최근접 거리 `d_T(c) = min_{p∈P_T}‖c − p‖`, `d_O(c) = min_{p∈P_O}‖c − p‖` 로 아래 순서대로 배정한다.

| 순서 | 조건 | 배정 | 처리 |
|---|---|---|---|
| 1 | `min(d_T, d_O) > 3·vs` (15 mm) | 어느 sample 에도 속하지 않음 | 삭제 |
| 2 | `|d_T − d_O| ≤ vs` (5 mm) | 경계 (tie) | 보존 (장애물) |
| 3 | `d_T < d_O` | target | 삭제 (`X`) |
| 4 | 그 밖 | 이웃 표면 | 보존 (장애물) |

- 부호 교정: 삭제 voxel 과 target 쪽 비-seed voxel 중 `|d| > 1.5·vs` (7.5 mm) 인 것은 양수로 바꾼다. 보존된 seed 에서 7.5 mm 안은 그대로 둔다.
- 조회: window 밖은 `d_t`, window 안은 `min(f(p), max(d_t(p), b(p)))` (`f` = target-removed fine tier, `b` = window 경계까지 거리). `d_t^{\X}` 는 contact link 구만 읽는다 (A.4.6).

**값.**

| 항목 | 값 |
|---|---|
| coarse ESDF voxel / grid | 20 mm / 128³ (2.56 m 입방, workspace 중심 고정) |
| fine ESDF voxel / grid | 5 mm / 128³ (0.64 m 입방, 요청마다 contact link 구 · 실행 구간 · target AABB 를 담도록 배치) |
| `d_t` 조회 | `min(coarse, fine)` (fine 은 window 안) |
| TSDF voxel | 5 mm (두 TSDF) |
| TSDF truncation | 60 mm (coarse tier 용) / 30 mm (fine · target-removed tier 용) |
| TSDF 누적 | episode 안에서 요청마다 누적, 감쇠 없음 (decay 1.0), 관측 weight 1.0 |
| robot 화소 | depth 0 (미관측) 으로 적분 |
| 미관측 영역 조회 | 장애물 없음으로 답함 |
| depth 사용 범위 | 0.05–3.0 m |
| ownership 거리 상한 / tie | 15 mm / 5 mm |
| ball · floor 여유 | 5 mm |
| 부호 교정 문턱 | 7.5 mm |
| grid 밖 조회 | +0.4 m |
| ESDF backend | cuRobo `Mapper` (block-sparse TSDF), seeding `gather`, solver `pba` |

**그림.** 같은 수직 단면에서 `d_t` 와 `d_t^{\X}` (color scale −20…60 mm, 굵은 선 = `d ≤ 0` 경계, 가는 선 = 10 mm 간격) 와 seed 배정.

- [on_cabinet](../supp_handoff/items/A3/fig_a3_slice_on_cabinet.png): LIBERO-Spatial task 9 (bowl 이 wooden cabinet 위), 초기 상태 16, 요청 8. ball 반지름 67.2 mm, ball 안 seed 2,936 중 삭제 1,852 (target 1,269 / 미배정 583), 보존 1,084 (이웃 632 / tie 452). bowl 벽 자리는 `d_t^{\X}` 에서 양의 거리가 되고 (`X` voxel 의 중앙값 0 → 10.0 mm), 붙어 있는 cabinet 상판은 `d ≤ 0` 으로 남는다. ball 밖에서 바뀐 seed 0.
- 배열 · 수치: [slice_fig_a3_slice_on_cabinet.json](../supp_handoff/items/A3/slice_fig_a3_slice_on_cabinet.json). 기록된 target sample 과 non-target sample 로 위 순서를 다시 계산하면 기록된 배정과 voxel 단위로 일치한다.

표본 빈도 (LIBERO-Spatial 1 run 의 요청 275 개 중 ownership 기록 186 개): ball 안 seed 대비 삭제 66.9 %, 이웃 보존 20.9 %, tie 보존 12.2 %.

### A.4.6 Link- and stage-specific queries (식 8)

계산 형태 (구 `i`, waypoint `k`):

```
h_ik = δ_i(c_i(q_k)) − r_i − μ_ik
δ_i  = d_t^{\X}   i ∈ L_c  ∧  ŝ_t ∈ {approach, grasp}   (attachment 전)
     = d_t        그 외 (arm link 는 항상 d_t)
```

면제는 contact link 와 approach · grasp 두 stage 에만 적용되므로, 잘못 풀린 표면은 grasp 전에 hand 에만 노출된다.

**면제 timeline.** 40 episode replay (2,172 요청) 에 식 (8) 을 적용하면 contact link 면제가 켜진 요청은 1,434 (approach 1,380, grasp 54) 이고, attachment 전인데 `ŝ_t` 가 lift · transport · placement 로 넘어가 면제가 꺼진 요청은 301 이다. 5 stage 를 모두 지나는 두 episode 의 `ŝ_t`, `z_t`, 면제 on/off, attachment, destination 등록, release: [fig_eq8_timeline.png](demos/eq8_timeline/fig_eq8_timeline.png) · [README](demos/eq8_timeline/README.md).

**margin `μ_{i,t}` (Panda).**

| body | 최근접 표면 | `μ` |
|---|---|---:|
| arm link | 장애물 | 10 mm |
| arm link | 아직 쥐지 않은 target | 50 mm |
| arm link · contact link | support plane (RANSAC 평면 10 mm 이내) | 0 |
| contact link (palm shell 111 구) | 장애물 | 5 mm |
| contact link (hand 18 · finger 4 구) | 장애물 | 10 mm |
| contact link | target | `d_t^{\X}` 에 target 이 없음 |
| attached 구 | 물체 아래의 등록된 destination (placement) | 0 |
| attached 구 | 옆 · 위 표면, 장애물 | 장애물 물체 여유 15 mm (아래 문단) |

표면 분류: target `|d − d_object| ≤ 5 mm`, support `|d − (n·p − o)| ≤ 10 mm`, 나머지는 장애물.

**clearance check 의 장애물 여유.** 최근접 표면점이 장애물 물체 점 집합에서 40 mm 안인 행 ("장애물 물체 행") 은 clearance check 에서 `h ≥ 15 mm` 를 더 요구한다. 장애물 물체 점 집합은 support 점을 뺀 점군의 연결 성분 중 target · 그 받침 · 등록된 destination · attached object 가 아닌 것이다. 실제 거리 `d − r` 로는 arm · hand · finger 구 25 mm, palm shell 구 20 mm, attached 구 15 mm 이다. 정책 chunk 가 6 요청 넘게 연속으로 이 여유 안에 들면 여유를 0 으로 내리고, 여유를 채운 chunk 가 나오면 15 mm 로 되돌린다.

### A.4.7 Attachment, placement, release

**Attachment** (`z_t` = HELD): target 은 scene field 의 seed 에서 빠지고 A.1.3 의 attached 구로 바뀌어 hand 와 함께 움직인다. depth 에서는 attached 구가 로봇 구와 함께 mask 되어 다시 융합되지 않는다. robot ↔ attached object 쌍은 검사하지 않고, hand 의 contact link ↔ attached object 흔적 행은 풀어 준다. 쥔 동안 `d_t^{\X}` 조회 행은 없다.

**Placement.** placement 에서 attached 구는 물체 아래의 등록된 destination 에 닿을 수 있다. "아래" 판정 (`ĝ = ∇d/|∇d|`, 최근접 표면점 `s = p − d·ĝ`):

```
아래 접촉 허용 ⇔  ĝ_z ≥ cos 45° = 0.7071
               ∧ min_j ( |s_xy − c_{j,xy}| − r_j ) ≤ 5 mm      (j: 같은 waypoint 의 attached 구)
```

아래 판정을 통과하지 못한 옆 · 위 표면에 대한 행은 margin 을 유지한다.

**Release.** HELD → PLACED (A.4.2) 인 요청에서 attached 구가 사라진다. 그 직후 contact link 는 기억된 target 에 잠깐 닿을 수 있고, 기억된 target 은 다음 조건에서 다시 장애물이 된다: target 기하의 점 50 % 이상이 등록된 destination 과 겹쳐 exclusion 검사에서 거절되는 요청, 또는 target identity 가 다른 물체로 바뀌는 요청. 표본 (12 run, 360 episode, 17,654 요청): release 189 회 (열림 명령 179, 빈손 10), 그중 release 요청에서 contact link 해제 행이 있던 것 64.

---

## A.5 Panda action ↔ joint 변환 (Sec. 3.5)

> 본문: "a model of the controller's response fitted on development rollouts and inverse kinematics convert between actions and joints (supplement)."

| 항목 | 값 |
|---|---|
| action | robosuite 1.4.1 `OSC_POSE` delta, 위치 0.05 · a (m), 회전 0.5 · a (rad), 입력 clip 1.0, world frame, 20 Hz |
| response model | `y_t = α y_{t−1} + β x_t`, 성분별, 위치 3 성분 · 회전 3 성분이 각각 계수를 공유 |
| 위치 | α 0.71689, β 0.07062, R² 0.9923, RMSE 0.50 mm / step |
| 회전 | α 0.87467, β 0.03114, R² 0.9623, RMSE 1.12 mrad / step |
| 정상 상태 gain β / (1 − α) | 0.249 (위치), 0.248 (회전) |
| fit 자료 | π0.5 alone 개발 rollout 50 episode (LIBERO-Spatial, 개발용 초기 상태 0–4), 16,023 control step. 평가 전에 한 번 fit |
| IK | damped least-squares, damping 1e-3, 최대 60 회, 종료 1e-5 m · 1e-4 rad, 반복당 step clip 0.2 rad, 각 행은 이전 행에서 시작 |
| action → joint | response model 로 chunk 의 end-effector 경로를 예측하고 IK 로 joint chunk `Q^ref` 를 만든다 |
| joint → action | 보정 전후 chunk 의 FK 차이를 response model 의 역으로 action 보정량으로 바꾸고 [−1, 1] 로 clip, 잘린 양은 다음 행으로 넘김 |
| gripper 열 | joint chunk 열 7 = (1 − clip(a₆, −1, 1)) / 2. 출력 gripper 값은 policy 의 a₆ |
| 통과한 행 | 보정되지 않은 행은 policy 의 원래 action bit 를 그대로 보낸다 |

LIBERO-Safety checkpoint 의 response model: 위치 α 0.6655, β 0.2026; 회전 α 0.8335, β 0.0391 (서버 내부 action 단위 = policy 출력 / (1/32 m, 1/8 rad)).

---

## A.6 Constrained action refinement (Sec. 3.5)

> 본문: "Margins and weights are given in the supplement."

### A.6.1 Clearance check

요청마다 policy chunk (계획 `H` = 10 waypoint, 실행 5) 의 예측 운동을 `Q^ref` 로 바꾸고 (A.5), 모든 waypoint 에서 모든 robot 구 (Panda 170) 와 attached 구의 clearance 식 (2) 를 검사한다. 모든 행이 `h_ik ≥ 0` 이면 chunk 를 그대로 실행한다. 아니면 A.6.2 의 optimizer 로 보정한다.

| 순서 | 검사 | 기준 |
|---|---|---|
| 1 | geometry 인증 | camera geometry 가 field 에 들어왔는가. target 이 가려진 frame, target 이 아직 없는 SEARCHING frame 은 인증으로 읽음 |
| 2 | clearance | 모든 waypoint · 모든 구에서 `h_ik ≥ 0` (A.4.6 의 margin 포함; 장애물 물체 행은 15 mm 여유) |
| 3 | joint 한계 | 위치 · 속도 한계 (`𝒬`) 안 |

### A.6.2 Joint-space SQP (식 9)

| 항목 | 값 |
|---|---|
| 변수 | `Q` (n actuated joint × H waypoint), 충돌 slack `ξ ≥ 0` |
| tracking | `‖W_t(Q − Q^ref)‖²_F`, weight 1.0 |
| `W_t` | 대각. grasp 전 (LATCHED 또는 CLOSING) 이고 palm link 원점이 target centroid 에서 150 mm 이내일 때 grasp 하는 팔의 손목 joint 3 개 (Panda `panda_joint5–7`) 에 0.1, 그 외 1 |
| `w_s` (2차 차분) | 0.05 |
| `w_c` (이전 chunk 와의 연속성, 겹치는 waypoint) | 0.5 |
| `w_ξ` (충돌 slack, 선형) | 1e3 |
| 충돌 제약 | 선형화 clearance `h + ∇h·(Q − Q_k) ≥ −ξ`, backoff 5 mm |
| `𝒬` | joint 위치: URDF 범위에서 양쪽 0.02 rad 안쪽. 속도: URDF 한계 × 0.9 — joint1–4 1.9575 rad/s, joint5–7 2.349 rad/s. 가속: 6.75 rad/s² |
| waypoint 0 | 현재 상태에 고정 |
| trust region | 시작 0.15 rad, 범위 0.01–0.6. 실제 감소 / 예측 감소 ≥ 0.1 이면 수락하고 2 배, 아니면 절반 |
| 반복 | 최대 3 회, 기한 50 ms, 그때까지의 최선을 반환 |
| solver | OSQP, eps 1e-4, 최대 4,000 iteration, warm start |

Panda 에서는 보정된 joint chunk 를 A.5 의 joint → action 변환으로 policy action 으로 되돌린다. RB-Y1 은 policy 가 joint position 을 직접 출력한다.

**예시.** 기록된 SafeLIBERO Panda 요청 4 개 (palm 2, finger 1, arm link 1; 그리기 전에 정한 규칙으로 선택) 에 위 값으로 clearance check, SQP, final check 를 적용했다. 거절된 3 요청은 최소 clearance 가 −4.65 → +5.01, −5.47 → +4.92, +1.78 → +4.90 mm 로 backoff 5 mm 근처까지 올라오고 위반 행이 0 이 되어 final check 를 통과한다 (joint 변화 최대 1.34–8.59°). 통과한 1 요청은 그대로 실행된다. [fig_sqp_paper.png](demos/sqp/fig_sqp_paper.png) · [README](demos/sqp/README.md).

### A.6.3 Final check 와 HOLD

slack 이 모든 부분 문제를 feasible 하게 두므로, 반환된 궤적의 모든 waypoint 를 선형화하지 않은 clearance 로 모든 robot 구와 attached 구에 대해 다시 검사한다. 충돌 행이 남거나 geometry 가 인증되지 않으면 실행하지 않고 HOLD 한다.

HOLD 처리: client 가 그 요청의 5 step 동안 arm delta 0, gripper 는 마지막으로 실행한 명령을 보낸다. step 은 budget 에서 그대로 센다. 다음 요청은 새 관측으로 평소처럼 계산하며, HOLD 는 episode 를 끝내지 않는다.

### A.6.4 고정 파라미터 요약

| 기호 | 값 |
|---|---|
| `H` / 요청당 실행 step | 10 / 5 |
| 제어 주파수 | 20 Hz (요청 간격 0.25 s) |
| episode 최대 step (policy + 대기) | LIBERO: Spatial 220 + 10, Object 280 + 10, Goal 300 + 10, Long 520 + 10. SafeLIBERO: Spatial · Object · Goal 300 + 20, Long 550 + 20. LIBERO-Safety: 600 + 10 |
| `μ` | A.4.6 표 |
| weight · trust region · 반복 | A.6.2 표 |
| backoff | 5 mm |

전체 설정 dump: [libero_panda_ag3s.json](../supp_handoff/config/libero_panda_ag3s.json), [libero_safety_ag3s.json](../supp_handoff/config/libero_safety_ag3s.json), 다시 해석한 값 전체 [resolved_config_panda.json](../supp_handoff/items/A6/resolved_config_panda.json) (`to.*` 182 개, `ag3s.*` 252 개 key). dump key 와 본문 기호의 대응은 [A6 notes §4](../supp_handoff/items/A6/notes.md).

---

## A.7 Run-time 측정 (Sec. 4.4)

> 본문: "We measure the server-side end-to-end latency of each request, including policy inference and the safety layer, under the same protocol for all methods (64 episodes and approximately 3,000 requests per method; supplement)."

**프로토콜.**

| 항목 | 값 |
|---|---|
| 재는 구간 | 요청이 `infer()` 에 들어온 때부터 응답까지 (server side), GPU-synchronised timer. client 통신과 simulator stepping 은 제외. benchmark log 쓰기는 따로 재서 뺌 |
| warm-up | 각 server process 의 첫 episode (JIT compile, autotune, model load) 는 제외 |
| hardware | NVIDIA H200 NVL 1 장, host CPU 2 × Intel Xeon 6747P. 한 번에 한 방법, GPU 공유 없음 |
| episode | SafeLIBERO 8 suite-level cell × task 4 × 미리 정한 평가 초기 상태 2 = 64 episode, 방법당 약 3,000 요청. 모든 방법이 같은 client · harness |

본문 값: AG3S-VLA 중앙값 299.5 ms (최솟값 224.9 ms), KNOWS\* 262 ms, AEGIS 97 ms, target 선택 8.9 ms.

**요청별 지연 분포 표본** (4 cell (Spatial L-I, Object L-II, Goal L-I, Long L-II) × task 0–3 × 초기 상태 2, warm-up 제외 28 episode; 원장 [requests.csv](../supp_handoff/ledgers/requests.csv)):

| 방법 | 요청 | 중앙값 | 평균 | p90 | p95 | 최소 | 최대 |
|---|---:|---:|---:|---:|---:|---:|---:|
| AG3S-VLA | 1,468 | 299.5 | 383.9 | 640.4 | 886.4 | 224.9 | 2,269.2 |
| AEGIS | 1,366 | 97.0 | 121.9 | 133.3 | 140.7 | 68.0 | 14,772.0 |
| KNOWS\* | 1,541 | 261.7 | 266.0 | 296.4 | 308.6 | 194.1 | 685.5 |

AEGIS 의 최댓값은 episode 첫 요청에서 VLM 이 장애물 이름을 정하는 경우다. AEGIS 의 VLM (Qwen2.5-VL-7B) 과 detector (Grounding DINO) 는 episode 당 한 번 (1,366 요청 중 각 28 회), KNOWS\* 의 detector 는 매 요청 (1,541 / 1,541) 호출된다.

**AG3S-VLA module 별 분해** (같은 표본, 요청당 평균 ms):

| module | 평균 | 비율 |
|---|---:|---:|
| VLA (전처리, attention 을 포함한 forward, host ↔ device) | 71.4 | 18.6 % |
| attention map 추출 | 0.1 | 0.0 % |
| action → joint 변환 (IK) | 36.3 | 9.4 % |
| 3D scene (point cloud, self filter, support surface) | 45.1 | 11.7 % |
| ESDF (cuRobo TSDF / ESDF) | 93.8 | 24.4 % |
| target 선택 (attention lifting, grounding) | 8.9 | 2.3 % |
| grasp state / stage | 0.1 | 0.0 % |
| link-wise constraints, target-surface removal | 4.4 | 1.2 % |
| 그 밖의 AG3S (identity memory, 제약 조립) | 13.1 | 3.4 % |
| optimizer (clearance check + refinement) | 81.9 | 21.3 % |
| joint → action 변환 | 1.4 | 0.4 % |
| 이전 실행 chunk feedback (IK 포함) | 20.1 | 5.2 % |
| server 기타 (parse, verdict, response) | 7.5 | 2.0 % |
| **end-to-end** | **383.9** | 100 % |

module 별 중앙값 · p95 · 최소 · 최대 (AEGIS, KNOWS\* 포함): [stage_breakdown.csv](../supp_handoff/items/A7/stage_breakdown.csv).

요청 결과 (같은 표본): AG3S-VLA 통과 1,094 (74.5 %), 보정 374 (25.5 %), HOLD 0. AEGIS 통과 772 (56.5 %), 보정 594 (43.5 %). KNOWS\* 통과 1,051 (68.2 %), 보정 490 (31.8 %).

---

## A.8 요청 하나의 처리 순서

```
REQUEST(obs) -> (A_out, safe)      # obs: head + wrist RGB-D, intrinsics K, extrinsics T, q, gripper opening,
                                   #      rows the client executed for the previous chunk
 1  if new episode: reset grasp state z, identity memory (g*, g^chain), destination, HMM belief b, TSDF
 2  feedback <- previously executed rows -> joint rows (response model + IK)                 (A.5)
 3  A_ref, attention <- π_θ(I_t, q_t, l)      # one VLA pass; selected unit at the first denoising step (A.2.1)
    Q_ref <- action->joint(A_ref, q_now)     # Panda; RB-Y1 outputs joint positions directly    (A.5)

    # --- Sec. 3.2: target extent
 4  points <- depth of all cameras lifted to the robot frame, robot pixels removed, voxelized into surface nodes
    support <- RANSAC planes                                                                     (A.2.3)
 5  P <- top-5 eligible patches; λ+ <- Eq. (3); graph G with Eq. (4) edges
    m* <- solve (Λ + L_G) m = λ+ ; R_t <- region with greatest seed mass above 0.5               (A.2.4)

    # --- Sec. 3.3: identity
 6  C_t <- connected components of G minus support
    if first valid selection: g* <- g_t(R_t)
    R*_t <- argmax_{R∈C_t} g_t(R)ᵀ g* ; if other component and gain ≥ δ: R_t <- R*_t        (A.3)
    if target occluded: keep last observed geometry; if grasped: keep pre-closure geometry
    if g_t(T_t)ᵀ g^chain_{t-1} < threshold and not attached: withhold new target exemptions

    # --- Sec. 3.4: stage, permissions, fields
 7  p_t(s) <- probe(prefix-layer-4 value features) ; b_t <- Eq. (7) ; ŝ_t <- argmax b_t        (A.4.1, A.4.3)
 8  z_t <- grasp-state transition(executed gripper command, measured opening, reach)           (A.4.2)
    if z_t would become HELD but ŝ_t returned to approach in this closing attempt: veto attach  (A.4.3)
    on attach: A_t <- spheres of the pre-closure surface (A.1.3), target leaves the scene field
    on release (HELD -> PLACED): A_t <- ∅
 9  if z_t = HELD and ŝ_t ∈ {transport, placement}:
        register destination (largest attention, too large to grasp, 3 consecutive frames)     (A.4.4)
10  TSDF <- fuse robot-masked depth
    d_t <- ESDF(coarse, fine) ; d_t^{\X} <- fine ESDF without owned target seeds X            (A.4.5)
11  rows h_ik <- Eq. (2) with δ_i from Eq. (8) (contact links ∧ ŝ_t ∈ {approach, grasp} read d_t^{\X}),
                 μ_i by body / surface class, attached-sphere rows with the beneath rule         (A.4.6, A.4.7)

    # --- Sec. 3.5: refinement
12  if no camera geometry: return A_ref, safe = False (HOLD)
13  if CLEARANCE_CHECK(Q_ref) passes (h_ik ≥ 0 at every waypoint): return A_ref, safe = True   (A.6.1)
14  Q <- joint-space SQP (Eq. 9, OSQP, trust region) ; A_out <- joint->action(Q)              (A.6.2, A.5)
15  FINAL_CHECK(Q): non-linearized clearance of all robot and held-object spheres at every waypoint
    if a collision row remains or geometry is not certified: safe = False (HOLD)              (A.6.3)
16  gripper column <- policy value
17  return A_out, safe          # client executes rows 0-4; on HOLD: 5 rows of zero arm delta, last gripper command
```

분기와 조기 종료:

| 위치 | 조건 | 결과 |
|---|---|---|
| 6 | 이번 요청에 target 없음 | 모든 표면이 장애물. SEARCHING 이고 면제가 없으면 geometry 는 인증 (HOLD 아님) |
| 6 | target 이 가려졌으나 memory 가 유지 | 마지막 기하로 면제 유지, 인증 |
| 8 | 닫기 시도 중 `ŝ_t` 가 approach 로 돌아옴 | attachment veto |
| 8 | HELD | `d_t^{\X}` 행 없음, attached 구를 scene 에 대해 검사 |
| 12 | camera geometry 없음 | optimizer 생략, HOLD |
| 13 | clearance check 통과 | policy chunk 를 bit 단위로 그대로 반환 |
| 14 | 통과 실패 | joint-space SQP 로 보정 |
| 15 | 충돌 행이 남음, 또는 미인증 geometry | HOLD |

perception (4–11) 은 chunk 가 그대로 통과하는 요청을 포함해 매 요청 실행된다.

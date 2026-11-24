# STATUS — supplementary 자료 회신

첫 회신: 2026-11-17. 요청서 `SUPP_DATA_REQUEST_20261117_KO.md` §6 의 표입니다. 자료가 준비되는 대로 행을 갱신합니다.

## 0. 먼저 알릴 것

1. **개발 공간에 있는 평가 기록은 본문 규모의 1/10 입니다.** 원장은 이 기록으로만 만들고, 없는 행은 만들지 않습니다.

   | 자료 | 본문 | 개발 공간의 기록 |
   |---|---|---|
   | SafeLIBERO | 1,600 초기 상태 × seed 3 | 160 episode (8 cell × task 4 × 초기 상태 5), seed 7 하나 |
   | 장애물 없는 LIBERO | — | 200 episode (4 suite × task 10 × 초기 상태 5), seed 7 |
   | LIBERO-Safety | 1,350 | 행당 60 episode |
   | grounding (Tab. 4) | 59,070 frame | 5,907 frame (160 episode, 가림 구간 146) |
   | run-time (Sec. 4.4) | 64 episode, 약 3,000 요청 | 32 episode (warm-up 빼면 28), 요청 수 AG3S 1,468 / AEGIS 1,366 / KNOWS\* 1,541 |

   따라서 seed 표준편차 (Sec. 4.2) 와 본문 Tab. 1–4 의 값 자체는 이 원장에서 다시 집계되지 않습니다.
2. **실제 로봇의 80 trial 영상과 기록은 개발 공간에 없습니다** (서버 이전 때 없어짐). 영상은 다시 촬영합니다. L5 원장에는 다시 촬영한 trial 만 들어갑니다.
3. **AEGIS, AEGIS GT, Multi-link CBF\*, KNOWS\* 의 평가용 초기 상태 closed-loop 기록은 없습니다.** L1 에 넣지 않습니다. KNOWS\* 와 AEGIS 는 run-time 측정 episode (L2) 만 있습니다.
4. 부록의 "이미 전달받은 값" 과 본문 문장 중 평가된 설정과 다른 것으로 보이는 곳이 있습니다. 아래 2절에 적었고, 각 항목 자료에서 code 근거와 함께 확정합니다.

## 1. 항목별 상태

| 항목 ID | 상태 | 예상 소요 | 문제점 또는 질문 |
|---|---|---|---|
| L1 | **전달** `ledgers/episodes.csv` (B5 행 포함) | — | 0절의 1, 3. method 는 π0.5 alone, AG3S, GT oracle, dense geometry, target + rule, external segmenter, freed for all (B5) |
| L2 | **전달** `ledgers/requests.csv` | — | 0절의 1. π0.5 alone 은 같은 프로토콜로 잰 기록이 없음 |
| L3 | **전달** `ledgers/grounding_frames.csv` | — | 0절의 1. `in_main_table` 열이 Tab. 4 의 frame (5,907) |
| L4 | **없음 → 대체 전달** `items/B7/stage_confusion.csv` | — | frame 단위 정답 stage 를 다시 만들 시뮬레이터 상태 파일이 개발 공간에 없음. 당시 기록된 혼동 행렬로 대체 |
| L5 | 사용자 보유 → 다시 촬영 | 촬영 뒤 0.5 h | 0절의 2 |
| L6 | **전달** `config/` (+ `items/A6/resolved_config_panda.json`) | — | RB-Y1 실물 설정 dump 추가: `config/rby1_real_ag3s.json` · `config/rby1_real_pi05.json` (설정값마다 출처 line). RB-Y1 시뮬레이션은 평가 run 이 없어 dump 가 없음 |
| A1 | **전달** `items/A1/` | — | 2절의 구 모델 행 |
| A2 | **전달** `items/A2/` | — | 2절의 head 행. `pi05_libero_safety` 와 RB-Y1 checkpoint 에서는 선택을 돌린 기록이 없음 |
| A3 | **전달** `items/A3/` | — | 2절의 ownership 행 |
| A4 | **전달** `items/A4/` | — | 2절의 접촉 규칙 행 |
| A5 | **전달** `items/A5/` | — | 부록 값은 확인. 보정 chunk 는 대부분 action-space QP 로 나감 (notes §3). G1 은 평가 설정에서 꺼짐 |
| A6 | **전달** `items/A6/` | — | 2절의 optimizer · 미실행 구성요소 행 |
| A7 | **전달** `items/A7/` | — | 0절의 1. 본문 값 (중앙값 299.5, 최솟값 224.9, KNOWS\* 262, AEGIS 97, target 선택 8.9 ms) 은 원장과 일치 |
| B1 | **전달** `items/B1/` (L1 에서 집계) | — | seed 1개라 seed 표준편차 없음 |
| B2 | **전달** `items/B2/` | — | drawer task 4개 15 % 는 본문과 같음. 나머지 36 task 는 개발 공간 기록에서 77.2 % (본문 92.4 %). task 당 초기 상태 5개, seed 1개 |
| B3 | **전달** `items/B3/` | — | 0절의 1. 셀당 5 ep, seed 1개. TSA + FSHOA + HRI 에서 π0.5 alone 27/45, AG3S 20/45 로 본문 Tab. 2 와 순서가 반대. Affordance 를 뺀 근거는 개발 공간 기록에 없음 |
| B4 | **설정 부분 전달** `items/B4/` · trial 은 다시 촬영 | 촬영 뒤 1.5 h | 원고와 다른 곳 9개 (notes §0 M1–M9): 시연 수 64 / 12; attention head 미재선정; 실물 depth 용 더 큰 여유 없음 (장애물 10 mm, Panda 와 같음); arm link 구 없음; **Fig. 3 회피 곡선은 AG3S 서버가 아닌 과제 전용 데모 규칙의 offline 재생**; 요청당 실행 8 step; 80 trial 기록 없음; RB-Y1 은 pass-through 꺼짐 (본문 3.5 와 다름) |
| B5 | **전달** `items/B5/` | — | 160 episode, seed 7 (본문 규모 불가). stage/link rule 행과 집계 1–6 점 차이 |
| B6 | **전달** `items/B6/` | — | 기록 값은 Tab. 4 와 다름 (2절). canonical name prompt 는 같은 frame 에서 돌리지 않음 |
| B7 | **전달** `items/B7/` | — | 2절의 stage 행 |
| B8 | **전달** `items/B8/` | — | 0절의 3. 본문 Tab. 1 baseline 행의 값과 run 은 개발 공간에 없음. 모든 방법이 같은 client · 충돌 판정 · step 예산을 쓴 근거는 있음 |
| B9 | **전달** `items/B9/` | — | 질문 1: 본문은 task 당 초기 상태 50개라고 쓰는데, 개발 공간은 0–4 를 개발용, 5–49 를 평가용으로 나눔. 2: 개발 중 SafeLIBERO Spatial L-I 의 init 5–14 로 설정을 조정했고, 개발 공간의 같은 cell 평가 init 5개 중 3개 (7, 8, 13) 가 그 범위 |
| B10 | **전달** `items/B10/` | — | 자동 분류 (규칙 기반, 판정에만 시뮬레이터 정답 사용) 를 AG3S 실패 129 ep 에 적용 |
| B11 | **전달** `items/B11/` | — | 예시 그림 두 가지: 선별 (`examples_selected_grid`, 규칙은 캡션 · notes §5; AG3S 의 precision · identity 강점이 드러나는 frame) 과 무작위 (`examples_grid`). Fig. 4 의 external mask 는 그 frame 하나만 offline 으로 계산. depth 누락 사례는 기록에 없음. 좁은 접근 HOLD 는 신규 실행 55 ep (평가 범위 init 30–34, Tab. 1 에 쓰지 않은 init) 에서도 없음: HOLD 33 요청 모두 wrist camera 가 ESDF 에 voxel 을 주지 못하고 target 이 가려진 경우였고, 손과 target 사이는 365 mm 이상 |
| B12 | **전달** `items/B12/` | — | — |
| C1 | 다시 촬영 (11-21 예정) | 촬영 뒤 1 일 | 0절의 2 |
| C2 | **전달** `videos/C2_*.mp4` (6개), `items/C2/` | — | 원본 256×256 을 2배로 키움. stage 띠는 기록값 그대로라 운반 중에도 "grasp" 로 보임 |
| C3 | **전달** `videos/C3_*.mp4` (3개), `items/C3/` | — | 잘못된 identity 유지, drawer task, 지속 HOLD. HOLD 사례는 좁은 접근이 아님 (기록과 신규 55 ep 모두에서 찾지 못함). 시뮬레이션 depth 에는 누락이 없어 해당 사례 없음 |
| D1 | 신규 실행 | GPU 약 10 h (160 episode × 2 행), 구현 확인 별도 | 실행 여부 미정 |
| D2 | 신규 실행 | 약 4 h | 실행 여부 미정 |
| D3 | 기존 기록 | 약 2 h | 개발 기록이 있는 값만 |
| D4 | 신규 실행 | 방법당 GPU 약 3 h (60 episode) | 실행 여부 미정 |
| D5 | — | 1–2 일 | 실행 여부 미정 |

D 의 예상 소요는 기존 run 시간에서 어림한 값입니다.

## 2. 본문 · 부록과 다른 것으로 보이는 곳

"확인함" 은 개발 공간의 기록 파일에서 직접 확인한 것, "확정 예정" 은 해당 항목 자료에서 code 근거와 함께 확정할 것입니다.

| 항목 | 본문 · 부록 | 개발 공간의 평가 설정 | 상태 |
|---|---|---|---|
| run-time 프로토콜 (부록, A7) | 64 episode, 약 3,000 요청 | 4 cell × 8 episode, 방법당 1,366–1,541 요청 | 확인함 |
| Tab. 4 | 59,070 frame, AG3S IoU 0.625 | 5,907 frame. IoU 0.625 는 개발 기록에 측정값이 아닌 목표치로 적혀 있음 | 확인함 (측정값은 L3 와 함께 전달) |
| attention head (A2) | 기준 식으로 선택, 실물 checkpoint 에서 다시 선택 | 기준 식은 offline 에서 `last:L12H3` 을 고름. 평가된 Panda 설정 (SafeLIBERO · LIBERO · LIBERO-Safety) 은 이전 로봇 개발에서 이어받은 `last:L8H2` 를 읽음. 실물 RB-Y1 은 `noun_target:L10H7` 이며 다시 고르지 않음 | 확인함 (A2) |
| stage 추정 (Sec. 3.4, B7) | probe + filter, 0.861 / 0.639 / 0.875 | 평가된 서버에서는 probe · filter 가 꺼져 있고 stage 는 grasp state 에서 정함. 세 값은 이전 개발 판의 offline 재생 (SafeLIBERO Spatial, **개발용 초기 상태 0–4**, 40 ep, 2,172 요청) 의 **3단계** 정확도 (5단계: probe 0.711, fused 0.744) | 확인함 (B7) |
| optimizer (부록, A6) | joint-space SQP + OSQP, continuity 0.5, step 0 고정, 50 ms 기한, 최종 검사 실패 시 HOLD | Panda: 통과 검사 → look-ahead gate 가 열리면 action-space QP (joint 제한 · trust region · smoothness · `W_t` 없음), 닫히면 joint-space SQP (SafeLIBERO 8,923 요청 중 2,614 / 72). continuity 0, step 0 은 anchor, joint SQP 는 3 회 고정. HOLD 는 실행 5 행의 위반 100 mm 초과 또는 geometry 미인증 (기록된 HOLD 76 건은 모두 미인증) | 확인함 (A6) |
| "G1" (A5) | gripper 열의 지연된 닫힘 | geometric grasp module. 효과 중 하나가 닫힘 지연이며, 평가 설정에서는 꺼져 있음 | 확인함 (A5) |
| Panda joint → action (부록, A5) | FK 차이를 지연 모델의 역으로 변환 | 이 경로는 있으나, 보정된 chunk 의 대부분 (2,521 / 2,544) 은 action-space QP 의 `a_ref + Δa` 로 나감 | 확인함 (A5) |
| 실제 로봇 시연 수 (부록) | block 약 100, cup 약 500 | 개발 공간의 dataset 은 block 64, cup 12 episode | 확정 예정 (B4) |
| Fig. 3 의 회피 궤적 | 실제 로봇 trial | 개발 기록에는 offline 재생으로 만든 궤적이라고 적혀 있음 | 확정 예정 (B4) |
| 접촉 허용 (A4, 식 (8)) | stage 조건 (approach / grasp) 아래에서 contact link 만 target 을 통과; release 때 잠깐 허용 | stage 조건은 계산되지 않고 "attach 전 ∧ target 기하 있음" 으로 정해짐. grasp 직전 손 주변 수평 100 mm 안의 contact link 는 표면 종류와 관계없이 풀림. release 뒤 다시 장애물이 되는 시간 제한 없음. 통과 판정이 target · destination · support 행의 위반을 100 mm 까지 허용 | 확인함 (A4) |
| 구 모델 (A1, Sec. 3.1) | 같은 표현이 Panda 와 RB-Y1 을 덮음 | RB-Y1 은 palm · finger 구만 있고 arm link 구가 없음. 잡힌 물체 구는 Panda 가 표면 point shell (20 mm 간격, r 17.3 mm), RB-Y1 은 body cover 구 | 확인함 (A1) |
| 평가 경로 밖 구성요소 (A6) | surface graph (σ_x, σ_n, m\*), descriptor memory (δ), stage probe + HMM | 평가된 설정에서 실행되지 않음 (code 기본값만 존재; target 범위는 attention seed + ownership ball 로 정함) | 확인함 (A6) |
| ownership (A3, Sec. 3.4) | 가장 가까운 target / non-target sample 에 배정, 이웃 소유 voxel 은 장애물로 남음 | 배정은 target 주변 ball 안에서만. 두 sample 모두 15 mm 넘게 먼 voxel 은 삭제, 두 거리 차이 5 mm 이하는 보존. grounding 이 붙은 두 물체를 한 target 으로 잡으면 이웃도 풀림: Fig. 4 위 장면 (ramekin 위 bowl) 의 기록에서 ramekin 이 bowl 과 함께 풀렸음 | 확인함 (A3) |

# AG3S supplementary 자료 요청서

작성: 2026-11-17, 논문 작업 공간 → 개발 공간 Claude Code

## 0. 상황과 역할

- CVPR 2027 본문은 제출이 끝나 더 고칠 수 없습니다. 남은 일은 supplementary이며 zip 파일 하나, **최대 200 MB**입니다.
- supplementary 원고(LaTeX)는 논문 작업 공간에서 씁니다. 개발 공간은 근거가 되는 **수치, 설정값, 그림 원본, 영상**을 넘겨주면 됩니다. 문장을 다듬을 필요는 없습니다.


## 1. 공통 규칙

1. 값마다 출처를 붙입니다: run 식별자, 설정 파일, 표본 수, seed.
2. 평가용 초기 상태의 결과만 평가 결과로 넘깁니다. 
3. **익명성.** 이름, 소속, 얼굴, 음성, 로고, 사용자명, 호스트명, 내부 경로, 저장소 주소가 파일 내용, 파일명, 영상, 메타데이터 어디에도 없어야 합니다.
4. 요청이 모호하면 가정하지 말고 회신에 질문으로 적어 주세요.
5. 중요한 것은 결과입니다. 보충자료를 제출하는 것이기에 결과 데이터를 잘 수집하는 것이 중요합니다.

## 2. 전달 형식

`supp_handoff/` 폴더 하나로 전달합니다.

```
supp_handoff/
  STATUS.md            항목 ID별 상태, 출처, 남은 문제
  ledgers/             3절의 원장 (CSV)
  config/              고정 파라미터 덤프 (YAML 또는 JSON)
  items/<ID>/          항목별 설명(notes.md), 그림 원본, 보조 데이터
  videos/              영상 원본 (mp4)
```

- 표는 CSV, 그림은 벡터 PDF 또는 300 dpi 이상 PNG, 그림에 쓰인 수치는 CSV로 함께.
- 설명은 사실만 짧게 적습니다. 수식은 코드가 실제로 계산하는 형태 그대로.

## 3. 1단계: 원장 여섯 종

세부 표의 대부분은 아래 원장에서 논문 작업 공간이 직접 집계합니다. 원장이 먼저 오면 개별 표를 따로 만들 필요가 없습니다.

| ID | 파일 | 한 행 | 필요한 열 |
|---|---|---|---|
| L1 | `episodes.csv` | 에피소드 1개 | benchmark (libero / safelibero / libero_safety), suite, level, task_id, instruction, init_id, seed, method, task_success, collision 또는 safety_violation (유형 포함), 장애물 최대 변위(mm), steps, 요청 수, 그대로 통과한 요청 수, 보정된 요청 수, HOLD 수, 종료 사유 (success / timeout / hold / 기타), 첫 충돌 시점의 stage, run_id |
| L2 | `requests.csv` | 요청 1개 (run-time 측정 에피소드) | method, 에피소드 키, 요청 번호, 전체 지연(ms), 모듈별 시간 (정책 추론, depth 처리, attention 읽기, segmentation, memory, stage, TSDF/ESDF, 검사, optimizer, action 변환), 결과 (통과 / 보정 / HOLD), SQP 반복 수, 최대 slack |
| L3 | `grounding_frames.csv` | 프레임 1개 × 방법 (Tab. 4의 59,070 프레임) | 에피소드 키, 요청 번호, method, soft IoU, precision, recall, ID 정답 여부, 로봇에 가려진 비율, 가림 구간 ID, switch 여부 |
| L4 | `stage_frames.csv` | 프레임 1개 (Sec. 4.4 stage 평가) | 에피소드 키, 요청 번호, 정답 stage (5-class), probe 확률 5개, grasp state, grasp state만 쓴 예측, 융합 예측 |
| L5 | `real_trials.csv` | 실제 로봇 trial 1개 (80개) | task (block / cup), setting (carry path / beside target), trial 번호, task_success, collision (영상 기준), 실패 원인, 충돌 시점, 영상 파일명 |
| L6 | `config/` | 배치별 고정 파라미터 | LIBERO Panda, LIBERO-Safety, RB-Y1 시뮬레이션, RB-Y1 실제 (block, cup) 각각 |

L1의 method에는 Tab. 1 아래 블록 6개 (π0.5 alone, AEGIS, AEGIS GT, Multi-link CBF\*, KNOWS\*, AG3S)와 Tab. 3의 ablation 행 (dense geometry, target surface + stage/link rule, external segmenter)을 모두 포함합니다. 실제 로봇 자료가 개발 공간에 없으면 `사용자 보유`라고 표시해 주세요.

## 4. 본문 기준값 재현 확인

각 실험 값은 다른 서버에서 기록된 것이기에 우리 워크스페이스에는 없습니다. 이 결과를 믿고 갑시다. 전체에 대한 재측정은 수행하지 않고, 필요한 부분이 있으면 소규모 실험은 허용합니다.

| 본문 위치 | 값 |
|---|---|
| Tab. 1, AG3S | LIBERO SR 84.7; Level I TSR 64.2 / SSR 58.5 / CAR 78.8; Level II 69.3 / 61.8 / 75.2 |
| Tab. 1, π0.5 alone | LIBERO SR 98.2; Level I 67.1 / 13.8 / 15.0; Level II 72.5 / 26.4 / 27.3 |
| Tab. 1, KNOWS\* | LIBERO SR 88.4; Level I 64.9 / 56.2 / 76.2; Level II 75.0 / 49.5 / 67.6 |
| Sec. 4.2 | AG3S Level I seed 표준편차 1.6 / 1.4 / 1.9 (TSR / SSR / CAR) |
| Sec. 4.2 | drawer task 4개 성공률 15%, 나머지 36개 task 92.4% |
| Tab. 2 | AG3S 939/1,350 = 69.6%; π0.5 alone 66.6% |
| Sec. 4.2 | 실제 로봇 safe success 9/20, 12/20 (carry path block, cup), 8/20, 6/20 (beside target); 충돌 없음 64/80; 안전 성공 35/80 |
| Tab. 3 | dense geometry: Level I 20.4 / 16.3 / 81.3; target + rule: 59.0 / 51.6 / 71.5; external segmenter: 60.1 / 52.6 / 78.8 |
| Tab. 4 | 59,070 프레임; AG3S IoU 0.625, Prec. 0.855, Rec. 0.658, ID 0.840, Sw. 0.180 |
| Sec. 4.4 | stage 정확도: probe 0.861, grasp state 0.639, 융합 0.875 |
| Sec. 4.4 | 지연 중앙값: AG3S 299.5 ms (최솟값 224.9), KNOWS\* 262 ms, AEGIS 97 ms; target 선택 8.9 ms |

## 5. 2단계: 항목별 요청

### A. 필수: 본문이 "(supplement)"라고 가리킨 일곱 곳

본문이 약속한 내용이라 빠지면 안 됩니다. 대부분 설정과 설명이며 신규 실행은 필요 없을 것으로 봅니다.

**A1. 충돌 구 모델 (Sec. 3.1)**
본문: "The same representation covers the Panda and RB-Y1 (supplement)."
- 로봇별 링크 목록, 링크마다 구 개수와 반지름, arm link와 contact link(손바닥, 손가락) 구분.
- 열린 손가락 사이의 grasp 면을 덮지 않는다는 것이 구체적으로 어떤 배치인지.
- 잡힌 물체의 구: grasp 직전 표면에서 만드는 방법 (반지름, 간격, 최대 개수).
- 그림: 구를 입힌 Panda와 RB-Y1 렌더, 물체를 잡은 상태 1장.

**A2. attention head 선택 (Sec. 3.2)**
본문: "We select the head and query pooling once per policy on development rollouts, using the calibrated location of subsequent gripper closure as a self-supervised signal: the selected unit maximizes its log-likelihood relative to a uniform map (supplement)."
- 기준의 정확한 식 (gripper closure 위치를 patch로 옮기는 방법 포함).
- 후보 집합 (layer × head × query pooling 종류와 개수), 사용한 개발 rollout 수.
- 후보 전체의 점수표 (CSV: layer, head, pooling, 점수).
- 체크포인트별 선택 결과: π0.5-LIBERO, `pi05_libero_safety`, RB-Y1 block, RB-Y1 cup. 실제 로봇 체크포인트에서 head와 stage probe를 다시 고른 절차.
- 상위 patch 집합 P의 크기와 고르는 규칙.
- 그림: 선택된 head의 attention map과 전체 head 평균을 같은 프레임 4~6장에서 비교.

**A3. target-removed map의 소유권 규칙 (Sec. 3.4)**
본문: "Ownership is assigned to the nearest target or non-target surface sample; voxels assigned to neighboring surfaces remain obstacles (supplement)."
- 소유권 판정 절차, 거리 상한, support plane 처리, voxel 크기, ESDF layer 구성 (coarse / fine).
- TSDF 융합 파라미터.
- 그림: target이 이웃 물체와 닿은 장면에서 `d_t`와 `d_t^{\X}`의 같은 단면 (배열 또는 렌더).

**A4. 접촉 허용 규칙 전체 (Sec. 3.4)**
본문: "At release, contact links may briefly contact the remembered target before it becomes an obstacle again (supplement)."
- 평가된 시스템에 실제로 있는 규칙을 표 하나로: (stage, grasp state) × (body: arm link, contact link, 잡힌 물체) × (표면: target, destination, 그 외, support) → 조회하는 field와 margin.
- release 규칙: 시작 조건, 지속 시간 또는 종료 조건, target이 다시 장애물이 되는 시점.
- placement 규칙: destination의 "아래"와 "옆 또는 위"를 가르는 기하 판정.
- 본문 식 (8)에 없는 예외가 있으면 모두.

**A5. Panda의 action ↔ joint 변환 (Sec. 3.5)**
본문: "a model of the controller's response fitted on development rollouts and inverse kinematics convert between actions and joints (supplement)."
- 부록 표의 값이 평가된 설정과 같은지 확인.
- 응답 모델을 맞춘 개발 rollout 수.
- gripper 열의 지연된 닫힘 ("G1")이 무엇이고 언제 적용되는지.

**A6. margin, weight 등 고정 파라미터 (Sec. 3.5)**
본문: "Margins and weights are given in the supplement."
- margin `μ_{i,t}`: body별, stage별, 로봇별. 시뮬레이션과 실제 로봇의 차이 (Conclusion이 "the larger margin used for real depth"라고 씀).
- 부록 표의 optimizer 값 확인.
- 아직 받지 못한 값: surface node voxel 크기, RANSAC 임계값, `σ_x`, `σ_n`, `m*` 임계값, 재연결 임계 `δ`, consistency 임계값과 `g^chain`의 정의, stage probe 학습 설정, HMM의 `E`와 `T` 행렬, grasp state 전이 조건과 임계값, destination 등록의 크기·점수·허용 오차, joint 속도 제한, chunk 길이 `H`와 요청당 실행 step 수, 제어 주파수, 에피소드 최대 step, HOLD 이후의 처리.
- L6 덤프로 대신할 수 있습니다. 덤프의 키와 본문 기호의 대응만 적어 주세요.

**A7. run-time 측정 (Sec. 4.4)**
본문: "under the same protocol for all methods (64 episodes and approximately 3,000 requests per method; supplement)."
- 부록 표의 프로토콜 확인, 하드웨어 (GPU, CPU), 방법별 정확한 요청 수.
- 방법별 분포: 중앙값, 평균, 90·95 백분위, 최솟값, 최댓값. π0.5 alone도 같은 프로토콜로 잰 값이 있으면 포함.
- AG3S의 모듈별 분해, 통과 / 보정 / HOLD 요청의 비율.
- AEGIS의 VLM과 detector가 호출되는 빈도.
- L2 원장으로 대신할 수 있습니다.

### B. 강력 권장: 본문 수치를 뒷받침하는 세부

**B1. SafeLIBERO 세부 결과 (Tab. 1).** L1에서 집계합니다. suite별, task별 표와 전 방법의 seed 표준편차, 같은 초기 상태와 seed로 짝지은 비교를 만들 예정이므로 L1에 init_id와 seed가 빠지면 안 됩니다.

**B2. 장애물 없는 LIBERO (Sec. 4.2).** task별 성공률 (L1). drawer task 4개의 이름과 실패가 일어나는 단계, 대표 사례 1~2개의 그림. 장애물 없는 LIBERO 평가의 task당 초기 상태 수와 seed 수.

**B3. LIBERO-Safety (Tab. 2).** 두 방법 모두 셀별 원시 횟수 (π0.5 alone은 아직 받지 못함), seed별 값, 위반 유형별 횟수, 짝지은 초기 상태와 seed 목록. Affordance-Aware Grasping을 뺀 근거가 본문 한 문장 이상으로 있으면 함께.

**B4. 실제 로봇 (Sec. 4.1, 4.2, Fig. 3).**
- 설정: 카메라 배치와 모델, 캘리브레이션, task별 시연 수와 fine-tuning 설정, 장애물과 물체, 초기 배치를 방법 사이에 맞춘 방법, 실제 로봇용 margin.
- L5 원장. 특히 셀별 충돌 없는 trial 수 (본문은 합계 64/80만 있음)와 충돌 없이 실패한 29개의 원인 분류.
- 궤적 그림의 원본 데이터와 설명.

**B5. ablation 추가 행 (Tab. 3). 신규 실행.**
- "target surface, freed for all": target을 모든 링크와 모든 stage에서 장애물에서 제외하고 attachment는 없는 구성. 본문 표에서 뺀 행으로, supplementary에 넣기로 한 실행입니다.
- 본문과 같은 1,600개 초기 상태 × seed 3개가 원칙입니다. 마감 안에 불가능하면 가능한 규모와 예상 시간을 먼저 알려 주세요.
- 기존 ablation 행의 suite별 값은 L1에서 집계합니다.

**B6. grounding 평가 (Tab. 4).**
- 지표 정의: soft IoU, precision, recall의 계산식, ID 정확도, switch, "로봇이 target의 30% 이상을 가리는 구간"의 판정. 구간 수와 에피소드 수.
- Grounded-SAM-2 설정: 모델 버전, prompt (instruction의 명사와 canonical name 각각의 예), 임계값, 프레임별 처리 여부.
- closed-loop의 external segmenter 행 (Tab. 3)이 object memory를 쓰는 방식.
- L3 원장.

**B7. stage 추정 (Sec. 3.4, 4.4).** 시뮬레이터 상태로 stage 라벨을 만드는 규칙, probe 학습 자료의 크기, 평가 에피소드와 프레임 수, grasp state 5개를 stage 5개로 옮기는 방법 (0.639의 계산 방법). 혼동 행렬은 L4에서 집계합니다.

**B8. baseline 구현 (Sec. 4.1).**
- AEGIS: 공식 코드의 버전, 바꾼 설정, GT 변형의 정의.
- Multi-link CBF\*, KNOWS\*: 재구현 범위, 원 논문과 다른 점, 파라미터를 정한 방법 (개발용 초기 상태 사용 여부).
- 모든 방법이 같은 평가 코드와 같은 충돌 판정을 썼다는 근거.

**B9. 평가 프로토콜 (Sec. 4.1).** SafeLIBERO suite별 task 4개의 목록, 개발용과 평가용 초기 상태를 나눈 방법과 각 개수, seed 값, 에피소드 최대 step, timeout과 HOLD가 결과에 들어가는 방식.

**B10. 실패 분석 (Sec. 4.2, Conclusion).** AG3S의 SafeLIBERO 실패를 원인별로 나눈 횟수 (timeout, HOLD 지속, grasp 실패, 잘못된 target, 단계별 충돌). 자동 분류가 없으면 L1의 종료 사유와 첫 충돌 stage로 대신합니다.

**B11. 정성 결과 (Fig. 4, Conclusion의 한계).**
- Fig. 4 두 장면의 benchmark, task, 초기 상태, 요청 번호, 그리고 external mask가 프레임마다 계산되었는지.
- 추가 예시 8~12개: RGB / AG3S target surface / external mask 세 칸. 고른 기준을 적어 주세요 (무작위 추출 권장).
- 한계 사례 각 1개 이상: depth 누락으로 장애물이 빠진 경우, 경계가 약해 물체가 합쳐진 경우, 처음 identity가 틀린 채 유지된 경우, drawer task, 좁은 접근에서 HOLD.

**B12. 요청 하나의 처리 순서.** 요청이 들어와 action이 나갈 때까지의 단계를 순서대로 (의사코드 작성용). 조건 분기와 조기 종료를 포함합니다.

### C. 영상

리뷰어가 가장 먼저 볼 자료입니다. 오디오는 제거하고, 메타데이터를 지우고 (`ffmpeg -map_metadata -1`), 얼굴과 소속 단서가 화면에 없어야 합니다. H.264 mp4.

- **C1. 실제 로봇.** task 2개 × setting 2개, 각각 AG3S 성공 1개 이상. carry path setting은 π0.5 alone이 충돌하는 영상과 같은 배치로 나란히. 원본 그대로 주면 편집은 논문 쪽에서 합니다.
- **C2. 시뮬레이션.** SafeLIBERO Level I, Level II 각 2~3개 에피소드: 장면 영상에 target surface, 잡힌 물체의 구, stage 표시를 겹친 것. 같은 초기 상태의 π0.5 alone 또는 KNOWS\*와 나란히.
- **C3. 실패 사례.** B11의 한계 사례 중 2~3개.

### D. 선택: 시간이 남을 때만

회신에 예상 소요 시간만 먼저 적어 주세요. 실행 여부는 사용자가 정합니다.

- **D1.** link 조건만, stage 조건만 적용한 ablation (Sec. 4.3이 둘의 효과를 분리하지 못했다고 밝힘). 신규 실행.
- **D2.** external mask에 같은 object memory를 붙인 offline grounding 평가 (Tab. 4의 두 방법은 시간 처리가 다름). 신규 실행.
- **D3.** 고정값의 민감도 (voxel 크기, `δ`, margin 등). 개발 중 남은 기록이 있을 때만 `개발` 표시로.
- **D4.** LIBERO-Safety에서 다른 safety layer 실행. 신규 실행.
- **D5.** 익명화한 코드. 익명화에 드는 시간을 알려 주세요.


- 신규 실행은 **11-21까지** 결과가 없으면 뺍니다.
- 용량 계획: PDF 20 MB 이하, 영상 합계 150 MB 이하, 나머지 여유.

## 6. 첫 회신에 담을 것

11-18까지 아래 표만 먼저 보내 주세요. 자료는 그 뒤에 순서대로 보내면 됩니다.

| 항목 ID | 상태 (기존 기록 / 신규 실행 / 없음 / 사용자 보유) | 예상 소요 | 문제점 또는 질문 |
|---|---|---|---|

## 부록. 이미 전달받은 값: 맞는지만 확인

아래는 2026-11-16~17에 전달받은 내용입니다. 평가된 설정과 같으면 "확인", 다르면 바른 값을 적어 주세요.

| 항목 | 전달받은 값 |
|---|---|
| optimizer | 두 로봇 모두 joint-space SQP + OSQP. 통과 검사를 통과한 chunk는 정책 출력 그대로 실행 |
| 목적함수 weight | tracking 1.0, smoothness (2차 차분) 0.05, 이전 chunk와의 연속성 0.5, slack 1e3 (선형) |
| `W_t` | 대각 행렬. grasp 전 (latched 또는 closing)이고 손바닥이 target 중심에서 150 mm 이내일 때 grasp하는 팔의 손목 joint 3개에 0.1, 그 외에는 단위 행렬 |
| 충돌 제약 | 선형화한 clearance ≥ backoff 5 mm, joint 위치와 속도 제한, 현재 상태에 step 0 고정 |
| trust region | 시작 0.15 rad, 범위 0.01~0.6; 실제 감소 / 예측 감소 ≥ 0.1이면 수락하고 2배, 아니면 절반 |
| 반복 | 최대 3회, 50 ms 기한, 그때까지의 최선을 반환 |
| 최종 검사 | 반환된 궤적의 모든 행을 선형화하지 않은 clearance로 검사. 충돌 행이 남으면 실행하지 않고 HOLD |
| Panda action → joint | OSC_POSE delta (위치 0.05·a, 회전 0.5·a). 1차 지연 모델 `y_t = α y_{t-1} + β x_t` (위치 α 0.717, β 0.071, R² 0.992; 회전 α 0.875, β 0.031, R² 0.962). damped least-squares IK (damping 1e-3, 최대 60회) |
| Panda joint → action | 보정 전후 chunk의 FK 차이를 지연 모델의 역으로 action 보정량으로 변환, [-1, 1]로 자르고 잘린 양은 다음 행으로 넘김. 반환된 action을 다시 검사하지는 않음 |
| 잡힌 물체 | HELD 이후 scene field에서 빠지고 로봇의 일부로 취급. depth에서 로봇과 함께 가려 다시 융합되지 않음 |
| destination | HELD이고 stage가 transport 또는 placement일 때만 등록. attention 점수가 가장 높은 후보 중 grasp하기에 너무 크고 3 프레임 연속 유지된 것. geometry는 누적하지 않고 교체 |
| stage filter | probe 확률을 그대로 곱함 (prior로 나누지 않음). 라벨은 시뮬레이터 상태 규칙 |
| run-time 프로토콜 | `infer()` 진입부터 응답까지. 8개 suite-level 셀 모두에서 task당 미리 정한 평가 초기 상태 2개 (64 에피소드). 별도의 warm-up 에피소드는 제외. client 통신과 구동 시간은 제외 |
| 실제 로봇 | 손목 RealSense D435i 2대와 머리 ZED 1대. base 체크포인트에서 task별로 fine-tuning (cup 약 500개, block 약 100개 시연, 장애물 없음). attention head와 stage probe는 이 체크포인트에서 다시 선택. 충돌은 영상으로 판정 |

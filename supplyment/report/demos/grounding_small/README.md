# 소규모 grounding 비교: AG3S-VLA target surface vs Grounded-SAM-2 (Tab. 4 · Sec. 4.4 보조)

작성 2026-11-20 19:2x KST. CPU 만 사용.

본문 Sec. 4.4: "The main difference is precision (0.855 vs. 0.605), while recall is similar." 를 같은 frame 의 두 방법 비교로 보인다.

## 입력

| 항목 | 내용 |
|---|---|
| frame | 기록된 SafeLIBERO 요청 중 grasp 전 · target 이 보이고 로봇에 가려지지 않은 요청 pool 에서 무작위 40 개 (`demo_surface_graph_v2.pool()` 의 앞 40 개, Sec. 3.2 데모 v2 · v3 의 random-40 과 같은 요청). 별도 확인용 tuning-20 (pool 의 41–60 번째) |
| AG3S-VLA | code 의 `select_target_surface` (surface graph, 식 3–5), attention = head 선택 기준이 고른 `last:L12H3` (A.2.1; GPU 로 같은 요청에서 추출한 `../v3/v3_attention_resid.npz`), `λ_L` = 0.01 ([paper_revision.md](../../../paper_revision.md) #1). 요청마다 선택 영역 `R_t` 를 head · wrist camera 의 pixel mask 로 씀. 요청 하나씩 독립 (object memory 없음) |
| Grounded-SAM-2 | Tab. 4 평가의 frame 별 mask (instruction 명사 prompt, Grounding DINO base + SAM 2.1 Hiera-L, frame 단위) |
| 채점 | Tab. 4 채점 code (`experiments/segmentation/grounding_eval/score.py` 의 `frame_pixels`, `metrics`) 를 두 방법에 똑같이 적용: 관측 pixel 을 5 mm voxel 로, soft label `t(v)`, mask pixel 이 있는 voxel = 예측. ID = 예측 안에서 pixel 이 가장 많은 instance 가 target. Long 두 물체 task 는 채점 code 와 같은 규칙 |
| 확인 | Grounded-SAM-2 를 이 script 로 다시 채점한 IoU 가 원장 (`grounding_frames.csv`) 의 같은 frame 값과 40 / 40 모두 일치 (최대 차 0) |

바꾼 파라미터 없음 (`λ_L` = 0.01 은 #1 에 이미 기록). paper_revision.md 에 새 행을 추가하지 않았다.

## 결과 (random-40)

| | AG3S-VLA | Grounded-SAM-2 | 차이 AG3S − GSAM2 (paired episode bootstrap 95 % CI, 2,000 회) |
|---|---:|---:|---|
| precision (두 방법 모두 출력이 있는 34 frame) | **0.723** | 0.482 | **+0.241 [+0.025, +0.463]** (34 frame, 27 episode) |
| recall (40 frame) | 0.369 | 0.493 | −0.124 [−0.340, +0.093] |
| soft IoU (40 frame) | 0.363 | 0.398 | −0.035 [−0.218, +0.152] |
| ID (40 frame) | **0.675** | 0.375 | — |
| 출력 없음 | 0 / 40 | 6 / 40 | — |

- precision 은 AG3S-VLA 가 높고 95 % CI 가 0 을 넘는다. recall 과 IoU 는 CI 가 0 을 포함한다 (차이가 확인되지 않음).
- 34 frame 중 AG3S precision 이 Grounded-SAM-2 보다 높은 frame 25, 낮은 frame 8. AG3S precision 은 0.9 이상 25 frame, 0.1 이하 9 frame 으로 둘로 갈린다 (영역이 target 위에 있거나, 다른 물체 위에 있음).
- tuning-20 (참고): precision 0.630 vs 0.423 (14 frame, 차이 +0.207 [+0.017, +0.413]), recall 0.375 vs 0.387, IoU 0.369 vs 0.277, ID 0.55 vs 0.30.

## 그림

[fig_grounding_small.png](fig_grounding_small.png) (300 dpi, [PDF](fig_grounding_small.pdf))

- (a) frame 별 precision (34 frame).
- (b) 평균과 차이의 95 % CI.
- (c) 예시 4 frame. 선택 규칙 (그리기 전에 고정): 두 방법 모두 출력이 있는 34 frame 을 precision 차이 순으로 정렬해 12.5 / 37.5 / 62.5 / 87.5 % 위치의 frame. head camera, 주황 = AG3S-VLA `R_t`, 파랑 = Grounded-SAM-2 mask, 흰 선 = target (simulator, 채점에만 사용). 목록: [examples.json](examples.json).

## 파일

- `frames_random40_lam0.01.csv`, `frames_tuning20_lam0.01.csv`: frame 별 두 방법의 IoU · precision · recall · ID · 예측 voxel 수
- `summary_lam0.01.json`: 위 표의 값과 bootstrap
- script: `supplyment/tools/grounding_small.py`, `supplyment/tools/grounding_small_fig.py`

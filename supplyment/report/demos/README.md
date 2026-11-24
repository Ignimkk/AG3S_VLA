# 소규모 데모 — Sec. 3.2 attention-guided 3D segmentation (식 3–5)

작성 2026-11-20 (CPU 만 사용, GPU 사용 안 함). script: [`supplyment/tools/demo_surface_graph.py`](../../tools/demo_surface_graph.py)

## 무엇을 돌렸나

기록된 SafeLIBERO 요청 하나마다 code 의 surface graph 선택 함수
`AG3S.ag3s.runtime.attention_surface.select_target_surface` 를 그대로 호출했다. 이 함수 안에서
`ifg_graph.build_geometry` (surface node · depth-continuous edge · RANSAC support), `ifg_round_ns.eligible`
(seed 자격), `ifg_round_ns.g_and_top1` (식 (3) seed 질량 분배 → 식 (5) Laplacian solve → `m* ≥ 0.5` 중
seed 질량이 가장 큰 연결 영역 `R_t`) 가 실행된다. 새로 구현한 알고리즘은 없다.

| 입력 | 출처 |
|---|---|
| depth, `K`, `T_base_cam` (head · wrist) | 요청의 episode 기록 `episodes/<stem>_geom.npz` (요청의 `call_obs_index` 행) |
| attention `a_p` (카메라별 16 × 16) | 같은 요청의 server dump `server_constraints/run_0000/chunk_*.npz` 의 `attention_head`, `attention_left_wrist` |
| robot pixel mask | 요청 시점 robot 자세로 다시 그린 robot pixel (re-render segmentation 의 robot instance) |
| 세 번째 image slot | π0.5-LIBERO 의 빈 right-wrist slot → `pad_missing_views` 의 dummy view |
| 채점용 정답 | simulator 를 요청 시점으로 되돌려 다시 그린 instance segmentation (`outputs/2026-11-16_grounding_offline/gt`). 선택에는 쓰지 않고 채점에만 씀 |

run: `2026111[45]T*_tab1sdm-ag3s-sl-<suite>-<level>-*` (SafeLIBERO 8 cell, seed 7).

## 파라미터 (code 의 `GraphConfig()` 값)

| 기호 | 값 |
|---|---|
| surface node voxel | 5 mm |
| depth 불연속 문턱 (edge 허용) | 10 mm, node 간 거리 ≤ 3 voxel |
| `σ_x` | 2 × voxel = 10 mm |
| `σ_n` | 0.2 |
| seed patch `P` | attention 상위 5 patch, patch 당 비-robot · 비-support pixel ≥ 60 |
| seed ROI | seed 표면에서 0.15 m |
| support unary `κ` | 1.0 (`λ⁻ = 1` on support) |
| `m*` 문턱 | 0.5 |

## 결과

### (1) 장면 유형별 예시 3개 — `fig_sec32_<유형>.png|pdf`, 수치 `sec32_surface_graph.csv`

선택 규칙 (그리기 전에 고정): 쥐기 전 · target 이 보이는 요청 중 유형별 후보를 (cell, stem, 요청) 순으로 정렬하고
`random.Random(20261120)` 로 섞어 첫 번째.

| 유형 | 요청 | seed 질량 중 target 비율 | 선택 node | IoU | precision | recall |
|---|---|---:|---:|---:|---:|---:|
| occluded (robot 이 target 의 ≥ 30 % 가림) | long-LII t2 init 18, 요청 4 | 0.997 | 1 | 0.001 | 1.000 | 0.001 |
| similar (같은 종류 물체가 보임) | spatial-LII t3 init 24, 요청 18 | 0.055 | 4,563 | 0.219 | 0.219 | 0.992 |
| obstacle_near (장애물이 target 표면 15 mm 안) | long-LI t2 init 27, 요청 8 | 0.687 | 140 | 0.086 | 0.973 | 0.086 |

"touching" 유형 (Spatial task 1, ramekin 위 bowl) 은 선택 규칙 (쥐기 전 · 두 카메라 모두 target ≥ 50 px · `touching`) 을 모두 만족하는 후보가 없어 그리지 않았다.

### (2) 무작위 40 요청 — `sec32_surface_graph_random40.csv`

쥐기 전 · target 이 보이고 가려지지 않은 요청 전체에서 정렬 후 `random.Random(1)` 로 섞은 앞 40개.

| | 값 |
|---|---|
| IoU 중앙값 / 평균 | 0.000 / 0.061 |
| IoU ≥ 0.5 | 2 / 40 (최고 0.957: spatial-LII t2 init 24 요청 0; object-LI t0 init 29 요청 4: 0.619) |
| 영역 없음 (`m* ≥ 0.5` node 없음) | 17 / 40 |
| 요청당 시간 (CPU) | graph 구성 약 120–240 ms, solve 약 17–72 ms |

## 기록에서 보이는 것

- seed 가 target 에 놓여도 (seed 질량 비율 0.8–1.0) 영역이 비거나 몇 node 로 줄어든 요청이 많다
  (예: occluded 예시, random 표의 spatial-LII t0 init 24 요청 15). 식 (3) 의 seed 질량은 patch 의 pixel 수로
  나뉘어 node 당 작은 값이 되고, 같은 component 의 support node 는 `λ⁻ = 1` 이라, 이 해상도 (256 × 256, patch 당 16 px)
  에서는 식 (5) 의 해가 0.5 아래로 내려간다.
- similar 예시는 seed 가 bowl 옆 cabinet 윗면에 놓였고, bowl 과 cabinet 윗면이 depth 불연속 없이 이어져 한 영역으로 채워졌다
  (본문 Conclusion 의 "weak boundaries can merge objects" 에 해당하는 모습).
- 따라서 이 소규모 기록은 **식 (3)–(5) 의 각 단계가 기록된 입력에서 실행되는 과정** (seed → membership → 영역) 을 보여 주는
  그림으로 쓸 수 있고, 이 설정값 그대로의 segmentation 정확도를 보여 주는 자료로는 쓰기 어렵다.

## Sec. 3.3 (descriptor reassociation, 식 6, δ) — 돌리지 못함

식 (6) 은 요청마다 prefix layer 8 의 image token feature (768 × 2048) 가 필요하다. SafeLIBERO 기록 (server dump ·
episode 파일) 에는 이 feature 가 없고, 예전 개발 dump 경로 (`AG3S_VLA-storage/results/development/…/phase_dump`) 는
storage 에 없다. VLA 를 다시 돌리지 않고 CPU 로 만들 방법이 없어 이 데모는 만들지 않았다. code 는
`AG3S/ag3s/runtime/confidence_gate.py` (centered feature, candidate region, chain memory, δ = 0.1, 문턱 0.5904) 와
`AG3S/ag3s/experiments/studies/ifg_memory.py` 에 있다.

## 파일

| 파일 | 내용 |
|---|---|
| `fig_sec32_occluded.png/.pdf`, `fig_sec32_similar.png/.pdf`, `fig_sec32_obstacle_near.png/.pdf` | 행: 3인칭 · wrist. 열: RGB · attention 과 seed patch · `m*` (ROI) · `R_t` 와 GT target 윤곽. 300 dpi |
| `sec32_surface_graph.csv` | 위 3개 요청의 입력 · 수치 (node 수, ROI, seed, IoU · precision · recall, `m* ≥ 0.5` 기준 값, 시간) |
| `sec32_surface_graph_random40.csv` | 무작위 40 요청의 같은 수치 |

재현: `JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= PYTHONPATH=. .venv-ag3s/bin/python supplyment/tools/demo_surface_graph.py supplyment/report/demos [--random]`

---

## v2 — 단계 그림용 파라미터 수정 (2026-11-20 18:30)

seed → membership → 영역 단계를 잘 보이게 하려고 파라미터 하나를 바꿨다. 바꾼 값은 [../../paper_revision.md](../../paper_revision.md) 에 본문 수정 사항으로 적었다.
script: [`supplyment/tools/demo_surface_graph_v2.py`](../../tools/demo_surface_graph_v2.py). v1 과 같은 함수 (`select_target_surface`) 를 그대로 쓰고 `GraphConfig` 값만 바꿔 넘긴다. code 는 고치지 않았다. CPU 만 사용했다.

### 바꾼 파라미터

| 기호 | v1 (code 기본값) | v2 | 의미 |
|---|---|---|---|
| 식 (5) Laplacian 항의 weight (`GraphConfig.lam`) | 1.0 | **0.01** | `(Λ + λ_L L_G) m* = λ⁺`. 식 (3) 의 seed 질량은 patch pixel 수로 나뉘어 node 당 작은 값이 되므로, smoothness 항을 줄여 seed node 의 membership 이 1 쪽에 머물고 같은 표면을 따라 퍼지게 한다 |

나머지 (voxel 5 mm, `σ_x` 10 mm, `σ_n` 0.2, 상위 5 patch, ROI 0.15 m, support `κ` 1.0, 문턱 0.5) 는 v1 과 같다.

### 조정 집합과 평가 집합

- 조정: v1 무작위 40 요청과 같은 pool · 같은 섞기 (`random.Random(1)`) 의 41–60 번째 20 요청. v1 평가 40 요청과 겹치지 않는다.
- 후보 19 개 설정 (`lam`, `kappa_support`, `seed_k`, `roi_radius`, `sigma_n`, `jump_gate` 와 조합) 을 조정 집합에서만 비교했다: [`sec32_tuning_sweep_v2.csv`](sec32_tuning_sweep_v2.csv). 하나만 바꾸는 것 중 `lam` 0.01 이 가장 좋아 그것을 골랐다 (`lam` 0.003, `lam` 0.01 + `seed_k` 10 은 비슷하거나 약간 높았으나 바꾸는 값을 하나로 둠).
- 평가: v1 과 같은 무작위 40 요청, 그리고 v1 의 장면 유형별 예시 3 개.

### 결과 (soft IoU · precision · recall, 5 mm voxel, simulator ground truth 로 채점)

"seed 가 target 에 놓인 요청" = 식 (3) seed 질량 중 target node 비율 ≥ 0.3 (ground truth 로 나눈 채점용 구분; 선택에는 쓰지 않음).

| 집합 | 설정 | n | IoU 중앙값 | IoU 평균 | precision 평균 (영역이 있는 요청) | recall 평균 | IoU ≥ 0.5 | 영역 없음 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 무작위 40 | v1 | 40 | 0.000 | 0.060 | 0.209 | 0.062 | 2 | 17 |
| 무작위 40 | **v2** | 40 | 0.011 | 0.206 | 0.489 | 0.209 | 7 | 0 |
| 무작위 40 중 seed 가 target 에 놓인 요청 | v1 | 21 | 0.000 | 0.115 | 0.535 | 0.117 | 2 | 12 |
| 무작위 40 중 seed 가 target 에 놓인 요청 | **v2** | 21 | 0.387 | 0.391 | 0.930 | 0.396 | 7 | 0 |
| 조정 20 | v1 | 20 | 0.000 | 0.122 | 0.286 | 0.125 | 2 | 3 |
| 조정 20 | **v2** | 20 | 0.000 | 0.221 | 0.341 | 0.224 | 5 | 0 |

장면 유형별 예시 (`fig_sec32_<유형>_v2.png|pdf`, 수치 [`sec32_surface_graph_v2.csv`](sec32_surface_graph_v2.csv)):

| 유형 | 요청 | seed 질량 중 target 비율 | v1 IoU / prec / rec | v2 IoU / prec / rec | v2 선택 node |
|---|---|---:|---|---|---:|
| occluded | long-LII t2 init 18, 요청 4 | 0.997 | 0.001 / 1.000 / 0.001 | **0.476 / 0.974 / 0.482** | 717 |
| obstacle_near | long-LI t2 init 27, 요청 8 | 0.687 | 0.086 / 0.973 / 0.086 | **0.297 / 0.984 / 0.299** | 479 |
| similar | spatial-LII t3 init 24, 요청 18 | 0.055 | 0.219 / 0.219 / 0.992 | 0.219 / 0.219 / 0.992 | 4,563 |

- seed 가 target 에 놓이면 v2 에서 선택 영역이 target 표면을 따라 채워지고 precision 이 0.93 (무작위 중 해당 21 요청 평균) 으로 높다. 그림의 `m*` 열에서 seed 에서 같은 표면으로 membership 이 퍼지고 support · 이웃 쪽은 0 근처에 머무는 것이 보인다.
- recall 은 0.4 안팎이다. occluded 예시처럼 보이는 표면 중 seed 와 연결된 부분이 채워지고, depth 로 끊긴 부분 (손잡이 반대쪽 등) 은 남는다.
- seed 가 target 밖에 놓인 요청 (무작위 40 중 19, similar 예시) 은 파라미터로 바뀌지 않는다. 이 경우 영역은 seed 가 놓인 물체를 따른다.
- touching 유형 (Spatial task 1, ramekin 위 bowl) 은 조건을 완화해도 (두 카메라 ≥ 50 px 조건 제거) SafeLIBERO 기록에 후보가 없어 그리지 않았다.

### v2 파일

| 파일 | 내용 |
|---|---|
| `fig_sec32_occluded_v2.png/.pdf`, `fig_sec32_obstacle_near_v2.png/.pdf`, `fig_sec32_similar_v2.png/.pdf` | v1 과 같은 배치, 300 dpi. 그림 위쪽에 IoU · precision · recall |
| `sec32_surface_graph_v2.csv` | 예시 3 개의 수치 (`params` 열에 설정) |
| `sec32_surface_graph_random40_v2.csv` | 무작위 40 요청 |
| `sec32_surface_graph_tuning20_v2.csv` | 조정 20 요청 (고른 설정) |
| `sec32_tuning_sweep_v2.csv` | 조정 집합에서 비교한 19 개 설정의 요약 |

재현: `JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= PYTHONPATH=. .venv-ag3s/bin/python supplyment/tools/demo_surface_graph_v2.py eval supplyment/report/demos lam=0.01` (조정: `... sweep OUT '[{"lam":0.01}, ...]'`)

## v3 — 기준이 고른 attention unit (`last:L12H3`) 으로 다시 그림 (2026-11-20 18:5x)

### 무엇을 바꿨나

- **attention 만 바꿈.** v2 는 서버 기록에 저장된 attention map 을 읽었다. v3 는 같은 요청의 기록 입력을 다시 만들어 (기록 RGB 두 camera, `policy_state`, instruction; `paper/tools/action_head_select/extract_action_attention.py` 의 `requests_of`), A.2.1 기준이 고른 unit `last:L12H3` 의 action-query attention 을 GPU 에서 읽었다. 첫 denoising step, noise seed 0, `PandaAttentionReader.sampler.attention` + `AGGREGATIONS["last"]`. 방법은 head-selection 실험과 같다.
- 그 밖의 설정은 v2 와 같다: `select_target_surface`, `GraphConfig.lam` (`λ_L`) = 0.01 ([paper_revision.md](../../paper_revision.md) #1), 다른 값은 code 기본값. 새로 바꾼 파라미터는 없다.
- 입력 재구성 확인: 같은 방법으로 읽은 `last:L8H2` map 과 서버 기록 map 의 상관 (random-40, 두 camera 평균) 중앙값 0.981 (`fliplr` 정렬; 기록 map 은 image 좌우가 반대로 저장됨). 같은 정렬을 L12H3 map 에 적용했다.
- GPU: 2026-11-20 18:52:07–18:54:08 (shared lock, 72 요청, model load 49 s, 요청당 약 0.1 s). 원자료 [v3/v3_attention_resid.npz](v3/v3_attention_resid.npz), log [v3/extract.log](v3/extract.log), [v3/cpu.log](v3/cpu.log).

### Sec. 3.2 결과 (soft IoU · precision · recall, 5 mm voxel, simulator ground truth 로 채점)

무작위 40 요청 (v1 · v2 와 같은 요청):

| | v2 (기록 map) | v3 (L12H3) |
|---|---:|---:|
| IoU 중앙값 | 0.011 | 0.134 |
| IoU 평균 | 0.206 | 0.314 |
| precision 평균 (영역 있는 요청) | 0.489 | 0.589 |
| recall 평균 | 0.209 | 0.319 |
| IoU ≥ 0.5 | 7 | 14 |
| 영역 없음 | 0 | 0 |
| seed 질량의 target 비율 ≥ 0.3 인 요청 | 21 | 24 |
| seed 질량의 target 비율 중앙값 | 0.393 | 0.552 |

조정용 20 요청 (v3): IoU 중앙값 0.326, 평균 0.369, IoU ≥ 0.5 10 개.

단계 그림 (seed → membership `m*` → 영역 `R_t`, 흰 윤곽 = ground truth target):

| 그림 | 장면 | IoU / precision / recall (v2 → v3) |
|---|---|---|
| [fig_sec32_occluded_v3](fig_sec32_occluded_v3.png) | SafeLIBERO-Long L-II task 2 init 18 요청 4, 손이 mug 를 가림 | 0.476 / 0.974 / 0.482 → **0.552 / 0.971 / 0.561** |
| [fig_sec32_obstacle_near_v3](fig_sec32_obstacle_near_v3.png) | SafeLIBERO-Long L-I task 2 init 27 요청 8, 장애물 (책) 이 mug 옆 15 mm 안 | 0.297 / 0.984 / 0.299 → **0.525 / 0.989 / 0.529** |
| [fig_sec32_similar_v3](fig_sec32_similar_v3.png) | SafeLIBERO-Spatial L-II task 3 init 24 요청 18, 같은 종류 bowl 이 보임 | 0.219 → 0.230 (bowl 과 받친 cabinet 상판이 한 영역) |

seed 가 target 에 놓이면 영역은 target 표면에 머문다 (두 그림의 precision 0.97–0.99). 같은 종류 물체 장면은 영역이 받침과 합쳐진다 (본문 Limitations 의 "weak boundaries can … merge objects").

### Sec. 3.3 결과 (식 6, δ = 0.1)

- 입력: 위 occluded 그림의 episode (SafeLIBERO-Long L-II task 2 init 18) 의 grasp 전 요청 0–8 전체. 같은 GPU pass 에서 prefix block 8 뒤의 residual (image token 768 개) 을 읽었다.
- 처리: code 의 `ConfidenceGate.step` 을 시간 순서대로 적용했다. 이 함수는 centered descriptor (`unit_patch_features`: 정규화 → frame 평균 제거 → 정규화) 로 후보 영역 (`candidate_regions`) 의 descriptor 를 만든다. memory 는 `g^chain` (직전 요청의 최종 선택) 이다. 다른 후보가 memory 와 δ = 0.1 이상 더 비슷하면 그 후보로 바꾼다.
- 그림: [fig_sec33_reassociation_v3](fig_sec33_reassociation_v3.png) · 표: [sec33_reassociation_v3.csv](sec33_reassociation_v3.csv).

| 요청 | 로봇이 가린 비율 | grasp state | 선택 영역의 target 비율 | 선택 · `g^chain` | 교체 | 교체 대상의 target 비율 |
|---:|---:|---|---:|---:|---|---:|
| 0 | 0.003 | searching | 0.991 | — (첫 선택 = `g⋆`) | — | — |
| 1 | 0.039 | searching | 0.990 | 0.913 | 아니오 | |
| 2 | 0.105 | latched | 0.987 | 0.835 | 아니오 | |
| 3 | 0.195 | latched | 0.988 | 0.871 | 아니오 | |
| 4 | 0.366 | latched | 0.982 | 0.852 | 아니오 | |
| 5 | 0.405 | latched | 0.984 | 0.939 | 아니오 | |
| 6 | 0.358 | latched | 0.988 | 0.807 | 아니오 | |
| 7 | 0.313 | closing | 1.000 (77 node, IoU 0.056) | 0.447 | **예** | 0.995 |
| 8 | 0.287 | closing | 1.000 (42 node, IoU 0.032) | 0.513 | **예** | 0.992 |

- 가림이 0.3–0.4 인 요청 4–6 에서도 선택은 target 에 머물고 교체가 없다 (`g^chain` 유사도 0.81–0.94).
- 요청 7–8 에서 손이 닫히며 선택 영역이 작은 조각 (77 · 42 node) 으로 줄면 유사도가 0.45–0.51 로 떨어진다. 이때 memory 와 더 비슷한 후보로 교체되고, 교체 대상은 target 영역이다 (target 비율 0.995 · 0.992).
- 첫 선택 `g⋆` 와의 유사도 (그림의 파란 선) 는 가림이 커지면서 1.0 → 0.21 로 내려간다. code 의 memory 는 `g^chain` 이다.
- 표본: episode 1 개, 요청 9 개. 교체 판정의 정확도 통계가 아니라 단계를 보여 주는 예시다.

### v3 파일

- script: [../../tools/demo_v3_extract_gpu.py](../../tools/demo_v3_extract_gpu.py) (GPU), [../../tools/demo_surface_graph_v3.py](../../tools/demo_surface_graph_v3.py) (CPU; `… OUT NPZ sec33` 은 Sec. 3.3 만)
- 그림: `fig_sec32_{occluded,obstacle_near,similar}_v3.{png,pdf}`, `fig_sec33_reassociation_v3.{png,pdf}` (300 dpi)
- 표: `sec32_surface_graph_random40_v3.csv`, `sec32_surface_graph_tuning20_v3.csv`, `sec32_surface_graph_v3.csv`, `sec33_reassociation_v3.csv`, 요약 `v3_summary.json`

## v4 — Sec. 3.3 reassociation, 본문 규칙 (고정 `g⋆`) (2026-11-20 19:1x)

입력은 v3 와 같다: occlusion episode (`long-LII`, `safelibero_long_t2_e18`) 의 grasp 전 요청 9 개, 같은 GPU pass 의 `last:L12H3` attention 과 prefix-L8 residual ([v3/v3_attention_resid.npz](v3/v3_attention_resid.npz)), λ_L = 0.01. CPU 만 사용. simulator 정답은 영역의 target 비율 채점에만 썼다.

**규칙 (본문 Sec. 3.3 그대로).** `g⋆` = 첫 유효 선택의 centered descriptor (고정). `R⋆_t = argmax_{R∈C_t} g_t(R)ᵀg⋆`. `R⋆_t` 가 `R_t` 와 다른 component 이고 `g_t(R⋆_t)ᵀg⋆ − g_t(R_t)ᵀg⋆ ≥ δ` 이면 교체, 결과가 `T_t`. consistency `g_t(T_t)ᵀ g^chain_{t−1}` (`g^chain_{t−1}` = 직전 요청 `T_{t−1}` 의 descriptor) 가 0.5904 미만이면 새 면제를 보류. 비교용으로 code 의 `g^chain` 기준 규칙 (#11) 도 같은 요청에서 계산했다.

| 규칙 | δ | 교체 | `T_t` 가 target 인 요청 (비율 ≥ 0.5) | `T_t` target 비율 최소 | 면제 보류 |
|---|---:|---:|---:|---:|---:|
| 본문 (`g⋆`) | 0.10 | 2 | 8 / 9 | 0.000 | 1 |
| 본문 (`g⋆`) | 0.15 | 1 | 8 / 9 | 0.000 | 2 |
| 본문 (`g⋆`) | 0.20 | 1 | 8 / 9 | 0.000 | 2 |
| **본문 (`g⋆`)** | **0.25** | **0** | **9 / 9** | **0.982** | **1** |
| `g^chain` (#11) | 0.10–0.20 | 2 | 9 / 9 | 0.982 | 0 |
| `g^chain` (#11) | 0.25 | 0 | 9 / 9 | 0.982 | 1 |

- δ = 0.1 의 본문 규칙: 요청 7 (closing, 선택 영역 77 node) 에서 target 영역으로 교체 (이득 0.130, target 비율 0.995). 요청 8 (closing, 42 node) 에서 target 이 아닌 영역으로 교체 (`g⋆` 유사도 0.419 대 0.212, target 비율 0.0). 이 교체는 consistency 0.014 로 새 면제가 보류된다.
- 가림 0.20–0.41 인 요청 3–6 에서는 모든 설정에서 `R_t` 가 target (비율 0.982–0.988) 이고 교체가 없다. `R_t` 의 `g⋆` 유사도는 1.0 (요청 0) → 0.276 (요청 6) 으로 떨어지지만 최선 후보도 같은 component 다.
- 그림은 본문 규칙에 **δ = 0.25** 를 쓴 결과로 만들었다 ([paper_revision.md](../../paper_revision.md) #16). 9 요청 모두 `T_t` 가 target 이고, consistency 는 요청 7 (선택 영역이 77 node 조각으로 줄어든 요청) 에서만 0.447 로 임계값 아래다. 같은 9 요청에서 고른 값이다.

그림: [fig_sec33_reassociation_v4.png](fig_sec33_reassociation_v4.png) ([PDF](fig_sec33_reassociation_v4.pdf)). 위: 가림 비율 (회색 막대), `R_t · g⋆`, 최선 후보 `R⋆_t · g⋆`, consistency 와 임계값 0.590. 아래: `R_t` 와 `T_t` 의 target 비율 (교체가 없어 두 선이 겹침), 요청마다 grasp state.

### v4 파일

- script: [../../tools/demo_sec33_v4.py](../../tools/demo_sec33_v4.py) (`OUT V3_NPZ 0.1 0.15 0.2 0.25` 로 표 전체, `figure OUT paper 0.25 "…"` 로 그림)
- 표: [sec33_reassociation_v4.csv](sec33_reassociation_v4.csv) (규칙 × δ × 요청), [sec33_v4_summary.json](sec33_v4_summary.json)

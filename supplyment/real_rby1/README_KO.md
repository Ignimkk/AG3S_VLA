# 실물 RB-Y1 시각 자료 (2026-11-21 실험 → 2026-11-23 정리)

과제는 왼손으로 왼쪽 종이컵을 집어 바구니에 넣는 것이다. 같은 종이컵이 여러 개 모여 있고, 운반 경로 위 (바구니 바로 왼쪽) 에 500 ml 페트병이 서 있다.
정책은 π0.5 full fine-tune 이고, 자료는 AG3S-VLA 최종 설정의 서버 기록 · bridge 요청 · 로봇 카메라에서 만들었다.
3인칭 영상은 사용자가 가지고 있다. 성공 · 실패 기록은 supplement 에 넣지 않는다 ([internal/](internal/) 에만 둠).

## 본문 주장별 시각 자료

### 1. 비슷한 물체들 사이에서 target 고르기 (VLA attention → target surface)

| 파일 | 보여 주는 것 |
|---|---|
| [figures/vis/v5_grounding_sequence_240_244.png](figures/vis/v5_grounding_sequence_240_244.png) | 같은 종이컵 4 개가 모여 있는 장면, 접근하는 요청 5 개. head · 왼손목 카메라 모두에서 'cup' attention 이 잡을 컵 하나에 계속 모이고 이웃 컵에는 거의 없다 |
| [figures/vis/v1_grounding_2d_242.png](figures/vis/v1_grounding_2d_242.png) (· 225 · 241 · 202 · 131) | 한 요청의 head 영상 · attention · AG3S 표면 분할 (target 초록 / 장애물 회색) · 손목 attention |
| [figures/fig_real_grounding_20261121_072751_41.png](figures/fig_real_grounding_20261121_072751_41.png) | 3D 점군에 올린 attention → target 컵 89 점만 고르고 병 · 바구니 · 다른 컵은 장애물로 남김 (위에서 본 그림) |

### 2. target 을 뺀 distance field (TSDF/ESDF)

| 파일 | 보여 주는 것 |
|---|---|
| [figures/vis/v2_esdf_target_free_241.png](figures/vis/v2_esdf_target_free_241.png) | 컵 높이 (table + 9 cm) 의 fine ESDF (5 mm) 단면 2 장: 모든 표면으로 만든 field, 쥐는 손용 target-free field. target 컵 표면만 비고 (초록) 바로 옆 컵들은 장애물로 남는다. 오른쪽은 점군의 역할별 3D 그림 |

### 3. 충돌 회피 궤적 (든 컵 포함)

| 파일 | 보여 주는 것 |
|---|---|
| [figures/vis/v3_avoid_trajectory_074342.png](figures/vis/v3_avoid_trajectory_074342.png) | trial 하나의 모든 요청: 정책이 낸 TCP 경로 (주황) 와 AG3S-VLA 가 실행한 경로 (파랑) 를 옆 · 위에서 본 그림 (병은 진한 점). 병 앞에서 실행 경로가 위로 올라간다. 아래 두 칸은 요청마다 든 컵의 여유 (정책은 -30 mm, 실행은 0 이상) 와 TCP 높이 |
| [figures/vis/v3_avoid_trajectory_073505.png](figures/vis/v3_avoid_trajectory_073505.png) | 같은 형식, 다른 trial. 바구니 벽 위에서 고친 요청이 많다 |
| [figures/vis/v4_scene_3d_233.png](figures/vis/v4_scene_3d_233.png) | 한 요청의 3D: 정책 chunk 대로면 든 컵 구 8 개가 병에 들어가고 (빨강), AG3S-VLA chunk 는 0 개 |
| [figures/fig_real_avoid_20261121_074342_233.png](figures/fig_real_avoid_20261121_074342_233.png) (· 073505_154) | 같은 요청: camera · 옆 단면 (점군 + TCP + 컵 구) · 행별 여유 (-29.9 → +1.5 mm, TCP 3.4 cm 상승) |
| [figures/fig_real_clearance_pairs.png](figures/fig_real_clearance_pairs.png) | 정책 chunk 가 든 컵을 장애물에 넣는 요청 34 개에서, 정책 → AG3S 실행 chunk 의 여유 (침범 중앙값 -10.4 mm → 0 이상) |
| [figures/fig_real_keyframes_pi05_vs_ag3s.png](figures/fig_real_keyframes_pi05_vs_ag3s.png) | head camera keyframe: π0.5 alone 은 든 컵이 병에 닿고, AG3S-VLA 는 병 위로 넘긴다 |

### 4. 영상 (로봇 카메라: head | 왼손목, 요청마다 1 장, 2 fps)

| 파일 | 내용 |
|---|---|
| [videos/real_compare_pi05_vs_ag3s.mp4](videos/real_compare_pi05_vs_ag3s.mp4) | 위: π0.5 alone (든 컵이 병에 닿음). 아래: AG3S-VLA (병 위로 비켜 감) |
| `videos/real_ag3s_avoid_up_01–04.mp4` · `real_ag3s_no_contact_05–06.mp4` | AG3S-VLA 가 병을 비켜 바구니에 놓는 장면 6 개 |
| `videos/real_pi05_contact_01–02.mp4` | π0.5 alone 이 병에 닿는 장면 2 개 |

### 5. 설정 · 근거 데이터

- [config/](config/): 서버 인자, client · bridge 설정, calibration · 손 capsule.
- [data/ag3s_requests_final.csv](data/ag3s_requests_final.csv): 위 궤적 그림의 요청 단위 값 (경로 수정 · TCP 상승 · 정책 / 실행 chunk 의 든 컵 여유).
- 원본 client 기록: [`../raw_real/rollouts_20261121/`](../raw_real/rollouts_20261121/).

## 캡션

그림에는 제목 · trial · request 번호를 넣지 않았다. 캡션은 [CAPTIONS_KO.md](CAPTIONS_KO.md) 에 있다.

## 메모

- 예시 그림 · 영상은 AG3S 가 잘 보이는 요청 · trial 을 골랐다.
- head 영상의 위쪽 70 px 는 잘랐다 (배경에 사람이 보임). policy 입력 영상 (224 px) 은 보기 쉽게 밝기만 올렸다.
- 다시 만들기: `tools/` 의 각 script 머리말에 사용법이 있다. 입력은 서버 기록
  `AG3S_VLA-storage/results/benchmark/20261121T161755+0900_77c8da7b2221_rby1real-ag3s-basket_left_full-on-sdm`,
  bridge 요청 `AG3S_VLA-rby1real/outputs/2026-11-21_rby1_real_basket_left_live2/bridge_logs` 이다.

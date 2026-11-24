# 실물 RB-Y1 그림 · 영상 캡션 (2026-11-23)

그림에는 제목을 넣지 않았다. 축 이름 · 단위와 범례만 그림에 있다.
trial · request 번호와 패널 설명은 아래 캡션에 쓴다. 패널은 왼쪽에서 오른쪽, 위에서 아래 순서로 (a)(b)(c)… 이다.
모든 자료의 출처는 같다: 2026-11-21 실물 RB-Y1, AG3S-VLA 최종 설정, 왼손 종이컵 → 바구니, 바구니 왼쪽에 500 ml 페트병.

## Target grounding

**figures/vis/v5_grounding_sequence_240_244.png**
같은 종이컵 4 개 사이에서 target 하나를 따라가는 attention. trial 074518 의 연속 request 240–244 이다 (grasp 상태: searching 3 → latched 2).
- 윗줄: head camera (policy 입력) 위에 VLA 의 'cup' attention (layer 10, head 7, 16×16 token).
- 아랫줄: 왼손목 camera 위에 같은 attention.

**figures/vis/v1_grounding_2d_242.png** (같은 형식: 241 · 225 · 202 · 131)
- (a) head camera (policy 입력).
- (b) 'cup' attention.
- (c) AG3S 표면 분할. 초록 = target 표면, 회색 = 장애물 표면, 색 없음 = 로봇 · depth 없음.
- (d) 왼손목 camera 와 attention.

request 와 trial: 242 · 241 = trial 074518, 225 = trial 074342, 202 = trial 074153, 131 = trial 073505.

**figures/fig_real_grounding_20261121_072751_41.png**
trial 072751, request 41 (grasp 전).
- (a) head camera.
- (b) 위에서 본 fused cloud. 색은 정규화한 'cup' attention 이다.
- (c) AG3S-VLA 가 고른 target 컵 89 점 (초록, field 에서 뺌) 과 나머지 표면 (회색, 장애물로 남김).

## Target-free distance field

**figures/vis/v2_esdf_target_free_241.png**
trial 074518, request 241. fine ESDF 는 voxel 5 mm 이고, 높이 table + 9 cm 에서 자른 단면이다.
- (a) 모든 표면으로 만든 field.
- (b) 쥐는 손이 쓰는 target-free field. 초록 = (a) 에서는 점유, (b) 에서는 빈 voxel (target 컵 표면). 검은 선 = 2.5 mm 등거리선. 바로 옆의 같은 컵들은 (b) 에도 장애물로 남는다.
- (c) fused cloud 를 역할별로 그린 3D. target 컵 89 점은 초록이다.

색 막대는 거리 (m) 이고 0.08 m 에서 자른다.

## 충돌 회피 궤적

**figures/vis/v3_avoid_trajectory_074342.png**
trial 074342, request 221–238 (18 개).
- (a) 옆 (y–z). 선 하나 = request 하나의 실행 8 행 TCP. 주황 = 정책 chunk, 파랑 = AG3S-VLA 가 실행한 chunk. 진한 점 = 병, 회색 = 병 근처 (x ± 12 cm) fused cloud.
- (b) 위 (x–y).
- (c) request 마다 든 컵 구의 최소 여유 (fine ESDF − 반지름). 컵을 쥔 request 229–238 만이다. 정책 chunk 는 request 233 · 234 에서 −29.9 mm 이고, 실행 chunk 는 모두 0 이상이다.
- (d) request 마다 실행 8 행의 최대 TCP 높이. 병 위에서 AG3S-VLA 가 최대 3.4 cm 더 높게 지난다.

**figures/vis/v3_avoid_trajectory_073505.png**
같은 형식, trial 073505, request 131–159 (29 개). 정책 chunk 의 최소 여유는 −24.9 mm 이고, 고친 request 는 대부분 바구니 벽 위에 있다.

**figures/vis/v4_scene_3d_233.png**
trial 074342, request 233.
- 그린 것: 서버가 붙인 든 컵 구 (2 개, 반지름 46 mm) 를 실행 8 행에 걸쳐 그렸고, 마지막 행은 진하게 했다. 검은 점 = 손 constraint 구, 진한 점 = 병, 회색 = fused cloud.
- (a) 정책 chunk: 구 · 행 16 개 중 8 개가 field 를 1 mm 넘게 침범한다 (빨강).
- (b) AG3S-VLA chunk: 침범하는 구가 없다.

**figures/fig_real_avoid_20261121_074342_233.png**
trial 074342, request 233.
- (a) head camera.
- (b) 옆 단면 (|x − x_cup| < 4 cm 의 fused cloud). TCP 8 행과, 가장 깊이 침범한 행 (7) 의 든 컵 구가 함께 그려져 있다.
- (c) 행마다 든 컵 여유. 정책 chunk −29.9 mm → AG3S-VLA +1.5 mm, TCP 3.4 cm 상승.

같은 형식의 다른 그림:
- **…_073505_154.png**: trial 073505, request 154, 행 5. −24.9 → +3.5 mm, TCP 3.0 cm 상승.
- **…_073934_191.png**: trial 073934, request 191, 장애물 배치가 다르다. −40.7 → +0.8 mm, TCP 8.5 cm 상승.

**figures/fig_real_clearance_pairs.png**
정책 chunk 가 든 컵을 장애물 (병 · 바구니 벽) 에 넣는 request 34 개. 최종 설정 8 trial 의 request 186 개 중 5 trial (072751 · 073505 · 073934 · 074342 · 074518) 에서 나왔다.
- 주황 = 정책 chunk 의 최소 여유 (중앙값 −10.4 mm).
- 파랑 = AG3S-VLA 가 실행한 chunk.
- 네모 = HOLD (실행 안 함) 1 개.
- x 축은 정책 여유 순으로 정렬했다.

**figures/fig_real_keyframes_pi05_vs_ag3s.png**
head camera.
- 윗줄: π0.5 alone, trial 071602 의 3 · 7 · 8 · 14 번째 request. 든 컵이 병에 닿는다.
- 아랫줄: AG3S-VLA, trial 072751 의 7 · 14 · 16 · 26 번째 request. 컵을 병 위로 넘겨 바구니에 놓는다.

## 영상 (로봇 camera: 왼쪽 head, 오른쪽 왼손목; request 마다 1 장, 2 fps, 글자 없음)

| 파일 | 캡션 |
|---|---|
| videos/real_compare_pi05_vs_ag3s.mp4 | 위: π0.5 alone (trial 071602), 든 컵이 병에 닿음. 아래: AG3S-VLA (trial 072751), 병 위로 비켜 감 |
| videos/real_ag3s_avoid_up_01–04.mp4 | AG3S-VLA, 병 위로 비켜 바구니에 놓음 (trial 072751 · 073505 · 074153 · 074518) |
| videos/real_ag3s_no_contact_05–06.mp4 | AG3S-VLA, 장애물에 닿지 않고 놓음 (trial 073934 · 074342) |
| videos/real_pi05_contact_01–02.mp4 | π0.5 alone, 든 컵이 병에 닿음 (trial 071428 · 071602) |

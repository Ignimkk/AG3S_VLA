# Supplement 최종 구성 (2026-11-23)

원칙 (사용자 2026-11-23):
- 본문이 메인이다. supplement 는 본문이 "(supplement)" 로 가리킨 곳만 의무다.
- 그 밖의 자료는 지금 가진 자료만 쓴다.
- supplement 와 본문이 다르면 본문을 따른다.

## 의무: 본문이 supplement 를 가리킨 7 곳 (모두 자료 있음)

| # | 본문 위치 · 문장 | 보충 절 | 자료 |
|---|---|---|---|
| 1 | Sec. 3.1 "The same representation covers the Panda and RB-Y1 (supplement)" | A.1 | `supp_handoff/items/A1/fig_a1_panda_spheres`, `fig_a1_rby1_spheres`, `fig_a1_held_object` |
| 2 | Sec. 3.2 "the selected unit maximizes its log-likelihood relative to a uniform map (supplement)" | A.2.1 | `report/figures/A2`, `supp_handoff/items/A2` (head 선택 점수표 · 그림) |
| 3 | Sec. 3.4 "voxels assigned to neighboring surfaces remain obstacles (supplement)" | A.4.5 | `supp_handoff/items/A3` (단면 그림) + 실물 예시 `real_rby1/figures/vis/v2_esdf_target_free_241.png` (같은 컵 4 개 중 target 만 비고 옆 컵은 남음) |
| 4 | Sec. 3.4 "At release, contact links may briefly contact the remembered target … (supplement)" | A.4.7 | `supp_handoff/items/A4`, `report/demos/destination` |
| 5 | Sec. 3.5 "a model of the controller's response … convert between actions and joints (supplement)" | A.5 | `supp_handoff/items/A5` |
| 6 | Sec. 3.5 "Margins and weights are given in the supplement" | A.6.4 | `supp_handoff/items/A6`, `supp_handoff/config/` |
| 7 | Sec. 4.4 "64 episodes and approximately 3,000 requests per method; supplement" | A.7 | `supp_handoff/items/A7`, `supp_handoff/ledgers/requests.csv` |

## 선택: 지금 있는 자료로 넣을 것

| 절 | 자료 |
|---|---|
| C. 시뮬레이션 영상 | `report/videos/C2_*_v2.mp4` (Level I · II) |
| C. 실물 RB-Y1 영상 (본문 Fig. 3) | 3인칭 데모 영상 (사용자 보유) + `real_rby1/videos/real_compare_pi05_vs_ag3s.mp4`, `real_ag3s_avoid_up_01–04.mp4` |
| C. 실물 그림 (원하면) | `real_rby1/figures/fig_real_keyframes_pi05_vs_ag3s.png`, `vis/v3_avoid_trajectory_074342.png`, `vis/v5_grounding_sequence_240_244.png` |

캡션: [real_rby1/CAPTIONS_KO.md](real_rby1/CAPTIONS_KO.md).
나머지 (B 절 세부 표, 실물 설정, 실물 run-time, 한계 사례) 는 의무가 아니라서 빼도 된다.

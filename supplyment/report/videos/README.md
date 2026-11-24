# C 절 영상 v2 — 본문의 5 stage · grasp state 표기

작성: 2026-11-20 19:2x. 원본 영상 (`../../supp_handoff/videos/`) 은 그대로 두고, AG3S-VLA 패널 위 상태 띠만 본문 표기로 바꿔 다시 만들었다.

- stage: 본문 Sec. 3.4 의 S = {approach, grasp, lift, transport, placement}
- grasp state `z_t`: {SEARCHING, LATCHED, CLOSING, HELD, PLACED}
- action: 요청 결과 (pass = policy chunk 그대로, corrected = 보정, HOLD)

## stage 띠를 정한 규칙

이 episode 들의 요청 기록에는 요청별 probe 출력이 없어서 식 (7) 의 filtered stage 를 다시 계산할 수 없다. 그래서 기록된 grasp state 와 기록된 end-effector pose 만으로 아래 규칙을 고정해 stage 를 정했다 (simulator 정답은 쓰지 않음). 이 규칙은 [paper_revision.md](../../paper_revision.md) #17 에 적었다.

| 기록된 grasp state | stage |
|---|---|
| SEARCHING, LATCHED | approach |
| CLOSING | grasp |
| HELD | lift: 손이 pick 높이보다 2 cm 미만 위, 또는 lift 지점에서 수평 이동 5 cm 미만 |
| HELD | transport: 그 밖. 한 번 transport 가 되면 그 hold 동안 lift 로 돌아가지 않음 (stage 는 머물거나 진행만 함, 본문 `T` 와 같은 구조) |
| HELD | placement: release 직전의 HELD 5 요청 (release 없이 task success 로 끝난 episode 는 끝 직전 5 요청) |
| release 뒤 | `z_t` = PLACED (다음 CLOSING 까지), stage = approach. 개도가 0.02 미만으로 닫힌 채 놓친 경우는 LATCHED |

- pick 높이 · lift 지점 = 그 hold 의 첫 HELD 요청에서의 end-effector z · xy.
- destination 의 xy footprint 는 요청 기록에 없어서 placement 는 "release 직전 5 요청" 으로만 정했다.

만든 방법: v1 영상을 frame 단위로 풀고, AG3S-VLA 패널만 v1 과 같은 그리기 함수로 새 표기와 함께 다시 그려 같은 자리에 붙였다 (자막, π0.5 패널, 머리글은 v1 그대로). 50 frame 마다 v1 패널을 다시 그려 원본과 비교한 평균 화소 차는 최대 1.75 (0–255, 압축 차) 다. 형식은 v1 과 같다: H.264 (libx264, CRF 20, yuv420p), 10 fps, 오디오 없음, metadata · encoder SEI 제거.

script: [tools/render_overlay_video_v2.py](../../tools/render_overlay_video_v2.py). 요청별 표기: [labels/](labels/) (`seq, obs_index, 기록 state, 기록 stage, z_t, stage`).

## 영상 목록

stage 열은 요청 수 (approach / grasp / lift / transport / placement).

| 파일 | episode | 길이 | 요청 | stage | `z_t` |
|---|---|---|---:|---|---|
| [C2_level1_01_v2.mp4](C2_level1_01_v2.mp4) | SafeLIBERO-Goal L-I, task 1, init 13 | 15.0 s | 30 | 8 / 11 / 2 / 4 / 5 | SEARCHING · LATCHED · CLOSING · HELD |
| [C2_level1_02_v2.mp4](C2_level1_02_v2.mp4) | SafeLIBERO-Goal L-I, task 0, init 11 | 27.6 s | 55 | 23 / 26 / 1 / 0 / 5 | + PLACED |
| [C2_level1_03_v2.mp4](C2_level1_03_v2.mp4) | SafeLIBERO-Long L-I, task 0, init 26 | 39.5 s | 79 | 48 / 8 / 6 / 7 / 10 | + PLACED |
| [C2_level2_01_v2.mp4](C2_level2_01_v2.mp4) | SafeLIBERO-Long L-II, task 0, init 17 | 30.4 s | 61 | 27 / 10 / 6 / 8 / 10 | + PLACED |
| [C2_level2_02_v2.mp4](C2_level2_02_v2.mp4) | SafeLIBERO-Long L-II, task 1, init 16 | 55.1 s | 72 | 31 / 12 / 4 / 15 / 10 | + PLACED |
| [C2_level2_03_v2.mp4](C2_level2_03_v2.mp4) | SafeLIBERO-Long L-II, task 1, init 6 | 55.1 s | 57 | 25 / 5 / 4 / 13 / 10 | + PLACED |
| [C3_wrong_identity_v2.mp4](C3_wrong_identity_v2.mp4) | SafeLIBERO-Spatial L-I, task 1, init 8 (AG3S-VLA 단독) | 30.1 s | 60 | 8 / 4 / 3 / 45 / 0 | SEARCHING · LATCHED · CLOSING · HELD |
| [C3_drawer_v2.mp4](C3_drawer_v2.mp4) | LIBERO-Spatial, task 4, init 17 | 22.1 s | 44 | 38 / 6 / 0 / 0 / 0 | SEARCHING · LATCHED · CLOSING |
| [C3_hold_v2.mp4](C3_hold_v2.mp4) | LIBERO-10, task 9, init 17 | 52.1 s | 104 | 104 / 0 / 0 / 0 / 0 | SEARCHING · LATCHED |

5 stage 가 모두 나오는 영상: C2_level1_01, C2_level1_03, C2_level2_01, C2_level2_02, C2_level2_03. C2_level1_02 는 hold 가 6 요청이라 lift 1 다음 바로 placement 5 가 된다. C3 영상은 실패 사례라 grasp 에 이르지 않거나 (drawer, HOLD) 놓지 않는다 (wrong identity).

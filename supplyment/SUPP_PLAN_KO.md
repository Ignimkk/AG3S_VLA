# Supplementary 수집 계획표

요청서: [SUPP_DATA_REQUEST_20261117_KO.md](SUPP_DATA_REQUEST_20261117_KO.md) · 회신 표: [supp_handoff/STATUS.md](supp_handoff/STATUS.md) · 기한: 첫 회신 11-18, 신규 실행 11-21

상태: ☐ 대기 · ◐ 진행 · ☑ 완료 · ⏸ 사용자 대기 — 방식: 기존 기록 / 신규 실행 / 직접 수집 / 없음 — 수행 일시는 `date` 로 확인한 값

## 준비

| 상태 | ID | 이름 | 방식 | 예상 소요 | 수행 일시 | 수집 자료 | 수행 문서 | 남은 문제 · 질문 |
|---|---|---|---|---|---|---|---|---|
| ☑ | P0 | 폴더 · 계획표 · memory | — | 0.5 h | 2026-11-17 17:58 | [supplyment/](.) | — | — |
| ☑ | P1 | 첫 회신 표 (요청서 §6) | 기존 기록 | 0.5 h | 2026-11-17 18:00 | [STATUS.md](supp_handoff/STATUS.md) | — | 논문 쪽에 보내는 것은 사용자 몫 |
| ◐ | P2 | 전달물 검사 (익명성 · 용량 · 링크) | — | 수시 | 2026-11-17 18:45 첫 통과 | [tools/check_handoff.py](tools/check_handoff.py) | [work/P2_check.md](work/P2_check.md) | 전달 직전에 다시 돌림 |

## 우선순위 1 — A: 본문이 supplement 라고 가리킨 일곱 곳

| 상태 | ID | 이름 | 방식 | 예상 소요 | 수행 일시 | 수집 자료 | 수행 문서 | 남은 문제 · 질문 |
|---|---|---|---|---|---|---|---|---|
| ☑ | A6 · L6 | 고정 파라미터 · 설정 dump | 기존 기록 | 3 h | 2026-11-17 18:00–18:26 | [items/A6/](supp_handoff/items/A6/notes.md) · [config/](supp_handoff/config/) | [work/A6.md](work/A6.md) | 부록의 optimizer 표가 Panda 평가 판과 여러 곳 다름. surface graph · probe · HMM 은 평가 경로에서 실행 안 됨. RB-Y1 실물 dump 추가 (11-18 20:1x, B4 행); RB-Y1 시뮬레이션은 평가 run 이 없어 dump 없음 |
| ☑ | A7 · L2 | run-time 측정 · `requests.csv` | 기존 기록 | 2 h | 2026-11-17 18:01–18:05 | [items/A7/](supp_handoff/items/A7/notes.md) · [ledgers/requests.csv](supp_handoff/ledgers/requests.csv) | [work/A7.md](work/A7.md) | 측정 규모가 본문과 다름 (32 ep, 방법당 1,366–1,541 요청). π0.5 alone 측정 없음 |
| ☑ | A5 | Panda action ↔ joint 변환 | 기존 기록 | 1 h | 2026-11-17 18:05–18:06 | [items/A5/](supp_handoff/items/A5/notes.md) | [work/A5.md](work/A5.md) | 보정 chunk 의 99 % 는 변환 C 가 아니라 action-space QP 로 나감. G1 은 평가 판에서 꺼짐 |
| ☑ | A3 | target-removed map 의 ownership 규칙 | 기존 기록 | 1.5 h | 2026-11-17 18:03–18:24 | [items/A3/](supp_handoff/items/A3/notes.md) · [단면 그림](supp_handoff/items/A3/fig_a3_slice_on_cabinet.png) | [work/A3.md](work/A3.md) | 최근접 배정 외에 15 mm · 5 mm 규칙이 있음. Fig. 4 ramekin 장면에서는 이웃도 함께 풀림 |
| ☑ | A1 | 충돌 구 모델 (Panda, RB-Y1) | 기존 기록 | 2 h | 2026-11-17 18:03–18:20 | [items/A1/](supp_handoff/items/A1/notes.md) · [그림 3장](supp_handoff/items/A1/fig_a1_panda_spheres.png) | [work/A1.md](work/A1.md) | RB-Y1 에는 arm link 구가 없음. 잡힌 물체 구 방식이 로봇마다 다름 |
| ☑ | A4 | 접촉 허용 규칙 전체 | 기존 기록 | 3 h | 2026-11-17 18:03–18:18 | [items/A4/](supp_handoff/items/A4/notes.md) | [work/A4.md](work/A4.md) | 식 (8) 의 stage 조건은 평가 판에서 계산되지 않음. 통과 판정이 100 mm 위반까지 허용. release timer 없음 |
| ☑ | A2 | attention head 선택 | 기존 기록 | 2 h | 2026-11-17 18:06–18:12 | [items/A2/](supp_handoff/items/A2/notes.md) · [그림](supp_handoff/items/A2/fig_head_vs_mean.png) · [점수표](supp_handoff/items/A2/unit_scores.csv) | [work/A2.md](work/A2.md) | **평가 판은 기준 식이 고른 L12H3 이 아니라 이어받은 L8H2 를 씀.** LIBERO-Safety · 실물 checkpoint 는 선택 기록 없음 |

## 우선순위 2 — C: 영상

| 상태 | ID | 이름 | 방식 | 예상 소요 | 수행 일시 | 수집 자료 | 수행 문서 | 남은 문제 · 질문 |
|---|---|---|---|---|---|---|---|---|
| ☑ | C2 | 시뮬레이션 영상 (Level I · II 각 3, overlay, π0.5 alone 과 나란히) | 기존 기록 | 4 h | 2026-11-17 18:08–18:19 | [videos/](supp_handoff/videos/) (`C2_*.mp4` 6개, 8.1 MB) · [items/C2/](supp_handoff/items/C2/notes.md) | [work/C2.md](work/C2.md) | 원본 256×256. 운반 중에도 stage 가 "grasp" 로 표시됨 (기록값) |
| ☑ | C3 | 실패 사례 영상 3개 | 기존 기록 | 2 h | 2026-11-17 18:20–18:31 | [videos/](supp_handoff/videos/) (`C3_*.mp4` 3개, 3.6 MB) · [items/C3/](supp_handoff/items/C3/notes.md) | [work/C3.md](work/C3.md) | 잘못된 identity · drawer · HOLD. "좁은 접근 HOLD" 와 depth 누락 사례는 기록에 없음 |
| ◐ | C1 | 실물 RB-Y1 영상 (task 2 × setting 2) | 직접 수집 | 촬영 + 2 h | 2026-11-21 촬영 · 2026-11-23 07:01 로봇 카메라 자료 정리 | [real_rby1/](real_rby1/README_KO.md) (로봇 카메라 영상 9 · 그림 16: grounding · target-free ESDF · 회피 궤적 · 3D) | [work/C1.md](work/C1.md) | cup · carry path 칸만 있음 (block · beside target 없음). 3인칭 영상은 사용자 보유 → trial_sheet 의 raw_video · trim · deliver 를 채워 ingest |

## 우선순위 3 — B: 강력 권장

| 상태 | ID | 이름 | 방식 | 예상 소요 | 수행 일시 | 수집 자료 | 수행 문서 | 남은 문제 · 질문 |
|---|---|---|---|---|---|---|---|---|
| ☑ | B5 | ablation 행 "freed for all" (`-m3`) | 신규 실행 | GPU 약 3.5 h | 2026-11-17 17:58–21:30 (반영 23:52) | [items/B5/](supp_handoff/items/B5/notes.md) · [Tab. 3 표](supp_handoff/items/B5/tab3_rows_by_level.csv) | [work/B5.md](work/B5.md) | 1/10 규모. L-I 0.600 · 0.550 · 0.775, L-II 0.600 · 0.350 · 0.575 (TSR · SSR · CAR) |
| ☑ | B1 | SafeLIBERO 세부 결과 | 기존 기록 | L1 로 대신 | 2026-11-17 18:23 (B5 끝나면 다시 생성) | [items/B1/](supp_handoff/items/B1/notes.md) · [suite 별](supp_handoff/items/B1/safelibero_by_suite.csv) · [task 별](supp_handoff/items/B1/safelibero_by_task.csv) | [work/B1.md](work/B1.md) | seed 1개라 seed 표준편차 없음. 짝 비교 AG3S 만 성공 53 vs π0.5 만 7 |
| ☑ | B2 | 장애물 없는 LIBERO (task 별, drawer task) | 기존 기록 | 1.5 h | 2026-11-17 18:12–18:14 | [items/B2/](supp_handoff/items/B2/notes.md) · [task 별 CSV](supp_handoff/items/B2/libero_task_success.csv) | [work/B2.md](work/B2.md) | drawer 15 % 는 본문과 같음. 나머지 36 task 는 77.2 % (본문 92.4 %) |
| ☑ | B3 | LIBERO-Safety 셀별 횟수 | 기존 기록 | 1 h | 2026-11-17 18:17–18:19 | [items/B3/](supp_handoff/items/B3/notes.md) · [셀별 CSV](supp_handoff/items/B3/libero_safety_cells.csv) | [work/B3.md](work/B3.md) | 셀당 5 ep · seed 1. Tab. 2 범위에서 π0.5 27/45, AG3S 20/45 (본문과 순서 반대). Affordance 를 뺀 근거 기록 없음 |
| ◐ | B4 | 실물 로봇 설정 · 원장 | 기존 기록 + 직접 수집 | C1 뒤 1.5 h | 2026-11-18 20:0x–20:1x 설정 부분 (sub-agent, CPU) | [items/B4/](supp_handoff/items/B4/notes.md) · [config/rby1_real_ag3s.json](supp_handoff/config/rby1_real_ag3s.json) · [config/rby1_real_pi05.json](supp_handoff/config/rby1_real_pi05.json) | [work/B4.md](work/B4.md) | 2026-11-23 07:01: 최종 실물 설정 · trial 원장 · 요청 단위 기록 추가 ([real_rby1/config](real_rby1/config/) · [real_rby1/data](real_rby1/data/)). 원고와 다른 곳 9개 (notes §0 M1–M9; 예: Fig. 3 곡선은 AG3S 서버가 아닌 데모 규칙, 실물 depth 여유가 Panda 와 같은 10 mm, 실물은 pass-through 꺼짐). cup 용 AG3S launcher 없음 |
| ☑ | B6 | grounding 평가 정의 · 설정 | 기존 기록 | 1.5 h | 2026-11-17 18:18–18:20 | [items/B6/](supp_handoff/items/B6/notes.md) | [work/B6_L3.md](work/B6_L3.md) | 기록은 5,907 frame, AG3S IoU 0.352 (본문 59,070 · 0.625) |
| ☑ | B7 | stage 추정 (label 규칙, probe 학습) | 기존 기록 | 1.5 h | 2026-11-17 18:20–18:22 | [items/B7/](supp_handoff/items/B7/notes.md) | [work/B7_L4.md](work/B7_L4.md) | 평가 판은 probe · filter 를 쓰지 않음. 본문 값은 3단계 정확도, dev init 0–4 의 offline 재생 |
| ☑ | B8 | baseline 구현 | 기존 기록 | 1.5 h | 2026-11-17 18:23–18:33 | [items/B8/](supp_handoff/items/B8/notes.md) | [work/B8_B12.md](work/B8_B12.md) | Tab. 1 baseline 행의 run 이 개발 공간에 없음. 같은 평가 harness 근거는 확보 |
| ☑ | B9 | 평가 프로토콜 | 기존 기록 | 1 h | 2026-11-17 18:15–18:16 | [items/B9/](supp_handoff/items/B9/notes.md) | [work/B9.md](work/B9.md) | 본문 "init 50개" 와 개발 공간의 dev 0–4 / test 5–49 분할이 맞는지 논문 쪽 확인 필요 |
| ☑ | B10 | 실패 분석 | 기존 기록 | 1 h | 2026-11-17 18:14–18:16 | [items/B10/](supp_handoff/items/B10/notes.md) · [ag3s_failures.csv](supp_handoff/items/B10/ag3s_failures.csv) | [work/B10.md](work/B10.md) | 기존 분류를 AG3S 실패 129 ep 전체로 넓힘. 최대 원인은 wrong target 50 |
| ☑ | B11 | 정성 결과 (Fig. 4 출처, 예시 10, 한계 사례) | 기존 기록 | 3 h | 2026-11-17 18:24–18:44 | [items/B11/](supp_handoff/items/B11/notes.md) · [예시](supp_handoff/items/B11/examples_grid.png) | [work/B11.md](work/B11.md) | Fig. 4 external mask 는 그 frame 하나만 offline 계산. 무작위 예시에서 AG3S 가 낮게 나옴. depth 누락 · 좁은 접근 HOLD 사례 없음 |
| ☑ | B11-s | 선별 예시 (AG3S 강점: precision · 이웃 구분 · 가림) | 기존 기록 | 1 h | 2026-11-17 23:52–23:58 | [선별 그림](supp_handoff/items/B11/examples_selected_grid.png) · [목록](supp_handoff/items/B11/examples_selected.csv) | [work/B11.md](work/B11.md) | AG3S ID 10/10 · external 3/10. 캡션에 "Selected (not random)" 과 규칙 명시, 무작위 그림은 별도 유지 |
| ☑ | B11-h | 좁은 접근 HOLD 사례 신규 실행 (Level I, init 30–34, 60 ep) | 신규 실행 | GPU 약 3 h | 2026-11-17 23:51 – 11-18 01:47 실행 (55 ep), 14:45 판정 | 결과 **없음** (HOLD 33 요청 모두 wrist camera 빈 경우, 손 ↔ target ≥ 365 mm) — 새 자료 없음 | [work/B11_hold_run.md](work/B11_hold_run.md) | NFS 장애로 Long task 3 (5 ep) 못 함. 11-18 19:43 `umount -f` + kill 로 GPU lock · 메모리 해제 (pod 재시작 불필요) |
| ☑ | B12 | 요청 하나의 처리 순서 | 기존 기록 | 1.5 h | 2026-11-17 18:23–18:33 | [items/B12/](supp_handoff/items/B12/notes.md) | [work/B8_B12.md](work/B8_B12.md) | 보정 대부분이 action-space QP 경로 (A6 과 같은 결론) |

## 원장

| 상태 | ID | 이름 | 방식 | 예상 소요 | 수행 일시 | 수집 자료 | 수행 문서 | 남은 문제 · 질문 |
|---|---|---|---|---|---|---|---|---|
| ☑ | L1 | `episodes.csv` | 기존 기록 | 2 h | 2026-11-17 18:10 (B5 반영 23:52) | [ledgers/episodes.csv](supp_handoff/ledgers/episodes.csv) · [열 설명](supp_handoff/ledgers/README.md) | [work/L1.md](work/L1.md) | 1,640 행, 기존 집계와 일치. AEGIS · Multi-link CBF\* · KNOWS\* 의 평가 분할 기록 없음 |
| ☑ | L3 | `grounding_frames.csv` | 기존 기록 | 1 h | 2026-11-17 18:18–18:20 | [ledgers/grounding_frames.csv](supp_handoff/ledgers/grounding_frames.csv) | [work/B6_L3.md](work/B6_L3.md) | 26,769 행 (3 방법 × 8,923), 기존 표와 일치 |
| ☑ | L4 | `stage_frames.csv` → 혼동 행렬로 대체 | 기존 기록 | 1.5 h | 2026-11-17 18:21–18:22 | [items/B7/stage_confusion.csv](supp_handoff/items/B7/stage_confusion.csv) | [work/B7_L4.md](work/B7_L4.md) | 정답 stage 를 만들 시뮬레이터 상태 파일이 이 서버에 없어 frame 단위 원장은 못 만듦 |
| ☑ | L5 | `real_trials.csv` | 없음 | — | 2026-11-23 | — (사용자 결정 11-23: 성공 · 실패 기록은 supplement 에 넣지 않음, 내부 기록만 [real_rby1/internal/](real_rby1/internal/)) | [work/C1.md](work/C1.md) | — |

L2 는 A7, L6 은 A6 행에 있습니다.

## D: 시간이 남을 때만 (회신에는 예상 소요만)

| 상태 | ID | 이름 | 방식 | 예상 소요 | 수행 일시 | 수집 자료 | 수행 문서 | 남은 문제 · 질문 |
|---|---|---|---|---|---|---|---|---|
| ☐ | D1 | link 조건만 · stage 조건만 ablation | 신규 실행 | 예상 소요만 | — | — | — | 실행 여부는 사용자가 정함 |
| ☐ | D2 | external mask + object memory 의 offline grounding | 신규 실행 | 예상 소요만 | — | — | — | 〃 |
| ☐ | D3 | 고정값 민감도 (개발 기록) | 기존 기록 | 예상 소요만 | — | — | — | 〃 |
| ☐ | D4 | LIBERO-Safety 의 다른 safety layer | 신규 실행 | 예상 소요만 | — | — | — | 〃 |
| ☐ | D5 | 익명화한 code | — | 예상 소요만 | — | — | — | 〃 |

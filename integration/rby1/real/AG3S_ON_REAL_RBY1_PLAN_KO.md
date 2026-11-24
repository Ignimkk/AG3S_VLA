# 실물 RB-Y1 에 AG3S 적용 — 차이 분석과 단계 계획 (S1 · S2)

> 작성: sdm-rby1real, 2026-11-14 14:3x KST. 계획표 `outputs/2026-11-14_전체계획표/README.md` §4.4 의 S1 · S2 를 구체화한다.
> 표기: [M] 측정 · [C] 코드에서 확인 (file:line, 경로는 `/mnt/dev/AG3S_VLA` 기준) · [E] 추정 · [U] 사용자 결정 필요.
> GPU 를 쓰는 단계는 SL-AUD 세션에 먼저 요청한다 (11-14 부터 GPU queue · 세션 관리는 그쪽 몫, queue 는 11-15 오후까지 독점).

## 0. 요약

| | S1: Panda 동결 판 → RB-Y1 실물 | S2: RB-Y1 MuJoCo 최종 구성 (Panda 로 넘어온 형태) → 실물 |
|---|---|---|
| 출발점 | `FROZEN_20261112` (`pkgFrs`) 와 Tab. 1 후보 `-gh156a`, `-fwd` 짝 [C profile.py:1332, 1346–1358, 1414–1416] | A8 최종 구성 중 Panda 서버가 받는 것 (`PORTED_FINAL_CONFIG_DESTS`) [C adapters/panda/server.py:666–682] |
| 서버 경로 | Panda adapter 전용 (`--robot panda`): EE-delta · OSC 변환, Franka 구, action QP | RB-Y1 서버 (`--robot rby1`, 기본): 16-D 관절, joint SQP — 원래 이 구성을 만든 경로 |
| 가장 큰 일 | RB-Y1 adapter 가 없다 (`AG3S/adapters/rby1/` 는 `.gitkeep` 뿐). 동결 판 flag 중 RB-Y1 서버가 **거절**하는 것과 **조용히 무효**인 것이 있다 | 구성은 RB-Y1 서버에 이미 있다. 이식되지 않은 flag 를 빼고, 옛 checkpoint 에 묶인 부분 (attention cell, HSR6 probe) 을 새 checkpoint 에 맞춘다 |
| 두 경우 공통 | 실물 관측 (depth · K · `T_base_cam` · 20 관절 · 촬영 시각) 을 client 가 보내야 한다. 실물 calibration, 시간 예산, attention head 재선정, 안전 |

**권장 순서:** 공통 단계 (§3 P1–P4) → S2 (§4, 서버가 이미 있어 빠르다) → S1 (§5, adapter 작업).
S2 로 실물 경로 전체를 먼저 통과시키고, S1 에서 바뀌는 것은 "정책 action 을 고치는 방식" 쪽에 모인다.

---

## 1. 지금 서버 · client 구조 [C]

- **서버는 시뮬레이터에 묶여 있지 않다.** "XML 은 로봇 모델을 만드는 데만 쓴다. 서버는 시뮬레이션을 돌리지 않고 로컬이 보낸 관측만 본다" (serve_safe.py:1486–1488).
  → 실물 client 가 같은 관측을 보내면 같은 서버가 그대로 돈다.
- **관측 키** (wire.py:13–31):

  | 키 | 내용 |
  |---|---|
  | `ag3s/cameras` | 카메라 이름 목록 (순서 기준) |
  | `ag3s/depth/<cam>` | (H, W) uint16 mm |
  | `ag3s/K/<cam>` | 3×3 intrinsics |
  | `ag3s/T_base_cam/<cam>` | 4×4 extrinsics, **촬영 시점**. 서버는 FK 로 다시 풀지 않고 이 값을 쓴다 (wire.py:624–626) |
  | `ag3s/robot_state/<cam>` | 촬영 시점 관절 (카메라마다) |
  | `ag3s/stamp/<cam>`, `ag3s/stamp_mode` | 촬영 시각, `sim_frozen` / `render_end` |
  | `ag3s/phase`, `ag3s/active_manipulators` | 조작 단계 · 접촉 허용 손 (주입. AG3S 는 추론하지 않음) |
  | `ag3s/seq`, `ag3s/exec_feedback`, `ag3s/reset` | 요청 번호, 직전 chunk 실행 사실, 상태 초기화 |

- **RB-Y1 카메라 · 장착** (mujoco_source.py:55–60, 121–122, 229–258):
  - 이름: `zed_left` (`link_head_2`), `wrist_cam_l` (`link_left_arm_6`), `wrist_cam_r` (`link_right_arm_6`).
  - MuJoCo 에서는 depth 를 렌더러에서, K 를 fovy 90° pinhole 로, `T_base_cam` 을 `cam_xmat` 에서 만든다.
  - 장착 pose 는 MJCF `sensors/zed_body.xml`, `sensors/wrist_cam_body*.xml` 의 CAD 값.
- **로봇 상태:** 20 관절 (torso 6 · 오른팔 7 · 왼팔 7). head 는 빠지고, 서버 self-filter 모델에서 MuJoCo 값으로 고정된다 (grounding_report.py:95–100, urdf_sphere_chain.py:505–515).
- **충돌 모델:** URDF capsule + MJCF mesh 에 맞춘 capsule (`UrdfSphereChain`), base `link_torso_5`. RB-Y1 용 cuRobo yml 은 없다 (메모리 안에서 만든다).
- **계획 관절:** 양팔 14, torso 고정, gripper passthrough (types.py:194–201).
- **응답:** TrajOpt 로 고친 `actions`, 원본 `actions_reference`, 판정 (`safe`, `verdict_reasons`) → client 가 실행 / HOLD 결정 (wire.py:113–127).

---

## 2. 실물과 시뮬레이션의 차이 (두 경우 공통)

| # | 항목 | MuJoCo (지금) | 실물 (오늘 확인한 것) | 해야 할 일 |
|---|---|---|---|---|
| G1 | head depth | `zed_left` 렌더 depth | ZED 를 OpenCV UVC 로 왼쪽 눈 RGB 만 씀 → **depth 없음** [M UPC] | [U] 아래 선택지 중 하나 |
| G2 | wrist depth | 렌더 depth | D435i 는 depth 를 낼 수 있으나 수집 때 `use_depth=False` [M UPC] | `use_depth=True`, color 에 align, uint16 mm |
| G3 | K | fovy 90° pinhole | ZED: 2560×720 → 왼쪽 1280×720 → 4:3 중앙 crop → 640×480 축소 [M UPC]. D435i: 공장 intrinsics | ZED K 를 crop · scale 에 맞게 변환, D435i 는 SDK 값 |
| G4 | `T_base_cam` | 모델 FK × CAD 장착 pose | 손목 bracket · gripper 가 custom (ADOPTED_KO.md:119) | 손목: hand-eye calibration. head: FK (head 관절 포함) × 장착 pose, 필요하면 calibration |
| G5 | head · torso 자세 | 모델 기본값 | 준비 자세: head pitch −40°, torso `[0, 45, −90, 55, 0, 0]°` (`collect/env.sh`) [M UPC] | `robot_state` 에 torso 실측을 넣고, 서버 self-filter 의 head 고정값을 실물 값으로 (아니면 head 를 상태에 포함) |
| G6 | 촬영 시각 | 세 카메라 같은 순간 (`sim_frozen`) | 카메라마다 비동기 | `stamp_mode=render_end`, 카메라별 `robot_state` · `T_base_cam` 을 그 순간 값으로 |
| G7 | 시간 | 요청 중 시뮬레이션 정지 (pi05_infer.py:2075–2116) | 로봇은 멈추지 않는다. tunnel 왕복 ~230 ms [M] | 동기 실행 (요청 중 hold) 유지, 예산 §2.1 |
| G8 | attention cell | RB-Y1 `noun_target:L10H7` (옛 16D ckpt 에서 GT 로 고름), Panda `action:last:L8H2` | 새 checkpoint (red_block 19999) | R4 기준 (라벨 없음) 으로 새로 고른다 |
| G9 | HSR6 probe | 옛 RB-Y1 정책으로 학습 (hsr6.py:3, 98) | 새 정책 | 끄거나 다시 학습 (A9/P0m 에서 이미 끔) |
| G10 | 장애물 · 장면 | 시뮬 물체 | 실물 | 부드러운 장애물부터, E-stop |

**G1 선택지 [U]:**
1. 손목 D435i depth 2 대만 쓴다 — 가장 빠르다. head 시야 (장면 전체) 의 기하가 빠져, 손목이 보지 않는 장애물은 ESDF 에 없다.
2. ZED SDK 를 UPC (Jetson, CUDA 있음) 에 설치해 stereo depth 를 낸다 — 정책 입력 (왼쪽 눈 crop) 과 같은 영상에서 depth 를 얻는다. 설치 · 정합 작업이 든다.
3. head 에 depth 카메라를 더 단다 — 하드웨어 변경.

### 2.1 시간 예산 [E, 실물 측정 필요]

| 구간 | 값 | 근거 |
|---|---|---|
| tunnel 왕복 (RGB 224 만) | ~230 ms | [M] 오늘 ws_check |
| depth 3장 추가 전송 | 480×640 uint16 × 3 = 1.8 MB | [D] tunnel 대역폭에 따라 수백 ms 더해질 수 있다 → 압축 · 축소 필요할 수 있음 |
| 정책 + attention | p50 201 ms, p95 582 ms | [M] Panda `pe123458` timing_summary (SDM, 시뮬). FWDATT 면 attention +4 ms |
| AG3S core | p50 131 ms, p95 338 ms | 같은 출처 |
| TrajOpt | p50 25 ms, p95 1,346 ms | 같은 출처 |
| 실행 창 | 10 step = 667 ms (지금 실물 client) | |

→ 한 번 요청에 수백 ms–1 s 이상. 동기 실행 (요청 중 hold) 이 필요하고, 실행 창을 늘릴지 (exec-steps) 실측 뒤 정한다. A8 기록에도 "요청 왕복 732 ms > 실행 창 533 ms" 가 남아 있다 (ADOPTED_KO.md:185).

---

## 3. 공통 단계 (S1 · S2 앞)

| 단계 | 할 일 | GPU | 산출물 · 판정 |
|---|---|---|---|
| **P1** 실물 관측 수집기 | UPC client 에 `--ag3s-obs` 모드: D435i depth (align), (G1 결정에 따라) ZED depth, K, `T_base_cam` (rby1_sdk dynamics FK × 장착 pose), 20 관절 + head, 카메라별 stamp. 로봇은 준비 자세 → 시작 자세에서 **정지**, 장면 (블록 · 바구니 · 장애물) 만 바꿔 정지 관측 N 장 기록 | 없음 | `ag3s_obs_*.npz` |
| **P2** 정합 확인 | SDM CPU 에서 세 카메라 depth 를 base frame point cloud 로 올려 겹쳐 보고, 로봇 모델 (URDF capsule) 을 같은 그림에 그린다 | 없음 | 그림. 판정: 같은 물체가 카메라끼리 수 mm–1 cm 안에서 겹치고, 로봇 점이 모델 위에 놓임 |
| **P3** calibration | P2 가 어긋나면 손목 hand-eye (checkerboard / AprilTag), head 장착 보정 | 없음 | 보정 행렬, P2 다시 |
| **P4** offline 서버 재생 | P1 관측을 `serve_safe --robot rby1` 에 넣어 attention · 분리 · ESDF · TrajOpt 결과를 그림으로 (로봇 안 움직임) | **있음** (SL-AUD 에 요청) | attention 3D · target/obstacle · ESDF 단면 그림 |
| **P5** attention head 재선정 | red_block 19999 의 실물 rollout (오늘 `obs_images_224`, 다음 시험의 `frames_full`) 로 R4 (라벨 없는 log score) 선택 | **있음** (offline 추출) | cell 1 개 + 근거 표 |

---

## 4. S2: RB-Y1 MuJoCo 최종 구성 (Panda 로 넘어온 형태) 을 실물로

1. **flag 집합 정하기 [U]:** 기준을 둘 중 하나로 정한다.
   - A8 (ADOPTED_KO.md:243–257, A6.impl §3) ∩ `PORTED_FINAL_CONFIG_DESTS`
   - 그 뒤 바뀐 P0m (`AG3S/ag3s/docs/handoff/P0_FINAL_CONFIG_FOR_BENCHMARK_20261103_KO.md`: HSR6 · G1 끔, A4 · multi-seed 뺌, `--target-extent attention-surface`, `--subtask-from-latch`)
   - 어느 쪽이든 새 checkpoint 와 맞지 않는 것을 바꾼다: `--attention-source noun_target:L10H7` → P5 결과, HSR6 → 끔.
2. **서버:** `serve_safe --robot rby1 --config pi05_rby1_real_red_block_16d_lora --checkpoint <19999> --model-xml <rby1a 실물 자세에 맞는 xml>` + 위 flag. `--safe-manipulators right`.
3. **client:** P1 수집기에 SafeRemoteClient 규약 (wire.py) 을 얹는다 — `ag3s/*` 키, `exec_feedback`, 판정 gate (safe=False 면 hold), `--stop-after-place`.
4. **실물 시험 순서:** P4 offline → 서버 판정만 보고 정책 원본 실행 (shadow) → AG3S 고친 action 을 `--slow 2` → 정속. 장애물 없음 → 부드러운 장애물 → 블록 옆 장애물.

## 5. S1: Panda 동결 판을 RB-Y1 실물용으로 다시 짜기

동결 판 flag (version flag + serve_safe 앞부분) 를 RB-Y1 서버 기준으로 세 무리로 나눈다 [C serve_safe.py:4232–4271, sqp.py:93–96]:

| 무리 | flag (예) | RB-Y1 서버에서 | 할 일 |
|---|---|---|---|
| 그대로 됨 | ESDF (`--esdf-backend curobo --voxel 0.020 …`), `--target-exclusion ball-owned`, `--roi-carve*`, `--attention-split-*`, `--passthrough-when-clear`, `--scene-obstacle-*`, `--latch-phase` 등 robot 무관 core | 받음 | 값 그대로 |
| **거절** | `--attention-inpass` (FWDATT), `--grasp-opening-rule*`, `--reach-at-capture`, `--placed-no-seed-certify`, `--response-model`, `--held-support-contact`, `--gripper-gap-opening` 등 | `ap.error` | RB-Y1 판을 구현 (예: FWDATT 는 RB-Y1 AttentionPolicy 에 in-pass 경로, grasp latch 규칙은 RB-Y1 gripper 1 관절로) |
| **조용히 무효** | `--ee-action-qp*` (action 공간 QP) | adapter 가 `ee_action_map` 을 안 넣어 joint SQP 로 돈다 | RB-Y1 정책 action 은 절대 관절 → joint SQP 가 맞는 공간. "action 공간 QP" 의 의도 (정책 action 에서 최소로 벗어나기) 를 관절 공간 행으로 옮긴다 |
| Panda 고유 | EE-delta → IK 변환, conversion C, OSC 응답 모델, Franka 구 · `panda_palm_shell.json`, ESDF 바닥 −0.10 m, H10 · 20 Hz | 해당 없음 | RB-Y1 값으로 (palm shell 은 이미 RB-Y1 판 있음, H · Hz 는 15 Hz · 실행 창에 맞춤) |

- 코드 위치: `AG3S/adapters/rby1/` (지금 비어 있음) 에 Panda adapter 와 같은 꼴 (`server.py` · `profile.py` 대응) 로 둔다.
- 기준 판 [U]: `FROZEN_20261112` 인가, SL-AUD 채택 gate 뒤의 Tab. 1 최종 판 (`-gh156a` + 채택 segment, `-fwd`) 인가. 채택 gate 결과가 나오기 전이면 `-gh156a-fwd` 를 가정하고 시작해 차이만 나중에 더한다.

---

## 6. 사용자 결정 필요 [U]

1. **head depth:** D435i 2 대만 / ZED SDK stereo depth / 카메라 추가.
2. **S2 기준:** A8 ∩ Panda 이식분 / P0m.
3. **S1 기준 판:** `FROZEN_20261112` / Tab. 1 최종 판 (채택 gate 뒤).
4. **실물 장애물 시나리오:** 무엇을 어디에 둘지 (예: 블록과 바구니 사이, 블록 옆 10 cm).

## 7. 바로 할 수 있는 것 (GPU 없음)

- P1: UPC client 에 정지 관측 수집 모드 (`--ag3s-obs`) 와 FK · K · stamp 계산을 만든다 — head depth 결정 (1) 전에도 손목 depth 로 시작할 수 있다.
- P2: SDM CPU 정합 그림 도구 (base frame point cloud + URDF capsule overlay).
- S1 flag 분류표를 `AG3S_VERSIONS` 에서 자동으로 뽑아 (CPU import) 세 무리로 확정.

## 8. 갱신 (2026-11-14 18:5x)

- **S1 기준 판 확정:** SL-AUD 채택 gate 를 통과한 후보가 없어 논문 최종 판은 `-gh156a` (동결 판 + `--graspable-hand-sized-mm 156 --graspable-hand-sized-attention-top`), Tab. 1 은 그 `-fwd` 짝 (SL-AUD 세션 알림 18:4x). S1 은 이것을 RB-Y1 실물로 옮긴다.
- **GPU 일정:** 논문 Tab. 1 (tab1q) 이 18:42 부터 독점, AG3S arm ~11-15 05:00, GT oracle arm ~11-15 13:00. P4 · P5 (GPU) 는 그 뒤, 급하면 arm 사이 경계 (SL-AUD 세션에 요청).
- **calibration (P3) 결과:** `integration/rby1/real/calib/results/calib_board1_1114_v2.json` — 공동 최적화 재투영 오른 4.7 · 왼 5.2 · head 0.19 px. head depth 는 ZED raw stereo (SGBM, 척도 30.22/30 mm) 로 만들 수 있다.
- **손 모양:** 실물 그리퍼 · bracket 이 MuJoCo 와 다르다 (사용자 확인). 지금 데이터로 만든 근사 (v0) 는 기각. 다음 수집 때 손만 찍기 (요청 사양 C3-4) → v1. 그 전까지 offline 개발은 손목 아래 넉넉한 원기둥 (B 안) 을 쓸지 사용자 결정 대기.
- **URDF (11-14 19:0x):** 로봇에서 export 한 `rby1a_v1.2_from_robot.urdf` 를 `robots/rby1/description/models/rby1a/urdf_from_robot/` 에 두었다.
  저장소 URDF 와 FK 비교 (calibration 50 장): torso · `link_*_arm_6` 은 0.0 mm (어깨 20° 는 같은 운동학의 다른 표기), `link_head_2` 60 mm, `ee_*` 28.7 mm.
  → calibration 은 그대로 유효. **실물 AG3S 서버의 로봇 모델 (self-filter · TCP · 손바닥 · head) 은 로봇 URDF 로 바꿔야 한다** (S1 · S2 공통 작업에 추가).
- **과제 변경 (11-14 19:2x):** 가운데 바구니, 좌우에 같은 컵 3 · 블록 R/G/B, 물체 하나를 바구니에. 컵은 구분 표시 불가.
  - 위험: 같은 컵 두 개가 가까이 있으면 명사 기반 attention (`noun_target`, S2 · P0m) 은 둘을 가르지 못한다 → AG3S 가 다른 컵을 대상으로 잡으면 정책이 집으려는 컵이 장애물이 되어 막힌다.
  - 대응: 문장을 테이블 전체 좌 · 중 · 우로 고유하게, attention 은 action query 쪽 (S1 `-gh156a` 의 방식) 을 우선 검토, 수집 데모 (sidecar depth · 관절 + `target_object`) 로 실물 시험 전에 오인식률을 오프라인으로 잰다.

## 9. 갱신 (2026-11-18 22:4x) — RHT: 실물 손 궤적 유령 지우기

- **증상:** 11-15 실물 AG3S 운반 실패. 원인은 실제 장애물이 아니라 TSDF 에 남은 실물 손 · 잡은 물체의 유령이다.
  - TSDF 에 decay 가 없다.
  - 실물 손은 모델 구와 모양이 다르다.
  - camera 와 joint 사이 시간차가 20–83 ms 다.
  - 그래서 정책 궤적이 시작부터 "충돌" 이 된다.
- **구현:** `serve_safe --real-hand-trail-carve` (RB-Y1 실물 전용, 기본 꺼짐; `RBY1_AG3S_TRAIL_CARVE=1 scripts/rby1/real_ag3s_serve.sh on`).
  - 현재 손 (+10 mm) 은 그대로 free 로 만든다.
  - 최근 12 request 의 손 궤적 (+10 mm) 은, 이번 cloud 에 15 mm 안의 점이 없을 때만 free 로 만든다.
  - fine · coarse TSDF 둘 다에 적용하고, free voxel 의 weight 는 1 로 둔다.
  - 바닥 · destination · target 보호 규칙은 그대로다.
  - test: `tests/ag3s/test_real_hand_trail_carve.py` 9 개 + 기존 hand carve 17 개, 모두 통과.
- **검증 (offline open-loop replay, 84 request):** `outputs/2026-11-18_rby1_real_trail_carve/README.md`.
  - TrajOpt 뒤 위반 > 0: 24 → 1 (최대 37.2 → 1.8 mm).
  - verdict collision: 23 → 1.
  - held 구간 시작 위반 중앙값: 23.7 → 0 mm.
  - ESDF: 99 → 189 ms.
  - arm C 의 17.6 s 정체는 같은 request 로 다시 돌린 run T 에서 재현되지 않았다. NFS 지연 때문일 가능성이 높다.
- **남은 것:** 실물 closed-loop 로 장애물을 돌아 운반하는지 확인 (토요일 촬영 전에 한 번).

## 10. calibration v6 (손목 재보정) 적용 (2026-11-19 18:2x KST)

- **왜:** v4 의 손목 사슬은 팔 자세가 크게 바뀌면 최대 2 cm 어긋났다.
  - 맞출 때 안 쓴 보드에서 흩어짐 4.7–12.5 mm, 손목과 head 의 차 1.7–21.9 mm.
  - 원인은 hand-eye 보다 팔 관절 영점이었다 (오른손 arm_4 · 5 +1.0–1.1°, 왼손 arm_4 −2.0°).
- **촬영 · 계산:** UPC 손목 재보정 촬영 `calib_wrist3_1119` (q1 · q2 · D, 172 장). 결과는 `outputs/2026-11-19_rby1_real_calib_wrist3/README.md`.
  - v6 는 맞출 때 안 쓴 보드에서 흩어짐 1.0–1.8 mm, 두 손 차 2.4 mm, 손목과 head 의 차 2.6–6.7 mm.
  - 미리 정한 기준 중 head-손목 점 거리 (11.48 → 12.79 mm) 는 통과하지 못했다. 이 지표는 head 를 6 cm 옮겨도 0.3–0.8 mm 만 변해 차이를 가르지 못한다.
  - 사용자 판단: "미세한 차이는 clearance 로 극복" → v6 적용.
- **적용:**
  - 관절 영점은 URDF 관절 원점에 넣는다 (`parse_urdf` · env `AG3S_RBY1_JOINT_ZERO_OFFSETS`). bridge 와 서버의 FK 가 같고, 관절 공간 (state · action) 은 측정값 그대로다.
  - 손 모델도 v6 로 다시 맞췄다 (`hand_capsules_v6.json`).
  - `scripts/rby1/real_ag3s_serve.sh` 와 `obs_bridge.py` 의 기본값이 v6 다. v4 로 돌리려면 `RBY1_AG3S_CALIB` 와 bridge `--calib` 를 같이 바꾼다.
- **replay 검증 (84 request, RHT 켬):** `outputs/2026-11-19_rby1_real_calib_v6_replay/README.md`.
  - v4 → v6 (bridge · 서버 FK · 손 모델 모두):
    - TrajOpt 뒤 위반: 1 → 1.
    - 시작 위반 ≥ 20 mm: 5 → 3.
    - 손 주변 근거 없는 voxel: −23 %.
  - 손 모델을 v1 로 둔 중간 판 (V6 · V6F) 은 위반이 3–4 개로 늘었다. 손 모델과 calib 는 짝을 맞춰야 한다.
- **남은 것:** 실물 closed-loop 확인 (토요일 촬영 전). 팔을 정비 · 재영점하면 관절 영점을 다시 확인한다.

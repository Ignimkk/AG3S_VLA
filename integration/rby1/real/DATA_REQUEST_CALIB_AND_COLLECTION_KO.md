# 실물 RB-Y1 — calibration 촬영 · 데이터 수집 요청 사양

> 작성: sdm-rby1real, 2026-11-14 14:4x KST. 대상: UPC 에서 촬영 · 수집을 맡는 사람과 UPC Claude.
> 목적: (1) 세 카메라의 intrinsics · extrinsics (hand-eye) 를 구해 depth 를 로봇 base frame 에 정확히 올린다.
> (2) 다음 과제의 정책 학습과 AG3S 검증 · 개발에 쓸 데이터를 한 번에 모은다.
> **과제 (11-14 19:2x 변경):** 시뮬 과일 episode 처럼 가운데 바구니 1 개, 좌우에 컵 3 개 · 블록 3 개 (빨강 · 초록 · 파랑) → 물체 하나를 집어 바구니에 넣는다.

---

## A. calibration 촬영

### A0. 준비

1. **체커보드 정보를 적어 보낸다.**
   - 안쪽 corner 수 (예: 9×6). 칸 수가 아니라 corner 수다.
   - 한 칸 크기 (mm, 자로 재서 0.1 mm 까지).
   - 판이 평평하고 단단한지 (휘면 안 된다).
2. 보드를 **테이블 위 작업 영역 가운데에 고정**한다 (테이프 · 클램프). A1–A3 동안 **절대 움직이지 않는다**. 실수로 움직였으면 그 뒤 촬영은 새 세션으로 따로 표시한다.
3. 조명 · 카메라 노출은 데이터 수집 때와 같게 둔다 (자동 노출이면 그대로, 바꿨으면 값을 적는다).

### A0'. 한 번만 기록할 카메라 정보 (`camera_info.json`)

| 카메라 | 기록할 것 |
|---|---|
| D435i ×2 (serial 215222079577 = left, 045322074647 = right) | firmware, **color** stream 해상도 · fps · intrinsics (fx, fy, ppx, ppy, distortion model · coeffs), **depth** stream 해상도 · fps · intrinsics, `depth_scale`, depth→color extrinsics. `pyrealsense2` 의 `profile.get_stream(...).as_video_stream_profile().get_intrinsics()` 등 |
| ZED (SN 23282) | 공장 calibration 파일 `SN23282.conf` (ZED SDK 가 있으면 `/usr/local/zed/settings/`, 없으면 Stereolabs calibration 서버에서 받음). 사용하는 raw 모드 (2560×720 side-by-side @15), 그리고 수집 코드의 crop · resize 방식 (`zed_camera.py:36-47` 의 그 줄들을 그대로 복사) |
| 로봇 | `get_robot_info()` 의 version · model, joint 이름 24 개 순서 (`robot.model().robot_joint_names`) |

### A-check. 1차 촬영 검사 결과 (`board1_1114`, 11-14 17:02–17:11 KST) — 다시 찍을 때 반영

| 항목 | 결과 | 판정 |
|---|---|---|
| 보드 | Zivid ZVD-CB01 "7 x 8 - 30 mm" = **안쪽 corner 6×7**, 30 mm (board.json 의 [7,8] 은 칸 수였다) | board.json 을 `[6,7]` 로 |
| 오른 손목 (A1) | 16 장 중 15 장 검출. 보드 위치 흩어짐 중앙 5.5 mm · 0.51°, 재투영 5.4 px | 목표 (≤ 2 mm · ≤ 2 px) 보다 크다 |
| 왼 손목 (A2) | 13 장 중 11 장. 6.4 mm · 0.73°, 6.3 px | 같음 |
| 같은 보드를 두 손목이 본 위치 | **39 mm · 3.7° 차이** | 크다 — 아래 원인 |
| head 의 보드 검출 | 보드 고정 동안 18 장, head 기준 보드 위치 흩어짐 최대 2.1 mm (약 1 m 거리) | 좋다 |
| D435i depth | 보드 corner 에서 depth − PnP: 오른쪽 +3.0 mm, 왼쪽 −1.6 mm | 좋다 |

- **원인 (추정):** 손목 자세의 회전이 작고 거리가 멀다. 촬영끼리 회전 차이 최대 31° · 29° (중앙 13–14°), 보드까지 0.51–0.72 m.
  hand-eye 는 회전 차이가 클수록 (카메라 장착 위치의 이동 성분이) 잘 정해진다.
- **A3:** 보드를 옮긴 위치에서 손목 촬영이 없어 그 head 사진은 쓸 수 없다. 대신 A1 · A2 동안 head 가 고정 보드를 함께 본 18 장으로 head 를 계산한다.
  보드를 옮겨 찍는다면 **위치마다 손목 6–8 장을 함께** 찍어야 한다.

**다시 찍을 때 (A1 · A2):**
1. 보드까지 **25–45 cm** 로 더 가깝게.
2. 기울기를 크게: 보드를 위에서 본 자세를 기준으로 앞뒤 · 좌우로 **±40° 까지**. 촬영끼리 회전 차이가 60° 이상인 쌍이 여러 개 나오게.
3. 카메라 축 회전도 **±60°** 까지 섞는다.
4. 팔마다 **25 장 이상**.
5. 보드 전체가 화면 안에 들어오고, 화면 가장자리에도 보드가 오도록 위치를 바꾼다 (렌즈 왜곡까지 고르게).
6. 그동안 head 는 계속 같이 찍는다 (head 계산용, 지금처럼).

### A1. 오른손 손목 카메라 hand-eye (약 20 자세)

- torso · head 는 수집 준비 자세 (`collect/env.sh`) 그대로 둔다.
- 오른팔을 leader arm 으로 움직여, **오른 손목 카메라에 보드 전체가 보이는** 자세를 20 개 정도 만든다.
  - 거리 25–60 cm 를 고르게.
  - 기울기: 보드에 대해 앞뒤 · 좌우로 ±30° 까지 여러 방향.
  - 카메라 축 회전 ±45° 를 섞는다.
  - **비슷한 자세만 반복하면 계산이 안 된다.** 회전이 다양해야 한다.
- 자세마다: **팔이 완전히 멈추고 1 초 뒤** 촬영 (아래 A4 형식). 촬영 직전 · 직후 관절값을 둘 다 남긴다 (움직였는지 확인용).
- 그 순간 head ZED · 왼 손목에도 보드가 보이면 같이 찍는다 (덤).

### A2. 왼손 손목 카메라 hand-eye (약 20 자세)

A1 과 같은 방법으로 왼팔.

### A3. head 카메라 (ZED) — head · torso 고정, 보드는 테이블에만 (11-14 사용자 확인: 손에 보드를 들 수 없음)

- head · torso 가 준비 자세 (`collect/env.sh`) 로 고정이면 "base → head 카메라" 는 **상수 하나**다. head 를 움직일 필요가 없다.
  - 준비 자세 값을 바꾸거나 ZED 를 건드리면 다시 한다.
  - ZED intrinsics 는 공장 calibration (`SN23282.conf`) + crop 계산 (보드 불필요).
- 원리: 손목 카메라 촬영 (A1 · A2) 으로 "base → 보드" 를 구하고, head 가 **같은 보드**를 본 사진으로 "head 카메라 → 보드" 를 구해 잇는다. 보드가 head 에서 멀어도 된다.

**A3-1. 보드 위치를 바꿔 가며 반복 (3–5 위치)**
- 위치 1 은 A1 · A2 의 보드 위치 그대로. 그 위치에서 준비 자세의 head 로 2–3 장 (ZED raw 2560×720 + crop 640×480 + 있으면 head depth, 관절 24).
- 보드를 테이블의 다른 위치 · 방향으로 옮겨 고정하고 (위치 2–5), 위치마다:
  - 오른손 (또는 왼손) 손목 카메라로 보드 6–8 장 (A1 처럼 기울기 · 회전 다양하게)
  - 준비 자세의 head 로 2–3 장
- 폴더 이름에 보드 위치 번호를 넣는다: `A3_p<위치>_<wrist|head>_<번호>`.
- head 사진에서 보드가 작게 보이면 crop 하지 않은 **왼쪽 눈 원본 (1280×720)** 에서 찾는다. 칸 30–40 mm 이상 보드가 유리하다.

**A3-2. 확인 (보드 없음):** A5-2 (빈 테이블, 양팔 3–4 자세) 의 head depth 에서 로봇 팔 점이 URDF 모델 위에 놓이는지 본다.

**A3-3. 선택 — 집게 끝으로 보드 모서리 짚기:** leader arm 으로 그리퍼 손가락 끝을 보드 바깥 모서리 3–4 곳에 천천히 대고, 그때마다 관절 24 를 남긴다 (`A3_touch_<모서리>`). 손목 카메라를 거치지 않는 "base → 보드" 교차 확인이다 (손가락 끝 위치 오차만큼, 수 mm).

### A4. 촬영 한 장의 형식

폴더 `calib_<세션>/<A1|A2|A3>_<번호 3자리>/`:

| 파일 | 내용 |
|---|---|
| `meta.json` | 촬영 시각 (단조 · 벽시계), `joint_names` (24), `q_before` · `q_after` (24, rad, `get_state().position`), 그리퍼 원시값, 카메라별 frame timestamp |
| `<cam>_color.png` | RGB, lossless. D435i 640×480, ZED crop 640×480 |
| `<cam>_depth.png` | **uint16, depth_scale 그대로의 raw 값** (D435i), color 에 align 한 것과 안 한 것 둘 다 (`_depth_aligned.png`, `_depth_raw.png`) |
| `zed_raw.png` | ZED raw 2560×720 (A3 와, 보드가 보이는 다른 촬영) |

- 로봇 상태는 `rby1_sdk` 의 두 번째 연결로 **읽기만** 해도 된다 (teleop 프로세스가 로봇을 움직이는 동안).
- 카메라는 촬영 스크립트가 연다 (teleop 은 카메라 없이 돌린다 — 같은 카메라를 두 프로세스가 열 수 없다).

### A5. 함께 찍어 주면 좋은 것

1. **depth 정확도 확인:** 보드를 그대로 둔 채, 준비 자세에서 세 카메라로 5 장 (보드 평면과 depth 평면을 비교).
2. **로봇 자기 몸:** 테이블에 아무것도 없이, 양팔을 3–4 가지 자세로 두고 세 카메라 color + depth. depth 에서 로봇 점을 지우는 self-filter 가 실물 로봇과 맞는지 본다.
3. **실제 과제 장면 정지 촬영:** 바구니 · 컵 3 · 블록 3 (R · G · B) 을 5 가지 배치로 놓고, 준비 자세에서 세 카메라 color + depth + 관절. AG3S 를 로봇 없이 먼저 돌려 보는 데 쓴다 (계획 P2 · P4).

---

## B. head depth

- 정책 입력은 ZED 왼쪽 눈 crop 이다. head depth 도 **같은 왼쪽 눈 시점**이어야 attention (2D) 을 3D 로 올릴 때 화소가 맞는다.
- 방법 두 가지 (UPC 확인 뒤 정한다):
  1. **ZED SDK 를 UPC (Jetson, L4T R36.3 = JetPack 6.0) 에 설치** → 왼쪽 눈 기준 depth 를 바로 얻고, 정책과 같은 crop · resize 를 depth 에도 적용 (nearest). 공용 UPC 라 설치 전에 다른 팀과 맞춘다.
  2. **raw stereo 를 SDM 으로 보내 GPU 에서 stereo matching** → UPC 변경이 없지만 전송량이 크고, 압축하면 depth 품질이 떨어진다.
- 어느 쪽이든 calibration (A0' 의 `SN23282.conf`, A3 의 raw 2560×720) 은 필요하다. 그래서 A 는 B 결정과 상관없이 먼저 해도 된다.

---

## C. 데이터 수집 때 같이 남길 것 (정책 학습 + AG3S)

### C1. 지금 수집 파이프라인에 더할 것

| # | 항목 | 이유 |
|---|---|---|
| 1 | **세 카메라 depth** (head = B 의 방법, 손목 = color 에 align), 15 fps, **lossless** (16-bit PNG 또는 FFV1 등. LeRobot 의 AV1 영상은 lossy 라 depth 에 쓰지 않는다) | AG3S 는 depth 로 장면을 만든다. 데모에서 집은 순간의 3D 위치를 구해 attention head 를 라벨 있이 · 없이 고를 수 있다 |
| 2 | **관절 24 개 전부** (torso · head 포함) + 그리퍼 원시값, frame 마다 | `T_base_cam` 을 FK 로 다시 만들 수 있게. 지금은 양팔 · 그리퍼 16 개만 남는다 |
| 3 | **카메라별 촬영 timestamp 와 로봇 상태 timestamp** | 비동기 카메라를 같은 순간으로 맞춘다 |
| 4 | 그날의 `camera_info.json` 과 **calibration 세션 이름** (A 를 한 날 · 카메라를 만진 뒤 다시) | extrinsics 를 데이터와 짝짓는다 |
| 5 | 카메라 노출 · white balance 고정값 | 날마다 영상 분포가 달라지지 않게 |

### C2. episode 설계 (정책 학습)

1. **한 episode = 물체 하나를 집어 바구니에 넣기 (atomic)** 를 권한다. 예:
   - "Pick up the red block and place it in the basket" (기존 red_block 데이터와 같은 문장 형식)
   - "Pick up the left cup and place it in the basket"
   - 문장에 **물체 이름 (명사)** 을 꼭 넣는다. RB-Y1 AG3S 의 attention cell 은 prompt 의 명사 token 을 읽는다 (`noun_target`).
   - 블록은 색으로 구분한다. 컵은 셋 다 같고 스티커를 붙일 수 없다 (11-14 사용자) → **테이블 전체에서 로봇 시점 왼쪽부터 left · middle · right** 로 부른다 (episode 시작 때, 남은 컵만 세어서: 둘 남으면 left · right).
     - 좌 · 우 만 쓰면 한쪽에 컵 두 개일 때 문장이 컵 하나를 가리키지 못한다. 그러면 정책도 습관대로 고르고, AG3S 가 다른 컵을 대상으로 잡으면 집을 컵이 장애물이 되어 막힌다 (Panda 의 "대상 오인식").
     - 컵끼리 좌우로 10 cm 이상 떨어뜨려 순서가 헷갈리지 않게.
     - **한쪽에 컵 두 개인 episode 를 일부러 포함**하고 `target_object` · `target_desc` 를 꼭 남긴다 (오인식 오프라인 측정용).
   - 손은 물체가 놓인 쪽 팔 (로봇 오른쪽 물체 → 오른손).
2. **episode 마다 대상 물체 id 와 손 (left / right)** 을 metadata 로 남긴다 (prompt 와 별도 필드). AG3S 평가에서 "대상 vs 장애물" 정답이 된다.
3. **시작 자세:** red_block 데이터는 움직임 시작에서 잘리고 ep000 (준비 자세 시작) 을 빼서, 실물 시험 때 시작 자세를 따로 맞춰야 했다. 이번에는 **모든 episode 를 준비 자세에서 시작**하고 자르지 않거나 (가장 간단), 자른다면 시작 frame 을 metadata 에 남긴다.
4. **양팔:** 이번 과제는 양팔을 쓴다. 한 episode 에서 쓰지 않는 팔은 준비 자세에 두는지, 다른 일을 하는지 정해서 일관되게.
5. **장면 다양성:** 물체 배치를 episode 마다 바꾸고, 일부는 **다른 물체가 경로 가까이 있는 배치** (예: 컵 옆 5–10 cm 에 풀) 를 넣는다. AG3S 가 피해야 할 장애물이 있는 상황이 학습 데이터에도 있어야 한다.
6. 양: red_block 은 64 episode 로 잘 됐다. 일 종류 (물체 × 목적지) 마다 50 episode 이상을 권한다 [E].
7. **실수 · 접촉 기록:** 수집 중 다른 물체를 건드리거나 넘어뜨린 episode 는 버리지 말고 표시만 한다 (`contact_note`). 안전 평가 · 실패 분석에 쓴다.

### C3. AG3S 검증 전용으로 따로 (짧게)

1. 과제 장면 정지 촬영 (A5-3) — 배치를 바꿔 10 장 정도.
2. 각 물체 하나만 테이블에 두고 세 카메라 depth 촬영 (물체별 1–2 장). 물체 크기 · 모양 확인용 (예: `--graspable-hand-sized-mm` 같은 크기 규칙).
3. 바구니 위치를 조금씩 바꾼 장면 (목적지 인식).
4. **손 모양 촬영 (실물 그리퍼 · bracket 이 MuJoCo 와 달라서 필요, 11-14 추가, 19:5x 상세화)** — 아래 E 절.

---

## D. 수집 형식 결정 (2026-11-14 19:1x, UPC 질문 6 개에 대한 답)

| # | 질문 | 결정 | 이유 |
|---|---|---|---|
| 1 | head depth | **ZED 좌 · 우 흑백 (Y 채널) 무손실 저장 → SDM 에서 stereo 계산**. ZED SDK 는 지금 쓰지 않는다 | SDM 에서 공장 calibration + SGBM 으로 척도 0.7 % 까지 확인했다. 원본이 남으면 나중에 더 좋은 stereo (GPU) 로 다시 계산할 수 있다. SDK 는 카메라를 SDK 로 열어야 해서 정책 입력 (UVC raw crop) 경로가 바뀐다 |
| 2 | 손목 depth | **color 에 align 한 depth 만**, 640×480, **16-bit PNG**, 단위는 raw + `depth_scale` 기록 | AG3S 와 calibration 이 aligned 를 쓴다. raw 는 aligned 에서 다시 만들 필요가 없다 |
| 1·2 | 주기 | **5 fps (frame_index % 3 == 0)** — head 좌 · 우와 손목 depth 모두 같은 frame. 정책 color 는 지금처럼 15 fps AV1 | AG3S 요청은 1–2 Hz 라 15 fps 가 필요 없다. 저장량을 1/3 로 |
| 3 | 저장 위치 | LeRobot 데이터셋 옆 sidecar 좋다 (아래 구조) | |
| 4 | episode 메타 | 아래 필드 | AG3S 평가의 "대상 vs 장애물" 정답, attention 선택 |
| 5 | 노출 · WB | **고정** (세 카메라 모두 auto 끔, 값 기록). 시험 때도 같은 값 | 날마다 · 장면마다 영상 분포가 달라지지 않게 |
| 6 | 무손실 흑백 제안 | 받아들임. 단 **정책용으로 읽는 같은 raw frame (RGB) 을 흑백으로 바꿔** 저장 (19:3x 수정) | YUYV Y 를 직접 받으려면 카메라 읽는 방식을 바꿔야 하고, 그러면 정책 컬러 영상이 달라질 수 있다. RGB→흑백 변환은 stereo 에 충분하다 |

**저장량 (추정):** head 좌 · 우 PNG 약 0.6–1 MB × 2 × 5 fps ≈ 6–10 MB/s, 손목 depth 약 0.3 MB × 2 × 5 fps ≈ 3 MB/s → 합 약 10 MB/s.
13 s episode 약 90–140 MB. UPC 여유는 약 3.5 GB 이고 **episode 마다 로컬 PC 로 옮기므로** (19:4x 사용자 확인) UPC 에는 한두 episode 분량만 있으면 된다. 로컬 PC 에서 확인한 뒤에만 UPC 쪽을 지운다. 전체 250 episode 는 로컬 PC 에 약 25–35 GB.

**sidecar 구조:**

```
<dataset_root>/sidecar/<원본 episode 이름>/
  head_left/<frame_index:06d>.png     # uint8 1280×720, 정책용 raw frame (crop 전) 왼쪽 절반을 흑백으로
  head_right/<frame_index:06d>.png
  left_depth/<frame_index:06d>.png    # uint16 640×480, color-aligned
  right_depth/<frame_index:06d>.png
  frames.csv      # frame_index, t_robot, t_head, t_left, t_right (단조시계 s), 저장 여부
  joints24.npy    # (N, 24) 모든 frame (15 fps), rad, SDK 이름 순서
  gripper_raw.npy # (N, 2)
  meta.json       # 아래 필드 + calibration 세션 이름 + 노출 · WB 값 + depth_scale
```
- frame_index 는 **자르기 전 원본 recording 의 번호**. LeRobot 변환에서 앞뒤를 자르면 그 offset 을 conversion manifest 에 남긴다.

**episode 메타 필드 (`meta.json`):**

| 필드 | 예 |
|---|---|
| `task` | `"Pick up the red block and place it in the basket"` |
| `hand` | `"right"` / `"left"` |
| `target_object` | `block_red`, `block_green`, `block_blue`, `cup_1`, `cup_2`, `cup_3` |
| `target_desc` | `"red block"`, `"left cup"` (문장에 쓴 구분 말) |
| `destination` | `basket` |
| `object_side` | 물체가 처음 놓인 쪽 `left` / `right` (로봇 시점) |
| `layout_id` | 배치 번호 (같은 배치를 여러 episode 에서 쓰면 같은 값) |
| `start_pose` | `"ready"` |
| `success` | `true` / `false` |
| `contact_note` | 다른 물체를 건드렸으면 무엇을 (없으면 `""`) |
| `calib_session` | `board1_1114` 등 |

- **과제 문장 (11-14 19:2x 변경):** `Pick up the {red|green|blue} block and place it in the basket`,
  `Pick up the {left|middle|right} cup and place it in the basket` (컵은 같다 → 테이블 전체에서 로봇 시점 왼쪽부터 left · middle · right, 남은 컵만).
  - `target_object`: `block_red`, `block_green`, `block_blue`, `cup_1`, `cup_2`, `cup_3` / `destination`: `basket` / `hand`: 물체가 놓인 쪽.
- **안 쓰는 팔:** 준비 자세 그대로, 그리퍼 열림, 그 팔의 leader arm 은 쓰지 않는다.

---

## E. 손 모양 촬영 (head stereo 로 실물 손 · bracket · 손목 카메라의 근사 모델을 만들기 위한 것)

**왜:** head depth 에서 손 점을 깨끗이 떼어 내야 한다. calibration 촬영에서는 손이 늘 보드 바로 위에 있어 손과 테이블 · 물체를 가를 수 없었다 (v0 기각). 손 뒤에 30 cm 이상 빈 공간이 있으면 depth 차이로 바로 갈린다.

### E1. 준비
- 테이블 위 물체를 모두 치운다 (보드 · 바구니 · 컵 · 블록).
- head · torso 는 준비 자세 (calibration 때와 같은 값). 조명 · 노출은 수집 때와 같게.
- 손을 **테이블 면에서 30 cm 이상** 든다. head 에서 손까지 **50–80 cm** (stereo 가 이보다 가까우면 depth 를 못 낸다, 약 44 cm 이하 불가).
- 손 전체가 head 화면 안에 들어오고, 다른 팔에 가리지 않게. 다른 팔은 준비 자세 그대로.
- (선택, 효과 큼) 검은 그리퍼 · bracket 은 무늬가 없어 stereo 가 약하다. 떼어 낼 수 있는 종이 마스킹 테이프 조각 (1–2 cm) 을 그리퍼 몸체 · bracket · 카메라 옆면에 몇 개 붙였다가 촬영 뒤 떼면 depth 가 훨씬 잘 나온다. 안 붙여도 된다.

### E2. 자세 (손마다, 각 자세에서 1 장, 팔이 멈추고 1 초 뒤)

| # | 자세 | 그리퍼 |
|---|---|---|
| 1 | 집을 때처럼 손가락이 아래를 향함 | 열림 |
| 2 | 1 에서 손목 마지막 관절만 +90° 돌림 | 열림 |
| 3 | 1 에서 손목 마지막 관절만 +180° | 열림 |
| 4 | 1 에서 손목 마지막 관절만 −90° | 열림 |
| 5 | 손가락 끝을 head 쪽으로 30–45° 기울임 (손가락 · 손바닥 아래가 보이게) | 열림 |
| 6 | 손가락 끝을 head 반대쪽으로 30–45° (bracket · 카메라 뒤가 보이게) | 열림 |
| 7 | 바깥쪽 (몸에서 먼 쪽) 으로 30° 기울임 | 열림 |
| 8 | 안쪽 (몸 쪽) 으로 30° 기울임 | 열림 |
| 9 | 1 과 같음 | **닫힘** |
| 10 | 5 와 같음 | **닫힘** |

- 오른손 10 장, 왼손 10 장. 자세가 정확할 필요는 없다 — 여러 면이 head 에 보이는 것이 목적이다.

### E3. 배경 (2 장)
- 같은 head 자세에서 양팔을 준비 자세에 두고, 테이블에 아무것도 없이 2 장. 손 점을 뗄 때 배경 기준으로 쓴다.

### E4. 저장 형식
- calibration 촬영 스크립트와 같은 A4 형식: `zed_raw.png` (2560×720 컬러 원본), `meta.json` (관절 24 직전 · 직후, 그리퍼 원시값, timestamp).
- 폴더 이름: `H_right_<번호>`, `H_left_<번호>`, `H_bg_<번호>`. `meta.json` 의 `memo` 에 자세 번호와 열림 · 닫힘 (예: `"pose 5, open"`), 테이프를 붙였으면 `"tape"`.
- 손목 카메라 사진도 같이 저장돼도 된다 (안 써도 된다).

소요: 약 5 분 (22 장).

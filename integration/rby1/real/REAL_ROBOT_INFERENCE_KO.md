# 실물 RB-Y1 red_block pi0.5 — 원격 inference 운용 · 프로토콜

> 작성: sdm-rby1real (dev-6b), 2026-11-14 04:0x KST 시작. branch `rby1-real/red-block`.
> 대상 시험: 2026-11-14 13:00 KST 실물 RB-Y1 (Model A v1.2) red block → basket, 오른팔만.
> 표기: [M] 측정 · [D] 데이터에서 계산 · [P] 계획 · [E] 추정 · [U] 사용자 확인 필요.

## 1. 구성

```
 ┌──────────── SDM (원격 GPU pod, H200) ────────────┐
 │ serve_policy.py  (websocket, 0.0.0.0:8100)        │
 │   config pi05_rby1_real_red_block_16d_lora        │
 │   checkpoint .../checkpoints/<config>/red_block_v1/<step>
 │   gpu_lock shared, tmux rby1_real_serve, --record │
 └───────────────▲──────────────────────────────────┘
                 │ SSH (port 22, 지금 VS Code 가 쓰는 것과 같은 경로)
                 │ ssh -N -L 0.0.0.0:8100:127.0.0.1:8100 <sdm>
 ┌───────────────┴──── 로컬 노트북 (중계) ────────────┐
 │ 인터넷(SDM) + 로봇 LAN(UPC) 양쪽에 붙어 있다        │
 │ 8100 을 LAN 쪽에 연다 (방화벽 inbound 허용)         │
 └───────────────▲──────────────────────────────────┘
                 │ 로봇 LAN, websocket ws://<노트북 LAN IP>:8100
 ┌───────────────┴──── RB-Y1 UPC ─────────────────────┐
 │ pi05_client.py (openpi-client, numpy, pillow)     │
 │   카메라 3 (front / left / right) -> 224 resize    │
 │   rby1_sdk: 오른팔 7 joint 읽기 · command stream   │
 │   오른 그리퍼 (Dynamixel) 읽기 · 쓰기               │
 └───────────────────────────────────────────────────┘
```

- **inference 는 SDM 에서만 한다.** UPC 와 노트북에는 GPU 나 JAX 가 필요 없다.
  UPC 에는 `openpi-client` (pure Python) 만 설치한다.
- **노트북은 중계만 한다.** SDM 은 SSH (port 22) 로만 들어갈 수 있다 [M: 이 세션의 `SSH_CONNECTION` 이 port 22].
  그래서 노트북의 SSH local forward 로 SDM 의 8100 을 노트북의 LAN 쪽 8100 에 연다.
  - UPC 가 인터넷과 SDM SSH 에 직접 닿으면 노트북 없이 UPC 에서 같은 `ssh -L` 를 써도 된다 (선택).

### 1.1 한 번 왕복하는 데이터 [D]

| 방향 | 내용 | 크기 |
|---|---|---|
| UPC → SDM | `images.{cam_high, cam_left_wrist, cam_right_wrist}`: uint8 **CHW** (3, 224, 224) | 3 × 150 KB = 451 KB |
| | `state`: float32 (16,) policy 순서 | 64 B |
| | `prompt`: `"Pick up the red block and place it in the basket"` | |
| SDM → UPC | `actions`: (50, 16) 절대 목표 (joint delta 는 서버가 되돌림) | 3.2 KB |

- 이미지는 client 에서 `openpi_client.image_tools.resize_with_pad(…, 224, 224)` 로 줄인다.
  학습 때도 480×640 원본을 서버의 같은 함수가 224 로 줄였으므로 결과가 같다.
  원본 480×640 을 보내면 한 번에 2.7 MB 라 tunnel 에서 느려진다.
- 서버 입력은 **repack 이 없다** (repack 은 학습 데이터 loader 에서만 쓴다).
  그래서 key 는 `observation.images.*` 가 아니라 위 표 그대로 보낸다.
- msgpack + numpy (`openpi_client.msgpack_numpy`), websocket binary frame.

### 1.2 16-D 순서와 값 [D: conversion_manifest.json, 64 episode parquet]

| policy idx | 의미 | 실물에서 할 일 |
|---|---|---|
| 0–6 | 왼팔 joint (rad) | **명령하지 않는다.** state 에는 학습 상수 `[-0.1745, 0.3491, 0.0873, -2.2689, 0, 1.3090, -1.3963]` |
| 7 | 왼 그리퍼 | 명령하지 않는다. state 에는 0.998 (수집 값을 `1 - x` 로 뒤집은 값) |
| 8–14 | 오른팔 joint (rad, 절대) | 측정값을 넣고, action 을 목표 위치로 보낸다 |
| 15 | 오른 그리퍼 0 = 닫힘, 1 = 열림 | state: 측정 (블록을 쥐면 ~0.49 에서 멈춤), action: 0–1 연속 명령 |

- 실물 수집 순서 `[오른팔 7, 왼팔 7, 오른 그리퍼, 왼 그리퍼]` → policy 순서: `REAL_TO_SIM = [7..13, 15, 0..6, 14]`.
  되돌리기: `SIM_TO_REAL = [8..14, 0..6, 15, 7]`. 코드: `upc_client/rby1_real_spec.py`.
- **action(t) 는 목표 위치이고, 측정 state 가 약 2 frame (133 ms) 뒤에 따라온다** [D]:
  mean |a_t − s_{t+k}| (오른팔) = 0.019 (k=0), 0.011 (1), **0.003 (2)**, 0.006 (3), 0.014 (4) rad.
  → action 을 15 Hz 위치 목표로 바로 보내는 것이 수집 때 의미와 같다.
- **시작 자세** [D]: 데이터는 움직임 시작 (1° 문턱 + 5 frame) 에서 잘렸고, 각 session 의 ep000 (준비 자세 시작) 은 뺐다.
  그래서 policy 가 본 시작 자세는 "준비 자세" 가 아니다. 64 episode 첫 frame 중앙값 (오른팔):
  `[-0.497, -0.352, -0.063, -2.065, -0.370, 1.669, 1.302]` (joint 별 std 0.10–0.20 rad), 그리퍼 열림.
  → **실물 시험은 이 자세 근처로 옮긴 뒤 시작한다.**
- episode 길이: 147–270 frame (중앙 201 = 13.4 s) [D].

## 2. 실행 순서 (13:00 시험)

### 2.1 SDM (이 worktree, 학습이 끝난 뒤)

```bash
cd /mnt/dev/AG3S_VLA-rby1real
bash scripts/rby1/real_red_block.sh status          # 학습 끝 · checkpoint 목록 확인
bash scripts/rby1/real_red_block.sh serve           # 가장 큰 step (또는: serve 17500)
bash scripts/rby1/real_red_block.sh probe           # 학습 frame 12개: latency · action 차이 · 왼쪽 상수 유지
```

- 서버는 gpu_lock **shared** 로 돈다. 서버가 떠 있는 동안 논문 queue 의 closed-loop (exclusive) 는 시작하지 못한다.
  시험이 끝나면 `tmux kill-session -t rby1_real_serve` 로 끄고 SL-AUD 세션 (dev-7a) 에 알린다.
- `--record` 로 서버가 받은 관측 · 낸 action 을 서버 run dir 의 `policy_records/` 에 남긴다.

### 2.2 노트북 (중계)

Linux / macOS:

```bash
ssh -N -o ServerAliveInterval=15 -o ExitOnForwardFailure=yes \
    -L 0.0.0.0:8100:127.0.0.1:8100 <SDM ssh host>      # VS Code 가 쓰는 Host 이름 그대로
```

Windows (PowerShell, OpenSSH client):

```powershell
ssh -N -o ServerAliveInterval=15 -o ExitOnForwardFailure=yes -L 0.0.0.0:8100:127.0.0.1:8100 <SDM ssh host>
# 관리자 PowerShell 에서 한 번:
New-NetFirewallRule -DisplayName "pi05-8100" -Direction Inbound -LocalPort 8100 -Protocol TCP -Action Allow
```

- 노트북 자기 자신에서 먼저 확인: `python ws_check.py --host 127.0.0.1 --port 8100`.
- 노트북 LAN IP 확인: `ip addr` / `ipconfig` — 로봇 LAN (UPC 와 같은 대역) 쪽 주소.

### 2.3 UPC

```bash
cd ~/rby1_pi05/upc_client               # 이 폴더를 그대로 복사해 둔다
python ws_check.py --host <노트북 LAN IP> --port 8100          # 1) 경로 · latency
python pi05_client.py --host <노트북 LAN IP> --robot fake --max-seconds 10   # 2) loop 전체 (로봇 없이)
CAMS="--cam-front <front serial> --cam-left <left serial> --cam-right <right serial>"
python pi05_client.py --host <노트북 LAN IP> --robot rby1-lerobot --dry-run --max-seconds 20 $CAMS   # 3) 실물 관측, 명령 없음
python pi05_client.py --host <노트북 LAN IP> --robot rby1-lerobot --slow 2 --exec-steps 10 --max-seconds 30 $CAMS   # 4) 절반 속도
python pi05_client.py --host <노트북 LAN IP> --robot rby1-lerobot --exec-steps 10 --max-seconds 60 $CAMS            # 5) 정속
```

- 3) dry-run 에서 볼 것: log 의 `first-target jump` 가 0.05 rad 안팎이고 (2 frame 앞 목표라 작아야 정상),
  `left idx0-7 drift` 가 작고, chunk 의 그리퍼가 블록에 다가가는 동안 1 근처를 유지하는지.
- 매 실행은 `rollouts/<시각>/` 에 `rollout.npz` (측정 · 명령 · 잘림 · 추론 시간 · chunk 전체),
  `obs_images_224.npz` (서버에 보낸 이미지), `summary.json` 을 남긴다.

### 2.4 실행 방식과 시간 [D · E]

- 동기식: 관측 → 추론 → chunk 앞 `--exec-steps` 개 (기본 10 = 0.67 s) 실행 → 다시 관측.
  추론하는 동안 로봇은 마지막 목표에 머문다.
- 한 번 추론 왕복 = 서버 추론 + 451 KB 전송 (tunnel).
  - [M] SDM 안 (tunnel 없음, 학습과 GPU 공유): 왕복 중앙값 **200 ms**, p90 202 ms. 서버가 뜬 뒤 첫 call 은 JIT 로 **34 s** → 시험 전에 `probe` 나 `ws_check` 로 한 번 데워 둔다.
  - 학습이 끝난 뒤에는 GPU 를 혼자 쓰므로 더 짧아질 것이다 [E]. tunnel 너머 값은 `ws_check.py` 로 노트북 · UPC 에서 잰다.
  - 왕복이 길수록 멈칫거림이 커지므로 `--exec-steps` 를 늘린다 (최대 50, 25 가 openpi ALOHA 실물 예제 값).
  - 처음 시험은 반응성을 위해 10 으로 시작한다.

## 3. 안전 (pi05_client.py 에 들어 있음)

| 검사 | 기본값 | 걸리면 |
|---|---|---|
| chunk shape (50, 16) · 유한값 | — | 정지 |
| 첫 목표와 현재 자세 차이 | 0.25 rad | 정지 (시작 자세가 학습 분포 밖) |
| step 당 joint 변화 | 0.05 rad (0.75 rad/s) | 잘라서 실행, 횟수 기록 |
| SDK joint limit | SDK model 값 | clamp |
| 실행 시간 | `--max-seconds` 30 | 정지 |
| Ctrl-C · 예외 · 통신 끊김 | — | 현재 자세 hold 후 종료 |

- 사람이 E-stop 을 손에 쥐고 시작한다. 왼팔에는 명령을 보내지 않는다.
- `--slow 2` 는 같은 목표를 두 배 시간에 보낸다. 처음 한두 번만 쓴다 (학습 때 속도와 달라 policy 가 본 움직임과 어긋날 수 있다).

## 4. 시험 전에 사용자가 확인할 것 [U]

수집 코드 (Windows 노트북, master-arm teleop) 가 SDM 에 없어서 아래는 데이터에서 추정만 했다.
UPC client 가 수집 때와 **같은 방식으로** 관측을 만들어야 하므로 수집 코드와 맞춰야 한다.

1. **그리퍼 정규화 식.** 수집 때 오른 그리퍼 0–1 은 무엇을 어떻게 나눈 값인가 (Dynamixel position 의 min/max?).
   왼 그리퍼를 뒤집은 이유 (모터 방향?) 와 오른쪽은 그대로인지. `robot_io_rby1.py` 의 `GRIPPER_*` 상수에 넣는다.
2. **action 의 출처.** master arm joint 값 (목표) 인가, 로봇 측정값을 한 frame 미룬 것인가.
   [D] 의 2 frame 지연은 "master 목표 → follower 추종" 과 맞는다.
3. **카메라.** front / left / right 가 어떤 장치 (RealSense serial, ZED, USB index) 이고, 수집 때 해상도 480×640,
   색 순서 RGB (BGR 아님), 노출 설정. 바뀌면 policy 입력 분포가 바뀐다.
4. **수집 주기 15 Hz** 와 command 방식 (수집 때 follower 에 어떤 command builder · minimum_time 을 썼는지).
5. **로봇 위치 · 책상 · 바구니 배치**가 수집 때와 같은지. 64 episode 는 한 task, 한 장면이다.

## 5. 남은 위험

- **학습 종료 시각.** 20k step × 1.4 s/it (시뮬 16D 기준) ≈ 7.8 h. 04:xx 에 시작하면 12:xx 에 끝난다 [E].
  smoke 의 실제 s/it 로 다시 계산한다. 늦으면 그때까지 저장된 2,500 단위 checkpoint 중 가장 큰 것을 쓴다
  (cosine LR 이 덜 내려간 상태라는 점은 기록).
- **데이터 64 episode, held-out 없음.** 성공률은 실물에서만 잴 수 있다.
- **GPU 일정.** 학습 (~8 h) 과 실물 시험 서버가 도는 동안 논문 queue 는 멈춰 있다 (사용자 결정 11-14 03:5x).

## 6. 하드웨어 계층: rby1-lerobot `Rby1` class 를 쓴다 (권장)

[조사, 출처 github.com/RainbowRobotics/rby1-lerobot main · `lerobot_robot_rby1` 0.3.x]
- 이 데이터의 실물 순서 `[R7, L7, Rg, Lg]` · 그리퍼 1 = 열림 · 카메라 이름 `front/left/right` 가 `Rby1` 의 feature 와 같다.
  → 수집에 이 class (또는 같은 규약) 를 썼을 가능성이 크다 [E, 사용자 확인 필요].
- 그래서 `pi05_client.py --robot rby1-lerobot` 은 `Rby1(Rby1Config(use_left_arm=False, move_to_ready_on_connect=False, cameras=RealSense×3))` 로
  관측 (`right_arm_{i}.pos`, `right_gripper_0.pos`, 카메라 HWC RGB) 을 읽고 `send_action` 으로 오른팔 · 오른 그리퍼만 보낸다.
- LeRobot 의 원격 추론 (`lerobot-rollout --inference.type=remote`, Zenoh) 은 LeRobot policy 만 서빙하므로 openpi 서버와 붙일 수 없다.
  그래서 loop 는 `pi05_client.py` 가 맡는다.
- 알아 둘 동작:
  - `connect()` 안에서 그리퍼 homing 이 자동으로 돈다 (양방향 ~6 s, 그리퍼가 움직인다). dry-run 에서도 돈다.
  - 첫 `send_action` 부터 5 s 동안 minimum_time 이 5.0 → 0.07 s 로 줄어든다 (startup ramp).
    `move_to_start()` 가 시작 자세를 6 s 보내면서 이 ramp 를 소진한다.
  - `joint_min_time` 0.07 s 는 15 Hz 주기 (0.067 s) 와 거의 같다.
  - 로봇 쪽 joint position low-pass filter (cutoff 5 Hz) 가 걸린다.
- `Rby1Config` 에는 fps 가 없다. rate 는 client 가 정한다. rby1-lerobot 예시는 30 fps 이고 이 데이터는 15 fps 다 → 수집 때 설정 확인 [U].

## 7. SDM 점검 기록 [M] (2026-11-14)

| 시각 | 무엇 | 결과 |
|---|---|---|
| 04:00–04:05 | smoke 30 step | exit 0, CUDA_ERROR_INVALID_VALUE · EBUSY 없음, checkpoint 29 (8.9 GB), GPU peak 33,550 MiB, 안정 뒤 1.4–1.5 s/it |
| 04:05:29 | 학습 20k step 시작 (`EST_GIB=48`) | 1.4 s/it → 끝 ~11:55 KST [E] |
| 04:07 | serve 첫 시도 실패 | tmux 가 tmux server 환경을 물려받아 benchmark checkout 의 openpi 를 import (config 없음). serve 를 스크립트 경유 (`_serve_fg`, env.sh source) 로 고침 |
| 04:13–04:15 | smoke checkpoint 서빙 · `probe` · `ws_check` · fake client | 경로 정상. 왕복 200 ms, 첫 call 34 s. 왼쪽 idx 0–7 변화 ≤ 0.0024. smoke (30 step) 라 오른팔 MAE 0.18 rad (최종 checkpoint 와 비교용). fake loop: 10 추론 · 100 step, step 제한 동작, jump 문턱 정지 동작 |
| 11:49:01 | 학습 끝 | rc 0, 최종 loss 0.0014 (step 0: 0.207), grad_norm 0.024, NaN 없음, checkpoint 2500 … 17500 · 19999 (8.9 GB 씩). 평균 1.39 s/it |
| 11:50–11:51 | 최종 checkpoint `19999` 서빙 (tmux `rby1_real_serve`, port 8100) · `probe` | 첫 call 2.6 s (JIT cache), 왕복 중앙값 **96 ms** (p90 101). 오른팔 MAE **0.0074 rad** (max 0.082), 오른 그리퍼 MAE **0.0063**, 왼쪽 idx 0–7 변화 ≤ 0.0024. 그림: `outputs/2026-11-14_rby1_real_red_block/training_and_probe.png` |

## 8. 놓치기 쉬운 것 (13:00 전에 확인)

1. **노트북의 SDM SSH 접속.**
   - tunnel 은 로봇 옆 노트북에서 SDM 에 SSH 로 붙을 수 있어야 한다. 지금 VS Code 로 붙는 PC 와 다른 노트북이면 key · `~/.ssh/config` 를 미리 옮긴다.
   - 미리 `ssh <SDM host> true` 로 확인한다.
2. **로봇 LAN ↔ 노트북 방화벽.** 노트북 8100 inbound 허용. UPC 에서 `nc -zv <노트북 IP> 8100` 로 확인한다.
3. **서버 데우기.** 서버를 띄운 뒤 첫 call 은 34 s (JIT) 걸린다. 시험 전에 `probe` 로 한 번 부른다.
4. **시작 자세.** 준비 자세가 아니라 데이터 첫 frame 중앙값 (§1.2) 이다. `--robot rby1-lerobot` 은 시작할 때 6 s 동안 그 자세로 옮긴다 (`--no-move-to-start` 로 끔).
5. **장면 재현.** 책상 · 바구니 · 블록 위치와 조명을 수집 때와 맞춘다. 데이터는 64 episode, 한 장면이다.
6. **기록.**
   - 서버 `--record` (`policy_records/`) 와 client `rollouts/` 를 남긴다.
   - 외부 카메라로 시험 영상을 찍어 둔다 (supplement 후보).
   - 이 기록은 뒤에 RB-Y1 AG3S 의 attention head 를 다시 고를 때 쓴다 (계획표 §4.4).
7. **GPU 일정.**
   - 시험이 끝나면 서버를 끄고 (`tmux kill-session -t rby1_real_serve`) SL-AUD 세션 (dev-7a) 에 알린다.
   - 그때까지 논문 queue 는 멈춰 있다 (마감 11-17 20:59).
8. **GitHub push.** SDM 에는 push 인증이 없다 (`gh`, SSH key, credential 모두 없음). branch `rby1-real/red-block` 의 commit 은 인증이 있는 곳에서 push 한다.

## 9. UPC 확인 결과 반영 (2026-11-14 12:4x, UPC Claude 보고) — **이 절이 §2.3 · §6 보다 우선**

[M: UPC 쪽 확인] 수집은 `~/mk_dev/rby1/collect/record.sh` (conda `rby1_client` + vendor `rby1-lerobot` 6d9c619 + 패치, `--dataset.fps=15`) 였다.

| 항목 | 수집 실제 | client 반영 |
|---|---|---|
| feature key | `right_arm_0` … (`.pos` 없음) | 실행 때 `action_features` 로 접미사 자동 |
| front 카메라 | ZED 왼쪽 눈 (`ZedLeftCameraConfig`, 2560×720@15 → 4:3 crop → 640×480) | `--zed /dev/v4l/by-id/usb-Technologies__Inc._ZED-video-index0` (번호가 바뀌므로 by-id) |
| left / right | D435i 215222079577 / 045322074647, 640×480@15, RGB | 기본값으로 넣음 |
| 준비 자세 | `move_to_ready_on_connect=true`, torso · head · 양팔 값은 `collect/env.sh` 의 `RBY1_*` 환경변수 | `move_to_ready_on_connect=True`, `RBY1_READY*` 없으면 시작 거부 |
| 왼팔 | 준비 자세 상수 (`[-10, 20, 5, -130, 0, 75, -80]°`) | `use_left_arm=True`, 매 step 상수 전송. 왼 그리퍼 key 는 보내지 않음 (현재값 유지) |
| state | follower 측정 position, 왼 그리퍼는 raw (뒤집기 전) | 측정 16D → `real_to_policy_state` (왼 그리퍼 `1 - x`) |
| action | leader arm joint (오른 wrist +90° offset 후 clip), 오른 그리퍼 trigger/1000 | policy 출력 그대로 (데이터와 같은 공간) |
| 팔 명령 | position, hold 600 s, min_time 5.0 → 0.07 (5 s ramp) | `move_to_start` 6 s 로 ramp 소진 |

- **`connect()` 는 전원 · servo · control manager · 그리퍼 homing · 준비 자세 이동을 한다.** `--dry-run` 이어도 여기까지는 로봇이 움직인다. policy 명령만 보내지 않는다.
- 로봇 파라미터 `joint_position_command.cutoff_frequency` 가 지금 3.0 (10/16 에는 5.0, 11/07 수집 때 값은 모름) [U].
- mock (vendor 규약 흉내) 로 SDM 서버에 붙여 확인 (12:50): env 없으면 거부, 준비 자세 connect → 시작 자세 6 s → 추론 8회 · 80 step, 보낸 key 15 개 (오른팔 7 · 왼팔 7 · 오른 그리퍼), 왕복 ~92 ms.

### 9.1 UPC 실행 (수집 env 그대로)

```bash
source ~/mk_dev/rby1/collect/env.sh          # RBY1_* 준비 자세, vendor rby1-lerobot PYTHONPATH
conda activate rby1_client
pip install msgpack "websockets>=11"         # rby1_client 에 없음 (사용자 승인 뒤). dm-tree 는 쓰지 않는다
export PYTHONPATH="$HOME/rby1_pi05/openpi-client/src:$PYTHONPATH"   # openpi-client 는 설치 대신 경로로
cd ~/rby1_pi05/upc_client
python ws_check.py --host <서버 주소> --port 8100
python pi05_client.py --host <서버 주소> --robot rby1-lerobot --dry-run --max-seconds 20
python pi05_client.py --host <서버 주소> --robot rby1-lerobot --slow 2 --exec-steps 10 --max-seconds 30
python pi05_client.py --host <서버 주소> --robot rby1-lerobot --exec-steps 10 --max-seconds 60
```

- `<서버 주소>`: 노트북 tunnel 이면 노트북 IP (UPC 보고: 192.168.50.233 은 12:4x 에 8100 timeout → tunnel · 방화벽 확인).
  UPC 는 인터넷이 된다 (wlan0). UPC 에 SDM SSH key 가 있으면 UPC 에서 직접 `ssh -N -L 8100:127.0.0.1:8100 <SDM>` 후 `--host 127.0.0.1` 도 된다.

### 9.2 시작 자세 = 학습 데이터 첫 frame **평균** (사용자 결정, 12:5x 수정)

- 앞 절들의 "중앙값" 은 평균으로 바꾼다. 오른팔 평균 `[-0.4689, -0.4055, -0.0560, -2.0791, -0.4063, 1.6336, 1.3018]` rad
  = `[-26.87, -23.23, -3.21, -119.12, -23.28, 93.60, 74.59]°`. 중앙값과의 차이는 joint 당 ≤ 0.054 rad [D].
- 로봇의 준비 자세 (connect 때 이동) 는 학습에서 뺀 ep000 의 시작 자세와 같다. 그래서 순서는:
  1. connect → 준비 자세
  2. **오른팔만 평균 시작 자세로 8 s 이동** (왼팔은 상수 유지, 그리퍼 열림)
  3. 도달 확인 (차이 > 0.05 rad 면 정지)
  4. policy 시작
- 2–3 은 policy 명령이 아닌 준비 동작이라 **`--dry-run` 에서도 한다**. dry-run 관측도 학습 분포 안의 자세에서 보려는 것이다.
  `--no-move-to-start` 로 끌 수 있다.
- 참고 [D]: episode 마다 시작 자세가 평균에서 joint max 기준 중앙 0.24 rad, 최대 0.60 rad 떨어져 있다. 평균 자세는 데이터의 한가운데지만, 어느 한 episode 의 시작과 같지는 않다.
- mock 확인 (12:55): 준비 자세 (평균에서 0.586 rad) → 8 s 이동 → 차이 0.000 → dry-run 추론 (첫 목표 jump 0.011–0.018 rad).

## 10. 첫 실물 시험 (2026-11-14 13:23–13:35 KST) [M: UPC 보고 · rollout 확인]

- 서버 ckpt `19999`, 노트북 tunnel (192.168.50.233:8100), UPC `.venv_infer` (rby1_client 기반, msgpack · websockets 만 추가).
- connect 때 vendor 가 `cutoff_frequency` 를 5 Hz 로 설정 → 수집과 같은 조건 (UPC 확인).

| 실행 | rc | 추론 | 왕복 median | step 제한 | 과제 |
|---|---|---|---|---|---|
| dry-run 20 s | 0 | 22 | 238 ms | 57 | — |
| `--slow 2` 30 s | 0 | 19 | 231 ms | 1 | 성공 (닫음 15.1 s → 놓음 27.2 s) |
| 정속 60 s | 130 (Ctrl-C 46.7 s) | 49 | 227 ms | 3 | 성공 (닫음 7.1 s → 놓음 14.3 s) |

- 시작 자세 도달 오차 0.000 rad, 첫 목표 jump 0.007–0.026 rad.
- chunk 경계 차이 median 0.016–0.024, max 0.055 rad.
- 정속 step 간 명령 변화 median 0.007, p95 0.033, max 0.050 rad.
- 왼팔 · 왼 그리퍼는 움직이지 않음.
- 놓은 뒤 15–19 s 에 시작 자세 근처로 복귀하고, 그 뒤 30 s 가까이 거의 정지했다.
- 그림: `outputs/2026-11-14_rby1_real_red_block/real_rollout_{commands,frames}.png`.

### 10.1 시험 뒤 고친 것 (UPC Claude 요청)

| 요청 | 반영 |
|---|---|
| 기록: policy 에 넣은 state · 원본 이미지가 없음 | 추론마다 `obs_state` (16D) · `obs_t` 를 rollout.npz 에, 원본 480×640 3장을 `frames_full/NNNN_<cam>.jpg` 로 (`--no-save-full-images` 로 끔) |
| 기록: q/g 가 명령값 | step 마다 `meas_q_right` · `meas_q_left` (rby1_sdk `get_state`, 카메라 없이) · `meas_grip_raw` (vendor gripper `get_positions`). vendor 내부 속성이라 실패하면 NaN, 경고 한 번 |
| 연속 영상 | `--video`: step 마다 카메라 최신 frame (`async_read`) 을 별도 thread 에서 `video_<cam>.mp4` 로 (queue 가 차면 버리고 수를 기록) |
| close 두 번 | 같은 객체면 한 번만 |
| 과제 뒤에도 계속 돎 | `--stop-after-release-s 6` (기본): 그리퍼를 닫았다 (< 0.5) 다시 연 (> 0.9) 뒤 6 s 면 정지, `stop_reason=released` |
| dry-run step 제한 57 건 | dry-run 에서는 기준점을 매 chunk 측정 자세로 (로봇이 안 움직여 `last_cmd_q` 와 벌어지던 문제) |
| 동기 추론 멈칫 (0.23 s / 0.67 s) | 보류. 필요하면 비동기 chunk 실행 (다음 chunk 를 미리 요청 · 겹치는 구간 정렬) 을 따로 구현 |

mock 확인 (13:42–13:43): A) 실서버 + vendor 흉내 robot `--video` → 실측 50 step NaN 0, 원본 이미지 15 장, mp4 3 개 × 50 frame (640×480), drop 0.
B) 실물 정속 chunk 49 개 재생 → 닫음 5.1 s → 엶 10.6 s → 6 s 뒤 `stop_reason=released`.

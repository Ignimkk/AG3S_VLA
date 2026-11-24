# UPC client 설치 · 실행

전체 구성과 시험 순서는 `../REAL_ROBOT_INFERENCE_KO.md` 에 있다.

## 1. 묶음 만들기 (SDM 또는 이 저장소가 있는 PC)

```bash
cd /mnt/dev/AG3S_VLA-rby1real
bash integration/rby1/real/make_upc_bundle.sh      # -> outputs/rby1_real_upc_bundle_<날짜>.tar.gz
```

묶음에 들어가는 것:
- `upc_client/`: 이 폴더
- `openpi-client/`: 이 저장소 fork 의 `third_party/openpi/packages/openpi-client`
  - 원본과 달리 첫 call (서버 JIT) 동안 websocket ping timeout 으로 끊기지 않게 고친 판이다.
  - 그래서 PyPI · GitHub 원본 대신 이것을 쓴다.

## 2. UPC 설치 (aarch64, GPU 없음)

**권장: 수집 때 쓴 env (rby1-lerobot 이 깔린 Python 3.12 env) 에 openpi-client 만 더한다.**

```bash
mkdir -p ~/rby1_pi05 && tar xzf rby1_real_upc_bundle_*.tar.gz -C ~/rby1_pi05 && cd ~/rby1_pi05
# (수집 env 활성화)
pip install --no-deps ./openpi-client                # lerobot 의 numpy 를 바꾸지 않도록 --no-deps
pip install msgpack "websockets>=11" dm-tree         # 없는 것만 설치됨
python -c "import openpi_client, lerobot_robot_rby1, rby1_sdk; print('ok')"
```

- `openpi-client` 의 `numpy<2` 제약은 패키지 메타데이터일 뿐이다. 실제로 쓰는 `msgpack_numpy` 와 `image_tools` 는 numpy 2 에서도 돈다 [E].
  - `ws_check.py` 가 통과하면 문제없는 것이다.
- 수집 env 가 없으면 rby1-lerobot README 순서대로 만든다:
  - Python ≥ 3.12
  - `lerobot[core_scripts]==0.7.0`
  - `rby1-sdk`
  - `pip install -e lerobot-robot-rby1`
  - 저장소에 든 aarch64 `pyrealsense2` wheel

**대안: rby1_sdk 만 있는 env** (`--robot rby1`). 이 경로는 그리퍼 driver 가 아직 비어 있어서 팔 dry-run 확인에만 쓴다.

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install ./openpi-client
```

- `pyrealsense2` 는 PyPI 에 aarch64 wheel 이 없다.
  - RainbowRobotics `rby1-lerobot` 저장소에 aarch64 wheel 이 들어 있다고 한다 (조사 결과, 직접 확인은 못 했다).
  - 수집 때 쓰던 env 에 이미 있으면 그대로 쓴다.

## 3. 실행

```bash
cd ~/rby1_pi05/upc_client
python ws_check.py --host <노트북 IP> --port 8100
python pi05_client.py --host <노트북 IP> --robot fake --max-seconds 10
python pi05_client.py --host <노트북 IP> --robot rby1-lerobot --dry-run --max-seconds 20 \
    --cam-front <front serial> --cam-left <left serial> --cam-right <right serial>
```

### 왼손 basket (`--profile basket_left`, 11-19 수집)

- SDM 서버: `RBY1_PROFILE=basket_left bash scripts/rby1/real_red_block.sh serve <STEP>`
- UPC: **수집 때와 같은 mirror 준비 자세** 로 env 를 연다 (`RBY1_POSE_PROFILE=mirror` 로 수집했다).
  - 그 뒤 `--profile basket_left` 로 실행한다.
  - 처음에는 `--dry-run` 으로 돌려, 로그의 `first-target jump` · `idle (반대쪽) drift` 가 작은지 본다.
- 동작:
  - 왼팔 · 왼 그리퍼를 움직인다.
  - 오른팔은 준비 자세에 두고, 오른 그리퍼는 열림 (1.0) 으로 둔다.
  - 시작 자세는 데이터 60 ep 첫 frame 평균이다 (준비 자세와 최대 8.6° 차이 → `move_to_start` 가 옮긴다).
- 왼 그리퍼 값은 수집 원본과 같은 규약이다 (1 = 열림). 그래서 뒤집지 않고 보낸다.
- 아직 안 되는 것: `--robot rby1`.
- `--ag3s shadow|on` (2026-11-20): SDM 에서 AG3S 서버 (8200) 와 bridge (8201) 를 띄우고, client 는 8201 로 붙는다.
  - 서버: `RBY1_PROFILE=basket_left bash scripts/rby1/real_ag3s_serve.sh shadow` (또는 `on`). ckpt `basket_left_v1/11999`,
    실물 그리퍼 쥠 판정 · close-seed · no-target-certify 가 profile 기본이다.
  - bridge: `bridge_proxy.py --upstream-port 8200 --port 8201 --manipulators left --head-lr-check`.
    `--manipulators left` 가 없으면 잡을 컵이 장애물이 되어 잡기 chunk 가 HOLD 된다.
  - client 는 `--exec-steps 8` (서버가 인증하는 행은 8 개뿐).
  - full fine-tune 판 (11-21): 서버만 바뀐다. client · bridge 는 그대로다 (`--profile basket_left`).
    - 기본 서버: `RBY1_PROFILE=basket_left_full bash scripts/rby1/real_red_block.sh serve <STEP>`
    - AG3S 서버: `RBY1_PROFILE=basket_left_full RBY1_AG3S_CKPT=<…/basket_left_full_v1/<STEP>> bash scripts/rby1/real_ag3s_serve.sh shadow`
- `--gripper-settle-wait-s 1.5` (2026-11-21, 기본 0 = 끔, **권장**): chunk 실행 끝에 그리퍼가 움직이는 중이면 멈춘 뒤에 다음 관측을 찍는다.
  - 근거: 11-20 시험에서 닫히는 도중 (개도 0.46–0.85) 에 관측을 찍은 8 회 중 7 회가 실패했다. 정책이 그 개도 근처 (0.6–0.94) 부터 명령해 쥔 컵을 놓는다.
  - 기다리는 동안 팔 명령은 보내지 않는다 (추론을 기다릴 때와 같다). 기다린 시간은 `summary.json` 의 `gripper_settle_waits` 에 남는다.
- `--gripper-latch` (기본 off): 닫은 뒤의 '덜 닫힘' 명령 (0.1–0.45) 을 0 으로 바꾼다. 위 대기와 함께 써도 된다.
  - 근거 · 한계: `outputs/2026-11-20_rby1_real_basket_left_ag3s/README.md` §7–11 (손은 막지만, 든 컵 · 팔은 아직 못 막는다).

```bash
python pi05_client.py --host <노트북 IP> --port 8100 --profile basket_left --robot rby1-lerobot --dry-run --max-seconds 20
python pi05_client.py --host <노트북 IP> --port 8100 --profile basket_left --robot rby1-lerobot --slow 2 --exec-steps 10 --max-seconds 60
# AG3S (SDM 서버 8200 + bridge 8201): 먼저 shadow 로 판정만 기록, 그다음 on
python pi05_client.py --host <노트북 IP> --port 8201 --profile basket_left --robot rby1-lerobot --ag3s shadow --slow 2 --exec-steps 8 --max-seconds 60
python pi05_client.py --host <노트북 IP> --port 8201 --profile basket_left --robot rby1-lerobot --ag3s on --slow 2 --exec-steps 8 --max-seconds 60
# 11-21 권장 (기본 서버 · AG3S 를 같은 조건으로): 그리퍼 대기 · 이진화를 켜고, slow 2 · exec 8, AG3S 는 chunk 마다 1.4 s 쉬므로 90 s
python pi05_client.py --host <노트북 IP> --port 8100 --profile basket_left --robot rby1-lerobot --slow 2 --exec-steps 8 --gripper-settle-wait-s 1.5 --gripper-latch --max-seconds 90
python pi05_client.py --host <노트북 IP> --port 8201 --profile basket_left --robot rby1-lerobot --ag3s shadow --slow 2 --exec-steps 8 --gripper-settle-wait-s 1.5 --gripper-latch --max-seconds 90
```

## 4. 파일

| 파일 | 내용 |
|---|---|
| `rby1_real_spec.py` | 16-D 순서 · 상수 · 시작 자세 · prompt (데이터에서 확인한 값) |
| `ws_check.py` | 서버 연결 · latency 점검 (로봇 없음) |
| `pi05_client.py` | 관측 → 추론 → chunk 실행 loop, 안전 검사, 기록 (`--robot fake` / `rby1`) |
| `robot_io_rby1.py` | `Rby1Lerobot` (권장: rby1-lerobot Rby1 class, profile 의 움직이는 팔 (오른팔 또는 basket_left 의 왼팔) · 그리퍼 · RealSense 3대) · `Rby1RightArm` (rby1_sdk 직접, 그리퍼 미완) |

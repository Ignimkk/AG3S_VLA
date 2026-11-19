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
- 아직 안 되는 것: `--ag3s` (SDM bridge · 손 모델이 오른손 기준), `--robot rby1`.

```bash
python pi05_client.py --host <노트북 IP> --port 8100 --profile basket_left --robot rby1-lerobot --dry-run --max-seconds 20
python pi05_client.py --host <노트북 IP> --port 8100 --profile basket_left --robot rby1-lerobot --slow 2 --exec-steps 10 --max-seconds 60
```

## 4. 파일

| 파일 | 내용 |
|---|---|
| `rby1_real_spec.py` | 16-D 순서 · 상수 · 시작 자세 · prompt (데이터에서 확인한 값) |
| `ws_check.py` | 서버 연결 · latency 점검 (로봇 없음) |
| `pi05_client.py` | 관측 → 추론 → chunk 실행 loop, 안전 검사, 기록 (`--robot fake` / `rby1`) |
| `robot_io_rby1.py` | `Rby1Lerobot` (권장: rby1-lerobot Rby1 class, profile 의 움직이는 팔 (오른팔 또는 basket_left 의 왼팔) · 그리퍼 · RealSense 3대) · `Rby1RightArm` (rby1_sdk 직접, 그리퍼 미완) |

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

## 4. 파일

| 파일 | 내용 |
|---|---|
| `rby1_real_spec.py` | 16-D 순서 · 상수 · 시작 자세 · prompt (데이터에서 확인한 값) |
| `ws_check.py` | 서버 연결 · latency 점검 (로봇 없음) |
| `pi05_client.py` | 관측 → 추론 → chunk 실행 loop, 안전 검사, 기록 (`--robot fake` / `rby1`) |
| `robot_io_rby1.py` | `Rby1Lerobot` (권장: rby1-lerobot Rby1 class, 오른팔 · 그리퍼 · RealSense 3대) · `Rby1RightArm` (rby1_sdk 직접, 그리퍼 미완) |

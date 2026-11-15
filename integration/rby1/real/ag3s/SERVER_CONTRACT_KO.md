# 실물 RB-Y1 AG3S 서버 — 실행 방법과 관측 · 응답 계약 (S2, 첫 live 시험용)

> 작성: sdm-rby1real sub-agent, 2026-11-15 20:5x KST (`date` 로 확인). 경로는 worktree `/mnt/dev/AG3S_VLA-rby1real` 기준이다.
> 표기: [C] 코드에서 읽음 (file:line) · [V] 이 문서를 쓰면서 CPU 로 실행해 확인함 · [E] 추정 (실측 필요).
> 정본: 키 · 형식은 `AG3S/trajopt/wire.py`, 서버 인자는 `AG3S/trajopt/serve_safe.py`. 이 문서는 그 둘을 실물 RB-Y1 관점에서 묶은 것이다.
> 구성 근거: P0m = `AG3S/ag3s/docs/handoff/P0_FINAL_CONFIG_FOR_BENCHMARK_20261103_KO.md` §2 명령줄 + `--subtask-from-latch`. 계획은 `integration/rby1/real/AG3S_ON_REAL_RBY1_PLAN_KO.md` §4.

## 0. 요약

| 항목 | 값 |
|---|---|
| 실행 | `bash scripts/rby1/real_ag3s_serve.sh [shadow\|on]` (기본 shadow). `--print` 는 명령만 출력, 아무것도 시작하지 않는다 |
| 서버 | `AG3S/trajopt/serve_safe.py --robot rby1` (기본값), port **8200**, tmux `rby1_real_ag3s` |
| 연결 | UPC client → `bridge_proxy.py` (8201, `raw/*` → `ag3s/*`) → serve_safe (8200) |
| Python | `/mnt/dev/AG3S_VLA/.venv-openpi-live/bin/python`. 이 venv 에 cuRobo 0.8 · torch 2.7.1 · mujoco 3.11 이 함께 있다 [V]. V11AB 서버도 이 venv 를 쓴다 (`scripts/benchmark/v11ab/env.sh:7`). `scripts/setup/env.sh` 의 PYTHONPATH 가 worktree 의 `AG3S` · `third_party/openpi/src` 를 먼저 읽는다 |
| GPU | `scripts/setup/gpu_lock.py exclusive --est-gib 30`. TrajOpt 의 SQP time budget 이 loop 안에 있으므로 exclusive 를 쓴다 (gpu_lock.py:4-7). **다른 holder 가 있으면 끝날 때까지 기다린다.** 11-15 20:5x 기준 port 8100 의 plain policy 서버 (shared, `rby1-real-serve`) 가 lock 을 잡고 있다 [V `gpu_lock.py status`] → AG3S 서버를 띄우기 전에 그 서버를 끈다 |
| 구성 | P0m 과 flag · 값이 모두 같다 [V]. 더한 것은 실물용 8 개뿐이다: `--default-prompt` · `--port` · `--run-dir` · `--record-constraints` · `--noun-rule libero` · `--self-filter-hand-capsules` · `--self-filter-hand-fingers left` · `--shadow`(shadow 모드만) |
| **bridge 에 꼭 필요한 것** | `ag3s/active_manipulators = ["right"]`. 지금 `bridge_proxy.py` 머리말은 `()` 다. **빈 목록이면 어느 손도 target 에 닿을 권한이 없다.** 그러면 block 이 장애물이 되어 잡으러 가는 chunk 가 `collision` 으로 HOLD 된다 (§4.6) |
| **client 에 꼭 필요한 것** | chunk 마다 실행하는 step 을 **8 이하**로 한다 (`--exec-steps 8`). 서버가 인증하는 것은 `execution_length = 8` 행뿐이다. 9-16 행은 look-ahead 일 뿐 인증되지 않는다 [V, §6.3] |

### 실행 명령 (shadow 모드)

`bash scripts/rby1/real_ag3s_serve.sh --print` 의 출력이다 (run 이름의 시각과 commit 은 실행할 때마다 바뀐다):

```
/mnt/dev/AG3S_VLA/.venv-openpi-live/bin/python scripts/setup/gpu_lock.py exclusive --est-gib 30 --tag rby1-real-ag3s-shadow --wait-max-s 0 -- \
 env -u AG3S_RUN_DIR /mnt/dev/AG3S_VLA/.venv-openpi-live/bin/python -m AG3S.trajopt.serve_safe \
 --config pi05_rby1_real_red_block_16d_lora \
 --checkpoint /mnt/dev/AG3S_VLA-storage/results/benchmark/20261114T034049+0900_11371da93b13_rby1real-red-block-v1-sdm/checkpoints/pi05_rby1_real_red_block_16d_lora/red_block_v1/19999 \
 --model-xml /mnt/dev/AG3S_VLA-rby1real/robots/rby1/description/models/rby1a/mujoco/model_transport.xml \
 --port 8200 --default-prompt 'Pick up the red block and place it in the basket' \
 --run-dir <KST>_<commit>_rby1real-ag3s-shadow-sdm --record-constraints constraints \
 --esdf-backend curobo --voxel 0.020 --fine-voxel 0.005 --tsdf-voxel 0.005 --esdf-margin 0 --links gripper \
 --target-field-policy exclude-authorized --target-permission-strict --no-self-collision \
 --capsule-radius-scale 0.05 --sphere-spacing 0.4 --max-spheres-per-capsule 32 --finger-cover both --palm-shell on --palm-shell-margin 5 \
 --held-body-cover --held-cover-cap-mm 10 --supported-max-bottom-mm 60 \
 --roi-carve --roi-carve-footprint --roi-carve-footprint-pad-px 0 --roi-carve-footprint-robot ignore --roi-carve-device cuda \
 --self-filter-hand-capsules /mnt/dev/AG3S_VLA-rby1real/integration/rby1/real/calib/results/hand_capsules_v1.json --self-filter-hand-fingers left \
 --attention-source noun_target:L10H7 --noun-rule libero \
 --attention-split-radius-mm 12 --attention-split-ratio-source raw --attention-split-partition --split-supersedes-anchor \
 --target-exclusion ball-owned --owned-max-dist-voxels 3 \
 --target-extent attention-surface --surface-no-ball --attention-surface-device cuda \
 --surface-target-check overlap --surface-keep-last --surface-grasp-hold --surface-hull-fill --surface-contact-allowance-mm 10 \
 --subtask-from-latch --closing-keep-geometry --latched-identity-hold --held-slip-detach --kept-geometry-follow --placed-no-seed-certify \
 --plan-horizon 16 --lookahead obstacles --lookahead-gate-mm 20 --qp-eps 1e-4 --to-fast-eval --esdf-host-mirror --blas-threads 1 \
 --obstacle-margin 0.010 --neighbour-contact-mm 20 --neighbour-palm-contact-mm 10 --wrist-track-scale 0.1 \
 --w-deflection-rate 20 --deflection-rate-after-grasp --continuity-after-grasp --hold-follow-to 3 --shadow
```

`on` 모드는 마지막 `--shadow` 만 없다. 환경 변수로 바꿀 수 있는 값은 스크립트 머리말에 있다: `AG3S_SERVE_PORT` · `AG3S_EST_GIB` · `RBY1_AG3S_CKPT` · `RBY1_AG3S_ATTN` · `RBY1_AG3S_PROMPT` · `RBY1_AG3S_RUN_NAME` · `AG3S_GPU_WAIT_MAX_S`.

---

## 1. flag 와 이유

P0m 과 다르거나 새로 더한 것만 적는다. 나머지 flag 의 뜻은 P0 문서 §1 의 표와 같다.

| flag | 이유 |
|---|---|
| `--config pi05_rby1_real_red_block_16d_lora` | 실물 red block 16D LoRA (`third_party/openpi/src/openpi/training/config.py:1191`). `pi05=True` · `action_horizon=50` · `max_token_len=200` [V] |
| `--checkpoint …/red_block_v1/19999` | step 디렉터리다 (`params/` · `assets/` 를 담는다). `real_red_block.sh serve` 가 `--policy.dir` 에 주는 것과 같은 경로다 (real_red_block.sh:235-244). 서버는 이 checkpoint 를 두 번 올린다: 정책 하나, attention 추출용 하나 (serve_safe.py `main`, `load_attention_model`) |
| `--model-xml …/mujoco/model_transport.xml` | §3.1 |
| `--port 8200` | bridge 의 upstream (`bridge_proxy.py --upstream-port 8200`) |
| `--default-prompt` | 요청에 prompt 가 없을 때 쓴다. 학습 prompt 그대로 |
| `--run-dir <…>-sdm` · `--record-constraints constraints` | `results/benchmark/<run>/` 에 log · manifest · chunk 마다의 진단 npz (attention · grounding · ESDF · 제약 여유) 가 남는다. 사후 offline 분석 (P4) 에 필요하다. 기록 npz 쓰기는 응답 경로 밖 thread 에서 돈다 (serve_safe.py `ConstraintRecordWriter(background=True)`) |
| `--attention-source noun_target:L10H7` | P0m 셀이다. **옛 RB-Y1 16D checkpoint 에서 고른 head 라 새 checkpoint 에서는 검증되지 않았다** (계획서 G8, P5). `RBY1_AG3S_ATTN` 으로 바꿀 수 있다 (예: 서빙 기본 `action:last:L8H2`, T61 선택 `action:mean:L10H7`) |
| **`--noun-rule libero`** (새 flag) | **이것이 없으면 `noun_target` 은 이 prompt 에서 동작하지 않는다.** 기본 명사 규칙 (fruit) 은 과일 이름만 찾는다 (`t49_noun_query_core.py:47` `FRUITS`, `attention_source.py:218-228`). 그래서 "red block" 에서는 `noun_ok=False` 가 되고, attention 이 비고, AG3S 는 target 없이 돈다 (`attention_policy.py:255-262`). libero 규칙은 head word `block` (prefix row 775) 과 destination `basket` (row 781) 을 찾는다 [V, §7] |
| **`--self-filter-hand-capsules hand_capsules_v1.json`** (새 flag) | §3.2. 실물 손 (custom bracket · 손목 카메라 · 왼손 긴 손가락) 이 장애물로 새지 않게 한다. self-filter 에만 쓰고 제약 모델은 바꾸지 않는다 |
| **`--self-filter-hand-fingers left`** (새 flag) | JSON 의 `fingers` 원기둥 (점으로 맞춘 것이 아니라 손가락 구간을 덮는 r 60 mm 원기둥) 은 왼손에만 넣는다. 오른손 (쥐는 손) 에 넣으면 손가락 사이의 block 점이 지워진다. 그래도 남는 위험은 §8 R3 |
| `--shadow` (shadow 모드만) | 응답에 `shadow=true` 를 싣고, 서버의 다음 chunk 연속성 · warm-start 기준을 reference (정책 원본) 로 둔다 (`safe_policy.py:925` `self._previous_chunk = chunk if self.shadow else refined`). client 가 `actions_reference` 를 실행할 때 서버도 그렇게 알아야 한다. AG3S · ESDF · SQP · 판정은 그대로 다 돈다 (serve_safe.py `--shadow` help) |

**뺀 것과 그대로 둔 것:** HSR6 probe · HSR5 · G1 · A4 · multi-seed 는 P0m 에도 없다. `--neighbour-contact-mm 20` · `--neighbour-palm-contact-mm 10` 은 P0m 의 MuJoCo 데모 값이라 그대로 두었다. benchmark profile D1 은 이 둘을 끈다 (P0 §6). 실물에서 이웃 물체가 없으면 영향이 없다. `--static-geometry none` (기본) 이라 탁자 평면을 해석적으로 넣지 않고 depth 로만 본다.

**3 단계 gate:** `--subtask-from-latch` 로 label 은 grasp latch 가 정한다 (P0m). gate 자체는 서버 기본 on 이다 [V `resolve_subtask_gate` → True]. 옛 `kv_L4_v1` probe 는 여전히 올라가지만 label 출처가 아니다.

---

## 2. 서버가 하는 일의 순서 (실물 관점) [C]

1. `strip_request` 가 `ag3s/` 키를 떼어 낸다. 정책은 접두 키를 보지 않는다 (wire.py:591-600).
2. 정책 (π0.5) 이 `[50, 16]` chunk 를 낸다. 두 번째 checkpoint copy 가 같은 prefix 에서 attention 을 뽑는다 (`--attention-source`).
3. `unpack_camera_observations` (wire.py:602-631) 가 카메라마다 depth · K · `T_base_cam` · `robot_state` · stamp 를 읽는다. **서버는 MuJoCo 카메라 장착값을 쓰지 않는다.** `CAMERA_MOUNTS` 에서는 camera id 만 가져오고, `T_base_cam` 은 요청 값을 그대로 쓴다 (wire.py:617-626).
4. AG3S: self-filter (§3.2) → 역투영 → TSDF/ESDF (cuRobo) → target (attention surface) → target-free 층.
5. TrajOpt (`execution_length=8`, 계획 16 행) → 판정 (`safe` · `verdict_reasons`) → 응답.

---

## 3. 로봇 모델

### 3.1 `--model-xml` 선택: `robots/rby1/description/models/rby1a/mujoco/model_transport.xml`

- **XML 은 로봇 모델을 만드는 데만 쓴다.** 서버는 시뮬레이션을 돌리지 않는다 (serve_safe.py `build_ag3s` docstring). XML 에 든 장면 물체 (상자 · 과일) 는 서버 판정에 들어가지 않는다. 단 `--static-geometry auto` 를 주면 들어가는데, 이 구성은 그 flag 를 주지 않는다.
- P0 · T39-T41 · V11AB 서버가 이 파일을 썼다 (P0 §2, `scripts/benchmark/v11ab/env.sh:9`). 그래서 제약 구 모델 · joint position 범위 (`--limits-source model_xml` 기본) 가 P0m 측정 때와 같다.
- 로봇 본체는 `rby1.xml` 하나를 include 한다 (model_transport.xml:15). `model.xml` 도 같은 로봇이다. 다른 점은 solver 옵션 (impratio) 과 장면뿐이다 (model_transport.xml:1-9).
- 경로는 절대 경로로 준다. 상대 경로로 `mujoco.MjModel.from_xml_path` 를 부르면 mesh 경로를 못 찾는다 [V]. serve_safe 는 `.resolve()` 를 한다.

### 3.2 self-filter (전신, 로봇 점 지우기)

| 부분 | 출처 | 실물과 맞나 |
|---|---|---|
| torso · 팔 link 0-5 | 저장소 URDF capsule (`RBY1_URDF` = `robots/rby1/description/models/rby1a/urdf/model.urdf`) | 로봇 export URDF 와 FK 가 같다 (torso · `link_*_arm_6` 0.0 mm, calib v4 `urdf_check_2026-11-14`). 관절값은 요청의 `robot_state` 로 들어온다 → **torso 고정값 `[0,45,-90,55,0,0]°` 은 bridge 가 joints24 에서 그대로 싣는다.** 서버 쪽에서 고칠 것이 없다 |
| 손목 · 손 · 손가락 · base | MJCF mesh 로 맞춘 capsule (`gap_filling_capsules` · `self_filter_covering_capsules`, mujoco_source.py:510-515, 635-650) | **실물과 다르다** (bracket · 손목 카메라 위치 · 왼손 손가락) |
| **+ 실물 손 capsule** (새 flag) | `hand_capsules_v1.json`, `link_*_arm_6` frame, margin 10 mm 포함. 오른손 4 개 (`fingers` 제외) · 왼손 5 개 | 사진 · stereo 로 측정한 값. v1 coverage 오른손 98.5 % · 왼손 99.1 % (JSON) |
| head | 고정 관절 (`fixed_joint_values`, grounding_report.py:95) | **self-filter 에 head link 의 구가 하나도 없다** [V: link 별 구 개수 표에 `link_head_*` 없음]. 그래서 head 자세 (실물 `[0,-40]°`, MuJoCo qpos0 `[0,0]`) 와 URDF 의 `link_head_2` 60 mm 차이는 self-filter 결과를 바꾸지 않는다. head 카메라 pose 는 calibration `T_base_headcam_left_eye` 로 요청에 들어온다 (bridge). 서버 쪽 조치는 필요 없다 |

구 개수 [V]: 기본 587 → 실물 손 추가 620 (+33: `link_left_arm_6` 5 capsule, `link_right_arm_6` 4 capsule). 기본 모델의 앞 587 구는 순서와 link 가 그대로다. 추가 구는 맨 뒤에 붙는다.

**MuJoCo 손과 실물 손의 차이** (`link_right_arm_6` frame, mm) [V]:

| | z 최저 (손끝) | x 범위 | y 범위 | 손목 카메라 |
|---|---|---|---|---|
| MuJoCo 오른손 (mesh 꼭짓점) | −289 | −64 … 64 | −46 … 85 | `d435i_body_r` (+y 쪽) |
| 실물 오른손 (측정 bbox, JSON) | −268 | −92 … 52 | −118 … 78 | (−40, −84, −168) → **−y 쪽** |
| 로봇 export URDF 손끝 (계산) | ≈ −262 (`ee` −126.1 + finger −75 + 손가락 길이 61) | | | |

→ 실물 오른손 손끝은 로봇 URDF 의 손끝과 맞다. MuJoCo 손끝은 그보다 약 21-27 mm 더 길다. 손목 카메라와 bracket 은 MuJoCo 와 반대편에 있다. 그래서 MJCF 덮개만으로는 실물 bracket · 카메라가 self-filter 밖에 남는다 → 실물 capsule 이 필요하다.

### 3.3 제약 모델 (TrajOpt 가 보는 구)

- `--links gripper` = 양손 손바닥 + 손가락 4. 구는 **MJCF 손 mesh** 에서 온다 (finger cover · palm shell). 구 개수 [V]: 606 개 = `ee_left`/`ee_right` 각 191, `ee_finger_*` 각 56.
- **실물 측정값으로 바꾸지 않았다** (기본 = P0m 그대로). 이유:
  1. 측정 capsule 은 r 46-85 mm 에 margin 10 mm 를 더한 거친 덮개다. 이것을 쥐는 손의 제약에 쓰면 손이 block 에 다가갈 수 없다.
  2. 접촉 권한 (`DEFAULT_CONTACT_LINKS`, config.py:1201-1204) 은 `ee_right` · `ee_finger_r*` 이름에 걸려 있다. 손 모양을 `link_right_arm_6` capsule 로 바꾸면 권한이 끊긴다.
- 그 결과 남는 차이:
  - 오른손 모델 손끝이 실물보다 약 2-3 cm 길다. 아래쪽 장애물에는 보수적으로 작용한다. 그러나 손바닥 site 와 target 사이 거리로 여는 창 (60 · 80 · 150 mm) 과 latch 의 reach 0.12 m 은 그만큼 어긋난다 [E].
  - 실물 bracket · 카메라는 제약에 없다. P0m 에서도 손목은 제약 밖이다 (`--links gripper`).
- 경고: 서버 시작 로그는 "THIS SPHERE MODEL DOES NOT COVER THE ROBOT" 를 찍는다. 손바닥 구는 6.2 mm 인데 URDF capsule 을 덮으려면 33.5 mm 가 필요하다는 뜻이다 [V]. 이것은 P0m 의 알려진 상태다 (P0 §5-2). 실물 때문에 생긴 것이 아니다.
- 왼손: 정지 자세에서 모델 손 최저점은 탁자보다 66 mm 위다. 실물 긴 손가락 capsule 까지 넣어도 72 mm 위다 [V: torso 고정 · 왼팔 hold FK, `table_z_m` 0.716 은 calib v4]. 왼손 행이 탁자 때문에 위반될 일은 없다. 왼팔은 client 가 실행하지 않으므로 TrajOpt 가 왼팔 행을 고쳐도 로봇에는 반영되지 않는다.
- head · torso: TrajOpt 결정 변수는 양팔 14 관절이다. torso 는 `robot_state` 값에 고정된다. gripper 는 그대로 통과한다 (계획서 §1, types.py).

### 3.4 joint 범위 · TCP

- position 범위는 `--model-xml` 의 `jnt_range` 에서 온다 (`--limits-source model_xml` 기본, serve_safe.py `--limits-source` help). 로봇 export URDF 의 범위와 같은지는 비교하지 않았다 [E]. 첫 행 anchor `|Q0 − q_now| ≤ v_max·dt` 는 15 Hz 기준이다 (trajopt/config.py:43, 116).
- 손바닥 site · TCP 는 MJCF 손 기준이다. 실물 `ee_*` 는 저장소 URDF 와 28.7 mm 다르다 (§3.2 표, calib v4).

---

## 4. 요청 계약 (`ag3s/*`, `--robot rby1`)

### 4.1 키 [C wire.py:13-31, `pack_request` wire.py:449-510]

| 키 | 형식 | 실물에서 |
|---|---|---|
| `ag3s/cameras` | list[str], 순서 = 나머지 배열의 순서 | `["zed_left", "wrist_cam_l", "wrist_cam_r"]` (`wire.DEFAULT_CAMERAS`, wire.py:414). head 자세가 calibration 자세에서 벗어나면 bridge 가 `zed_left` 를 뺀다 |
| `ag3s/depth/<cam>` | (H, W) **uint16 mm**. 0 = 없음 | 서버: `depth_mm / 1000` → m (wire.py:446, 622). 유효 범위 z ∈ [0.05, 3.0] m (config.py:909-910, reconstruction.py:88-89), 반경 ≤ `--range-max` 2.0 m (기본) |
| `ag3s/K/<cam>` | (3, 3) float64, **그 depth 영상의 화소** 기준 pinhole | 왜곡을 고려하지 않는다: `X=(u−cx)·z/fx, Y=(v−cy)·z/fy, Z=z`. u = 열, v = 행 (아래로 증가) (reconstruction.py:95-98). 왜곡이 있는 영상은 bridge 가 먼저 풀어야 한다 |
| `ag3s/T_base_cam/<cam>` | (4, 4) float64, camera → **URDF `base` link** | §4.3 |
| `ag3s/robot_state/<cam>` | (20,) float64 rad | §4.4 |
| `ag3s/stamp/<cam>` | float 초, 단조시계 | §4.5 |
| `ag3s/render_stamp/<cam>` | float, 진단용 | 판정에 쓰지 않는다 |
| `ag3s/stamp_mode` | `sim_frozen` \| `render_end` (wire.py:332) | 실물은 **`render_end`** (카메라마다 실제 촬영 시각) |
| `ag3s/phase` | str (`transit` · `approach` · `pre_grasp` · `grasp`, types.py:30-41) | `approach` (P0m client `--safe-phase approach`) |
| `ag3s/active_manipulators` | list[str] (`left` · `right`) | **`["right"]`** (§4.6) |
| `ag3s/reset` | bool | episode 첫 요청에 True. SEAM · AG3S · TO 상태와 warm-start 를 버린다 (wire.py:25) |
| `ag3s/seq` | int | 응답 `seq` 에 그대로 돌아온다. 다르면 오래된 응답이다 |
| `ag3s/exec_feedback` | dict (wire.py:49-66, `make_exec_feedback` wire.py:824-868) | §4.7 |
| `ag3s/policy_seed` | 선택 int | 쓰지 않는다 |

### 4.2 카메라 · 영상 크기 · 화면 맞춤

| AG3S camera | 정책 키 | AG3S CameraID | 정책 token 구간 |
|---|---|---|---|
| `zed_left` | `cam_high` | `head` | prefix 0-256 |
| `wrist_cam_l` | `cam_left_wrist` | `left_wrist` | 256-512 |
| `wrist_cam_r` | `cam_right_wrist` | `right_wrist` | 512-768 |

(`policy_record.py:43-47` `CAMERA_BINDINGS`; attention 은 카메라마다 16×16 grid, `ATTENTION_GRID`.)

- **attention grid 는 depth 영상 크기로 늘려서 화소에 붙는다** (`attention_lifting.py:216-217` `GridAttentionAdapter.to_pixel_map` → `_resample(grid, out_hw)`). 그래서 depth 영상은 정책이 본 224×224 영상과 **같은 화면 비율 · 같은 framing** 이어야 한다. 크기는 달라도 된다.
  - 시뮬레이션: 정책 영상은 4:3 을 224×224 로 늘인 것이다 (padding 없음). depth 는 640×480 이다 → 그대로 맞는다.
  - 실물: UPC client 는 640×480 → `resize_with_pad` 224×224 다 (letterbox, 위아래 28 px; `pi05_client.py:168`). 학습 때 openpi `ResizeImages` 도 resize_with_pad 다. → **depth 를 640×640 canvas (위아래 80 px = 0) 에 놓고 K 의 cy 에 80 을 더해야** 화소가 맞는다. `obs_bridge.py` 의 기본 (`letterbox=True`, `letterbox_K`) 이 이렇게 한다.
- head: ZED 왼쪽 눈 1280×720 → x∈[160,1120) crop → ×2/3 = 640×480 (calib v4 `head_intrinsics.policy_crop_640x480`, K fx=fy=467.36, cx=300.63, cy=238.37). 정책 영상은 왜곡이 있다 (k1 −0.17). depth 는 bridge 가 왜곡 없는 pinhole 로 옮긴다. 그 대가로 attention 은 영상 가장자리에서 왜곡만큼 어긋난다 (`obs_bridge.distortion_shift_px`).
- wrist: D435i depth 를 color 에 align 한 640×480, 공장 K (calib v4 `wrist_intrinsics`). 깊이 척도는 `depth_raw × depth_scale × wrist_depth_scale[side]` 다 (오른 0.9941 · 왼 1.0172).

### 4.3 `T_base_cam` 규약 (가장 중요)

- **camera frame 은 OpenCV 축이다: x 오른쪽, y 아래, z 앞.**
  - MuJoCo client 는 MuJoCo camera (−z 앞, +y 위) 에 `diag(1, −1, −1)` 를 곱해 OpenCV 로 바꾼 뒤 보낸다 (`mujoco_source.py:241-250`).
  - 서버의 역투영 (`reconstruction.py:95-111`) 과 ESDF projection 도 OpenCV pinhole 을 가정한다.
  - OpenGL/MuJoCo 축 그대로 보내면 점군이 카메라 뒤 · 위아래가 뒤집힌 곳에 놓인다. 서버는 이것을 잡아내지 못한다.
- **base frame = URDF root link `base`** (model.urdf:6). MuJoCo client 도 `inv(body_pose("base")) @ T_world_cam` 이다. `link_torso_5` 가 아니다.
- calibration v4 는 `base_frame` = URDF `base` · `camera_convention` = OpenCV 다 (calib JSON). 그래서 변환 없이 쓴다:
  - head: `T_base_cam = T_base_headcam_left_eye` (head · torso 고정 자세에서만 유효)
  - wrist: `T_base_cam = FK(q)[link_*_arm_6] @ T_link_*_arm_6_cam`
- 서버는 `T_base_cam` 을 FK 로 다시 풀지 않는다 (wire.py:624-626). 촬영 순간의 값을 client · bridge 가 책임진다.

### 4.4 `robot_state`

- 길이 20, 순서 `DEFAULT_RBY1_JOINTS` = `torso_0..5, right_arm_0..6, left_arm_0..6`, rad (`urdf_sphere_chain.py:505-509`). wheel · head · gripper 는 없다.
- 실물 SDK joints24 순서는 `right_wheel, left_wheel, torso_0..5, right_arm_0..6, left_arm_0..6, head_0, head_1` 이다 (`obs_bridge.py` `JOINTS24_SDK`). 20 관절은 index 2-21 이다.
- 이 값은 self-filter FK · TrajOpt `q_now` · 손바닥-target 거리 창에 모두 쓰인다 (`safe_policy.py:1351-1442`, `newest.robot_state`). 카메라마다 그 촬영 순간의 값이 원칙이다. 실물 bridge 는 한 번 읽은 값을 세 카메라에 같이 싣는다.
- 저장소 URDF 와 로봇 URDF 는 어깨 20° 를 다르게 적지만 FK 는 같다 (repo `right_arm_0` rpy −0.349 · `right_arm_1` +0.349 가 서로 상쇄, calib v4). 그래서 SDK 관절값을 그대로 쓴다.

### 4.5 stamp 와 신선도 검사

- 실물은 `stamp_mode="render_end"` 이고 `stamp/<cam>` 에 카메라마다 frame 을 받은 단조시계 시각을 싣는다.
- 서버 검사 (`multiview.py:255-305`, `TimingConfig` config.py:2391-2393, 기본 각 100 ms). 셋 중 하나라도 걸리면 그 frame 의 validity 가 `DEGRADED` 가 된다:
  - 가장 늦은 카메라보다 100 ms 넘게 뒤진 카메라 (`camera_transform_stale`)
  - 카메라 사이 skew > 100 ms (`camera_skew`)
  - image 와 state 의 차 > 100 ms (`camera_state_stale`)
- certified 는 `VALID` 일 때만이다 (types.py:196). 그래서 DEGRADED 는 `uncertified` HOLD 로 이어질 가능성이 높다 [C+E].
- **실물의 카메라 사이 skew 를 bridge 기록 (`stamp_skew_ms`) 으로 먼저 본다.** `state_timestamp` 는 wire 에 없어 `timestamp` 와 같다고 본다 (types.py:416, 444). 그래서 state age 는 늘 0 이다. 그러나 실제 관절과 영상 사이 지연은 검사되지 않는다 (bridge `robot_minus_cam_ms` 로 본다).

### 4.6 `phase` · `active_manipulators`

- 서버는 `scene["active_manipulators"]` 를 그대로 읽는다 (`safe_policy.py:1311`). 권한 link = `contact.links_for(manipulator)` 의 합집합이다 (`pipeline.py:5085-5096`). `right` → `ee_right, ee_finger_r1, ee_finger_r2` (config.py:1201-1204).
- **빈 목록이면 권한 link 가 없다.** 그러면 `--target-field-policy exclude-authorized` 의 target-free 층을 보는 행이 없다. target (block) 이 모든 손에 장애물이 된다 → 쥐러 가는 chunk 가 `collision` 이 된다.
- MuJoCo P0m client 는 `--safe-manipulators <쥐는 손>` 을 줬다 (P0 §1.5).
- **조치:** bridge 의 `active_manipulators` 기본을 `("right",)` 로 바꾸거나, UPC 가 `ag3s/active_manipulators=["right"]` 를 싣는다 (bridge 머리말: UPC 의 `ag3s/*` 값이 proxy 기본을 이긴다).

### 4.7 `exec_feedback` · `seq` · `reset`

- `exec_feedback` 필드: `available, seq, t_step_start, n_steps, n_exec, n_hold, executed[], executed_chunk ∈ {refined, reference, none}, ipc, hold_kind, hold_reason, planned_gripper[n,2], applied_gripper[n,2], applied_arm[n,14], measured_gripper[2]` (wire.py:49-66).
- 지금 bridge 는 `no_exec_feedback(...)` = `{"available": False, "reason": …}` 를 보낸다 (wire.py:819-821). 서버는 그것을 "사실 없음" 으로 읽는다. 그때:
  - 측정 개도: 정책 `state[7]` (왼) · `state[15]` (오른) 에서 읽는다 (`safe_policy.py:2021-2044`, 1 = 열림). 실물 state 도 같은 규약이다 (0-1, 1 = 열림; block 을 쥐면 오른손 ≈ 0.49, `rby1_real_spec.py`).
  - latch 의 gripper 신호: feedback 이 없으면 계획 chunk 첫 행의 gripper 를 쓴다 (`safe_policy.py:3275-3302`) [C, agent 조사].
  - 연속성 기준: `--shadow` 면 reference, 아니면 refined 가 실행됐다고 가정한다 (`safe_policy.py:925`). HOLD 한 chunk 를 실행됐다고 가정하는 셈이다.
- `seq`: 응답이 같은 `seq` 를 돌려준다. bridge 가 1 부터 센다.
- `reset`: bridge 는 요청 간격이 `--new-episode-gap-s` 보다 길면 True 로 싣는다.

---

## 5. 정책 키 (`images` · `state` · `prompt`)

- `images`: `{"cam_high", "cam_left_wrist", "cam_right_wrist"}`. 각각 (3, 224, 224) uint8 CHW 이다. `AlohaInputs` 가 HWC 로 바꾼다 (agent 조사 aloha_policy.py:165-174).
  - 실물 client 는 640×480 RGB → `resize_with_pad(224, 224)` 다 (`pi05_client.py:161-171`).
  - 서버 `ResizeImages(224,224)` 도 resize_with_pad 다. 224 입력이면 아무것도 하지 않는다.
- `state`: (16,) float, 순서 `[left_arm_0..6, left_grip, right_arm_0..6, right_grip]`. 팔은 rad, gripper 는 0-1 (1 = 열림) 이다. 실물 수집 순서 `[R7, L7, Rg, Lg]` 는 `REAL_TO_SIM` 으로 바꾼다 (`rby1_real_spec.py:15, 63`). 왼팔은 hold 값 `LEFT_ARM_HOLD_RAD` 이다 (spec:27).
  - 서버 gripper 열 = 7 · 15 (`wire.gripper_columns`, wire.py:428-441).
- `prompt`: `"Pick up the red block and place it in the basket"`. 없으면 `--default-prompt` 를 쓴다.
- pi05 이므로 state 는 이산화돼 prompt token 에 들어간다 (`tokenizer.py:24-29`). 명사 row 는 그 token 열에서 찾는다 (§7).

---

## 6. 응답 계약과 client 의 실행 / HOLD

### 6.1 키 [C wire.py:113-127, `pack_response` wire.py:681-741, `SafetyVerdict.to_dict` wire.py:658-678]

| 키 | 뜻 |
|---|---|
| `actions` | float32 `[50, 16]`. AG3S + TrajOpt 가 고친 chunk (refined). 안전하지 않아도 실린다. 순서 · 단위는 `state` 와 같다 (절대 관절 rad, gripper 0-1) |
| `actions_reference` | 정책 원본 chunk, 같은 모양. closed loop 에서도 실린다 (2026-09-26~). 정책이 chunk 를 못 낸 frame 에서만 빠진다 |
| `shadow` | bool. 서버 모드 (`--shadow`). 늘 실린다 |
| `seq` | 요청 `ag3s/seq` 를 되돌려 준다 |
| `safe` | bool = HOLD 처리인 사유가 없다 |
| `verdict_reasons` | `[{kind, action, detail, evidence}]`. 서버가 TrajOpt 를 돌린 chunk 에만 있다. 없으면 `safe` · `geometry_certified` 에서 유도한다 (wire.py:986-1016) |
| `ag3s_status` · `geometry_certified` · `trajopt_status` · `max_violation_m` · `notes` | 판정 세부 |
| `max_violation_pair` | 선택. 최대 위반 행의 신원 (link · obstacle · step · point) |
| `ag3s` | 선택. `ag3s_status != ok` 일 때만 실리고, 인증 실패 이유를 담는다 |
| `field` | 거리장 출처 (`sequence` · `backend` · `observed_at` · `state`) |
| `timing_ms` | 서버 단계별 시간. openpi server 가 `server_timing` 을 덧붙인다. bridge 는 upstream 값을 `server_timing_upstream` 으로 옮긴다 |

### 6.2 언제 HOLD 하나

- **기본 규칙: `safe == False` 면 실행하지 않는다** (서버 판정).
- 사유별 표는 `wire.GATE_DEFAULT` (wire.py:384-407) 에 있다.
  - **실행:** `allowed_contact` · `budget_only` · `occluded_target` · `uncertified_waived` · `subtask_no_target` · `no_target_strict` · `follow_to`
  - **HOLD:** `collision` · `uncertified` · `unverified` · `comms` · `no_perception` · `task_not_ready`
  - 모르는 kind 는 HOLD 다.
- MuJoCo client 의 `--safe-gate reasons` 는 `gate_decision(verdict_reasons)` 가 execute **이고** `safe=True` 일 때만 실행한다. 서버 판정이 이긴다 (client.py:388-398).
- 그 밖에 client 가 스스로 HOLD 하는 경우: 응답 시간 > timeout, `seq` 불일치 (stale), `actions` 모양이 `[*, 16]` 이 아님 (client.py:318-353).
- 실물 client (`pi05_client.py:250-283`): `--ag3s shadow` 는 `actions_reference` 를 실행하고 판정은 기록만 한다. `--ag3s on` 은 `actions` 를 실행하고 `safe=False` 면 HOLD 한 뒤 다시 요청한다. `--ag3s-max-holds` 번 연속이면 rc 4 로 멈춘다.
  - 실물 client 는 `verdict_reasons` 표 · `seq` · timeout 검사를 하지 않는다. on 모드 전에 최소한 `seq` 일치와 timeout 은 넣는 것이 좋다 [E].
- HOLD 자세: MuJoCo client `--safe-hold-mode measured` 는 HOLD 에 들어갈 때 측정 관절을 유지한다 (client.py:1140-1154).

### 6.3 실행 창

- 서버 `HorizonConfig`: `horizon=50`, `execution_length=8`, `control_hz=15` (trajopt/config.py:41-43). 이 서버에는 `execution_length` 를 바꾸는 flag 가 없다.
- 실행 구성 [V]: `planned=16` · `execution_length=8` · SQP 3 반복 · `time_budget_ms 50`.
- `--lookahead obstacles` 면 9-16 행은 look-ahead 일 뿐 **인증되지 않는다** (serve_safe.py `--lookahead` help).
- → **client 는 chunk 당 ≤ 8 step 만 실행한다.** 지금 실물 기본 `--exec-steps 10` 이면 9-10 행은 검사 없이 나간다.

---

## 7. 코드 변경 (모두 opt-in, 기본 동작은 그대로)

| 파일 | 변경 | 기본에서 |
|---|---|---|
| `AG3S/trajopt/serve_safe.py` | `--self-filter-hand-capsules JSON` · `--self-filter-hand-fingers {both,left,right,none}` (3190-3200 부근), `--noun-rule {fruit,libero}` (3297 부근) | 안 주면 키가 생기지 않는다. `ag3s_from_args` 는 `self_filter_extra_capsules` 키를 flag 를 줬을 때만 넘긴다 (1435). `build_ag3s` 는 비어 있으면 `build_robot_model(scene)` 를 예전 그대로 부른다 (1525-1526). `NounTokens.from_config(args.config)` 호출도 fruit 이면 예전 그대로다 (5833-5836) |
| 같은 파일 | `reject_rby1_real_flags` (4260): 세 flag 는 `--robot rby1` 만 받는다. `--self-filter-hand-fingers` 는 capsules 와 함께만 받는다. JSON 형식은 시작할 때 검사한다. `self_filter_hand_capsules` (4294): JSON 의 a→b 선분을 `UrdfCapsule(role=self_filter_cover)` 로 바꾼다. `rby1_real_record_meta` (4279): 켰을 때만 기록 meta 에 키를 넣는다. `main` 에서 `reject_panda_only_flags` 다음에 부른다 (5761) | flag 가 없으면 아무것도 하지 않는다 [V] |
| `AG3S/ag3s/experiments/reports/grounding_report.py` | `build_robot_model(scene, *, extra_capsules=())` (71, 104): 추가 capsule 을 맨 뒤에 붙인다 | `()` 이면 예전과 같은 인자로 `UrdfSphereChain` 을 만든다 [V: 587 구, 순서 같음] |

Panda 서버 · benchmark 구성 (`AG3S/adapters/panda/*`) 은 손대지 않았다. Panda 에서 세 flag 를 주면 거절한다 [V].

**CPU 검증 [V, 2026-11-15 20:4x-20:5x, `JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""`, process 1 개]:**

1. `build_parser().parse_args(<--print-args 118 개>)` → `reject_bad_flag_combinations` · `reject_panda_only_flags` · `reject_rby1_real_flags` 를 통과했다. `trajopt_config_from_args` 결과: H 50 · planned 16 · K 8 · 15 Hz · SQP 3 반복 · 50 ms.
2. P0 §2 명령줄 + `--subtask-from-latch` 와 flag 집합 · 값을 비교했다. P0m 에만 있는 것 0 · 값 차이 0 · 실물에만 있는 것 8 (§0).
3. 로봇 모델을 MuJoCo 로 CPU 에서 만들었다 (§3): self-filter 587 → 620, 제약 606, head 구 0.
4. 명사 lookup: 실제 PaligemmaTokenizer 로 pi05 prompt (state 포함) 를 만들어 `noun_lookup` 을 돌렸다.
   - fruit: `noun_ok=False` ("prompt names 0 fruit word(s)")
   - libero: `noun=block`, `prefix_row=775`, `destination_row=781`, pieces `▁block` · `▁basket`
5. 기본값 확인: flag 없이 `reject_rby1_real_flags` 는 아무것도 하지 않고, capsules `[]`, meta `{}` 다. `--robot panda --noun-rule libero` 와 capsules 없이 준 `--self-filter-hand-fingers` 는 거절된다.
6. 관련 unit test (`tests/trajopt/test_t57a_attention_source.py` · `test_sl6_b1_libero_noun.py` · `tests/ag3s/test_self_filter_target_guard.py` · `test_sl_pe_wiring.py`): 139 passed · 2 skipped · 6 failed.
   - 6 개는 모두 `benchmark/LIBERO/.../libero_suite_task_map.py` 파일이 이 worktree 에 없어서 실패한다. 이번 변경과 무관하다 (`attention_source.py` · 그 test 는 바꾸지 않았다).
7. 검증하지 않은 것 (GPU 필요): policy load, attention 추출, cuRobo ESDF, `--attention-surface-device cuda` warm-up (`apply_attention_surface_device` 는 시작할 때 GPU warm-up 을 한다), 실제 응답 시간.

---

## 8. 위험 · 미결

| # | 위험 | 근거 | 대응 |
|---|---|---|---|
| R1 | **attention 셀 `noun_target:L10H7` 은 새 checkpoint 에서 검증되지 않았다.** noun row 는 이제 `block` 이다 (fruit 으로 고른 head) | 계획서 G8 · P5 | 첫 시험은 shadow 로 기록만 한다. `--record-constraints` 의 attention 을 사후에 본다. 대안: `RBY1_AG3S_ATTN=action:last:L8H2` |
| R2 | **bridge 의 `active_manipulators=()`** → target 권한이 없다 → 쥐러 가면 `collision` HOLD | §4.6 | bridge 기본을 `("right",)` 로 바꾼다 |
| R3 | 실물 오른손 capsule 4 (r 64.5 mm, z −188 … −237 mm) 가 손가락 사이 공간까지 덮는다. 예: (0, 0, −260) mm 는 그 축에서 49.6 mm < r 이다. → 손이 block 에 가까워지면 block 점이 self-filter 로 지워진다 | §3.2 (계산) | `--surface-keep-last` · `--surface-grasp-hold` · `--closing-keep-geometry` 가 마지막 영역을 잡는다. 근본 대응은 손바닥 아래를 잘라 낸 hand model v2 |
| R4 | 제약 모델 (MJCF 손) 의 손끝이 실물보다 약 2-3 cm 길다. 손바닥-target 거리 창 · latch reach 가 어긋난다 | §3.2 · §3.3 | 실물 shadow 기록으로 latch 상태와 실제 쥠 시점을 비교한다 |
| R5 | **실행 step 10 > 인증 8** | §6.3 | client `--exec-steps 8` |
| R6 | 카메라 skew · 촬영-관절 지연 > 100 ms 면 DEGRADED → `uncertified` HOLD 가 될 수 있다 | §4.5 | bridge `stamp_skew_ms` 를 먼저 본다 |
| R7 | 시간: 계획서 §2.1 추정. tunnel 왕복 ~230 ms + depth 전송 + 정책 p50 201 · AG3S p50 131 · TO p50 25 ms (p95 는 각 582 · 338 · 1346 ms, Panda SDM 시뮬) + bridge SGBM. 요청당 수백 ms-1 s 이상, 8 step 창은 533 ms | 계획서 §2.1 | 동기 실행 (요청 중 정지) 을 유지한다. `server_timing_upstream` · `timing_ms` 로 실측한다 |
| R8 | exec_feedback 이 없다 → latch 가 계획 chunk 의 gripper 를 신호로 쓰고 HOLD 를 실행으로 가정한다 | §4.7 | shadow 에서는 영향이 작다. on 모드 전에 UPC `raw/exec_prev` 로 `make_exec_feedback` 을 만든다 |
| R9 | latch 문턱 (닫힘 0.85 · reach 0.12 m · 막힘 0.05 · 빈손 0.10) 은 RB-Y1 MuJoCo gripper stroke 기준이다. 실물 오른손은 block 을 쥐면 ≈ 0.49 다 | P0 §6 | shadow 기록으로 latch 상태 변화를 확인한다 |
| R10 | 실물 정책 영상은 letterbox, 왜곡이 있는 head 영상이다. depth 는 pinhole 이다. attention 이 가장자리에서 어긋난다 | §4.2 | bridge `distortion_shift_px` |
| R11 | GPU: exclusive 를 요청하면 shared holder (8100 policy 서버) 가 끝날 때까지 기다린다. 두 서버를 함께 띄우지 않는다 | §0 | 8100 을 끄고 띄운다. `AG3S_GPU_WAIT_MAX_S` 로 대기 상한을 둘 수 있다 |
| R12 | joint position 범위는 MJCF 의 범위다. 로봇 export URDF 의 범위와 비교하지 않았다 | §3.4 | 필요하면 `--limits-source urdf` 를 검토한다 (저장소 URDF) |

# A.6 demo — joint-space SQP 와 final check (본문 Sec. 3.5)

작성 2026-11-20. CPU 만 사용 (`JAX_PLATFORMS=cpu`, `CUDA_VISIBLE_DEVICES=""`). GPU 를 쓰는 단계 없음.

## 입력

기록된 SafeLIBERO Panda 요청 4 개 (Tab. 1 AG3S-VLA 기록, seed 7). 요청마다 기록에서 읽은 것:

| 입력 | 출처 |
|---|---|
| 거리장 `d_t` (coarse 20 mm + fine 5 mm), target 이 빠진 `d_t^{\X}` (fine) | `server_constraints/run_0000/chunk_<i>.npz` 의 ESDF 배열 → `fixed_input_ablation.build_field` (numpy, CPU) |
| `Q^ref` (10 waypoint × 7 joint + gripper) | 같은 파일의 `reference_chunk` |
| `Q^prev` (연속성 항) | `episodes/<stem>_calls.npz` 의 직전 요청 `joint_refined`, 실행 5 step 으로 정렬 |
| `q_now`, finger 개도 | `episodes/<stem>.npz` 의 그 요청 관측 `obs_robot0_joint_pos`, `obs_robot0_gripper_qpos` |
| `W_t` 대각 | 기록 `joint_track_scale` |
| contact link 의 `d^X` 조회 (식 8) | 기록 `target_permission.target_field_exclude` (palm · finger 133 구), target 점 = `target_points`; arm link 의 target margin 50 mm |
| robot 구 | `build_panda_models("arms", palm_shell=…)` — 평가 기록과 같은 170 구 |

**요청 선택 규칙 (실행 전에 고정).** grasp 전 (searching · latched · closing) 이고, 기록된 clearance check 에서 장애물 물체 행이 5–30 mm 위반된 요청을 최악 link 종류 (palm, finger, arm link) 로 나누고, (cell, chunk) 순 정렬 후 `random.Random(20261120)` 로 섞어 종류별 첫 요청, palm 은 다른 cell 에서 하나 더. 후보 수: palm 480, finger 470, arm link 204 (8,923 요청 중).

## 쓴 값 (본문 A.6.2)

tracking 1.0 · `w_s` 0.05 · `w_c` 0.5 · slack 1e3 (선형) · backoff 5 mm · trust region 시작 0.15 rad, 범위 0.01–0.6, 2 배 / 절반 · 최대 3 회, 기한 50 ms (첫 반복 뒤부터 검사), 그때까지의 최선 반환 · OSQP · 통과 검사 `h ≥ 0` (장애물 물체 행 15 mm) · final check 는 모든 waypoint 의 선형화하지 않은 clearance, 충돌 행이 남으면 HOLD (허용치 0). horizon 10 waypoint 전체를 하나의 SQP 로 풂.

code 그대로 쓴 부분: 후보 수락은 merit 비교 ([paper_revision.md](../../../paper_revision.md) #13), waypoint 0 은 한 step 이동 한계 anchor (#14). 이 두 가지를 바꾸지 않아도 결과가 쓸 만해서 새 수정은 없다.

## 결과 (4 요청)

| 종류 | 요청 | clearance check | SQP 반복 | min `h` (mm) Q^ref → 결과 | 위반 행 (모든 waypoint) | 최대 joint 변화 | final check |
|---|---|---|---|---|---|---|---|
| palm | Long L-I, task 0, init 25, 요청 15 | 거절 (충돌) | 1 (기한) | −4.65 → +5.01 | 4 → 0 | 1.63° | 실행 |
| palm | Long L-II, task 2, init 6, 요청 89 | 거절 (충돌) | 1 (기한) | −5.47 → +4.92 | 10 → 0 | 8.59° | 실행 |
| finger | Long L-II, task 3, init 17, 요청 39 | 통과 | 0 | +16.38 → +16.38 | 0 → 0 | 0 | 그대로 실행 |
| arm link | Spatial L-II, task 2, init 24, 요청 11 | 거절 (장애물 물체 행 15 mm) | 1 (기한) | +1.78 → +4.90 | 0 → 0 | 1.34° | 실행 |

- 보정된 세 요청 모두 반환 궤적의 최소 clearance 가 backoff 5 mm 근처 (+4.9 – +5.0 mm) 로 올라오고, 모든 waypoint 에서 위반 행이 0 이 되어 final check 를 통과했다.
- 보정은 주로 위반이 생기는 뒤쪽 waypoint (k = 5–9) 에서 일어나고, 실행되는 앞 5 waypoint 의 joint 변화는 작다 (요청 15: 0.5° 이하 대부분).
- 반복 수는 1 이다: CPU 에서 첫 linearize 가 50 ms 를 넘어 첫 반복 뒤 기한이 걸렸고, 그때까지의 최선 (수락된 후보) 을 반환했다.
- 재구성 확인: 요청 15 (palm, Long L-I) 의 Q^ref 위반은 기록 4.22 mm, 재구성 4.65 mm.

## 파일

- 그림: [fig_sqp_paper.png](fig_sqp_paper.png) / `.pdf` (300 dpi). 행 = 요청. 열: hand 구 중심의 경로 (위에서 본 x–y, 주황 = target 점) / waypoint 별 최소 clearance (회색 Q^ref, 파랑 결과, 음영 = 실행 5 waypoint, 점선 = backoff) / joint 변화 / SQP 기록 · final check.
- 수치: [sqp_paper.csv](sqp_paper.csv), [results_paper.json](results_paper.json) (후보별 merit · trust radius · 수락), `req_paper_*.npz` (궤적, clearance 배열).
- script: `supplyment/tools/demo_sqp.py`, `supplyment/tools/demo_sqp_fig.py`.

## 다루지 않은 것

- 잡은 물체 (attached 구) 가 있는 요청: 기록에 attached 질의점이 없어 (`n_attached_points` 0) 재구성하지 못했다.

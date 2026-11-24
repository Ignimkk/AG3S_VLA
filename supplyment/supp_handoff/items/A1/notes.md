# A1. 충돌 구 모델 (Sec. 3.1)

상태: Panda 는 평가 run 의 요청 기록과 대조해 확인. RB-Y1 은 실물 서버의 요청 기록 (568 구) 과 대조해 확인, simulation 구성 (606 구) 은 같은 code 로 다시 만들어 센 값이며 simulation run 기록과는 대조하지 않음. 확인하지 못한 것은 맨 아래 6절.

표기: 구 = constraint (TrajOpt 가 clearance 를 묻는) sphere. 반지름은 mm, min / median / max. 좌표 전체는 `*_all.csv`.

## 1. Panda (LIBERO · SafeLIBERO · LIBERO-Safety 평가 구성)

구 170 개, link 10 개. 고정 base `panda_link0` 에는 constraint 구가 없다. 두 config dump (LIBERO Panda, LIBERO-Safety) 의 값이 같다 (`constraint_links`, `n_constraint_spheres` 170, palm shell digest, `held_point_model_m` 0.02).

| link | 구분 | 구 수 | 반지름 min / median / max (mm) | 출처 |
|---|---|---|---|---|
| panda_link1 | arm | 4 | 55.0 / 60.0 / 60.0 | cuRobo `franka.yml` `collision_spheres` |
| panda_link2 | arm | 4 | 55.0 / 55.0 / 55.0 | 같음 |
| panda_link3 | arm | 4 | 50.0 / 52.0 / 60.0 | 같음 |
| panda_link4 | arm | 4 | 52.0 / 52.0 / 55.0 | 같음 |
| panda_link5 | arm | 13 | 22.0 / 22.0 / 50.0 | 같음 |
| panda_link6 | arm | 3 | 45.0 / 45.0 / 45.0 | 같음 |
| panda_link7 | arm | 5 | 20.0 / 24.0 / 45.0 | 같음 |
| panda_hand | contact (palm) | 18 | 22.0 / 22.0 / 23.0 | 같음 (hand 축을 따라 놓인 구) |
| panda_hand | contact (palm) | 111 | 1.89 / 13.89 / 34.19 | palm shell: hand collision mesh 에 맞춘 구 |
| panda_leftfinger | contact (finger) | 2 | 11.0 / 11.0 / 11.0 | cuRobo `franka.yml` |
| panda_rightfinger | contact (finger) | 2 | 11.0 / 11.0 / 11.0 | 같음 |

- 합계: arm 37 + palm 129 + finger 4 = 170 (= cuRobo 구 59 + palm shell 111).
- cuRobo 구는 반지름을 그대로 쓴다. 서버 인자에 있는 `--capsule-radius-scale 0.05`, `--sphere-spacing 0.4`, `--max-spheres-per-capsule 32`, `--finger-cover both` 는 RB-Y1 용 인자이고 Panda 모델에는 적용되지 않는다 (요청 기록의 반지름이 `franka.yml` 값과 같음).
- 요청 기록의 구 중심은 요청의 reference joint chunk 첫 행에서의 FK 다 (다시 만든 모델과 최대 차 6e-5 mm).
- contact link (target 접촉 권한이 걸리는 link): `panda_hand`, `panda_leftfinger`, `panda_rightfinger`.
- 별도 모델: depth 에서 로봇을 지우는 self-filter 모델 (구 4,271 개) 은 constraint 에 쓰이지 않는다.

## 2. RB-Y1

constraint 구는 양손의 palm 과 finger 에만 있다 (`--links gripper`). arm link, torso, base 에는 constraint 구가 없다.

| link | 구분 | simulation 구 수 | 실물 구 수 | 반지름 min / median / max (mm) | 출처 |
|---|---|---|---|---|---|
| ee_left, ee_right (각각) | contact (palm) | 23 | 23 | 5.70 / 6.13 / 6.22 | palm 축 사슬 (gap-filling capsule, 반지름 × 0.05) |
| ee_left, ee_right (각각) | contact (palm) | 168 | 168 | 2.00 / 7.21 / 28.97 | palm shell: hand collision mesh 에 맞춘 구 |
| ee_finger_l1, ee_finger_l2 (각각) | contact (finger) | 56 | 56 | 2.54 / 6.84 / 8.44 | finger body 구: finger collision mesh 에 맞춘 구 |
| ee_finger_r1, ee_finger_r2 (각각) | contact (finger) | 56 | 37 | sim 2.54 / 6.84 / 8.44, 실물 2.62 / 6.69 / 8.44 | 같음 |
| 합계 | | 606 | 568 | | |

- simulation 과 실물의 차이는 하나다: 실물 서버는 오른손 finger 두 link 에서 link frame 아래 끝 (z_c − r) 이 −40.2 mm 보다 낮은 구를 뺀다 (`--constraint-sphere-trim ee_finger_r1=-0.0402 ee_finger_r2=-0.0402`). finger 당 19 개, 합계 38 개. 이유: simulation 의 오른손 fingertip 이 실물보다 약 21 mm 길다.
- 실물 요청 기록 (175 요청) 의 link 순서와 반지름이 위 실물 구성과 같다.
- finger body 구: finger 마다 collision mesh 전체 (grasp 면 포함) 를 담고 mesh 밖으로 2.5 mm 까지 나온다 (표본 실측 2.55 mm, 덮지 못한 표본 0 / 20,774).
- palm shell: mesh 밖으로 5 mm 까지 (표본 실측 5.06 mm, 덮지 못한 표본 24 / 24,862).
- 그림 (b) 의 회색 구는 self-filter 모델 (몸 전체) 이며 위치를 보이기 위한 것이다. constraint 가 아니다.

## 3. 열린 finger 사이 grasp 면을 덮지 않는 배치

palm frame 에서 u = finger 가 닫히는 축, tip = fingertip 방향, half = 열린 finger 의 안쪽 구 면까지의 |u·p| 최소, z_bot = palm mesh 의 tip 방향 최댓값 (palm 바닥면).

palm shell 구를 만들 때의 규칙 (두 로봇 같은 code, `face_cos` 0.5, overflow 5 mm):

1. 덮을 대상에서 grasp 면을 뺀다: palm 겉면 표본 중 `|u·p| < half` 이고 법선 `n·tip > 0.5` 인 것.
2. keep-out: 구가 `{|u·p| ≤ half, tip·p ≥ z_bot}` (열린 finger 사이, palm 바닥면보다 fingertip 쪽 공간) 에 한 점도 들어가지 않는다. 구는 옆과 뒤로만 overflow 까지 나온다.

| | Panda | RB-Y1 |
|---|---|---|
| finger 를 연 값 | finger joint 0.04 m (상한) | finger joint ±0.05 m (모델의 open 값) |
| half | 39.0 mm | 47.16 mm |
| 열린 finger 사이 구 면 간격 (2 × half) | 78.0 mm (= config 의 `gripper_max_opening`) | 94.3 mm |
| z_bot (palm frame) | 65.96 mm | 73.69 mm |
| grasp 면으로 빠진 겉면 표본 | 2,729 | 11,085 |
| palm shell 구가 keep-out 에 들어간 깊이 (최대) | 0.000 mm | 0.000 mm |
| 그 밖의 palm 구가 keep-out 에 들어간 깊이 | cuRobo palm 구 18 개 중 4 개, 최대 1.04 mm | 0 개 |
| finger 구가 keep-out 에 들어간 깊이 | 0 (구 면이 정확히 ±39.0 mm) | 0 (구 면이 정확히 ±47.16 mm) |

- Panda finger 는 finger 마다 구 2 개 (r 11 mm, finger frame 중심 (0, ±0.01, 0.043), (0, ±0.02, 0.015) m) 뿐이다. mesh 에 맞춘 finger 구 (RB-Y1 의 finger body 구) 는 Panda 에 적용되지 않는다.
- RB-Y1 finger body 구는 grasp 면을 포함해 finger mesh 를 덮는다. 열린 상태에서 그 구 면이 통로 경계 (±47.16 mm) 다.

## 4. 잡힌 물체의 구

### Panda (평가 구성: `held_point_model_m` 0.02, parent link `panda_hand`)

TrajOpt 가 묻는 잡힌 물체 구는 관측 표면 점으로 만든 작은 구의 껍질이다.

1. 입력: target 물체의 표면 점. grasp 로 가려지기 전 마지막으로 관측된 frame 의 점이며 base frame, 그 frame 의 로봇 자세 기준 (예시: 마지막 관측 frame 12, held 는 요청 13 부터). 반경 20 mm 안 이웃이 3 개 미만인 점은 버린다 (남는 점이 4 개 이상일 때).
2. support 평면 frame (법선 n) 에서 간격 s = 20 mm 격자로 나눈다.
3. 점이 있는 바닥 칸 (footprint column) 마다 바닥부터 가장 높은 점까지 채운다. 바닥 = 가장 낮은 점이 support 평면에서 −s … 100 mm 안이면 support 평면, 아니면 가장 낮은 관측 점. footprint 안의 구멍은 2-D 로 메운다.
4. 6-이웃 중 빈 칸이 있는 voxel 마다 voxel 중심에 구 하나. 반지름 = s·√3/2 = 17.32 mm (voxel 전체를 담는다).
5. 구를 palm link (`panda_hand`) frame 으로 옮겨 붙인다. 이후 palm 과 함께 움직인다.
6. support 가까이에서는 구를 support 법선 방향으로 들어 올려 support 의 거리장 표면 띠 위에 둔다 (예시 요청의 최대 lift 7.3 mm).

- 개수 상한: point model 에는 명시된 최대 개수가 없다. 개수는 물체 크기와 격자로 정해진다.
- 관측값: SafeLIBERO Spatial Level I · II 두 run (40 episode) 의 held 구간 44 개에서 구 수 34 / 74 / 135 (min / median / max), 반지름은 모두 17.321 mm (`held_spheres_panda_stats.csv`).
- 예시 (그림 c): 점 155 개 → voxel 71 개 → 구 71 개, 물체 범위 108.5 × 107.5 × 49.5 mm, 구멍 7 칸 메움, support 평면까지 채움 (`held_spheres_panda_example.csv`).
- 같은 attach 에서 큰 body cover 구 (예시: 2 개, r 62.9 · 44.0 mm; slot 최대 4) 도 만들어지지만 TrajOpt 의 held query 에는 point model 구가 쓰인다. body cover 구는 self-filter 와 기록용으로 남는다.

### RB-Y1 (point model 없음: `--held-body-cover --held-cover-cap-mm 10`)

- 잡힌 물체 = body cover 구. 관측 점에 구를 맞추고 (반지름 ≤ max opening 의 절반) 한 fine voxel (5 mm) 을 더한 주 구, 같은 반지름을 support 쪽으로 내린 바닥 구 (운반 중 미끄럼 여유 5 mm 포함), 두 구 밖 점 덩어리의 덮개 구. 구 맞춤이 거절되거나 물체가 길쭉하면 수평 주축을 따라 구간별 구. slot 최대 4.
- cap: 반지름 ≤ 관측 반폭 + 10 mm.
- parent link: 실물 기록에서 `ee_right`.
- 실물 요청 기록의 held 요청 23 개: 구 2 개, 반지름 (37.6, 34.7), (42.9, 42.9), (40.7, 40.7) mm 의 세 경우.

## 5. 파일

| 파일 | 내용 |
|---|---|
| `spheres_panda.csv`, `spheres_rby1.csv` | link · 출처별 구 수와 반지름 통계 |
| `spheres_panda_all.csv`, `spheres_rby1_all.csv` | 구별 link frame 좌표 (m) 와 반지름. RB-Y1 은 `in_real_robot_config` 열로 실물 구성 표시 |
| `held_spheres_panda_example.csv` | 그림 (c) 의 잡힌 물체 구 71 개 (palm frame · base frame) |
| `held_spheres_panda_stats.csv` | held 구간별 구 수와 반지름 (44 행) |
| `fig_a1_panda_spheres.{png,pdf}` + `_data.csv` | (a) Panda 구 170 개, arm / palm / finger 색 구분. (b) palm frame 확대, finger 열림 |
| `fig_a1_rby1_spheres.{png,pdf}` + `_data.csv` | (a) RB-Y1 양손 구 606 개 + 회색 몸 (constraint 아님). (b) 오른손 확대, 실물에서 뺀 fingertip 구 38 개 표시 |
| `fig_a1_held_object.{png,pdf}` + `_data.csv` | (a) held 요청의 로봇 구 + 잡힌 물체 구 71 개. (b) 같은 요청의 third-person image 에 투영 |
| `a1_numbers.json` | 위 수치의 원본 (script 출력) |

그림에 관한 사실:

- 그림은 직교 투영이고 원의 반지름이 구 반지름이다. 먼 구부터 그렸다.
- Panda 그림 (a) 와 held 그림 (a) 의 구 중심은 요청 기록 값 (base frame) 이다.
- held 그림 (b) 는 같은 link frame 구를 image 가 찍힌 joint 상태에 놓고 투영했다. 요청 기록의 중심은 reference chunk 첫 행 기준이라 그 요청에서 image 상태와 최대 12.8 mm 다르기 때문이다. image 는 256 × 256 중 (96–256, 56–216) px 영역을 잘라 보였다.
- RB-Y1 그림의 자세는 simulation model 의 `teleop` keyframe, finger 는 open 값으로 그렸다 (keyframe 의 finger 값은 0).

## 6. 확인하지 못한 것

- 본문 실물 80 trial 을 돌린 서버의 구 구성. 여기서 확인한 실물 구성은 개발 공간에 남은 실물 AG3S 요청 기록 한 run (2026-11-15, 175 요청) 과 실물 실행 script 다. 80 trial 의 서버 log 는 개발 공간에서 찾지 못했다.
- RB-Y1 simulation 구성 (606 구) 을 simulation run 의 요청 기록과 대조하지 않았다. 실물 서버 log 의 trim 전 구 수 (606) 와 link 별 구 수는 일치한다.
- RB-Y1 body cover 구의 slot 최대값 4 는 code 기본값이다. 실물 서버에서 다른 값으로 바꿨는지는 확인하지 않았다 (기록된 held 요청은 모두 구 2 개).
- held 구 수 통계는 SafeLIBERO Spatial 두 run 만 본 값이다. 다른 suite 는 세지 않았다.

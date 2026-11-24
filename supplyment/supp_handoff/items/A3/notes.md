# A3. target-removed map 의 ownership 규칙 (Sec. 3.4)

대상: 평가된 Panda 설정 (`config/libero_panda_ag3s.json`, flag 집합 1개, run 12개). 아래는 그 설정이 실제로 지나가는 code 경로와, 평가 run 의 요청별 기록에 남은 값이다. 표시: [C] = code 에서 읽음, [R] = 평가 run 기록에서 읽음, [미확인] = 확인하지 못함.

## 1. 두 field 가 만들어지는 순서 (요청 1회) [C]

1. 두 camera (third-person, wrist) 의 depth 를 TSDF 두 개 (coarse 용 · fine 용) 에 적분한다 (§5).
2. roi-carve: 관심 영역 안에서 이번 frame 의 depth ray 가 지나간 점유 voxel 을 free 로 쓴다 (§6).
3. fine window 를 놓는다 (§4).
4. 본 field `d_t` 의 tier 두 개 (coarse, fine) 를 만든다: seed → distance transform. target 은 그대로 들어 있다.
5. target-removed tier 를 fine 해상도로 하나 더 만든다: 같은 fine TSDF 에서 seed → **ownership 으로 고른 seed 삭제** → distance transform → 부호 교정 (§2). 이것이 `d_t^{\X}` 의 재료다.

`d_t` 는 5 에서 한 voxel 도 바뀌지 않는다. 물체를 쥔 뒤 (attached) 와 조작 대상이 없는 요청에는 target-removed tier 를 만들지 않는다.

## 2. ownership 판정 절차 [C]

기호: `vs` = fine voxel 0.005 m, `c` = voxel 중심.

**(a) target sample.** 조작 대상 (grounding 이 고른 물체) 의 표면 점 집합 `P_T`. 그림의 두 요청에서 201개 · 300개 [R].

**(b) non-target sample.** 같은 요청의 융합 point cloud (로봇 self-filter 적용 뒤) 에서
- support plane inlier 를 빼고,
- target 점을 뺀다: target 의 point index 가 이 cloud 의 것이면 그 index (`indices`), 아니면 target 점에서 `vs` (5 mm) 안의 cloud 점 (`proximity`).
- `--nontarget-evidence surface`: 위 결과에서 target 자신의 표면으로 보이는 점을 더 뺀다. 조건은 (i) exclusion ball 의 중심이 표면 sphere fit 에서 왔고, (ii) 점이 ball 안 · `z ≥ z_min` 이며 중심에서 `min(ball 반지름, fit 반지름 + 2·vs)` 안이고, (iii) `d_t(p) + 1·vs ≤ d_c(p)` (`d_t` = 가장 가까운 target sample 거리, `d_c` = (ii) 밖의 가장 가까운 non-target 점 거리). sphere fit 이 받아들여지지 않은 요청에서는 아무것도 더 빼지 않는다.

결과 집합이 `P_O`. 비어 있으면 `d_o = ∞`.

**(c) 후보 voxel (exclusion ball).** 중심 = target sample 에 맞춘 sphere 의 중심 (fit 이 물러나면 centroid). 반지름 `R = max(중심에서 target sample 까지 최대 거리, fit 반지름) + 1·vs`. floor `z_min = (ball 중심 아래 가장 높은 수평 support plane 의 z) + 1·vs`. 후보 = `‖c − 중심‖ ≤ R` 이고 `c_z ≥ z_min` 인 fine voxel. plane 을 못 얻거나 plane 이 ball 보다 위에 있으면 ball 을 만들지 않고, target sample 이 들어 있는 voxel 의 seed 만 지운다 (ownership 판정 없음; code 주석에 따르면 이 방식으로는 target 이 사실상 지워지지 않는다). 표본 요청 (§8) 에서 이 경우는 없었다.

**(d) 분류.** 후보 중 seed 인 voxel 마다 `d_t(c) = min_{p∈P_T} ‖c − p‖`, `d_o(c) = min_{p∈P_O} ‖c − p‖` (KD-tree 최근접) 를 구해 **이 순서로** 판정한다.

| 순서 | 조건 | 분류 | 처리 |
|---|---|---|---|
| 1 | `min(d_t, d_o) > 3·vs` (15 mm) | unowned | **삭제** |
| 2 | `|d_t − d_o| ≤ 1·vs` (5 mm) | ambiguous (tie) | **보존** |
| 3 | `d_t < d_o` | target | **삭제** |
| 4 | 그 밖 | non-target | **보존** |

`X` = 분류 1 과 3 의 seed. ball 밖 · floor 아래의 seed 는 분류하지 않고 모두 보존한다.

**(e) 삭제와 부호 교정.** `X` 의 voxel 을 distance transform 의 site 목록에서 뺀 뒤 distance transform 을 돈다 (TSDF 는 건드리지 않는다). 그 뒤 집합 `S = X ∪ {후보 중 seed 가 아니고 d_t < d_o − 1·vs 인 voxel}` 에서 `|d| > 1.5·vs` (7.5 mm) 인 voxel 의 값을 `|d|` 로 바꾼다. `|d| ≤ 1.5·vs` 인 voxel (보존된 seed 가 가까이 있는 곳) 은 부호를 그대로 둔다.

**(f) 조회.** 본 field: `d_t(p) = min(coarse(p), fine(p))` (fine 은 window 안에서만). target-removed: window 밖 `d_t(p)`, window 안 `min(f(p), max(d_t(p), b(p)))`, `f` = target-removed tier, `b` = window 경계까지의 거리. target-removed 쪽을 읽는 body 는 contact link 의 sphere 뿐이다 (§4).

## 3. 값

| 항목 | 값 | 출처 |
|---|---|---|
| coarse ESDF voxel | 0.020 m | flag `--voxel`, [R] |
| fine ESDF voxel | 0.005 m | flag `--fine-voxel`, [R] |
| TSDF voxel (두 TSDF 모두) | 0.005 m | flag `--tsdf-voxel`, [C] |
| TSDF truncation: coarse 용 / fine 용 | 0.060 m (= 3.0 × 0.020) / 0.030 m | [C], [R] |
| depth 사용 범위 | 0.05 – 3.0 m | [C] |
| tie (`owned_tie_voxels`) | 1.0 voxel = 5 mm | [C] 기본값, [R] |
| 거리 상한 (`owned_max_dist_voxels`) | 3 voxel = 15 mm | flag, [R] |
| unowned 처리 / ambiguous 처리 | remove / keep | [C] 기본값, [R] |
| ball 여유 · floor 여유 (`target_ball_pad_voxels`) | 1 voxel = 5 mm | [C], [R] |
| ball 반지름 분위수 (`target_ball_quantile`) | 1.0 (최대 거리) | [C], [R] |
| 부호 교정 문턱 | 1.5 voxel = 7.5 mm | [C] |
| `surface` evidence 의 shell · tie | 2 voxel = 10 mm · 1 voxel = 5 mm | [C], [R] |
| seed 판정 띠 | `|tsdf| ≤ 0.9 · (ESDF voxel)` | [C] 의 상수와 주석; 라이브러리 내부는 [미확인] |

## 4. ESDF layer 구성

| layer | voxel | grid | 범위 | 어느 TSDF | 누가 읽나 |
|---|---|---|---|---|---|
| coarse | 20 mm | 128³ | 2.56 m 입방, workspace box (x −0.3…1.2, y −0.9…0.9, z −0.1…1.6 m, robot base frame) 의 중심에 고정 | truncation 60 mm | 모든 robot sphere (`d_t`) |
| fine | 5 mm | 128³ | 0.64 m 입방 (보간 범위 0.635 m), 요청마다 다시 놓음 | truncation 30 mm | 모든 robot sphere (`d_t`), window 안에서 coarse 와 `min` |
| fine target-removed | 5 mm | 128³ | fine 과 같은 window | truncation 30 mm | contact link 의 sphere 만 (`d_t^{\X}`) |

- fine window 위치 [C]: contact link sphere 의 현재 위치와 실행 구간 위치의 AABB (sphere 마다 반지름 + margin + 2 voxel 여유) ∪ 조작 대상 AABB 가 들어가면 그 가운데. 들어가지 않으면 현재 손 → 실행 구간 → 물체 순으로 담는다. 그림의 요청에서 placement 는 `hand_swept` [R].
- contact link [R]: `panda_hand`, `panda_leftfinger`, `panda_rightfinger` — 그림의 요청에서 constraint sphere 170개 중 133개. target-removed 쪽을 읽는 조건 [C]: policy `exclude-authorized`, 쥔 물체 없음, 조작 대상 있음, field 가 target-removed tier 를 가짐. stage 에 따른 조건은 이 항목에서 확인하지 않았다 (A4).
- coarse 해상도의 target-removed tier 는 평가 설정에서 꺼져 있다 [R: 표본 186/186 요청에서 `off`]. 따라서 window 밖에서는 contact link 도 `d_t` 를 읽는다.
- grid 밖의 답 [C]: `+max_distance` (profile 값 0.4 m).
- 기록 배열 [R]: 요청마다 세 layer 의 격자를 float16 으로 저장. 그림은 fine 과 fine target-removed 격자를 그대로 쓴다.

## 5. TSDF 융합 [C]

- backend: cuRobo `Mapper` (block-sparse TSDF). TSDF 를 두 개 둔다: truncation 60 mm (coarse tier 용), 30 mm (fine · target-removed tier 용). 둘 다 voxel 5 mm, 같은 depth 를 적분한다.
- 입력: 요청마다 camera 2대의 depth (third-person, wrist), camera pose 는 robot base frame. RGB 는 쓰지 않는다 (0 으로 넣음).
- 누적: episode 안에서 요청마다 누적한다. 감쇠 없음 (`decay_factor = frustum_decay_factor = 1.0`). episode 가 바뀌면 builder 를 새로 만든다. 그림의 두 요청은 episode 의 7번째 · 9번째 적분 뒤다 [R].
- 융합 방식: voxel 마다 (Σ weight·sdf, Σ weight) 를 저장하고 tsdf = 둘의 비. 관측 1회의 기본 weight 는 1.0 (사용한 cuRobo source 의 `compute_tsdf_weight`). kernel 의 나머지 세부 (coverage 가중, weight 상한) 는 [미확인]. config 의 `max_weight` 는 이 backend 로 전달되지 않는다.
- 로봇 self-filter: self-filter sphere (4,271개) 로 만든 robot mask 의 화소는 depth 를 0 으로 넣는다 = 미관측 (free 로 쓰지 않는다). 그림의 요청에서 mask 화소는 third-person 8,421 / wrist 7,016 [R, ramekin 장면].
- 가려진 영역: 적분되지 않은 voxel 은 미할당으로 남는다 (block-sparse 라 "지나가서 free" 와 "본 적 없음" 을 구별해 저장하지 않는다). 조회에서는 장애물이 없는 것으로 답한다 (`unknown_policy = free`).
- ESDF: tier 마다 TSDF 에서 seed 를 뽑고 (§3 의 띠) distance transform 을 돈다. cuRobo 기본값 (seeding `gather`, solver `pba`) 을 바꾸지 않았다 [C: 설정을 넘기지 않음; 내부 동작은 미확인].

## 6. support plane 과 roi-carve [C]

**support plane (RANSAC).** 융합 cloud 에서 최대 2개, 큰 것부터. 가설 200개 (seed 고정 0, plane 번호마다 +1), inlier 문턱 8 mm, 법선이 +z 에서 25° 넘게 벗어난 가설은 버림, 크기 조건 `max(500, 0.05·N)` 점, 채택한 가설은 inlier 전체에 SVD 로 다시 맞춘다. 쓰이는 곳: (i) inlier 는 non-target sample 에서 빠진다, (ii) ball 의 floor `z_min` = plane z + 5 mm, 그 아래 seed 는 지우지 않는다. target-removed tier 에서 support 는 그대로 장애물이다.

**roi-carve.** 적분 뒤 · seed 전에, 관심 영역 (조작 대상 점의 AABB, 목적지 점의 AABB, 손 실행 경로의 AABB; 각 ± 0.10 m) 안의 점유 TSDF voxel (`weight > 0`, `tsdf ≤ 0.9·vs`; 이 절의 `vs` 는 TSDF voxel 5 mm) 중 이번 frame 의 depth 가 그 뒤를 본 것을 free (`tsdf = +truncation`, weight 유지) 로 쓴다. 판정: voxel 중심을 camera 에 투영, 투영 footprint (반지름 `ceil(0.5·f·vs/z) + 0` px, 8 px 초과면 판정 안 함) 의 모든 유효 화소에서 `관측 depth − voxel depth > truncation + vs` (60 mm TSDF 는 65 mm, 30 mm TSDF 는 35 mm [R]) 이고 중심 화소도 같은 조건. footprint 안의 robot 화소는 세지 않으며 (`ignore`), 중심 화소가 robot 이거나 무효면 판정하지 않는다. camera 하나라도 조건을 만족하면 지운다. 두 TSDF 모두에 적용. ramekin 장면의 요청에서 지운 voxel: 60 mm TSDF 18개 / 30 mm TSDF 87개 [R].

`--scene-obstacle-objects`, `--scene-obstacle-target-cut`, `--esdf-margin 0` 은 field 를 만드는 code 에서 참조되지 않는다 (optimizer 쪽 행 분류 · margin).

## 7. 그림

파일: `fig_a3_slice_on_cabinet.{png,pdf}`, `fig_a3_slice_on_ramekin.{png,pdf}`; 그린 배열은 `slice_<이름>.npz`, 수치는 `slice_<이름>.json`. script: `tools/a3_ownership_slice.py`.

읽는 법: (a) third-person 화면 위의 단면 위치 (수직 평면, voxel 한 겹). (b) `d_t`, (c) `d_t^{\X}` — 같은 평면, 같은 color scale (−20…60 mm), 굵은 선 = `{d ≤ 0}` 의 경계 (seed 값이 정확히 0 이라 0 level 을 이렇게 그렸다), 가는 선 = 10 mm 간격. (d) 그 평면의 seed voxel 분류와 sample. 값은 기록된 fine 격자 그대로이고 보간하지 않았다. (d) 의 non-target sample 은 기록된 cloud 에 §2(b) 규칙을 다시 적용해 얻었고, 개수가 기록과 같다 (2,098 · 1,381). (d) 의 물체 이름 label 은 화면과 높이를 보고 작성자가 붙인 것이다 (simulator ground truth 아님).

| | on_cabinet | on_ramekin |
|---|---|---|
| 장면 | LIBERO-Spatial task 9 (bowl 이 wooden cabinet 위), init 16, 요청 8, seed 7, episode 성공 | LIBERO-Spatial task 5 (bowl 이 ramekin 위), init 17, 요청 6, seed 7, episode 실패 |
| 단면 | x = 0.658 m, −x 방향으로 봄 | y = 0.209 m, +y 방향으로 봄 |
| ball 반지름 / floor z | 67.2 mm / −0.0063 m (table plane + 5 mm) | 74.8 mm / 0.0066 m |
| ball 안 seed (3D) | 2,936 | 2,692 |
| 삭제 `X` (target / unowned) | 1,852 (1,269 / 583) | 2,540 (1,842 / 698) |
| 보존: non-target / ambiguous | 632 / 452 | 1 / 151 |
| `X` voxel 의 `d_t` → `d_t^{\X}` (3D, 중앙값) | 0 → 10.0 mm | 0 → 14.1 mm |
| `X` 중 `d_t^{\X} < 0` 으로 남은 voxel (3D) | 533 (최소 −7.07 mm) | 418 (최소 −7.07 mm) |
| 보존 voxel 의 `d_t^{\X}` | 모두 0 | 모두 0 |
| ball 밖에서 seed 가 바뀐 voxel | 0 | 0 |
| 단면 안: 삭제 / non-target / ambiguous | 85 / 42 / 16 | 124 / 0 / 5 |
| 단면 안 `d ≤ 0` cell: `d_t` → `d_t^{\X}` | 372 → 302 | 382 → 240 |
| `surface` evidence 적용 | 아니오 (sphere fit 물러남) | 아니오 (sphere fit 물러남) |

규칙 대조 [R]: 두 요청의 기록된 target sample 과 다시 만든 non-target sample 로 §2(d) 를 따로 계산하면 기록된 분류와 모두 일치한다 (삭제 seed 가 unowned 583 + target 1,269, unowned 698 + target 1,842 로 나뉘고, 보존된 632 + 452, 1 + 151 voxel 이 모두 non-target · ambiguous 조건을 만족).

그림을 열어 확인한 것:
- **on_cabinet.** (b) 에는 bowl 의 두 벽과 그 아래 cabinet 상판이 있다. (c) 에서 bowl 벽 자리는 양의 거리가 되고 0 경계가 사라진다. bowl 바닥과 상판이 만나는 높이 (z ≈ 0.22–0.23 m) 의 seed 는 non-target · ambiguous 로 보존되고 상판은 ball 안팎에서 그대로 `d ≤ 0` 이다. 이 장면에서 cabinet 상판은 support plane 으로 잡히지 않았으므로 (plane 은 table 하나) 상판이 남은 것은 ownership 의 결과다. 5 mm 해상도에서 보존된 층이 bowl 의 안쪽 바닥인지 상판인지는 구별되지 않는다. ball 안 상판 아래쪽 (z < 0.21 m) 의 삭제 seed 452개는 모두 unowned (두 sample 집합에서 15 mm 넘게 떨어짐) 이고, 그 자리는 (c) 에서 더 큰 음수로 남았다.
- **on_ramekin.** (c) 에서 bowl 은 왼쪽 벽 일부 (ambiguous seed 3개 주변) 를 빼고 풀린다. **그러나 ramekin 도 함께 풀렸다**: 이 요청의 target sample 300개는 z = −0.0001…0.087 m 에 걸쳐 있어 (table plane z = −0.011 m) bowl 아래 ramekin 의 보이는 벽을 포함하고, 단면의 x ≈ 0.51 m 기둥이 floor 까지 삭제됐다. 삭제 seed 2,540개 중 z < 0.02 m (이 장면에서 bowl 안쪽 바닥으로 읽은 높이보다 아래) 인 것이 304개 (target 138, unowned 166) 다. ball 근처의 non-target sample 은 5개뿐이었다. 남은 것은 floor 아래 · 근처의 seed 다. 즉 grounding 이 붙은 두 물체를 한 물체로 잡으면 ownership 은 둘을 가르지 못한다.

## 8. 평가 run 에서의 빈도 [R]

LIBERO-Spatial run 의 요청 1,375개 중 5개마다 1개 (275개) 를 읽었다.
- target-removed tier 가 있는 요청 187 / 275, 모두 `ball_owned`. 나머지 88개는 tier 없음 (쥔 뒤 또는 대상 없음; 사유별로 나누지 않았다).
- ownership 기록이 있는 186개에서 ball 안 seed 합계 대비: 삭제 66.9 %, non-target 보존 20.9 %, ambiguous 보존 12.2 %.
- non-target sample 의 target 제거 방식: `indices` 41, `proximity` 145.
- `surface` evidence 가 실제로 적용된 요청 46 / 186 (sphere fit 이 받아들여진 요청). 나머지 140개는 proximity 근거 그대로.
- 다른 11개 run 의 기록은 읽지 않았다.

## 9. 본문 문장과 다른 점

본문: "Ownership is assigned to the nearest target or non-target surface sample; voxels assigned to neighboring surfaces remain obstacles."

1. 최근접 비교만이 아니다. 두 sample 집합에서 모두 15 mm 넘게 떨어진 seed 는 (어느 쪽에도 배정하지 않고) **삭제**하고, 두 거리 차가 5 mm 이하인 seed 는 **보존**한다.
2. 판정 범위는 exclusion ball 안 · floor 위뿐이다. 그 밖의 seed 는 판정 없이 보존된다.
3. `d_t^{\X}` 는 fine window (0.64 m) 안에서만 `d_t` 와 다르다. coarse 해상도의 target-removed layer 는 평가 설정에 없다.
4. seed 삭제 뒤 부호 교정이 있고, 보존된 seed 에서 7.5 mm 안의 삭제 voxel 은 음수로 남는다 (위 표).
5. non-target sample 에 target 자신의 표면 점이 섞일 수 있다 (`proximity` 는 target 점에서 5 mm 안만 뺀다). 이를 줄이는 `surface` evidence 는 sphere fit 이 받아들여진 요청에만 적용된다 (§8). bowl 표면 위에 non-target sample 이 놓이고 그 주변의 bowl seed 가 보존된 요청을 기록에서 보았다 (예: task 5 init 16 요청 7; 그림으로 넣지 않았고 ground truth 와 대조하지 않았다).
6. 이웃이 장애물로 남는 것은 그 이웃이 target sample 에 들어 있지 않을 때다. on_ramekin 기록에서는 받치는 ramekin 의 보이는 벽이 target sample 에 들어 있어 함께 삭제됐다.

## 10. 확인하지 못한 것

- cuRobo 내부: seed 띠 0.9 voxel, seeding · distance transform 방식, 적분 weight 의 세부. 설정값과 일부 source 만 읽었고 실행해 재지 않았다.
- 그림의 물체 이름 (bowl, cabinet top, ramekin wall) 은 ground truth 로 대조하지 않았다.
- stage 별로 어느 body 가 어느 field 를 읽는지 (A4 의 범위).
- 줄 단위 code 는 현재 checkout 에서 읽었다. field 를 만드는 file 은 run 의 commit 과 같고, 설정 · pipeline file 은 그 뒤 기본 꺼짐 option 이 추가된 차이가 있다 (ownership 경로는 바뀌지 않음).
- SafeLIBERO run 의 기록은 읽지 않았다 (flag 집합은 12개 run 이 같다).

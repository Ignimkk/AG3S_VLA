# 실물 RB-Y1 데이터 수집 사양 (UPC 용, 실물 시험 전 추가 수집)

> 작성: SDM `rby1-real` 세션, 2026-11-19 13:3x KST.
> 대상: UPC 에서 수집을 맡는 사람과 UPC Claude. 이 문서만 보고 수집 · 저장 · 자체 검사 · 보고까지 할 수 있게 썼다.
> 이전 사양 `DATA_REQUEST_CALIB_AND_COLLECTION_KO.md` 의 C · D 절을 대체한다. sidecar 형식 (D 절) 은 그대로 쓰고, 바뀐 곳만 다시 적었다.
> 순서: **head 위치 보강 촬영 (`UPC_CALIB_RESHOOT_KO.md`, 약 15 분) 을 먼저 하고, 같은 날 같은 카메라 설정으로 수집한다.**

---

## 0. 이번 수집의 목적과 지난 수집에서 배운 것

**목적:**
1. 정책 (pi0.5) 을 다시 학습한다. 블록 3 개와 컵 3 개 중 지시한 하나를 집어 바구니에 넣는 과제다.
2. AG3S 를 검증한다. depth 와 관절로 장면을 다시 만들고, "대상 vs 장애물" 정답과 장애물 회피 상황을 얻는다.

**지난 수집 (red_block 64 ep, basket 12 ep) 의 문제와 이번 대응:**

| 문제 | 영향 | 이번 대응 |
|---|---|---|
| basket 12 ep 의 문장이 모두 "right cup" | 정책이 늘 오른쪽 컵으로 가는 습관을 배울 수 있다. 세 컵을 구분하는 학습 신호가 없다 | left · middle · right 를 고르게 (1.1) |
| red_block 은 움직임 시작에서 잘렸고 ep000 (준비 자세 시작) 을 뺐다 | 실물 시험 때 시작 자세를 따로 맞춰야 했다 | 준비 자세 근처에서 시작하고 자르지 않는다. 평균 시작 자세는 SDM 이 데이터에서 구한다 (2.1) |
| 카메라와 관절 사이 시간차 20–83 ms | 움직이는 손이 depth 지도에 잔상으로 남았다 | frame 마다 카메라별 시각과 로봇 시각을 함께 남긴다 (3.2) |
| 장애물이 경로 옆에 있는 장면이 적다 | 회피가 필요한 상황을 정책도 AG3S 도 덜 봤다 | 배치의 30% 이상을 장애물 근접 배치로 (1.3) |
| 컵 수 12 ep | 과제당 데이터가 부족하다 | 과제당 50 ep 이상 (1.2) |

---

## 1. 과제와 배치

### 1.1 과제 문장 (정확히 이 형식, 대소문자 포함)

| 과제 | 문장 |
|---|---|
| 블록 | `Pick up the red block and place it in the basket` (red 대신 green · blue) |
| 컵 | `Pick up the left cup and place it in the basket` (left 대신 middle · right) |

- **컵의 left · middle · right** 는 로봇 시점에서 테이블 전체의 왼쪽부터 센다. 그 episode 시작 때 테이블에 남아 있는 컵만 센다.
  - 컵이 둘만 남았으면 `left` · `right` 만 쓴다.
  - 셋일 때 가운데 컵이 `middle` 이다.
- 컵끼리 좌우로 **10 cm 이상** 떨어뜨린다. 어느 컵이 left 인지 사람이 바로 알 수 있어야 한다.
- 한쪽 (예: 로봇 오른쪽) 에 컵 두 개가 있는 배치를 **일부러 포함한다** (컵 episode 의 30% 정도).
  - 같은 쪽에 비슷한 물체가 둘 있을 때 대상을 잘못 고르는지 측정하는 데 쓴다.

### 1.2 양과 순서

| 과제 | episode 수 (성공 기준) |
|---|---|
| red · green · blue block | 각 50 이상 |
| left · middle · right cup | 각 50 이상 |
| 합 | 300 이상 |

- 과제를 섞어서 수집한다 (예: 배치 하나에서 블록 하나 → 다음 배치에서 컵 하나 …). 한 과제만 몰아서 찍으면 그날의 조명이나 위치 습관이 과제와 섞인다.
- 실패한 episode 도 버리지 않는다. `success: false` 로 남긴다.

### 1.3 배치

- **기본:** 가운데 바구니 1 개, 좌우에 컵 3 개와 블록 3 개를 흩어 놓는다.
- **episode 마다 배치를 바꾼다.** 물체 위치를 5–15 cm 씩 바꾸고 돌린다. 바구니도 가끔 ±5 cm 옮긴다.
- **장애물 근접 배치 (전체의 30% 이상):** 대상 물체와 바구니 사이 운반 경로, 또는 대상 물체 옆 5–10 cm 에 다른 물체 (컵 · 블록 또는 풀 같은 물건) 를 둔다.
  - 시연자는 그 물체를 피해서 옮긴다.
  - meta 의 `layout_tags` 에 `obstacle_path` 또는 `obstacle_beside` 를 적는다.
- 배치마다 `layout_id` 를 붙인다. 같은 배치를 여러 episode 에 쓰면 같은 값이다.
- **배치 사진:** 배치를 바꿀 때마다 시작 전 head 화면 1 장이 sidecar 첫 frame 으로 남는다. 따로 찍을 필요는 없다.

### 1.4 손과 안 쓰는 팔

- 물체가 로봇 오른쪽이면 오른손, 왼쪽이면 왼손으로 집는다. `hand` 에 적는다.
- 안 쓰는 팔은 준비 자세 그대로 둔다. 그리퍼는 열어 둔다. 그 팔의 leader arm 은 만지지 않는다.

---

## 2. episode 진행

### 2.1 시작과 끝

1. **준비 자세 근처에서 시작한다.** torso · head 는 `collect/env.sh` 값 그대로 두고, 팔은 leader arm 으로 준비 자세 근처에 둔다.
   - 정확히 같은 자세일 필요는 없다 (leader arm 으로는 매번 똑같이 돌아갈 수 없다). 도달 확인도 하지 않는다.
   - 대신 매번 비슷한 영역에서 시작한다: 손이 테이블 위 15 cm 이상, 물체에서 떨어진 곳, 그리퍼 열림.
   - 실제 시작 자세는 `joints24.npy` 첫 행에 남는다. SDM 이 모든 episode 의 평균 시작 자세를 계산한다. 실물 시험 때는 로봇을 그 평균 자세로 옮긴 뒤 정책을 시작한다 (11-14 방식).
2. 녹화를 시작하고 **1 초 기다린 뒤** 움직이기 시작한다. 정지 frame 이 몇 개 있어야 시작 자세와 장면을 깨끗이 얻는다.
3. 집기 → 들기 → 바구니 위로 옮기기 → 놓기 → **준비 자세 근처로 손을 되돌린다.**
4. 손이 물체에서 떨어지고 1 초 뒤 녹화를 멈춘다.
- **episode 를 자르지 않는다.** 꼭 잘라야 하면 자른 시작 · 끝 frame 번호를 conversion manifest 에 남긴다.

### 2.2 시연 방식

- 한 번에 부드럽게 움직인다. 멈칫하거나 되돌아가지 않는다. 정책은 시연의 속도와 망설임까지 배운다.
- 운반 중에는 다른 물체 위 5 cm 이상을 지나간다. 장애물 근접 배치에서는 옆으로 돌아간다.
- 다른 물체를 건드리거나 넘어뜨렸으면 episode 를 버리지 말고 `contact_note` 에 적는다 (무엇을, 언제쯤).

---

## 3. 저장 형식

### 3.1 정책 데이터 (지금과 같음)

- LeRobot 형식, 15 fps.
- 카메라 3 개: ZED 왼쪽 눈 crop 640×480, 손목 D435i ×2 640×480. 모두 RGB.
- state · action 16D: 양팔 7+7, 그리퍼 2. 지금 `collect/record.sh` 그대로다.

### 3.2 sidecar (AG3S 용, 이전 D 절 + 추가 두 가지)

```
<dataset_root>/sidecar/<원본 episode 이름>/
  head_left/<frame_index:06d>.png     # uint8 1280×720, 정책용 raw frame (crop 전) 왼쪽 절반을 흑백으로
  head_right/<frame_index:06d>.png
  left_depth/<frame_index:06d>.png    # uint16 640×480, color-aligned, raw 값
  right_depth/<frame_index:06d>.png
  frames.csv      # 아래
  joints24.npy    # (N, 24) 모든 frame (15 fps), rad, SDK 이름 순서
  gripper_raw.npy # (N, 2)
  meta.json       # 3.3
```

- head 좌 · 우와 손목 depth 는 **5 fps** (`frame_index % 3 == 0`) 로 저장한다. 같은 frame 번호에 넷 다 있어야 한다.
- **추가 1, `frames.csv` 의 열:**
  - `frame_index`, `saved` (0/1)
  - `t_robot`: 관절을 읽은 시각
  - `t_head`, `t_left`, `t_right`: 각 카메라 frame 이 **찍힌** 시각
    - D435i 는 `frame.get_timestamp()` (global time 이면 표시).
    - ZED 는 UVC 가 frame 을 받은 시각.
  - `t_write`: 저장 시각
  - 모든 시각은 같은 단조시계 (s) 기준이다. 시계를 바꿔야 하면 `meta.json` 에 변환식을 적는다.
- **추가 2, 관절 시각 맞추기:** 가능하면 카메라 frame 이 찍힌 시각에 가장 가까운 관절값을 같은 행에 둔다.
  - 그게 어려우면 관절을 지금처럼 읽되, 위 시각들만 정확히 남긴다. SDM 이 보간한다.

### 3.3 `meta.json` (episode 마다)

| 필드 | 예 |
|---|---|
| `task` | `"Pick up the left cup and place it in the basket"` |
| `hand` | `"right"` / `"left"` |
| `target_object` | `block_red` · `block_green` · `block_blue` · `cup_1` · `cup_2` · `cup_3` (카메라에 안 보이는 컵 바닥에 번호를 적어 두고, 늘 같은 컵에 같은 번호) |
| `target_desc` | `"left cup"`, `"red block"` (문장에 쓴 말 그대로) |
| `n_cups_on_table` | episode 시작 때 테이블의 컵 수 (3 / 2 / 1) |
| `destination` | `"basket"` |
| `object_side` | 대상 물체가 놓인 쪽 `left` / `right` (로봇 시점) |
| `layout_id` | 배치 번호 |
| `layout_tags` | `["obstacle_path"]`, `["obstacle_beside"]`, `["two_cups_same_side"]` 또는 `[]` |
| `start_pose` | `"ready"` |
| `success` | `true` / `false` |
| `contact_note` | 건드린 것이 없으면 `""` |
| `calib_session` | `"head2_1120"` 같이 그날 calibration 세션 이름 |
| `exposure` | 세 카메라의 노출 · WB 고정값 (calibration 때와 같아야 한다) |
| `depth_scale` | D435i 두 대의 `depth_scale` |
| `operator_note` | 그 밖의 특이사항 |

---

## 4. 카메라 · 조명

- 노출 · white balance 는 **calibration 때와 같은 고정값** 이다. 수집 도중 바꾸지 않는다.
- 카메라 장착을 건드렸으면 그 뒤 episode 는 calibration 을 다시 해야 쓸 수 있다. 즉시 기록하고 SDM 에 알린다.
- 테이블 위 조명을 고정한다. 창가 햇빛이 들어오면 커튼을 친다.

---

## 5. AG3S 검증용 짧은 촬영 (수집 날 15 분)

정책 학습에는 쓰지 않는다. 같은 sidecar 형식으로 몇 초씩 녹화한다 (`meta.json` 의 `task` 는 `"static"`).

| # | 장면 | 수 |
|---|---|---|
| 1 | 과제 배치를 그대로 두고 로봇은 준비 자세. 배치를 바꿔 가며 | 10 |
| 2 | 물체 하나만 테이블에 둔다 (컵 하나, 블록 하나, 바구니) | 물체마다 2 |
| 3 | 바구니 위치만 조금씩 바꾼 장면 | 3 |

---

## 6. UPC 에서 할 자체 검사 (episode 마다 자동, 하루 끝에 요약)

| # | 검사 | 기준 |
|---|---|---|
| 1 | LeRobot frame 수와 `joints24.npy` 행 수 | 같다 |
| 2 | sidecar 저장 frame | head_left · head_right · left_depth · right_depth 의 파일 수가 같고 `saved == 1` 행 수와 같다 |
| 3 | 시각 | 각 열이 단조 증가한다. `|t_head - t_robot|` 와 `|t_left - t_robot|` 의 중앙값 · 최대를 기록한다 (기준 없음, 보고용) |
| 4 | depth | 손목 depth 의 0 아닌 화소 비율 ≥ 50% (테이블이 보이는 frame 에서) |
| 5 | 관절 | NaN 없음. 첫 frame 의 관절값을 하루 요약에 남긴다 (기준 없음, 보고용) |
| 6 | meta | 3.3 의 필드가 모두 있다. `task` 문장이 1.1 형식과 정확히 같다 |
| 7 | 남은 물체 수 | `n_cups_on_table` (그리고 남은 물체를 세는 다른 필드) 가 시작 head 사진과 맞는다. **11-15 basket 수집에서 `remaining_before.cups` 가 ep003 부터 0 으로 남았는데 사진에는 컵이 있었다. 수집 code 를 먼저 고친다** |

- 실패한 episode 는 그 자리에서 다시 찍는다. 다시 찍을 수 없으면 `operator_note` 에 이유를 적는다.
- 하루 끝 요약 (`collect_summary_<날짜>.md`) 에 적을 것:
  - 과제별 episode 수 (성공 · 실패)
  - 배치 수, `layout_tags` 별 수
  - 시각 차 분포
  - 검사 실패 수

---

## 7. 저장 · 전송

- 지금처럼 **episode 마다 로컬 PC 로 옮긴다.** 로컬 PC 에서 파일 수와 크기를 확인한 뒤에만 UPC 쪽을 지운다.
- 저장량은 episode 하나 (약 15 s) 에 sidecar 약 100–150 MB 다. 300 ep 이면 약 30–45 GB.
- SDM 으로는 하루 단위로 올린다: LeRobot 데이터셋, sidecar 전체, `collect_summary`, calibration 폴더. 올린 경로를 보고에 적는다.

---

## 8. 보고 (UPC Claude → 사용자 → SDM)

- 수집 날짜 · 시간과 calibration 세션 이름
- 6 절 하루 요약
- 바뀐 것: 노출 값, 카메라 · bracket 을 만졌는지, 준비 자세 값
- 문제가 있었던 episode 와 이유
- SDM 에 올린 경로

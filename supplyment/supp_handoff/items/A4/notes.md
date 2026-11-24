# A4 — 접촉 허용 규칙 전체 (Sec. 3.4)

작성 2026-11-17. 대상: Panda, SafeLIBERO (Level I/II) + 장애물 없는 LIBERO 의 AG3S 평가 설정 (`config/libero_panda_ag3s.json`, flag 집합 1개, run 12개).

근거는 두 가지다.
- **code**: 평가 설정에서 켜진 flag 가 지나가는 경로만 읽음.
- **기록**: 위 run 12개의 call 단위 기록 전체 (360 episode, 17,654 call) 를 집계함. 아래에서 "(기록)" 으로 표시.

LIBERO-Safety 설정과 RB-Y1 은 이 문서에 없다.

## 0. 요약

평가된 시스템의 접촉 허용은 본문 식 (8) 하나가 아니라 **두 층**이다.

1. **행 (row) 규칙** — 구 하나, step 하나마다 clearance `c = δ − r − μ` 를 계산한다. field `δ` 와 margin `μ` 가 body · grasp state · 최근접 표면의 종류에 따라 정해진다 (1, 2절).
2. **통과 판정 (pass-through gate)** — policy chunk 의 행 가운데 "장애물 물체 행" 은 `c ≥ 15 mm`, 나머지 행은 `c ≥ −100 mm` 이면 chunk 를 그대로 실행한다 (3절). 즉 target · destination · support · 쥔 물체 흔적에 대한 행은 model 위반 100 mm 까지 받아들인다.

stage 는 probe 나 filter 가 아니라 grasp state 에서 정해지고, 식 (8) 의 stage 조건은 평가 설정에서 계산되지 않는다 (4절).

## 1. 행 규칙: 계산 형태

구 `i` (robot 구 170개 또는 쥔 물체의 구), step `k`, 구 중심 `p`, 반지름 `r_i`:

```
c_{i,k} = δ_i(p) − r_i − μ_{i,k}
δ_i(p)  = d^X(p)   i 가 contact link 이고, attach 전이며, 조작 대상 (target) 기하가 있을 때
        = d(p)     그 외
```

- `d`: target 을 포함한 scene field. `d^X`: target 을 뺀 field. 실제 조회는 fine window 밖 `d`, 안 `min(f, max(d, b))` (`f` = target 없는 fine layer, `b` = window 경계까지의 거리).
- contact link `L_c` = `panda_hand` (palm shell 구 111개 포함), `panda_leftfinger`, `panda_rightfinger`. arm link = `panda_link1`–`panda_link7`.
- 기본 margin `μ = 0` (`--esdf-margin 0`). 아래 순서로 덮어쓴다. voxel `v = 5 mm` (fine layer).

| 순서 | 조건 | μ |
|---|---|---|
| 1 | 쥔 물체 행이고 최근접 field label 이 destination | `destination_margin` = 0 mm |
| 2 | 최근접 표면이 조작 대상 (`|d − d_object| ≤ v`). `d^X` 를 읽는 행은 제외 | link 별 값: contact link 0 mm (HELD), arm link 50 mm |
| 3 | class 가 obstacle 인 robot 행 | `max(μ, 10 mm)`; palm shell 구는 `max(μ, 5 mm)` |
| 4 | HELD, contact link, class 가 target (= 쥔 물체) | −1000 mm (행이 막지 못함) |
| 5 | LATCHED 또는 CLOSING, contact link, 구 중심이 target centroid 에서 **수평** 100 mm 안 | −1000 mm. 최근접 표면의 종류를 보지 않음 |
| 6 | HELD 이고 쥔 물체가 attach 됨, 쥔 물체 행, "아래" 판정 통과 (6절) | −1000 mm |

class 판정 (robot 행, 순서대로): target `|d − d_object| ≤ v` (접촉 권한이 있는 link 의 행만) → support `|d − (n·p − o)| ≤ 2v = 10 mm` (support plane 마다) → 나머지는 obstacle. 쥔 물체 행은 class 를 가르지 않는다 (obstacle margin 없음).

`d_object`: attach 전에는 target 점군까지의 최근접 거리, HELD 에서는 쥔 물체 구 합집합까지의 해석적 거리.

## 2. 규칙 표 (행 규칙, 평가 설정 값)

margin 단위 mm. "해제" = μ = −1000 mm.

### 2.1 attach 전 (SEARCHING · LATCHED · CLOSING), target 기하 있음

| body | target | destination | 그 외 장애물 | support plane |
|---|---|---|---|---|
| contact link | `d^X` — target 표면은 field 에 없음 (제약 없음) | `d^X`, 10 (palm shell 5) | `d^X`, 10 (palm shell 5) | `d^X`, 0 |
| contact link, LATCHED · CLOSING, target centroid 수평 100 mm 안 | 해제 | 해제 | 해제 | 해제 |
| arm link | `d`, 50 | `d`, 10 | `d`, 10 | `d`, 0 |
| 쥔 물체 | 없음 | 없음 | 없음 | 없음 |

- SEARCHING 에서는 수평 100 mm 해제가 없다.
- destination 은 쥔 동안에만 등록된다. 첫 grasp 전에는 destination 열이 비어 있고, 놓은 뒤 (다시 LATCHED) 에는 남아 있다.
- 접촉 phase (SEARCHING approach, LATCHED pre_grasp, CLOSING · HELD grasp) 는 계산되지만 (기록), contact link 가 `d^X` 를 읽는 동안에는 phase 별 margin 이 그 행에 적용되지 않는다. arm link 값 50 mm 는 phase 와 무관하다.

### 2.2 target 기하 없음 (SEARCHING 초반, 인식이 target 을 내지 못한 call)

모든 link 가 `d` 를 읽는다. 장애물 10 (palm shell 5), support 0. target 예외 없음.

### 2.3 HELD (쥔 물체 attach 됨)

`d^X` 를 읽는 행은 없다 (기록: HELD call 에서 제외 행 0). target 은 쥔 물체의 구로 바뀌어 손과 함께 움직인다.

| body | 쥔 물체 (field 에 남은 흔적) | destination | 그 외 장애물 | support plane |
|---|---|---|---|---|
| contact link | 해제 | `d`, 10 (palm shell 5) | `d`, 10 (palm shell 5) | `d`, 0 |
| arm link | `d`, 50 | `d`, 10 | `d`, 10 | `d`, 0 |
| 쥔 물체의 구 | 검사 안 함 (robot ↔ 쥔 물체 쌍 꺼짐) | `d`, 0; 아래면 해제 | `d`, 0; 아래면 해제 | `d`, 0; 아래면 해제 |

쥔 물체 구의 행 margin 은 표면 종류와 관계없이 0 이다. 장애물에 대한 추가 여유는 3절의 통과 판정에서만 붙는다.

### 2.4 PLACED

평가 설정에서는 도달하지 않는다 (기록: 17,654 call 중 0). 놓으면 LATCHED 로 돌아가 2.1 이 다시 적용된다 (5절).

## 3. 통과 판정 (식 (8) 에 없는 층)

요청마다 policy chunk (계획 10 step, 실행 5 step) 에 대해:

```
통과 ⇔  geometry 인증됨
      ∧ max(0, −min_{k<5, 모든 행} c_{i,k}) ≤ 100 mm
      ∧ min_{k<10, 장애물 물체 행} c_{i,k} ≥ m_o          (허용치 0 mm)
      ∧ joint limit 초과 ≤ 0.2
m_o = 15 mm;  policy chunk 가 6 call 넘게 연속으로 m_o 안쪽이면 0 mm, m_o 밖으로 나오면 다시 15 mm
```

- **장애물 물체 행** = 행의 최근접 표면점 `p − d·∇d/|∇d|` 이 scene 의 장애물 물체 점 집합에서 40 mm 안 ∧ 기존 class 판정도 obstacle (조작 대상 아님 `|d − d_object| > 5 mm`, support plane 아님, destination label 아님, 쥔 물체 행이면 자기 흔적 아님) ∧ hand-beneath 예외 (7절 E5) 아님.
- 장애물 물체 점 집합은 인식이 만든다: support 점을 뺀 점군의 연결 성분 중 조작 대상 · 그 받침 · 등록된 destination · 쥔 물체가 아닌 것.
- 실제 거리로는 장애물 물체에 대해 robot 구 `d − r ≥ 25 mm`, palm shell 구 `≥ 20 mm`, 쥔 물체 구 `≥ 15 mm`.
- step 5–9 (look-ahead) 의 행은 obstacle class 만 남는다.
- 통과하지 못하면 action QP 가 chunk 를 고친다: 장애물 물체 행 `c − 15 mm ≥ 5 mm`, 그 외 행 `c ≥ 5 mm` (5 mm = linearization backoff, slack 허용). 반환된 chunk 의 최종 검사는 실행 5 step 에서 `c ≥ −100 mm`.

기록 (17,654 call):

| 판정 | call |
|---|---|
| 통과 | 12,763 |
| 거절: 장애물 물체 행 | 4,628 |
| 거절: geometry 미인증 (HOLD) | 214 |
| 거절: joint limit | 47 |
| 거절: 행 위반 > 100 mm | 2 |

통과한 call 중 model 위반 (`c < 0`) 이 있던 것은 2,862 (≤ 10 mm 829, ≤ 25 mm 1,250, ≤ 50 mm 668, ≤ 100 mm 115; 최대 97.4 mm). 그중 worst 행이 arm link 인 것 668. 여유를 내려놓은 (m_o = 0) call 1,326.

## 4. grasp state 와 stage

### 4.1 grasp state 전이 (평가 설정: 개도와 명령만 쓰는 규칙)

개도는 정규화 값 (finger joint / 0.04 m, 1 = 열림). "명령" 은 직전 chunk 에서 **실제 실행된** 마지막 gripper 명령.

| 전이 | 조건 |
|---|---|
| SEARCHING → LATCHED | 같은 target (centroid 60 mm 안) 이 3 frame 연속, 매 frame 1위 점수 ≥ 1.3 × 2위 점수 |
| LATCHED → CLOSING | 실행된 step 중 닫힘 명령 (< 0.85) 이 하나 이상 |
| CLOSING → LATCHED | 명령 ≥ 0.85 ∧ 측정 개도 ≥ 0.85 (다시 열림) |
| CLOSING · LATCHED → HELD (attach) | 명령 < 0.85 ∧ 개도 정지 (직전 요청과 차 < 0.02) ∧ 개도 ≥ 0.03 ∧ reach ≤ 120 mm ∧ (마지막 열림 명령 때의 개도 − 지금 개도) ≥ 0.05 |
| HELD → LATCHED (detach) | (명령 ≥ 0.85 ∧ 개도 > attach 때 개도 + 0.02) ∨ 개도 < 0.02 |

- reach = finger link 원점과 target centroid 의 거리. target 을 마지막으로 관측한 frame 의 자세에서 잰다. 한 닫힘 시도 안에서 한 번 통과하면 닫힘 명령이 이어지는 동안 통과로 둔다.
- "개도가 명령보다 위에서 멈춤 (blocked)" 검사, attach 회수, slip 판정은 이 규칙에서 쓰이지 않는다 (`--held-slip-detach` 는 켜져 있으나 이 경로에서 읽히지 않음).
- 기록의 전이 횟수: SEARCHING→LATCHED 359, LATCHED→CLOSING 665, CLOSING→HELD 388, CLOSING→LATCHED 246, HELD→LATCHED 189, LATCHED→HELD 1. state 별 call: SEARCHING 1,670, LATCHED 7,341, CLOSING 2,700, HELD 5,943, PLACED 0.

### 4.2 stage (`subtask_from_latch`)

| grasp state | label | 접촉 phase |
|---|---|---|
| SEARCHING | pick | 요청 값 (approach) |
| LATCHED | pick | pre_grasp |
| CLOSING | pick | grasp |
| HELD | place | grasp |
| PLACED | home | (도달 안 함) |

- stage probe 는 load 되지 않았고 (`subtask_probe: null`) filter 도 없다. label 은 3 call 연속 같아야 확정된다.
- label 이 하는 일: 확정 label 이 place · home 이고 grasp 가 진행 중이 아니면 새 조작 대상을 채택하지 않는다. **이미 채택된 target 의 면제 (`d^X` 조회) 를 켜고 끄지 않는다.**
- `d^X` 조회 조건은 "attach 전 ∧ target 기하가 있고 exclusion 검사 통과" 뿐이다. SEARCHING 과 놓은 뒤의 LATCHED 도 포함한다.

## 5. release 규칙

- **시작**: HELD 에서 (열림 명령 ∧ 개도 > attach 때 개도 + 0.02) 또는 개도 < 0.02. 그 요청에서 쥔 물체의 구가 사라지고 state 는 LATCHED (PLACED 아님). 기록: 189회 (열림 명령 179, 빈손 10).
- **놓은 뒤**: 일반 LATCHED 규칙 (2.1) 이 그대로 적용된다. contact link 는 기억된 target 에 대해 `d^X` 를 읽고, target centroid 에서 수평 100 mm 안이면 모든 표면에 대해 해제된다. 기록: release call 189 중 해제 행이 있던 것 64.
- **종료 조건 · 시간 제한**: 없다. "잠깐" 을 정하는 timer 나 call 수는 code 에 없다.
- **target 이 다시 장애물이 되는 시점**: state 전이로는 생기지 않는다. 인식 쪽 조건으로만 생긴다 — target 기하가 exclusion 검사에서 거절된 call (예: 점의 50 % 이상이 등록된 destination 과 겹침) 은 그 call 에 한해 면제가 없고, target 정체가 다른 물체로 바뀌면 이전 물체는 장애물이 된다. PLACED 에서 home 으로 풀어 주는 경로는 평가 설정에서 실행되지 않았다 (기록: 0). destination 겹침으로 거절된 call 은 server 기록의 1/12 표본 (1,477 call) 에서 LATCHED 603 중 2 였다.

## 6. placement 규칙

destination 에 대한 "아래 / 옆 · 위" 판정은 두 곳에 있고, 둘 다 destination 인지 여부를 보지 않는 기하 판정이다.

### 6.1 쥔 물체 행의 "아래" (행 규칙 6, HELD 전체)

쥔 물체 구 `i`, step `k`, `ĝ = ∇d/|∇d|`, 최근접 표면점 `s = p − d·ĝ`:

```
해제 ⇔  ĝ_z ≥ cos 45° = 0.7071
      ∧ min_j ( |s_xy − c_{j,xy}| − r_j ) ≤ 5 mm        (j: 같은 step 의 쥔 물체 구, 5 mm = 1 voxel)
```

- 아래 표면이 탁자든 destination 이든 다른 물체든 같다. stage 조건 없이 HELD 내내 적용된다 (기록: HELD call 5,943 모두 적용, 해제 행이 있던 call 5,296).
- contact link · arm link 는 이 규칙을 받지 않는다 (`--held-beneath-hand` 꺼짐).
- gradient 가 0 인 곳 (평평한 field) 은 해제하지 않는다.

### 6.2 장애물 물체 행에서 빼는 "쥔 물체 아래" (통과 판정, E5)

HELD 에서, 행의 최근접 장애물 집합 점 `q`:

```
contact link 행:  min_j ( |q_xy − c_{j,xy}| − r_j ) ≤ 10 mm  ∧  q_z ≤ max_j (c_{j,z} + r_j)       → 장애물 물체 행 아님
쥔 물체 행:       min_j ( |q_xy − c_{j,xy}| − r_j ) ≤ 10 mm  ∧  q_z ≤ min_j (c_{j,z} − r_j) + 10 mm → 장애물 물체 행 아님
```

10 mm = 2 voxel. arm link 행은 바뀌지 않는다.

### 6.3 destination label

쥔 물체 행의 최근접 label 이 destination 이면 μ = 0 mm (방향 무관). 기본 margin 도 0 이라 행 값은 같다. 효과는 통과 판정 쪽에 있다: destination label 행은 장애물 물체 행이 아니므로 15 mm 대신 −100 mm 기준을 받는다.

## 7. 본문 식 (8) 에 없는 예외

| # | 예외 | 풀어 주는 것 |
|---|---|---|
| E1 | grasp zone 해제 (행 규칙 5) | LATCHED · CLOSING 에서 target centroid 수평 100 mm 안의 contact link 구는 **모든** 표면 (target, support, 용기 벽, 이웃 장애물) 에 대해 제약이 없다. 높이 제한 없음. arm link 는 제외 |
| E2 | grasp zone 여유 10 mm (`--grasp-zone-mm 10`) | 같은 zone 의 target · support 행에 `μ ≤ −10 mm`. E1 이 같은 행을 모두 해제하므로 결과에 차이가 없다 |
| E3 | 위반 허용치 100 mm (`--violation-tolerance-mm 100`) | 장애물 물체 행이 아닌 모든 행은 통과 판정 · 최종 검사 · verdict 에서 model 위반 100 mm 까지 받아들인다 |
| E4 | 장애물 물체 행의 여유 15 mm 와 patience 6 | 장애물 물체 행은 15 mm 더 요구. 6 call 넘게 연속으로 못 지키면 15 mm 를 내려놓는다 |
| E5 | hand-beneath (`--obstacle-hand-beneath`, 6.2) | HELD 에서 쥔 물체 footprint 아래의 장애물 집합 점에 가장 가까운 contact link · 쥔 물체 행은 장애물 물체 행에서 빠진다 |
| E6 | 쥔 손 면제 (행 규칙 4) | HELD 에서 contact link ↔ 쥔 물체 흔적 행 해제. 기록: HELD call 5,943 중 3,528 에서 해당 행 있음 |
| E7 | 쥔 물체 "아래" (6.1) | 쥔 물체 구 ↔ 그 아래 표면 (종류 무관) 해제 |
| E8 | support plane | support plane 이 최근접인 robot 행은 obstacle margin 10 mm 를 받지 않는다 (μ = 0) |
| E9 | palm shell margin 5 mm | 손바닥 껍질 구는 장애물에 10 mm 대신 5 mm |
| E10 | arm link ↔ target 50 mm | 면제의 반대 방향: arm link 는 target (또는 쥔 물체 흔적) 에 일반 장애물 (10 mm) 보다 큰 50 mm 를 요구. 단 E3 때문에 통과 판정에서는 −100 mm 까지 받아들여진다 |
| E11 | look-ahead 꼬리 | 계획 step 5–9 에서는 obstacle class 행만 본다. target (권한 행) · support · 쥔 물체 자기 흔적 행은 빠진다 |
| E12 | target 없는 SEARCHING frame 인증 (`--no-target-certify`) | target 이 없는 SEARCHING frame 을 HOLD 하지 않고 "모든 표면이 장애물" 로 실행한다 |
| E13 | 가려진 target (`--occluded-certify`) | target 이 이번 frame 에 관측되지 않으면 면제는 마지막 관측 기하로 유지되고, 그 frame 은 미인증 HOLD 가 아니라 인증된 것으로 처리된다 |

평가 설정에서 켜져 있으나 **실행되지 않은** 것: `--closing-hand-exempt` (CLOSING 에서 E6 과 같은 면제). 조건이 예전 증거 검사의 이름 (closed, not_empty, blocked) 을 읽는데 개도 규칙은 그 검사를 만들지 않는다. 기록: CLOSING call 2,700 중 적용 0.

## 8. 본문 문장과 다른 점

| 본문 (Sec. 3.4) | 평가 설정 |
|---|---|
| 식 (8): `ŝ_t ∈ {approach, grasp}` 일 때만 contact link 가 `d^X` 조회 | stage 조건이 없다. 조건은 "attach 전 ∧ target 기하 있음". SEARCHING 과 놓은 뒤의 LATCHED 에서도 `d^X` 를 읽는다 |
| 5 stage, probe + HMM filter | probe 와 filter 없음. label 3개 (pick · place · home) 가 grasp state 에서 정해짐. home 은 나오지 않음 |
| "the filtered stage can veto a closing attempt" | 해당 경로 꺼짐 |
| "HELD requires the measured opening to stall above the commanded width" | 닫힘 명령 ∧ 개도 정지 ∧ 개도 ≥ 0.03 ∧ reach ≤ 120 mm ∧ 닫힌 폭 ≥ 0.05. 명령보다 위에서 멈췄는지는 보지 않음 |
| `z_t` 에 PLACED 포함 | PLACED 에 도달하지 않음. 놓으면 LATCHED |
| "a wrongly freed surface is exposed only to the hand, and only before the grasp" | hand 한정은 맞음. "before the grasp" 는 아님: 놓은 뒤에도 면제가 이어짐. 또 E1 은 target 이 아닌 표면도 hand 에 풀어 줌 |
| "During placement, attached spheres may contact the registered destination beneath the object, while surfaces beside or above it retain their margin" | "아래" 판정은 등록된 destination 이 아니라 아래에 있는 모든 표면에 적용되고, placement stage 가 아니라 HELD 내내 적용됨. 쥔 물체 구의 행 margin 은 옆 · 위 표면에도 0 mm 이고, 15 mm 는 장애물 물체 행에만 통과 판정에서 붙음 |
| "At release, contact links may briefly contact the remembered target before it becomes an obstacle again" | 시간 제한 없음. 놓은 뒤 pre-grasp 와 같은 규칙이 계속 적용됨. target 이 다시 장애물이 되는 것은 인식 쪽 조건에 달림 (5절) |
| "robot–held-object contacts are excluded" | 일치 (쥔 물체 ↔ robot 쌍 검사 꺼짐, E6) |
| "This exemption applies to contact links, not arm links" | 일치. arm link 는 target 에 50 mm. 다만 E3 으로 통과 판정에서는 100 mm 위반까지 받아들여짐 |
| Sec. 3.5 "executed only if all of its waypoints pass a final check" | 최종 검사는 실행 5 step 만, 허용치 100 mm. 기록의 HOLD 214 call 은 모두 geometry 미인증 |

## 9. 확인하지 못한 것

- attach 때 target 이 scene field 에서 빠지는 과정 (쥔 물체 pixel masking, field 에서 지우기) 은 이 항목에서 추적하지 않았다. 확인한 것은 HELD 에서 `d^X` 조회 행이 0 이고 쥔 물체 구 행이 생긴다는 것 (기록) 까지다. 2.3 의 "쥔 물체 흔적" 열은 field 에 흔적이 남았을 때만 해당한다.
- 장애물 물체 점 집합과 destination 등록의 세부 (크기 · 점수 · 허용 오차) 는 flag 설명만 읽었다.
- 놓은 뒤 "기억된 target" 의 기하가 pick 자리의 닫기 전 기하인지 다시 관측된 기하인지는 가리지 않았다.
- arm link ↔ target 50 mm 는 code 와 config 기본값 (`geometry.safety_margin`) 에서 읽었다. run 기록에 이 값이 따로 남지 않아 기록으로 대조하지 못했다.
- 통과 판정이 "장애물" 로 거절했는데 action QP 기록이 없는 call 이 118 있다. look-ahead gate 가 닫혀 실행 5 step 만 푸는 경로로 읽히지만 기록으로 확인하지 못했다.
- 5절의 "exclusion 검사 거절" 은 1/12 표본에서만 셌다. 전체 횟수와, 그것이 놓은 직후의 call 인지는 세지 않았다.
- 2절의 margin 값은 code 경로와 설정 값에서 읽은 것이다. 행마다 실제로 붙은 margin 을 기록에서 다시 계산해 대조하지는 않았다 (기록으로 대조한 것은 "(기록)" 표시가 있는 횟수 · 비율뿐).

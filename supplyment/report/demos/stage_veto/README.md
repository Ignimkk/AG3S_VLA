# Sec. 3.4 stage veto — 기록 재생 (CPU)

작성 2026-11-20 19:08. 본문 Sec. 3.4: "Grasp state controls attachment; the filtered stage can veto a closing attempt that has returned to approach."

## 입력

| 항목 | 내용 |
|---|---|
| episode | SafeLIBERO-Spatial Level I · II, task 0–3 × 초기 상태 0–4, seed 7 = 40 episode, 2,172 요청 (B 절 B.8 의 stage 평가와 같은 episode) |
| 요청별 신호 | `hsr6.p` (prefix layer-4 value feature 의 5 stage probe 확률), `grasp.state` (`z_t`) — run 의 `episodes/*_calls.jsonl` |
| 닫기 결과 | 기록된 gripper 닫기 구간마다 bowl 을 들었는지 (HELD / EMPTY / PARTIAL) — `outputs/2026-11-10_HSR6_gripper_재생/close_runs.json` (140 구간) |
| episode 결과 | `episodes.jsonl` 의 official success |

## 규칙 (실행 전에 고정)

- filter: A 절 A.4.3 의 식 (7). `T` 는 A.4.3 표. `E(z|s)` 는 40 episode 의 grasp state × stage 횟수 + 1 을 행 정규화 (A.4.3 표의 횟수).
- 닫기 시도 = `z_t` = CLOSING 인 연속 요청.
- **veto R1** (본문 문장 그대로): 한 닫기 시도 안에서 `ŝ_t` 가 approach 를 벗어난 뒤 (grasp · lift · transport · placement) 다시 approach 가 된 첫 요청. veto = 그 시도의 attachment 를 허용하지 않고 시도를 끝난 것으로 본다.
- **veto R2** (참고): 시도의 첫 요청을 뺀 연속 두 CLOSING 요청에서 `ŝ_t` = approach.
- 재생이므로 veto 를 실행에 반영하지 않았다. veto 가 걸린 시도에서 기록상 이후에 무슨 일이 있었는지를 센다.

## 결과 (닫기 시도 84 개, 그중 다음 요청이 HELD 로 attach 된 시도 32 개)

| | R1 | R2 |
|---|---:|---:|
| veto 가 걸린 시도 | **15** | 39 |
| 그중 attach 로 이어지지 않은 시도 (다시 열림 등) | 13 | 35 |
| 그중 attach 된 시도 | 2 | 4 |
| attach 되고 episode 도 성공한 시도에 걸린 veto | 0 | 0 |
| veto 가 걸린 episode | 13 | 25 |
| 그중 성공한 episode | 0 | 1 |

- R1 이 걸린 시도의 기록된 닫기 결과: EMPTY 만 4, EMPTY + PARTIAL 2, EMPTY + HELD 3, HELD 5, HELD + PARTIAL 1.
- 닫기 구간 기록 (simulator 기준) 으로 보면 R1 의 15 회 중 **8 회는 bowl 을 이미 든 뒤** 에 걸렸다. 이 때 `z_t` 는 운반 중에도 CLOSING 으로 남아 있었고, filtered stage 가 approach 로 돌아갔다. 이 8 회가 걸린 episode 는 모두 실패다.
- 성공 episode 는 닫기 시도가 있는 35 episode 중 2 개뿐이고 그 안의 시도는 3 개다. "성공 시도에 veto 가 걸리지 않음 (0)" 은 표본이 작아 강한 근거가 아니다.

## 그림

[fig_stage_veto.png](fig_stage_veto.png) ([PDF](fig_stage_veto.pdf)). 열마다 위에서 아래로 probe `p_t(s)`, filtered belief `b_t(s)` (위 띠 = `ŝ_t`), grasp state `z_t`, 기록된 닫기 구간. 자홍 실선 = R1 veto, 점선 = R2 veto.

- 왼쪽 (Level II, task 2, init 4): 첫 닫기 (obs 50–80) 는 빈손 (EMPTY). `ŝ_t` 가 grasp · lift 로 갔다가 approach 로 돌아온 obs 85 에서 R1 veto. 기록에서는 obs 90 에 gripper 가 다시 열리고, 두 번째 닫기 (obs 100–) 에서 bowl 을 든다.
- 오른쪽 (Level II, task 1, init 4): bowl 을 든 채 운반하는 중 (닫기 구간 HELD) 에 `z_t` 가 CLOSING 에 머물고 `ŝ_t` 가 placement 뒤 approach 로 돌아가 obs 145 에서 R1 veto. 이 episode 는 실패다.

## 파일

| 파일 | 내용 |
|---|---|
| [attempts.csv](attempts.csv) | 닫기 시도 1 행: 요청 범위, `ŝ_t` 열 (A/G/L/T/P), 다음 grasp state, 기록된 닫기 결과, episode 성공, R1 · R2 veto 요청 |
| [summary.json](summary.json) | 위 표의 값 |
| `_eps.npy` | 그림용 요청별 `p_t`, `b_t`, `z_t` |
| script | `supplyment/tools/demo_stage_veto.py`, `supplyment/tools/demo_stage_veto_fig.py` |

본문에 없는 규칙 세부 (R1 의 "approach 로 돌아옴" 판정, veto 의 효과, `E` 를 세는 범위) 는 [paper_revision.md](../../../paper_revision.md) #12 에 적었다.

---

## v2 — HELD guard 추가 (2026-11-20 19:14)

사용자 지시 (19:1x): 운반 중에는 veto 가 걸리지 않게 하고, 예시 그림에 5 stage 가 모두 나오게 한다.

### 규칙 (실행 전에 고정)

v1 의 filter · `E` · `T` · 닫기 시도 · R1 · R2 · 결과 label 은 그대로이고, **HELD guard** 하나를 더한다.

- 본문의 HELD 조건 "the measured opening stalls above the commanded width" 를 gripper feedback 으로 읽는다: 실행된 닫힘 명령 (`last_command` < 0.5) ∧ 측정 개도 (`opening_after`) ≥ 0.03 ∧ |Δ개도| (`opening_delta`) < 0.02 (`settle_epsilon`).
- 한 닫기 시도 안에서 이 조건을 한 번 만족하면, 그 요청부터 시도가 끝날 때까지 veto 하지 않는다.
- 기록된 `z_t` 를 쓰지 않고 이 조건을 직접 읽는 이유: 운반 중에도 `z_t` 가 CLOSING 에 머문 시도가 있었다 (예: Level II task 1 init 4, reach 139 mm > 120 mm 로 attach 가 거절됨).
- simulator 기록 (닫기 구간 HELD / EMPTY / PARTIAL) 은 결과 label 에만 쓴다.
- 본문 수정 사항: [paper_revision.md](../../../paper_revision.md) #15 (#12 에 이어서).

### 결과 (40 episode, 2,172 요청, 닫기 시도 84 개, 그중 attach 된 시도 32 개, HELD 조건을 만족한 시도 35 개)

| | R1 (v1) | **R1 + guard (v2)** | R2 (v1, 참고) | R2 + guard (참고) |
|---|---:|---:|---:|---:|
| veto 가 걸린 시도 | 15 | **9** | 39 | 33 |
| 그중 attach 로 이어지지 않은 시도 | 13 | **7** | 35 | 29 |
| 그중 attach 된 시도 | 2 | 2 | 4 | 4 |
| attach 되고 episode 도 성공한 시도에 걸린 veto | 0 | **0** | 0 | 0 |
| 운반 중 veto (veto 요청이 bowl 을 든 기록 구간 안) | 6 | **1** | 5 | 2 |
| veto 가 걸린 episode (그중 성공) | 13 (0) | 8 (0) | 25 (1) | 22 (1) |

- v1 README 의 "15 회 중 8 회는 bowl 을 이미 든 뒤" 는 다른 셈법이다. 여기서는 "veto 요청이 HELD 닫기 구간 안에 있음" 으로 다시 셌고, 같은 셈법으로 v1 6 회, v2 1 회다.
- 성공 episode 는 40 개 중 2 개뿐이어서 "성공 시도의 veto 0" 은 표본이 작다 (v1 과 같음).

### 그림

[fig_stage_veto_v2.png](fig_stage_veto_v2.png) ([PDF](fig_stage_veto_v2.pdf)). 열마다 위에서 아래로 probe `p_t(s)`, filtered belief `b_t(s)`, filtered stage `ŝ_t` (5 stage 축), grasp state `z_t` (초록 삼각형 = HELD 조건 만족), 기록된 닫기 구간 (simulator, 표시만). 자홍 = R1 + guard veto.

예시 선택 규칙 (그리기 전에 고정): `ŝ_t` 가 5 stage (approach, grasp, lift, transport, placement) 를 모두 지나고 R1 + guard veto 가 걸린 episode 를 (level, stem) 순으로 정렬해 앞의 두 개. 해당 episode 는 정확히 이 두 개다 (5 stage 를 모두 지난 episode 8 개 중).

- 왼쪽 (Level I, Spatial task 1, init 3): 첫 닫기 (빈손, EMPTY) 에서 `ŝ_t` 가 grasp 로 갔다가 approach 로 돌아온 obs 65 에 veto. 기록에서는 gripper 가 다시 열리고, 두 번째 닫기에서 bowl 을 든다 (`z_t` = held, HELD 조건 만족). 이후 `ŝ_t` 는 grasp → lift → transport → placement 로 진행한다. episode 는 실패다.
- 오른쪽 (Level II, Spatial task 2, init 4): 첫 닫기 (EMPTY) 에서 `ŝ_t` 가 grasp · lift 를 거쳐 approach 로 돌아온 obs 85 에 veto. gripper 가 다시 열린 뒤 두 번째 닫기에서 bowl 을 들고, `ŝ_t` 가 lift → transport → placement 로 진행한다. episode 는 실패다.

### 파일 (v2)

| 파일 | 내용 |
|---|---|
| [attempts_v2.csv](attempts_v2.csv) | v1 열 + `first_held_feedback_obs`, `veto_R1G_obs`, `veto_R2G_obs`, 열마다 `_in_carry` |
| [summary_v2.json](summary_v2.json) | 위 표의 값 |
| `_eps_v2.npy` | 그림용 요청별 `p_t`, `b_t`, `z_t`, HELD 조건, 지난 stage |
| script | `supplyment/tools/demo_stage_veto_v2.py`, `supplyment/tools/demo_stage_veto_fig_v2.py` |

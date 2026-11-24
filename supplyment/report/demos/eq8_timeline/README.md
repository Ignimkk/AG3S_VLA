# Sec. 3.4 식 (8) 면제 timeline (CPU, 2026-11-20)

script: [tools/demo_eq8_timeline.py](../../../tools/demo_eq8_timeline.py) · 결과: [summary.json](summary.json), 요청별 [requests.csv](requests.csv) · 그림: [fig_eq8_timeline.png](fig_eq8_timeline.png) (PDF 함께)

## 입력
- stage veto 데모 v2 와 같은 40 replay episode (SafeLIBERO-Spatial Level I · II, task 0–3 × init 0–4, seed 7), 2,172 요청.
- 요청별 probe 출력 `p_t`, HMM belief `b_t` (식 7, A.4.3 의 `T`, `E`), 기록된 grasp state `z_t`, veto (R1 + HELD guard): [../stage_veto/](../stage_veto/README.md) 의 `_eps_v2.npy`, `attempts_v2.csv`.

## 규칙 (본문 그대로, 실행 전에 고정)
- `ŝ_t = argmax b_t`.
- attached = `z_t` = HELD.
- 식 (8): contact link 는 attached 가 아니고 `ŝ_t ∈ {approach, grasp}` 일 때 `d_t^{\X}` 를 읽음. arm link 는 항상 `d_t`.
- destination (A.4.4): attached ∧ `ŝ_t ∈ {transport, placement}` 가 3 요청 연속이면 3 번째 요청에서 등록.
- release: HELD → HELD 아님 전이.
- 규칙 수준 결과: 이 replay episode 들에는 요청별 target 기하 기록이 없어 target 면제 행 수는 세지 않았다. attachment 는 기록된 `z_t` 그대로이고, veto 는 표시만 한다.

## 결과 (40 episode, 2,172 요청)

| 항목 | 값 |
|---|---:|
| attached 요청 | 437 |
| attached 아닌 요청 (첫 attach 전 / release 뒤) | 1,735 (1,394 / 341) |
| contact link 면제가 켜진 요청 | 1,434 (approach 1,380, grasp 54) |
| attached 아닌데 `ŝ_t` 가 approach · grasp 밖이라 면제가 꺼진 요청 | 301 (첫 attach 전 189, release 뒤 112; lift 188, transport 89, placement 24) |
| release 뒤 면제가 켜진 요청 | 229 |
| `z_t` = CLOSING 인 요청 662 중 면제가 켜진 요청 | 408 |
| attach 가 있는 episode / destination 이 등록된 episode | 21 / 13 |

## 그림
예시 선택 규칙 (그리기 전에 고정, stage veto v2 그림과 같음): `ŝ_t` 가 5 stage 를 모두 지나고 veto (R1 + guard) 가 걸린 episode 를 (level, stem) 순으로 정렬한 앞의 두 개 — Level I Spatial task 1 init 3, Level II Spatial task 2 init 4 (둘 다 episode 실패).
패널: `ŝ_t` (5 stage), `z_t`, 식 (8) 의 link 별 조회 field (contact link 면제 구간, arm link 는 항상 `d_t`), attachment 와 destination 조건 · 등록 시점, release (초록 점선), veto (자홍).

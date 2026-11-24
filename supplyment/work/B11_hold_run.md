# B11 · C3 보강 — "좁은 접근에서 HOLD" 사례를 찾는 신규 실행

계획표: [SUPP_PLAN_KO.md](../SUPP_PLAN_KO.md) · 실행 도구: [tools/supp_hold_queue.sh](../tools/supp_hold_queue.sh) · log [hold_run/queue.log](hold_run/queue.log)

## 왜

- 사용자 지시 (2026-11-17 23:4x): "새로 실행해서 성공하는 거 몇 개 뽑을 수 있으면 뽑아봐".
- 기존 기록에는 좁은 접근에서 HOLD 하는 사례가 없다 (B11: Tab. 1 AG3S 의 HOLD 214 요청 중 194 는 wrist camera 가 ESDF 에 voxel 을 주지 못한 경우, 20 은 빈손 detach 뒤).

## 실행

| 항목 | 값 |
|---|---|
| 판 | Tab. 1 AG3S 동결 판 (`…-gh156a-fwd-tro`), launcher 인자도 Tab. 1 과 같음 |
| 장면 | SafeLIBERO Level I (장애물이 target 옆) Goal · Spatial · Long, task 0–3 |
| 초기 상태 | 30–34 (평가 범위 안, Tab. 1 의 1/10 split 에 없음, 개발 범위 5–14 아님), seed 7 → 60 ep |
| 시작 | 2026-11-17 23:51:02, 분리 실행 `supphold` (pid `outputs/detached/supphold.pid`), HEAD `85a44ce8`, 시작 전 GPU compute process 0 |
| 예상 | Goal · Spatial 약 35 min, Long 약 80 min → 약 3 h |

## 고르는 규칙 (결과 보기 전에 고정)

실행이 끝나면 HOLD 요청마다 다음을 기록에서 계산해 "좁은 접근 HOLD" 를 고른다:
1. HOLD 이고 판정 사유에 `esdf_dead_camera` 가 없음 (camera 문제 제외),
2. 그 요청에서 손 (palm) 과 target 표면 사이 거리 ≤ 50 mm, 그리고 손과 가장 가까운 non-target 장애물 표면 사이 거리 ≤ 30 mm.
조건을 만족하는 episode 를 영상 (C3 도구) 과 정지 그림 (B11) 으로 만든다. 없으면 "없음" 으로 적는다. 이 60 ep 의 결과는 Tab. 1 에 넣지 않는다 (사례 탐색용).

## 결과 (2026-11-18 14:37–14:45 확인)

### 실행 상태 — 55 / 60 ep, Long 의 task 3 (5 ep) 못 함

| cell | 시간 | ep |
|---|---|---|
| Goal | 23:51–00:29 | 20 (rc 0) |
| Spatial | 00:29–01:10 | 20 (rc 0) |
| Long | 01:10 시작, 01:47 에 task 2 init 34 를 쓴 뒤 멈춤 | 15 |

- 원인: NFS storage. dmesg 에 `NFSv4: state recovery failed … error = -5`, `lost 1 locks`.
- 막힌 곳: 이 run 의 `server_constraints/run_0000` 쓰기. server 의 writer thread 가 `folio_wait_bit_common` (D state) 에서 13 h 동안 멈춤. storage root 의 읽기 · 쓰기와 다른 run 폴더는 정상.
- 14:39 에 client, 14:40 에 server 에 SIGTERM 을 보냈다.
  - server 는 zombie 가 됐고 GPU 10,232 MiB 를 잡고 있다.
  - launcher 도 같은 폴더를 읽다가 D state 로 멈췄고, GPU lock 을 쥐고 있다.
  - 둘 다 NFS 가 회복되거나 pod 를 재시작해야 풀린다.
- 14:45 기준 `/tmp/ag3s-vla-gpu-validation.lock` held. 다른 GPU 작업은 이것이 풀린 뒤에 할 수 있다.
- 해결 (사용자 승인 19:4x):
  - 19:42 `/root/.claude` 를 `AG3S_VLA-storage/backup_root_claude_20261118/dot_claude.tgz` 로 백업.
  - `umount -f /mnt/dev` 실행 → "target is busy". mount 는 그대로이고, 걸린 NFS 요청만 끊겼다. 걸린 process 가 killable 대기로 바뀜.
  - `kill -9`.
  - 19:43 GPU lock free, GPU 메모리 0 MiB.
  - launcher 는 fd 를 모두 닫은 채 종료 중에 NFS 응답을 기다리고 있다 (D). server 는 zombie. 둘 다 GPU · lock 은 쥐고 있지 않다.

### 고르는 규칙 적용 — **없음**

55 ep 의 HOLD 요청은 33 개다. 모두 3 episode 에서 나왔다.

| episode | 요청 | grasp | 손 (palm) ↔ target | 손 ↔ 장애물 (거리장) | `esdf_dead_camera` |
|---|---|---|---|---|---|
| Goal t2 init 34 (bowl → stove), 실패 · 충돌 없음 | 50, 52–59 (9) | held | — (손에 든 상태) | 398–443 mm | 있음 (9/9) |
| Spatial t3 init 30, 실패 · 충돌 없음 | 48–59 (12) | latched | 435–444 mm | 34–65 mm | 있음 (12/12) |
| Spatial t3 init 33, 실패 · 충돌 | 48–59 (12) | latched | 365–392 mm | 154–197 mm | 있음 (12/12) |

- 조건 1 (camera 문제 아님): 33 / 33 이 chunk 의 notes 에 `esdf_dead_camera` (left_wrist 가 ESDF 에 voxel 0) 가 있어 탈락. 판정 사유 (verdict reasons) 는 모두 `uncertified — manipulated occluded`.
- 조건 2 (palm ↔ target ≤ 50 mm): 0 / 24. 측정할 수 있는 latched 요청 24 개 모두 365 mm 이상이다. held 9 개는 손에 든 상태라 해당하지 않는다.
- 결론: Tab. 1 기록과 같다. HOLD 는 좁은 접근이 아니라, wrist camera 가 비고 target 이 가려진 상태에서 geometry 를 인증하지 못해 생긴다.
- C3 · B11 에는 새 그림이나 영상을 넣지 않는다. 기존 지속 HOLD 영상 (`C3_hold.mp4`) 의 설명을 그대로 둔다.

### 거리 계산 방법

- 손 ↔ target: chunk `summary_json` 의 `grasp.wrist_track.palm_to_target_mm` (server 가 기록한 값).
- 손 ↔ 장애물: `panda_hand` · finger 구의 중심에서 읽은 target 제외 ESDF (`esdf_free`, 없으면 `esdf`) 값에서 반지름을 뺀 최솟값.
  - 이 값에는 table 도 들어 있다. 그래서 조건 2 의 판정에는 손 ↔ target 거리만 썼다.

### 참고 — 55 ep 집계 (사례 탐색용, Tab. 1 에 넣지 않음)

task 성공 27, safe success 24, 충돌 없음 40, HOLD 요청 33.

# P2 — 전달물 검사 (익명성 · 용량 · 링크)

계획표: [SUPP_PLAN_KO.md](../SUPP_PLAN_KO.md) · 도구: [tools/check_handoff.py](../tools/check_handoff.py)

## 검사 내용

1. 익명성: `supp_handoff/` 의 모든 파일 이름과 내용 (text 는 그대로, 그림 · 영상 · PDF 는 `strings`) 에서 내부 경로 (`/mnt/`, `/home/`, `/root/`, `/tmp/`), 저장소 이름, 서버 이름이 든 run 접두어, 사설 IP, 저장소 주소, 사용자 이메일, 이 서버의 hostname 을 찾는다. 영상은 오디오 stream 과 mp4 brand 이외의 format tag 를 찾는다.
2. 용량: 영상 합계 150 MB 이하, 전체 200 MB 이하 (요청서 §5 끝).
3. 링크: 계획표와 `work/*.md` 의 상대 링크가 모두 실제 파일을 가리키는지.

## 기록

| 일시 | 결과 | 조치 |
|---|---|---|
| 2026-11-17 18:45 | 익명성 4 건: 원장 2개와 설정 dump 2개의 run 식별자에 서버 이름 (`tab1sdm-`, `tab2sdm-`, `latsdm-`) | 도구 3개 (`build_episodes_ledger.py`, `build_requests_ledger.py`, `dump_config.py`) 가 run 식별자를 중립 이름으로 쓰게 고침: `tab1sdm-` → `tab1-`, `tab2sdm-` → `tab2-`, `latsdm-` → `lat-` (나머지는 그대로라 storage run 을 바로 찾을 수 있음). 세 파일을 다시 만듦 (원장 검증 값은 그대로 OK) |
| 2026-11-17 18:45 | **통과**: 익명성 0 건, 깨진 링크 0, 전체 34.1 MB (영상 12.1 MB) | — |

전달 직전 (C1 · B5 반영 뒤) 에 다시 돌린다.

# 실물 RB-Y1 client · bridge 설정 (2026-11-21 최종 판)

| 항목 | 값 |
|---|---|
| 정책 checkpoint | π0.5 full fine-tune `basket_left_full_v1/9999` (60 demo, 왼손 · 왼쪽 컵 → 바구니) |
| client (AG3S-VLA) | `--profile basket_left --ag3s on --port 8201 --exec-steps 8 --slow 2 --gripper-latch --gripper-settle-wait-s 1.5 --ag3s-max-holds 10 --max-seconds 120` |
| client (π0.5 alone) | `--profile basket_left --port 8100 --exec-steps 13 --slow 2 --gripper-latch --gripper-settle-wait-s 1.5 --max-seconds 90` |
| bridge | `bridge_proxy.py --upstream-port 8200 --port 8201 --manipulators left --head-lr-check` (head ZED SGBM scale 0.5, 좌우 일관성 검사) |
| calibration | `calib_wrist3_1119_v6.json` (관절 영점 포함) · 손 capsule `hand_capsules_v6.json` |
| 서버 인자 | `ag3s_server_args_final_20261121.txt` (한 줄에 하나) |
| 제어 주기 | 15 Hz × slow 2 = 7.5 Hz, chunk 50 행 중 8 행 실행 |

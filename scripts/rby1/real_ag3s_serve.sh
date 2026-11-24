#!/usr/bin/env bash
# 실물 RB-Y1 AG3S 서버 (S2 = RB-Y1 최종 구성 P0m 을 실물로), SDM 용. 2026-11-15 sdm-rby1real.
#
#   bash scripts/rby1/real_ag3s_serve.sh [--print | --print-args] [shadow|on]
#     shadow (기본) : 서버 --shadow. 응답 actions = AG3S 가 고친 chunk, actions_reference = 정책 원본, shadow=true.
#                     client 가 actions_reference 를 실행하고 판정은 기록만 하는 첫 시험용. 서버의 다음 요청
#                     warm-start · 연속성 기준도 reference 다 (safe_policy.py `_previous_chunk`).
#     on            : --shadow 없음. client 가 actions (refined) 를 실행하고 safe=false 면 HOLD.
#     --print       : 아무것도 시작하지 않고 전체 명령 (gpu_lock 포함) 을 출력.
#     --print-args  : 아무것도 시작하지 않고 serve_safe 인자만 한 줄에 하나씩 출력 (CPU 검증 스크립트가 읽는다).
#   끄기: tmux kill-session -t rby1_real_ag3s   보기: tmux attach -t rby1_real_ag3s
#
# 계약 (관측 키 · 카메라 · 좌표 규약 · 응답): integration/rby1/real/ag3s/SERVER_CONTRACT_KO.md
# 구성 근거: AG3S/ag3s/docs/handoff/P0_FINAL_CONFIG_FOR_BENCHMARK_20261103_KO.md §2 (P0 명령줄) + --subtask-from-latch (P0m),
#           integration/rby1/real/AG3S_ON_REAL_RBY1_PLAN_KO.md §4.
#
# 환경 변수 (모두 선택):
#   AG3S_SERVE_PORT (8200) · AG3S_EST_GIB (30, gpu_lock 추정 peak: policy 2 copy + cuRobo) · AG3S_GPU_WAIT_MAX_S (0 = 무한)
#   RBY1_AG3S_CKPT (red_block_v1/19999) · RBY1_AG3S_ATTN (noun_target:L10H7) · RBY1_AG3S_PROMPT
#   RBY1_AG3S_RUN_NAME (기본 <KST>_<commit>_rby1real-ag3s-<mode>-sdm, results/benchmark 아래 새 run dir)
#   RBY1_MAIN_CHECKOUT (/mnt/dev/AG3S_VLA, .venv-openpi-live 를 빌린다 — cuRobo · torch · mujoco 가 들어 있다)
#
# GPU: TrajOpt (SQP time budget) 가 loop 안에 있으므로 gpu_lock **exclusive**. 다른 holder (예: port 8100 의 plain
# policy 서버 = shared) 가 있으면 그것이 끝날 때까지 기다린다 — 두 서버를 동시에 띄우지 않는다.
set -euo pipefail

PRINT=""
MODE="shadow"
for a in "$@"; do
  case "$a" in
    --print|--print-args) PRINT="$a" ;;
    shadow|on) MODE="$a" ;;
    _fg) ;;
    *) sed -n '2,24p' "$0"; exit 2 ;;
  esac
done

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MAIN_CHECKOUT="${RBY1_MAIN_CHECKOUT:-/mnt/dev/AG3S_VLA}"
if [ ! -x "$ROOT/.venv-openpi-live/bin/python" ] && [ -z "${AG3S_OPENPI_PYTHON:-}" ]; then
  export AG3S_OPENPI_PYTHON="$MAIN_CHECKOUT/.venv-openpi-live/bin/python"
fi
# tmux 세션은 tmux server 의 환경을 물려받으므로 (PYTHONPATH 가 없으면 venv editable install 인 benchmark checkout 의
# openpi · AG3S 를 import), _fg 에서도 반드시 env.sh 를 다시 source 한다 (real_red_block.sh 11-14 04:07 실패와 같은 이유).
# shellcheck source=/dev/null
source "$ROOT/scripts/setup/env.sh"   # cd "$ROOT", PYTHONPATH (worktree 먼저), OPENPI_DATA_HOME, XLA_FLAGS, MUJOCO_GL
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 WANDB_MODE=disabled
# env.sh 를 이미 source 한 shell 에서는 AG3S_OPENPI_PYTHON 이 이 worktree 의 (없는) venv 를 가리킨다 → main checkout 것으로.
if [ ! -x "${AG3S_OPENPI_PYTHON:-}" ]; then export AG3S_OPENPI_PYTHON="$MAIN_CHECKOUT/.venv-openpi-live/bin/python"; fi
PY="$AG3S_OPENPI_PYTHON"
[ -x "$PY" ] || { echo "OpenPI python 없음: $PY" >&2; exit 1; }

PORT="${AG3S_SERVE_PORT:-8200}"
EST_GIB="${AG3S_EST_GIB:-30}"
TMUX_SESSION=rby1_real_ag3s
# 과제 profile (2026-11-18 추가): RBY1_PROFILE=red_block (기본, 11-14 학습) | basket (11-15 컵 → 바구니, real_red_block.sh 와 같은 이름)
PROFILE="${RBY1_PROFILE:-red_block}"
PROFILE_ARGS=()
case "$PROFILE" in
  red_block)
    CONFIG=pi05_rby1_real_red_block_16d_lora
    CKPT_DEFAULT="$AG3S_STORAGE_ROOT/results/benchmark/20261114T034049+0900_11371da93b13_rby1real-red-block-v1-sdm/checkpoints/$CONFIG/red_block_v1/19999"
    PROMPT_DEFAULT="Pick up the red block and place it in the basket" ;;
  basket)
    CONFIG=pi05_rby1_real_basket_16d_lora
    CKPT_DEFAULT="$AG3S_STORAGE_ROOT/results/benchmark/20261115T013849+0900_068baf6a448b_rby1real-basket-v1-sdm/checkpoints/$CONFIG/basket_v1/2499"
    PROMPT_DEFAULT="Pick up the right cup and place it in the basket" ;;
  basket_left|basket_left_full)
    # 2026-11-20: 11-19 수집 (왼손 · 왼쪽 컵 -> 바구니 60 ep) 학습 끝판. 쥐는 손이 왼손이므로 bridge 는 --manipulators left 로 띄운다
    # (기본 right 면 왼손이 잡으려는 컵이 장애물로 남아 쥐는 chunk 가 collision HOLD). 왼손가락은 trim 없음 (MJCF 손끝 약 -289 mm, 실물 hand_capsules_v6 left bbox -292 mm, link6 기준).
    CONFIG=pi05_rby1_real_basket_left_16d_lora
    CKPT_DEFAULT="$AG3S_STORAGE_ROOT/results/benchmark/20261119T202244+0900_4376105e4817_rby1real-basket-left-v1-sdm/checkpoints/$CONFIG/basket_left_v1/11999"   # 11-21: 실물 시험 판 (10000 은 실물 쥐기 실패로 11-20 에 11999 로 바꿈, replay 도 11999)
    PROMPT_DEFAULT="Pick up the left cup and place it in the basket"
    # 2026-11-21 basket_left_full: 같은 데이터의 full fine-tune (config …_16d_full, 학습은 real_red_block.sh 의 basket_left_full).
    # AG3S 인자는 basket_left 와 같다. checkpoint 는 기본값이 없다 -> RBY1_AG3S_CKPT=<…/basket_left_full_v1/<step>> 필수.
    # [미확인] full fine-tune 은 SigLIP · PaliGemma 가 바뀌므로 attention (noun_target:L10H7) 이 LoRA 판과 다를 수 있다. replay 로 확인 전이다.
    if [ "$PROFILE" = basket_left_full ]; then
      CONFIG=pi05_rby1_real_basket_left_16d_full
      CKPT_DEFAULT=""
      [ -n "${RBY1_AG3S_CKPT:-}" ] || { echo "basket_left_full: RBY1_AG3S_CKPT=<checkpoint step 디렉터리> 를 줘야 한다" >&2; exit 2; }
    fi
    # 2026-11-20 held-out 40 ep replay (outputs/2026-11-20_rby1_real_basket_left_ag3s §8): HOLD 23 -> 15, HOLD 없는 ep 23 -> 28,
    # 쥠 인식 0 -> 25 ep, target 5 cm 안 33 -> 120/259. 끄려면 RBY1_AG3S_BASKET_LEFT_FIX=0.
    #   --real-gripper-latch · --latch-carry-closing-only : 실물 그리퍼 쥠 판정 · 접근 중 reach (RGL · RCC)
    #   --close-seed-grounding : target = 정책 chunk 가 손을 닫는 곳 아래 물체 (SL-PE1; attention 3D lifting 이 컵 대신 테이블 뒤편을 잡았다)
    #   --no-target-certify    : 시작 무렵 그 물체를 못 찾은 frame 을 HOLD 대신 '모든 표면 장애물' 로 실행 (SL-PE6)
    if [ "${RBY1_AG3S_BASKET_LEFT_FIX:-1}" = 1 ]; then
      PROFILE_ARGS=(--real-gripper-latch --latch-carry-closing-only --close-seed-grounding --no-target-certify)
    fi ;;
  *) echo "모르는 RBY1_PROFILE: $PROFILE (red_block | basket | basket_left | basket_left_full)" >&2; exit 2 ;;
esac
CKPT="${RBY1_AG3S_CKPT:-$CKPT_DEFAULT}"
PROMPT="${RBY1_AG3S_PROMPT:-$PROMPT_DEFAULT}"
ATTN="${RBY1_AG3S_ATTN:-noun_target:L10H7}"
MODEL_XML="$ROOT/robots/rby1/description/models/rby1a/mujoco/model_transport.xml"
# RBY1-REAL CALIB v6 (2026-11-19 사용자 결정): bridge (obs_bridge DEFAULT_CALIB) 와 **같은** calib JSON 이어야 한다.
# JSON 에 joint_zero_offsets_rad 가 있으면 서버의 모든 RB-Y1 FK (제약 모델 · self-filter · TrajOpt) 에 관절 영점을 넣는다
# (URDF 관절 원점 보정, 관절 공간은 측정값 그대로). v4 로 돌리려면 RBY1_AG3S_CALIB=…/calib_board1_1114_v4.json (bridge 도 --calib 같게).
CALIB="${RBY1_AG3S_CALIB:-$ROOT/integration/rby1/real/calib/results/calib_wrist3_1119_v6.json}"
[ -f "$CALIB" ] || { echo "calib JSON 없음: $CALIB" >&2; exit 1; }
CALIB_ENV=()
HAND_DEFAULT="$ROOT/integration/rby1/real/calib/results/hand_capsules_v1.json"
if grep -q '"joint_zero_offsets_rad"' "$CALIB"; then
  CALIB_ENV=(AG3S_RBY1_JOINT_ZERO_OFFSETS="$CALIB")
  # 손 capsule 은 calib (head 위치 · FK) 로 head stereo 에서 맞춘 것이라 calib 와 짝이 맞아야 한다 (v1 은 v6 에서 10-18 mm 어긋남)
  HAND_DEFAULT="$ROOT/integration/rby1/real/calib/results/hand_capsules_v6.json"
fi
HAND_JSON="${RBY1_AG3S_HAND:-$HAND_DEFAULT}"
if [ -z "${RBY1_AG3S_RUN_NAME:-}" ]; then
  RBY1_AG3S_RUN_NAME="$(date -u -d '+9 hours' +%Y%m%dT%H%M%S)+0900_$(git -C "$ROOT" rev-parse --short=12 HEAD)_rby1real-ag3s-${PROFILE}-${MODE}-sdm"
fi
export RBY1_AG3S_RUN_NAME

ARGS=(
  # --- 정책 · 로봇 모델 -------------------------------------------------------------------------------------------
  --config "$CONFIG"                 # 실물 red block 16D LoRA (third_party/openpi/.../config.py)
  --checkpoint "$CKPT"               # step 19999 디렉터리 (params/ · assets/ 를 담은 것; serve_policy 의 --policy.dir 와 같다)
  --model-xml "$MODEL_XML"           # 로봇 모델 (self-filter · 제약 구 · joint 범위) 만 만든다. P0 · V11AB 서버와 같은 파일
  --port "$PORT"                     # bridge (8201) 가 붙는 곳
  --default-prompt "$PROMPT"         # 요청에 prompt 가 없을 때. 학습 prompt 그대로
  --run-dir "$RBY1_AG3S_RUN_NAME"    # results/benchmark/<run> 에 새 run (log · manifest · 기록)
  --record-constraints constraints   # chunk 마다 attention · grounding · ESDF · 제약 여유 npz (run dir 안, 사후 분석용)
  # --- LTE: 거리장 · 로봇 모델 (P0m 그대로) -------------------------------------------------------------------------
  --esdf-backend curobo --voxel 0.020 --fine-voxel 0.005 --tsdf-voxel 0.005   # cuRobo TSDF/ESDF, 거친 20 · 미세 5 mm
  --esdf-margin 0                    # 구 반지름 밖 여유 0 (장애물 행 여유는 --obstacle-margin)
  --links gripper                    # 제약 = 양손 손바닥 + 손가락 4 (팔뚝 · 몸통 제외)
  --target-field-policy exclude-authorized --target-permission-strict   # target 이 빠진 층은 쥐는 손 행만 본다
  --no-self-collision                # 쥔 물체 대 로봇 구 블록 끔 (P0m)
  --capsule-radius-scale 0.05 --sphere-spacing 0.4 --max-spheres-per-capsule 32   # 제약 구 모델 (MJCF 손 mesh 기준)
  --finger-cover both --palm-shell on --palm-shell-margin 5                       # 손가락 몸통 구 · 손바닥 껍질 (5 mm)
  --held-body-cover --held-cover-cap-mm 10 --supported-max-bottom-mm 60           # 쥔 물체 = 손의 일부, 받침면 접촉 허용
  --roi-carve --roi-carve-footprint --roi-carve-footprint-pad-px 0 --roi-carve-footprint-robot ignore --roi-carve-device cuda
  # --- 실물 RB-Y1 (RBY1-REAL, 2026-11-15 추가 flag, 기본 off) ---------------------------------------------------------
  --self-filter-hand-capsules "$HAND_JSON"   # 실물 손 (bracket · 손목 카메라 · 왼손 긴 손가락) capsule 을 self-filter 에만 더함
  --self-filter-hand-fingers "${RBY1_AG3S_HAND_FINGERS:-both}"   # 실물 손가락 원기둥 (r 60 mm). 11-15 shadow 1: left 만 두면 실물 오른 그리퍼 손가락이 점군에 남아 target 으로 잡혔다 -> both (쥔 블록은 keep-last 가 유지)
  --constraint-sphere-trim ee_finger_r1=-0.0402 ee_finger_r2=-0.0402   # 제약 모델 오른손가락 끝을 실물 길이로 (MJCF 손끝 -289 -> 실물 -268 mm, link6). 11-15 shadow 2 재생: 잡을 때 모델 손끝이 테이블을 뚫어 collision HOLD
  # 11-15 22:0x 사용자 지시 (시간 없음): 집기 전 잘 보일 때 블록 대상을 고정, 집은 뒤 바구니 (destination noun) 를 고정
  --latched-identity-hold            # latch (LATCHED · CLOSING) 동안 대상 정체를 '안 보임' 만으로 바꾸지 않는다
  --destination-after-held --destination-held-leader   # 쥔 동안만 목적지 등록, 손 밖 destination attention 1 위 cluster
  --latch-reach-hand-relative --latch-carry-from-closing --latch-reach-kept-unseen   # 쥔 물체를 손과 함께 옮김 (attach_revoked observed_elsewhere 방지)
  --latch-revoke-chunks 0            # attach 뒤 관측으로 떼지 않는다 (집은 뒤 고정; 놓기는 개도)
  # --- ATS: target 찾기 · 범위 (P0m) -------------------------------------------------------------------------------
  --attention-source "$ATTN"         # P0m 셀 L10H7 (옛 16D ckpt 에서 고름) — 새 ckpt 에서 검증 안 됨 (P5)
  --noun-rule libero                 # 'red block' 의 head word 'block' 을 명사로 (기본 fruit 규칙은 못 찾아 attention 이 빔)
  --attention-split-radius-mm 12 --attention-split-ratio-source raw --attention-split-partition --split-supersedes-anchor
  --target-exclusion ball-owned --owned-max-dist-voxels 3   # 명령줄에만 남음 (아래 surface + no-ball 이면 무효, P0 §1.1)
  --target-extent attention-surface --surface-no-ball --attention-surface-device cuda   # target 범위 = depth 연속 표면 추출
  --surface-target-check overlap --surface-keep-last --surface-grasp-hold             # 영역 검사 · 유지 · 쥐는 동안 고정
  --surface-hull-fill --surface-contact-allowance-mm 10                               # 쥐기 직전 hull 채우기 · 접촉 여유 10 mm
  # --- HSR: 쥠 상태 · 단계 (P0m: HSR6 · HSR5 · G1 · A4 없음) ------------------------------------------------------------
  --subtask-from-latch               # 3 단계 gate label = grasp latch (P0m, 학습 요소는 VLA 뿐)
  --closing-keep-geometry --latched-identity-hold --held-slip-detach --kept-geometry-follow --placed-no-seed-certify
  # --- CCR: TrajOpt (P0m) ------------------------------------------------------------------------------------------
  --plan-horizon 16 --lookahead obstacles --lookahead-gate-mm 20   # 16 행 계획, 8 행 (execution_length) 뒤는 look-ahead 만
  --qp-eps 1e-4 --to-fast-eval --esdf-host-mirror --blas-threads 1
  --obstacle-margin 0.010            # 장애물 행 10 mm (target · 지지면 · 쥔 물체 행 0)
  --neighbour-contact-mm 20 --neighbour-palm-contact-mm 10   # 쥐기 직전 손가락 20 · 쥐는 순간 손바닥 10 mm 이웃 겹침 허용 (P0m MuJoCo 데모 값)
  --wrist-track-scale 0.1            # target 150 mm 안에서 손목 추종 약화
  --w-deflection-rate 20 --deflection-rate-after-grasp --continuity-after-grasp   # 쥔 뒤에만 꺾임 변화율 · 연속성
  --hold-follow-to 3                 # 충돌 사유 HOLD 대신 TrajOpt 결과 최대 3 chunk
)
# RBY1-REAL RHT (2026-11-18): 실물 손 · 쥔 물체의 TSDF 잔상 지우기 (지금 손 +10 mm, 직전 12 요청 손 +10 mm 중 이번 프레임 점이 15 mm 안에
# 없는 voxel). 11-15 on 회차 기록: 쥔 구간 위반 voxel 의 현재 관측 지지 0 % (12 중 10), 손 지난 자리에서 6–15 cm.
# 2026-11-19 사용자 결정: 촬영용 기본 켜짐 (끄려면 RBY1_AG3S_TRAIL_CARVE=0). Panda 에는 적용 안 함 (serve_safe 가 --robot rby1 외에는 거절).
if [ "${RBY1_AG3S_TRAIL_CARVE:-1}" = 1 ]; then ARGS+=(--real-hand-trail-carve); fi
# 2026-11-20 RGL · RCC (basket_left replay 근거, outputs/2026-11-20_rby1_real_basket_left_ag3s): 실물 그리퍼 쥠 판정 · 접근 중 reach.
# 시험 중이라 기본 꺼짐 (켜기: RBY1_AG3S_RGL=1). RBY1_AG3S_EXTRA_ARGS: replay A/B 용 추가 serve_safe 인자 (공백 구분).
if [ "${RBY1_AG3S_RGL:-0}" = 1 ] && [ ${#PROFILE_ARGS[@]} -eq 0 ]; then ARGS+=(--real-gripper-latch --latch-carry-closing-only); fi
if [ ${#PROFILE_ARGS[@]} -gt 0 ]; then ARGS+=("${PROFILE_ARGS[@]}"); fi
if [ -n "${RBY1_AG3S_EXTRA_ARGS:-}" ]; then read -r -a _extra <<< "$RBY1_AG3S_EXTRA_ARGS"; ARGS+=("${_extra[@]}"); fi
if [ "$MODE" = shadow ]; then ARGS+=(--shadow); fi   # shadow: 응답 shadow=true, 서버 warm-start 기준 = reference

LOCK=("$PY" scripts/setup/gpu_lock.py exclusive --est-gib "$EST_GIB" --tag "rby1-real-ag3s-$MODE"
      --wait-max-s "${AG3S_GPU_WAIT_MAX_S:-0}" --)
SERVE=(env -u AG3S_RUN_DIR -u AG3S_RBY1_JOINT_ZERO_OFFSETS "${CALIB_ENV[@]}" "$PY" -m AG3S.trajopt.serve_safe "${ARGS[@]}")

if [ "$PRINT" = "--print-args" ]; then
  printf '%s\n' "${ARGS[@]}"
  exit 0
fi
if [ "$PRINT" = "--print" ]; then
  echo "# mode=$MODE port=$PORT tmux=$TMUX_SESSION (아무것도 시작하지 않음)"
  printf '%q ' "${LOCK[@]}" "${SERVE[@]}"; echo
  exit 0
fi

[ -d "$CKPT/params" ] || { echo "checkpoint 아님 (params 없음): $CKPT" >&2; exit 1; }
[ -f "$MODEL_XML" ] && [ -f "$HAND_JSON" ] || { echo "model xml · hand json 없음" >&2; exit 1; }

if [ "${1:-}" = "_fg" ] || [ "${2:-}" = "_fg" ]; then
  echo "$(date -Is) serve_safe mode=$MODE port=$PORT ckpt=$CKPT run=$RBY1_AG3S_RUN_NAME est=${EST_GIB}GiB calib=$(basename "$CALIB") joint_offsets=${#CALIB_ENV[@]} hand=$(basename "$HAND_JSON")"
  env -u AG3S_RUN_DIR "$PY" -c 'import openpi, AG3S, sys; print("openpi:", openpi.__file__); print("AG3S:", AG3S.__file__)'
  "$PY" scripts/setup/gpu_lock.py status || true
  exec "${LOCK[@]}" "${SERVE[@]}"
fi

command -v tmux >/dev/null || { echo "tmux 없음" >&2; exit 1; }
tmux has-session -t "$TMUX_SESSION" 2>/dev/null && { echo "tmux session 이 이미 있음: $TMUX_SESSION (끄기: tmux kill-session -t $TMUX_SESSION)" >&2; exit 1; }
mkdir -p "$ROOT/.runtime/rby1_real_ag3s"
LOG="$ROOT/.runtime/rby1_real_ag3s/serve_${RBY1_AG3S_RUN_NAME}.console.log"
tmux new-session -d -s "$TMUX_SESSION" \
  "cd '$ROOT' && RBY1_PROFILE='$PROFILE' RBY1_AG3S_TRAIL_CARVE='${RBY1_AG3S_TRAIL_CARVE:-1}' RBY1_AG3S_RGL='${RBY1_AG3S_RGL:-0}' RBY1_AG3S_BASKET_LEFT_FIX='${RBY1_AG3S_BASKET_LEFT_FIX:-1}' RBY1_AG3S_EXTRA_ARGS='${RBY1_AG3S_EXTRA_ARGS:-}' RBY1_AG3S_CALIB='$CALIB' RBY1_AG3S_HAND='$HAND_JSON' RBY1_AG3S_RUN_NAME='$RBY1_AG3S_RUN_NAME' AG3S_SERVE_PORT='$PORT' AG3S_EST_GIB='$EST_GIB' RBY1_AG3S_CKPT='$CKPT' RBY1_AG3S_ATTN='$ATTN' RBY1_AG3S_PROMPT='$PROMPT' AG3S_GPU_WAIT_MAX_S='${AG3S_GPU_WAIT_MAX_S:-0}' bash scripts/rby1/real_ag3s_serve.sh $MODE _fg 2>&1 | tee -a '$LOG'; echo '[끝남] Enter 로 닫기'; read"
echo "started tmux '$TMUX_SESSION' mode=$MODE port=$PORT (gpu_lock exclusive 를 기다릴 수 있음: python scripts/setup/gpu_lock.py status)"
echo "console log: $LOG   run dir: \$AG3S_STORAGE_ROOT/results/benchmark/$RBY1_AG3S_RUN_NAME"

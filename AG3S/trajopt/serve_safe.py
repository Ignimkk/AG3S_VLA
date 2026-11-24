"""GPU 서버 진입점 — π0.5 (+SEAM) + AG3S + TO 를 한 프로세스로 서빙한다.

`openpi/scripts/serve_policy.py` 를 고치지 않는다. 그 스크립트가 하는 일(체크포인트로 정책을
만들고 websocket 으로 띄우기)을 그대로 부르고, 정책을 `SafePolicy` 로 한 겹 감쌀 뿐이다.
openpi 는 vendored 서브모듈이라 손대면 다음 sync 에서 충돌하고, 그 충돌을 푸는 사람은 이 감싸기가
왜 거기 있었는지 모른다.

    python -m AG3S.trajopt.serve_safe \\
        --config pi05_rby1_atomic_lora \\
        --checkpoint ${AG3S_PROJECT_ROOT}/.../29999 \\
        --model-xml <RB-Y1 씬 XML> --port 8000

`--no-safe` 로 띄우면 감싸지 않는다 — 기존 서빙과 같은 동작이라, 문제가 안전 계층에 있는지
아닌지를 플래그 하나로 가를 수 있다. (T39 부터 `SeededPolicy` 한 겹만 — 요청에 `policy_seed` 가 없으면
요청을 그대로 넘기는 감싸개다. `trajopt/policy_seed.py`.)

**정책 RNG seed (T39).** 요청에 seed (`ag3s/policy_seed`, `--no-safe` 는 맨 키 `policy_seed`) 가 있으면
그 요청의 `policy.infer` 직전에 정책 RNG 를 `jax.random.key(seed)` 로 다시 놓는다. 없으면 RNG 는 서버
시작 때의 `jax.random.key(0)` 에서 요청마다 이어 split 된다 (T39 전 동작). `wire.py` 머리말.

`--no-perception` (T27) 은 그 사이다: π0.5 → **TO 만** 돌리고 AG3S·depth·ESDF·attention 두 번째
사본·grasp latch 를 하나도 만들지 않는다 (`trajopt/to_only_policy.py`). `--no-limits` 는 TO 에서 joint
position box · 속도 · 가속도 행을 뺀다 (trust region 과 첫 스텝 anchor 는 남는다). 사용자 사다리 실험:

    E1 "TO only"  --no-perception --no-limits --w-smooth 0 --w-continuity 0
    E2            --no-perception
    E3            (flag 없음 = AG3S + 거리장, 충돌 제약은 gripper 에만 — `--links` 기본)

세 판 모두 로컬은 `pi05_infer.py --safe-remote --safe-gate off` 다 (판정은 기록만, HOLD 없음).

`--shadow` 는 **계산을 줄이지 않는다.** AG3S·ESDF·SQP·판정이 전부 돌고 `actions` 도 그대로
refined 다. 응답에 정책 **원본** 청크를 `actions_reference` 로 함께 실어, 로컬이 그것을
실행할 수 있게 하는 것뿐이다 (T5 — 수정이 여유거리를 나쁘게 만드는지를 로봇을 움직이기 전에
본다). 로컬도 `pi05_infer.py --safe-shadow` 로 켜야 하고, 짝이 안 맞으면 클라이언트가 즉시
죽는다 — 조용히 refined 를 실행하면 shadow 가 아닌데 shadow 라고 기록된다.
"""

from __future__ import annotations

import argparse
import logging
import math
import pathlib
import sys
from collections.abc import Sequence
from common.run_output import add_run_dir_argument, configure_run_logging, prepare_run_outputs


def constraint_links_minus(present: Sequence[str], exclude: Sequence[str],
                           *, known: Sequence[str] = ()) -> tuple[str, ...]:
    """`present` 에서 `exclude` 를 뺀 link 이름. **없는 이름을 주면 여기서 죽는다.**

    조용히 넘어가면 오타 하나로 **아무것도 안 빠진 채 "뺐다" 고 믿게 된다** — 이 프로젝트가
    이미 밟은 함정이다 (`EE_BODY_L` 대 `ee_left`, gripper 열 6 대 7). `link_filter` 는
    집합 교집합이라 모르는 이름을 그냥 버리므로 (`urdf_sphere_chain.py:389`
    `keep = set(link_filter)`), 검사는 필터를 만드는 이 자리에서 해야 한다.

    Args:
        present: 지금 제약 모델이 구를 갖고 있는 link 이름 (`sphere_link_names`).
        exclude: 빼 달라고 받은 이름.
        known: URDF 의 전체 link 이름. 주면 **"URDF 에 없는 이름"** 과 **"URDF 에는 있지만
            제약 모델에 구가 없는 link"** 를 갈라 말한다 — 후자는 빼도 아무 일이 안 일어나므로
            뺐다고 믿는 것이 그대로 위험이다.

    Returns:
        `link_filter` 에 그대로 넘길 수 있는, 순서를 지킨 link 이름 tuple.
    """
    present_order = tuple(dict.fromkeys(present))
    present_set = set(present_order)
    asked = tuple(dict.fromkeys(exclude))
    known_set = set(known)

    missing = [n for n in asked if n not in present_set]
    if missing:
        unknown = [n for n in missing if known_set and n not in known_set]
        sphereless = [n for n in missing if n not in unknown]
        detail = []
        if unknown:
            detail.append(f"URDF 에 없는 이름: {unknown}")
        if sphereless:
            detail.append(f"URDF 에는 있지만 제약 모델에 구가 없는 link: {sphereless}")
        raise ValueError(
            "--exclude-links 가 제약 모델에 없는 이름을 받았습니다 — "
            + "; ".join(detail or [f"제약 모델에 없는 이름: {missing}"])
            + f". 조용히 넘기면 아무것도 안 빠진 채 뺐다고 믿게 되므로 여기서 멈춥니다. "
              f"지금 제약 모델의 link: {sorted(present_set)}")

    kept = tuple(n for n in present_order if n not in set(asked))
    if not kept:
        raise ValueError(
            f"--exclude-links {list(asked)} 가 제약 모델의 link 를 전부 뺐습니다. 충돌 제약 "
            "행이 하나도 없는 실행은 안전 계층이 꺼진 것과 같으므로(그런데 켜진 것처럼 "
            "보입니다) 여기서 멈춥니다 — 그럴 의도면 --no-safe 를 쓰십시오")
    return kept


#: `--links` 선택지. **첫 항목이 기본이다 — T27 부터 `gripper`** (사용자 판정 2026-09-28: "거리장 충돌제약은
#: gripper 에만, 나머지 link 은 전부 제외"). 손바닥 둘 + 손가락 넷(`GRIPPER_LINKS`)에만 제약이 걸린다.
#: `arms`(T27 전 기본) · `all` 은 옵션으로 남고, 고르면 시작 로그가 크게 말한다.
#: T46f A14 — `gripper_wrist` (맨 뒤 — 기본은 그대로 `gripper`) = gripper + 손목 (`link_*_arm_5` · `link_*_arm_6` ·
#: `FT_sensor_*`). 이 집합은 **늘 보정 형상** (`wrist_cover`, MJCF collision mesh 의 몸통 구 — URDF arm_5 capsule 이
#: 손을 삼키지 않는다) 으로 짓는다 (`build_ag3s` · `wrist_cover_options`).
LINK_GROUPS: tuple[str, ...] = ("gripper", "arms", "all", "gripper_wrist")

#: `--links` 의 기본값. `LINK_GROUPS[0]` 과 같다 — 두 곳에 적지 않는다.
DEFAULT_LINKS: str = LINK_GROUPS[0]


def target_field_policy_choices() -> tuple[str, ...]:
    """`--target-field-policy` 선택지 (CLI 는 하이픈, config 는 밑줄).

    목록의 정본은 `ConstraintConfig` 쪽 하나다 (`config.TARGET_FIELD_POLICIES`) — 선택지를
    여기 다시 적으면 갈라지고, 갈라지는 날 parser 가 받은 이름이 config 에 없는 이름이 된다.
    """
    from AG3S.ag3s.config import TARGET_FIELD_POLICIES

    return tuple(name.replace("_", "-") for name in TARGET_FIELD_POLICIES)


def resolve_target_field_policy(value: str) -> str:
    """`"exclude-authorized"` → `"exclude_authorized"`. 모르는 이름은 여기서 죽는다."""
    from AG3S.ag3s.config import TARGET_FIELD_POLICIES

    text = str(value).strip().lower().replace("-", "_")
    if text not in TARGET_FIELD_POLICIES:
        raise ValueError(
            f"--target-field-policy 는 {list(target_field_policy_choices())} 중 하나여야 "
            f"합니다: {value!r}")
    return text


def _policy_reads_target_free(value: str) -> bool:
    """T46f A14 — `--target-field-policy` 가 target-free 계층을 읽는가 (`config.TARGET_FREE_POLICIES`). `relax` ·
    `none` 은 아니다. 모르는 이름은 `resolve_target_field_policy` 가 거절한다."""
    from AG3S.ag3s.config import TARGET_FREE_POLICIES

    return resolve_target_field_policy(value) in TARGET_FREE_POLICIES


def constraint_link_filter(links: str):
    """`--links` 값 → `build_constraint_robot_model(link_filter=...)` 에 줄 것.

    `gripper`(기본, T27) = **손바닥 2 + 손가락 4** · `arms` = 양팔 14 link + 손가락 4 · `all` = 전신(`None`) ·
    `gripper_wrist` (T46f A14) = gripper + `link_*_arm_5` · `link_*_arm_6` · `FT_sensor_*` (형상은 `wrist_cover`).

    이름 목록을 `grounding_report` 에서 가져오는 것이 요점이다 (T7b). 같은 일을
    `--exclude-links` 로 하려면 남길 것 넷을 빼고 열넷을 손으로 적어야 하고, `link_filter` 는
    집합 교집합이라 오타 하나가 조용히 사라진다 — 그래서 집합 이름을 선택지로 둔다.
    """
    from AG3S.ag3s.experiments.reports.grounding_report import (
        ARM_LINKS, GRIPPER_LINKS, GRIPPER_WRIST_LINKS)

    if links == "all":
        return None
    if links == "arms":
        return ARM_LINKS
    if links == "gripper":
        return GRIPPER_LINKS
    if links == "gripper_wrist":
        return GRIPPER_WRIST_LINKS
    raise ValueError(f"--links 는 {LINK_GROUPS} 중 하나여야 합니다: {links!r}")


def parse_link_scales(pairs: Sequence[str]) -> dict[str, float]:
    """`["gripper=0.35"]` → `{link: scale}`. 빈 입력이면 빈 dict (예전과 같은 모델).

    키는 **link 이름이거나 `--links` 의 집합 이름** (`arms` · `gripper`)이다. 집합 이름을
    받는 것이 이 flag 의 요점이다 — 손가락 넷을 손으로 적는 것이 오타 위험이기 때문이다.
    `all` 은 받지 않는다: 전신에 거는 배율은 `--capsule-radius-scale` 그 자체다.

    형식이 아니거나 배율이 0 이하면 **여기서 죽는다.** 조용히 버리면 얇게 했다고 믿은 채
    예전 굵기로 뜨고, 그것이 `--exclude-links` 가 이미 밟은 함정이다. URDF 에 없는 이름은
    `UrdfSphereChain` 이 거절한다 — 검사는 이름을 아는 곳에서 한다.
    """
    out: dict[str, float] = {}
    for item in pairs or ():
        text = str(item)
        if "=" not in text:
            raise ValueError(
                f"--capsule-radius-scale-link 는 LINK=배율 형식입니다: {text!r} "
                f"(예: gripper=0.35, link_left_arm_5=0.8)")
        name, _, value = text.partition("=")
        name = name.strip()
        try:
            scale = float(value)
        except ValueError:
            raise ValueError(
                f"--capsule-radius-scale-link {text!r} 의 배율이 숫자가 아닙니다") from None
        if not scale > 0.0:
            raise ValueError(
                f"--capsule-radius-scale-link {text!r}: 배율은 0 보다 커야 합니다")
        if name == "all":
            raise ValueError(
                "--capsule-radius-scale-link all=... 은 받지 않습니다. 전신에 거는 배율은 "
                "--capsule-radius-scale 그 자체입니다")
        if name in LINK_GROUPS:
            group = constraint_link_filter(name)
            for link in group or ():
                out[str(link)] = scale
        elif not name:
            raise ValueError(f"--capsule-radius-scale-link {text!r}: link 이름이 비었습니다")
        else:
            out[name] = scale
    return out


def parse_link_extents(pairs: Sequence[str]) -> dict[str, tuple[float, float]]:
    """`["link_left_arm_5=-0.10"]` → `{link: (z_min, z_max)}`. 빈 입력이면 빈 dict (예전 모델).

    **단위는 미터다** (`--esdf-margin` 과 같은 규약). `LINK=Z` 는 "z 이상만 남긴다" = 원위
    절단면이고 (RB-Y1 팔의 원위 방향이 −z 다), `LINK=Zmin:Zmax` 는 그 구간만 남긴다.

    `|z| > 3 m` 는 **거절한다.** mm 로 적어 `-100` 을 주면 유지 구간이 `[-100 m, inf]` 가 되어
    **아무것도 안 잘리는데 잘랐다고 믿는다** — 이 flag 에서 가장 있을 법한 실수이고, 조용히
    지나가면 안 되는 종류다 (`--capsule-radius-scale-link` 의 오타 거절과 같은 규율).

    집합 이름(`arms`·`gripper`·`all`)은 받지 않는다. 절단면은 **link frame 의 z** 이고 그 값은
    link 마다 다른 것을 뜻하므로, 집합에 한 숫자를 거는 것은 뜻이 없다 — 양팔을 자르려면 두
    이름을 다 적는다 (`link_left_arm_5=-0.10 link_right_arm_5=-0.10`).
    """
    out: dict[str, tuple[float, float]] = {}
    for item in pairs or ():
        text = str(item)
        if "=" not in text:
            raise ValueError(
                f"--capsule-extent-link 는 LINK=Z 또는 LINK=Zmin:Zmax 형식입니다 (미터): "
                f"{text!r} (예: link_left_arm_5=-0.10)")
        name, _, value = text.partition("=")
        name = name.strip()
        if not name:
            raise ValueError(f"--capsule-extent-link {text!r}: link 이름이 비었습니다")
        if name in LINK_GROUPS:
            raise ValueError(
                f"--capsule-extent-link {text!r}: 집합 이름({LINK_GROUPS})은 받지 않습니다. "
                "절단면은 link frame 의 z 이므로 link 마다 뜻이 다릅니다 — 이름을 각각 적으십시오")
        try:
            parts = [float(v) for v in value.split(":")] if ":" in value else [float(value)]
        except ValueError:
            raise ValueError(
                f"--capsule-extent-link {text!r} 의 z 가 숫자가 아닙니다 (미터)") from None
        if any(abs(v) > 3.0 for v in parts):
            raise ValueError(
                f"--capsule-extent-link {text!r}: **단위는 미터입니다.** |z| > 3 m 는 받지 "
                f"않습니다 — mm 로 적으면 아무것도 안 잘리는데 잘랐다고 믿게 됩니다 "
                f"(-100 mm 는 -0.10 입니다)")
        if len(parts) == 1:
            out[name] = (parts[0], float("inf"))
        elif len(parts) == 2:
            if not parts[0] < parts[1]:
                raise ValueError(
                    f"--capsule-extent-link {text!r}: Zmin < Zmax 여야 합니다")
            out[name] = (parts[0], parts[1])
        else:
            raise ValueError(
                f"--capsule-extent-link {text!r}: 값은 Z 하나이거나 Zmin:Zmax 둘입니다")
    return out


#: `--w-*` flag 이름 → `CostConfig` 필드 이름. 목록이 한 곳이어야 flag 를 더할 때 announce 와
#: config 가 갈라지지 않는다.
COST_WEIGHTS: tuple[str, ...] = ("w_track", "w_smooth", "w_continuity", "w_slack",
                                 # T43 TA (B) — `--w-deflection-rate`
                                 "w_deflection_rate")


def cost_overrides(args) -> dict[str, float]:
    """`--w-*` 중 **실제로 준 것만** 담은 dict. 안 준 flag 는 키가 아예 없다.

    `sphere_options` 와 같은 계약이다 — 기본값을 여기 적으면 `CostConfig` 와 두 곳이 되고,
    갈라지는 날 목적함수가 조용히 달라진다. 빈 dict 면 `TrajOptConfig` 호출이 예전과 글자
    그대로 같다.
    """
    given = {name: getattr(args, name, None) for name in COST_WEIGHTS}
    out: dict = {k: float(v) for k, v in given.items() if v is not None}
    if getattr(args, "deflection_rate_after_grasp", False):
        out["deflection_rate_after_grasp"] = True   # IFG-TOB (needs --w-deflection-rate > 0)
    if getattr(args, "smooth_on_deviation", False):
        out["smooth_on_deviation"] = True   # SL11 (off: no key)
    if getattr(args, "grasp_anchor", None) is not None:
        # IFG-TOA: one weight for both palm terms (per m^2), optional activation radius (mm).
        out["w_grasp_tcp"] = out["w_grasp_goal"] = float(args.grasp_anchor)
        if getattr(args, "grasp_anchor_path_weight", None) is not None:
            # AG3S-PRE-CORE-TO E1-C: the palm path-tracking weight on its own (0 = goal term only).
            out["w_grasp_tcp"] = float(args.grasp_anchor_path_weight)
    if getattr(args, "grasp_goal_box", None) is not None:
        out["grasp_goal_box"] = float(args.grasp_goal_box) / 1000.0   # AG3S-PRE-CORE-TO E1-B (mm -> m)
    if (getattr(args, "grasp_goal_window", None) or "close") != "close":
        out["grasp_goal_window"] = str(args.grasp_goal_window)   # AG3S-PRE-CORE-TO-GGW (close: no key)
    if getattr(args, "continuity_after_grasp", False):
        out["continuity_after_grasp"] = True   # AG3S-PRE-CORE-TO-GGW (off: no key)
    if (getattr(args, "grasp_anchor", None) is not None or getattr(args, "grasp_goal_box", None) is not None) \
            and getattr(args, "grasp_anchor_radius_mm", None) is not None:
        out["grasp_anchor_radius"] = float(args.grasp_anchor_radius_mm) / 1000.0
    if getattr(args, "wrist_track_scale", None) is not None:
        out["wrist_track_scale"] = float(args.wrist_track_scale)   # IFG-TOW
    if getattr(args, "grasp_set_to", False):
        out["grasp_set"] = True   # T72 (off: no key; the fixed values stay in `CostConfig.grasp_set_*`)
        if getattr(args, "grasp_set_track_scale", None) is not None:
            out["grasp_set_track_scale"] = float(args.grasp_set_track_scale)   # T72 step 1
        if getattr(args, "grasp_set_full_horizon", False):
            out["grasp_set_full_horizon"] = True   # T72b ①
        if getattr(args, "grasp_set_field_only", False):
            out["grasp_set_field_only"] = True   # T72b ②
        if getattr(args, "grasp_set_gate_mm", None) is not None:
            out["grasp_set_gate"] = float(args.grasp_set_gate_mm) / 1000.0   # T72b ③
        if getattr(args, "grasp_set_budget_ms", None) is not None:
            out["grasp_set_time_budget_ms"] = float(args.grasp_set_budget_ms)   # T72b ④
    if getattr(args, "geo_grasp", False):
        # AG3S-GEO-GRASP: B1 = --geo-grasp; B2 = + --geo-track-scale S --geo-continuity-off
        out["geo_grasp"] = True
        for flag, key, conv in (("geo_grasp_selection", "geo_grasp_selection", str), ("geo_grasp_mu", "geo_grasp_mu", float),
                                ("geo_w_pos", "geo_w_pos", float), ("geo_w_rot", "geo_w_rot", float),
                                ("geo_track_scale", "geo_track_scale", float),
                                ("geo_carry_requests", "geo_carry_requests", int),
                                ("geo_close_timeout", "geo_close_timeout", int),
                                ("geo_close_tol_deg", "geo_close_tol_rot_deg", float),
                                ("geo_close_gate", "geo_close_gate", str),
                                ("geo_goal_mode", "geo_goal_mode", str),
                                ("geo_correct_deg", "geo_correct_rot_deg", float),
                                ("geo_correct_max_offset", "geo_correct_max_offset", float)):
            if getattr(args, flag, None) is not None:
                out[key] = conv(getattr(args, flag))
        if getattr(args, "geo_correct_mm", None) is not None:
            out["geo_correct_pos"] = float(args.geo_correct_mm) / 1000.0
        if getattr(args, "geo_close_tol_mm", None) is not None:
            out["geo_close_tol_pos"] = float(args.geo_close_tol_mm) / 1000.0
        if getattr(args, "geo_continuity_off", False):
            out["geo_continuity_off"] = True
        for flag in ("geo_wrist_check", "geo_arm_check", "geo_obstacle_memory"):   # task §3g-1
            if getattr(args, flag, False):
                out[flag] = True
        if getattr(args, "geo_time_budget_ms", None) is not None:                 # task §3i
            out["geo_time_budget_ms"] = float(args.geo_time_budget_ms)
        if getattr(args, "geo_obstacle_source", None) is not None:                # task §3j
            out["geo_obstacle_source"] = str(args.geo_obstacle_source)
    return out


def announce_collision_switch(enabled: bool) -> None:
    """**충돌 제약이 꺼져 있으면 크게 말한다.** `--no-self-collision` 과 같은 수위다.

    그쪽은 쥔 물체 대 로봇 한 블록을 껐고, 이쪽은 **충돌 제약 전부**다. 조용히 이 설정으로 떠
    있는 것은 안전 계층이 꺼진 서버를 켜진 것처럼 보이게 하는 것이다.
    """
    if enabled:
        return
    logging.getLogger(__name__).warning(
        "!!! COLLISION CONSTRAINTS ARE OFF (--no-collision) !!!\n"
        "    최적화기는 충돌 행을 **하나도** 보지 않습니다 — 로봇이 무엇에 부딪혀도 아무도 막지 "
        "않습니다. 테이블·crate·사과·자기 자신 전부입니다.\n"
        "    TO 는 그대로 돕니다 (추적·jerk·연속성·limit·SQP). `--no-safe` 와 다릅니다.\n"
        "    **여유거리 측정은 계속 돕니다** — max_violation_m 은 참값이고, 궤적이 실제로 무엇을 "
        "했는지 말합니다. 다만 그것을 **강제하지 않았습니다.** 그 사실이 응답 notes 와 "
        "metrics['collision_enabled'] 에 실립니다.\n"
        "    **진단용입니다.** 되돌리는 방법은 이 flag 를 빼는 것뿐입니다.")


def announce_limits_switch(limits) -> None:
    """**joint limit 행이 꺼져 있으면 크게 말한다** (T27, `--no-limits`). `limits` 는 `LimitsConfig`.

    무엇이 남는지를 **같은 줄에** 말한다 — trust region 과 첫 스텝 anchor 는 SQP 장치라 남는다.
    그것을 안 적으면 *"limit 을 다 뺐는데 첫 스텝이 움직였다"* 를 읽을 근거가 없다.
    """
    off = [name for name in ("position", "velocity", "acceleration")
           if not getattr(limits, f"enforce_{name}")]
    if not off:
        return
    anchor = bool(getattr(limits, "enforce_velocity", True) or getattr(limits, "keep_anchor", False))
    logging.getLogger(__name__).warning(
        "!!! JOINT LIMIT ROWS ARE OFF (--no-limits): %s !!!\n"
        "    최적화기는 이 한계를 **보지 않습니다** — 청크가 로봇 한계를 넘어도 그대로 나갑니다.\n"
        "    남는 것: SQP trust region (sqp.trust_radius) · 첫 스텝 anchor %s.\n"
        "    기록의 limit_overshoot 는 로봇 자신의 한계로 계속 잽니다 (강제하지 않은 값).",
        ", ".join(off),
        "(|Q0 − q_now| ≤ v_max·dt — 남음)" if anchor else "(**없음**)")


def announce_no_perception() -> None:
    """**지각이 없는 서버로 떠 있으면 크게 말한다** (T27, `--no-perception`)."""
    logging.getLogger(__name__).warning(
        "!!! NO PERCEPTION (--no-perception): π0.5 → TO ONLY !!!\n"
        "    AG3S · depth · 점군 · ESDF · attention(두 번째 체크포인트 사본) · grasp latch 가 "
        "**하나도 없습니다.** 최적화기는 빈 세계를 봅니다 — 충돌 행 0, 충돌 판정 없음.\n"
        "    `--no-collision` 과 다릅니다 (그쪽은 행만 끄고 지각·거리장·판정이 전부 돕니다).\n"
        "    응답: actions = refined · actions_reference · to · safe=True · "
        "verdict_reasons=[no_perception].\n"
        "    **로컬은 `--safe-gate off` 여야 합니다** — 사유 게이트는 no_perception 을 HOLD 로 "
        "읽습니다 (검사되지 않은 청크).")


def announce_cost_weights(overrides: dict) -> None:
    """**기본이 아닌 목적함수로 떠 있으면 크게 말한다.**

    충돌 제약과 달리 이 넷은 *"무엇을 금지하나"* 가 아니라 *"무엇을 더 좋다고 보나"* 를 바꾼다.
    그래서 조용히 달라져도 위반 수치에는 안 나타나고, **청크가 얼마나 바뀌었나**에만 나타난다 —
    그 값은 지금까지 closed loop 기록에 없었다 (T9 가 그것을 실었다). 로그가 이 조합을 적어야
    두 실행의 궤적 차이를 목적함수 차이로 되짚을 수 있다.
    """
    if not overrides:
        return
    from AG3S.trajopt.config import CostConfig

    base = CostConfig()
    logging.getLogger(__name__).warning(
        "!!! THE OBJECTIVE IS NOT THE DEFAULT ONE !!!\n    %s\n"
        "    제약이 아니라 **목적함수**를 바꾼 것입니다 — 위반 수치는 그대로여도 청크가 달라집니다."
        " 응답의 actions_reference 와 actions 를 견주면 그 크기가 보입니다.",
        ", ".join(f"{k}: {_fmt_cost(getattr(base, k))} → {_fmt_cost(v)}" for k, v in sorted(overrides.items())))


def _fmt_cost(value) -> str:
    """`announce_cost_weights` — numbers (and bools) as before (`:g`), a string option (`grasp_goal_window`, `geo_goal_mode`) as is."""
    return f"{value:g}" if isinstance(value, (int, float)) else str(value)


def announce_reference_payload() -> None:
    """**데이터 한 가지 사실만 말한다** — 응답이 정책 원본 청크를 함께 싣는다 (T9).

    **모드를 주장하지 않는다.** 처음 쓴 문구는 여기서 *"the robot still executes the refined
    chunk"* 라고 단정했는데, `--shadow` 로 띄운 서버에서는 그 문장이 거짓이다. 데이터를 설명하는
    줄이 모드를 단정하면 `announce_execution_mode` 와 반대를 말할 수 있고, T9 이 끊으려던 겸직이
    로그에서 되살아난다. 모드는 그 함수만 말한다 — 여기서는 그쪽을 가리키기만 한다.
    """
    logging.getLogger(__name__).info(
        "response carries %r on every chunk (T9): the policy's ORIGINAL chunk rides next to the "
        "refined one, in BOTH modes, so 'how much did TO change it' is measurable in closed loop "
        "too. This key is data, not a mode — which chunk the robot executes is the next line. "
        "Cost: a planning record row grows from ~19.8 KB to ~36.7 KB.", wire_reference_key())


def announce_execution_mode(shadow: bool) -> None:
    """**로봇이 무엇을 실행하는가.** 모드는 `shadow` 로만 말한다.

    T9 이 이 자리를 한 번 거짓으로 만들었다. 예전 문구는 closed loop 을
    *"the response carries the refined chunk only (no 'actions_reference' key)"* 라고 적었는데,
    T9 부터 원본 청크는 **두 모드 모두** 실리므로 앞 절반이 거짓이 됐다 — 같은 시작 로그 안에서
    두 줄이 반대를 말했다.

    원인은 문구가 아니라 **키 이름을 모드의 설명에 쓴 것**이다. 그러면 데이터 키가 다시 모드를
    겸하기 시작하고, T9 가 끊은 겸직이 로그에서 되살아난다. 그래서 여기서는 `actions_reference`
    를 **입에 올리지 않는다** — 그 키를 설명하는 줄은 따로 있다 (위의 "response carries ...").

    셋은 **각각 다른 사실**이고, 문장도 셋으로 갈라 적는다.

    1. 로봇이 무엇을 실행하는가 (refined / 정책 원본).
    2. 원본 청크가 기록에 실리는가 — **두 모드 모두 실린다.** 모드의 특징이 아니다.
    3. 로컬의 `--safe-shadow` 짝이 맞아야 하는가 — 안 맞으면 클라이언트가 즉시 죽는다.
    """
    log = logging.getLogger(__name__)
    if shadow:
        log.info(
            "SHADOW mode (%s=True): everything runs (AG3S · ESDF · SQP · verdict) and **the "
            "robot executes the POLICY chunk, not the refined one** — the local side makes that "
            "choice. The local side must run with --safe-shadow; a mismatched pair fails "
            "immediately on the client. Carrying the original chunk is NOT what makes this "
            "shadow: every response carries it in either mode (see the line above).",
            wire_shadow_key())
        return
    log.info(
        "closed-loop mode (%s=False): **the robot executes the REFINED chunk.** Local "
        "--safe-shadow will refuse to run against this server (the pair must match, and the "
        "client fails immediately). The policy's original chunk is still carried in every "
        "response for the record — that is data, not a mode (see the line above).",
        wire_shadow_key())


def announce_row_budget(*, n_constraint_spheres: int, n_filter_spheres: int,
                        planned: int | None = None, rows_per_step: int | None = None) -> None:
    """구 개수와 **행 개수**를 시작 로그에 찍는다. 실시간으로 도는지가 여기 달렸다.

    `--sphere-spacing` 을 내려 구를 촘촘하게 만들면 구 개수가 는다. 그런데 **QP 행은 늘지
    않는다** — `horizon × reduction.rows_per_step` 이고 구 개수와 무관하다
    (`linearize.py` 의 활성 띠). 늘어나는 것은 ESDF 질의점 수와 FK 평가 비용이다 (실측: 구
    120 → 218 에서 QP 행 192 그대로, FK 0.509 → 0.690 ms). 그 구분이 로그에 있어야 "구를 늘렸다"
    가 "실시간을 잃었다" 로 읽히지 않는다.
    """
    log = logging.getLogger(__name__)
    if planned is None or rows_per_step is None:
        log.info("AG3S spheres: constraint %d, self-filter %d",
                 n_constraint_spheres, n_filter_spheres)
        return
    log.info(
        "row budget: 제약 구 %d 개 → ESDF 질의 행 %d/청크 (%d 스텝 × %d 구) · "
        "QP 행 %d/청크 (%d × rows_per_step %d, **구 개수와 무관**) · 자기 필터 구 %d 개",
        n_constraint_spheres, planned * n_constraint_spheres, planned, n_constraint_spheres,
        planned * rows_per_step, planned, rows_per_step, n_filter_spheres)


def announce_diagnostic_scope(*, links: str, self_collision: bool,
                              link_scales: dict, constraint_links: Sequence[str] = (),
                              filter_spheres: int | None = None,
                              target_field_policy: str = "relax",
                              authorized_links: Sequence[str] = (),
                              link_extents: dict | None = None,
                              radius_by_link: str = "") -> None:
    """**무엇을 끄고 떴는지 시작 로그에 크게 찍는다.** 조용한 것이 이 프로젝트의 함정이다.

    `--exclude-links` 와 `--sphere-*` 가 같은 성질의 flag 이고 같은 크기로 말한다. 이 함수를
    따로 뺀 이유는 하나다 — 메시지가 실제로 나가는지 테스트가 MuJoCo 없이 확인할 수 있어야
    한다. `build_ag3s` 안에 묻어 두면 그 검사가 소스 문자열 비교로 내려간다.
    """
    log = logging.getLogger(__name__)
    if links != DEFAULT_LINKS:
        # **T27 에서 방향이 뒤집혔다.** 기본이 `gripper` 이므로 이제 크게 말하는 쪽은 `arms`·`all`
        # 이다 — 팔뚝·손목·몸통까지 제약에 걸리면 파지 접근이 그 행에 밀린다 (T6d·T7b 가 그것을
        # 쟀다). 사용자 판정(2026-09-28)이 gripper 이므로 그 밖은 비기본이다.
        log.warning(
            "!!! CONSTRAINT SCOPE IS %s, NOT THE DEFAULT %r !!!\n"
            "    제약이 걸리는 link: %s\n"
            "    **손 밖의 link(팔뚝·손목·%s)까지 거리장 제약이 걸립니다** — 파지 접근이 그 행에 "
            "밀려 청크가 바뀔 수 있습니다 (T6d·T7b). 사용자 판정(2026-09-28)의 기본은 gripper "
            "(손바닥 2 + 손가락 4) 입니다.",
            links.upper(), DEFAULT_LINKS, ", ".join(str(n) for n in constraint_links) or "(전신)",
            "몸통·바퀴·베이스" if links == "all"
            else "FT sensor (MJCF mesh 보정 형상, T46f A14)" if links == "gripper_wrist" else "반대팔")
    else:
        log.info(
            "constraint scope: %s (기본, T27) — %s. **여기 없는 link(팔뚝·몸통·반대팔)는 무엇에 "
            "부딪혀도 아무도 막지 않습니다**; 자기 필터 모델은 그대로 전신입니다.",
            links, ", ".join(str(n) for n in constraint_links) or "(모델에서 읽지 못함)")
    if not self_collision:
        log.warning(
            "!!! SELF-COLLISION IS OFF (--no-self-collision) !!!\n"
            "    쥔 물체와 로봇 자신의 쌍이 전부 면제됩니다 — 로봇이 자기 자신과 부딪혀도 "
            "아무도 모릅니다.\n"
            "    이 repo 에 로봇-로봇 쌍 검사는 원래 없습니다 (N1). 이 flag 가 끄는 것은 "
            "**쥔 물체 대 로봇 구** 한 블록뿐이고, 그것이 여기 있는 자기 충돌 전부입니다.\n"
            "    행은 남고 mask 만 0 이므로 다시 켜는 것은 flag 를 빼는 것뿐입니다.")
    if target_field_policy == "exclude_authorized":
        log.warning(
            "!!! TARGET IS EXCLUDED FROM THE DISTANCE FIELD FOR AUTHORIZED LINKS "
            "(--target-field-policy exclude-authorized) !!!\n"
            "    권한 있는 link (%s) 의 질의점은 **target 이 빠진 계층**에 거리를 묻습니다 — "
            "그 link 은 아직 쥐지 않은 target 을 통과할 수 있습니다.\n"
            "    권한 없는 link 은 그대로이고, table·crate 는 그 계층에도 남아 있으므로 "
            "보호가 유지됩니다. 쥔 뒤에는 이 정책이 돌지 않습니다 (그때 target 은 crate 이고 "
            "crate 는 빼면 안 됩니다).",
            ", ".join(str(n) for n in authorized_links) or "(없음 — 아무 일도 일어나지 않습니다)")
    if target_field_policy == "exclude_all":
        log.warning(
            "!!! TARGET IS EXCLUDED FROM THE DISTANCE FIELD FOR **EVERY** LINK "
            "(--target-field-policy exclude-all) !!!\n"
            "    **E1 이 되살아납니다.** 조작 대상을 필드에서 파내면 손끝뿐 아니라 몸통·전완·"
            "반대팔에게도 사라집니다 — 사과 위로 팔꿈치가 지나가도 아무도 막지 않습니다.\n"
            "    사용자가 명시한 fallback 입니다. 이름으로 빼는 쪽은 exclude-authorized "
            "입니다. table·crate 는 어느 쪽에서도 그대로 막습니다.")
    if target_field_policy == "none":
        log.warning(
            "!!! NO TARGET EXEMPTION (--target-field-policy none, T46f A14) !!!\n"
            "    쥐지 않은 target 을 **모든 link** (권한 link %s 포함) 이 일반 obstacle 로 봅니다 — target-free "
            "계층 조회도, 마진 완화도, verdict 의 허용 접촉도 없습니다. 쥔 뒤의 규칙은 그대로입니다.",
            ", ".join(str(n) for n in authorized_links) or "(없음)")
    extents = dict(link_extents or {})
    if link_scales or extents:
        # **굵기와 절단을 한 warning 에 같이 찍는다.** 둘은 다른 축이지만 같은 link 에 함께
        # 걸리는 것이 정상이고 (자르기만 하면 잘린 끝의 구가 여전히 자기 반지름만큼 부푼다),
        # 따로 찍으면 읽는 사람이 유효 반지름을 손으로 계산해야 한다. 그래서 마지막 줄에
        # **결과**(link 별 유효 반지름)를 함께 싣는다.
        bits = []
        if link_scales:
            bits.append("    PER-LINK CAPSULE RADIUS SCALE: " + ", ".join(
                f"{k}={v:g}" for k, v in sorted(link_scales.items())))
        if extents:
            bits.append("    CAPSULES CUT SHORT (link frame z, mm): " + ", ".join(
                f"{k}=[{lo * 1000:+.0f}, "
                + ("inf" if hi == float("inf") else f"{hi * 1000:+.0f}") + "]"
                for k, (lo, hi) in sorted(extents.items())))
        if radius_by_link:
            bits.append(f"    link 별 유효 반지름: {radius_by_link}")
        log.warning(
            "!!! THE CONSTRAINT SPHERE MODEL IS NOT THE DEFAULT ONE !!!\n%s\n"
            "    URDF capsule 보다 얇거나 짧은 구는 그만큼 로봇을 덮지 못합니다 — 아래 coverage "
            "report 가 그 수치와 **어느 하위 link 이 풀려났는지**를 적습니다. 자기 필터 모델은 "
            "손대지 않습니다%s.",
            "\n".join(bits),
            "" if filter_spheres is None else f" ({filter_spheres} 구 그대로)")


def sphere_options(args) -> dict:
    """`--sphere-*` flag 중 **실제로 준 것만** 담은 dict (T6f).

    안 준 flag 는 키가 아예 없다 — 기본값을 여기 적으면 `UrdfSphereChain` 의 기본값과 두 곳이
    되고, 갈라지는 날 제약 모델의 굵기가 조용히 달라진다. 빈 dict 면 호출이 예전과 글자 그대로
    같다는 것이 이 함수의 계약이고, 테스트가 그것을 지킨다.
    """
    given = {
        "sphere_spacing": args.sphere_spacing,
        "max_spheres_per_capsule": args.max_spheres_per_capsule,
        "capsule_radius_scale": args.capsule_radius_scale,
        "max_sphere_radius": args.max_sphere_radius,
        # 안 준 flag 는 빈 dict 가 되고, 빈 dict 는 여기서 떨어진다 — `None` 검사와 같은 규약.
        "capsule_radius_scale_by_link":
            parse_link_scales(getattr(args, "capsule_radius_scale_link", ())) or None,
        # 길이 손잡이도 같은 통로로 간다 — 안 준 flag 는 키가 아예 없다.
        "capsule_extent_by_link":
            parse_link_extents(getattr(args, "capsule_extent_link", ())) or None,
    }
    return {k: v for k, v in given.items() if v is not None}


def announce_gripper_cover(report: dict | None) -> None:
    """T43 R — 덮개를 켰을 때만 (WARNING): 구 수 · link 별 수 · 못 덮은 표본. 꺼져 있으면 조용하다."""
    if not report:
        return
    per = ", ".join(f"{link}+{r['n_spheres']} (r {r['radius_mm'][0]:.1f}–{r['radius_mm'][1]:.1f} mm, "
                    f"미달 표본 {r['n_uncovered']}/{r['n_targets']})" if r.get("radius_mm")
                    else f"{link}+0" for link, r in report["links"].items())
    logging.warning(
        "constraint gripper cover (T43 R): 구 %d → %d (+%d 내접 덮개, 최대 틈 %.1f mm, 손 %s) — %s. "
        "ESDF 질의 · FK 비용이 구 수에 비례한다",
        report["n_base_spheres"], report["n_base_spheres"] + report["n_cover_spheres"],
        report["n_cover_spheres"], 1e3 * float(report["options"].get("max_gap", 0.0025)),
        report["options"].get("hands", "both"), per)


def gripper_cover_options(args) -> dict | None:
    """`--gripper-cover [HANDS]` · `--gripper-cover-max-gap MM` → `build_constraint_robot_model` 의
    `gripper_cover` (T43 R). 안 줬으면 `None` — 제약 모델이 예전과 글자 그대로 같다."""
    hands = getattr(args, "gripper_cover", None)
    gap_mm = getattr(args, "gripper_cover_max_gap", None)
    if hands is None:
        if gap_mm is not None:
            raise SystemExit("--gripper-cover-max-gap 는 --gripper-cover 와 함께 줘야 합니다 — "
                             "혼자서는 아무 일도 하지 않습니다")
        return None
    out: dict = {"hands": str(hands)}
    if gap_mm is not None:
        if not (math.isfinite(float(gap_mm)) and float(gap_mm) > 0):
            raise SystemExit(f"--gripper-cover-max-gap 는 0 보다 커야 합니다 (mm): {gap_mm}")
        out["max_gap"] = float(gap_mm) * 1e-3
    return out


def announce_finger_cover(report: dict | None) -> None:
    """T43 FC — 손가락 몸통 구를 켰을 때만 (WARNING): 구 수 · 손가락마다 반지름 · 못 덮은 표본 · 넘친 양."""
    if not report:
        return
    per = ", ".join(
        f"{link} {r['n_spheres']} 구 (r {r['radius_mm'][0]:.1f}–{r['radius_mm'][1]:.1f} mm, 미달 표본 "
        f"{r['n_uncovered']}/{r['n_targets']}, 넘침 실측 {r['overflow_sampled_mm']:.2f} mm)"
        if r.get("radius_mm") else f"{link} 0 구" for link, r in report["links"].items())
    logging.warning(
        "constraint finger cover (T43 FC): 구 %d → %d — 손가락마다 따로 collision mesh 전부를 담는 "
        "몸통 구 (넘침 ≤ %.1f mm, 손 %s; 손가락 사이는 비어 있다): %s. ESDF 질의 · FK 비용이 구 수에 "
        "비례한다",
        report["n_spheres_before"], report["n_spheres_after"],
        1e3 * float(report["options"]["overflow"]), report["options"]["hands"], per)
    reduce = {k: report["options"][k] for k in ("gap", "max_spheres", "solver")
              if k in report["options"]}
    if reduce:
        src = sorted({str(r.get("source")) for r in report["links"].values() if r.get("source")})
        logging.warning(
            "constraint finger cover (T43 FR): 구 수 선택지 %s%s — 기본 (greedy · 틈 0 · 개수 제한 없음) "
            "과 다르다. 틈 > 0 이거나 개수 제한이면 손가락 mesh 일부가 구 밖이다 (위 '미달 표본')",
            {k: (round(1e3 * v, 3) if k == "gap" else v) for k, v in reduce.items()},
            f", ilp 답 출처 {src}" if src else "")


def finger_cover_options(args) -> dict | None:
    """`--finger-cover [HANDS]` · `--finger-cover-overflow MM` → `build_constraint_robot_model` 의
    `finger_cover` (T43 FC). 안 줬으면 `None` — 제약 모델이 예전과 글자 그대로 같다."""
    hands = getattr(args, "finger_cover", None)
    overflow_mm = getattr(args, "finger_cover_overflow", None)
    # T43 FR — 구 수 선택지 (기본 None = FC 그대로, 키를 넘기지 않는다)
    gap_mm = getattr(args, "finger_cover_gap", None)
    max_spheres = getattr(args, "finger_cover_max_spheres", None)
    solver = getattr(args, "finger_cover_solver", None)
    if hands is None:
        given = [f for f, v in (("--finger-cover-overflow", overflow_mm),
                                ("--finger-cover-gap", gap_mm),
                                ("--finger-cover-max-spheres", max_spheres),
                                ("--finger-cover-solver", solver)) if v is not None]
        if given:
            raise SystemExit(f"{' · '.join(given)} 는 --finger-cover 와 함께 줘야 합니다 — "
                             "혼자서는 아무 일도 하지 않습니다")
        return None
    out: dict = {"hands": str(hands)}
    if overflow_mm is not None:
        if not (math.isfinite(float(overflow_mm)) and float(overflow_mm) > 0):
            raise SystemExit(f"--finger-cover-overflow 는 0 보다 커야 합니다 (mm): {overflow_mm}")
        out["overflow"] = float(overflow_mm) * 1e-3
    if gap_mm is not None:
        if not (math.isfinite(float(gap_mm)) and float(gap_mm) >= 0):
            raise SystemExit(f"--finger-cover-gap 은 0 이상이어야 합니다 (mm): {gap_mm}")
        out["gap"] = float(gap_mm) * 1e-3
    if max_spheres is not None:
        if int(max_spheres) < 1:
            raise SystemExit(f"--finger-cover-max-spheres 는 1 이상: {max_spheres}")
        if solver == "ilp":
            raise SystemExit("--finger-cover-max-spheres 는 --finger-cover-solver greedy 에서만 씁니다 "
                             "(ilp 는 전부 덮는 최소 개수를 찾는다)")
        out["max_spheres"] = int(max_spheres)
    if solver is not None:
        out["solver"] = str(solver)
    return out


# --- T45 A10 palm cover (block start) ---------------------------------------------------------
def announce_palm_cover(report: dict | None) -> None:
    """T45 A10 — 손바닥 몸통 구를 켰을 때만 (WARNING): 구 수 · 손바닥마다 반지름 · 못 덮은 표본 · 넘친 양."""
    if not report:
        return
    per = ", ".join(
        f"{link} {r['n_spheres']} 구 (r {r['radius_mm'][0]:.1f}–{r['radius_mm'][1]:.1f} mm, 미달 표본 "
        f"{r['n_uncovered']}/{r['n_targets']}, 넘침 실측 {r['overflow_sampled_mm']:.2f} mm)"
        if r.get("radius_mm") else f"{link} 0 구" for link, r in report["links"].items())
    logging.warning(
        "constraint palm cover (T45 A10): 구 %d → %d — 손바닥 collision mesh 전부를 담는 몸통 구 "
        "(손가락 몸통 구와 같은 계산, 넘침 ≤ %.1f mm, 손 %s): %s. ESDF 질의 · FK 비용이 구 수에 비례한다",
        report["n_spheres_before"], report["n_spheres_after"],
        1e3 * float(report["options"]["overflow"]), report["options"]["hands"], per)


def palm_cover_options(args) -> dict | None:
    """`--palm-cover {off,on}` · `--palm-cover-overflow MM` → `build_constraint_robot_model` 의
    `palm_cover` (T45 A10). `off` (기본) 이면 `None` — 제약 모델이 예전과 글자 그대로 같다.
    `on` = 두 손바닥. overflow 를 안 주면 키가 없다 (= `gripper_cover.PALM_COVER_OVERFLOW` 5 mm)."""
    mode = getattr(args, "palm_cover", None) or "off"
    overflow_mm = getattr(args, "palm_cover_overflow", None)
    if mode == "off":
        if overflow_mm is not None:
            raise SystemExit("--palm-cover-overflow 는 --palm-cover on 과 함께 줘야 합니다 — "
                             "혼자서는 아무 일도 하지 않습니다")
        return None
    if mode != "on":
        raise SystemExit(f"--palm-cover 는 off · on 중 하나: {mode!r}")
    out: dict = {"hands": "both"}
    if overflow_mm is not None:
        if not (math.isfinite(float(overflow_mm)) and float(overflow_mm) > 0):
            raise SystemExit(f"--palm-cover-overflow 는 0 보다 커야 합니다 (mm): {overflow_mm}")
        out["overflow"] = float(overflow_mm) * 1e-3
    return out
# --- T45 A10 palm cover (block end) -----------------------------------------------------------


# --- AG3S-PRE-CORE-TO SC palm shell (block start) ----------------------------------------------
#: `--palm-shell` 값 → `build_constraint_robot_model(palm_shell={"hands": ...})`. `on` = 두 손바닥.
PALM_SHELL_MODES = {"on": "both", "left": "left", "right": "right"}


def announce_palm_shell(report: dict | None) -> None:
    """SC — 손바닥 바깥 껍질 구를 켰을 때만 (WARNING): 구 수 · 손바닥마다 반지름 · 못 덮은 표본 · 넘친 양 · 파지 공간 침범."""
    if not report:
        return
    per = ", ".join(
        f"{link} +{r['n_spheres']} 구 (r {r['radius_mm'][0]:.1f}–{r['radius_mm'][1]:.1f} mm, 미달 표본 "
        f"{r['n_uncovered']}/{r['n_targets']}, 넘침 실측 {r['overflow_sampled_mm']:.2f} mm, 파지 공간 침범 "
        f"{max(r.get('keep_out_max_entry_mm', 0.0), 0.0):.3f} mm)"
        if r.get("radius_mm") else f"{link} 0 구" for link, r in report["links"].items())
    logging.warning(
        "constraint palm shell (AG3S-PRE-CORE-TO SC): 구 %d → %d — 손바닥 바깥 면 (손가락 사이 바닥면 제외) 을 담는 껍질 "
        "구를 맨 뒤에 붙임 (넘침 ≤ %.1f mm, 손가락 사이 바닥면 아래로는 나오지 않음, 손 %s): %s. ESDF 질의 · FK 비용이 구 수에 "
        "비례한다", report["n_spheres_before"], report["n_spheres_after"],
        1e3 * float(report["options"]["overflow"]), report["options"]["hands"], per)


def palm_shell_options(args) -> dict | None:
    """`--palm-shell {off,on,left,right}` · `--palm-shell-overflow MM` → `build_constraint_robot_model` 의 `palm_shell`
    (SC). `off` (기본) 이면 `None` — 제약 모델이 예전과 글자 그대로 같다. overflow 를 안 주면 키가 없다
    (= `gripper_cover.PALM_SHELL_OVERFLOW` 5 mm)."""
    mode = getattr(args, "palm_shell", None) or "off"
    overflow_mm = getattr(args, "palm_shell_overflow", None)
    if mode == "off":
        if overflow_mm is not None:
            raise SystemExit("--palm-shell-overflow 는 --palm-shell on/left/right 와 함께 줘야 합니다 — "
                             "혼자서는 아무 일도 하지 않습니다")
        return None
    if mode not in PALM_SHELL_MODES:
        raise SystemExit(f"--palm-shell 은 off · {' · '.join(PALM_SHELL_MODES)} 중 하나: {mode!r}")
    out: dict = {"hands": PALM_SHELL_MODES[mode]}
    if overflow_mm is not None:
        if not (math.isfinite(float(overflow_mm)) and float(overflow_mm) > 0):
            raise SystemExit(f"--palm-shell-overflow 는 0 보다 커야 합니다 (mm): {overflow_mm}")
        out["overflow"] = float(overflow_mm) * 1e-3
    return out


def palm_shell_margin_overrides(args) -> dict:
    """AG3S-PRE-CORE-TO SCM — `--palm-shell-margin MM` → `collision.palm_shell_margin` (m). Not given (default) →
    `{}`: the shell rows get the normal `--obstacle-margin` and the config is the one before this flag existed.
    Refused without `--palm-shell on/left/right` (no shell row to apply it to) and without `--obstacle-margin > 0`
    (the obstacle class table it replaces a value in runs only then)."""
    mm = getattr(args, "palm_shell_margin", None)
    if mm is None:
        return {}
    if palm_shell_options(args) is None:
        raise SystemExit("--palm-shell-margin 은 --palm-shell on/left/right 와 함께 줘야 합니다 — 껍질 구가 없으면 "
                         "이 여유를 받을 행이 없습니다")
    value = float(mm)
    if not (math.isfinite(value) and value >= 0.0):
        raise SystemExit(f"--palm-shell-margin 은 0 이상이어야 합니다 (mm): {mm}")
    if not float(getattr(args, "obstacle_margin", 0.0) or 0.0) > 0.0:
        raise SystemExit("--palm-shell-margin 은 --obstacle-margin M (> 0) 과 함께 줘야 합니다 — 껍질 행의 그 여유를 "
                         "바꾸는 flag 입니다")
    return {"palm_shell_margin": value / 1000.0}


def announce_palm_shell_margin(collision_cfg) -> None:
    """AG3S-PRE-CORE-TO SCM — the server start line for `collision.palm_shell_margin`. Nothing when it is `None`."""
    m = getattr(collision_cfg, "palm_shell_margin", None)
    if m is None:
        return
    logging.getLogger(__name__).warning(
        "TO palm_shell_margin: %.1f mm — 손바닥 껍질 구 행 (role palm_shell) 의 장애물 행만 max(esdf_margin, 이 값); 다른 "
        "장애물 행은 obstacle_margin %.1f mm 그대로. cuRobo 초기값 (gpu_seeds) 은 껍질 행에도 obstacle_margin (SCM)",
        float(m) * 1000, float(collision_cfg.obstacle_margin) * 1000)
# --- AG3S-PRE-CORE-TO SC palm shell (block end) ------------------------------------------------


# --- T96b — begin: the palm-cover rows' own obstacle margin (D27, default off) ---------------------------------
def palm_cover_margin_overrides(args) -> dict:
    """T96b (D27) — `--palm-cover-margin MM` → `collision.palm_cover_margin` (m), the `--palm-shell-margin` rule on
    the palm-cover (`palm_body`) rows. Not given (default) → `{}` (the config before this flag existed). Refused
    without `--palm-cover on` (no palm-cover row) and without `--obstacle-margin > 0`."""
    mm = getattr(args, "palm_cover_margin", None)
    if mm is None:
        return {}
    if palm_cover_options(args) is None:
        raise SystemExit("--palm-cover-margin 은 --palm-cover on 과 함께 줘야 합니다 — 손바닥 덮개 구가 없으면 "
                         "이 여유를 받을 행이 없습니다")
    value = float(mm)
    if not (math.isfinite(value) and value >= 0.0):
        raise SystemExit(f"--palm-cover-margin 은 0 이상이어야 합니다 (mm): {mm}")
    if not float(getattr(args, "obstacle_margin", 0.0) or 0.0) > 0.0:
        raise SystemExit("--palm-cover-margin 은 --obstacle-margin M (> 0) 과 함께 줘야 합니다 — 덮개 행의 그 여유를 "
                         "바꾸는 flag 입니다")
    return {"palm_cover_margin": value / 1000.0}


def announce_palm_cover_margin(collision_cfg) -> None:
    """T96b (D27) — the server start line for `collision.palm_cover_margin`. Nothing when it is `None`."""
    m = getattr(collision_cfg, "palm_cover_margin", None)
    if m is None:
        return
    logging.getLogger(__name__).warning(
        "TO palm_cover_margin: %.1f mm — 손바닥 덮개 구 행 (role palm_body) 의 장애물 행만 max(esdf_margin, 이 값); 다른 "
        "장애물 행은 obstacle_margin %.1f mm 그대로. cuRobo 초기값 (gpu_seeds) 은 덮개 행에도 obstacle_margin (T96b)",
        float(m) * 1000, float(collision_cfg.obstacle_margin) * 1000)
# --- T96b — end


# --- T46f A14 wrist cover (block start) -------------------------------------------------------
#: `--links` 값 중 손목 보정 형상 (`wrist_cover`) 을 쓰는 것.
WRIST_COVER_LINK_GROUPS: tuple[str, ...] = ("gripper_wrist",)


def wrist_cover_options(args) -> dict | None:
    """`--links gripper_wrist` (+ `--wrist-cover-overflow MM`) → `build_constraint_robot_model` 의 `wrist_cover`
    (T46f A14). 다른 `--links` 면 `None` — 제약 모델이 예전과 글자 그대로 같다. overflow 를 안 주면 키가 없다
    (= `gripper_cover.WRIST_COVER_OVERFLOW` 5 mm)."""
    links = getattr(args, "links", None) or DEFAULT_LINKS
    overflow_mm = getattr(args, "wrist_cover_overflow", None)
    if links not in WRIST_COVER_LINK_GROUPS:
        if overflow_mm is not None:
            raise SystemExit("--wrist-cover-overflow 는 --links gripper_wrist 와 함께 줘야 합니다 — "
                             "혼자서는 아무 일도 하지 않습니다")
        return None
    out: dict = {"hands": "both"}
    if overflow_mm is not None:
        if not (math.isfinite(float(overflow_mm)) and float(overflow_mm) > 0):
            raise SystemExit(f"--wrist-cover-overflow 는 0 보다 커야 합니다 (mm): {overflow_mm}")
        out["overflow"] = float(overflow_mm) * 1e-3
    return out


def announce_wrist_cover(report: dict | None) -> None:
    """T46f A14 — 손목 보정 형상을 켰을 때만 (WARNING): 구 수 · link 마다 반지름 · 못 덮은 표본 · 넘친 양."""
    if not report:
        return
    per = ", ".join(
        f"{link} {r['n_spheres']} 구 (r {r['radius_mm'][0]:.1f}–{r['radius_mm'][1]:.1f} mm, 미달 표본 "
        f"{r['n_uncovered']}/{r['n_targets']} 최대 {r['max_gap_mm']:.2f} mm, 넘침 실측 "
        f"{r['overflow_sampled_mm']:.2f} mm)"
        if r.get("radius_mm") else f"{link} 0 구" for link, r in report["links"].items())
    inset = report["options"].get("inset") or {}
    logging.warning(
        "constraint wrist cover (T46f A14): 구 %d → %d — arm_5 (URDF capsule r 75 mm 대신) · arm_6 · FT sensor "
        "의 MJCF collision mesh 몸통 구 (넘침 ≤ %.1f mm, 권한 손 껍질 keep-out %s, 손 %s, inset %s): %s. 모두 "
        "비권한 link 이다 (target 예외 없음). ESDF 질의 · FK 비용이 구 수에 비례한다",
        report["n_spheres_before"], report["n_spheres_after"],
        1e3 * float(report["options"]["overflow"]),
        "on" if report["options"].get("keep_out_hand", True) else "OFF",
        report["options"]["hands"],
        ", ".join(f"{k} {1e3 * float(v):.1f} mm" for k, v in inset.items()) or "없음", per)
# --- T46f A14 wrist cover (block end) ---------------------------------------------------------


def parse_self_filter_inflation(pairs: Sequence[str]) -> dict[str, float]:
    """`["gripper=0.01"]` → `{"gripper": 0.01}` (T19). 빈 입력이면 빈 dict (예전과 같은 필터).

    키는 **link 이름이거나 집합 이름** (`arms` · `gripper`) 이고 **펼치지 않고 그대로** config 로
    넘긴다 — 집합을 펼치고 우선순위(`arms` < `gripper` < link)를 매기고 모르는 이름을 거절하는
    것은 `robot_filter.resolve_self_filter_inflation` 한 곳이다. 여기서 한 번 더 펼치면 두 곳이
    되고, 갈라지는 날 로그가 말하는 필터와 실제 필터가 달라진다.

    `all` 은 받지 않는다: 전신 값은 `pointcloud.self_filter_inflation` 그 자체다
    (`--capsule-radius-scale-link` 와 같은 규약). **단위는 미터다.** 형식이 아니거나 음수면 여기서
    죽는다 — 조용히 버리면 손가락 여유를 줄였다고 믿은 채 50 mm 로 뜬다.
    """
    out: dict[str, float] = {}
    for item in pairs or ():
        text = str(item)
        if "=" not in text:
            raise ValueError(
                f"--self-filter-inflation-link 는 LINK_OR_GROUP=미터 형식입니다: {text!r} "
                f"(예: gripper=0.01, link_left_arm_6=0.03)")
        name, _, value = text.partition("=")
        name = name.strip()
        if not name:
            raise ValueError(f"--self-filter-inflation-link {text!r}: link 이름이 비었습니다")
        if name == "all":
            raise ValueError(
                "--self-filter-inflation-link all=... 은 받지 않습니다. 전신 값은 "
                "pointcloud.self_filter_inflation 그 자체입니다")
        try:
            margin = float(value)
        except ValueError:
            raise ValueError(
                f"--self-filter-inflation-link {text!r} 의 값이 숫자가 아닙니다 (미터)") from None
        if not margin >= 0.0:
            raise ValueError(
                f"--self-filter-inflation-link {text!r}: inflation 은 0 이상이어야 합니다 (미터)")
        out[name] = margin
    return out


def self_filter_options(args) -> dict:
    """self-filter flag 중 **실제로 준 것만** 담은 `pointcloud` 조각 (T19).

    `sphere_options` 와 같은 계약이다 — 안 준 flag 는 키가 아예 없고, 빈 dict 면
    `AG3SConfig.from_dict` 호출이 예전과 글자 그대로 같다. 기본값(0.05 · 빈 표 · guard 0)을 여기
    다시 적으면 `PointCloudConfig` 와 두 곳이 된다.
    """
    given = {
        "self_filter_inflation_by_link":
            parse_self_filter_inflation(getattr(args, "self_filter_inflation_link", ())) or None,
        "self_filter_target_guard_radius": getattr(args, "self_filter_target_guard", None),
    }
    out = {k: v for k, v in given.items() if v is not None}
    guard = out.get("self_filter_target_guard_radius")
    if guard is not None and not float(guard) >= 0.0:
        raise ValueError(
            f"--self-filter-target-guard 는 0 이상이어야 합니다 (미터, 0 = 끔): {guard!r}")
    return out


def announce_self_filter(settings: dict, *, cli: dict | None = None) -> None:
    """**자기 필터가 실제로 쓰는 값을 시작 로그에 찍는다** (T19, 지침 §3.2).

    `settings` 는 `AG3S.self_filter_settings()` — 집합을 펼치고 우선순위를 매긴 **뒤의** link 별
    표다. 지침 §3.2 가 짚은 것은 `rby1_three_camera.yaml` 의 0.02 가 이 서버에 **닿지 않는다**는
    사실이 어디에도 안 보였다는 것이므로, 그 문장을 여기서 말한다.

    기본(재정의 없음 · guard 끔)이면 info 한 줄, 아니면 warning 여러 줄이다 — `--sphere-*` 와 같은
    수위다. MuJoCo 없이 테스트할 수 있게 `build_ag3s` 밖에 둔다.
    """
    log = logging.getLogger(__name__)
    cli = dict(cli or {})
    table = dict(settings.get("inflation_effective") or {})
    base = float(settings.get("inflation_default", 0.0))
    guard = float(settings.get("target_guard_radius", 0.0))
    by_value: dict[float, list[str]] = {}
    for link, value in table.items():
        by_value.setdefault(float(value), []).append(str(link))
    rows = "\n".join(
        f"      {value * 1000:6.1f} mm : {len(links):2d} link — {', '.join(links)}"
        for value, links in sorted(by_value.items()))
    source = ("CLI " + ", ".join(f"{k}={v}" for k, v in sorted(cli.items()))
              if cli else "코드 기본값 (PointCloudConfig)")
    head = (f"self-filter: {settings.get('n_spheres')} 구 · 기본 inflation "
            f"{base * 1000:.1f} mm · target guard "
            + (f"{guard * 1000:.1f} mm (확정 target centroid 근방은 inflation 0 — 로봇 구 "
               "내부는 여전히 지운다)" if guard > 0.0 else "끔")
            + f" · 출처: {source}. configs/*.yaml 의 pointcloud 값은 이 서버에 닿지 않는다 "
              "(build_ag3s 가 config 를 직접 만든다)")
    if not settings.get("inflation_by_link") and guard <= 0.0:
        log.info("%s", head)
        return
    log.warning("!!! SELF-FILTER IS NOT THE SINGLE-VALUE DEFAULT !!!\n    %s\n"
                "    실제 유효 inflation (link 별, 집합 펼친 뒤):\n%s", head, rows)


def resolve_plan_horizon(value: str):
    """`--plan-horizon` 문자열 → `HorizonConfig.plan_horizon` 값.

    `execution`(기본) = 실행되는 창만 계획한다 · `full` = 청크 전체 · 숫자 = 그 스텝 수.
    `full`/숫자가 T6f 이전 동작으로 되돌리는 길이다 (그때의 기본값은 32 였다).
    """
    from AG3S.trajopt.config import PLAN_EXECUTION_WINDOW

    text = str(value).strip().lower()
    if text in (PLAN_EXECUTION_WINDOW, "exec", "window"):
        return PLAN_EXECUTION_WINDOW
    if text in ("full", "chunk", "all", "none"):
        return None
    try:
        return int(text)
    except ValueError:
        raise ValueError(
            f"--plan-horizon 은 {PLAN_EXECUTION_WINDOW!r} · 'full' · 정수 중 하나여야 합니다: "
            f"{value!r}") from None


def subtask_config_section(subtask_gate: bool | None,
                           subtask_probe_path: str | None) -> dict:
    """`build_ag3s` 가 config 에 얹는 subtask 조각 (SUBTASK-c · SUBTASK-g).

    `subtask_gate` 가 bool 이면 **켜든 끄든** `clustering.subtask_gate` 로 싣고 (기본이 바뀐 뒤에도
    서버 동작이 config 기본값에 기대지 않게), None 이면 싣지 않는다 (= config 기본). probe 경로는
    줄 때만 싣는다. 둘 다 없으면 `{}` — config 는 글자 그대로다.
    """
    clustering = {
        **({"subtask_gate": bool(subtask_gate)} if subtask_gate is not None else {}),
        **({"subtask_probe_path": str(subtask_probe_path)} if subtask_probe_path else {})}
    return {"clustering": clustering} if clustering else {}


def assert_ag3s_config(config, *, collision_backend: str, esdf_backend: str,
                       clustering: dict | None = None) -> None:
    """Fail loudly (`RuntimeError`) if the AG3S config is not what the server asked for: the
    top-level `collision_backend`, `esdf.backend`, and every `clustering` key a flag set. A server
    that silently runs another backend holds every chunk ("no scene") or, worse, checks nothing."""
    problems = []
    if config.collision_backend != collision_backend:
        problems.append(f"collision_backend={config.collision_backend!r}, asked {collision_backend!r}")
    if config.esdf.backend != esdf_backend:
        problems.append(f"esdf.backend={config.esdf.backend!r}, asked {esdf_backend!r}")
    for key, value in (clustering or {}).items():
        if getattr(config.clustering, key) != value:
            problems.append(f"clustering.{key}={getattr(config.clustering, key)!r}, asked {value!r}")
    if problems:
        raise RuntimeError("AG3S config is not what the server asked for: " + "; ".join(problems))


# T81 — begin
#: `--target-vacancy-*` threshold flag → (`clustering` key, scale to the config unit).
_T81_THRESHOLDS = {"target_vacancy_delta_mm": ("target_vacancy_delta", 1e-3),
                   "target_vacancy_p_empty": ("target_vacancy_p_empty", None),
                   "target_vacancy_p_present": ("target_vacancy_p_present", None),
                   "target_vacancy_min_points": ("target_vacancy_min_points", None),
                   "target_vacancy_samples": ("target_vacancy_samples", None)}


def target_vacancy_section(args) -> dict:
    """T81 — `clustering.target_vacancy_*` for `--target-vacancy-release` and its threshold flags (none = `{}`)."""
    if not getattr(args, "target_vacancy_release", False):
        return {}
    out = {"target_vacancy_release": True}
    for flag, (key, scale) in _T81_THRESHOLDS.items():
        val = getattr(args, flag, None)
        if val is not None:
            out[key] = float(val) * scale if scale is not None else val
    return out
# T81 — end


# SL8b — begin
def identity_rules_section(args) -> dict:
    """SL8b — `clustering` keys of the window-vote switch and the attention release, for the given flags only
    (none = `{}`, config as is = both off). Merged into `t43t_identity_section`, so `assert_ag3s_config`
    checks that they survived `with_overrides`."""
    out: dict = {}
    if getattr(args, "identity_switch_window", None) is not None:
        out["target_switch_window"] = int(args.identity_switch_window)
        if getattr(args, "identity_switch_votes", None) is not None:
            out["target_switch_votes"] = int(args.identity_switch_votes)
    if getattr(args, "identity_attention_release", None) is not None:
        out["identity_attention_release"] = int(args.identity_attention_release)
        if getattr(args, "identity_attention_off_frac", None) is not None:
            out["identity_attention_off_frac"] = float(args.identity_attention_off_frac)
        if getattr(args, "identity_attention_radius_mm", None) is not None:
            out["identity_attention_radius"] = float(args.identity_attention_radius_mm) / 1000.0
    return out


def reject_identity_rules_flags(ap, args) -> None:
    """SL8b — a threshold without its rule, and out-of-range values, are refused at start."""
    if getattr(args, "identity_switch_window", None) is None and getattr(args, "identity_switch_votes", None) is not None:
        ap.error("--identity-switch-votes 는 --identity-switch-window 의 문턱입니다 — 함께 주십시오")
    if getattr(args, "identity_attention_release", None) is None and any(
            getattr(args, f, None) is not None for f in ("identity_attention_off_frac", "identity_attention_radius_mm")):
        ap.error("--identity-attention-off-frac · --identity-attention-radius-mm 는 --identity-attention-release 의 "
                 "문턱입니다 — 함께 주십시오")
    try:
        from AG3S.ag3s.config import ClusteringConfig

        ClusteringConfig(**identity_rules_section(args)).validate()   # the config's own range checks
    except Exception as exc:  # AG3SConfigError
        ap.error(f"identity rule flags: {exc}")
# SL8b — end


# ABL-M6 — begin
#: ``--external-target-mask`` choices (the segmenter the sidecar runs; ``adapters.panda.external_mask.PROVIDER_NAME``)
EXTERNAL_TARGET_MASKS: tuple[str, ...] = ("grounded-sam2",)


def reject_external_mask_flags(ap, args) -> None:
    """ABL-M6 — `--external-target-mask` replaces only the client GT code image of the oracle-visible extent; combinations
    that would read the segmenter mask as ground truth, or not read it at all, are refused at start."""
    on = getattr(args, "external_target_mask", None) is not None
    if getattr(args, "external_target_mask_mode", None) is not None and not on:
        ap.error("--external-target-mask-mode 는 --external-target-mask 의 분할기 mode 입니다 — 함께 주십시오")
    if not on:
        return
    if getattr(args, "target_extent", None) != "oracle-visible":
        ap.error("--external-target-mask 는 --target-extent oracle-visible 의 code 영상을 만듭니다 — 함께 주십시오 "
                 f"(받은 값 {getattr(args, 'target_extent', None)})")
    if getattr(args, "grounding_source", "attention") != "attention":
        ap.error("--external-target-mask 와 --grounding-source oracle 은 함께 쓸 수 없습니다: GT grounding 은 code 영상을 "
                 "정답 target 으로 읽습니다 (분할기 mask 가 identity 까지 바꿈 — 한 요소 교체가 아님)")
    if getattr(args, "oracle_target_volume", False):
        ap.error("--external-target-mask 와 --oracle-target-volume 은 함께 쓸 수 없습니다: SL13 은 정답 target 부피 진단입니다")
# ABL-M6 — end


# TAB3 — begin
def reject_tab3_flags(ap, args) -> None:
    """TAB3 (paper Tab. 3 rows 1 / 4 / 7) — combinations that would not run the asked ablation are refused at start."""
    no_ag3s = bool(args.no_safe or getattr(args, "no_perception", False))
    if getattr(args, "seed_source", "attention") == "hand-nearest":
        if no_ag3s:
            ap.error("--seed-source hand-nearest 는 AG3S grounding 의 flag 입니다 (--no-safe · --no-perception 은 그것을 안 만듭니다)")
        if getattr(args, "grounding_source", "attention") != "attention":
            ap.error("--seed-source hand-nearest 는 attention seed 를 바꿉니다 — --grounding-source oracle 은 GT 가 대상을 "
                     "말하므로 둘 중 하나만")
        if str(getattr(args, "target_extent", None) or "").startswith("attention-surface"):
            ap.error("--seed-source hand-nearest 와 --target-extent attention-surface* 는 함께 쓸 수 없습니다: surface "
                     "extent 는 attention seed map 을 따로 읽어 대상 표면을 고릅니다 (seed 출처가 반만 바뀜)")
        for flag, on in (("--attention-peak-seed", getattr(args, "attention_peak_seed", None) is not None),
                         ("--identity-attention-release", getattr(args, "identity_attention_release", None) is not None)):
            if on:
                ap.error(f"--seed-source hand-nearest 와 {flag} 는 함께 쓸 수 없습니다: {flag} 는 attention 으로 대상을 "
                         "고르거나 놓습니다 (seed 출처가 반만 바뀜)")
    if getattr(args, "identity_memory", "on") == "off":
        if no_ag3s:
            ap.error("--identity-memory off 는 AG3S TargetConfirm 의 flag 입니다 (--no-safe · --no-perception 은 그것을 안 만듭니다)")
        for flag, on in (("--identity-switch-window", getattr(args, "identity_switch_window", None) is not None),
                         ("--identity-attention-release", getattr(args, "identity_attention_release", None) is not None),
                         ("--target-vacancy-release", getattr(args, "target_vacancy_release", False)),
                         ("--refused-identity-release", getattr(args, "refused_identity_release", None) is not None)):
            if on:
                ap.error(f"--identity-memory off 와 {flag} 는 함께 쓸 수 없습니다: {flag} 는 call 사이에 남은 identity 를 "
                         "바꾸거나 놓는 규칙이라 기억이 없으면 읽히지 않습니다 — 그대로 띄우면 효과가 있었다고 믿게 됩니다")
    if getattr(args, "no_attached_query", False) and no_ag3s:
        ap.error("--no-attached-query 는 AG3S attach 의 질의 구를 끕니다 (--no-safe · --no-perception 에는 attach 가 없습니다)")


def tab3_inert(args) -> list[dict]:
    """TAB3 — base-argv flags the asked ablation makes inert (recorded with the server's inert list; none = `[]`)."""
    out = []
    if getattr(args, "identity_memory", "on") == "off" and getattr(args, "latched_identity_hold", False):
        out.append({"flag": "--latched-identity-hold",
                    "why": "--identity-memory off: no identity is kept between unfrozen calls, so no latched hold"})
    return out
# TAB3 — end


def t43t_identity_section(args) -> dict:
    """T43 T fix 3 — `clustering` keys for the given flags only (none given = `{}`, config as is)."""
    out = {}
    if getattr(args, "closing_keep_geometry", False):
        out["closing_keep_geometry"] = True
    if getattr(args, "kept_geometry_follow", False):
        out["kept_geometry_follow"] = True   # IFG-FOLLOW
    if getattr(args, "latched_identity_hold", False):
        out["latched_identity_hold"] = True
    out.update(target_vacancy_section(args))   # T81 (off: {})
    out.update(identity_rules_section(args))   # SL8b (off: {})
    if getattr(args, "graspable_hand_sized_mm", None) is not None:
        out["graspable_hand_sized"] = float(args.graspable_hand_sized_mm) / 1000.0   # SL-SOTA18 (off: no key)
    if getattr(args, "graspable_hand_sized_attention_top", False):
        out["graspable_hand_sized_attention_top"] = True   # SL-SOTA18b (off: no key)
    if getattr(args, "attention_split_wide", False):
        out["attention_split_wide"] = True   # SL-SOTA19 (off: no key)
    if getattr(args, "grounding_source", "attention") not in (None, "attention"):
        out["grounding_source"] = str(args.grounding_source)   # SL-GTTO (default attention: no key)
    if getattr(args, "seed_source", "attention") not in (None, "attention"):   # TAB3 row 1 (default: no key)
        out["seed_source"] = str(args.seed_source).replace("-", "_")
    if getattr(args, "identity_memory", "on") == "off":   # TAB3 row 4 (default on: no key)
        out["identity_memory"] = False
    for name in ("oracle_admissible", "oracle_held_target", "oracle_destination", "oracle_robot_mask",
                 "oracle_obstacle_objects", "scene_obstacle_objects"):   # SL-GTTO2 / 10 / 15 / 19 / 20 (off: no key)
        if getattr(args, name, False):
            out[name] = True
    for name in ("close_seed_grounding", "destination_after_held", "scene_obstacle_held_exclude",
                 "destination_held_leader", "scene_obstacle_held_motion",
                 "scene_obstacle_target_cut"):   # SL-PE1-3, 5, 8, 11 (off: no key)
        if getattr(args, name, False):
            out[name] = True
    for name in ("scene_obstacle_history_refilter", "destination_leader_outside_hand"):   # SL-AUD6 / 7 (off: no key)
        if getattr(args, name, False):
            out[name] = True
    if getattr(args, "close_seed_attention_ratio", None) is not None:   # SL-PE7 (off: no key)
        out["close_seed_attention_ratio"] = float(args.close_seed_attention_ratio)
    if getattr(args, "attention_peak_seed", None) is not None:   # SL-PE9 (off: no key)
        out["attention_peak_seed"] = float(args.attention_peak_seed)
    if getattr(args, "scene_obstacle_held_reach_mm", None) is not None:   # SL-SOTA5 (off: no key)
        out["scene_obstacle_held_motion_reach"] = float(args.scene_obstacle_held_reach_mm) / 1000.0
    if getattr(args, "oracle_obstacle_support", None) is not None:   # SL-GTTO21 (off: no key)
        out["oracle_obstacle_support"] = str(args.oracle_obstacle_support)
    if getattr(args, "refused_identity_release", None) is not None:
        out["refused_identity_release_frames"] = int(args.refused_identity_release)
    if getattr(args, "supported_max_bottom_mm", None) is not None:
        out["supported_max_bottom"] = float(args.supported_max_bottom_mm) / 1000.0
    if getattr(args, "held_slip_detach", False):
        # T43 Z3 — read by `SafePolicy` (grasp latch `slip_detach`); carried in the AG3S config so
        # `assert_ag3s_config` checks it survived `with_overrides` like the other T43 T keys.
        out["held_slip_detach"] = True
    # T46g — begin
    if getattr(args, "latch_reach_hand_relative", False):
        # SL5b — read by `SafePolicy` (grasp latch `reach_hand_relative`); carried in the AG3S config
        # so `assert_ag3s_config` checks it survived `with_overrides` like `held_slip_detach`.
        out["latch_reach_hand_relative"] = True
    if getattr(args, "latch_reach_kept_unseen", False):
        # IFG-HSR — read by `AG3S` (seen-state pin) and `SafePolicy` (hand-relative reach).
        out["latch_reach_kept_unseen"] = True
    if getattr(args, "latch_carry_from_closing", False):
        # IFG-HSR2 — read by `SafePolicy` (carry start of the hand-relative reach and the attach snapshot).
        out["latch_carry_from_closing"] = True
    # T46g — end
    if getattr(args, "held_cover_cap_mm", None) is not None:
        # T43 Z6 — read by `AG3S.attach` (held query sphere cap).
        out["held_cover_cap"] = float(args.held_cover_cap_mm) / 1000.0
    if getattr(args, "hold_follow_to", None) is not None:
        # T43 Z6 — read by `SafePolicy` (`hold_follow_to_limit`); carried in the AG3S config so
        # `assert_ag3s_config` checks it survived `with_overrides`.
        out["hold_follow_to"] = int(args.hold_follow_to)
    return out


# T44 I1 (A1) — begin
def target_exclusion_section(args) -> dict:
    """T44 I1 — `esdf` keys for the given flags only (`--target-exclusion ball` and no `--owned-*` =
    `{}`, the config as is — the default `ball` server builds the same `AG3SConfig` as before)."""
    out: dict = {}
    if getattr(args, "target_exclusion", "ball") not in (None, "ball"):
        out["target_exclusion"] = str(args.target_exclusion).replace("-", "_")
    for flag, key in (("owned_tie_voxels", "owned_tie_voxels"),
                      ("owned_max_dist_voxels", "owned_max_dist_voxels"),
                      ("owned_unowned", "owned_unowned"),
                      # T46 F1 · F2 (given flags only: absent = config default, bit-identical)
                      ("nontarget_evidence", "nontarget_evidence"),
                      ("nontarget_shell_voxels", "nontarget_shell_voxels"),
                      ("owned_ambiguous", "owned_ambiguous"),
                      # T46e A13 (given flags only: absent = config default `estimated`, bit-identical)
                      ("oracle_max_dist_voxels", "oracle_max_dist_voxels"),
                      ("oracle_extent_identity", "oracle_extent_identity")):
        v = getattr(args, flag, None)
        if v is not None:
            out[key] = v
    if getattr(args, "oracle_target_volume", False):   # SL13 (given flag only: absent = config default off, bit-identical)
        out["oracle_target_volume"] = True
    if getattr(args, "target_extent", None) not in (None, "estimated"):
        out["target_extent"] = str(args.target_extent).replace("-", "_")
    if getattr(args, "robot_mask", None) not in (None, "spheres"):   # IFG-CL1 (given flag only)
        out["robot_mask"] = str(args.robot_mask)
    # T78 갈래 A (given flags only: absent = config default off, bit-identical)
    for flag, key in (("surface_split", "surface_split"), ("surface_keep_last", "surface_keep_last"),
                      ("surface_grasp_hold", "surface_grasp_hold"), ("surface_no_ball", "surface_no_ball")):
        if getattr(args, flag, False):
            out[key] = True
    if getattr(args, "surface_target_check", None) not in (None, "off"):
        out["surface_target_check"] = str(args.surface_target_check)
    if getattr(args, "surface_reattach_hull", None) is not None:   # T78b (given flag only)
        out["surface_reattach_hull_mm"] = float(args.surface_reattach_hull)
    if getattr(args, "surface_hull_fill", False):   # T78b (given flag only)
        out["surface_hull_fill"] = True
    if getattr(args, "surface_seed_ats_gate", False):   # SL7f (given flag only)
        out["surface_seed_ats_gate"] = True
    # --- T78d — begin (given flags only)
    out.update(_t78d_esdf_keys(args))
    # --- T78d — end
    # --- T97 — begin (given flags only)
    out.update(_t97_esdf_keys(args))
    # --- T97 — end
    # --- T78e — begin (given flag only)
    if getattr(args, "surface_memory_target_sticky", False):
        out["surface_memory_target_sticky"] = True
    # --- T78e — end
    # --- T78f — begin (given flag only)
    if getattr(args, "surface_contact_allowance_mm", None) is not None:
        out["surface_contact_allowance_mm"] = float(args.surface_contact_allowance_mm)
    # --- T78f — end
    # --- T96 — begin (given flags only)
    out.update(_t96_esdf_keys(args))
    # --- T96 — end
    out.update(_t96c_esdf_keys(args))   # T96c (given flag only)
    out.update(_t96d_esdf_keys(args))   # T96d (given flag only)
    out.update(_t96e_esdf_keys(args))   # T96e (given flag only)
    if getattr(args, "hybrid_identity", None) is not None:   # IFG-CL2 (given flag only)
        out["surface_hybrid_identity"] = str(args.hybrid_identity)
    if getattr(args, "hybrid_other_exclude_voxels", None) is not None:   # IFG-CL2b (given flag only)
        out["surface_hybrid_other_exclude_voxels"] = float(args.hybrid_other_exclude_voxels)
    # AG3S-PRE-CORE-TO-STEMCAP (given flags only: absent / `off` = config default, bit-identical)
    if getattr(args, "target_stem_cap", None) not in (None, "off"):
        out["target_stem_cap"] = str(args.target_stem_cap)
    for flag, key, scale in (("stem_cap_radius_mm", "stem_cap_radius", 1e-3), ("stem_cap_top_mm", "stem_cap_top", 1e-3),
                             ("stem_cap_bottom_fit_frac", "stem_cap_bottom_fit_frac", 1.0)):
        v = getattr(args, flag, None)
        if v is not None:
            out[key] = float(v) * scale
    return out
# T44 I1 (A1) — end


def dynamic_field_section(args) -> dict:
    """AG3S-DYNAMIC-FIELD — `esdf` keys for the given flags only (none given = `{}`, config as is)."""
    out: dict = {}
    if getattr(args, "free_space_carve", False):
        out["free_space_carve"] = True
    if getattr(args, "free_space_carve_margin_mm", None) is not None:
        out["free_space_carve_margin"] = float(args.free_space_carve_margin_mm) / 1000.0
    if getattr(args, "robot_occupied_free", False):
        out["robot_occupied_free"] = True
    if getattr(args, "robot_free_shrink_mm", None) is not None:
        out["robot_free_shrink"] = float(args.robot_free_shrink_mm) / 1000.0
    if getattr(args, "tsdf_time_decay", None) is not None:   # D0 (comparison): cuRobo native decay
        out["time_decay"] = float(args.tsdf_time_decay)
    if getattr(args, "tsdf_frustum_decay", None) is not None:
        out["frustum_decay"] = float(args.tsdf_frustum_decay)
    # AG3S-TASK-DYNAMIC-MAP ① · ②
    if getattr(args, "target_layer", False):
        out["target_layer"] = True
    if getattr(args, "target_layer_tol_mm", None) is not None:
        out["target_layer_pixel_tol"] = float(args.target_layer_tol_mm) / 1000.0
    if getattr(args, "target_layer_reset_mm", None) is not None:
        out["target_layer_reset_m"] = float(args.target_layer_reset_mm) / 1000.0
    if getattr(args, "roi_carve", False):
        out["roi_carve"] = True
    if getattr(args, "esdf_dead_camera_seen_ok", False):   # SL-QE1 (off: no key)
        out["dead_camera_seen_ok"] = True
    if getattr(args, "roi_pad_mm", None) is not None:
        out["roi_pad"] = float(args.roi_pad_mm) / 1000.0
    if getattr(args, "roi_carve_footprint", False):
        out["roi_carve_footprint"] = True
    if getattr(args, "roi_carve_footprint_pad_px", None) is not None:
        out["roi_carve_footprint_pad_px"] = int(args.roi_carve_footprint_pad_px)
    if getattr(args, "roi_carve_footprint_robot", None) is not None:
        out["roi_carve_footprint_robot"] = str(args.roi_carve_footprint_robot)
    if roi_carve_serving_default(args):
        out.update(ROI_CARVE_SERVING_DEFAULT)
    if getattr(args, "roi_carve_device", None) is not None:   # AG3S-ROI-CARVE-GPU: where ② judges (not a carve flag)
        out["roi_carve_device"] = str(args.roi_carve_device)
    return out


#: AG3S-TASK-DYNAMIC-MAP E4 (2026-10-24, task §10 · user ruling): the adopted region-of-interest carve — what a cuRobo AG3S
#: server runs when no carve flag is given. `--no-roi-carve` = none of these keys (the esdf config as before).
#: AG3S-ROI-CARVE-GPU (2026-10-25, task G1–G3): judged on the GPU — the same voxels freed, `--roi-carve-device cpu` = numpy.
ROI_CARVE_SERVING_DEFAULT = {"roi_carve": True, "roi_carve_footprint": True, "roi_carve_footprint_pad_px": 0,
                             "roi_carve_footprint_robot": "ignore", "roi_carve_device": "cuda"}
_ROI_CARVE_FLAGS = ("roi_carve", "roi_pad_mm", "roi_carve_footprint", "roi_carve_footprint_pad_px", "roi_carve_footprint_robot")


def roi_carve_serving_default(args) -> bool:
    """True when the serving default applies: cuRobo field, AG3S on (no `--no-safe` / `--no-perception`), no carve flag at all
    and no `--no-roi-carve`. Any explicit carve flag keeps its old meaning (the kits that name `--roi-carve` are unchanged)."""
    if getattr(args, "no_roi_carve", False) or getattr(args, "esdf_backend", "legacy") != "curobo":
        return False
    if getattr(args, "no_safe", False) or getattr(args, "no_perception", False):
        return False
    return not any(getattr(args, n, None) not in (None, False) for n in _ROI_CARVE_FLAGS)


# T44c A5 — begin
def target_free_coarse_section(args) -> dict:
    """T44c A5 — `--target-free-coarse` → `{"target_free_coarse": True}` (안 줬으면 `{}`, config 그대로).
    `build_ag3s(target_exclusion=...)` 에 합쳐 넘긴다 — 그 block 이 키가 살아남았는지 확인한다."""
    return {"target_free_coarse": True} if getattr(args, "target_free_coarse", False) else {}
# T44c A5 — end


# T44c A6 — begin
def target_free_coarse_sign_section(args) -> dict:
    """T44c A6 — `--target-free-coarse-sign-floor {guard,plane}` → `{"target_free_coarse_sign_floor": v}`
    (안 줬으면 `{}`, config 기본값 그대로). A5 block 과 함께 `build_ag3s(target_exclusion=...)` 에 합친다."""
    v = getattr(args, "target_free_coarse_sign_floor", None)
    return {} if v is None else {"target_free_coarse_sign_floor": str(v)}
# T44c A6 — end


# T44e A8 — begin
def target_free_coarse_support_section(args) -> dict:
    """T44e A8 — `--target-free-coarse-support {keep,exclude}` → `{"target_free_coarse_support": v}`
    (안 줬으면 `{}`, config 기본 keep 그대로). A5/A6 block 과 함께 `build_ag3s(target_exclusion=...)` 에 합친다."""
    v = getattr(args, "target_free_coarse_support", None)
    return {} if v is None else {"target_free_coarse_support": str(v)}
# T44e A8 — end


# T44e A9 — begin
def nonauthorized_target_margin_section(args) -> dict:
    """T44e A9 — `--nonauthorized-target-margin {full,obstacle}` → AG3S `contact` 키
    (안 줬으면 `{}`, config 기본 full 그대로). `build_ag3s(contact=...)` 가 키 생존을 확인한다."""
    v = getattr(args, "nonauthorized_target_margin", None)
    return {} if v is None else {"nonauthorized_target_margin": str(v)}
# T44e A9 — end


# SL-GTTO10 — begin
def destination_margin_section(args) -> dict:
    """SL-GTTO10 F8a — `--destination-margin-mm MM` → AG3S `contact.destination_margin` (m); 안 줬으면 `{}` (config 기본 20 mm).
    `build_ag3s(contact=...)` 가 키 생존을 확인한다."""
    v = getattr(args, "destination_margin_mm", None)
    return {} if v is None else {"destination_margin": float(v) / 1000.0}
# SL-GTTO10 — end


# T44b A4 — begin
def split_identity_section(args) -> dict:
    """T44b A4 — `clustering` keys of the attention split, for the given flags only (none = `{}`,
    config as is). Merged into `build_ag3s(identity=...)` so `assert_ag3s_config` checks them."""
    out: dict = {}
    if getattr(args, "attention_split_radius_mm", None) is not None:
        out["attention_split_radius"] = float(args.attention_split_radius_mm) / 1000.0
    if getattr(args, "attention_split_ratio_source", None) is not None:
        out["attention_split_ratio_source"] = str(args.attention_split_ratio_source)
    # IFG-SPLIT: attention partition of a merged cluster + a split target replacing an unsplit anchor.
    if getattr(args, "attention_split_partition", False):
        out["attention_split_partition"] = True
    if getattr(args, "split_supersedes_anchor", False):
        out["split_supersedes_anchor"] = True
    return out


# T46c A12 (W1) — begin
def placed_no_seed_section(args) -> dict:
    """T46c A12 (W1) — `clustering.placed_no_seed_certify` for `--placed-no-seed-certify` only (not
    given = `{}`, config as is = off). Merged into `build_ag3s(identity=...)` so `assert_ag3s_config`
    checks it survived `with_overrides`."""
    return {"placed_no_seed_certify": True} if getattr(args, "placed_no_seed_certify", False) else {}
# T46c A12 (W1) — end


def held_permission_overrides(args) -> dict:
    """T44b A4 (I2b CLI) — `--held-permission-parent-links N` → `collision.held_permission_parent_links`.
    안 줬으면 `{}` (config 기본 1 = 사용자 판정)."""
    n = getattr(args, "held_permission_parent_links", None)
    return {} if n is None else {"held_permission_parent_links": int(n)}
# T44b A4 — end


def ag3s_from_args(args, *, plan_horizon_steps, rows_per_step):
    """The server's AG3S from its parsed flags (`main` builds it this way; offline replays reuse it)."""
    if getattr(args, "profile_substages", False):   # AG3S-GPU-STAGES M1
        from AG3S.ag3s.runtime import substage
        substage.ENABLED = True
        logging.warning("AG3S profile_substages: ON (sub-stage timing, CUDA-synchronized parts)")
    if getattr(args, "esdf_backend", "legacy") == "curobo":   # AG3S-TASK-DYNAMIC-MAP E4: say which carve this server runs
        sec = dynamic_field_section(args)
        logging.warning("AG3S roi_carve: %s", (
            "ON (serving default: footprint · pad 0 px · robot pixels ignored — --no-roi-carve turns it off)"
            if roi_carve_serving_default(args) else
            "OFF (--no-roi-carve)" if getattr(args, "no_roi_carve", False) else
            f"ON (explicit flags: {({k: v for k, v in sec.items() if k.startswith('roi')})})" if sec.get("roi_carve") else "OFF")
            + (f" · judged on {sec.get('roi_carve_device', 'cpu')}" if sec.get("roi_carve") else ""))
    return build_ag3s(args.model_xml, voxel=args.voxel,
                      range_max=args.range_max, links=args.links,
                      backend=args.esdf_backend,
                      fine_voxel=args.fine_voxel,
                      tsdf_voxel=args.tsdf_voxel,
                      attached_sign_threshold=args.attached_sign_threshold,
                      max_field_age_sec=args.max_field_age_sec,
                      exclude_links=args.exclude_links,
                      constraint_sphere_options=sphere_options(args),
                      gripper_cover=gripper_cover_options(args),
                      finger_cover=finger_cover_options(args),
                      palm_cover=palm_cover_options(args),  # T45 A10
                      wrist_cover=wrist_cover_options(args),  # T46f A14
                      **({"palm_shell": palm_shell_options(args)}  # SC (off → no key)
                         if palm_shell_options(args) else {}),
                      self_collision=not args.no_self_collision,
                      target_field_policy=args.target_field_policy,
                      plan_horizon_steps=plan_horizon_steps,
                      rows_per_step=rows_per_step,
                      self_filter=self_filter_options(args),
                      subtask_gate=args.subtask_gate,
                      subtask_probe_path=args.subtask_probe,
                      held_body_cover=args.held_body_cover,
                      # T44b A4 — split keys join the identity keys (checked by assert_ag3s_config).
                      identity={**t43t_identity_section(args),
                                **split_identity_section(args),
                                **placed_no_seed_section(args)} or None,  # T46c A12
                      target_exclusion=({**target_exclusion_section(args),   # T44 I1 (A1)
                                         **dynamic_field_section(args),   # AG3S-DYNAMIC-FIELD
                                         **target_free_coarse_section(args),  # T44c A5
                                         **target_free_coarse_sign_section(args),  # T44c A6
                                         **target_free_coarse_support_section(args)}  # T44e A8
                                        or None),
                      contact=({**nonauthorized_target_margin_section(args),   # T44e A9
                                **destination_margin_section(args)} or None),   # SL-GTTO10
                      held_free_observed_pad=(
                          None if args.held_free_observed_mm is None
                          else float(args.held_free_observed_mm) / 1000.0),
                      # IFG-S2SERVE — 켰을 때만 (기본 off = None, AG3S 호출이 예전 그대로).
                      confidence_gate=confidence_gate_from_args(args),
                      # V11AB-pb1 (benchmark branch) — off by default.
                      reach_at_capture=bool(getattr(args, "reach_at_capture", False)),
                      # SL10d (benchmark branch) -- off by default.
                      held_free_query_spheres=bool(getattr(args, "held_free_query_spheres", False)),
                      # SL16 HVC -- off by default (None: the AG3S is as before).
                      hand_voxel_carve=hand_voxel_carve_section(args) or None,
                      # SL-GTTO17 (B) -- off by default (key only when on).
                      **({} if getattr(args, "held_point_model_mm", None) is None
                         else {"held_point_model": float(args.held_point_model_mm) / 1000.0}),
                      # RBY1-REAL -- off by default (key only when --self-filter-hand-capsules is given).
                      **({"self_filter_extra_capsules": self_filter_hand_capsules(args)}
                         if getattr(args, "self_filter_hand_capsules", None) is not None else {}),
                      # RBY1-REAL -- off by default (key only when --constraint-sphere-trim is given).
                      **({"constraint_sphere_trim": parse_constraint_sphere_trim(args.constraint_sphere_trim)}
                         if getattr(args, "constraint_sphere_trim", None) else {}))


#: RBY1-REAL RHT -- defaults of `--real-hand-trail-*` (2026-11-18, set from the 11-15 real closed-loop record: the held-phase
#: violations sat 6-15 cm from the hand's earlier positions with 0 % current-cloud support; calibration reprojection 5-6 px,
#: camera-joint skew 20-83 ms).
REAL_HAND_TRAIL_DEFAULTS = {"history": 12, "current_mm": 10.0, "trail_mm": 10.0, "support_mm": 15.0}
#: 2026-11-18 21:xx -- trail 25 -> 10 mm: replay A (carve off), held / closing requests: of the unsupported occupied fine voxels within
#: 10 cm of the hand capsules (now or the last 12 requests), 291k lie inside the capsules' swept volume, 85k within 0-10 mm of it, then
#: ~50k per 5 mm further out (as many as far away = scene, not the hand); 25 mm erased 21 % voxels that were observed again within
#: 3 frames. Freed voxels get weight 1 so a surface seen again comes back at once.

#: SL16 HVC -- the `current` mode's default growth (mm): the fixed rule's cap (p90 of the hand-voxel distance 23.6 mm, capped at 20).
HAND_VOXEL_CARVE_DEFAULT_MM = 20.0


def hand_voxel_carve_section(args) -> dict:
    """SL16 HVC -- `{"mode": ..., "radius_m": ...}` for `--hand-voxel-carve current|trail`, else `{}` (off, the AG3S as before)."""
    mode = getattr(args, "hand_voxel_carve", "off") or "off"
    if getattr(args, "real_hand_trail_carve", False):   # RBY1-REAL RHT (the RB-Y1 server only; validated at start)
        def mm(name, default):
            v = getattr(args, name, None)
            return float(default if v is None else v) / 1000.0
        hist = getattr(args, "real_hand_trail_history", None)
        return {"mode": "real_trail", "history": int(REAL_HAND_TRAIL_DEFAULTS["history"] if hist is None else hist),
                "current_grow_m": mm("real_hand_trail_current_mm", REAL_HAND_TRAIL_DEFAULTS["current_mm"]),
                "trail_grow_m": mm("real_hand_trail_grow_mm", REAL_HAND_TRAIL_DEFAULTS["trail_mm"]),
                "support_m": mm("real_hand_trail_support_mm", REAL_HAND_TRAIL_DEFAULTS["support_mm"]),
                # RBY1-REAL RHG (2026-11-21): held-object spheres only where this frame does not observe a point (key only when on)
                **({"held_gated": True} if getattr(args, "real_hand_trail_held_gated", False) else {})}
    if mode == "off":
        return {}
    mm = getattr(args, "hand_voxel_carve_mm", None)
    return {"mode": str(mode), "radius_m": float(HAND_VOXEL_CARVE_DEFAULT_MM if mm is None else mm) / 1000.0}


def build_ag3s(model_xml: str, *, voxel: float, range_max: float, links: str,
               backend: str = "legacy", fine_voxel: float | None = None,
               tsdf_voxel: float | None = None,
               attached_sign_threshold: float = 1.5,
               max_field_age_sec: float | None = None,
               exclude_links: Sequence[str] = (),
               constraint_sphere_options: dict | None = None,
               gripper_cover: dict | None = None,
               finger_cover: dict | None = None,
               palm_cover: dict | None = None,
               wrist_cover: dict | None = None,
               palm_shell: dict | None = None,
               self_collision: bool = True,
               target_field_policy: str = "relax",
               plan_horizon_steps: int | None = None,
               rows_per_step: int | None = None,
               self_filter: dict | None = None,
               subtask_gate: bool | None = None,
               subtask_probe_path: str | None = None,
               held_body_cover: bool = False,
               identity: dict | None = None,
               held_free_observed_pad: float | None = None,
               reach_at_capture: bool = False,
               held_free_query_spheres: bool = False,
               hand_voxel_carve: dict | None = None,
               held_point_model: float | None = None,
               target_exclusion: dict | None = None,
               contact: dict | None = None,
               confidence_gate=None,
               self_filter_extra_capsules: Sequence = (),
               constraint_sphere_trim: dict | None = None):
    """서버가 쓸 AG3S. 자기 필터는 전신, 제약은 `links` (T27 부터 기본 `gripper` — 손바닥 + 손가락).

    **두 모델은 일부러 다르다.** 자기 필터는 바퀴·베이스까지 있어야 한다 — 머리 카메라가 자기
    몸을 내려다보므로 빠뜨리면 그 점이 클라우드에 남아 로봇에 용접된 유령 장애물로 뭉친다.
    제약은 최적화기가 움직일 수 있는 구에만 걸려야 의미가 있다.

    XML 은 **로봇 모델을 만드는 데만** 쓴다. 서버는 시뮬레이션을 돌리지 않고 로컬이 보낸
    관측만 본다 — 서버가 자기 씬을 돌리면 로봇이 있는 곳과 제약이 설명하는 곳이 갈라진다.

    `exclude_links` 는 **제약 모델에서만** 뺀다 (`--exclude-links`, T6e 진단). 자기 필터는
    그대로 전신이다 — 거기서 빼면 그 link 의 점이 필터를 통과해 장애물로 샌다. 없는 이름은
    `constraint_links_minus` 가 거절한다.

    `constraint_sphere_options` 도 **제약 모델에서만** 쓴다 (T6f — 팔을 실제 굵기로). 같은
    이유다: 자기 필터가 가늘어지면 그 link 의 점이 장애물로 새고, 그것은 제약을 푸는 것과 반대
    방향의 사고다. 덮지 못하는 capsule 이 생기면 `UrdfSphereChain` 이 경고를 찍고 여기서
    `coverage_report()` 를 한 번 더 찍는다 — 조용히 가늘어진 모델로 떠 있는 것이 가장 나쁘다.

    `links="gripper"` 는 **손바닥 둘 + 손가락 넷만** 제약에 남긴다 (T7b 진단 → T27 기본). `arms` ·
    `all` 이면 `announce_diagnostic_scope` 가 크게 찍는다. `self_collision=False` 는 쥔 물체 대 로봇
    구 블록을 끈다 — 이 repo 의 자기 충돌은 그 블록 하나뿐이다.

    `self_filter` 는 `self_filter_options(args)` — **준 것만** `pointcloud` 에 얹는다 (T19). 비면
    `pointcloud` 는 예전과 글자 그대로 `{"range_max": ...}` 이다. 실제 유효 inflation 표는
    `announce_self_filter` 가 찍는다.

    `subtask_gate` (SUBTASK-g): bool 을 주면 **켜든 끄든 늘** `clustering.subtask_gate` 로 싣는다 —
    기본이 off → on 으로 바뀌었으므로, 서버가 띄운 gate 가 config 기본값에 기대면 기본이 다시
    바뀌는 날 서버 동작이 말없이 바뀐다. `main` 은 늘 bool (`resolve_subtask_gate`) 을 넘긴다.
    None (함수 기본) 이면 키를 넣지 않는다 = config 기본 (on). `subtask_probe_path` 는 SUBTASK-c
    그대로 **줄 때만** 얹는다 (안 주면 동봉 asset).
    """
    import mujoco

    from AG3S.ag3s.config import DEFAULT_CONTACT_LINKS, AG3SConfig
    from AG3S.ag3s.experiments.reports.grounding_report import (
        build_constraint_robot_model, build_robot_model)
    from AG3S.ag3s.experiments.sources.mujoco_source import TransportScene
    from AG3S.ag3s.runtime.pipeline import AG3S

    mj_model = mujoco.MjModel.from_xml_path(str(pathlib.Path(model_xml).resolve()))
    scene = TransportScene.attach(mj_model, mujoco.MjData(mj_model))
    # RBY1-REAL — `self_filter_extra_capsules` (`--self-filter-hand-capsules`) only when given: the call is as before.
    filter_robot = (build_robot_model(scene, extra_capsules=self_filter_extra_capsules)
                    if self_filter_extra_capsules else build_robot_model(scene))
    if self_filter_extra_capsules:
        from collections import Counter
        logging.warning("!!! RBY1-REAL self-filter: + %d measured real-hand capsules (%s) — self-filter only, the "
                        "constraint model / TrajOpt keep the MJCF hand !!!", len(self_filter_extra_capsules),
                        ", ".join(f"{k} {v}" for k, v in sorted(Counter(c.link for c in self_filter_extra_capsules).items())))
    spheres = dict(constraint_sphere_options or {})
    # T43 R — 덮개는 준 것만 (`None` 이면 인자를 안 넘긴다 = 예전 호출 그대로).
    cover = {"gripper_cover": gripper_cover} if gripper_cover else {}
    # T43 FC — 손가락 몸통 구도 같은 규약 (`None` 이면 키가 없다).
    if finger_cover:
        cover["finger_cover"] = finger_cover
    # T45 A10 — 손바닥 몸통 구도 같은 규약 (`None` 이면 키가 없다).
    if palm_cover:
        cover["palm_cover"] = palm_cover
    # T46f A14 — `gripper_wrist` 는 늘 보정 손목 형상으로 짓는다 (URDF arm_5 capsule 이 손을 삼키는 형상으로
    # 비권한 link 의 보호를 말할 수 없다). 다른 `--links` 에서는 키가 없다 = 예전 호출 그대로.
    if links in WRIST_COVER_LINK_GROUPS and not wrist_cover:
        wrist_cover = {"hands": "both"}
    if wrist_cover:
        cover["wrist_cover"] = wrist_cover
    # SC — 손바닥 바깥 껍질 구도 같은 규약 (`None` 이면 키가 없다).
    if palm_shell:
        cover["palm_shell"] = palm_shell
    constraint_robot = build_constraint_robot_model(
        scene, link_filter=constraint_link_filter(links), sphere_options=spheres, **cover)
    # **기본이 아닌 범위·자기충돌·굵기로 떠 있으면 여기서 크게 말한다.** 제약 모델을 만든
    # 직후에 찍는 이유는, 이 아래의 `--exclude-links` 경고와 coverage report 가 그 뒤에 오면서
    # 로그가 "무엇을 뺐는가" 순서로 읽히게 하기 위해서다.
    policy = resolve_target_field_policy(target_field_policy)
    announce_diagnostic_scope(
        links=links, self_collision=self_collision,
        link_scales=dict(spheres.get("capsule_radius_scale_by_link") or {}),
        constraint_links=sorted(set(constraint_robot.sphere_link_names)),
        filter_spheres=filter_robot.n_spheres,
        target_field_policy=policy,
        link_extents=dict(spheres.get("capsule_extent_by_link") or {}),
        radius_by_link=constraint_robot.radius_by_link_summary(),
        # 권한 집합의 정본은 `contact.contact_links` 다. 여기서는 **읽기만** 한다 — 서버가
        # 자기 목록을 따로 들고 있으면 config 를 고친 날 로그와 실제가 갈라진다. 제약 모델에
        # 없는 link 은 애초에 질의점이 없으므로 교집합만 찍는다.
        authorized_links=sorted(
            {n for names in DEFAULT_CONTACT_LINKS.values() for n in names}
            & set(constraint_robot.sphere_link_names)))
    # **제약 모델에서만 뺀다.** 자기 필터(`filter_robot`)는 손대지 않는다 — 거기서 빼면 그
    # link 의 점이 필터를 통과해 장애물로 새고, 그것은 제약을 푸는 것과 반대 방향의 사고다.
    links_label = links
    excluded = tuple(dict.fromkeys(exclude_links or ()))
    if excluded:
        before = constraint_robot.n_spheres
        keep = constraint_links_minus(constraint_robot.sphere_link_names, excluded,
                                      known=constraint_robot.model.links)
        constraint_robot = build_constraint_robot_model(scene, link_filter=keep,
                                                       sphere_options=spheres, **cover)
        links_label = f"{links} minus {','.join(excluded)}"
        # 조용히 다른 제약으로 떠 있는 것이 가장 나쁘다 — legacy backend 경고와 같은 이유다.
        logging.warning(
            "constraint model: EXCLUDING %s — 구 %d → %d (%d 개 빠짐). 자기 필터 모델은 "
            "그대로 전신이다 (%d 구, 이 link 들도 거기 남아 있다). **빼는 것이 위험을 지우지 "
            "않는다** — 이 link 가 무엇에 부딪혀도 이제 아무도 막지 않는다. 진단용 flag 다",
            ", ".join(excluded), before, constraint_robot.n_spheres,
            before - constraint_robot.n_spheres, filter_robot.n_spheres)
    if constraint_sphere_trim:
        trim_constraint_spheres(constraint_robot, constraint_sphere_trim)
    constraint_section: dict = {}
    if not self_collision:
        constraint_section["self_collision"] = False
    if policy != "relax":
        constraint_section["target_field_policy"] = policy
    esdf = {"voxel_size": voxel, "max_distance": 0.4,
            "exclude_support_surfaces": False,
            "backend": backend,
            "attached_sign_threshold_voxels": attached_sign_threshold}
    if backend == "curobo":
        esdf["fine_voxel_size"] = fine_voxel or None
        esdf["tsdf_voxel_size"] = tsdf_voxel or None
    if target_exclusion:
        # T44 I1 (A1) — `target_exclusion_section(args)`: only the keys a flag gave.
        esdf.update(target_exclusion)
    timing = {} if max_field_age_sec is None else {
        "max_field_age_sec": max_field_age_sec}
    config = AG3SConfig.from_dict({
        "collision_backend": "esdf",
        # self-filter 재정의는 **준 것만** 얹는다 (T19) — 안 주면 이 dict 는 예전 그대로다.
        "pointcloud": {"range_max": range_max, **dict(self_filter or {})},
        "esdf": esdf,
        **({"timing": timing} if timing else {}),
        # **기본인 경우에는 키를 아예 넣지 않는다.** 기본값을 여기 다시 적으면
        # `ConstraintConfig` 와 두 곳이 되고, 갈라지는 날 갈라진 쪽이 안전 판정이다
        # (`sphere_options` 와 같은 규약). 두 flag 가 같은 section 을 쓰므로 한 dict 로 모은다.
        **({"constraint": constraint_section} if constraint_section else {}),
        # SUBTASK-g — gate 는 bool 이면 켜든 끄든 명시 (위 docstring). probe 경로는 SUBTASK-c
        # 규약 그대로: 줄 때만.
        **subtask_config_section(subtask_gate, subtask_probe_path),
        # T44e A9 — `contact` 키는 flag 가 준 것만 (없으면 키가 없다 = 예전 dict 그대로).
        **({"contact": dict(contact)} if contact else {}),
    })
    if identity:
        # T43 T — the identity / closing-geometry keys, only when a flag gave them.
        config = config.with_overrides({"clustering": dict(identity)})
    # The config the server asked for, checked before anything is built on it (T43 T2 bug:
    # `with_overrides` dropped `collision_backend` and the server ran on `primitive` — every chunk
    # "no scene").
    assert_ag3s_config(config, collision_backend="esdf", esdf_backend=backend,
                       clustering=dict(identity or {}))
    logging.info("AG3S: self-filter %d spheres, constraints %d spheres (%s)",
                 filter_robot.n_spheres, constraint_robot.n_spheres, links_label)
    announce_gripper_cover(getattr(constraint_robot, "gripper_cover_report", None))
    announce_finger_cover(getattr(constraint_robot, "finger_cover_report", None))
    announce_palm_cover(getattr(constraint_robot, "palm_cover_report", None))  # T45 A10
    announce_palm_shell(getattr(constraint_robot, "palm_shell_report", None))  # SC
    announce_wrist_cover(getattr(constraint_robot, "wrist_cover_report", None))  # T46f A14
    # **구 개수와 행 개수를 갈라 찍는다.** 구를 촘촘하게 만들면 구는 늘지만 QP 행은 안 늘고,
    # 그 구분이 없으면 "구를 늘렸다" 가 "실시간을 잃었다" 로 읽힌다.
    announce_row_budget(n_constraint_spheres=constraint_robot.n_spheres,
                        n_filter_spheres=filter_robot.n_spheres,
                        planned=plan_horizon_steps, rows_per_step=rows_per_step)
    # **구 굵기는 시작할 때 크게 말한다.** 기본값이면 한 줄이고, 덮지 못하는 capsule 이 있으면
    # 여러 줄짜리 경고다 — `--exclude-links` 와 같은 성질의 flag 이므로 같은 크기로 말한다.
    report = constraint_robot.coverage_report()
    if (constraint_robot.coverage_shortfall or constraint_robot.capsule_trims
            or getattr(constraint_robot, "_spacing_capped", ())):
        logging.warning("constraint sphere model:\n%s", report)
        logging.warning("self-filter model is untouched by --sphere-* (%d spheres) — 거기서 "
                        "가늘어지면 그 link 의 점이 필터를 통과해 장애물로 샌다",
                        filter_robot.n_spheres)
    else:
        logging.info("constraint sphere model: %s", report)
    # **어느 필드 구현이 도는지 시작할 때 크게 말한다.** T0 의 즉시 실패 조건이
    # "legacy backend 호출" 이므로, 서버가 조용히 legacy 로 떠 있는 것이 가장 나쁜 결과다.
    if backend == "curobo":
        logging.info("AG3S ESDF backend: cuRobo — coarse %.0f mm%s, TSDF %.0f mm, "
                     "attached sign threshold %.1f voxels",
                     voxel * 1000,
                     (f" + fine {fine_voxel * 1000:.0f} mm" if fine_voxel
                      else " (단일 계층)"),
                     (tsdf_voxel or voxel) * 1000, attached_sign_threshold)
    else:
        logging.warning(
            "AG3S ESDF backend: legacy (numpy EsdfBuilder). "
            "AG3S_TOTAL_TEST_Prompt.md 의 T0 은 이것을 즉시 실패 조건으로 둔다 — "
            "통합 테스트를 돌리려면 --esdf-backend curobo 를 주십시오")
    logging.info("AG3S field age limit: %s",
                 "미정 (stale 판정을 하지 않고 staleness_checked=false 를 싣는다)"
                 if max_field_age_sec is None else f"{max_field_age_sec:.3f} s")
    # **attached 슬롯을 여기서 예약한다.** 슬롯은 생성 시점에 고정되고 `attach()` 가 나중에
    # 늘릴 수 없다 — 심볼 그래프와 희소성이 거기서 결정되기 때문이다. 안 넘기면 파지 다음
    # 프레임부터 지각도 최적화도 멈추고 **어디에도 안 찍힌다** (2026-09-18 실측: 14 프레임
    # 동안 상태가 9 프레임 전의 낡은 `ok` 로 나갔다).
    #
    # `safe_replay` 는 그때 고쳤는데 **이 production 서버는 안 고쳤다.** 2026-09-24 에
    # `SafePolicy` 생성자의 가드가 시작할 때 죽여 잡았다 — 그것이 그 가드를 심은 이유다
    # ("파지 뒤에 죽으면 조용하지만 시작할 때 죽으면 안 조용하다").
    from AG3S.trajopt.safe_policy import grasp_parent_links

    parents = grasp_parent_links()
    logging.info("AG3S attached slots: %s", ", ".join(parents))
    # IFG-CL1 — the rendered-robot mask, only with `--robot-mask render` (otherwise the AG3S call is as before).
    render_kw: dict = {}
    if config.esdf.robot_mask == "render":
        from AG3S.ag3s.runtime.robot_render_mask import RobotRenderMask

        robot_render = RobotRenderMask(model_xml)
        # **시작할 때 한 번 렌더한다** — GL backend (MUJOCO_GL) 가 없으면 첫 요청이 아니라 여기서 죽는다.
        probe = robot_render.probe()
        logging.warning("!!! AG3S IFG-CL1 — robot_mask = render: TSDF 에 구 mask ∪ 렌더 robot mask (|depth − render| ≤ "
                        "%.0f mm, %d robot geoms, keyframe %s, fingers %s), attention-surface graph 에는 렌더 mask. "
                        "probe %d px in %.0f ms (MUJOCO_GL=%s) !!!", robot_render.tol * 1e3,
                        robot_render.n_robot_geoms, robot_render.keyframe,
                        "client convention" if robot_render.convention is not None
                        else f"keyframe ({robot_render.convention_error})",
                        probe["n_robot_px"], probe["ms"], __import__("os").environ.get("MUJOCO_GL"))
        render_kw["robot_render"] = robot_render
    if confidence_gate is not None:
        # IFG-S2SERVE — only with `--confidence-gate on` (otherwise the AG3S call is as before).
        render_kw["confidence_gate"] = confidence_gate
        logging.warning("!!! AG3S IFG-S2SERVE — confidence gate ON: score = q_mem_chain:prefix_L8 (centered), alert if "
                        "< %.6f → that frame's target exemption is withheld (target stays an obstacle; not while "
                        "attached). Region = top1-only-ns:N on the FK-sphere mask (never the rendered mask) !!!",
                        confidence_gate.threshold)
    ag3s = AG3S(config, robot_model=filter_robot, constraint_robot_model=constraint_robot,
                attached_parent_links=parents, **render_kw)
    assert_ag3s_config(ag3s.config, collision_backend="esdf", esdf_backend=backend,
                       clustering=dict(identity or {}))
    if target_exclusion:
        # T44 I1 (A1) — the keys a flag gave must have survived into the AG3S the server runs.
        lost = {k: getattr(ag3s.config.esdf, k) for k, v in target_exclusion.items()
                if getattr(ag3s.config.esdf, k) != v}
        if lost:
            raise RuntimeError(f"AG3S esdf config is not what the server asked for: {lost}, "
                               f"asked {target_exclusion}")
        e = ag3s.config.esdf
        logging.warning("AG3S target_exclusion = %s (tie %.2f · max_dist %.2f voxels · unowned %s) "
                        "— T44 I1", e.target_exclusion, e.owned_tie_voxels,
                        e.owned_max_dist_voxels, e.owned_unowned)
        if e.nontarget_evidence != "proximity" or e.owned_ambiguous != "keep":
            logging.warning("AG3S T46 — nontarget_evidence = %s (shell %.2f voxels) · owned_ambiguous = %s "
                            "(ball_owned 미세 target-free 계층만)", e.nontarget_evidence,
                            e.nontarget_shell_voxels, e.owned_ambiguous)
        if e.target_stem_cap != "off":   # AG3S-PRE-CORE-TO-STEMCAP
            logging.warning("!!! AG3S STEM CAP — target_stem_cap = %s: ball_owned 미세 target-free 계층에서 공 위 원기둥 "
                            "(수평 ≤ %.1f mm · c_z + %.2f·fit_r ≤ z ≤ c_z + fit_r + %.1f mm%s) 안 seed 도 target 으로 지운다 "
                            "(실험용, 기록 target_exclusion.stem_cap · target_free_stem_cap_ijk) !!!", e.target_stem_cap,
                            e.stem_cap_radius * 1e3, e.stem_cap_bottom_fit_frac, e.stem_cap_top * 1e3,
                            " · 공 안만" if e.target_stem_cap == "in_ball" else " · 공 제한 없음")
        if e.target_extent == "oracle_visible":
            # T46e A13 — 진단 oracle 서버다. 기록 (`target_free.oracle`) · metadata 와 함께 크게.
            logging.warning("!!! AG3S T46e — target_extent = oracle_visible (identity %s · max_dist %.2f voxels): "
                            "미세 target-free 계층을 client 의 GT segmentation 으로 짓는다 (진단 상한, 제안이 아니다). "
                            "client 는 --safe-oracle-seg 로 떠야 한다 !!!", e.oracle_extent_identity,
                            e.oracle_max_dist_voxels)
            if e.target_free_coarse:
                logging.warning("AG3S T46e — target_free_coarse 도 켜져 있다: 거친 target-free 계층은 oracle 이 아니라 "
                                "target_exclusion = %s 그대로다", e.target_exclusion)
        if e.target_extent == "attention_surface":
            # IFG-CL1 — the oracle path fed by the server's attention-surface code images.
            logging.warning("!!! AG3S IFG-CL1 — target_extent = attention_surface (identity %s · max_dist %.2f voxels): "
                            "미세 target-free 계층의 target 범위 = 서버가 attention (noun L10H7) + depth 로 고른 표면 영역 "
                            "(IFG LOCK %s). 영역이 없는 frame 은 estimated. robot mask = %s !!!",
                            e.oracle_extent_identity, e.oracle_max_dist_voxels,
                            "top1-only-ns+rm:N" if e.robot_mask == "render" else "top1-only-ns:N (구 mask)",
                            e.robot_mask)
            if e.target_free_coarse:
                logging.warning("AG3S IFG-CL1 — target_free_coarse 도 켜져 있다: 거친 target-free 계층은 attention-surface "
                                "가 아니라 target_exclusion = %s 그대로다", e.target_exclusion)
            if (e.surface_split or e.surface_keep_last or e.surface_grasp_hold or e.surface_no_ball
                    or e.surface_target_check != "off"):   # T78 갈래 A
                logging.warning("!!! AG3S T78 — attention-surface 영역 후처리: A1 split %s · A2 target check %s · A3 keep "
                                "last %s (영역 없는 요청 = 지난 채택 영역, 없으면 지우지 않음 — 공 · estimated 로 물러나지 "
                                "않는다) · A4 grasp hold %s · A5 no ball %s !!!", e.surface_split, e.surface_target_check,
                                e.surface_keep_last, e.surface_grasp_hold, e.surface_no_ball)
            if e.surface_reattach_hull_mm is not None or e.surface_hull_fill:   # T78b
                logging.warning("!!! AG3S T78b — 분할 조각 다시 붙이기 %s mm (target hull + MM 안 중심) · 쥐기 직전 hull "
                                "채우기 %s (latched · closing 또는 손바닥 %.0f mm 안, +1 미세 voxel, 버린 덩어리 voxel · "
                                "지지면 guard 보존) !!!", e.surface_reattach_hull_mm, e.surface_hull_fill,
                                e.surface_hull_fill_palm_mm)
            # --- T78d — begin
            if getattr(e, "surface_crease_cut", False):
                logging.warning("!!! AG3S T78d — 표면 graph %.2f mm node + seed ROI 안 오목 꺾임 (반경 PCA normal, 카메라 쪽) "
                                "%.1f° 이상 edge 끊기 · 작은 조각 다시 붙이기 R = %s (끊긴 edge 로만 이웃한 성분, 영역 × R "
                                "이하, 한 번) !!!", e.surface_crease_voxel_mm, e.surface_crease_angle_deg,
                                e.surface_crease_reattach_ratio)
            # --- T78d — end
            # --- T97 — begin
            if getattr(e, "surface_crease_protrusion", False):
                logging.warning("!!! AG3S T97 — 오목 끊기 돌출 보존: 끊긴 edge 로만 선택 영역과 이웃한 성분 (지지면 아님) 을 "
                                "받침면 위 높이 중앙 ≥ 영역 상위 10 %% 경계 ∧ 투영 면적 ≤ %.3g × 영역 ∧ 영역 투영 hull 과 겹침 "
                                "일 때만 통째로 붙인다 (한 번) !!!", e.surface_crease_protrusion_area)
            if getattr(e, "surface_crease_hand_freeze_mm", None) is not None:
                logging.warning("!!! AG3S T97 — 손 가까울 때 영역 유지: latch searching · latched · closing 에서 쥐는 손바닥이 "
                                "직전 채택 영역 중심 %.1f mm 안이면 영역을 새로 고르지 않는다 (깎기만, 직전 채택 영역 유지) !!!",
                                e.surface_crease_hand_freeze_mm)
            # --- T97 — end
            # --- T78e — begin
            if getattr(e, "surface_memory_target_sticky", False):
                logging.warning("!!! AG3S T78e — 표본 기억 target 우선: 한 번 target 인 칸 (2.5 mm) 은 깎이기 전까지 "
                                "target 표본을 유지한다 (다른 표면 · 다른 물체 표본이 덮어쓰지 못함, 기록 "
                                "oracle.memory.n_sticky_kept) !!!")
            # --- T78e — end
            # --- T78f — begin
            if getattr(e, "surface_contact_allowance_mm", None) is not None:
                logging.warning("!!! AG3S T78f — 손 층 target 접촉 여유 %.1f mm: target 표본 %.1f mm 안 · 지지면 guard 위 seed 를 "
                                "다른 표본과 상관없이 지운다 (d_t < d_o 규칙과 합집합, 기록 oracle.allowance_mm · "
                                "oracle.n_allowance_extra). 가정: 쥐는 순간 target 주변에 장애물이 없다 !!!",
                                e.surface_contact_allowance_mm, e.surface_contact_allowance_mm)
            # --- T78f — end
            # --- T96 — begin
            if getattr(e, "surface_solid_owned", False):
                logging.warning("!!! AG3S T96 — 손 층 target solid: 마지막 채택 영역 node R ∪ 받침면에 수직으로 내린 R⊥ 의 convex "
                                "hull S ⊕ δ %.1f mm 안 · 지지면 guard 위 · 비 target 표본 τ %.1f mm 밖 · target 쪽이 더 가까운 seed 를 "
                                "지운다. τ 안 voxel 은 표면 · 띠 길로도 지우지 않는다 (기록 target_exclusion.attention_surface.solid) "
                                "!!!", e.surface_solid_dilate_mm, e.surface_solid_protect_mm)
                # --- T96b — begin (D28)
                logging.warning("AG3S T96b — d_N 의 받침면 표본: %s (exclude = 영역 아래 받침면에서 %.1f mm 안 비 target 표본을 "
                                "d_N 에서 뺀다, include = 모든 비 target 표본)",
                                getattr(e, "surface_solid_dn_support", "exclude"),
                                float(ag3s.config.support_surface.distance_threshold) * 1e3)
                # --- T96b — end
                # --- T96c — begin
                if getattr(e, "surface_solid_shadow_mm", None) is not None:
                    logging.warning("!!! AG3S T96c — 손 층 target 그림자: 직전 채택 영역 요청의 카메라에서 target pixel 뒤 %.1f mm "
                                    "안 · 지지면 guard 위 · d_N > τ 인 seed 도 지운다 (기록 attention_surface.solid.shadow · "
                                    "solid.voxels.n_removed_shadow) !!!", e.surface_solid_shadow_mm)
                # --- T96c — end
                # --- T96d — begin
                if getattr(e, "surface_solid_dn_ever_target", False):
                    logging.warning("!!! AG3S T96d — d_N 에서 한 번이라도 target 으로 표시된 기억 칸의 표본을 뺀다 (τ 보호 · solid · "
                                    "그림자 길; 표면 · 띠 길의 d_o 는 그대로, 기록 solid.voxels.n_dn_ever_target_dropped) !!!")
                # --- T96d — end
            # --- T96 — end
            # --- T96e — begin
            if getattr(e, "surface_removed_sign_free", False):
                logging.warning("!!! AG3S T96e — 손 층에서 target 제외가 지운 seed (removed 목록, 모든 길) 는 거리 변환 뒤 |d| "
                                "(남은 seed 까지 양수 거리) 를 받는다 — 남은 seed 1.5 voxel 안이어도 (부호 교정 순수 판정 무시, "
                                "남은 seed · 다른 voxel 은 그대로, 기록 oracle_split.removed_sign_free) !!!")
            # --- T96e — end
        if e.target_extent == "attention_surface_hybrid":
            # IFG-CL2 — ball_owned range, attention-surface protection.
            logging.warning("!!! AG3S IFG-CL2 — target_extent = attention_surface_hybrid (identity %s): 미세 target-free "
                            "계층은 ball_owned 범위 (tie %.1f · max_dist %.1f voxels · unowned %s) 를 지우되, attention "
                            "(noun L10H7) 선택 영역 밖 비지지면 표면에 더 가까운 seed 는 보존한다 (IFG LOCK %s). 선택이 "
                            "없거나 identity 가 안 맞는 frame 은 ball_owned 그대로. robot mask = %s. IFG-CL2b: manipulated "
                            "기하 점에서 %.2f fusion voxel 안의 node 는 보존 근거에서 뺀다 (0 = IFG-CL2) !!!",
                            e.surface_hybrid_identity, e.owned_tie_voxels, e.owned_max_dist_voxels, e.owned_unowned,
                            "top1-only-ns+rm:N" if e.robot_mask == "render" else "top1-only-ns:N (구 mask)",
                            e.robot_mask, float(e.surface_hybrid_other_exclude_voxels))
    # T44e A9 — begin
    if contact:
        lost = {k: getattr(ag3s.config.contact, k) for k, v in contact.items()
                if getattr(ag3s.config.contact, k) != v}
        if lost:
            raise RuntimeError(f"AG3S contact config is not what the server asked for: {lost}, "
                               f"asked {contact}")
        logging.warning("AG3S contact.nonauthorized_target_margin = %s — T44e A9 (비권한 link 의 "
                        "target 여유 = 일반 obstacle 행과 같은 여유, 접촉 금지는 그대로)",
                        ag3s.config.contact.nonauthorized_target_margin)
    # T44e A9 — end
    # 생성 **뒤에** 찍는다 — 모르는 link 이름은 생성자가 거절하므로, 여기 도달한 표는 실제로
    # `robot_sphere_mask` 에 들어가는 값이다.
    announce_self_filter(ag3s.self_filter_settings(), cli=dict(self_filter or {}))
    if held_body_cover:
        # T43 R2 — 쥔 과일 질의 구 = 몸통 덮개 (바닥 반구 포함), J1 lift 는 받침 가까이에서만.
        ag3s.held_body_cover = True
        logging.warning("AG3S held query spheres: body cover (T43 R2) — slip %.1f mm, J1 lift "
                        "only within band + %.1f mm of the support",
                        ag3s.held_body_slip_m * 1000.0, ag3s.held_lift_hysteresis_m * 1000.0)
    if identity:
        logging.warning("AG3S identity (T43 T fix 3): %s", ", ".join(
            f"{k}={v}" for k, v in sorted(identity.items())))
    if reach_at_capture:
        # V11AB-pb1 — grasp reach gate at the manipulated geometry's capture state (pipeline.reach_at_capture).
        ag3s.reach_at_capture = True
        logging.warning("AG3S reach gate at the capture state (V11AB-pb1)")
    if ag3s.config.clustering.target_vacancy_release:   # T81
        c_ = ag3s.config.clustering
        logging.warning("AG3S T81 target vacancy release: ON — delta %.1f mm, empty >= %.2f, present <= %.2f, "
                        ">= %d judged points, <= %d samples, %d consecutive requests, re-pick near %.0f mm "
                        "(record manipulated.vacancy)", c_.target_vacancy_delta * 1000.0, c_.target_vacancy_p_empty,
                        c_.target_vacancy_p_present, c_.target_vacancy_min_points, c_.target_vacancy_samples,
                        c_.target_vacancy_frames, c_.target_vacancy_near * 1000.0)
    if ag3s.config.clustering.placed_no_seed_certify:
        # T46c A12 (W1) — 인증 규칙이 바뀐 서버다. 기록 (`subtask.placed_no_seed_certify`) 과 함께 크게.
        logging.warning("AG3S T46c W1 — placed_no_seed_certify = True: PLACED 뒤 home (gate on) 의 "
                        "no_seed frame 을 no_admissible 과 같은 조건으로 인증한다 (위반 행은 그대로 HOLD)")
    if held_free_observed_pad is not None:
        # T43 T fix 2 — the pre-grasp observation, freed at its place on every held frame.
        ag3s.held_free_observed_pad = float(held_free_observed_pad)
        logging.warning("AG3S held_free: + the manipulated object's last pre-grasp observation "
                        "(%.1f mm pad, at its place) on every held frame (T43 T fix 2)",
                        ag3s.held_free_observed_pad * 1000.0)
    if held_free_query_spheres:
        # SL10d -- the held frees also the spheres the solver is queried with (pipeline.held_free_query_spheres).
        ag3s.held_free_query_spheres = True
        logging.warning("AG3S held_free: + the spheres the solver is queried with this frame (SL10d)")
    if held_point_model is not None:
        # SL-GTTO17 (B) -- the TO's held query spheres = a shell of small spheres on the observed points.
        ag3s.held_point_model_m = float(held_point_model)
    if hand_voxel_carve:
        # SL16 HVC -- the fine TSDF's occupied voxels inside the hand's volume are freed (pipeline.hand_voxel_carve).
        ag3s.hand_voxel_carve = dict(hand_voxel_carve)
        if hand_voxel_carve["mode"] == "real_trail":   # RBY1-REAL RHT
            logging.warning("!!! RBY1-REAL hand trail carve: real hand now +%.0f mm freed; hand at the last %d requests +%.0f mm freed "
                            "where this frame has no point within %.0f mm; fine + coarse TSDF (not below the support plane, near the "
                            "destination, or inside the manipulated target) !!!",
                            1000.0 * hand_voxel_carve["current_grow_m"], hand_voxel_carve["history"],
                            1000.0 * hand_voxel_carve["trail_grow_m"], 1000.0 * hand_voxel_carve["support_m"])
        else:
            logging.warning("AG3S hand voxel carve: mode=%s, grow=%.1f mm (the hand's self-filter spheres; not below the support plane, "
                            "near the destination, or inside the manipulated target) (SL16 HVC)",
                            hand_voxel_carve["mode"], 1000.0 * (AG3S.HAND_CARVE_TRAIL_M if hand_voxel_carve["mode"] == "trail"
                                                                else float(hand_voxel_carve["radius_m"])))
    return ag3s


def load_static_geometry(spec: str, model_xml: str, *, links: str):
    """`--static-geometry` 를 도형 목록으로. `None` 이면 해석적 채널을 안 쓴다.

    **기본은 `none` 이다.** 켜는 것이 안전 방향(`min` 이라 답이 커질 수 없다)이지만, 어떤
    도형이 들어왔는지 모르는 채 제약이 조용히 늘어나는 것보다 명시적으로 켜는 편이 낫다 —
    감쇠(F20)를 기본 끔으로 둔 것과 같은 규약이다.

    `auto` 는 `--model-xml` 에서 뽑는다. 이 서버는 시뮬레이션을 돌리지 않고 로컬이 보낸 관측만
    보지만(`build_ag3s` 머리말), **정적 기하는 정의상 안 움직이므로** 시작 때 한 번 읽는 것이
    그 경고에 걸리지 않는다. 움직이는 것(자유물체·로봇)은 `from_mujoco` 가 버린다.
    """
    from AG3S.ag3s.fields import static_scene

    if not spec or spec == "none":
        logging.info("static geometry: 없음 — 격자 밖·미관측은 예전처럼 낙관적으로 답한다 (E4)")
        return None

    if spec == "auto":
        import mujoco

        mj_model = mujoco.MjModel.from_xml_path(str(pathlib.Path(model_xml).resolve()))
        shapes, stats = static_scene.from_mujoco(mj_model)
        logging.info("static geometry: auto from %s — %s", model_xml, stats.summary())
    else:
        shapes = static_scene.load(spec)
        logging.info("static geometry: %s — %d 도형", spec, len(shapes))

    if not shapes:
        raise ValueError(
            f"--static-geometry {spec} 가 도형을 하나도 내놓지 않았습니다. 켰다고 믿은 채 "
            "아무 효과가 없는 것이 가장 나쁜 결과이므로 여기서 멈춥니다")
    if links == "all":
        logging.warning(
            "--links all 과 정적 기하를 함께 켰습니다. 바닥 평면이 바퀴·베이스 구에 어떤 해로도 "
            "못 푸는 위반을 상수로 깝니다 (실측 base -342 mm, wheel -108 mm). 의도한 것이 "
            "아니면 --links gripper(기본) 나 arms 를 쓰십시오")
    for s in shapes:
        logging.debug("  static %s", getattr(s, "label", s))
    return shapes


def attention_extractor(alias: dict | None = None, cameras: Sequence[str] | None = None,
                        transform=None):
    """정책 응답에서 카메라별 attention 맵을 꺼내는 함수.

    **합성 attention 을 몰래 끼워넣지 않는다.** 정책이 `attention` 키를 실어 보내지 않으면 빈
    딕셔너리를 돌려주고, AG3S 는 target 없이 돈다 — 거리장이 target 복셀을 파내지 않아 제약이
    더 보수적이 되는, 안전한 방향의 실패다. 가짜 attention 을 채우면 이 서버가 실측
    파이프라인인 척하게 되고, 결과를 읽는 사람이 그것을 알 방법이 없다.

    SL5a — 다른 로봇의 주입 지점 (셋 다 None 이 기본 = 아래 RB-Y1 동작 그대로):
    `alias` 정책 카메라 이름 → wire 카메라 이름 (기본 `ALIAS`), `cameras` 이름 그대로 받는 wire
    카메라 (기본 `wire.DEFAULT_CAMERAS`), `transform(wire_camera, map) -> map` (기본 없음; Panda 는
    정책 이미지의 좌우 반전을 되돌린다, `AG3S/adapters/panda/attention.unmirror_grid`).
    """
    from AG3S.trajopt import wire

    #: 정책 입력 이름 → 로컬이 쓰는 MuJoCo 카메라 이름.
    ALIAS = {"cam_high": "zed_left",
             "cam_left_wrist": "wrist_cam_l",
             "cam_right_wrist": "wrist_cam_r"}
    if alias is not None:
        ALIAS = dict(alias)
    known = wire.DEFAULT_CAMERAS if cameras is None else tuple(cameras)

    def extract(_policy_obs, result):
        raw = result.get("attention")
        if not raw:
            return {}
        out = {ALIAS.get(k, k): v for k, v in raw.items()
               if k in ALIAS or k in known}
        if transform is None:
            return out
        return {cam: transform(cam, v) for cam, v in out.items()}

    return extract


def wire_reference_key() -> str:
    """로그에 찍을 **데이터** 키 이름. `wire` 에서 가져온다 — 문자열을 두 곳에 박으면 갈라진다.

    T9 부터 이 키는 선택 키가 아니다 (두 모드 모두 실린다). 그리고 **모드를 설명하는 문장에는
    쓰지 않는다** — 그 자리에 키 이름이 나오면 데이터가 다시 모드를 겸하기 시작한다.
    """
    from AG3S.trajopt import wire

    return wire.ACTIONS_REFERENCE


def wire_shadow_key() -> str:
    """로그에 찍을 **모드** 키 이름. `wire` 에서 가져온다 — 문자열을 두 곳에 박으면 갈라진다.

    `wire_reference_key()` 와 따로 있는 이유가 T9 의 요점이다: 예전에는 그 한 키가 데이터와
    모드를 겸했고, 그 겸직 때문에 closed loop 이 원본 청크를 실을 수 없었다.
    """
    from AG3S.trajopt import wire

    return wire.SHADOW


def build_parser() -> argparse.ArgumentParser:
    """CLI. `main()` 과 테스트가 **같은 parser** 를 본다.

    따로 만들면 "flag 를 안 주면 지금과 같다" 를 테스트가 확인할 수 없다 — 기본값이 갈리는
    순간 서버는 조용히 다른 설정으로 뜬다.
    """
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_run_dir_argument(ap)
    ap.add_argument("--config", required=True, help="openpi train config 이름")
    ap.add_argument("--checkpoint", required=True, help="체크포인트 디렉터리")
    ap.add_argument("--model-xml", required=True,
                    help="RB-Y1 씬 XML. 로봇 모델(자기 필터·제약)을 만드는 데만 쓴다")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--default-prompt", default=None)
    # SL5a — 로봇 주입. 기본 rby1 = 이 파일의 서버 그대로 (아래 main 이 한 줄로 갈라진다).
    ap.add_argument("--robot", choices=("rby1", "panda"), default="rby1",
                    help="rby1(기본) = 지금 서버. panda = LIBERO Panda (pi05_libero EE delta chunk): "
                         "AG3S/adapters/panda/server.py 가 Panda profile·chunk 변환·horizon/limits "
                         "override 로 같은 SafePolicy 를 띄운다 (SL5a)")
    ap.add_argument("--voxel", type=float, default=0.020, help="ESDF 복셀 크기 (m)")
    ap.add_argument("--range-max", type=float, default=2.0, help="점군 최대 거리 (m)")
    ap.add_argument("--links", choices=LINK_GROUPS, default=DEFAULT_LINKS,
                    help="거리장 충돌 제약을 걸 링크. **gripper(기본, T27 — 사용자 판정 2026-09-28)** "
                         "= 손바닥 둘 + 손가락 넷 (ee_left/ee_right, ee_finger_l1/l2/r1/r2): 팔뚝·"
                         "손목·몸통·반대팔은 제약에서 빠지고, 빠진 것은 무엇에 부딪혀도 아무도 "
                         "막지 않는다. arms = 양팔과 손끝 (T27 전 기본) · all = 전신 — 둘 다 시작 "
                         "로그가 크게 말한다. gripper_wrist (T46f A14) = gripper + 양손 손목 (link_*_arm_5 · "
                         "link_*_arm_6 · FT_sensor_*) — 손목은 MJCF collision mesh 의 보정 형상 (URDF arm_5 "
                         "capsule 대신) 으로 짓는다. 자기 필터 모델(전신)은 이 값과 무관하다")
    ap.add_argument("--exclude-links", nargs="+", default=(), metavar="LINK",
                    help="제약 모델에서 **뺄** link 이름. 예: --exclude-links "
                         "link_left_arm_5 link_right_arm_5. --links 가 고른 집합에서 뺀다. "
                         "자기 필터 모델은 손대지 않는다 (거기서 빼면 그 link 의 점이 장애물로 "
                         "샌다). **진단용이다** — 뺀 link 가 무엇에 부딪혀도 아무도 막지 "
                         "않는다. 제약 모델에 없는 이름을 주면 서버가 시작하지 않는다")
    ap.add_argument("--esdf-margin", type=float, default=0.05,
                    help="구 표면이 장애물에서 떨어져 있어야 하는 거리 (m). 제약은 "
                         "`d_esdf(p) - 구반지름 - 이 값 >= 0` 이므로, 구 반지름 81 mm 와 합치면 "
                         "중심에서 131 mm 자유공간을 요구한다 (T6d). **기본값은 안 바꿨다** — "
                         "이 flag 로 조절한다")
    ap.add_argument("--obstacle-margin", type=float, default=0.0, metavar="M",
                    help="T41 a — **target 이 아닌 장애물에만** 붙는 여유거리 (m). 기본 0 = 꺼짐 "
                         "(동작이 예전과 같다). 켜면 손 구 행 중 최근접 표면이 조작 대상(사과)도 "
                         "지지면(테이블·바닥)도 아닌 행만 `max(--esdf-margin, M)` 을 받는다. 쥔 "
                         "물체 행·target 행은 0 그대로. 질의 구는 키우지 않는다. 시험값 0.010")
    ap.add_argument("--target-volume-exempt", action="store_true",
                    help="T43 T step 2 — 최근접 표면점이 조작 대상의 carve-out 공 (target-free 계층이 "
                         "물체로 보는 부피) 안인 손 구 행은 target 행이다: --obstacle-margin 을 안 받고 "
                         "sweep 경로 행에서도 빠진다. 기본 off")
    ap.add_argument("--neighbour-contact-mm", type=float, default=None, metavar="MM",
                    help="IFG-NBC — 쥐기 전(latched · closing) 손바닥이 target 중심 150 mm 안이면, 쥐는 손의 손가락 구가 "
                         "target 120 mm 안에서 이웃 물체(target · 지지면 · 쥔 물체가 아닌 장애물)와 MM 까지 겹치는 것을 "
                         "허용한다 (가볍게 밀면서 잡기). 손바닥 · 팔 · 탁자 · 운반은 그대로. MM ≥ 0: 0 = 켜짐, 그 행의 요구가 "
                         "d − r ≥ 0 (겹침 허용 0 · 여유 0, T67 ③). 끄려면 flag 를 생략한다. 기본 off")
    ap.add_argument("--neighbour-palm-contact-mm", type=float, default=None, metavar="MM",
                    help="AG3S-CORE-EVAL-A6 — 쥐는 순간 (latch latched · closing, HELD 아님, 손바닥 site (left_ee · "
                         "right_ee) 가 target 중심 60 mm 안) 쥐는 손의 손바닥 구 (ee_<side> 손 몸체 구 + 손바닥 껍질 구) 가 target 120 mm 안에서 이웃 "
                         "장애물 (target · 지지면 · 쥔 물체 · 목적지 바구니가 아닌 것) 과 MM 까지 겹치는 것을 허용한다. "
                         "HSR6 ④ 로 거두지 않는다. 최종 구성 10. 기본 off")
    ap.add_argument("--grasp-corridor-allow", action="store_true",
                    help="T83 — grasp corridor carve: 쥐기 전 (latch held · placed 아님) 쥐는 손의 grasp corridor (두 손가락 "
                         "패드 안쪽 면 사이 − 3 mm, |y| ≤ pad 반폭 + 5 mm, 손가락 끝 앞 --grasp-corridor-ahead-mm 부터 손바닥 "
                         "면까지) 를 q_now 와 VLA 참조 chunk 계획 행마다 계산해 AG3S 에 넘긴다. q_now corridor 에 이번 frame "
                         "의 ATS target 점이 --grasp-corridor-min-target-points 개 이상이면 그 합집합 안의 장애물 seed 를 "
                         "미세 target-free 층 (쥐는 손 gripper 구가 읽는 층) 에서만 지우고 거리장을 만든다. 지지면 3 mm "
                         "안 · 아래 seed 는 남긴다. 다른 층 · TrajOpt 행은 그대로. 기본 off")
    ap.add_argument("--grasp-corridor-ahead-mm", type=float, default=None, metavar="MM",
                    help="T83 — corridor 를 손가락 끝 앞으로 늘리는 길이 (기본 60). --grasp-corridor-allow 와 함께")
    ap.add_argument("--grasp-corridor-min-target-points", type=int, default=None, metavar="K",
                    help="T83 — corridor 를 켜는 ATS target 점 수 하한 (기본 5). --grasp-corridor-allow 와 함께")
    ap.add_argument("--held-obstacle-margin", action="store_true",
                    help="T43 HM — 쥔 물체(사과) 행도 손 구 행과 같은 분류 · 여유를 받는다: 최근접 "
                         "표면이 장애물이면 max(그 행의 여유, --obstacle-margin). 지지면(테이블)은 늘 "
                         "제외 (T34 J1), 쥔 물체 자신의 잔상 (attach 때 비운 부피 + 2 voxel 안의 "
                         "표면) 도 제외, 목적지 규칙은 그대로 (겹치면 큰 값). --obstacle-margin M (> 0) "
                         "과 함께. 기본 off")
    # T44 I2 (A2) — begin
    ap.add_argument("--target-permission-strict", action="store_true",
                    help="T44 I2 — target 예외 (look-ahead tail drop · --obstacle-margin 면제 · sweep 경로 "
                         "행 제외) 를 target 에 닿아도 되는 link 의 행 (권한 행: exclude_authorized 의 "
                         "mask · exclude_all 의 exempt · relax 의 완화 마진 행) 에만 준다. AG3S 가 "
                         "ball_owned 로 지웠으면 target 판정은 공 대신 d_free − d_main > voxel. 기본 off")
    # T44 I2 (A2) — end
    # T44b A4 — begin
    ap.add_argument("--held-permission-parent-links", type=int, default=None, metavar="N",
                    help="T44 I2b — --target-permission-strict 에서 쥐고 있을 때 권한 행 = 쥔 손의 "
                         "contact link + gripper 위로 N 개 link (collision.held_permission_parent_links). "
                         "0 = gripper 만. 안 주면 config 기본 1")
    ap.add_argument("--attention-split-radius-mm", type=float, default=None, metavar="MM",
                    help="T44b A4 — attention split 의 재군집 반경 (clustering.attention_split_radius, "
                         "mm). 안 주면 config 기본 15 mm. T44M: 12 mm")
    ap.add_argument("--attention-split-ratio-source", choices=("normalized", "raw"), default=None,
                    help="T44b A4 — split ratio gate 가 읽는 attention. normalized (config 기본) = "
                         "정규화 attention, raw = 정규화 전 attention (AttentionPointCloud.raw_attention). "
                         "target 후보 선택은 둘 다 정규화 attention 질량")
    # T44b A4 — end
    # IFG-SPLIT — begin
    ap.add_argument("--attention-split-partition", action="store_true",
                    help="IFG-SPLIT — 재군집이 한 덩어리로 끝난 trigger cluster 를 attention 으로 가른다 "
                         "(clustering.attention_split_partition). 안 주면 꺼짐 = T31b 그대로")
    ap.add_argument("--split-supersedes-anchor", action="store_true",
                    help="IFG-SPLIT — 쥐기 전, split 의 target 조각이 merge 된 채 잡힌 anchor 를 대체한다 "
                         "(clustering.split_supersedes_anchor). 안 주면 꺼짐 = T30 F3b 그대로")
    # IFG-SPLIT — end
    ap.add_argument("--obstacle-margin-support", action="store_true",
                    help="T41 a — 지지면(테이블·바닥)에도 --obstacle-margin 을 건다. 기본은 "
                         "제외 (파지하려면 손가락이 테이블 가까이 가야 한다). ablation 용")
    ap.add_argument("--rest-start", action="store_true",
                    help="T41 b — 직전 청크가 통째로 HOLD 였으면 (exec_feedback n_exec=0, 로봇이 "
                         "q_now 에 정지) 그 청크의 TO 계획을 **정지에서 출발**시킨다: 모든 스텝을 "
                         "|Q_k − q_now| ≤ Σ_{i≤k} min(e0 + i·a_max·dt², v_max·dt) 로 묶는다. 기본 "
                         "꺼짐 = 예전 anchor (첫 스텝 |Q0 − q_now| ≤ v_max·dt = 10.8°) 그대로. "
                         "HOLD 가 아닌 청크는 켜도 바뀌지 않는다")
    ap.add_argument("--rest-start-tolerance", type=float, default=None, metavar="RAD",
                    help="T41 b — --rest-start 의 첫 스텝 문턱 e0 (rad, 관절 공통). 기본 = 관절마다 "
                         "a_max·dt² (0.040 rad = 2.29°, 정지에서 한 주기에 닿는 거리). 0 이면 "
                         "Q0 = q_now. v_max·dt 보다 크면 그 값에서 잘린다")
    ap.add_argument("--servo-model", action="store_true",
                    help="T43 Q (1) — TO 가 위치 servo 의 응답 (제어 대상 MJCF 의 kp · kv · damping · "
                         "armature 에서 유도, 속도는 exec_feedback 으로 추정) 으로 로봇이 **실제로 "
                         "지날 자세** 를 예측하고, 각 제어 행 끝의 예측 자세에 충돌 행을 더한다. "
                         "기본 꺼짐 = 예전 그대로 (명령 waypoint 만 검사)")
    ap.add_argument("--sweep-check", action="store_true",
                    help="T43 Q (2) — waypoint 사이 연속 충돌 검사. --servo-model 이 없으면 관절 공간 "
                         "보간, 있으면 servo 예측 경로의 sub-step. 질의 구가 검사 사이에 "
                         "--sweep-max-mm 이상 움직이지 않게 행마다 자른다. 기본 꺼짐")
    ap.add_argument("--sweep-max-mm", type=float, default=None, metavar="MM",
                    help="T43 Q — --sweep-check 의 검사 자세 사이 최대 이동 (mm). 기본 12 "
                         "(24 mm 막대의 절반)")
    ap.add_argument("--sweep-max-samples", type=int, default=None, metavar="N",
                    help="T43 Q — --sweep-check 의 제어 행당 조각 수 상한. 기본 16")
    ap.add_argument("--sweep-rows-per-step", type=int, default=None, metavar="N",
                    help="T43 Q — 중간 자세 행의 QP 예산 (제어 행마다). 기본 24. --servo-model 또는 "
                         "--sweep-check 와 함께만")
    ap.add_argument("--plan-horizon", default="execution",
                    metavar="execution|full|N",
                    help="최적화기가 **다듬는** 스텝 수. 기본 `execution` = 실행되는 창만 "
                         "(`horizon.execution_length`, 로컬의 OPEN_LOOP_HORIZON 과 같은 수) — "
                         "T6f 판정. 그 앞에는 32 였고, 그때 TO 는 회피를 실행되는 앞부분에 "
                         "몰고 접근을 버려지는 뒷부분으로 미뤘다 (실행 창 +89.86 mm, 50 스텝 "
                         "−17.61 mm, 사과 이동 0.0 mm). `full` 이나 숫자를 주면 그 동작으로 "
                         "되돌아간다 — 계획 지평이 길면 예지력이 생기지만 **미룰 자리도 생긴다**")
    # --- T43 TA: path shape (A · B · C), all default off --------------------------------
    ap.add_argument("--lookahead", default=None, choices=("off", "obstacles"),
                    help="T43 TA (A). `obstacles` = steps past execution_length are look-ahead only: "
                         "only obstacle rows (target · support plane · held remnant rows dropped), "
                         "same slack, never certified. Needs --plan-horizon N > execution_length "
                         "(e.g. 16). Default off")
    ap.add_argument("--lookahead-gate-mm", default=None, metavar="MM|always",
                    help="T43 TA (A) gate: use the tail only for a chunk whose reference comes within "
                         "MM (TO clearance d − r − margin) of an obstacle in the tail; otherwise the "
                         "chunk is solved exactly as without look-ahead. `always` = no gate. "
                         "Default 20. --lookahead obstacles only")
    ap.add_argument("--qp-eps", type=float, default=None, metavar="EPS",
                    help="T43 TA: OSQP eps_abs = eps_rel of every SQP subproblem (default "
                         "`QpConfig` 1e-3). With --lookahead the 16-step subproblem at 1e-3 can "
                         "return a step far from the subproblem's optimum that the merit still "
                         "accepts (offline V8: a 0.10 rad first step, palm 88 mm off the policy at "
                         "a grasp); 1e-4 removes it")
    ap.add_argument("--qp-backend", choices=("osqp", "osqp-cuda"), default="osqp",
                    help="AG3S-PRE-CORE-TO E3-a. TrajOpt QP 를 푸는 OSQP 의 algebra. osqp (기본) = 지금과 같은 CPU "
                         "OSQP. osqp-cuda = 같은 설정의 OSQP CUDA algebra (osqp-cu12 1.1.3, <checkout>/.cache/osqp-cu12 "
                         "또는 $AG3S_OSQP_CUDA_DIR) — 표준 풀이와 --to-multi-seed seed 풀이 모두. CUDA 풀이가 실패하면 "
                         "그 QP 를 CPU OSQP 로 다시 풀고 to.metrics.qp_backend 에 센다")
    # --- T43 TP: TO compute time, all default off ----------------------------------------
    ap.add_argument("--to-fast-eval", action="store_true",
                    help="T43 TP. Evaluate each thing once per solve: FK / ESDF-clearance memo, FK "
                         "through CasADi's zero-copy buffer, distance+label in one field pass, the QP "
                         "built once per solve (only the box rows re-evaluated). Bit-identical "
                         "output. Default off")
    ap.add_argument("--esdf-host-mirror", action="store_true",
                    help="T43 TP. Copy the GPU field's grids to host once per chunk and read them "
                         "there (same values; ~1.3 ms per chunk instead of a GPU round trip per "
                         "read). Default off")
    ap.add_argument("--blas-threads", type=int, default=1, metavar="N",
                    help="AG3S-PRE-CORE-TO D1. Every loaded OpenBLAS pool (numpy, scipy) runs N threads "
                         "(`trajopt/blas_threads.py`). Default 1: the 64-thread default cost the TrajOpt solve "
                         "~4x on this pod with bit-identical commands (P0-d). 0 = leave the library default")
    ap.add_argument("--profile-substages", action="store_true",
                    help="AG3S-GPU-STAGES M1. Time the parts inside scene reconstruction and target "
                         "grounding (`runtime/substage.py`) into profile_ms['sub.*']; GPU parts are "
                         "CUDA-synchronized, so stage wall times are not latency numbers. Results "
                         "unchanged. Default off")
    ap.add_argument("--qp-warm-iterate", action="store_true",
                    help="T43 TP. Warm-start the first QP of each solve at the current iterate "
                         "instead of the previous chunk's last solution. Default off")
    ap.add_argument("--qp-eps-after-first", type=float, default=None, metavar="EPS",
                    help="T43 TP. OSQP eps_abs = eps_rel for the 2nd and later QPs of a solve (the "
                         "first keeps --qp-eps). Default: every QP at --qp-eps")
    ap.add_argument("--qp-max-iter", type=int, default=None, metavar="N",
                    help="T43 TP. OSQP max_iter per QP (default `QpConfig.max_iter` = 4000)")
    ap.add_argument("--qp-accept-max-iter", action="store_true",
                    help="T43 TP. A QP stopped by --qp-max-iter returns its iterate as an "
                         "inaccurate solution (the merit test still decides) instead of failing. "
                         "Default off")
    ap.add_argument("--lookahead-stride", type=int, default=None, metavar="S",
                    help="T43 TP. Look-ahead tail rows (and field reads) on every S-th tail step "
                         "only (K+S-1, K+2S-1, …); the window keeps every row. Default 1. "
                         "--lookahead obstacles only")
    ap.add_argument("--sqp-warm-lookahead", action="store_true",
                    help="T43 TP. With --lookahead, seed the first iterate from the previous "
                         "chunk's plan shifted by execution_length (its tail = this window), as "
                         "sqp.warm_start does without look-ahead. Default off")
    ap.add_argument("--w-deflection-rate", type=float, default=None, metavar="W",
                    help="T43 TA (B). Weight on ‖ΔD‖², D = Q − Q_ref, inside the chunk and against "
                         "the last executed deflection. Default 0 (off)")
    ap.add_argument("--recovery-retreat", action="store_true",
                    help="IFG-REC — 쥐기 전 교착(충돌 HOLD 3 연속) 또는 빈 손 닫힘(닫는 중 손가락이 막히지 않고 멈춤 2 연속)이면 "
                         "그리퍼를 열고, 손바닥이 target 에서 12 cm 이상 떨어져 있던 가장 최근 자세로 관절 공간에서 후퇴(TrajOpt 통과)한 뒤 "
                         "정책에 다시 맡긴다. episode 당 최대 2 회. 기본 off")
    ap.add_argument("--grasp-anchor", type=float, default=None, metavar="W",
                    help="IFG-TOA — 잡을 지점 고정: 쥐기 전(latched · closing) 손바닥이 고정된 목표 반경 안이면, 손바닥 위치를 "
                         "정책 경로에 붙이고(평행 이동 대신 자세 변경으로 피하게) 닫는 행부터 손바닥을 목표에 둔다. W = 두 항의 "
                         "가중치 (m^-2, 예: 2000). 목표 = 정책 chunk 가 처음 닫기를 계획한 행의 손바닥 위치 (고정). 기본 off")
    ap.add_argument("--wrist-track-scale", type=float, default=None, metavar="S",
                    help="IFG-TOW — 쥐기 전(latched · closing) 손바닥이 target 중심 150 mm 안이면, 쥐는 팔의 4 · 5 · 6 번 관절 "
                         "추종 가중치에 S (0 < S < 1, 예: 0.1) 를 곱한다. 회피를 위치(앞쪽 관절) 대신 방향(손목)으로 먼저 "
                         "하게 한다. 허들 · 운반 구간은 균일 가중치. 기본 off")
    ap.add_argument("--grasp-anchor-radius-mm", type=float, default=None, metavar="MM",
                    help="IFG-TOA — --grasp-anchor (또는 --grasp-goal-box) 가 켜지는 손바닥–목표 거리 (기본 150 mm)")
    ap.add_argument("--grasp-anchor-path-weight", type=float, default=None, metavar="W",
                    help="AG3S-PRE-CORE-TO E1-C — --grasp-anchor 의 손바닥 경로 추종 항 가중치만 따로 준다 (m^-2). 0 = 경로 "
                         "추종 항을 빼고 목표 항(닫는 행부터 3 행)만 둔다. 안 주면 --grasp-anchor W 와 같다 (IFG-TOA 그대로). "
                         "--grasp-anchor 와 함께만")
    ap.add_argument("--grasp-goal-box", type=float, default=None, metavar="MM",
                    help="AG3S-PRE-CORE-TO E1-B — --grasp-anchor 와 같은 gate · 같은 고정 목표에서, 손바닥 비용 없이 닫는 행부터 "
                         "3 행의 손바닥 위치를 축마다 목표 ± MM 상자 제약으로 QP 에 넣는다 (SQP 반복마다 선형화). 상자 slack 가중치 "
                         "= 충돌 slack 의 1/10 (충돌이 먼저). 침범이 남으면 IFG-TOA3 의 안전 우선 대체 풀이. --grasp-anchor 와 "
                         "함께 쓰지 않는다. 기본 off")
    ap.add_argument("--grasp-goal-window", default="close", choices=("close", "widen"),
                    help="AG3S-PRE-CORE-TO-GGW — 쥐기 목표 항의 목표 행. close (기본) = 지금 그대로: 정책 chunk 의 닫는 행 c 부터 "
                         "3 행, 0 < c < H 일 때만 (H = 실제로 최적화하는 구간, look-ahead 16 또는 실행 창 8). widen = 같은 "
                         "anchor 가 켜진 chunk (latched · closing, 손바닥이 목표 반경 안) 에서 c 가 없거나 c >= H 이면 구간의 "
                         "마지막 3 행, c = 0 (닫힌 채 시작) 이면 처음 3 행에도 목표를 둔다. held 부터는 지금처럼 꺼진다. "
                         "--grasp-anchor 또는 --grasp-goal-box 와 함께만")
    ap.add_argument("--continuity-after-grasp", action="store_true",
                    help="AG3S-PRE-CORE-TO-GGW — 연속성 항 (직전 chunk 겹침, w_continuity) 을 쥐기 전 (latch searching · "
                         "latched · closing) chunk 에서는 빼고 쥔 뒤 (held 부터: 들기 · 운반 · 놓기 · 돌아오기) 만 쓴다. "
                         "--deflection-rate-after-grasp 와 같은 단계 판정. 꺼진 이유는 to.metrics.continuity_off_by "
                         "(\"before_grasp: …\"). w_continuity > 0 일 때만. 기본 off")
    ap.add_argument("--geo-grasp", action="store_true",
                    help="AG3S-GEO-GRASP (B1) — 관측 점군의 마주 보는 접촉점 쌍으로 만든 6D grasp 후보(최대 8개, 그리퍼 상자 충돌 · "
                         "IK 검사)를 작업 상태가 하나로 유지하고, 쥐기 전 chunk 에서 손 위치 · 방향 목표로 TO 에 넣는다 (VLA 가 닫기를 "
                         "계획하면 닫는 행부터 grasp 자세, 접근 중 15 cm 안이면 마지막 행에 사전 접근 자세, closing 중 1-3 행 유지). "
                         "계획된 손이 허용 범위 밖이면 닫기를 미루고, 시간 초과 · 목표 상실 시 안전 정지(실패 기록). 기본 off")
    ap.add_argument("--geo-grasp-selection", choices=("vla", "geometric"), default=None,
                    help="AG3S-GEO-GRASP — 후보 순서: vla (VLA 닫기 자세에 가까운 것, 기본) · geometric (접촉 정렬 품질 우선)")
    ap.add_argument("--geo-grasp-mu", type=float, default=None, metavar="MU",
                    help="AG3S-GEO-GRASP — 가정 마찰 계수 (기본 0.8, 원뿔 38.7 deg; 생성은 5 deg 좁게)")
    ap.add_argument("--geo-w-pos", type=float, default=None, metavar="W", help="AG3S-GEO-GRASP — 위치 목표 가중치 (m^-2, 기본 2000)")
    ap.add_argument("--geo-w-rot", type=float, default=None, metavar="W", help="AG3S-GEO-GRASP — 회전 목표 가중치 (rad^-2, 기본 5)")
    ap.add_argument("--geo-track-scale", type=float, default=None, metavar="S",
                    help="AG3S-GEO-GRASP B2 — 목표가 켜진 chunk 에서 쥐는 팔 관절 추종 가중치에 S 를 곱한다 (예 0.25); held 뒤 "
                         "--geo-carry-requests 요청에 걸쳐 1 로 복원. --geo-grasp 와 함께만")
    ap.add_argument("--geo-continuity-off", action="store_true",
                    help="AG3S-GEO-GRASP B2 — 목표가 켜진 chunk 에서 연속성 항을 끈다. --geo-grasp 와 함께만")
    ap.add_argument("--geo-carry-requests", type=int, default=None, metavar="N", help="AG3S-GEO-GRASP B2 — 복원 요청 수 (기본 3)")
    ap.add_argument("--geo-close-gate", choices=("selected", "valid-pose"), default=None,
                    help="AG3S-GEO-GRASP — 닫기 gate 기준: selected (선택한 grasp 허용 범위 안, 기본) · valid-pose (그것이거나, "
                         "계획된 닫기 자세 자체가 관측 표면에서 마주 보는 접촉 · 충돌 없음이면 닫음)")
    ap.add_argument("--geo-goal-mode", choices=("redirect", "correct"), default=None,
                    help="AG3S-GEO-GRASP — redirect (사전 접근으로 이끌고 선택 grasp로 닫기, 기본) · correct (접근 목표 없음; VLA 가 "
                         "닫기를 계획한 chunk 에서 그 닫기 자세 40 mm / 20 deg 안의 유효 grasp 로만 보정)")
    ap.add_argument("--geo-correct-mm", type=float, default=None, metavar="MM", help="AG3S-GEO-GRASP correct — 보정 반경 (기본 40)")
    ap.add_argument("--geo-correct-deg", type=float, default=None, metavar="DEG", help="AG3S-GEO-GRASP correct — 보정 각 (기본 20)")
    ap.add_argument("--geo-correct-max-offset", type=float, default=None, metavar="RHO",
                    help="AG3S-GEO-GRASP correct — 보정 grasp 의 접촉선이 관측 구 중심에서 RHO x 반지름 안을 지날 때만 보정 (기본 0 = 끔)")
    ap.add_argument("--geo-wrist-check", action="store_true",
                    help="AG3S-GEO-GRASP §3g — 손목(link arm_6 + 힘/토크 센서 몸체, MJCF 충돌 mesh 격자)을 손 상자와 같은 자리에서 "
                         "장애물 점과 검사. --geo-grasp 와 함께만")
    ap.add_argument("--geo-arm-check", action="store_true",
                    help="AG3S-GEO-GRASP §3g — 후보 IK 해(grasp · pre-grasp)에서 팔 link 0-5 (MJCF 충돌 mesh 격자)를 장애물 점과 "
                         "검사해 겹치면 버림. --geo-grasp 와 함께만")
    ap.add_argument("--geo-obstacle-memory", action="store_true",
                    help="AG3S-GEO-GRASP §3g — grasp 검사의 장애물 = 에피소드 동안 누적한 장면 점(타겟 제외, 5 mm voxel). "
                         "--geo-grasp 와 함께만")
    ap.add_argument("--geo-obstacle-source", choices=("points", "field"), default=None,
                    help="AG3S-GEO-GRASP §3j — grasp 검사(손 상자 · 손목 · 팔)가 장애물을 읽는 곳: points (장면 점 · 누적 점, 기본) · "
                         "field (이 요청 TO 거리장의 타겟 제외 층). --geo-grasp 와 함께만")
    ap.add_argument("--geo-time-budget-ms", type=float, default=None, metavar="MS",
                    help="AG3S-GEO-GRASP §3i — 전체 후보 생성 1회의 시간 상한 (기본 150, 0 = 상한 없음). --geo-grasp 와 함께만")
    ap.add_argument("--geo-close-timeout", type=int, default=None, metavar="N",
                    help="AG3S-GEO-GRASP — 닫기를 미룬 요청이 N 을 넘으면 안전 정지 (기본 8)")
    ap.add_argument("--geo-close-tol-mm", type=float, default=None, metavar="MM", help="AG3S-GEO-GRASP — 닫기 허용 위치 오차 (기본 10)")
    ap.add_argument("--geo-close-tol-deg", type=float, default=None, metavar="DEG", help="AG3S-GEO-GRASP — 닫기 허용 회전 오차 (기본 15)")
    ap.add_argument("--grasp-set-to", action="store_true",
                    help="T72 — 충돌 고려 기하 grasp 후보 집합 (관측 점 접촉 · 마찰 0.8 · 최대 8 · IK · 손 상자 점 검사 + TrajOpt 와 "
                         "같은 손 · 손가락 구 거리장 검사) 에서 grasp quality 와 VLA 쥐기 의도와의 차이로 고른 grasp 를, A6 창 "
                         "(latched · closing, 손바닥 site 60 mm) 안에서 닫는 행부터 3 행의 축별 ±5 mm 도달 상자 (slack = w_slack) "
                         "+ 회전 항 (무게 5) 으로 TrajOpt 에 넣는다. HSR6 ④ 로 거두지 않는다. 고정값은 config cost.grasp_set_*. "
                         "--grasp-anchor · --grasp-goal-box · --geo-grasp 와 함께 줄 수 없다. 기본 off")
    ap.add_argument("--grasp-set-track-scale", type=float, default=None, metavar="S",
                    help="T72 1단계 — grasp 후보 도달 상자가 켜진 요청에서 쥐는 팔 관절의 VLA 추종 무게를 S 배 (0 < S ≤ 1). "
                         "--grasp-set-to 와 함께만. 기본 1 (그대로)")
    ap.add_argument("--grasp-set-full-horizon", action="store_true",
                    help="T72b ① — 도달 상자가 켜진 요청은 look-ahead gate 를 열어 계획 16 행 전체를 푼다. --grasp-set-to 와 함께만. 기본 off")
    ap.add_argument("--grasp-set-field-only", action="store_true",
                    help="T72b ② — 후보 충돌 검사를 TrajOpt 거리장 (손 · 손가락 구, grasp · pre-grasp) 으로만 한다 (생성기의 장면 점 "
                         "손 상자 검사를 끈다. target 관통 검사는 그대로). --grasp-set-to 와 함께만. 기본 off")
    ap.add_argument("--grasp-set-gate-mm", type=float, default=None, metavar="MM",
                    help="T72b ③ — 작동 창 (손바닥 site–target 중심, mm). --grasp-set-to 와 함께만. 기본 60")
    ap.add_argument("--grasp-set-budget-ms", type=float, default=None, metavar="MS",
                    help="T72b ④ — 후보 생성 시간 예산 (ms). --grasp-set-to 와 함께만. 기본 150")
    # AG3S-CORE-EVAL-HSR6 — the 6-phase probe (T64) on the serving kv_L4 feature; four default-off uses (task §2).
    ap.add_argument("--hsr6-attach-assist", action="store_true",
                    help="AG3S-CORE-EVAL-HSR6 ① — 닫힘 시도(CLOSING)의 attach = strong 파지 확인 ∨ (HSR6 ∈ {lift, transport, "
                         "placement} ∧ closed ∧ blocked) (T64 Part C). AG3S.attach 의 reach 관문은 그대로. 기본 off")
    ap.add_argument("--hsr6-held-gate", action="store_true",
                    help="AG3S-CORE-EVAL-HSR6 ② — 쥔 물체 허용 (held-body cover 의 지지면 (탁자 · 바구니 바닥) 들어올림) 을 "
                         "HSR6 ∉ {approach, retreat} (label 있음) ∧ (blocked ∨ latch HELD) 일 때 준다 (AG3S-CORE-EVAL-A6 §3 "
                         "수정: HSR6 = grasp ∧ HELD 면 유지). 아니면 들어올리지 않은 몸통 구. 허용이 줄기만 한다. "
                         "--held-body-cover 와 함께만. 기본 off")
    ap.add_argument("--hsr6-target-exempt", action="store_true",
                    help="AG3S-CORE-EVAL-HSR6 ③ — HSR6 = retreat 이고 쥔 것이 없으면 target 권한 (target 없는 거리장 · 권한 link "
                         "target 마진 · target 판정) 을 모두 거둔다: 놓은 사과도 장애물. approach · grasp · lift · transport · "
                         "placement 는 지금 규칙. 기본 off")
    ap.add_argument("--hsr6-objective", action="store_true",
                    help="AG3S-CORE-EVAL-HSR6 ④ — 손가락 이웃 접촉 허용 (--neighbour-contact-mm) 과 닫는 행 목표 (A4 "
                         "--grasp-anchor · G1 --geo-grasp) 를 지금 규칙 ∧ HSR6 = grasp 일 때만 준다. 기본 off")
    ap.add_argument("--hsr6-placement-contact", action="store_true",
                    help="SL6-H (HSR6 ⑤) — HSR6 = placement ∧ (latch HELD ∨ (CLOSING ∧ closed ∧ blocked)) 이고 쥔 물체가 "
                         "attach 되어 있으면, 쥔 물체의 질의 구 행만 그 아래 표면 (지지면 · 발자국 아래 물체, 예: plate) 에 "
                         "막히지 않는다 (거리장 기울기가 위로 45° 안 ∧ 최근접 표면점이 쥔 물체 xy 발자국 안). 손 · 손가락 · 팔 행과 "
                         "옆 · 위 표면은 그대로. 기본 off")
    ap.add_argument("--hsr6-placement-contact-lift", action="store_true",
                    help="SL10e (benchmark branch, Panda) — --hsr6-placement-contact (⑤) 의 단계 조건을 'HSR6 = placement' 에서 "
                         "'placement ∨ lift' 로 넓힌다 (latch 조건 · 기하 조건은 그대로, transport 는 넣지 않는다). 기록 "
                         "hsr6.detail.placement_contact.phase_rule. --hsr6-placement-contact 와 함께만. RB-Y1 서버는 거절. 기본 off")
    ap.add_argument("--hsr6-objective-scope", choices=("all", "nbc"), default="all",
                    help="SL6-A A9 — --hsr6-objective 가 거두는 범위. all (기본, AG3S-CORE-EVAL-HSR6 그대로) = 손가락 이웃 접촉 "
                         "허용 · A4 · G1 닫는 행 목표 모두 HSR6 = grasp 일 때만. nbc = 손가락 이웃 접촉 허용에만 적용하고 A4 · "
                         "G1 목표는 막지 않는다 (막혔을 요청은 hsr6.detail.objective.<a4|g1>_kept_by_scope 로 기록)")
    ap.add_argument("--hsr6-objective-window", action="store_true",
                    help="T67 ② — --hsr6-objective 가 손가락 이웃 허용 · A4 · G1 을 허락하는 조건을 'HSR6 = grasp' 에서 "
                         "'HSR6 = grasp, 또는 HSR6 = approach ∧ latch latched · closing ∧ 쥐는 손 손바닥 site (left_ee · "
                         "right_ee) 가 target 중심 60 mm 안 (A6 와 같은 창)' 으로 넓힌다. 기록 hsr6.detail.objective.window. "
                         "--hsr6-objective 와 함께만. 기본 off")
    ap.add_argument("--support-surface-offset-mm", type=float, default=None, metavar="B",
                    help="T67 ① — TrajOpt 가 지지면 (탁자 · 바닥) 으로 분류한 로봇 행에서, 정밀 계층 (esdf 5 mm · "
                         "target-free 5 mm) 이 답한 거리에 B mm 를 더한다 (기울기 그대로). 장애물 · target · 쥔 물체 행과 "
                         "거친 계층 (2 cm) 은 그대로. B > 0, --obstacle-margin M (> 0) 과 함께, --obstacle-margin-support "
                         "와는 함께 못 준다. 기록 to.metrics.support_surface_offset. 최종 실험값 4. 기본 off")
    ap.add_argument("--hsr6-probe", default=None, metavar="NPZ",
                    help="AG3S-CORE-EVAL-HSR6 — 6 단계 probe (안 주면 동봉 AG3S/ag3s/asset/subtask_probe/hsr6_t64_kv_L4.npz "
                         "= T64 partA probe_6.npz). --hsr6-* 와 함께만")
    # T82 — the 5-stage HSR (T77 hidden layer 4) in serving; default off.
    ap.add_argument("--hsr5", nargs="?", const="default", default=None, metavar="NPZ",
                    help="T82 — 5 단계 HSR (접근 · 쥐기 · 운반 · 놓기 · 물러남; T77 VLM hidden layer 4 [카메라 3 평균 · 마지막 "
                         "유효 token], 같은 noun prefix pass 에서 return_hidden 을 그 pass 에만 켬). NPZ 를 안 주면 동봉 "
                         "AG3S/ag3s/asset/subtask_probe/hsr5_t77_h4_img3_last.npz. 켜면 요청마다 raw argmax 로: 새 조작 대상 "
                         "gate (접근 · 쥐기 → pick, 운반 · 놓기 → place, 물러남 → home), --hsr6-* 네 규칙의 단계 (운반 → "
                         "transport, 놓기 → placement), --deflection-rate-after-grasp · --continuity-after-grasp (운반 · 놓기 · "
                         "물러남에서 켬), 그리고 closing 풀기 (latch closing ∧ 단계 ∉ {운반, 놓기} ∧ 실행 gripper 명령 ≥ "
                         "닫힘 문턱 0.85 가 연속 2 요청 → latched). 예측 없음 = 지금 규칙의 label 없음. noun attention source "
                         "(--attention-source noun_target:…) 와 함께만. 기본 off")
    # --- T85 — begin
    ap.add_argument("--hsr-gt-stage", action="store_true",
                    help="T85 (분석용 · 시스템 규칙 아님) — 5 단계 (접근 · 쥐기 · 운반 · 놓기 · 물러남) 를 분류기 대신 client 가 "
                         "요청마다 보내는 MuJoCo 정답 단계로 정한다 (client 는 --safe-gt-stage). 그 뒤는 --hsr5 와 같은 코드: "
                         "새 조작 대상 gate · --hsr6-* 네 규칙의 단계 · --deflection-rate/continuity-after-grasp · closing 풀기. "
                         "HSR6 · HSR5 probe 는 읽지 않는다. 기록 summary_json.hsr5 (probe=gt, stage_source=gt). "
                         "--hsr6-* 중 하나 이상과 함께만, --hsr5 와는 함께 못 준다. 기본 off")
    # --- T85 — end
    ap.add_argument("--deflection-rate-after-grasp", action="store_true",
                    help="IFG-TOB — --w-deflection-rate 항을 쥐기 전(latch searching · latched · closing) chunk 에서는 "
                         "빼고 쥔 뒤(held 부터)만 쓴다. 접근 중 회피 꺾임이 다음 chunk 로 이어져 정지한 target 의 "
                         "잡는 지점이 밀리는 것을 막는다. --w-deflection-rate > 0 과 함께만. 기본 off")
    ap.add_argument("--servo-accel", default=None, choices=("off", "strict", "relaxed"),
                    help="T43 TA (C). Bound on the command second difference incl. the chunk "
                         "boundary, a_C = ε·ωn²·Δt²/(2ζ²−1) from the MJCF servo constants. `relaxed` "
                         "= never sharper than max(a_C, the policy's own). Default off")
    ap.add_argument("--servo-accel-tolerance-deg", type=float, default=None, metavar="DEG",
                    help="T43 TA (C) ε, the shape error allowed per joint (default 1°). "
                         "--servo-accel only")
    ap.add_argument("--servo-accel-weight", type=float, default=None, metavar="W",
                    help="T43 TA (C) slack weight relative to w_slack (default 0.01). --servo-accel only")
    ap.add_argument("--sphere-spacing", type=float, default=None, metavar="S",
                    help="제약 모델의 구 간격 (capsule 반지름 단위, 기본 1.0). 낮추면 구가 "
                         "촘촘해지고 팽창이 줄어 반지름이 **내려간다** — 덮개를 잃지 않는 쪽의 "
                         "손잡이다. `--max-spheres-per-capsule` 이 먼저 걸리므로 (RB-Y1 팔뚝은 "
                         "0.48 에서 8 개에 닿는다) 둘을 같이 준다. 자기 필터 모델은 안 바뀐다")
    ap.add_argument("--max-spheres-per-capsule", type=int, default=None, metavar="N",
                    help="capsule 하나가 가질 수 있는 구 수의 상한 (기본 8). 올리면 "
                         "`--sphere-spacing` 이 실제로 듣는다. 제약 행 수가 함께 늘어난다")
    ap.add_argument("--capsule-radius-scale", type=float, default=None, metavar="F",
                    help="제약 모델 capsule 반지름의 배율 (기본 1.0 = URDF 그대로). 1 보다 "
                         "작으면 구가 URDF capsule 을 **덮지 못하고**, 그 사실을 시작 로그에 "
                         "크게 찍는다. RB-Y1 `link_*_arm_5` 는 URDF 75 mm 인데 MJCF mesh "
                         "실측은 65.4~68.4 mm 다 — 그 차이만큼은 근사에서 온 살이다")
    ap.add_argument("--capsule-radius-scale-link", nargs="+", default=(), metavar="LINK=F",
                    help="**link 별** capsule 반지름 배율 (T7b). --capsule-radius-scale 는 팔 "
                         "전체에 걸리므로 손가락을 얇게 하면 팔뚝·반대팔도 같이 얇아진다 — 그 "
                         "굵기가 필요한 부분이 바로 거기다. 예: --capsule-radius-scale-link "
                         "gripper=0.35. 키는 link 이름이거나 --links 의 집합 이름(arms·gripper)"
                         "이고, 집합 이름을 허용하는 것이 손가락 넷을 손으로 적는 오타 위험을 "
                         "없애기 위한 것이다. 없는 이름이면 서버가 시작하지 않는다. 이름을 안 "
                         "적은 link 는 --capsule-radius-scale 값을 그대로 쓴다")
    ap.add_argument("--capsule-extent-link", nargs="+", default=(), metavar="LINK=Z",
                    help="**link 별 capsule 절단** (T8b). 단위는 미터이고, LINK=Z 는 link "
                         "frame 에서 z 이상만 남긴다 (RB-Y1 팔의 원위 방향이 −z 이므로 곧 원위 "
                         "절단면이다). LINK=Zmin:Zmax 로 구간을 줄 수도 있다. 예: "
                         "--capsule-extent-link link_left_arm_5=-0.10. 그 capsule 은 URDF 에서 "
                         "r 75 mm · L 250 mm 이고 축이 z ∈ [−0.225, +0.025] 라, 손목(0.0)·"
                         "FT sensor(−0.1087)·손바닥(−0.1548)·그리퍼 뿌리(−0.2278)를 **하나가 "
                         "통째로 삼킨다**. 자르면 그 구간에 구가 없어지므로 "
                         "`--links` 가 손바닥(ee_left/ee_right)을 포함하는지 확인하라 — "
                         "기본 집합은 포함한다. 굵기 배율과 **함께** 걸 수 있고 그것이 정상이다 "
                         "(자르기만 하면 잘린 끝의 구가 여전히 자기 반지름만큼 부푼다). 없는 "
                         "이름·capsule 없는 link·mm 로 적은 값은 서버가 시작하지 않는다")
    ap.add_argument("--no-collision", action="store_true",
                    help="**충돌 제약 행만 끈다** (사용자 ablation, T15). TO 는 그대로 돈다 — "
                         "추적·jerk(w_smooth)·연속성·limit·SQP·trust region 전부. `--no-safe` 와 "
                         "**다르다**: 그쪽은 TO 를 아예 안 돌려 정책 청크가 그대로 나간다. "
                         "판정하려는 것은 '충돌을 다 빼도 못 잡으면 궤적최적화의 문제인가' 이고, "
                         "`--w-smooth 0` 과 함께 주면 최적해가 **reference 그 자체**여야 한다 — "
                         "아니면 optimizer 자체(SQP 수렴·limit)의 문제다. "
                         "**이 설정에서는 로봇이 무엇에 부딪혀도 아무도 막지 않는다.** "
                         "여유거리 측정은 계속 돌아가므로 max_violation_m 은 참값이고, 충돌이 "
                         "꺼졌다는 사실이 notes 와 기록에 실린다")
    ap.add_argument("--no-limits", action="store_true",
                    help="**TO 에서 joint limit 행을 뺀다** (T27 진단). joint position box · 스텝 사이 "
                         "속도 · 가속도 행이 없어진다. **남는 것**: SQP trust region 과 첫 스텝 "
                         "anchor (|Q0 − q_now| ≤ v_max·dt — 로봇이 지금 있는 곳에서 계획을 시작하게 "
                         "하는 장치). 추적 항만 두면 (`--w-smooth 0 --w-continuity 0`) 최적해가 "
                         "reference 그 자체다 — reference 가 anchor 를 넘지 않는 한. 기록의 "
                         "limit_overshoot 는 로봇 자신의 한계로 계속 잰다")
    # --- joint limit 출처 · SQP 예산 (T31) -----------------------------------------------
    ap.add_argument("--limits-source", choices=("model_xml", "urdf", "config"),
                    default="model_xml",
                    help="TO 의 joint **position** 범위를 어디서 읽나 (T31 G1). model_xml(기본) = "
                         "--model-xml 의 jnt_range (시뮬레이터가 쓰는 범위, actuator ctrlrange 와 "
                         "대조) — 정책이 학습된 로봇이다. urdf = T31 전 동작 (URDF <limit>; arm_6 "
                         "±2.705 로 MJCF ±2.967 보다 좁다). config = --joint-ranges 파일의 표 (실기). "
                         "속도·가속도 한계는 셋 모두 URDF 다 (MJCF 에 없다). 시작 로그에 관절별 "
                         "URDF 대 사용값 표가 찍힌다")
    ap.add_argument("--joint-ranges", default=None, metavar="FILE",
                    help="--limits-source config 의 표: YAML/JSON {joint_name: [lower, upper]} (rad). "
                         "TO 가 움직이는 관절은 전부 적어야 한다")
    ap.add_argument("--sqp-min-iterations", type=int, default=None, metavar="N",
                    help="벽시계 예산이 걸리기 전에 **반드시** 도는 SQP 반복 수 (T31 G2; 기본 "
                         "`SqpConfig.min_iterations` = 3 = max_iterations). 1 = T31 전 동작 (첫 반복 뒤 곧바로 예산 "
                         "검사). 실기처럼 제어 루프가 TO 를 기다리지 않는 곳에서는 1 로 둔다")
    ap.add_argument("--sqp-max-iterations", type=int, default=None, metavar="N",
                    help="SQP 반복 상한 (기본 `SqpConfig.max_iterations`)")
    ap.add_argument("--sqp-time-budget-ms", type=float, default=None, metavar="MS",
                    help="min 반복 뒤의 벽시계 예산 (기본 `SqpConfig.time_budget_ms`)")
    ap.add_argument("--to-multi-seed", type=int, default=0, metavar="N",
                    help="AG3S-PRE-CORE-TO E2 — multi-seed TrajOpt. 0 (기본) = 꺼짐. N > 0: 표준 풀이가 침범을 "
                         "safety.violation_tolerance 안으로 못 푼 chunk 에서만, 같은 SQP 를 N 개의 다른 시작점(정책 계획 · "
                         "제자리 · 장애물 반대쪽과 그 수직 두 방향으로 손바닥 5 / 10 cm 우회 · 관절 noise σ 0.02 / 0.05 rad)"
                         "에서 다시 풀고 최대 침범 → 목표 오차 → 관절 경로 길이 → 가속도 제곱합 순으로 하나를 고른다 (표준 "
                         "풀이도 후보, 같으면 표준). 기록 to.metrics.multi_seed. chunk 시간이 seed 수만큼 는다")
    ap.add_argument("--to-action-box", action="store_true",
                    help="SL10 §2.2 — Panda 만. TrajOpt QP 에 행마다 선형 부등식을 넣어, 변환 C 가 돌려줄 OSC action "
                         "(a + (Dy_k - alpha Dy_{k-1})/beta/scale, 위치·회전 성분별) 이 [-1 + margin, 1 - margin] 안에 들게 "
                         "한다 (Dy 는 EE Jacobian 으로 선형화; 상수는 osc_response_fit.json). 기본 꺼짐 = 서버·기록 그대로. "
                         "RB-Y1 서버는 거절한다. --to-multi-seed · --to-gpu-seeds · look-ahead gate 와 함께 쓸 수 없다. "
                         "기록 to.action_box = {on, n_rows, active_rows, max_pred_abs_action}")
    ap.add_argument("--response-model", choices=("robosuite141", "libero_safety_fork", "libero_safety_fork_native"), default="robosuite141",
                    help="SL11 — Panda 만. 변환 C (정 · 역) 가 쓰는 컨트롤러 지연 모델 y_t = alpha y_{t-1} + beta x_t. "
                         "robosuite141 (기본) = osc_response_fit.json (LIBERO env), 지금 그대로. libero_safety_fork = "
                         "osc_response_fit_libero_safety_fork.json (LIBERO-Safety fork OSC, VLA 단독 기록에서 맞춤; beta 는 "
                         "client 의 libero_to_safety 축척을 넣은 LIBERO-scale 값). LIBERO-Safety client + action_adapter "
                         "libero_to_safety 에서만 쓴다 (client 요청 panda/action_adapter 가 다르면 서버가 거절). "
                         "libero_safety_fork_native (SL-LS1) = 같은 fit 의 fork 단위 값, 공식 pi05_libero_safety checkpoint 용: "
                         "policy action 을 내부 단위 (a / (0.03125, 0.125)) 로 바꿔 계산하고 client 의 action_adapter "
                         "fork_native_unit 이 되돌린다. "
                         "RB-Y1 서버는 거절한다")
    ap.add_argument("--to-action-box-margin", type=float, default=None, metavar="M",
                    help="SL10 §2.2 — --to-action-box 의 여유 (action 단위, 기본 0.05, 0 <= M < 1). --to-action-box 가 필요하다")
    ap.add_argument("--to-gpu-seeds", choices=("off", "curobo"), default="off",
                    help="AG3S-PRE-CORE-TO E3-b — --to-multi-seed N 의 seed 를 GPU 에서 한꺼번에 푼다. off (기본) = E2 그대로 "
                         "(seed 마다 CPU SQP). curobo: 같은 N 개 seed 를 cuRobo L-BFGS 한 batch 로 최적화 (관절 VLA 추종 "
                         "w_track · smoothness · 관절 한계 · 우리 거리장을 cuRobo world 로 한 충돌 · 앵커가 있으면 목표), 결과마다 "
                         "우리 전체 해상도 검사로 다시 재고 E2 의 규칙으로 고른다 (표준 풀이는 후보 0). 기록 "
                         "to.metrics.multi_seed.backend · gpu. --to-multi-seed N > 0 이 필요하다")
    ap.add_argument("--to-gpu-seeds-check", choices=("all", "first-pass"), default="all",
                    help="AG3S-PRE-CORE-TO E3-b — GPU 결과 중 몇 개를 우리 전체 해상도 검사로 다시 잴지. all (기본) = N 개 "
                         "모두 (E3-b 측정 그대로). first-pass: E2 의 고르는 순서 (목표 오차 → 정책 이탈 → 번호, 둘 다 검사 "
                         "없이 계산) 로 검사하다 처음 침범을 푼 결과에서 멈춘다 — 고르는 결과는 all 과 같고, 해소 결과가 없으면 "
                         "나머지를 모두 검사한다. 기록 to.metrics.multi_seed.gpu.first_pass. --to-gpu-seeds curobo 가 필요하다")
    # --- T88 — begin ---
    ap.add_argument("--passthrough-when-clear", action="store_true",
                    help="T88 — 충돌이 없으면 VLA chunk 를 그대로 낸다. 꺼짐 (기본) = 모든 chunk 를 최적화 (예전 그대로). 켜면: "
                         "VLA reference 자체의 충돌 위반 (lookahead 이면 실행 구간, 아니면 chunk 전체) 이 0 이하이고 관절 한계 "
                         "초과가 없으면 최적화 없이 reference 를 그대로 낸다 (gripper 열 포함). 위반이 있으면 지금과 같은 최적화. "
                         "기록 to.metrics.passthrough_clear = {applied, reference_violation_m, reason}. TO 가 있어야 한다")
    # --- T88 — end ---
    ap.add_argument("--violation-tolerance-mm", type=float, default=None, metavar="MM",
                    help="SL-GTTO14 (benchmark branch, G69): the accepted model violation tau (mm) -- the VLA chunk passes "
                         "through when its violation of the floors is <= tau (T88's test is > 0), and the final check / "
                         "verdict accept a returned chunk up to tau (safety.violation_tolerance, default 0.1 mm). The sphere "
                         "model and the 5 mm field overstate the robot, so on LIBERO the VLA's own collision-free path reads "
                         "as a violation of up to ~25 mm. Needs --passthrough-when-clear. Not given = as before")
    ap.add_argument("--no-limit-projection", action="store_true",
                    help="T31 G2-ii 를 끈다: limit 만 어긴 reference 에 받아들여진 후보가 없을 때 "
                         "최소 투영 대신 T24 규칙대로 거절된 QP 후보(best_unaccepted)를 반환한다 "
                         "(ablation)")
    ap.add_argument("--no-perception", action="store_true",
                    help="**π0.5 → TO 만** (T27, 사용자 사다리 실험 E1·E2). AG3S·depth·ESDF·"
                         "attention 두 번째 사본·grasp latch 를 **하나도** 만들지 않는다 — "
                         "`--no-collision`(행만 끄고 지각·판정은 돈다) 과 다르다. 응답은 같은 "
                         "와이어: actions=refined · actions_reference · to · safe=True · "
                         "verdict_reasons=[no_perception]. 로컬 사유 게이트는 no_perception 을 "
                         "HOLD 로 읽으므로 **로컬은 `--safe-gate off` 여야 한다**. "
                         "`--record-constraints DIR` 이면 청크마다 reference·refined·관절별 편차·"
                         "limit overshoot·SQP metrics 를 남긴다")
    ap.add_argument("--no-self-collision", action="store_true",
                    help="쥔 물체 대 로봇 구 제약을 끈다 (T7b 진단). **기본은 켠 상태이고 그것이 "
                         "지금까지의 서버다.** 이 repo 에 로봇-로봇 쌍 검사는 원래 없으므로 "
                         "(N1), 이 블록이 여기 있는 자기 충돌 전부다 — 끄면 쥔 물체가 팔뚝·"
                         "토르소·반대팔을 통과해도 아무도 막지 않는다. 행은 남고 mask 만 0 이 "
                         "되므로 다시 켜는 것은 이 flag 를 빼는 것뿐이다 (행 수·희소성 불변)")
    ap.add_argument("--target-field-policy", choices=target_field_policy_choices(),
                    default="relax",
                    help="아직 **쥐지 않은** target 을 거리장에서 어떻게 다룰지 (T8b). "
                         "relax(기본) = 지금까지의 서버: target 은 필드에 그대로 있고 권한 있는 "
                         "link 의 마진만 완화한다. exclude-authorized = 권한 있는 link "
                         "(contact.contact_links) 의 질의점만 **target 이 빠진 계층**에 거리를 "
                         "묻는다 — 마진은 0 보다 작아질 수 없는데 성공한 grasp 는 손끝이 사과 "
                         "표면을 17.96 mm 관통하므로 마진으로는 닿지 않는다 (T7a). "
                         "exclude-all = 모든 제약 구가 그 계층에 묻는다 — **E1 이 되살아난다** "
                         "(몸통·전완·반대팔에게도 사과가 사라진다). 어느 쪽이든 table·crate 는 "
                         "그 계층에도 있으므로 보호가 유지되고, 쥔 뒤에는 정책이 돌지 않는다 "
                         "(그때 target 은 crate 이고 crate 는 빼면 안 된다). none (T46f A14) = **예외 "
                         "없음**: 쥐지 않은 target 을 모든 link 이 일반 obstacle 로 본다 — target-free 계층도, "
                         "권한 link 의 마진 완화도, verdict 의 허용 접촉도 없다 (DX-04 조건 ①). 비권한 여유는 "
                         "--nonauthorized-target-margin 이 모든 link 에 걸린다")
    # T44 I1 (A1) — begin
    ap.add_argument("--target-exclusion", choices=("ball", "ball-owned"), default="ball",
                    help="T44 I1 — target 없는 계층에서 공 안의 무엇을 지우나. ball (기본) = T13 그대로 "
                         "(공 안 seed 전부). ball-owned = 공을 외곽 상한으로 두고 공 안 seed 마다 가장 "
                         "가까운 target 점 / non-target 관측점 거리를 비교해 non-target 쪽 seed 를 "
                         "보존한다 (이웃 과일). --target-field-policy exclude-* 와 함께")
    ap.add_argument("--owned-tie-voxels", type=float, default=None, metavar="V",
                    help="T44 I1 — ball-owned: |d_t − d_o| ≤ V 복셀이면 ambiguous (보존). 기본 1.0")
    ap.add_argument("--owned-max-dist-voxels", type=float, default=None, metavar="V",
                    help="T44 I1 — ball-owned: 두 거리 모두 V 복셀보다 멀면 unowned. 기본 2.0")
    ap.add_argument("--owned-unowned", choices=("remove", "keep"), default=None,
                    help="T44 I1 — ball-owned: unowned seed 를 지우나 (remove, 기본) 두나 (keep)")
    # T44 I1 (A1) — end
    # AG3S-DYNAMIC-FIELD — begin
    ap.add_argument("--free-space-carve", action="store_true",
                    help="AG3S-DYNAMIC-FIELD D1 — 적분 뒤, 이번 프레임 depth 광선이 지나간 TSDF 점유 voxel 을 free 로 "
                         "(보이는 빈 공간에 남은 옛 표면을 지운다; 로봇 mask · 무효 depth 화소는 판단하지 않는다). 기본 off")
    ap.add_argument("--free-space-carve-margin-mm", type=float, default=None, metavar="MM",
                    help="D1 여유 (관측 depth − voxel 깊이 > MM 이면 지나간 것). 기본: 그 TSDF 의 truncation + 한 voxel")
    ap.add_argument("--robot-occupied-free", action="store_true",
                    help="AG3S-DYNAMIC-FIELD D2 — 이번 프레임 self-filter 로봇 구(전신)를 줄인 부피 안의 TSDF voxel 을 "
                         "free 로 (손에 가려 다시 관측되지 않는, 손이 밀어낸 물체의 옛 자리). 기본 off")
    ap.add_argument("--robot-free-shrink-mm", type=float, default=None, metavar="MM",
                    help="D2 구 반지름 축소량 (기본 config esdf.robot_free_shrink = 5 mm)")
    ap.add_argument("--tsdf-time-decay", type=float, default=None, metavar="A",
                    help="AG3S-DYNAMIC-FIELD D0 (비교용) — cuRobo 전체 voxel 감쇠 (esdf.time_decay, 1.0 = 끔)")
    ap.add_argument("--tsdf-frustum-decay", type=float, default=None, metavar="A",
                    help="D0 (비교용) — cuRobo 카메라 시야 안 감쇠 (esdf.frustum_decay; depth 를 보지 않는다, 1.0 = 끔)")
    # AG3S-DYNAMIC-FIELD — end
    # AG3S-TASK-DYNAMIC-MAP — begin
    ap.add_argument("--target-layer", action="store_true",
                    help="AG3S-TASK-DYNAMIC-MAP ① — manipulated 물체의 pixel 을 정적 TSDF 대신 target 전용 TSDF 에 적분 "
                         "(본 계층 = min(정적, target), 손이 보는 target 없는 계층 = 정적). 물체가 옮겨지면 target TSDF 를 "
                         "다시 만든다. --kept-geometry-follow 와 함께만. 기본 off")
    ap.add_argument("--target-layer-tol-mm", type=float, default=None, metavar="MM",
                    help="① pixel · voxel 소유 거리 (기본 config esdf.target_layer_pixel_tol = 10 mm)")
    ap.add_argument("--target-layer-reset-mm", type=float, default=None, metavar="MM",
                    help="① 물체 중심 이동 판정 (기본 config esdf.target_layer_reset_m = 10 mm)")
    ap.add_argument("--esdf-dead-camera-seen-ok", action="store_true",
                    help="SL-QE1 (dev-e5, 2026-11-08) — G3 esdf_dead_camera 의 예외: 이 episode 에서 voxel 을 쓴 카메라가 범위 안 "
                         "depth 를 가진 채 점이 모두 workspace bounds 밖이면 DEGRADED 대신 note 만 (esdf.dead_camera_seen_ok). "
                         "B5 SafeLIBERO t3e0 의 빈손 닫힘 뒤 손목 카메라 → 미인증 HOLD 고리 (G97)")
    ap.add_argument("--roi-carve", action="store_true",
                    help="AG3S-TASK-DYNAMIC-MAP ② — manipulated 물체 · 목적지 · 손 실행 경로 상자 ± pad 안에서만 이번 "
                         "depth 광선이 지나간 TSDF 점유 voxel 을 free 로. 명시하면 가장자리 보존 없는 판정 (E2). "
                         "carve flag 를 하나도 안 주면 cuRobo AG3S 서버는 채택 형태 (가장자리 보존 · 여유 0 px · robot 무시, E4) 로 켠다")
    ap.add_argument("--no-roi-carve", action="store_true",
                    help="② 를 끈다 — serving 기본값 이전과 같은 esdf 설정 (AG3S-TASK-DYNAMIC-MAP E4 이전 구성 재현용)")
    ap.add_argument("--roi-pad-mm", type=float, default=None, metavar="MM",
                    help="② 관심 영역 여유 (기본 config esdf.roi_pad = 100 mm)")
    ap.add_argument("--roi-carve-footprint", action="store_true",
                    help="② 의 판정을 voxel 의 투영 영역 전체로 (가는 물체 가장자리 보존). --roi-carve 와 함께만. 기본 off")
    ap.add_argument("--roi-carve-footprint-pad-px", type=int, default=None, metavar="PX",
                    help="② 영역 판정의 여유 pixel (기본 config esdf.roi_carve_footprint_pad_px = 1)")
    ap.add_argument("--roi-carve-footprint-robot", choices=("block", "ignore"), default=None,
                    help="② 영역 안 robot pixel: block (판정 보류, 기본) · ignore (세지 않음; 가장 가까운 pixel 은 robot 아니고 뒤를 봐야 함)")
    ap.add_argument("--roi-carve-device", choices=("cpu", "cuda"), default=None,
                    help="AG3S-ROI-CARVE-GPU — ② 판정을 어디서: cpu (numpy · scipy) · cuda (torch, 같은 판정). "
                         "기본 config esdf.roi_carve_device. carve flag 가 아니라 serving 기본값을 끄지 않는다")
    # AG3S-TASK-DYNAMIC-MAP — end
    # T46 F1 · F2 — begin
    ap.add_argument("--nontarget-evidence", choices=("proximity", "surface"), default=None,
                    help="T46 F1 — ball-owned 미세 계층의 non-target 근거. proximity (기본: config "
                         "esdf.nontarget_evidence) = T44 I1 그대로. surface = 공의 표면 구 맞춤이 받아들여진 "
                         "frame 에서 공 안 · 맞춘 구 + --nontarget-shell-voxels 안의 근거 점을 target 표면으로 보고 "
                         "뺀다 (가장 가까운 target 점 거리 + tie 가 껍질 밖 근거 점 거리보다 크면 이웃으로 보고 남긴다). "
                         "--target-exclusion ball-owned 와 함께만")
    ap.add_argument("--nontarget-shell-voxels", type=float, default=None, metavar="V",
                    help="T46 F1 — surface: 맞춘 구 반지름 바깥 V 미세 voxel 까지 (기본 2.0 = 10 mm). "
                         "--nontarget-evidence surface 와 함께만")
    ap.add_argument("--owned-ambiguous", choices=("keep", "remove"), default=None,
                    help="T46 F2 — ball-owned: ambiguous seed (|d_t − d_o| ≤ tie) 를 두나 (keep, 기본: config "
                         "esdf.owned_ambiguous) 지우나 (remove). 미세 target-free 계층만. "
                         "--target-exclusion ball-owned 와 함께만")
    # T46 F1 · F2 — end
    # AG3S-PRE-CORE-TO-STEMCAP — begin
    ap.add_argument("--target-stem-cap", choices=("off", "in_ball", "full"), default=None,
                    help="AG3S-PRE-CORE-TO-STEMCAP (실험용) — 꼭지 덮개. ball-owned 미세 target-free 계층에서 공 위 좁은 원기둥 "
                         "(수평 거리 ≤ --stem-cap-radius-mm, c_z + --stem-cap-bottom-fit-frac · fit_r ≤ z ≤ c_z + fit_r + "
                         "--stem-cap-top-mm) 안 seed 도 target 으로 지운다. off (기본: config esdf.target_stem_cap) = 지금 그대로. "
                         "in_ball = 그중 공 안만, full = 공 제한 없음. --target-exclusion ball-owned 와 함께만")
    ap.add_argument("--stem-cap-radius-mm", type=float, default=None, metavar="MM",
                    help="꼭지 덮개 수평 반경 (기본 20 mm: config esdf.stem_cap_radius). --target-stem-cap in_ball · full 과 함께만")
    ap.add_argument("--stem-cap-top-mm", type=float, default=None, metavar="MM",
                    help="꼭지 덮개 위 끝 = c_z + fit_r + MM (기본 25 mm: config esdf.stem_cap_top). --target-stem-cap 과 함께만")
    ap.add_argument("--stem-cap-bottom-fit-frac", type=float, default=None, metavar="F",
                    help="꼭지 덮개 아래 끝 = c_z + F · fit_r (기본 0.5: config esdf.stem_cap_bottom_fit_frac). "
                         "--target-stem-cap 과 함께만")
    # AG3S-PRE-CORE-TO-STEMCAP — end
    # T46e A13 — begin
    ap.add_argument("--target-extent", choices=("estimated", "oracle-visible", "attention-surface",
                                                "attention-surface-hybrid"), default=None,
                    help="T46e — 미세 target-free 계층의 target 범위. estimated (기본: config esdf.target_extent) = "
                         "--target-exclusion (+ F1 · F2) 의 추정 그대로. oracle-visible = **진단 상한**: client 가 보낸 "
                         "GT segmentation (pi05_infer --safe-oracle-seg) 으로 이 episode 에 보인 표면 표본을 모으고, "
                         "가장 가까운 표본이 지울 물체인 seed 만 지운다 (이웃 과일 · table · crate 는 남는다). "
                         "공 · 창 · 권한 · 거친 target-free 계층은 --target-exclusion 그대로. "
                         "--target-field-policy exclude-* 와 함께만. attention-surface = IFG-CL1: 같은 oracle 경로에 넣는 "
                         "code 영상을 서버가 attention + depth 로 만든다 (IFG LOCK top1-only-ns+rm:N, "
                         "--attention-source noun_target:L10H7 필수, --robot-mask render 권장 — 안 주면 구 mask 로 "
                         "top1-only-ns:N). client segmentation 은 필요 없다. attention-surface-hybrid = IFG-CL2: "
                         "지우는 범위는 --target-exclusion ball-owned 그대로, 같은 attention-surface 선택은 보호에만 "
                         "(공 안 seed 를 선택 node / 선택 밖 비지지면 node 로 한 번 더 갈라 둘 다 지우라는 seed 만 지운다). "
                         "--attention-source noun_target:L10H7 · --target-exclusion ball-owned 필수, --hybrid-identity 로 "
                         "identity 안전장치")
    ap.add_argument("--oracle-extent-identity", choices=("pipeline", "gt"), default=None,
                    help="T46e — oracle-visible 이 지울 물체: pipeline (기본) = AG3S manipulated 기하가 놓인 물체 "
                         "(identity 는 다른 arm 과 같다) · gt = 늘 GT target (identity 도 GT 인 상한). "
                         "--target-extent oracle-visible · attention-surface 와 함께만 (attention-surface 의 gt = "
                         "늘 attention 영역 = code 1)")
    ap.add_argument("--oracle-max-dist-voxels", type=float, default=None, metavar="V",
                    help="T46e — oracle-visible: seed 후보 = target 표본에서 V 미세 voxel 안 (기본 6.0 = 30 mm = "
                         "미세 TSDF truncation). --target-extent oracle-visible · attention-surface 와 함께만")
    ap.add_argument("--oracle-target-volume", action="store_true",
                    help="SL13 (benchmark branch, Panda 서버만) — 진단: --target-extent oracle-visible 의 지우기에 더해, 정답 target 부피 "
                         "(xy = 이 episode 의 target 표본 xy 볼록 껍질을 미세 voxel 1칸 팽창, z = z_floor 부터 target 표본 최고 z + 1칸) "
                         "안의 seed 를 가장 가까운 표본이 누구든 모두 미세 target-free 층에서 지운다 (탁자에 닿는 아래쪽 seed 포함). "
                         "target 표본이 없으면 아무것도 더하지 않는다. --target-extent oracle-visible 과 함께만. RB-Y1 서버는 거절. 기본 off")
    # ABL-M6 — begin (main ablation row 6 "AG3S with external segmenter", 2026-11-16; default off = the earlier server)
    ap.add_argument("--external-target-mask", choices=EXTERNAL_TARGET_MASKS, default=None,
                    help="ABL-M6 (--robot panda 만) — oracle-visible 의 code 영상을 client GT 대신 서버가 외부 분할기로 만든다: "
                         "요청마다 head · wrist 의 policy RGB 와 instruction 명사 (Baseline wire_obs.target_phrase_from_instruction) "
                         "를 .venv-baselines sidecar 의 Grounded-SAM-2 에 보내 target mask 를 받고 code 1 = mask, 2 = 그 밖 depth, "
                         "0 = 로봇 (TSDF robot mask) 로 wire.ORACLE_SEG 자리에 넣는다. 못 찾으면 code 1 없음 (target 이 안 보일 "
                         "때와 같다). 나머지 (같은 depth 의 3D, extent, 접촉 규칙, 부착, TO) 는 그대로. --target-extent "
                         "oracle-visible 필수, client segmentation 은 필요 없다. 기록 panda/oracle.external_mask")
    ap.add_argument("--external-target-mask-mode", choices=("per_frame", "track"), default=None,
                    help="ABL-M6 — Grounded-SAM-2 의 mode: per_frame (기본) = 요청마다 detect + segment, track = 첫 발견 뒤 SAM 2 "
                         "video tracking (episode 마다 reset). --external-target-mask 와 함께만")
    # ABL-M6 — end
    # T46e A13 — end
    # SL-GTTO — begin
    ap.add_argument("--grounding-source", choices=("attention", "oracle"), default="attention",
                    help="SL-GTTO — grounding 이 군집하는 점 (clustering.grounding_source). attention (기본) = attention "
                         "cloud 그대로. oracle = 정답 grounding: 이 요청의 GT code 영상 (client --oracle-seg) 에서 code 1 "
                         "(GT target) pixel 로만 올린 fused 점 (관측 전부가 code 1) 을 attention 1 로, 나머지 점은 "
                         "연결에서 뺀다 (이웃이 target 에 닿아도 cluster 가 자라지 않는다). code 1 점이 없는 요청은 "
                         "grounding 에 기하가 없다 (TargetConfirm 이 마지막 기하를 유지 · 나이 먹임). "
                         "--target-extent oracle-visible 과 함께만. 기록 metrics.grounding_source")
    # SL-GTTO — end
    # SL-GTTO2 — begin
    ap.add_argument("--graspable-hand-sized-mm", type=float, default=None, metavar="MM",
                    help="SL-SOTA18 — 가장 좁은 폭이 gripper 최대 열림을 넘는 cluster 도 가장 긴 폭이 MM 이하이면 조작 대상 후보로 "
                         "인정한다 (mug 처럼 테두리 · 손잡이를 집는 손 크기 물체; 기본: 꺼짐 = T26 규칙 그대로). crate · basket · "
                         "cabinet 은 계속 탈락 (clustering.graspable_hand_sized)")
    ap.add_argument("--attention-head-only", action="store_true",
                    help="SL-ATT1 (--robot panda 만) — attention 을 agent view (head) camera 에서만 받는다. wrist camera 의 attention "
                         "map 은 버리고 (그 camera 의 기하는 그대로), 점별 max 융합에 head 값만 들어간다. 이유: pi0.5 LIBERO 에서 wrist "
                         "raw attention 이 head 의 약 200 배 (중앙값) 라 융합 attention 이 wrist 시야에 끌려간다 (2026-11-13). 기본 off")
    ap.add_argument("--attention-inpass", action="store_true",
                    help="FWDATT (--robot panda 만) — attention 을 서빙 action 을 만드는 바로 그 sampling 의 step 0 에서 읽는다 "
                         "(AG3S/trajopt/inpass_attention.py): checkpoint 두 번째 사본을 올리지 않고, noise_seed=0 고정 noise "
                         "대신 실행된 sample 의 noise 다. cell 은 기본 (L8H2 last) 또는 --attention-source action:<agg>:L<l>H<h>. "
                         "noun · hidden-probe source, HSR6 와는 함께 쓸 수 없다 (거절). 기본 off")
    ap.add_argument("--attention-split-wide", action="store_true",
                    help="SL-SOTA19 — T31b attention split 을 모든 방향으로 gripper 최대 열림보다 넓은 cluster 에도 적용 (재군집만, "
                         "attention partition 없음): 대상이 이웃과 붙어 한 덩어리가 된 것을 떼어 낸다 (clustering.attention_split_wide)")
    ap.add_argument("--graspable-hand-sized-attention-top", action="store_true",
                    help="SL-SOTA18b — --graspable-hand-sized-mm 와 함께만. 손 크기로만 인정되는 후보는 그 frame 의 인정된 후보 중 "
                         "attention 평균이 가장 높을 때만 조작 대상이 될 수 있다 (모양 점수로는 이기지 못함; "
                         "clustering.graspable_hand_sized_attention_top)")
    ap.add_argument("--oracle-admissible", action="store_true",
                    help="SL-GTTO2 F1 — --grounding-source oracle 에서만. GT cluster 를 TargetConfirm admissibility "
                         "(개도 · destination · T43 T 3(c) 지지면) 와 _exclusion_gate 재검사에서 거절하지 않는다 — 검사 결과는 "
                         "계산해서 기록만 (metrics.grounding_source.admissibility_would_refuse · "
                         "exclusion_gate_would_refuse). GT cluster 를 destination 으로 등록하지 않는다 "
                         "(clustering.oracle_admissible)")
    ap.add_argument("--oracle-held-target", action="store_true",
                    help="SL-GTTO2 F2 — --grounding-source oracle 에서만. 파지 중 (closing) · 쥔 동안 이 요청의 code 1 "
                         "(GT target) pixel 을 TSDF depth mask 에 더한다 (적분하지 않음) — 쥔 물체 자신의 관측이 "
                         "attached 구 · 손 행의 장애물 (표면 + truncation band) 이 되지 않는다. fused cloud · grounding 은 "
                         "그대로 (clustering.oracle_held_target, 기록 metrics.grounding_source.held_target_mask)")
    # SL-GTTO2 — end
    ap.add_argument("--oracle-robot-mask", action="store_true",
                    help="SL-GTTO15 (G70) — --grounding-source oracle 에서만. 매 요청 GT code 0 (로봇) 이면서 depth 가 있는 pixel 을 "
                         "TSDF depth mask 에 더한다 (적분하지 않음) — 구 self-filter 가 남긴 팔 · 손 자기 voxel 이 팔 · 손 행의 장애물이 "
                         "되지 않는다 (clustering.oracle_robot_mask, 기록 metrics.grounding_source.robot_mask)")
    ap.add_argument("--oracle-obstacle-support", choices=("near", "under"), default=None,
                    help="SL-GTTO21 — --oracle-obstacle-objects 의 target 받침 찾기: near (기본, SL-GTTO19) · under (target 바닥 바로 아래만)")
    ap.add_argument("--close-seed-grounding", action="store_true",
                    help="SL-PE1 — target identity = 들어오는 chunk 가 손을 닫는 곳 (plan_close 손끝) 아래 물체. 그 점 주변의 국소 "
                         "받침면 · 평평한 벽을 빼고 자른 성분만 grounding 입력으로, attach 전이면 바로 채택 (clustering.close_seed_grounding)")
    ap.add_argument("--destination-after-held", action="store_true",
                    help="SL-PE2 — 인식 목적지 등록 · 갱신을 쥔 동안 (frozen ∧ attach) 만 (clustering.destination_after_held)")
    ap.add_argument("--close-seed-attention-ratio", type=float, default=None,
                    help="SL-PE7 — --close-seed-grounding 과 함께. 자른 물체의 평균 raw attention 이 비-받침 점군 중앙값의 K 배 이상일 때만 "
                         "seed 를 씀 (와인병으로 전환 → 충돌, pe12345 SafeLIBERO t3e3) (clustering.close_seed_attention_ratio)")
    ap.add_argument("--destination-held-leader", action="store_true",
                    help="SL-PE5 — --destination-after-held 와 함께. 쥔 동안 손 (60 mm) 밖 attention 1 위 cluster 는 잡을 수 있는 크기여도 "
                         "목적지 후보 (접시 10.7 × 135 × 135 mm 는 가장 좁은 폭 때문에 등록되지 않았음) (clustering.destination_held_leader)")
    ap.add_argument("--attention-peak-seed", type=float, default=None, metavar="K",
                    help="SL-PE9 — 손 닫는 지점이 없는 쥐기 전 (closing · attach 전) call 에 attention 최고점 아래 물체를 손 닫는 지점과 "
                         "같은 방식으로 잘라 쓴다; 자른 물체 평균 raw attention ≥ K × 비받침 중앙값일 때만 "
                         "(clustering.attention_peak_seed, --close-seed-grounding 필요)")
    ap.add_argument("--scene-obstacle-target-cut", action="store_true",
                    help="SL-PE11 — --scene-obstacle-objects 에서 조작 대상을 성분째가 아니라 점 단위로 뺌 (점 15 mm + 중심에서 "
                         "다시 자른 물체 + 바닥 아래 띠): 그릇에 붙은 장애물이 같이 빠지지 않게 (clustering.scene_obstacle_target_cut)")
    ap.add_argument("--scene-obstacle-held-motion", action="store_true",
                    help="SL-PE8 — --scene-obstacle-objects 에서 attach 중이면 손과 같이 움직인 점 (손 frame 에서 제자리, 정지로 "
                         "설명 안 됨, 손끝 + 물체 폭 + 20 mm 안) 을 쥔 물체로 보고 장애물 물체에서 뺌 "
                         "(clustering.scene_obstacle_held_motion)")
    ap.add_argument("--scene-obstacle-held-reach-mm", type=float, default=None, metavar="MM",
                    help="SL-SOTA5 — --scene-obstacle-held-motion 과 함께만. 손과 같이 움직인 점을 쥔 물체로 볼 수 있는 손끝 거리의 "
                         "하한 (기본: 인식된 물체 폭 + 20 mm 만). 인식이 물체의 일부만 잡았을 때 나머지가 장애물로 남는 것을 막는다 "
                         "(clustering.scene_obstacle_held_motion_reach)")
    ap.add_argument("--scene-obstacle-held-exclude", action="store_true",
                    help="SL-PE3 — --scene-obstacle-objects 에서 attach 중이면 지금 손 안의 쥔 물체 점 15 mm 안 성분도 뺌 "
                         "(clustering.scene_obstacle_held_exclude)")
    ap.add_argument("--scene-obstacle-objects", action="store_true",
                    help="SL-GTTO20 (A'' GT 없이) — AG3S 자기 인식으로 장애물 물체 표면: 받침면 점을 뺀 점군의 연결 성분 (15 mm voxel) "
                         "중 조작 대상 · 그 발자국 아래 (받침) · 인식된 목적지 성분이 아닌 것 (clustering.scene_obstacle_objects)")
    ap.add_argument("--oracle-obstacle-objects", action="store_true",
                    help="SL-GTTO19 (A'') — --grounding-source oracle 에서만. GT 장애물 물체 (code ≥ 3 중 target · 목적지 · target 이 "
                         "놓인 물체가 아닌 것) 의 점을 TO 에 넘긴다: 최근접 표면이 그 점인 행만 장애물 행 "
                         "(--passthrough-obstacle-tolerance-mm 의 분류, clustering.oracle_obstacle_objects)")
    ap.add_argument("--passthrough-limit-tolerance", type=float, default=None, metavar="X",
                    help="SL-GTTO15 (G70) — --passthrough-when-clear 에서만. VLA chunk 의 관절 한계 초과 (position · velocity · "
                         "acceleration · anchor, 각자 단위) 가 X 이하면 그대로 통과 (기본 1e-6 엄격). 최종 검사는 초과를 note 로만 "
                         "적는다 (상태 불변)")
    ap.add_argument("--held-point-model-mm", type=float, default=None, metavar="MM",
                    help="SL-GTTO17 (B) — --held-body-cover 와 함께만. 쥔 물체의 TO 질의 구를 몸통 덮개 구 (그릇에 반지름 62 mm "
                         "두 개) 대신 관측 점 위 MM 격자의 껍질 구 (반지름 MM·√3/2) 로 — 받침면까지 채움, 들어올림 규칙은 그대로. "
                         "self-filter · spec 의 구는 몸통 덮개 그대로")
    ap.add_argument("--passthrough-obstacle-full-horizon", action="store_true",
                    help="SL-GTTO22 — --passthrough-obstacle-tolerance-mm 와 함께만. 장애물 물체 행을 실행 창이 아니라 chunk 전체 "
                         "(look-ahead 꼬리 포함) 에서 본다 — 한 call 먼저 개입")
    ap.add_argument("--passthrough-obstacle-class-tests", action="store_true",
                    help="SL-PE4 — 장애물 물체 점 집합이 있을 때도 기존 분류 (조작 대상 · target 부피 · 받침면 · 목적지 label · 쥔 물체 "
                         "자기 잔재) 가 장애물이라고 해야 장애물 물체 행 (sqp.passthrough_obstacle_class_tests). GT 없는 scene 집합용")
    ap.add_argument("--passthrough-obstacle-beneath", action="store_true",
                    help="SL-GTTO16 A' — --passthrough-obstacle-tolerance-mm 와 함께만. 잡는 중 (LATCHED · CLOSING) 대상 물체 발자국 "
                         "아래 표면 · 쥔 중 (HELD) 쥔 물체 발자국 아래 표면에 가장 가까운 로봇 행은 장애물 물체 행이 아니다 (쥔 물체 자신의 "
                         "행은 그대로)")
    ap.add_argument("--passthrough-obstacle-tolerance-mm", type=float, default=None, metavar="MM",
                    help="SL-GTTO16 (A) — --passthrough-when-clear 에서만. --violation-tolerance-mm 의 τ 를 장애물 물체 행 "
                         "(최근접 표면이 target · 받침면 · 목적지 · 쥔 물체 자기 흔적이 아닌 행) 에는 적용하지 않는다: 그 행이 floor 보다 "
                         "MM 넘게 모자라면 pass-through 거절 (sqp.passthrough_obstacle_tolerance)")
    # SL-SOTA1 (dev-57, 2026-11-11) — begin
    ap.add_argument("--obstacle-row-margin-mm", type=float, default=None, metavar="MM",
                    help="SL-SOTA1 — --passthrough-obstacle-tolerance-mm · --ee-action-qp 와 함께만. 장애물 물체 행은 floor 보다 "
                         "MM 더 떨어져야 한다: 그 행이 floor + MM 보다 허용치 넘게 모자라면 pass-through 거절, action QP 는 그 행을 "
                         "floor + MM (+ backoff) 로 잡는다 (sqp.obstacle_row_margin). 주지 않으면 예전 그대로")
    ap.add_argument("--obstacle-row-priority", type=float, default=None, metavar="W",
                    help="SL-SOTA1 — --obstacle-row-margin-mm 와 함께만. action QP 에서 장애물 물체 행의 slack 가중을 W 배 "
                         "(sqp.obstacle_row_priority, 1 이상)")
    ap.add_argument("--obstacle-surface-tol-mm", type=float, default=None, metavar="MM",
                    help="SL-SOTA1 — --passthrough-obstacle-tolerance-mm 와 함께만. 행의 최근접 표면점이 장애물 물체 점 집합에서 "
                         "MM 안이면 그 물체 위로 본다 (sqp.obstacle_object_surface_tolerance; 주지 않으면 20 mm)")
    ap.add_argument("--ee-action-qp-progress", type=float, default=None, metavar="GAIN",
                    help="SL-SOTA2 — --ee-action-qp · --passthrough-obstacle-tolerance-mm 와 함께만. policy chunk 가 장애물 물체 "
                         "행을 어길 때 action QP 의 비용에 −g·Σ u·Da 를 더한다 (g = GAIN × min(1, 위반 / 20 mm); u = 쥔 동안 위, "
                         "쥐기 전 target 쪽 수평): 같은 행을 만족하는 보정 중 나아가는 쪽을 고른다 (optimizer.ee_action_progress)")
    ap.add_argument("--obstacle-row-patience", type=int, default=None, metavar="N",
                    help="SL-SOTA3 — --obstacle-row-margin-mm 와 함께만. policy chunk 가 N call 연속으로 여유 안쪽이면 여유를 내려놓고 "
                         "(floor · 허용치는 그대로) chunk 가 여유 밖으로 나올 때 다시 켠다 (sqp.obstacle_row_patience)")
    ap.add_argument("--ee-action-qp-gate-rows", action="store_true",
                    help="SL-SOTA4 — --ee-action-qp · --passthrough-obstacle-tolerance-mm 와 함께만. action QP 에서 장애물 물체 "
                         "행이 아닌 ESDF 행 (쥔 물체 · target · support · 목적지 · 장애물 집합 밖) 의 floor 를 0 대신 "
                         "−(pass-through 허용치 τ) 로 둔다: QP 가 통과 판정이 받아들이는 model 위반까지 0 으로 되돌리지 않는다 "
                         "(sqp.ee_action_gate_rows)")
    ap.add_argument("--obstacle-hand-beneath", action="store_true",
                    help="SL-SOTA7 — --passthrough-obstacle-tolerance-mm 와 함께만 (scene 장애물 집합용). 쥔 동안 손 (palm · 손가락) "
                         "행의 최근접 장애물 집합 점이 쥔 물체의 xy footprint (+ 2 voxel) 안이고 쥔 물체 윗면보다 높지 않으면 "
                         "장애물 물체 행으로 보지 않는다 — 쥔 물체 아래는 내려놓는 곳이다 (sqp.obstacle_hand_beneath)")
    ap.add_argument("--obstacle-held-beneath-band-mm", type=float, default=None, metavar="MM",
                    help="SL-SOTA17 — --obstacle-hand-beneath 와 함께만. 쥔 물체 자신의 행에 쓰는 띠의 폭 (xy: 발자국 둘레, "
                         "z: 쥔 물체 바닥 위) — 기본 (없음) 은 2 voxel. 계획이 목적지 면 안으로 10 mm 넘게 내려가거나 최근접 "
                         "집합 점이 접시 rim · basket 벽이면 내려놓기가 거절되던 것 (sqp.obstacle_held_beneath_band)")
    # SL-AUD — begin (code audit 2026-11-13, local_docs/2026-11-13_frozen_config_code_audit_KO.md; all default off)
    ap.add_argument("--ee-action-qp-reference-floor", action="store_true",
                    help="SL-AUD1 — --ee-action-qp · --passthrough-obstacle-tolerance-mm 와 함께만 (--ee-action-qp-gate-rows 와는 "
                         "같이 못 씀). action QP 가 장애물 물체 행이 아닌 ESDF 행을 backoff 가 아니라 "
                         "min(backoff, policy chunk 에서의 그 행의 clearance) 에 둔다: 통과 판정이 받아들이는 행을 QP 가 "
                         "policy chunk 보다 나쁘게 만들지 않되, 고치지도 않는다 (sqp.ee_action_reference_floor)")
    ap.add_argument("--ee-action-qp-limit-passthrough", action="store_true",
                    help="SL-AUD2 — --ee-action-qp · --passthrough-when-clear 와 함께만. 통과 판정이 관절 한계 초과 하나로만 거절한 "
                         "chunk (사유 limit) 는 그대로 통과시킨다: action QP 에는 관절 한계 행이 없어 그 chunk 를 충돌 행으로만 "
                         "고쳤다 (sqp.ee_action_limit_passthrough)")
    ap.add_argument("--ee-action-qp-min-reach-mm", type=float, default=None, metavar="MM",
                    help="SL-AUD3 — --ee-action-qp-scaled 와 함께만. 고칠 수 있는 action 성분에 대한 gradient 크기가 MM "
                         "(action 1 단위당 clearance mm) 보다 작은 행은 action QP 에서 뺀다. Panda 의 hand 구는 step 0–4 에서 "
                         "3.5 · 7.0 · 10.6 · 14.0 · 17.3 mm: 8 은 step 0–1, 12 는 step 0–2 를 뺀다. 최종 검사는 그 행도 본다 "
                         "(sqp.ee_action_min_reach)")
    ap.add_argument("--ee-action-qp-audit-fixes", action="store_true",
                    help="SL-AUD4 — --ee-action-qp 와 함께만. (a) 재선형화 조기 종료가 full_violation (최악 clearance, 양수 = 여유) "
                         "의 부호를 맞게 읽는다 (b) QP 가 쓰는 장애물 행 여유는 이번 call 의 통과 판정이 정한 값이다 — 그 판정이 "
                         "돌지 않은 call 은 전체 여유 (sqp.ee_action_audit_fixes)")
    ap.add_argument("--ee-action-qp-max-delta", type=float, default=None, metavar="X",
                    help="SL-AUD5 — --ee-action-qp 와 함께만. action QP 가 action 한 성분을 X 넘게 바꾸지 못한다 "
                         "(|a_ref + Da| <= 1 상자는 그대로). 상한에 걸려 남는 위반은 slack 으로 남고 최종 검사 · verdict 는 "
                         "그대로 (sqp.ee_action_max_delta)")
    ap.add_argument("--scene-obstacle-history-refilter", action="store_true",
                    help="SL-AUD6 — --scene-obstacle-objects 와 함께만. 장애물 물체 집합의 '최근 3 요청 합집합' 에서 앞 두 요청의 "
                         "점도 이번 요청이 빼는 것 (조작 대상 · 그 받침 · 목적지 · 쥔 물체) 15 mm 안이면 뺀다: 목적지가 등록된 뒤에도 "
                         "2 요청 동안 접시가 장애물로 남던 것 (clustering.scene_obstacle_history_refilter)")
    ap.add_argument("--destination-leader-outside-hand", action="store_true",
                    help="SL-AUD7 — --destination-held-leader 와 함께만. 쥔 동안 목적지 후보를 전체 점수 1 위가 아니라 손 (60 mm) "
                         "밖 cluster 중 점수 1 위로 본다: 1 위가 손 안의 쥔 물체 조각이면 연속 frame 수가 0 으로 돌아가던 것 "
                         "(clustering.destination_leader_outside_hand)")
    ap.add_argument("--ee-action-qp-progress-release-off", action="store_true",
                    help="SL-AUD8 — --ee-action-qp-progress · --grasp-opening-rule 과 함께만. opening rule 이 놓은 뒤 (다음 닫기 "
                         "시도 전까지) 는 진행 선호의 'target 쪽' 을 끈다: 놓은 뒤에도 latch 가 LATCHED 이고 target 이 옛 자리의 "
                         "기하라 보정이 집던 자리로 끌리던 것 (SafePolicy.progress_release_off)")
    # SL-AUD — end
    ap.add_argument("--passthrough-arm-strict", action="store_true",   # ARMSTRICT (2026-11-15; default off)
                    help="ARMSTRICT — --passthrough-when-clear · --passthrough-obstacle-tolerance-mm 와 함께만. 통과 판정에서 "
                         "팔 link (Panda panda_link1..7; hand · finger · 쥔 물체 행은 아님) 의 행은 가장 가까운 면이 무엇이든 "
                         "장애물 물체 행의 허용치 (--passthrough-obstacle-tolerance-mm) 로 본다. 전에는 장애물 물체로 분류되지 않은 "
                         "면 (target · 받침 · 목적지 · 미분류) 에 붙은 팔 행이 --passthrough-tolerance 까지 통과했다. 어기면 사유 "
                         "arm 으로 거절하고 obstacle 과 같은 경로 (action QP / SQP) 로 간다 (sqp.passthrough_arm_strict)")
    ap.add_argument("--passthrough-arm-strict-no-wrist", action="store_true",   # ARMSTRICT-W (2026-11-15; default off)
                    help="ARMSTRICT-W — --passthrough-arm-strict 와 함께만. 팔 link 에서 Panda 손목 panda_link7 을 뺀다 "
                         "(link1..6 만; sqp.passthrough_arm_strict_no_wrist)")
    # TAB3 — begin (paper Tab. 3 ablation rows 1 / 4 / 7, 2026-11-16; all default off = the earlier server)
    ap.add_argument("--seed-source", choices=("attention", "hand-nearest"), default="attention",
                    help="TAB3 행 1 — grounding seed 의 출처. attention (기본) = 그대로. hand-nearest = 아무것도 쥐지 않았고 "
                         "잡는 중이 아닌 call 에서 seed · peak · cluster 순위를 attention 대신 손 (palm + finger 구 표면) 에서의 "
                         "거리로 (exp(-(d - d_min) / 50 mm), 받침면 점 0): 손에 가장 가까운 물체가 대상. attention split · "
                         "close seed (VLA 의 닫는 점) · extent · identity · 접촉 규칙은 그대로 (clustering.seed_source, "
                         "기록 metrics.seed_source)")
    ap.add_argument("--identity-memory", choices=("on", "off"), default="on",
                    help="TAB3 행 4 — call 사이 target identity 기억. on (기본) = 그대로. off = 잡는 중 (closing) · 쥔 동안 "
                         "(frozen) 이 아닌 모든 call 에서 이전 identity 를 잊고 그 call 의 1 위 admissible cluster 를 대상으로: "
                         "전환 hysteresis · 가려진 동안 마지막 기하 · T30 association · --latched-identity-hold 가 없다 "
                         "(latch · attach 규칙은 그대로; clustering.identity_memory, 기록 metrics.identity_memory_off)")
    ap.add_argument("--no-attached-query", action="store_true",
                    help="TAB3 행 7 — 쥔 물체를 optimizer 의 로봇에 붙이지 않는다: TO 행과 최종 검사 (같은 snapshot) 에 쥔 물체 "
                         "질의 구가 없다. grasp latch · 장면 field 의 쥔 물체 제외 · self-filter 는 그대로 "
                         "(collision.attached_query = false, 기록 grasp.attached.queried). 기본 off")
    # TAB3 — end
    # SL-SOTA1 — end
    # SL-GTTO10 — begin (lead self-ruling G53, 2026-11-07; user caution 2)
    ap.add_argument("--oracle-destination", action="store_true",
                    help="SL-GTTO10 F8a — --grounding-source oracle 에서만. client 가 oracle_seg_meta['destination'] 으로 "
                         "BDDL 목적지 이름을 주면 그 code 의 fused 점을 매 frame 목적지로 주입한다 (T26 주입 경로; 필드 라벨 · "
                         "쥔 물체 행에만 contact.destination_margin, 로봇 link 는 원래 margin) (clustering.oracle_destination, "
                         "기록 metrics.grounding_source.destination)")
    ap.add_argument("--grasp-opening-rule-reach-sticky", action="store_true",
                    help="SL-SOTA11 — --grasp-opening-rule · --grasp-reach-sticky 와 함께만. opening rule 의 attach 검사에서, 닫힘 "
                         "명령이 이어지는 한 닫힘 시도 안에서 한 번 통과한 reach 를 그 시도 끝까지 통과로 둔다 (닫는 동안 통과한 "
                         "reach 가 '정지' 판정 call 에는 손이 물체를 들고 올라가 한도를 넘는 고장; "
                         "LatchConfig.opening_rule_reach_sticky, 기록 grasp.evidence.reach_sticky). 기본 꺼짐")
    ap.add_argument("--grasp-opening-rule-moved", type=float, default=None, metavar="OPEN",
                    help="SL-GTTO11 (c') — --grasp-opening-rule 에서만. attach 에 '손가락이 실제로 닫혔다' 검사를 더한다: 마지막 열림 "
                         "명령 때 개도 − 지금 개도 ≥ OPEN (정규화 개도). 닫힘 명령 첫 call 의 '정지' 오판 (F8 LS t0e3) 을 막는다")
    ap.add_argument("--ee-action-qp-translation-only", action="store_true",
                    help="SL-QE2 (dev-e5, 2026-11-09) — --ee-action-qp 에서만. action 공간 QP 가 위치 (x y z) action 만 고치고 회전 "
                         "(rx ry rz) 은 policy 값 그대로 둔다 (optimizer.ee_action_fixed_dims = 회전 열). E1a task 3: F7 QP 의 첫 개입이 "
                         "회전을 ~1.0 까지 바꿔 쥐는 자세를 잃음 (G110). 기록 to.ee_action_qp.fixed_dims")
    ap.add_argument("--ee-action-qp-rotation-release", action="store_true",
                    help="SL-SOTA10 — --ee-action-qp-translation-only · --obstacle-row-patience 와 함께만. 장애물 행 인내 한도가 "
                         "소진된 동안 (여유 안쪽 chunk 가 한도보다 오래 이어짐) action QP 의 회전 열을 다시 푼다 — 위치만으로는 "
                         "팔 link 행을 장애물에서 뗄 수 없는 교착용 (optimizer.ee_action_rotation_release, 기록 "
                         "to.ee_action_qp.rotation_released)")
    ap.add_argument("--ee-action-qp-scaled", action="store_true",
                    help="SL-GTTO11 F9a — --ee-action-qp 에서만. action 공간 QP 의 충돌 행을 행 norm 으로 정규화하고 slack 을 "
                         "quadratic 벌점 (1e4) + 선형 1e2 로 푼다 (G50 offline: 20000 회 미수렴 → ~150 회). action 이 닿지 않는 행 "
                         "(step 0) 은 QP 에서 빼고 최종 검사만 본다. 기록 to.ee_action_qp.n_rows_unreachable · osqp_iter")
    ap.add_argument("--destination-margin-mm", type=float, default=None, metavar="MM",
                    help="SL-GTTO10 F8a — contact.destination_margin (기본 config 20 mm): 쥔 물체 행이 목적지 라벨 표면에 "
                         "요구받는 여유. 0 = 쥔 물체가 목적지에 닿아도 된다 (On(쥔 물체, 목적지) 과제의 놓기). 로봇 link 는 바뀌지 않는다")
    # SL-GTTO10 — end
    # IFG-CL2 — begin
    ap.add_argument("--hybrid-identity", choices=("both", "instance", "centre"), default=None,
                    help="IFG-CL2 — attention-surface-hybrid 의 identity 안전장치 (기본 both: config "
                         "esdf.surface_hybrid_identity). instance = manipulated 기하 점의 >= 1/2 이 선택 영역 node 위 "
                         "(oracle 경로의 identity_unresolved 와 같은 규칙), centre = 선택 영역 중심이 공 안. 맞지 않는 frame 은 "
                         "보호 없이 (= ball-owned). --target-extent attention-surface-hybrid 와 함께만")
    ap.add_argument("--hybrid-other-exclude-voxels", type=float, default=None, metavar="V",
                    help="IFG-CL2b — attention-surface-hybrid: 선택 밖 비지지면 node (보존 근거) 중 manipulated 기하 점에서 "
                         "V fusion voxel (timing.fusion_voxel_size, 10 mm) 안의 것은 근거에서 뺀다 — 선택 영역이 과일 일부만 "
                         "덮을 때 target 자신의 표면이 target seed 를 보존하지 않게. 기본 1.0 (config "
                         "esdf.surface_hybrid_other_exclude_voxels, 미리 고정한 값), 0 = IFG-CL2 그대로. "
                         "--target-extent attention-surface-hybrid 와 함께만")
    # IFG-CL2 — end
    # T78 갈래 B — begin
    ap.add_argument("--attention-surface-device", choices=("cpu", "cuda"), default=None,
                    help="T78 B — --target-extent attention-surface 의 표면 선택 (surface graph · seed · solve · code 영상) 을 "
                         "어디서 계산하나. cpu (기본: config ATTENTION_SURFACE_DEVICE) = 고정된 study 코드 그대로 · cuda = "
                         "runtime.attention_surface_gpu (같은 계산을 torch CUDA 로, 합의 순서만 다르다 — 동등성은 "
                         "docs/handoff/T78B.impl.md). --target-extent attention-surface 와 함께만")
    # T78 갈래 B — end
    # IFG-CL1 — begin
    ap.add_argument("--robot-mask", choices=("spheres", "render"), default=None,
                    help="IFG-CL1 — 로봇 pixel 을 무엇으로 정하나. spheres (기본: config esdf.robot_mask) = 지금 그대로 "
                         "(self-filter 구의 depth mask). render = --model-xml 로봇을 요청 관절 상태 · 측정 손가락 개도로 "
                         "렌더한 robot-only depth 와 관측 depth 차 <= 10 mm (IFG R6): TSDF 에는 구 mask ∪ render mask, "
                         "--target-extent attention-surface 의 graph 에는 render mask. MUJOCO_GL 렌더러가 필요하다 "
                         "(시작할 때 한 번 렌더해 확인한다)")
    # IFG-CL1 — end
    # T78 갈래 A — begin (attention-surface region post-processing; all off by default, --target-extent attention-surface only)
    ap.add_argument("--surface-split", action="store_true",
                    help="T78 A1 — attention-surface 영역을 cluster 분할 규칙 (attention_split: 좁은 폭 <= 최대 개도 < 긴 폭이면 "
                         "--attention-split-radius-mm 재군집 + raw attention 비율 2.0, --attention-split-partition 이면 attention "
                         "분할) 으로 한 번 더 잘라 target 쪽 성분만 남긴다. 성립하지 않으면 영역 그대로. 기본 off")
    ap.add_argument("--surface-target-check", choices=("off", "overlap"), default=None,
                    help="T78 A2 — 영역 (A1 뒤) 이 이번 요청의 ATS target (manipulated 기하 점) 과 겹치지 않으면 그 요청은 기권 "
                         "(why = not_ats_target). overlap 규칙은 attention_surface_post.target_check. 기본 off")
    ap.add_argument("--surface-keep-last", action="store_true",
                    help="T78 A3 — 영역이 없는 요청 (기권 · A2 · A4) 은 지난 채택 영역의 표본 (oracle memory, 이 요청은 carve 만) "
                         "을 지운다. 처음부터 없으면 손 층에서 아무것도 지우지 않는다 (공 · 점으로 물러나지 않는다). 기본 off")
    ap.add_argument("--surface-grasp-hold", action="store_true",
                    help="T78 A4 — grasp closing · held (또는 attach) 동안 표면 선택을 새로 하지 않는다 (memory 그대로). "
                         "--surface-keep-last 와 함께만. 기본 off")
    ap.add_argument("--surface-no-ball", action="store_true",
                    help="T78 A5 — target-free 계층에 공을 만들지 않는다. 지지면 guard = 영역 표본 중심 아래 지지면 + 1 미세 voxel. "
                         "--surface-keep-last 와 함께만, --target-free-coarse 와 함께 줄 수 없다. 기본 off")
    # T78 갈래 A — end
    # T78b — begin (default off)
    ap.add_argument("--surface-reattach-hull", type=float, default=None, metavar="MM",
                    help="T78b — A1 분할이 target 덩어리를 고른 뒤, 버리려는 다른 덩어리의 중심이 target 덩어리 convex hull 을 "
                         "MM 만큼 넓힌 부피 안이면 다시 붙인다 (기록 split.reattach). --surface-split 과 함께만. 기본 off")
    ap.add_argument("--surface-seed-ats-gate", action="store_true",   # SL7f (benchmark)
                    help="SL7f — attention-surface 선택의 seed 지도 (attention) 를 ATS target 점이 투영되는 patch 에만 남긴다 "
                         "(나머지 0). 표면 영역이 ATS target 에서 자란다. --target-extent attention-surface 와 함께만. 기본 off")
    ap.add_argument("--surface-hull-fill", action="store_true",
                    help="T78b — 쥐기 직전 (latch latched · closing, 또는 쥐는 손바닥이 영역 중심 80 mm 안) 손 층 (미세 "
                         "target-free 계층) 에서 마지막 채택 영역 convex hull (+1 미세 voxel) 안 seed 를 모두 지운다. 버린 덩어리 "
                         "표본 voxel · 지지면 guard 아래는 남긴다. --surface-keep-last · --surface-no-ball 과 함께만. 기본 off")
    # T78b — end
    # --- T78d — begin (default off)
    ap.add_argument("--surface-crease-cut", action="store_true",
                    help="T78d — attention-surface 표면 graph 를 2.5 mm node 로 만들고, seed 관심 영역 안에서 두 node 의 "
                         "반경 PCA normal (카메라 쪽) 이 오목하게 20° 이상 꺾이는 edge 를 끊은 뒤 선택한다 (T78c §8). "
                         "--target-extent attention-surface 와 함께만. 기본 off")
    ap.add_argument("--surface-crease-voxel-mm", type=float, default=None, metavar="MM",
                    help="T78d — 오목 끊기 graph 의 node 크기 (기본 config 2.5). --surface-crease-cut 과 함께만")
    ap.add_argument("--surface-crease-angle-deg", type=float, default=None, metavar="DEG",
                    help="T78d — 끊는 오목 꺾임 각 (기본 config 20). --surface-crease-cut 과 함께만")
    ap.add_argument("--surface-crease-reattach-ratio", type=float, default=None, metavar="R",
                    help="T78d — 선택 뒤, 끊긴 edge 로만 선택 영역과 이웃한 성분 (지지면 아님) 의 node 수가 선택 영역의 R 배 "
                         "이하이면 그 성분 전체를 붙인다 (한 번). 권장 0.25. --surface-crease-cut 과 함께만. 기본 off")
    # --- T78d — end
    # --- T97 — begin (default off)
    ap.add_argument("--surface-crease-protrusion", action="store_true",
                    help="T97 — 선택 뒤, 끊긴 edge 로만 선택 영역과 이웃한 성분 (지지면 아님) 을 받침면 위 높이 중앙 ≥ 영역 "
                         "상위 10 %% 경계 ∧ 투영 면적 ≤ ρ × 영역 ∧ 영역 투영 convex hull 과 겹침일 때만 통째로 붙인다 (한 번). "
                         "--surface-crease-cut 과 함께만, --surface-crease-reattach-ratio 와는 함께 못 준다. 기본 off")
    ap.add_argument("--surface-crease-protrusion-area", type=float, default=None, metavar="RHO",
                    help="T97 — 돌출 보존의 면적 비 ρ (기본 config 0.15). --surface-crease-protrusion 과 함께만")
    ap.add_argument("--surface-crease-hand-freeze-mm", type=float, default=None, metavar="D",
                    help="T97 — latch searching · latched · closing 에서 쥐는 손바닥이 직전 채택 영역 중심 D mm 안이면 이번 "
                         "요청은 영역을 새로 고르지 않는다 (깎기만, 손이 멀 때 고른 영역 유지). 권장 80. "
                         "--surface-crease-cut · --surface-keep-last 와 함께만. 기본 off")
    # --- T97 — end
    # --- T78e — begin (default off)
    ap.add_argument("--surface-memory-target-sticky", action="store_true",
                    help="T78e — 표본 기억 (OracleMemory, 2.5 mm 칸) 에서 한 번 target (code 1) 인 칸은 깎이기 (광선이 그 "
                         "너머를 봄) 전까지 target 표본을 유지한다. 나중 frame 의 다른 표면 · 다른 물체 표본이 덮어쓰지 "
                         "못한다. --target-extent attention-surface · --surface-keep-last 와 함께만. 기본 off")
    # --- T78e — end
    # --- T78f — begin (default off)
    ap.add_argument("--surface-contact-allowance-mm", type=float, default=None, metavar="M",
                    help="T78f — 손 층 (미세 target-free 계층) 에서 target 표본 M mm 안 · 지지면 guard 위 seed 를 다른 표본과 "
                         "상관없이 지운다 (지금 d_t < d_o 규칙과 합집합). 0 < M ≤ 후보 거리 (oracle-max-dist-voxels × "
                         "fine voxel, 기본 30 mm). --target-extent attention-surface · --surface-keep-last 와 함께만. 기본 off")
    # --- T78f — end
    # --- T96 — begin (default off)
    ap.add_argument("--surface-solid-owned", action="store_true",
                    help="T96 — 손 층 (미세 target-free 계층) 에서 target solid S (마지막 채택 영역 node ∪ 그 점을 받침면에 수직으로 "
                         "내린 점의 convex hull) ⊕ δ 안 · 지지면 guard 위 · 비 target 표본 τ 밖 (d_N > τ) · d_T ≤ d_N 인 seed 를 "
                         "지운다. 켜면 τ 안 voxel 은 표면 · 띠 길로도 지우지 않는다. --target-extent attention-surface · "
                         "--surface-keep-last · --surface-no-ball 과 함께만, --surface-hull-fill · "
                         "--surface-contact-allowance-mm · --surface-memory-target-sticky 와 같이 못 줌. 기본 off")
    ap.add_argument("--surface-solid-protect-mm", type=float, default=None, metavar="TAU",
                    help="T96 — 이웃 보호 띠 τ (mm, 기본 config 5). --surface-solid-owned 와 함께만")
    ap.add_argument("--surface-solid-dilate-mm", type=float, default=None, metavar="DELTA",
                    help="T96 — solid 길의 S 넓힘 δ (mm, 기본 config 0). --surface-solid-owned 와 함께만")
    # --- T96c — begin (default off)
    ap.add_argument("--surface-solid-shadow-mm", type=float, default=None, metavar="L",
                    help="T96c — 카메라 광선 그림자: 직전 채택 영역 요청의 카메라에서 target pixel 로 투영되고 그 관측 표면 뒤 "
                         "0 < Δz ≤ L (mm) 인 seed (지지면 guard 위 · d_N > τ, d_T ≤ d_N 없음) 도 지운다. 권장 80. "
                         "--surface-solid-owned 와 함께만")
    # --- T96c — end
    # --- T96e — begin (default off)
    ap.add_argument("--surface-removed-sign-free", action="store_true",
                    help="T96e — 손 층 target 제외가 지운 seed (removed 목록: 표면 · 띠 · hull 채우기 · 접촉 여유 · solid · "
                         "그림자) 는 거리 변환 뒤 남은 seed 까지의 양수 거리 |d| 를 받는다 (남은 seed 1.5 voxel 안이라 부호 "
                         "교정이 건너뛰던 것 포함). 남은 seed · 다른 voxel 은 그대로. --target-extent attention-surface 와 함께만. "
                         "기본 off")
    # --- T96e — end
    # --- T96d — begin (D34; default off)
    ap.add_argument("--surface-solid-dn-ever-target", action="store_true",
                    help="T96d — d_N (모든 길의 τ 보호 · solid 길 · 그림자 길) 에서 이 episode 동안 한 번이라도 target (code 1, "
                         "채택 영역) 으로 표시된 기억 칸의 비 target 표본을 뺀다 (newest-wins 로 code 2 가 된 target 자기 "
                         "표면). 라벨 · 표면 · 띠 길의 d_o 는 그대로. --surface-solid-owned 와 함께만. 기본 off")
    # --- T96d — end
    # --- T96b — begin (D28)
    ap.add_argument("--surface-solid-dn-support", default=None, choices=("exclude", "include"),
                    help="T96b — d_N (solid 길의 d_N > τ · d_T ≤ d_N, 표면 · 띠 길의 τ 보호) 에 받침면 표본을 넣는가. exclude "
                         "(기본 config) = 영역 아래 받침면 (R⊥ 의 평면) 에서 RANSAC inlier 문턱 (support_surface."
                         "distance_threshold) 안 표본을 뺀다. include = 모든 비 target 표본 (T96 처음 구현). "
                         "--surface-solid-owned 와 함께만")
    # --- T96b — end
    # --- T96 — end
    # T44c A5 — begin
    ap.add_argument("--target-free-coarse", action="store_true",
                    help="T44c — target 을 지운 거친 계층 (coarse_no_target) 을 한 겹 더 만들어 target-free "
                         "질의의 창 안 합성에 넣는다: min(f, 정적, max(c_free, d), max(d, b)). 같은 공 · 같은 "
                         "--target-exclusion 을 m 단위로 적용하고 non-target 과 공유한 거친 voxel 은 보존. "
                         "기본 off (예전 식 그대로). --target-field-policy exclude-* 와 함께만")
    # T44c A5 — end
    # T44c A6 — begin
    ap.add_argument("--target-free-coarse-sign-floor", choices=("guard", "plane"), default=None,
                    help="T44c A6 — coarse_no_target 의 부호 교정 아래 한계. plane = seed 는 그대로 두고 부호 "
                         "교정만 공의 z_min (지원면 + 여유, 미세 계층과 같은 m) 까지 · guard = seed 제거 "
                         "guard (지원면 + 20 mm) 위만 (A5, 비교용). 기본: config "
                         "esdf.target_free_coarse_sign_floor (= plane, T44c A7). --target-free-coarse 와 함께만")
    # T44c A6 — end
    # T44e A8 — begin
    ap.add_argument("--target-free-coarse-support", choices=("keep", "exclude", "exclude_target"), default=None,
                    help="T44e A8 — coarse_no_target 에 지원면 (table) seed 를 넣는가. exclude = 공 아래 지원면의 "
                         "inlier 점 근거가 있고 non-target 관측과 공유하지 않는 지원면 seed 를 지운다 (테이블은 미세 계층과 "
                         "창 밖 본 합성이 답한다). 기본: config esdf.target_free_coarse_support (= keep). "
                         "--target-free-coarse 와 함께만")
    # T44e A8 — end
    # T44e A9 — begin
    ap.add_argument("--nonauthorized-target-margin", choices=("full", "obstacle"), default=None,
                    help="T44e A9 — 접촉 권한이 없는 link 이 target 을 피하는 여유. full = 지금 (safety_margin 50 mm) · "
                         "obstacle = 일반 obstacle 행이 실제로 받는 여유 (esdf_margin, obstacle_margin > 0 이면 "
                         "max(esdf_margin, obstacle_margin)). 접촉 금지 (unauthorized_link) 는 그대로. "
                         "기본: config contact.nonauthorized_target_margin (= full)")
    # T44e A9 — end
    ap.add_argument("--max-sphere-radius", type=float, default=None, metavar="R",
                    help="제약 모델 구 반지름의 **절대 상한** (m). 팽창까지 끝난 값에 걸린다 "
                         "(팔뚝 기본값 81.2 mm). `--capsule-radius-scale` 과 같은 성질이고, "
                         "덮지 못하면 시작 로그에 크게 찍는다")
    ap.add_argument("--gripper-cover", nargs="?", const="both", default=None,
                    choices=("both", "left", "right"), metavar="HANDS",
                    help="T43 R — 제약 모델의 손바닥 · 손가락에 **내접 덮개 구**를 더한다 "
                         "(collision mesh 바깥 면을 --gripper-cover-max-gap 안으로, 반지름은 그 link "
                         "의 지금 구 최대 이하, 파지 면 쪽으로는 지금 구보다 안 나온다). 값 없이 주면 "
                         "both. 기본 꺼짐 = 예전 모델 그대로. 구 수가 크게 늘어 TO 시간이 는다 (T43R.impl)")
    ap.add_argument("--gripper-cover-max-gap", type=float, default=None, metavar="MM",
                    help="T43 R — 덮개 목표: 바깥 면에서 구 합집합까지 최대 거리 (mm, 기본 2.5). "
                         "--gripper-cover 와 함께만")
    ap.add_argument("--finger-cover", nargs="?", const="both", default=None,
                    choices=("both", "left", "right"), metavar="HANDS",
                    help="T43 FC — 제약 모델의 손가락 구를 **손가락마다 따로** 실제 굵기의 몸통 구로 "
                         "바꾼다 (collision mesh 전부, 파지 면 포함, 넘침 ≤ --finger-cover-overflow; "
                         "손가락 사이는 비어 있다). 손바닥 구는 그대로. 값 없이 주면 both. 기본 꺼짐 = "
                         "예전 모델 그대로 (T43FC.impl)")
    ap.add_argument("--finger-cover-overflow", type=float, default=None, metavar="MM",
                    help="T43 FC — 몸통 구가 손가락 mesh 밖으로 나가는 최대 거리 (mm, 기본 2.5). "
                         "--finger-cover 와 함께만")
    ap.add_argument("--finger-cover-solver", default=None, choices=("greedy", "ilp"),
                    help="T43 FR — 몸통 구 고르기. greedy (기본, FC 그대로) · ilp = 같은 보장 (넘침 · "
                         "전부 덮음) 에서 구 수 최소 (정수계획; 미리 푼 답이 있는 overflow 는 즉시, "
                         "없으면 시작 때 수 분). --finger-cover 와 함께만 (T43FR.impl)")
    ap.add_argument("--finger-cover-gap", type=float, default=None, metavar="MM",
                    help="T43 FR — 손가락 mesh 표본이 구 합집합에서 이만큼 (mm) 안이면 덮인 것으로 친다 "
                         "(기본 0 = 전부 구 안). 구 수가 준다. --finger-cover 와 함께만")
    ap.add_argument("--finger-cover-max-spheres", type=int, default=None, metavar="N",
                    help="T43 FR — 손가락마다 몸통 구 최대 N 개 (greedy 를 N 개에서 멈춤; 덮임 보장 없음). "
                         "기본 제한 없음. --finger-cover 와 함께만")
    # T45 A10 — palm cover (block)
    ap.add_argument("--palm-cover", default="off", choices=("off", "on"),
                    help="T45 A10 — 제약 모델의 손바닥 (ee_left/right) 구를 손바닥 collision mesh 전부를 "
                         "담는 몸통 구로 바꾼다 (--finger-cover 와 같은 계산, 넘침 ≤ --palm-cover-overflow). "
                         "기본 off = 예전 모델 그대로. on: 손바닥 23 → 121 구씩 (T45A10.impl)")
    ap.add_argument("--palm-cover-overflow", type=float, default=None, metavar="MM",
                    help="T45 A10 — 손바닥 몸통 구가 mesh 밖으로 나가는 최대 거리 (mm, 기본 5.0). "
                         "--palm-cover on 과 함께만")
    # AG3S-PRE-CORE-TO SC — palm shell (block)
    ap.add_argument("--palm-shell", default="off", choices=("off", "on", "left", "right"),
                    help="SC — 제약 모델의 손바닥 (ee_left/right) 에 바깥 껍질 구를 맨 뒤에 붙인다: 손바닥 collision 겉면 중 "
                         "손가락 사이 바닥면 (손끝 쪽을 보는 면) 을 뺀 곳을 palm cover 와 같은 계산으로 담고, 손가락 사이 "
                         "바닥면 아래 (사과 자리) 로는 나오지 않는다. 손바닥 축선 구는 그대로. on = 두 손, left · right = 한 손. "
                         "기본 off = 예전 모델 그대로. --palm-cover 와 같이 쓰지 않는다")
    ap.add_argument("--palm-shell-overflow", type=float, default=None, metavar="MM",
                    help="SC — 껍질 구가 mesh 밖으로 나가는 최대 거리 (mm, 기본 5.0). --palm-shell 과 함께만")
    ap.add_argument("--palm-shell-margin", type=float, default=None, metavar="MM",
                    help="SCM — 껍질 구 행 (role palm_shell) 만의 obstacle 여유 (mm): 최근접 표면이 장애물인 껍질 행은 "
                         "max(esdf_margin, 이 값) 을 받는다 (다른 행은 --obstacle-margin 그대로). 기본 = 안 줌 = "
                         "--obstacle-margin 과 같음 (예전과 bit 동일). --palm-shell on/left/right 와 --obstacle-margin > 0 이 "
                         "필요하다. 기록 to.metrics.palm_shell_margin_m. cuRobo 초기값 (--to-gpu-seeds) 은 껍질 행에도 "
                         "--obstacle-margin 을 쓴다")
    # --- T96b — begin (default off, D27)
    ap.add_argument("--palm-cover-margin", type=float, default=None, metavar="MM",
                    help="T96b — 손바닥 덮개 구 행 (role palm_body) 만의 obstacle 여유 (mm): --palm-shell-margin 과 같은 규칙. "
                         "기본 = 안 줌 = --obstacle-margin 과 같음 (예전과 bit 동일). --palm-cover on 과 --obstacle-margin > 0 "
                         "이 필요하다. 기록 to.metrics.palm_cover_margin_m. cuRobo 초기값 (--to-gpu-seeds) 은 덮개 행에도 "
                         "--obstacle-margin 을 쓴다")
    # --- T96b — end
    ap.add_argument("--wrist-cover-overflow", type=float, default=None, metavar="MM",
                    help="T46f A14 — 손목 (arm_5 · arm_6 · FT sensor) 몸통 구가 MJCF collision mesh 밖으로 나가는 "
                         "최대 거리 (mm, 기본 5.0). --links gripper_wrist 와 함께만")
    # --- 목적함수 가중치 (T9) ------------------------------------------------------------
    # **제약이 하나도 활성이 아닌 판에서도 TO 가 청크를 고친다** (실행되는 8 step 안에서 중앙값
    # 2.6°, 최대 8.8°). 그러면 남은 변형은 전부 이 넷이 만든 것이므로, 훑을 수 있어야 한다.
    # 지금까지는 CLI 가 없어 코드를 고쳐야만 실험할 수 있었다. **기본값은 여기 적지 않는다** —
    # `None` 이면 키를 안 넣고 `CostConfig` 의 값이 그대로 쓰인다 (`sphere_options` 와 같은 규약).
    ap.add_argument("--w-track", type=float, default=None, metavar="W",
                    help="정책 청크를 따라가는 항의 가중치 (기본 1.0). **내리면 TO 가 청크를 더 "
                         "자유롭게 바꾼다** — 잡기 동작이 빗나가는 원인을 이 축에서 찾는다")
    ap.add_argument("--w-smooth", type=float, default=None, metavar="W",
                    help="2 차 차분(jerk) 항의 가중치 (기본 0.05). 올리면 궤적이 매끄러워지는 "
                         "대신 청크의 급한 변화(파지 순간의 손목 꺾임)를 깎는다")
    ap.add_argument("--smooth-on-deviation", action="store_true",
                    help="SL11 (benchmark branch) — smoothness 항(--w-smooth)을 계획 경로 자체의 2차 차분 D2(Q) 가 아니라 정책 "
                         "청크에서 벗어난 양의 2차 차분 D2(Q − Q_ref) 에 건다. Q = Q_ref 에서 값 · 기울기가 0 이므로 자유 공간에서 "
                         "정책 청크가 정책 그대로 나온다. --to-multi-seed 와 함께 줄 수 없다. 기본 off")
    ap.add_argument("--observe-only", action="store_true",
                    help="SL11 (benchmark branch, Panda 서버만) — 진단: AG3S · TO · verdict 는 그대로 계산 · 기록하지만 client 에는 "
                         "언제나 정책 action 을 bit 그대로 보내고 HOLD 하지 않는다 (응답 panda/observe 에 TO 가 냈을 verdict · "
                         "action 이 남는다). RB-Y1 서버는 거절. 기본 off")
    ap.add_argument("--gripper-gap-opening", action="store_true",
                    help="SL11 §5 (benchmark branch, Panda 서버만) — grasp latch 가 읽는 측정 개도를 손가락 하나 |q1|/0.04 가 아니라 두 손가락 "
                         "간격 (q1 − q2)/0.08 로 잰다 (두 손가락이 한쪽으로 함께 밀린 쥠을 닫힌 채 빠짐으로 오판하지 않는다). 개도 문턱 "
                         "셋 (empty_below · blocked_gap · hold_empty_below) 을 그 척도로 다시 두고 (robots/panda/description/"
                         "gripper_gap_calibration.json), HSR6 attach-assist 도 reach 검사를 통과해야 한다. 정책에 주는 state 개도 · 손가락 "
                         "모델은 그대로. RB-Y1 서버는 거절. 기본 off")
    ap.add_argument("--oracle-latch", action="store_true",
                    help="SL14 (benchmark branch, Panda 서버만, 진단 — 채택 후보 아님) — grasp latch 의 attach · detach 를 MuJoCo 정답으로 "
                         "바꾼다. client 가 요청마다 보내는 ag3s/oracle_grasp = {held, target_body} (대상 물체 geom 이 왼손가락 · 오른손가락 "
                         "geom 둘 다와 접촉 중) 가 참인데 latch 가 HELD 가 아니면 attach 하고 (쥔 물체 = 조작 대상 기하, 없으면 직전 "
                         "latch 대상 · attention target; reach 문은 묻지 않는다), 거짓인데 HELD 면 detach 하고 SEARCHING 으로 되돌린다. "
                         "HELD 동안 attach 회수 · 놓음 · slip 판정은 정답만 따른다. 증거 latch 는 그대로 돌고 기록 panda/grasp.oracle "
                         "에 {held, overrode, evidence_state} 가 남는다. 짝이 되는 client 는 --oracle-grasp. RB-Y1 서버는 거절. 기본 off")
    ap.add_argument("--placed-rearm", action="store_true",
                    help="SL14 (benchmark branch, Panda 서버만) — grasp latch 의 PLACED 를 흡수 상태로 두지 않는다: PLACED 에서 측정 개도가 "
                         "열려 있으면 (≥ gripper_closed_below) SEARCHING 으로 돌아가 조작 대상 잠금 → LATCHED → CLOSING → HELD 를 평소 증거 "
                         "검사로 다시 거친다 (놓았다가 다시 쥐는 VLA 에서 두 번째 쥠이 attach 되지 않는 문제). 기록 panda/grasp.rearm. "
                         "RB-Y1 서버는 거절. 기본 off")
    ap.add_argument("--grasp-opening-rule", action="store_true",
                    help="SL14 (benchmark branch, Panda 서버만) — grasp latch 의 attach · detach 를 개도와 명령만 쓰는 단순 규칙으로 바꾼다: "
                         "CLOSING · LATCHED · PLACED 에서 마지막 실행 gripper 명령이 닫힘 ∧ 개도 정지 (settled) ∧ 측정 개도 ≥ 0.03 ∧ 손 – "
                         "target 거리 ≤ reach (120 mm) 이면 attach (blocked · not_empty · dropped · manipulated 검사 없음). HELD 에서는 "
                         "(열림 명령 ∧ 개도 > attach 개도 + 0.02) 또는 개도 < 0.02 (빈손) 이면 detach 하고 LATCHED 로 가 다시 쥐기를 허용한다 "
                         "(T34 attach 회수 · 놓음 · slip 판정은 쓰지 않는다). 기록 panda/grasp.opening_rule. RB-Y1 서버는 거절. 기본 off")
    ap.add_argument("--w-continuity", type=float, default=None, metavar="W",
                    help="앞 청크의 겹치는 꼬리와의 연속성 항 (기본 0.5). **0 이면 그 항이 "
                         "아예 없어진다** (`refiner` 가 그때 이전 청크를 안 쓴다)")
    ap.add_argument("--w-slack", type=float, default=None, metavar="W",
                    help="제약 위반 slack 의 선형 벌점 (기본 1e3). `w_track` 보다 커야 하고 "
                         "(안 그러면 최적화기가 위반을 사는 편이 싸다) config 가 그것을 검사한다")
    ap.add_argument("--no-safe", action="store_true",
                    help="AG3S+TO 를 감싸지 않는다. 기존 서빙과 동일")
    ap.add_argument("--shadow", action="store_true",
                    help="shadow 실행(T5). **서버가 하는 일은 하나도 줄지 않는다** — AG3S 지각·"
                         "ESDF·SQP·판정이 그대로 돌고 응답의 `actions` 도 그대로 refined 다. "
                         "달라지는 것은 응답에 정책 **원본** 청크를 `actions_reference` 로 함께 "
                         "싣는 것뿐이고, 그것을 실행할지는 로컬이 고른다 "
                         "(`pi05_infer.py --safe-shadow`). 로컬도 켜야 한다 — 짝이 안 맞으면 "
                         "클라이언트가 즉시 죽는다")
    ap.add_argument("--allow-uncertified", action="store_true",
                    help="AG3S 가 기하를 인증하지 못한 프레임도 safe 로 볼지. 기본은 보지 않는다")
    ap.add_argument("--no-attention", action="store_true",
                    help="attention 추출을 끈다 (체크포인트를 한 번 더 로드하지 않는다). AG3S 는 "
                         "target 없이 돌아 제약이 더 보수적이 된다")
    # SUBTASK-g — gate 는 **기본 on** 이다. 세 값: None(안 줌 = 기본 on) · True(`--subtask-gate`
    # 명시) · False(`--no-subtask-gate`). 명시와 기본을 구별해야 `--no-attention` 등과의 조합에서
    # "명시 → 오류, 기본 → gate 끄고 한 줄" 을 가를 수 있다 (`reject_bad_flag_combinations`,
    # `resolve_subtask_gate`). 둘을 같이 주면 argparse 가 거절한다.
    gate = ap.add_mutually_exclusive_group()
    gate.add_argument("--subtask-gate", dest="subtask_gate", action="store_const", const=True,
                      default=None,
                      help="SUBTASK-c: subtask label (kv_L4 probe, attention 서버가 싣는다) 이 확정 "
                           "place/home 이면 AG3S 가 새 조작 대상을 채택하지도 바꾸지도 않는다 "
                           "(attention target 을 carve 하지 않는다). PLACED 뒤 home 이면 놓인 대상을 "
                           "푼다. SUBTASK-g 부터 **기본 on** — 이 flag 는 호환용이고, 명시하면 "
                           "label 이 없는 조합 (--no-safe · --no-attention · --no-perception) 을 "
                           "오류로 거절한다")
    gate.add_argument("--no-subtask-gate", dest="subtask_gate", action="store_const", const=False,
                      help="subtask gate 를 끈다 (SUBTASK-g 전 기본) — label 은 기록만 하고 결정은 "
                           "label 과 무관하다")
    ap.add_argument("--subtask-probe", default=None, metavar="NPZ",
                    help="subtask probe asset (`clustering.subtask_probe_path`). 안 주면 동봉 "
                         "AG3S/ag3s/asset/subtask_probe/kv_L4_v1.npz")
    # --- T92 — begin
    ap.add_argument("--subtask-from-latch", action="store_true",
                    help="T92 — 3 단계 gate 의 label (pick · place · home) 을 kv_L4_v1 probe 대신 이번 요청의 grasp latch phase 에서 "
                         "만든다 (SEARCHING · LATCHED · CLOSING → pick, HELD → place, PLACED → home; phase 를 모르면 label 없음). "
                         "학습한 분류기 없이 물리 신호 (측정 개도 · 실행 feedback) 로만 단계가 정해진다. AG3S 의 debounce 는 그대로. "
                         "probe 는 계속 계산돼도 gate 에는 안 들어간다. 기록 summary_json.subtask_source=\"latch\". "
                         "--no-subtask-gate · --hsr5 · --hsr-gt-stage 와는 함께 못 준다. 기본 off")
    # --- T92 — end
    # --- T91c — begin
    ap.add_argument("--subtask-from-phase-machine", action="store_true",
                    help="T91c — 3 단계 gate 의 label (pick · place · home) 을 T91b 단계 인식기 (PhaseMachine) 의 5 단계에서 만든다 "
                         "(approach · grasp → pick, carry · place → place, retreat → home). 입력은 물리 신호뿐이다: 쥐는 손의 측정 개도 · "
                         "손 EE site · ATS target / 목적지 중심 (직전 요청 값) · VLA chunk 의 gripper 열 · 손목 카메라 depth 의 손가락 사이 "
                         "표면 비율 (요청의 ag3s/depth/wrist_cam_l|r). 빈손으로 닫은 것은 carry 로 읽지 않는다. 학습한 분류기 없음, "
                         "AG3S 의 debounce 는 그대로. 기록 summary_json.subtask_source=\"phase_machine\" + phase_machine. "
                         "--subtask-from-latch · --hsr5 · --hsr-gt-stage · --no-subtask-gate 와는 함께 못 준다. 기본 off")
    # --- T91c — end
    # --- T93 — begin
    ap.add_argument("--fm-guide", action="store_true",
                    help="T93 — VLA (pi0.5) flow-matching 샘플링을 TrajOpt 와 같은 거리장 충돌 비용으로 유도한다. 요청마다 VLA 를 한 번 "
                         "샘플링해 (noise 를 명시적으로 기록) TrajOpt reference 의 위반 > 0 이면 같은 관측 · 같은 noise 로 다시 샘플링하되 "
                         "flow 단계마다 x0 예측의 충돌 비용 gradient 로 밀고, 유도 chunk 의 위반이 더 낮으면 그것을 reference 로 쓴다 "
                         "(TrajOpt · HOLD 판정 · gripper 열은 그대로). 위반 ≤ 0 인 요청은 꺼진 서버와 bit 동일. "
                         "기록 to.metrics.fm_guide. --no-safe · --no-perception 과는 함께 못 준다. 기본 off")
    ap.add_argument("--fm-guide-scale", type=float, default=None, metavar="LAMBDA",
                    help="T93 — x_next -= LAMBDA * g (g = 비용 gradient 를 x 공간으로 되돌린 것). 기본 "
                         f"{FM_GUIDE_DEFAULTS['scale']}. --fm-guide 와 함께만")
    ap.add_argument("--fm-guide-steps", type=int, default=None, metavar="N",
                    help="T93 — 유도하는 flow 단계 = 마지막 N 개 (전체 단계 수 이상이면 전부). 기본 "
                         f"{FM_GUIDE_DEFAULTS['steps']}. --fm-guide 와 함께만")
    ap.add_argument("--fm-guide-max-step-rad", type=float, default=None, metavar="RAD",
                    help="T93 — 한 flow 단계에서 한 관절 열이 유도로 바뀌는 상한 (rad, 물리 공간). 기본 "
                         f"{FM_GUIDE_DEFAULTS['max_step_rad']}. --fm-guide 와 함께만")
    ap.add_argument("--fm-guide-sweep", default=None, metavar="SCALE:STEPS:MAXSTEP[,...]",
                    help="T93 smoke 전용 (기본 off) — 위반 > 0 인 요청을 이 설정들로도 다시 샘플링하고 pure_callback 변형의 지연도 재서 "
                         "to.metrics.fm_guide.sweep 에만 기록한다. 쓰는 chunk 는 바뀌지 않는다. --fm-guide 와 함께만")
    # --- T93 — end
    # T46c A12 (W1) — begin
    ap.add_argument("--placed-no-seed-certify", action="store_true",
                    help="T46c W1 — PLACED 뒤 확정 label home (subtask gate on) 에서 grounding 이 "
                         "no_seed (attention 상위 seed 가 모두 지지면 위) 인 frame 을 SUBTASK-f 의 "
                         "no_admissible 과 같은 조건 (valid ∧ carve 없음) 으로 인증한다 "
                         "(clustering.placed_no_seed_certify). 인증은 'uncertified' 사유만 없앤다 — "
                         "위반 행이 있으면 그대로 HOLD. 기본 off")
    # T46c A12 (W1) — end
    ap.add_argument("--record-constraints", default=None, metavar="DIR",
                    help="청크마다 AG3S 중간 산출물(attention·grounding·거리장·제약 여유)을 "
                         "npz 로 남긴다. `--safe-remote` 청크는 이것들을 응답에 싣지 않으므로, "
                         "서버 쪽 파이프라인을 진단하는 유일한 자리다 — 로컬 "
                         "`--record-constraints`(`AG3S/ag3s/experiments/sources/constraint_record.py`)"
                         "와 같은 형식")
    ap.add_argument("--record-constraints-esdf", choices=("none", "occupancy", "full"),
                    default="full")
    ap.add_argument("--esdf-backend", choices=("legacy", "curobo"), default="legacy",
                    help="어느 필드 구현이 돌 것인가. `curobo` 는 cuRobo Mapper 가 필요하므로 "
                         "`.venv-openpi-live` 에서 띄워야 한다. T0 의 즉시 실패 조건이 "
                         "legacy backend 호출이므로 통합 테스트에서는 `curobo` 여야 한다")
    ap.add_argument("--fine-voxel", type=float, default=0.005,
                    help="`--esdf-backend curobo` 의 미세 계층 복셀 (m). 0 이면 단일 계층")
    ap.add_argument("--tsdf-voxel", type=float, default=0.005,
                    help="`--esdf-backend curobo` 의 TSDF 복셀 (m)")
    ap.add_argument("--attached-sign-threshold", type=float, default=1.5,
                    help="쥔 물체 복셀에서 부호를 양수로 강제할지 가르는 문턱 (복셀 단위). "
                         "실제 파지 sweep 으로 정한 값이 1.5 다")
    ap.add_argument("--max-field-age-sec", type=float, default=None,
                    help="거리장이 몇 초까지 쓸 만한가. **기본값은 미정(None)** 이고 그때는 "
                         "stale 판정을 하지 않고 응답에 staleness_checked=false 를 싣는다. "
                         "추측으로 정하지 않는다 (F14)")
    ap.add_argument("--self-filter-inflation-link", nargs="+", default=(),
                    metavar="LINK_OR_GROUP=M",
                    help="**자기 필터** 의 link 별 inflation (미터, T19). 키는 link 이름 또는 "
                         "arms · gripper (우선순위 arms < gripper < link). 적지 않은 link 는 "
                         "pointcloud.self_filter_inflation (코드 기본 0.05) 을 쓴다. 안 주면 "
                         "지금과 같다. 제약 모델의 --sphere-* 와 다른 모델이다. 예: "
                         "--self-filter-inflation-link gripper=0.01")
    ap.add_argument("--self-filter-target-guard", type=float, default=None, metavar="R",
                    help="직전 프레임에 확정한 target centroid 반경 R (미터) 안에서는 자기 필터가 "
                         "inflation 0 (구 실제 반지름) 으로만 지운다 — 예외가 아니다, 로봇 구 "
                         "내부 점은 여전히 지운다 (T19). 안 주면 코드 기본값 (0 = 끔)")
    # --- RBY1-REAL (2026-11-15) — begin: 실물 RB-Y1 손 (gripper · bracket · 손목 카메라) 을 자기 필터에. 기본 off
    ap.add_argument("--self-filter-hand-capsules", default=None, metavar="JSON",
                    help="RBY1-REAL — 실물 손 근사 capsule JSON (integration/rby1/real/calib/results/hand_capsules_v1.json "
                         "형식: sides.<left|right>.capsules[{a, b, radius, role?}], link_<side>_arm_6 frame, m) 의 "
                         "capsule 을 **자기 필터 모델에만** 더한다 (MJCF 손 덮개는 그대로 두고 합집합 — 지우는 점만 "
                         "늘어난다). 제약 모델 · TrajOpt 는 바뀌지 않는다. 실물 손이 MuJoCo 손과 달라 (custom bracket · "
                         "손목 카메라 위치 · 왼손 손가락 ~11 cm 김) 손목 카메라가 보는 자기 손이 장애물로 새는 것을 막는다. "
                         "--robot rby1 만. 기본 (안 줌) = 지금과 같다")
    ap.add_argument("--self-filter-hand-fingers", default="both", choices=("both", "left", "right", "none"),
                    help="RBY1-REAL — --self-filter-hand-capsules 의 role 'fingers' capsule (손가락 구간을 덮는 굵은 "
                         "원기둥, 점으로 맞춘 것이 아님) 을 어느 손에 넣을지. 쥐는 손에 넣으면 손가락 사이의 target 점도 "
                         "지운다 — 그 손은 MJCF 손가락 덮개에 맡기고 빼는 것이 맞다. 기본 both (JSON 그대로)")
    # --- RBY1-REAL — end
    ap.add_argument("--held-body-cover", action="store_true",
                    help="T43 R2 — 쥔 과일의 질의 구가 몸통 전체 (바닥 반구 포함) 를 덮는다: 맞춘 구 + "
                         "받침면까지 내린 바닥 구 + 미끄럼 5 mm. J1 lift 는 몸통이 받침면 + 띠 + "
                         "10 mm 안일 때만 (파지 · 들어 올림 · 내려놓기). 기본 off = T43 전과 같다")
    # --- T43 T ---------------------------------------------------------------------------
    ap.add_argument("--closing-keep-geometry", action="store_true",
                    help="T43 T step 2 — 닫는 동안 (closing, attach 전) 조작 대상 기하를 그 프레임 관측으로 "
                         "바꾸지 않는다: 닫기 전 기하 (물체 전체) 가 carve-out 과 attach snapshot 에 남는다. "
                         "기본 off (T30: 동결 중 기하가 관측을 따라감)")
    ap.add_argument("--kept-geometry-follow", action="store_true",
                    help="IFG-FOLLOW — 쥐기 직전 · 닫는 중 (attach 전) 유지한 조작 대상 기하 (subset · unsplit · "
                         "closing kept · occluded) 를 이번 프레임의 지지면 아닌 점에 반지름 고정 구를 맞춰 평행 "
                         "이동한다 (손에 밀린 과일을 따라간다). 기본 off")
    ap.add_argument("--latched-identity-hold", action="store_true",
                    help="T43 T 3(a) — grasp latch 가 pick 대상을 잠근 동안 (LATCHED · CLOSING) 조작 대상 "
                         "정체는 '안 보임' 만으로 바뀌지 않는다: 물체가 사라졌다는 증거 (제자리 cluster 가 "
                         "다르고 손이 비켜 있음) 나 손이 도전자로 간 증거가 있을 때만 switch 를 센다. "
                         "기본 off")
    # T81 — begin
    ap.add_argument("--target-vacancy-release", action="store_true",
                    help="T81 — 쥐기 전 (latch searching · latched · closing, attach 없음) 조작 대상의 옛 점을 이번 요청 depth "
                         "에 투영해 비어 있음 (광선이 옛 위치를 지나 뒤에 닿음) 이 연속 2 요청이면 target 을 놓고 같은 요청에서 "
                         "다시 고른다 (옛 위치 200 mm 안 후보 먼저). 손 가림 · 쥐는 중 고정 · 잠근 정체 유지보다 먼저. 기본 off")
    ap.add_argument("--target-vacancy-delta-mm", type=float, default=None, metavar="MM",
                    help="T81 δ — |관측 depth − 점 depth| ≤ δ 이면 있음 (기본 config 값)")
    ap.add_argument("--target-vacancy-p-empty", type=float, default=None, metavar="P",
                    help="T81 — 비어 있음 비율 ≥ P 일 때만 그 요청이 '비어 있음' (기본 config 값)")
    ap.add_argument("--target-vacancy-p-present", type=float, default=None, metavar="P",
                    help="T81 — 있음 비율 ≤ P 일 때만 그 요청이 '비어 있음' (기본 config 값)")
    ap.add_argument("--target-vacancy-min-points", type=int, default=None, metavar="M",
                    help="T81 — 판정 가능한 점이 M 개 미만이면 판단 불가 (기본 config 값)")
    ap.add_argument("--target-vacancy-samples", type=int, default=None, metavar="N",
                    help="T81 — 옛 위치 표본 점 수 상한 (기본 config 값)")
    # T81 — end
    # SL8b — begin
    ap.add_argument("--identity-switch-window", type=int, default=None, metavar="W",
                    help="SL8b — target 교체를 '같은 도전자가 연속 N 프레임' 대신 '최근 W 번의 grounding 호출 중 "
                         "--identity-switch-votes 번 이상 1위' 로 센다 (표를 못 얻은 호출은 count 를 0 으로 만들지 "
                         "않고 창에서 밀려 난다). 기본 off = 연속 규칙")
    ap.add_argument("--identity-switch-votes", type=int, default=None, metavar="M",
                    help="SL8b — 창 투표의 교체 표 수 (--identity-switch-window 필요, 기본 config 값 3)")
    ap.add_argument("--identity-attention-release", type=int, default=None, metavar="K",
                    help="SL8b — 쥐기 전 (유지 중 · 동결 아님 · latch 아님) 이번 frame seed 의 attention 이 유지 물체의 "
                         "마지막 형상에서 --identity-attention-radius-mm 밖에 있는 비율의 최근 K 호출 평균이 "
                         "--identity-attention-off-frac 이상이면 고정을 푼다: seed attention 질량의 50%% 이상을 가진 "
                         "admissible cluster 로 교체, 없으면 target 없음. 기본 off")
    ap.add_argument("--identity-attention-off-frac", type=float, default=None, metavar="F",
                    help="SL8b — 해제 문턱 (--identity-attention-release 필요, 기본 config 값 0.7)")
    ap.add_argument("--identity-attention-radius-mm", type=float, default=None, metavar="MM",
                    help="SL8b — seed 가 유지 물체 위라고 보는 거리 (--identity-attention-release 필요, 기본 15)")
    # SL8b — end
    ap.add_argument("--refused-identity-release", type=int, default=None, metavar="N",
                    help="T43 T 3(b) — exclusion 관문이 조작 대상을 목적지 겹침으로 N 프레임 연속 "
                         "거절하면 그 정체를 놓고 first 로 다시 고른다. 기본 off")
    ap.add_argument("--supported-max-bottom-mm", type=float, default=None, metavar="MM",
                    help="T43 T 3(c) — 후보 cluster 의 가장 낮은 점이 받침면 위 MM 보다 높고 손에 "
                         "있지도 않으면 (손 구 hand_occlusion_reach 밖) admissible 이 아니다 (허들 막대 "
                         "윗부분 · crate 테두리). 받침면 아래에만 있는 것도. 기본 off. 근거값 60")
    ap.add_argument("--held-slip-detach", action="store_true",
                    help="T43 Z3 — 쥔 물체가 gripper 가 닫힌 채 손에서 빠지면 detach 한다: 측정 개도가 "
                         "attach 순간보다 0.05 이상 더 닫히고 마지막 실행 명령과의 차가 0.05 아래인 요청이 "
                         "2 번 연속이면 latch 가 PLACED 로 가고 그 뒤 물체는 장면 물체다 (쥔 구 · body "
                         "cover 없음). 실행 피드백만 본다. 기본 off = Z3 전과 같다")
    # T46g — begin
    ap.add_argument("--latch-reach-hand-relative", action="store_true",
                    help="T46g (SL5b) — 조작 대상이 이번에 관측되지 않았으면 (occluded) grasp latch 의 "
                         "reach 를 마지막 관측 centroid 를 그 관측 frame 의 자세에서 손바닥 (hold link) 에 "
                         "붙여 지금 자세로 옮긴 점에서 잰다 (AG3S.attach 의 reach 관문도 같은 점). 관측된 "
                         "프레임 · 문턱 (120 mm) · 다른 check 는 그대로. 기록: grasp.evidence.reach_source "
                         "(observed|hand_relative) · reach_observed_mm · reach_hand_relative_mm. 기본 off "
                         "= T46g 전과 같다")
    ap.add_argument("--latch-reach-kept-unseen", action="store_true",
                    help="IFG-HSR — 손을 닫는 동안 유지한 닫기 전 형상 (closing_keep_geometry) 을 관측으로 세지 "
                         "않는다: 그 frame 은 손 자세 기록을 바꾸지 않고, 손 기준 reach 를 적용한다. "
                         "--latch-reach-hand-relative 와 함께만. 기본 off = T46g 그대로")
    ap.add_argument("--latch-carry-from-closing", action="store_true",
                    help="IFG-HSR2 — 손 기준 reach 가 관측 centroid 를 손과 함께 옮기기 시작하는 자세를, 관측 frame 이 "
                         "닫기 시작한 요청보다 앞서면 닫기 시작한 요청의 자세로 한다 (attach 스냅샷 자세도 같다). "
                         "닫기 전에는 물체가 손을 따라 움직이지 않는다. --latch-reach-hand-relative 와 함께만. 기본 off")
    # T46g — end
    # T57-A — begin
    ap.add_argument("--attention-source", default=None, metavar="SPEC",
                    help="T57-A — AG3S 에 들어가는 attention 의 셀. action:<mean|first|last>:L<l>H<h> (action "
                         "query, Euler step 0) 또는 noun_target:L<l>H<h> (prompt 의 target 명사 token 행, prefix "
                         "pass, raw σ0 k1 — T57 단계 1 N 은 noun_target:L10H7; T61 선택은 action:mean:L10H7). "
                         "명사를 못 찾은 요청은 attention 이 비고 (합성하지 않는다) 사유가 기록된다. 응답 · "
                         "summary_json 에 attention_source. 기본 (안 줌) = action:last:L8H2, T57 전과 같다. "
                         # --- T90 — begin
                         "T90: hidden_probe[:NPZ] — T86 hidden image-patch probe (카메라별 layer 의 image token hidden → "
                         "p(target), 같은 prefix forward · 추가 forward 없음) 를 attention 지도 자리에 넣는다. NPZ 를 안 주면 "
                         "AG3S/ag3s/asset/target_probe/t86_hidden_probe.npz. prompt 는 hidden 으로만 본다 (명사 lookup 은 "
                         "target 이 있는지만 정한다). 기록 attention_source: spec · layers · asset_md5 · ms · max_score"
                         # --- T90 — end
                         )
    # --- RBY1-REAL (2026-11-15) — begin: noun_target 의 명사 규칙. 기본 fruit = T57-A 그대로
    ap.add_argument("--latch-revoke-chunks", type=int, default=None, metavar="N",
                    help="RBY1-REAL (기본 off = LatchConfig 기본 4): attach 뒤 '정말 쥐고 있나' (observed_elsewhere · "
                         "not_following · opening) 를 보는 실행 청크 수. 0 = attach 뒤 관측으로 떼지 않는다 (놓기는 개도로). "
                         "실물 head stereo 가 블록 자리의 잡음을 '아직 테이블에 있다' 로 봐 attach 가 풀렸다 (11-15 재생). --robot rby1 만")
    # RBY1-REAL RGL / RCC (2026-11-20, basket_left 60 ep replay) — begin
    ap.add_argument("--real-gripper-latch", action="store_true",
                    help="RBY1-REAL RGL (실물 RB-Y1 만, 기본 off = LatchConfig 기본): grasp latch 의 개도 증거 not_empty "
                         "(개도 >= empty_below 0.10) 와 blocked (개도 - 명령 >= 0.05) 를 끈다 (empty_below = blocked_gap = 0). "
                         "두 문턱은 MJCF 손가락 범위로 정한 값이다. 실물 그리퍼가 종이컵을 쥐면 정규화 개도가 왼손 0.015-0.07 "
                         "(11-19 60 ep, 중앙값 0.035) · 오른손 0.003-0.008 (11-15) 이라 빈손 닫힘과 구별되지 않는다 -> 쥠 = 닫힘 명령 "
                         "∧ 정지 ∧ reach. 근거 outputs/2026-11-20_rby1_real_basket_left_ag3s")
    ap.add_argument("--latch-carry-closing-only", action="store_true",
                    help="RBY1-REAL RCC (실물 RB-Y1 만, --latch-carry-from-closing 과 함께, 기본 off): 손 기준 reach 가 관측 "
                         "centroid 를 손과 함께 옮기는 것은 이번 닫기 시도가 CLOSING 에 들어간 뒤만이다. 그 전 (SEARCHING · "
                         "LATCHED) 에는 물체가 손을 따라 움직이지 않으므로 관측 reach 를 쓴다. 기존 flag 는 CLOSING 기록이 없으면 "
                         "관측 frame 부터 옮겨, 접근 동작 전체가 들고 옮긴 것으로 계산됐다 (basket_left ep036: 관측 50 mm -> 168 mm)")
    # RBY1-REAL RGL / RCC — end
    ap.add_argument("--real-carry-attach", action="store_true",
                    help="RBY1-REAL RCV (실물 RB-Y1 만, 기본 off): 실물 그리퍼가 닫히면 (측정 개도 < 0.3, 닫힘 명령, 이번 시도에서 "
                         "한 번 열렸던 뒤) 손바닥에 알려진 부피를 붙인다 — 손가락 중심에서 받침면까지 세운 구 기둥 "
                         "(--real-carry-radius-mm). 증거 latch · 관측 기하를 기다리지 않는다. 다시 열리면 뗀다. 근거: basket_left "
                         "병 주입 replay (H6B) 에서 든 컵이 첫 위협 12/12 를 그대로 박았다 — latch HELD 는 나르는 요청의 41 %%, "
                         "HELD 구는 컵 조각 (6.5 cm 어긋남) 이라 컵 아래쪽을 덮지 않았다")
    ap.add_argument("--real-carry-radius-mm", type=float, default=None, metavar="MM",
                    help="RCV 기둥 구 반지름 (기본 35: admissibility 는 폭 <= 그리퍼 최대 개도 71.5 mm). --real-carry-attach 와 함께만")
    ap.add_argument("--constraint-sphere-trim", nargs="+", default=None, metavar="LINK=Z",
                    help="RBY1-REAL (기본 off): 제약 모델에서 LINK 의 구 중 link frame 아래면 (z_c - r) 이 Z (m) 보다 낮은 것을 뺀다. "
                         "실물 오른손가락이 MJCF 보다 약 21 mm 짧다: ee_finger_r1=-0.0402 ee_finger_r2=-0.0402. --robot rby1 만")
    ap.add_argument("--noun-rule", default="fruit", choices=("fruit", "libero"),
                    help="RBY1-REAL — noun_target attention (· task probe) 의 target 명사를 prompt 에서 찾는 규칙. "
                         "fruit (기본) = T57-A: 과일 이름 하나 + 'basket' (그 밖의 prompt 는 명사를 못 찾아 attention 이 "
                         "빈다). libero = SL6 B1 규칙 먼저 ('pick up the <target> ... and place it <prep> the <dest>' 의 "
                         "head word, 예: 'Pick up the red block and place it in the basket' → block), 안 맞으면 fruit 규칙. "
                         "--robot rby1 만 (Panda 서버는 자기 규칙을 쓴다)")
    # --- RBY1-REAL — end
    gate = ap.add_mutually_exclusive_group()
    gate.add_argument("--task-gate", action="store_true",
                      help="T57 단계 2 — HELD 중 task-aware 실행 gate: grasp latch 가 HELD 인데 명사 token probe "
                           "(T55 prereg: target 명사 token 의 layer 5 V · logistic · τ 0.3 · p 1 · noun_ok 필요) 가 "
                           "통과하지 않으면 그 청크를 HOLD (verdict kind task_not_ready). HELD 가 아니면 차단하지 "
                           "않는다. attach/detach · TargetConfirm · Phase 는 그대로. 추론은 HOLD 중에도 요청마다 "
                           "계속된다. 기본 off")
    gate.add_argument("--task-gate-shadow", action="store_true",
                      help="T57 단계 2 shadow — gate 와 같은 값 (probe_p · task_ready · noun_ok · latch_state · "
                           "task_gate_applied) 을 요청마다 계산해 기록만 한다 (HOLD 하지 않는다). 추가 계산 비용이 "
                           "있다 (target 행 V gather + logistic). 기본 off")
    ap.add_argument("--task-probe", default=None, metavar="NPZ",
                    help="T57 단계 2 의 명사 probe. 안 주면 $AG3S_STORAGE_ROOT/" + "<T55 run>/verify/T55/"
                         "noun_probe.npz (T55 prereg). md5 가 prereg 의 값과 다르면 거절한다")
    # T57-A — end
    # IFG-S2SERVE — begin
    ap.add_argument("--confidence-gate", choices=("off", "on"), default="off",
                    help="IFG-S2SERVE — feature 기억 신뢰도 경보 (IFG R11, LOCK arms.confidence_gate): 서버가 고른 "
                         "attention 표면 영역 (top1-only-ns:N, FK 구 mask) 의 prefix layer-8 feature 와 직전 frame 기억 "
                         "(chain) 의 cos 이 문턱 아래면 그 frame 의 target 접촉 예외를 보류한다 (target 을 장애물로 "
                         "유지, 쥔 동안은 적용 안 함). --attention-source noun_target:L10H7 필요. 기록: summary_json "
                         "confidence_gate. 기본 off")
    ap.add_argument("--confidence-gate-threshold", type=float, default=None, metavar="S",
                    help="IFG-S2SERVE — 경보 문턱. 안 주면 LOCK 값 0.5904207590672415 (dev 점수 10 백분위)")
    ap.add_argument("--held-3d-rule", choices=("off", "on"), default="off",
                    help="IFG-S2SERVE — 학습 없는 3D 쥠 규칙 (IFG-S2FK 고정): grip < 0.9 이고 target 중심 (직전 "
                         "요청의 grounding) ↔ 손 대리점 (link_*_arm_6 아래 body 평균, --model-xml FK) 거리 ≤ "
                         "--held-3d-max-m 이면 쥠 (target 없으면 gripper 만). grasp latch 의 attach 조건에 AND. "
                         "revoke · 놓기는 그대로. 기록: grasp.held_3d. 기본 off")
    ap.add_argument("--held-3d-max-m", type=float, default=None, metavar="M",
                    help="IFG-S2SERVE — 3D 쥠 규칙의 거리 상한 (m). 안 주면 0.0813 + 0.05 = 0.1313 (IFG-S2FK)")
    # IFG-S2SERVE — end
    ap.add_argument("--held-cover-cap-mm", type=float, default=None, metavar="MM",
                    help="T43 Z6 — attach 때 쥔 질의 구 (body cover sphere · segments, H2 덮개 모두) 의 "
                         "반지름 ≤ 관측 반폭 (attach 시점 target cluster 의 맞춘 반지름) + MM, 각 구 중심은 "
                         "관측 몸통 중심에서 MM 안 (당김), 같은 구 · 다른 구 안에 든 구 제거. self-filter "
                         "구는 그대로. 길쭉한 물체는 걸지 않는다. 기본 off. 근거값 10")
    ap.add_argument("--hold-follow-to", type=int, default=None, metavar="N",
                    help="T43 Z6 — HOLD 대신 TO refined chunk 실행 (verdict kind follow_to): HOLD 사유가 "
                         "collision 뿐이고 그 행이 전부 margin 안쪽 (ESDF − r ≥ 0) 이며 최소 clearance 가 "
                         "현재 상태 (q_now) 보다 작지 않고 refined 가 정책 reference 와 다를 때. 스스로 "
                         "인증된 청크 뒤로 최대 N 청크. 기본 off")
    ap.add_argument("--held-hand-exempt", action="store_true",
                    help="V11AB-pb4 (benchmark branch): while the grasp latch is HELD, the grasping hand's contact-link "
                         "rows whose nearest surface is the manipulated object are dropped (the hand cannot collide "
                         "with what it holds). Off = V11AB")
    ap.add_argument("--no-target-certify", action="store_true",
                    help="SL-PE6 — target 이 없고 (no_target) latch 가 SEARCHING, 접촉 권한 · target-free 제외가 없으며 나머지 기하가 "
                         "인증된 frame 을 미인증 HOLD 대신 '모든 표면이 장애물' 로 인증 (verdict no_target_strict = 실행)")
    ap.add_argument("--occluded-certify", action="store_true",
                    help="SL-GTTO6 F5 (benchmark branch): the TO (pass-through when clear, the solve status) reads a frame "
                         "the verdict already executes as occluded_target (no target this frame, the rest of the geometry "
                         "certified, the manipulated object occluded with its contact permission kept) as certified. "
                         "The collision check is unchanged. Off = as before")
    ap.add_argument("--ee-action-qp", action="store_true",
                    help="SL-GTTO9 F7 (benchmark branch, --robot panda only): when the policy chunk is not passed through, "
                         "the TO solves min ||Da||^2 over the policy's own OSC action rows (robot adapter's linear map "
                         "Da -> joint chunk through the OSC response model and the EE Jacobian) with the same collision "
                         "rows and the action box |a| <= 1, instead of the joint-space SQP; the server sends a_ref + Da "
                         "(no conversion C on those rows). Final check and verdict unchanged. Off = as before")
    ap.add_argument("--grasp-zone-release", action="store_true",
                    help="SL-GTTO5 F4 (benchmark branch): while the grasp latch is LATCHED / CLOSING, the grasping hand's "
                         "contact-link rows whose sphere centre lies within --grasp-zone-radius-mm (horizontal) of the "
                         "manipulated object are released whatever surface is nearest (target, support, container wall, "
                         "neighbour) -- cuRobo plan_grasp's final approach without hand-world collision. Arm rows and rows "
                         "outside the zone keep their margins. Record to.grasp_contact.zone_release_rows. Off = as before")
    ap.add_argument("--held-beneath-hand", action="store_true",
                    help="SL-GTTO7 F3b (benchmark branch, with --held-beneath-contact): the grasping hand's contact-link "
                         "rows (palm + fingers) get the held object's beneath test too -- nearest surface within 45 deg "
                         "of straight down and inside the held object's xy footprint + 1 voxel -> cannot bind (placing "
                         "lowers the fingers onto the plate / support). Arm rows and surfaces beside or above unchanged. "
                         "Record to.held_beneath_contact.hand_rows_released. Off = as before")
    ap.add_argument("--held-beneath-contact", action="store_true",
                    help="SL-GTTO4 F3 (benchmark branch): while the grasp latch is HELD with an attached held object, "
                         "SL6-H's placement-contact rule without HSR6 — the held object's own query rows whose nearest "
                         "surface lies beneath it (gradient within 45° of up, inside its xy footprint + 1 voxel) cannot "
                         "bind; hand / finger / arm rows and surfaces beside or above keep their margins. Record "
                         "to.held_beneath_contact. Off = as before")
    ap.add_argument("--grasp-zone-mm", type=float, default=None, metavar="MM",
                    help="V11AB-pb5 (benchmark branch): while LATCHED / CLOSING, the hand's contact-link rows on the "
                         "target or a support plane within --grasp-zone-radius-mm (horizontal) of the manipulated "
                         "object may come MM closer. Obstacle rows and other links never change. Off = V11AB")
    ap.add_argument("--grasp-zone-keep-palm-obstacles", action="store_true",
                    help="SL-SOTA13 — --grasp-zone-release 와 함께만. zone 안에서도 손바닥 (hold link) 행 가운데 가장 가까운 표면이 "
                         "장애물 물체 (장애물 물체 점 집합 위, target · 받침이 아님) 인 행은 풀지 않는다 — 손가락 행은 그대로 푼다. "
                         "target 바로 옆 장애물에 손바닥이 닿는 것을 막는다 (기록 to.grasp_contact.zone_kept_palm_rows). 기본 꺼짐")
    ap.add_argument("--grasp-zone-keep-palm-steps", type=int, default=None, metavar="N",
                    help="SL-SOTA14 — --grasp-zone-keep-palm-obstacles 와 함께만. 남기는 손바닥 행을 horizon 의 앞 N step "
                         "(다음 요청 전에 실행되는 step) 으로 한정한다 — chunk 의 뒤쪽은 다시 계획되므로 zone 에서 그대로 푼다 "
                         "(기록 to.grasp_contact.zone_kept_palm_steps). 기본 꺼짐 = 모든 step")
    ap.add_argument("--grasp-zone-radius-mm", type=float, default=100.0, metavar="MM",
                    help="V11AB-pb5: horizontal radius of the grasp zone around the manipulated object's centroid")
    ap.add_argument("--grasp-reach-sticky", action="store_true",
                    help="V11AB-pb6 (benchmark branch, SL5i): within one closing attempt (LATCHED->CLOSING until reopen / "
                         "revoke / reset) a reach check that passed once stays passed for the same manipulated object "
                         "(the value is still measured and recorded); AG3S.attach's reach gate takes the same pass. "
                         "Off = V11AB")
    ap.add_argument("--grasp-drop-from-open", action="store_true",
                    help="V11AB-pb6 (benchmark branch, SL5i): the grasp check 'dropped' measures from the last request "
                         "whose executed command and measured opening were both open (>= gripper_closed_below), tracked "
                         "from SEARCHING, instead of the opening just before LATCHED->CLOSING (fallback when none). "
                         "Off = V11AB")
    ap.add_argument("--closing-hand-exempt", action="store_true",
                    help="V11AB-pb7 (benchmark branch, SL5i): while CLOSING with the latch evidence closed, not_empty and "
                         "blocked all true, the grasping hand's contact-link rows whose nearest surface is the "
                         "manipulated object are dropped (the --held-hand-exempt rule). Off = V11AB")
    ap.add_argument("--held-support-contact", action="store_true",
                    help="SL16 HSC (benchmark branch, Panda 서버만) — 실제로 쥐고 있는 call (latch HELD, --grasp-opening-rule 이 만든 HELD "
                         "포함; CLOSING 은 closed ∧ blocked 일 때) 에서, HSR6 단계와 무관하게 (1) 쥔 물체 질의 구 행의 최근접 표면이 그 "
                         "아래 (기울기 위로 45° 안 ∧ 최근접 표면점이 쥔 물체 xy 발자국 + 1 voxel 안) 이거나 지지면이면 막지 않고, "
                         "(2) 쥔 손의 손가락 · 손바닥 행 (panda_leftfinger · panda_rightfinger · panda_hand, palm shell 포함) 은 같은 "
                         "시험 (발자국 = 쥔 물체 ∪ 손 구 xy 원판) 을 통과하면 --held-support-contact-finger-mm 만큼 겹침을 허용한다. 팔 "
                         "link · 옆 · 위 표면 · 시험을 못 넘은 행은 그대로. 기록 to.held_support_contact. RB-Y1 서버는 거절. 기본 off")
    ap.add_argument("--held-support-contact-finger-mm", type=float, default=None, metavar="MM",
                    help="SL16 HSC: 손가락 · 손바닥 행이 받침면에 겹쳐도 되는 깊이 (기본 10). --held-support-contact 와 함께만")
    ap.add_argument("--latch-phase", action="store_true",
                    help="V11AB-pb4 (benchmark branch): the contact phase comes from the grasp latch (LATCHED -> "
                         "pre_grasp, CLOSING/HELD -> grasp) instead of the request's ag3s/phase. Off = V11AB")
    ap.add_argument("--minimal-intervention-mm", type=float, default=None, metavar="MM",
                    help="V11AB-pb2 (benchmark branch): minimal intervention gate. If the policy's reference clears "
                         "every row TrajOpt would certify by at least MM (d - r - margin), it is returned as the plan "
                         "(certified as a solve result) instead of being optimized. Off = V11AB")
    ap.add_argument("--reach-at-capture", action="store_true",
                    help="V11AB-pb1 (benchmark branch): the grasp reach gate (latch evidence and AG3S.attach) pairs "
                         "the manipulated object's last observed centroid with the robot state of that capture, not "
                         "with the hand now (an occluded lifted object no longer drifts out of reach). Off = V11AB.")
    ap.add_argument("--held-free-observed-mm", type=float, default=None, metavar="MM",
                    help="T43 T fix 2 — 쥔 동안 매 프레임, 파지 직전 관측한 조작 대상 점들의 **그 자리** "
                         "(base frame, 손을 따라가지 않음) 에서 MM 안의 TSDF voxel 을 비운다 (받침면 + 1 "
                         "voxel 위만, 목적지 근처 제외). cuRobo backend 만. 기본 off. 근거값 15")
    ap.add_argument("--held-free-query-spheres", action="store_true",
                    help="SL10d (benchmark branch): 쥔 동안 TSDF 에서 비우는 구에 solver 가 그 프레임 충돌 질의에 쓰는 "
                         "부착 구 (--held-body-cover 의 몸통 구, q_now 에서 parent link 로 옮긴 것) 를 더한다 "
                         "(합집합; 받침면 아래·목적지 근처 제외·첫 프레임 capture 구는 그대로). cuRobo backend + "
                         "--held-body-cover 와 함께만. 기본 off")
    ap.add_argument("--hand-voxel-carve", choices=("off", "current", "trail"), default="off",
                    help="SL16 HVC (benchmark branch, --robot panda 만): 미세 TSDF 에서 손 · 손가락 self-filter 구 부피 안의 점유 voxel 을 "
                         "free 로 (TSDF -> ESDF 전). current = 지금 관절 상태의 구를 --hand-voxel-carve-mm 만큼 키운 부피; "
                         "trail = 직전 8 요청의 구 (+4 mm) 합집합 중 지금 손에서 20 mm 안. 지지면 아래 · 목적지 근처 · 조작 대상 "
                         "부피는 지우지 않는다. cuRobo backend + 미세 계층만. 기본 off")
    # RBY1-REAL RHT — begin
    ap.add_argument("--real-hand-trail-carve", action="store_true",
                    help="RBY1-REAL RHT (실물 RB-Y1 만, --self-filter-hand-capsules 와 함께): 실물 손 (capsule · ee · 손가락) 의 "
                         "지금 부피 (+current mm) 는 그대로, 직전 N 요청의 손 부피 (+trail mm) 는 이번 프레임 점군이 support mm 안에 "
                         "없는 voxel 만 미세 · 거친 TSDF 에서 free 로 (움직인 손 · 쥔 물체의 잔상; 지금 보이는 장애물은 남김). "
                         "지지면 아래 · 목적지 근처 · 조작 대상은 지우지 않는다. 기본 off")
    ap.add_argument("--real-hand-trail-history", type=int, default=None, metavar="N",
                    help="RHT: 기억하는 직전 요청 수 (기본 12)")
    ap.add_argument("--real-hand-trail-current-mm", type=float, default=None, metavar="MM",
                    help="RHT: 지금 손 부피의 키움 (기본 10)")
    ap.add_argument("--real-hand-trail-grow-mm", type=float, default=None, metavar="MM",
                    help="RHT: 직전 손 부피의 키움 (기본 10)")
    ap.add_argument("--real-hand-trail-support-mm", type=float, default=None, metavar="MM",
                    help="RHT: 이 거리 안에 이번 프레임 점이 있으면 지우지 않는다 (기본 15)")
    ap.add_argument("--real-hand-trail-held-gated", action="store_true",
                    help="RBY1-REAL RHG (2026-11-21): RHT 의 '지금 부피 그대로 지우기' 에서 쥔 물체 구 (held:*) 를 뺀다. 쥔 물체 구는 "
                         "직전 손처럼 이번 프레임 점이 support mm 안에 없는 voxel 만 지운다 (쥔 물체 자리 자체는 held-free 가 지운다). "
                         "근거: 11-21 실물 basket_left AG3S on 에서 든 컵 기둥 + 10 mm 가 옆의 병 voxel 을 지워 (요청당 480-829 개) 충돌을 못 봤다")
    # RBY1-REAL RHT — end
    ap.add_argument("--hand-voxel-carve-mm", type=float, default=None, metavar="MM",
                    help="SL16 HVC: current 모드의 키움 (mm). 기본 20 (측정 규칙의 상한; SL16.hvc.data.json). current 와 함께만")
    ap.add_argument("--static-geometry", default="none", metavar="none|auto|PATH",
                    help="아는 고정 기하(벽·선반·테이블·바닥)를 해석적 채널에 싣는다 — 거리장이 "
                         "min(복셀, 해석적) 을 답해 미관측·격자 밖의 낙관을 없앤다 (E4·N2). "
                         "none(기본) = 지금과 같다. auto = --model-xml 에서 뽑는다(시뮬). "
                         "PATH = AG3S.ag3s.fields.static_scene 이 쓴 JSON(실기 — MuJoCo 불필요). "
                         "주의: --links all 과 함께 쓰면 바닥이 바퀴·베이스에 못 푸는 행을 "
                         "상수로 깐다 (실측 base -342 mm)")
    return ap


def _label_unavailable(args) -> bool:
    """이 조합에서는 subtask label 이 AG3S 에 오지 않는다 (안전 계층 · attention 서버 · 지각 중 하나가 꺼짐)."""
    return bool(args.no_safe or args.no_attention or getattr(args, "no_perception", False))


def resolve_subtask_gate(args) -> str | None:
    """SUBTASK-g — `args.subtask_gate` 를 bool 로 확정한다 (`reject_bad_flag_combinations` **뒤에**).

    None(안 줌) = 기본 on. 단 label 이 오지 않는 조합 (`_label_unavailable`) 이면 끈다 — label 이
    없으면 gate 는 어차피 아무것도 하지 않고, 켜 둔 채 뜨면 기록 (`subtask.gate`) 이 켠 실행처럼
    읽힌다. 그때 기동 로그에 남길 한 줄을 돌려준다 (나머지는 None). 명시한 True 와 그 조합은
    `reject_bad_flag_combinations` 가 이미 거절했다. 두 번 불러도 같다 (bool 은 그대로 둔다).
    """
    if args.subtask_gate is not None:
        args.subtask_gate = bool(args.subtask_gate)
        return None
    if _label_unavailable(args):
        args.subtask_gate = False
        off = [f for f, on in (("--no-safe", args.no_safe), ("--no-attention", args.no_attention),
                               ("--no-perception", getattr(args, "no_perception", False))) if on]
        return (f"subtask gate: off ({' · '.join(off)} — subtask label 이 오지 않으므로 기본 on 인 "
                f"gate 를 끈다. 명시한 --subtask-gate 였다면 오류)")
    args.subtask_gate = True
    return None


# T57-A — begin
def task_gate_mode(args) -> str:
    """`SafePolicy(task_gate=...)`: ``on`` (`--task-gate`), ``shadow`` (`--task-gate-shadow`), else ``off``."""
    if getattr(args, "task_gate", False):
        return "on"
    if getattr(args, "task_gate_shadow", False):
        return "shadow"
    return "off"


def task_probe_path(args):
    """The probe file the gate reads: `--task-probe`, else the T55 prereg file under the storage root."""
    from AG3S.trajopt.attention_source import default_task_probe_path

    given = getattr(args, "task_probe", None)
    return pathlib.Path(given) if given else default_task_probe_path()


def t57a_record_meta(args) -> dict:
    """Constraint-record meta keys — only for the flags that are on (the default meta is the pre-T57 one)."""
    out: dict = {}
    if getattr(args, "attention_source", None):
        from AG3S.trajopt.attention_source import parse_attention_source

        out["attention_source"] = parse_attention_source(args.attention_source).record()
    mode = task_gate_mode(args)
    if mode != "off":
        from AG3S.trajopt.attention_source import (
            TASK_PROBE_FEATURE, TASK_PROBE_PERSIST, TASK_PROBE_TAU, file_md5)

        path = task_probe_path(args)
        out["task_gate"] = {"mode": mode, "probe": str(path), "probe_md5": file_md5(path),
                            "feature": TASK_PROBE_FEATURE, "tau": TASK_PROBE_TAU,
                            "persist": TASK_PROBE_PERSIST}
    return out


def confidence_gate_from_args(args):
    """IFG-S2SERVE — `ConfidenceGate` for `--confidence-gate on`, else None."""
    if getattr(args, "confidence_gate", "off") != "on":
        return None
    from AG3S.ag3s.runtime.confidence_gate import GATE_THRESHOLD, ConfidenceGate

    thr = getattr(args, "confidence_gate_threshold", None)
    return ConfidenceGate(threshold=GATE_THRESHOLD if thr is None else float(thr))


def held_3d_from_args(args):
    """IFG-S2SERVE — `Held3DRule` (hand proxies from `--model-xml`) for `--held-3d-rule on`."""
    from AG3S.trajopt.held_3d import HELD_3D_MAX_M, HandProxyFK, Held3DRule

    dmax = getattr(args, "held_3d_max_m", None)
    rule = Held3DRule(HandProxyFK(args.model_xml), max_m=HELD_3D_MAX_M if dmax is None else float(dmax))
    logging.warning("!!! AG3S IFG-S2SERVE — 3D held rule ON: attach also needs grip < %.2f and (no target or hand_d ≤ "
                    "%.4f m); target centre = previous request's grounded target; hand proxy = mean of the bodies "
                    "below %s (%s) !!!", rule.grip_closed, rule.max_m, ", ".join(rule.fk.roots), rule.fk.model_xml)
    return rule


# --- T78d — begin: concave-crease cut flags (`--surface-crease-*`, default off)
def _t78d_esdf_keys(args) -> dict:
    """T78d — the `esdf.surface_crease_*` keys of the given flags only (absent = `{}` = config defaults, off)."""
    out: dict = {}
    if getattr(args, "surface_crease_cut", False):
        out["surface_crease_cut"] = True
    for flag, key in (("surface_crease_voxel_mm", "surface_crease_voxel_mm"),
                      ("surface_crease_angle_deg", "surface_crease_angle_deg"),
                      ("surface_crease_reattach_ratio", "surface_crease_reattach_ratio")):
        v = getattr(args, flag, None)
        if v is not None:
            out[key] = float(v)
    return out


def _t78d_reject(ap, args, extent) -> None:
    """T78d — fail loudly: crease flags without `--target-extent attention-surface`, value flags without
    `--surface-crease-cut`, values ≤ 0 / NaN / inf, angle ≥ 180."""
    cut = bool(getattr(args, "surface_crease_cut", False))
    given = [f"--{k.replace('_', '-')}" for k in ("surface_crease_voxel_mm", "surface_crease_angle_deg",
                                                    "surface_crease_reattach_ratio")
             if getattr(args, k, None) is not None]
    if (cut or given) and extent != "attention-surface":
        ap.error(f"{', '.join((['--surface-crease-cut'] if cut else []) + given)} 는 --target-extent attention-surface 의 "
                 f"표면 graph 를 바꿉니다 (받은 --target-extent {extent!r}) — 그대로 띄우면 효과가 있었다고 믿게 됩니다")
    if given and not cut:
        ap.error(f"{', '.join(given)} 는 --surface-crease-cut 과 함께만 줄 수 있습니다")
    for k in ("surface_crease_voxel_mm", "surface_crease_angle_deg", "surface_crease_reattach_ratio"):
        v = getattr(args, k, None)
        if v is not None and not (math.isfinite(float(v)) and float(v) > 0.0):
            ap.error(f"--{k.replace('_', '-')} 는 0 보다 큰 유한한 수여야 합니다: {v}")
    v = getattr(args, "surface_crease_angle_deg", None)
    if v is not None and float(v) >= 180.0:
        ap.error(f"--surface-crease-angle-deg 는 180 보다 작아야 합니다: {v}")


def _t78d_crease(args):
    """T78d — the `CreaseParams` of the flags (config defaults for the absent value flags), or None when off."""
    if not getattr(args, "surface_crease_cut", False):
        return None
    from AG3S.ag3s.config import EsdfConfig
    from AG3S.ag3s.runtime.attention_surface_crease import CreaseParams

    k = _t78d_esdf_keys(args)
    return CreaseParams(voxel_mm=float(k.get("surface_crease_voxel_mm", EsdfConfig.surface_crease_voxel_mm)),
                        angle_deg=float(k.get("surface_crease_angle_deg", EsdfConfig.surface_crease_angle_deg)),
                        reattach_ratio=k.get("surface_crease_reattach_ratio", EsdfConfig.surface_crease_reattach_ratio))
# --- T78d — end


# --- T97 — begin: protrusion re-attach · hand freeze flags (default off)
def _t97_esdf_keys(args) -> dict:
    """T97 — the `esdf.surface_crease_protrusion*` · `surface_crease_hand_freeze_mm` keys of the given flags only."""
    out: dict = {}
    if getattr(args, "surface_crease_protrusion", False):
        out["surface_crease_protrusion"] = True
    for flag in ("surface_crease_protrusion_area", "surface_crease_hand_freeze_mm"):
        v = getattr(args, flag, None)
        if v is not None:
            out[flag] = float(v)
    return out


def _t97_reject(ap, args) -> None:
    """T97 — fail loudly: protrusion · freeze without `--surface-crease-cut`, ρ without `--surface-crease-protrusion`,
    protrusion with `--surface-crease-reattach-ratio`, freeze without `--surface-keep-last`, values ≤ 0 / NaN / inf."""
    cut = bool(getattr(args, "surface_crease_cut", False))
    prot = bool(getattr(args, "surface_crease_protrusion", False))
    area = getattr(args, "surface_crease_protrusion_area", None)
    frz = getattr(args, "surface_crease_hand_freeze_mm", None)
    for k, v in (("surface_crease_protrusion_area", area), ("surface_crease_hand_freeze_mm", frz)):
        if v is not None and not (math.isfinite(float(v)) and float(v) > 0.0):
            ap.error(f"--{k.replace('_', '-')} 는 0 보다 큰 유한한 수여야 합니다: {v}")
    if (prot or frz is not None) and not cut:
        given = (["--surface-crease-protrusion"] if prot else []) + (
            ["--surface-crease-hand-freeze-mm"] if frz is not None else [])
        ap.error(f"{', '.join(given)} 는 --surface-crease-cut 과 함께만 줄 수 있습니다")
    if area is not None and not prot:
        ap.error("--surface-crease-protrusion-area 는 --surface-crease-protrusion 과 함께만 줄 수 있습니다")
    if prot and getattr(args, "surface_crease_reattach_ratio", None) is not None:
        ap.error("--surface-crease-protrusion 과 --surface-crease-reattach-ratio 는 함께 줄 수 없습니다 — 두 다시 붙이기 규칙의 "
                 "효과를 가른다 (T97 §1.1)")
    if frz is not None and not getattr(args, "surface_keep_last", False):
        ap.error("--surface-crease-hand-freeze-mm 는 마지막 채택 영역을 쓰므로 --surface-keep-last 와 함께만 줄 수 있습니다")


def _t97_crease(args):
    """T97 — `_t78d_crease(args)` with the protrusion flags (the warm-up's `CreaseParams`); None when crease is off."""
    p = _t78d_crease(args)
    if p is None or not getattr(args, "surface_crease_protrusion", False):
        return p
    import dataclasses

    from AG3S.ag3s.config import EsdfConfig

    area = getattr(args, "surface_crease_protrusion_area", None)
    return dataclasses.replace(p, protrusion=True, protrusion_area=float(
        EsdfConfig.surface_crease_protrusion_area if area is None else area))
# --- T97 — end


def apply_attention_surface_device(args, *, warm: bool = True) -> str | None:
    """T78 갈래 B — `--attention-surface-device`: set `config.ATTENTION_SURFACE_DEVICE` (read by
    `attention_surface.select_target_surface`) and, for cuda, compile / warm the GPU path once so the first request is
    not the slow one. Not given → nothing (the config default "cpu"). Returns the device set, or None."""
    dev = getattr(args, "attention_surface_device", None)
    if dev is None:
        return None
    from AG3S.ag3s import config as ag3s_config

    ag3s_config.ATTENTION_SURFACE_DEVICE = str(dev)
    if dev == "cuda":
        msg = "AG3S T78 B — attention-surface 표면 선택을 GPU (runtime.attention_surface_gpu) 에서 계산한다"
        if warm:
            from AG3S.ag3s.runtime.attention_surface_gpu import warmup

            msg += f" (warm-up {warmup(crease=_t97_crease(args)):.1f} s)"   # T78d/T97: crease None = the T78 B warm-up
        logging.warning("!!! %s !!!", msg)
    return str(dev)


def ifg_cl1_record_meta(args) -> dict:
    """IFG-CL1 constraint-record meta — only for the flags that are on (the default meta is unchanged)."""
    out: dict = {}
    if getattr(args, "target_extent", None) == "attention-surface":
        out["target_extent"] = "attention_surface"
    if getattr(args, "target_extent", None) == "attention-surface-hybrid":   # IFG-CL2
        out["target_extent"] = "attention_surface_hybrid"
        out["surface_hybrid_identity"] = str(getattr(args, "hybrid_identity", None) or "both")
        v = getattr(args, "hybrid_other_exclude_voxels", None)   # IFG-CL2b: the value in effect
        if v is None:
            from AG3S.ag3s.config import EsdfConfig

            v = EsdfConfig.surface_hybrid_other_exclude_voxels
        out["surface_hybrid_other_exclude_voxels"] = float(v)
    if getattr(args, "robot_mask", None) == "render":
        out["robot_mask"] = "render"
    if getattr(args, "attention_surface_device", None) == "cuda":   # T78 갈래 B (only when on)
        out["attention_surface_device"] = "cuda"
    # T78 갈래 A (only the flags that are on)
    for flag in ("surface_split", "surface_keep_last", "surface_grasp_hold", "surface_no_ball"):
        if getattr(args, flag, False):
            out[flag] = True
    if getattr(args, "surface_target_check", None) not in (None, "off"):
        out["surface_target_check"] = str(args.surface_target_check)
    if getattr(args, "surface_reattach_hull", None) is not None:   # T78b (only when on)
        out["surface_reattach_hull_mm"] = float(args.surface_reattach_hull)
    if getattr(args, "surface_hull_fill", False):   # T78b (only when on)
        out["surface_hull_fill"] = True
    if getattr(args, "surface_seed_ats_gate", False):   # SL7f (only when on)
        out["surface_seed_ats_gate"] = True
    # --- T78d — begin (only when on)
    out.update(_t78d_esdf_keys(args))
    # --- T78d — end
    # --- T97 — begin (only when on)
    out.update(_t97_esdf_keys(args))
    # --- T97 — end
    # --- T78e — begin (only when on)
    if getattr(args, "surface_memory_target_sticky", False):
        out["surface_memory_target_sticky"] = True
    # --- T78e — end
    # --- T78f — begin (only when on)
    if getattr(args, "surface_contact_allowance_mm", None) is not None:
        out["surface_contact_allowance_mm"] = float(args.surface_contact_allowance_mm)
    # --- T78f — end
    # --- T96 — begin (only when on)
    out.update(_t96_esdf_keys(args))
    # --- T96 — end
    out.update(_t96c_esdf_keys(args))   # T96c (only when on)
    out.update(_t96d_esdf_keys(args))   # T96d (only when on)
    out.update(_t96e_esdf_keys(args))   # T96e (only when on)
    return out


# --- T96 — begin: target solid ownership flags (default off) ------------------------------------------------------
def _t96_esdf_keys(args) -> dict:
    """T96 — `esdf` keys of `--surface-solid-owned` · `--surface-solid-protect-mm` · `--surface-solid-dilate-mm`, only
    the given ones (absent = config default off, bit-identical)."""
    out: dict = {}
    if getattr(args, "surface_solid_owned", False):
        out["surface_solid_owned"] = True
    for flag in ("surface_solid_protect_mm", "surface_solid_dilate_mm"):
        if getattr(args, flag, None) is not None:
            out[flag] = float(getattr(args, flag))
    if getattr(args, "surface_solid_dn_support", None) is not None:   # T96b (D28), given only
        out["surface_solid_dn_support"] = str(args.surface_solid_dn_support)
    return out


def _t96_reject(ap, args, extent) -> None:
    """T96 — start-up refusals of the solid flags (fail loudly: the effect would otherwise be believed)."""
    on = bool(getattr(args, "surface_solid_owned", False))
    for flag, name in (("surface_solid_protect_mm", "--surface-solid-protect-mm"),
                       ("surface_solid_dilate_mm", "--surface-solid-dilate-mm")):
        v = getattr(args, flag, None)
        if v is None:
            continue
        if not on:
            ap.error(f"{name} 는 --surface-solid-owned 와 함께만 줄 수 있습니다 — 혼자서는 아무 일도 하지 않습니다")
        if not (math.isfinite(float(v)) and float(v) >= 0.0):
            ap.error(f"{name} 는 0 이상의 유한한 mm 여야 합니다: {v}")
    if getattr(args, "surface_solid_dn_support", None) is not None and not on:   # T96b (D28)
        ap.error("--surface-solid-dn-support 는 --surface-solid-owned 와 함께만 줄 수 있습니다 — 혼자서는 아무 일도 하지 않습니다")
    if not on:
        return
    if extent != "attention-surface":
        ap.error("--surface-solid-owned 는 --target-extent attention-surface 의 손 층 지우기 규칙입니다 — 그대로 띄우면 효과가 "
                 "있었다고 믿게 됩니다")
    missing = [f for f, a in (("--surface-keep-last", "surface_keep_last"), ("--surface-no-ball", "surface_no_ball"))
               if not getattr(args, a, False)]
    if missing:
        ap.error(f"--surface-solid-owned 는 {' · '.join(missing)} 와 함께만 줄 수 있습니다 (마지막 채택 영역 · 지지면 guard)")
    clash = [f for f, on_ in (("--surface-hull-fill", getattr(args, "surface_hull_fill", False)),
                              ("--surface-contact-allowance-mm",
                               getattr(args, "surface_contact_allowance_mm", None) is not None),
                              ("--surface-memory-target-sticky", getattr(args, "surface_memory_target_sticky", False)))
             if on_]
    if clash:
        ap.error(f"--surface-solid-owned 는 {', '.join(clash)} 를 한 규칙으로 대체합니다 — 같이 주면 무엇의 효과인지 가를 수 "
                 "없습니다 (T96 §1.1)")
# --- T96 — end


# --- T96c — begin: the camera-ray shadow flag (default off) ----------------------------------------------------------
def _t96c_esdf_keys(args) -> dict:
    """T96c — `esdf.surface_solid_shadow_mm` only when `--surface-solid-shadow-mm` is given (absent = off)."""
    v = getattr(args, "surface_solid_shadow_mm", None)
    return {} if v is None else {"surface_solid_shadow_mm": float(v)}


def _t96c_reject(ap, args) -> None:
    """T96c — `--surface-solid-shadow-mm` needs `--surface-solid-owned` and a finite L > 0."""
    v = getattr(args, "surface_solid_shadow_mm", None)
    if v is None:
        return
    if not getattr(args, "surface_solid_owned", False):
        ap.error("--surface-solid-shadow-mm 는 --surface-solid-owned 와 함께만 줄 수 있습니다 — 혼자서는 아무 일도 하지 않습니다")
    if not (math.isfinite(float(v)) and float(v) > 0.0):
        ap.error(f"--surface-solid-shadow-mm 는 0 보다 큰 유한한 mm 여야 합니다: {v}")
# --- T96c — end


# --- T96d — begin: d_N without the "ever target" memory cells (default off) -----------------------------------------
def _t96d_esdf_keys(args) -> dict:
    """T96d — `esdf.surface_solid_dn_ever_target` only when `--surface-solid-dn-ever-target` is given (absent = off)."""
    return {"surface_solid_dn_ever_target": True} if getattr(args, "surface_solid_dn_ever_target", False) else {}


def _t96d_reject(ap, args) -> None:
    """T96d — `--surface-solid-dn-ever-target` needs `--surface-solid-owned`."""
    if getattr(args, "surface_solid_dn_ever_target", False) and not getattr(args, "surface_solid_owned", False):
        ap.error("--surface-solid-dn-ever-target 는 --surface-solid-owned 와 함께만 줄 수 있습니다 — 혼자서는 아무 일도 "
                 "하지 않습니다")
# --- T96d — end


# --- T96e — begin: the hand layer's removed seeds are free space (default off) ---------------------------------------
def _t96e_esdf_keys(args) -> dict:
    """T96e — `esdf.surface_removed_sign_free` only when `--surface-removed-sign-free` is given (absent = off)."""
    return {"surface_removed_sign_free": True} if getattr(args, "surface_removed_sign_free", False) else {}


def _t96e_reject(ap, args) -> None:
    """T96e — `--surface-removed-sign-free` needs `--target-extent attention-surface` (the hand layer's removed list)."""
    if getattr(args, "surface_removed_sign_free", False) and getattr(args, "target_extent", None) != "attention-surface":
        ap.error("--surface-removed-sign-free 는 --target-extent attention-surface 의 손 층 지우기 목록에 거는 규칙입니다 — "
                 "그대로 띄우면 효과가 있었다고 믿게 됩니다")
# --- T96e — end


def reject_t57a_flags(ap: argparse.ArgumentParser, args) -> None:
    """T57-A flags: a SPEC that does not parse, a flag on a server without the attention model (`--no-safe` ·
    `--no-attention` · `--no-perception`), `--task-probe` without a gate, and a gate whose probe file is
    missing or is not the T55 prereg's (md5). `--task-gate` with `--task-gate-shadow` is refused by argparse
    (mutually exclusive: the gate already records everything shadow records)."""
    from AG3S.trajopt.attention_source import load_noun_probe, parse_attention_source

    spec = getattr(args, "attention_source", None)
    mode = task_gate_mode(args)
    given = [f for f, on in (("--attention-source", spec is not None),
                             ("--task-gate", mode == "on"), ("--task-gate-shadow", mode == "shadow"),
                             ("--task-probe", getattr(args, "task_probe", None) is not None)) if on]
    if given and (args.no_safe or args.no_attention or getattr(args, "no_perception", False)):
        ap.error(f"{', '.join(given)} 는 attention 서버 (AttentionPolicy) 와 SafePolicy 의 flag 입니다 "
                 "(--no-safe · --no-attention · --no-perception 은 그것을 안 만듭니다) — 빼고 띄우십시오")
    if spec is not None:
        try:
            parsed_source = parse_attention_source(spec)
        except ValueError as exc:
            ap.error(f"--attention-source: {exc}")
        # --- T90 — begin: a hidden_probe asset that cannot be read stops the server at start, not on request 1
        if getattr(parsed_source, "query", None) == "hidden_probe":
            from AG3S.trajopt.hidden_probe import load_hidden_probe

            try:
                load_hidden_probe(parsed_source.asset_path())
            except (OSError, ValueError, KeyError) as exc:
                ap.error(f"--attention-source hidden_probe: asset 을 쓸 수 없습니다 — {exc}")
        # --- T90 — end
    if getattr(args, "task_probe", None) is not None and mode == "off":
        ap.error("--task-probe 는 --task-gate · --task-gate-shadow 에서만 읽힙니다 — 그대로 띄우면 효과가 "
                 "있었다고 믿게 됩니다")
    if mode != "off":
        try:
            load_noun_probe(task_probe_path(args))
        except (OSError, ValueError, KeyError) as exc:
            ap.error(f"--task-gate{'-shadow' if mode == 'shadow' else ''}: probe 를 쓸 수 없습니다 — {exc}")
# T57-A — end


def reject_ifg_s2serve_flags(ap: argparse.ArgumentParser, args) -> None:
    """IFG-S2SERVE flags: a value flag without its switch, a switch on a server that cannot run it, the gate without
    the locked seed map (noun L10H7), a non-finite / non-positive value."""
    gate = getattr(args, "confidence_gate", "off") == "on"
    held = getattr(args, "held_3d_rule", "off") == "on"
    thr = getattr(args, "confidence_gate_threshold", None)
    dmax = getattr(args, "held_3d_max_m", None)
    if thr is not None and not gate:
        ap.error("--confidence-gate-threshold 는 --confidence-gate on 에서만 읽힙니다 — 그대로 띄우면 효과가 있었다고 "
                 "믿게 됩니다")
    if dmax is not None and not held:
        ap.error("--held-3d-max-m 는 --held-3d-rule on 에서만 읽힙니다 — 그대로 띄우면 효과가 있었다고 믿게 됩니다")
    if thr is not None and not math.isfinite(float(thr)):
        ap.error(f"--confidence-gate-threshold 는 유한한 수여야 합니다 (받은 값 {thr})")
    if dmax is not None and not (math.isfinite(float(dmax)) and float(dmax) > 0.0):
        ap.error(f"--held-3d-max-m 는 유한한 양수입니다 (받은 값 {dmax})")
    if (gate or held) and (args.no_safe or getattr(args, "no_perception", False)):
        ap.error("--confidence-gate · --held-3d-rule 은 SafePolicy · AG3S 의 flag 입니다 (--no-safe · --no-perception "
                 "은 그것을 안 만듭니다)")
    if gate:
        from AG3S.trajopt.attention_source import parse_attention_source

        if args.no_attention:
            ap.error("--confidence-gate on 은 attention 서버의 layer-8 feature 가 필요합니다 (--no-attention 과 함께 "
                     "줄 수 없습니다)")
        spec = getattr(args, "attention_source", None)
        try:
            src = None if spec is None else parse_attention_source(spec)
        except ValueError:
            src = None
        # --- T90 — begin: the hidden probe replaces the seed map (`seed_map_source_ok`)
        from AG3S.trajopt.attention_source import seed_map_source_ok

        if not seed_map_source_ok(src):
        # --- T90 — end
            ap.error("--confidence-gate on 의 영역은 IFG LOCK 의 seed 지도 (noun L10H7) 로 고른다 — "
                     f"--attention-source noun_target:L10H7 와 함께 주십시오 (받은 값 {spec!r})")


def ifg_s2serve_record_meta(args) -> dict:
    """IFG-S2SERVE constraint-record meta — only for the flags that are on (the default meta is unchanged)."""
    out: dict = {}
    if getattr(args, "confidence_gate", "off") == "on":
        from AG3S.ag3s.runtime.confidence_gate import GATE_THRESHOLD

        thr = getattr(args, "confidence_gate_threshold", None)
        out["confidence_gate"] = {"score": "q_mem_chain:prefix_L8 (centered)", "memory": "chain",
                                  "threshold": float(GATE_THRESHOLD if thr is None else thr),
                                  "region": "top1-only-ns:N (FK-sphere mask)"}
    if getattr(args, "held_3d_rule", "off") == "on":
        from AG3S.trajopt.held_3d import HELD_3D_GRIP_CLOSED, HELD_3D_MAX_M

        dmax = getattr(args, "held_3d_max_m", None)
        out["held_3d_rule"] = {"max_m": float(HELD_3D_MAX_M if dmax is None else dmax),
                               "grip_closed": HELD_3D_GRIP_CLOSED,
                               "target_centre": "previous request's grounded target centroid"}
    return out


def hsr6_flags_from_args(args):
    """AG3S-CORE-EVAL-HSR6 — `Hsr6Flags` of the `--hsr6-*` use flags (four + SL6-H ⑤), or None when all are off."""
    from AG3S.trajopt.hsr6 import Hsr6Flags

    flags = Hsr6Flags(attach_assist=bool(getattr(args, "hsr6_attach_assist", False)),
                      held_gate=bool(getattr(args, "hsr6_held_gate", False)),
                      target_exempt=bool(getattr(args, "hsr6_target_exempt", False)),
                      objective=bool(getattr(args, "hsr6_objective", False)),
                      placement_contact=bool(getattr(args, "hsr6_placement_contact", False)),
                      objective_window=bool(getattr(args, "hsr6_objective_window", False)),
                      placement_contact_lift=bool(getattr(args, "hsr6_placement_contact_lift", False)))
    return flags if flags.on else None


def hsr6_record_meta(args) -> dict:
    """AG3S-CORE-EVAL-HSR6 constraint-record meta — only when a flag is on (the default meta is unchanged)."""
    flags = hsr6_flags_from_args(args)
    if flags is None:
        return {}
    return {"hsr6": {"flags": flags.names(), "probe": getattr(args, "hsr6_probe", None) or "shipped:hsr6_t64_kv_L4",
                     "decision": "raw argmax per request",
                     # SL6-A A9 — key only when not the default scope
                     **({"objective_scope": args.hsr6_objective_scope}
                        if getattr(args, "hsr6_objective_scope", "all") != "all" else {})}}


def reject_hsr6_flags(ap: argparse.ArgumentParser, args) -> None:
    """AG3S-CORE-EVAL-HSR6 — a `--hsr6-*` flag that would do nothing is refused at start."""
    flags = hsr6_flags_from_args(args)
    if flags is None:
        if getattr(args, "hsr6_probe", None):
            ap.error("--hsr6-probe 는 --hsr6-* 사용처와 함께만 읽힙니다")
        if getattr(args, "hsr6_objective_scope", "all") != "all":
            ap.error("--hsr6-objective-scope 는 --hsr6-objective 가 거두는 범위입니다 — --hsr6-objective 와 함께만")
        return
    if _label_unavailable(args):
        ap.error("--hsr6-* 는 attention 서버가 싣는 kv_L4 feature 와 SafePolicy 가 필요합니다 (--no-safe · "
                 "--no-attention · --no-perception 과 함께 줄 수 없습니다)")
    if flags.placement_contact_lift and not flags.placement_contact:
        ap.error("--hsr6-placement-contact-lift 는 --hsr6-placement-contact (⑤) 의 단계 조건을 넓힙니다 — 함께 주십시오")
    if flags.objective_window and not flags.objective:
        ap.error("--hsr6-objective-window 는 --hsr6-objective (④) 의 시점을 넓힙니다 — 함께 주십시오")
    if flags.objective_window and getattr(args, "hsr6_objective_scope", "all") != "all":
        # merge 2026-11-03 (사용자 판정): SL6-A A9 scope 와 T67 ② window 를 함께 쓰는 규칙은 정해지지 않았다
        ap.error("--hsr6-objective-window 와 --hsr6-objective-scope nbc 는 함께 줄 수 없습니다 (둘을 합친 ④ 규칙은 "
                 "정해지지 않았습니다)")
    if flags.held_gate and not getattr(args, "held_body_cover", False):
        ap.error("--hsr6-held-gate 가 거두는 허용 (쥔 몸통 구의 지지면 들어올림) 은 --held-body-cover 의 것입니다 — "
                 "함께 주십시오")
    if getattr(args, "hsr6_objective_scope", "all") != "all" and not flags.objective:
        ap.error("--hsr6-objective-scope 는 --hsr6-objective 가 거두는 범위입니다 — --hsr6-objective 와 함께만")
    if flags.objective and not (getattr(args, "neighbour_contact_mm", None) is not None
                                or getattr(args, "grasp_anchor", None) is not None
                                or getattr(args, "grasp_goal_box", None) is not None
                                or getattr(args, "geo_grasp", False)):
        ap.error("--hsr6-objective 가 거둘 것이 없습니다 (--neighbour-contact-mm · --grasp-anchor · --grasp-goal-box · "
                 "--geo-grasp 중 하나와 함께)")


def hsr_gt_stage_on(args) -> bool:
    """T85 — `--hsr-gt-stage` given."""
    return bool(getattr(args, "hsr_gt_stage", False))


# --- T92 — begin
def subtask_from_latch_on(args) -> bool:
    """T92 — `--subtask-from-latch` given."""
    return bool(getattr(args, "subtask_from_latch", False))


def reject_subtask_from_latch(ap: argparse.ArgumentParser, args) -> None:
    """T92 — `--subtask-from-latch` that would do nothing, or collide with another source of the gate label, is refused."""
    if not subtask_from_latch_on(args):
        return
    if getattr(args, "subtask_gate", None) is False:
        ap.error("--subtask-from-latch 는 3 단계 gate 의 label 출처입니다 — gate 를 끄는 --no-subtask-gate 와 함께 줄 수 없습니다")
    if getattr(args, "hsr5", None) is not None or getattr(args, "hsr_gt_stage", False):
        ap.error("--subtask-from-latch 와 --hsr5 (또는 --hsr-gt-stage) 는 둘 다 gate label 의 출처입니다 — 하나만 주십시오")
    if _label_unavailable(args):
        ap.error("--subtask-from-latch 는 SafePolicy 와 AG3S 의 gate 가 필요합니다 (--no-safe · --no-attention · "
                 "--no-perception 은 그 중 하나를 끕니다) — 그대로 띄우면 gate 가 꺼진 서버가 뜹니다")


def subtask_from_latch_kwargs(args) -> dict:
    """T92 — `SafePolicy(**...)`: `{"subtask_from_latch": True}` only when on (off: no kwarg, the call as before)."""
    return {"subtask_from_latch": True} if subtask_from_latch_on(args) else {}


def subtask_from_latch_record_meta(args) -> dict:
    """T92 — keys added to the server record's `subtask` section, only when on."""
    return {"source": "latch"} if subtask_from_latch_on(args) else {}


def announce_subtask_from_latch(args) -> None:
    """T92 — one start line when on."""
    if subtask_from_latch_on(args):
        logging.warning("subtask gate label from grasp latch (T92): ON (SEARCHING·LATCHED·CLOSING→pick, HELD→place, "
                        "PLACED→home; the kv_L4_v1 probe does not feed the gate)")
# --- T92 — end


# --- T91c — begin
def subtask_from_phase_machine_on(args) -> bool:
    """T91c — `--subtask-from-phase-machine` given."""
    return bool(getattr(args, "subtask_from_phase_machine", False))


def reject_subtask_from_phase_machine(ap: argparse.ArgumentParser, args) -> None:
    """T91c — `--subtask-from-phase-machine` that collides with another source of the gate label, or would do nothing, is refused."""
    if not subtask_from_phase_machine_on(args):
        return
    if getattr(args, "subtask_gate", None) is False:
        ap.error("--subtask-from-phase-machine 은 3 단계 gate 의 label 출처입니다 — gate 를 끄는 --no-subtask-gate 와 함께 줄 수 없습니다")
    if getattr(args, "subtask_from_latch", False):
        ap.error("--subtask-from-phase-machine 과 --subtask-from-latch 는 둘 다 gate label 의 출처입니다 — 하나만 주십시오")
    if getattr(args, "hsr5", None) is not None or getattr(args, "hsr_gt_stage", False):
        ap.error("--subtask-from-phase-machine 과 --hsr5 (또는 --hsr-gt-stage) 는 둘 다 gate label 의 출처입니다 — 하나만 주십시오")
    if _label_unavailable(args):
        ap.error("--subtask-from-phase-machine 은 SafePolicy 와 AG3S 의 gate 가 필요합니다 (--no-safe · --no-attention · "
                 "--no-perception 은 그 중 하나를 끕니다) — 그대로 띄우면 gate 가 꺼진 서버가 뜹니다")


def subtask_from_phase_machine_kwargs(args) -> dict:
    """T91c — `SafePolicy(**...)`: `{"subtask_from_phase_machine": True}` only when on (off: no kwarg, the call as before)."""
    return {"subtask_from_phase_machine": True} if subtask_from_phase_machine_on(args) else {}


def subtask_from_phase_machine_record_meta(args) -> dict:
    """T91c — keys added to the server record's `subtask` section, only when on."""
    return {"source": "phase_machine"} if subtask_from_phase_machine_on(args) else {}


def announce_subtask_from_phase_machine(args) -> None:
    """T91c — one start line when on."""
    if subtask_from_phase_machine_on(args):
        logging.warning("subtask gate label from the T91b phase machine (T91c): ON (approach·grasp→pick, carry·place→place, "
                        "retreat→home; wrist depth between the fingertips decides carry; the kv_L4_v1 probe and the latch do not "
                        "feed the gate)")
# --- T91c — end


# --- T93 — begin
#: T93 — defaults of `--fm-guide-*`, fixed from the T93 smoke (single source: `fm_guide.py`).
from AG3S.trajopt.fm_guide import DEFAULT_MAX_STEP_RAD as _FM_MAX_STEP, DEFAULT_SCALE as _FM_SCALE, DEFAULT_STEPS as _FM_STEPS

FM_GUIDE_DEFAULTS = {"scale": _FM_SCALE, "steps": _FM_STEPS, "max_step_rad": _FM_MAX_STEP}


def fm_guide_on(args) -> bool:
    """T93 — `--fm-guide` given."""
    return bool(getattr(args, "fm_guide", False))


def reject_fm_guide(ap: argparse.ArgumentParser, args) -> None:
    """T93 — the tuning flags without `--fm-guide`, and `--fm-guide` where there is nothing to guide, are refused."""
    tuning = [n for n in ("fm_guide_scale", "fm_guide_steps", "fm_guide_max_step_rad", "fm_guide_sweep")
              if getattr(args, n, None) is not None]
    if not fm_guide_on(args):
        if tuning:
            ap.error("--fm-guide-scale · --fm-guide-steps · --fm-guide-max-step-rad · --fm-guide-sweep 는 --fm-guide 의 인자입니다 — "
                     "함께 주십시오")
        return
    if getattr(args, "no_safe", False) or getattr(args, "no_perception", False):
        ap.error("--fm-guide 는 SafePolicy 의 TrajOpt 거리장 비용을 씁니다 (--no-safe · --no-perception 은 그것을 안 만듭니다)")
    if getattr(args, "fm_guide_scale", None) is not None and not (
            math.isfinite(args.fm_guide_scale) and args.fm_guide_scale >= 0.0):
        ap.error(f"--fm-guide-scale 는 0 이상의 수입니다 (받은 값 {args.fm_guide_scale})")
    if getattr(args, "fm_guide_steps", None) is not None and args.fm_guide_steps < 1:
        ap.error(f"--fm-guide-steps 는 1 이상입니다 (받은 값 {args.fm_guide_steps})")
    if getattr(args, "fm_guide_max_step_rad", None) is not None and not (
            math.isfinite(args.fm_guide_max_step_rad) and args.fm_guide_max_step_rad > 0.0):
        ap.error(f"--fm-guide-max-step-rad 는 0 보다 큰 rad 입니다 (받은 값 {args.fm_guide_max_step_rad})")


def fm_guide_record_meta(args) -> dict:
    """T93 — `{"fm_guide": {...config}}` for the server record's meta, only when on (off: `{}`, the meta as before)."""
    cfg = fm_guide_config_from_args(args)
    return {} if cfg is None else {"fm_guide": cfg.record()}


def fm_guide_sweep_from_args(args) -> tuple:
    """T93 smoke — `--fm-guide-sweep SCALE:STEPS:MAXSTEP,...` -> a tuple of `FmGuideConfig` (empty when not given)."""
    spec = getattr(args, "fm_guide_sweep", None)
    if not spec:
        return ()
    from AG3S.trajopt.fm_guide import FmGuideConfig

    out = []
    for item in str(spec).split(","):
        scale, steps, cap = item.split(":")
        out.append(FmGuideConfig(scale=float(scale), steps=int(steps), max_step_rad=float(cap)))
    return tuple(out)


def fm_guide_config_from_args(args):
    """T93 — the `FmGuideConfig` of the flags (None = off)."""
    if not fm_guide_on(args):
        return None
    from AG3S.trajopt.fm_guide import FmGuideConfig

    given = {k: v for k, v in (("scale", args.fm_guide_scale), ("steps", args.fm_guide_steps),
                               ("max_step_rad", args.fm_guide_max_step_rad)) if v is not None}
    return FmGuideConfig(**given)


def fm_guide_build(args, served_policy, model_config=None):
    """T93 — `{"fm_guide": FlowGuide}` for `SafePolicy(**...)`, only when on (off: `{}`, no kwarg, the call as before).
    The jitted sampler is compiled here (a fake observation of the model's shapes) so request 1 does not pay for it."""
    cfg = fm_guide_config_from_args(args)
    if cfg is None:
        return {}
    from AG3S.trajopt.fm_guide import FlowGuide

    guide = FlowGuide(served_policy, cfg, sweep=fm_guide_sweep_from_args(args))
    logging.warning("VLA flow guidance (T93): ON scale=%g steps=%d (of %d flow steps) max_step=%g rad · violation > 0 requests "
                    "are resampled with the same observation and noise; the guided chunk is the TrajOpt reference only if "
                    "its violation is lower", cfg.scale, min(cfg.steps, guide.num_steps), guide.num_steps, cfg.max_step_rad)
    if model_config is not None:
        try:
            logging.warning("VLA flow guidance (T93): sampler compiled in %.1f s", guide.warm_up(model_config))
        except Exception:  # noqa: BLE001 — first guided request compiles instead
            import traceback

            logging.warning("VLA flow guidance (T93): warm-up failed; the first guided request compiles:\n%s",
                            traceback.format_exc())
    return {"fm_guide": guide}
# --- T93 — end


def hsr5_config_from_args(args):
    """T82 — `hsr5.Hsr5Config` for `--hsr5 [NPZ]`, or None when off."""
    spec = getattr(args, "hsr5", None)
    # --- T85 — begin
    if getattr(args, "hsr_gt_stage", False):
        from AG3S.trajopt.hsr5 import GT_PROBE_NAME, Hsr5Config

        return Hsr5Config(probe=GT_PROBE_NAME, gt_stage=True)
    # --- T85 — end
    if spec is None:
        return None
    from AG3S.trajopt.hsr5 import PROBE_NAME, Hsr5Config

    return Hsr5Config(probe=("shipped:" + PROBE_NAME) if spec == "default" else str(spec))


def hsr5_record_meta(args) -> dict:
    """T82 constraint-record meta — only when on (the default meta is unchanged)."""
    cfg = hsr5_config_from_args(args)
    return {} if cfg is None else {"hsr5": cfg.record()}


def reject_hsr5_flags(ap: argparse.ArgumentParser, args) -> None:
    """T82 — `--hsr5` that would do nothing (or could not get its feature) is refused at start."""
    # --- T85 — begin
    if getattr(args, "hsr_gt_stage", False):
        if getattr(args, "hsr5", None) is not None:
            ap.error("--hsr-gt-stage 와 --hsr5 는 둘 다 5 단계의 출처입니다 (정답 / 분류기) — 하나만 주십시오")
        if _label_unavailable(args):
            ap.error("--hsr-gt-stage 는 SafePolicy 가 필요합니다 (--no-safe · --no-perception 과 함께 줄 수 없습니다)")
        if hsr6_flags_from_args(args) is None:
            ap.error("--hsr-gt-stage 는 --hsr6-* 네 규칙의 단계 출처입니다 — --hsr6-* 중 하나 이상과 함께 주십시오")
        return
    # --- T85 — end
    if getattr(args, "hsr5", None) is None:
        return
    if _label_unavailable(args):
        ap.error("--hsr5 는 attention 서버의 prefix pass 와 SafePolicy 가 필요합니다 (--no-safe · --no-attention · "
                 "--no-perception 과 함께 줄 수 없습니다)")
    src = getattr(args, "attention_source", None)
    if not src or not (str(src).startswith("noun_target:") or str(src).split(":", 1)[0] == "hidden_probe"):   # T90
        ap.error("--hsr5 의 hidden feature 는 noun attention source 의 prefix pass 에서만 나옵니다 — "
                 "--attention-source noun_target:L<l>H<h> 와 함께 주십시오")
    if args.hsr5 != "default":
        import pathlib

        if not pathlib.Path(args.hsr5).is_file():
            ap.error(f"--hsr5 {args.hsr5}: 파일이 없습니다")


def announce_hsr5(args, t57a: dict) -> None:
    """T82 — load the probe into `t57a["hsr5_probe"]` and say at start what it replaces (one WARNING line)."""
    import hashlib

    from AG3S.trajopt.hsr5 import HIDDEN_LAYER, PROBE_MD5, default_probe_path, load_hsr5_probe

    path = default_probe_path() if args.hsr5 == "default" else args.hsr5
    probe = load_hsr5_probe(path)
    md5 = hashlib.md5(open(path, "rb").read()).hexdigest()
    t57a["hsr5_probe"] = probe
    flags = hsr6_flags_from_args(args)
    logging.warning(
        "HSR5 (T82): probe %s (%s, md5 %s%s) · hidden h_%d [cam_high · left · right mean | last valid token] %d-D from "
        "the noun prefix pass · raw argmax per request · replaces: subtask gate input (approach/grasp→pick, "
        "carry/place→place, retreat→home), HSR6 phase of %s, after-grasp deflection-rate/continuity (on in "
        "carry/place/retreat; no stage → latch rule), + closing release (closing ∧ stage ∉ {carry, place} ∧ executed "
        "gripper command ≥ gripper_closed_below, 2 requests → latched)",
        probe.name, path, md5, "" if md5 == PROBE_MD5 else " ≠ shipped T77 md5", HIDDEN_LAYER, probe.dim,
        flags.names() if flags is not None else "[] (no --hsr6-* flag)")


#: RBY1-REAL CUPID (2026-11-19): extra seed-map heads of the real RB-Y1 server (see `panda_seed_map_labels`).
RBY1_REAL_SEED_MAP_LABELS: tuple[str, ...] = ("action:last:L8H2",)


def panda_seed_map_labels(args) -> tuple[str, ...]:
    """SL7 — the extra seed-map heads this server accepts for `--target-extent attention-surface`: the Panda head
    (`AG3S.adapters.panda.attention.PANDA_SEED_MAP_LABELS`) on `--robot panda`, none (= `noun_target:L10H7` only) otherwise."""
    if getattr(args, "robot", "rby1") != "panda":
        # --- RBY1-REAL CUPID (2026-11-19) — begin: the real RB-Y1 server (real hand capsules given) also accepts the action
        # cell chosen for the basket checkpoint by the paper's head-selection rule (outputs/2026-11-19_rby1_real_cup_identity:
        # rank 1 of 288, eval E1 0.97 / E2 0). noun L10H7 lights all three identical cups.
        if getattr(args, "self_filter_hand_capsules", None) is not None:
            return RBY1_REAL_SEED_MAP_LABELS
        # --- RBY1-REAL CUPID — end
        return ()
    from AG3S.adapters.panda.attention import PANDA_SEED_MAP_LABELS

    return tuple(PANDA_SEED_MAP_LABELS)


def reject_panda_only_flags(ap: argparse.ArgumentParser, args) -> None:
    """SL10 §2.2 — flags that only the Panda server applies: the RB-Y1 server refuses them at start (it would ignore
    them, and the log would read as if the rows were in the QP)."""
    if getattr(args, "robot", "rby1") == "panda":
        return
    if getattr(args, "to_action_box", False) or getattr(args, "to_action_box_margin", None) is not None:
        ap.error("--to-action-box · --to-action-box-margin 는 Panda 의 OSC action 한계를 TrajOpt 행으로 넣는 flag 입니다 "
                 "(--robot panda 만). RB-Y1 서버는 그 변환이 없어 아무 일도 하지 않으므로 거절합니다")
    if getattr(args, "response_model", "robosuite141") != "robosuite141":   # SL11
        ap.error("--response-model 은 Panda 변환 C 의 컨트롤러 지연 모델입니다 (--robot panda 만). RB-Y1 서버는 그 변환이 "
                 "없어 아무 일도 하지 않으므로 거절합니다")
    if getattr(args, "hsr6_placement_contact_lift", False):   # SL10e
        ap.error("--hsr6-placement-contact-lift 는 Panda 서버의 ⑤ 단계 조건입니다 (--robot panda 만). RB-Y1 서버는 "
                 "거절합니다")
    if getattr(args, "attention_head_only", False):   # SL-ATT1
        ap.error("--attention-head-only 은 Panda 서버의 attention camera 선택입니다 (--robot panda 만). RB-Y1 서버는 거절합니다")
    if getattr(args, "attention_inpass", False):   # FWDATT
        ap.error("--attention-inpass 는 Panda 서버의 attention 경로입니다 (--robot panda 만). RB-Y1 서버의 AttentionPolicy 는 "
                 "kv_L4 subtask label 을 항상 싣는데 in-pass 는 그것을 내지 않으므로 거절합니다")
    if getattr(args, "oracle_target_volume", False):   # SL13
        ap.error("--oracle-target-volume 은 Panda LIBERO client 의 정답 segmentation 진단입니다 (--robot panda 만). RB-Y1 서버는 "
                 "거절합니다")
    if getattr(args, "oracle_latch", False) or getattr(args, "placed_rearm", False):   # SL14
        ap.error("--oracle-latch · --placed-rearm 은 Panda 서버의 grasp latch 진단 · 변경입니다 (--robot panda 만). RB-Y1 서버는 "
                 "거절합니다")
    if getattr(args, "grasp_opening_rule", False):   # SL14 (KS)
        ap.error("--grasp-opening-rule 은 Panda 서버의 grasp latch 단순 규칙입니다 (--robot panda 만). RB-Y1 서버는 거절합니다")
    if (getattr(args, "held_support_contact", False)
            or getattr(args, "held_support_contact_finger_mm", None) is not None):   # SL16 HSC
        ap.error("--held-support-contact 는 Panda 손 (panda_hand · 손가락) 의 받침면 접촉 허용입니다 (--robot panda 만). RB-Y1 서버는 "
                 "거절합니다")
    if getattr(args, "gripper_gap_opening", False):   # SL11 §5
        ap.error("--gripper-gap-opening 은 Panda 손가락 두 관절 (finger_joint1 · finger_joint2) 의 간격으로 latch 개도를 재는 flag 입니다 "
                 "(--robot panda 만). RB-Y1 gripper 는 관절이 하나라 거절합니다")
    if getattr(args, "hand_voxel_carve", "off") != "off" or getattr(args, "hand_voxel_carve_mm", None) is not None:   # SL16 HVC
        ap.error("--hand-voxel-carve · --hand-voxel-carve-mm 는 Panda 손 · 손가락 self-filter 구 (panda_hand · panda_leftfinger · "
                 "panda_rightfinger) 를 거리장에서 지우는 flag 입니다 (--robot panda 만). RB-Y1 서버는 그 link 가 없어 아무 일도 "
                 "하지 않으므로 거절합니다")
    if getattr(args, "observe_only", False):   # SL11
        ap.error("--observe-only 는 Panda 서버가 client 에 정책 action 을 그대로 보내는 진단 flag 입니다 (--robot panda 만). "
                 "RB-Y1 서버는 거절합니다")
    if (getattr(args, "external_target_mask", None) is not None
            or getattr(args, "external_target_mask_mode", None) is not None):   # ABL-M6
        ap.error("--external-target-mask 는 Panda 서버가 LIBERO policy RGB 로 code 영상을 만드는 flag 입니다 (--robot panda 만). "
                 "RB-Y1 서버는 거절합니다")


def parse_constraint_sphere_trim(items) -> dict:
    """RBY1-REAL — `LINK=Z` 목록 -> {link: z} (그 link frame 에서 구 아래면 z_c - r 의 하한, 미터)."""
    out = {}
    for text in items or ():
        link, sep, z = str(text).partition("=")
        if not sep or not link:
            raise ValueError(f"--constraint-sphere-trim {text!r}: LINK=Z (미터) 형식")
        zf = float(z)
        if abs(zf) > 0.5:
            raise ValueError(f"--constraint-sphere-trim {text!r}: |z| > 0.5 m (단위는 미터)")
        out[link] = zf
    return out


def trim_constraint_spheres(robot, trim: dict) -> None:
    """RBY1-REAL — 제약 모델에서 `link` 의 구 중 link frame 아래면 (z_c - r) 이 trim[link] 보다 낮은 것을 뺀다.

    MJCF 오른손 손가락은 실물보다 약 21 mm 길다 (손끝 link6 z -289 vs 실물 -268 mm; finger link z 축 = link6 z 축,
    원점 -227.8 mm). 그 끝이 실물에 없는 기하로 테이블 · 블록을 '뚫어' 잡는 chunk 가 collision HOLD 된다
    (11-15 shadow 2 회차 재생 7-9). 자기 필터 모델은 건드리지 않는다. 구는 `_local_spheres` 를 매번 순회하므로
    (urdf_sphere_chain) 만든 직후 같은 순서로 두 목록을 함께 거르면 FK · 이름 · 역할이 맞는다.
    """
    unknown = sorted(set(trim) - set(robot.sphere_link_names))
    if unknown:
        raise ValueError(f"--constraint-sphere-trim: 제약 모델에 없는 link {unknown}")
    keep = [not (link in trim and float(c[2]) - float(r) < trim[link])
            for link, c, r in robot._local_spheres]
    before = len(keep)
    robot._local_spheres = [x for x, k in zip(robot._local_spheres, keep) if k]
    robot._sphere_roles = [x for x, k in zip(robot._sphere_roles, keep) if k]
    logging.warning("!!! RBY1-REAL constraint sphere trim %s: 구 %d -> %d (%d 개 뺌, 자기 필터는 그대로) !!!",
                    ", ".join(f"{k}<{v:+.4f}" for k, v in sorted(trim.items())), before, len(robot._local_spheres),
                    before - len(robot._local_spheres))


def reject_rby1_real_flags(ap: argparse.ArgumentParser, args) -> None:
    """RBY1-REAL (2026-11-15) — the real-RB-Y1 flags are RB-Y1-server only (default off: nothing happens)."""
    given = [f for f, on_ in (("--self-filter-hand-capsules", getattr(args, "self_filter_hand_capsules", None) is not None),
                              ("--self-filter-hand-fingers", getattr(args, "self_filter_hand_fingers", "both") != "both"),
                              ("--noun-rule", getattr(args, "noun_rule", "fruit") != "fruit"),
                              ("--constraint-sphere-trim", bool(getattr(args, "constraint_sphere_trim", None))),
                              ("--latch-revoke-chunks", getattr(args, "latch_revoke_chunks", None) is not None),
                              ("--real-gripper-latch", bool(getattr(args, "real_gripper_latch", False))),
                              ("--latch-carry-closing-only", bool(getattr(args, "latch_carry_closing_only", False))),
                              ("--real-carry-attach", bool(getattr(args, "real_carry_attach", False))),
                              ("--real-hand-trail-carve", bool(getattr(args, "real_hand_trail_carve", False)))) if on_]
    rht_values = [f for f in ("real_hand_trail_history", "real_hand_trail_current_mm", "real_hand_trail_grow_mm",
                              "real_hand_trail_support_mm") if getattr(args, f, None) is not None]
    if getattr(args, "real_hand_trail_held_gated", False):   # RBY1-REAL RHG
        rht_values.append("real_hand_trail_held_gated")
    if rht_values and not getattr(args, "real_hand_trail_carve", False):   # RBY1-REAL RHT
        ap.error(f"--{rht_values[0].replace('_', '-')} 는 --real-hand-trail-carve 의 값입니다 — 함께 주십시오")
    if not given:
        return
    if getattr(args, "robot", "rby1") != "rby1":
        ap.error(f"{' · '.join(given)} 는 실물 RB-Y1 서버 flag 입니다 (--robot rby1 만)")
    if (getattr(args, "self_filter_hand_fingers", "both") != "both"
            and getattr(args, "self_filter_hand_capsules", None) is None):
        ap.error("--self-filter-hand-fingers 는 --self-filter-hand-capsules 와 함께만 줄 수 있습니다")
    if getattr(args, "constraint_sphere_trim", None):
        try:
            parse_constraint_sphere_trim(args.constraint_sphere_trim)
        except ValueError as exc:
            ap.error(str(exc))
    if getattr(args, "real_hand_trail_carve", False):   # RBY1-REAL RHT
        if getattr(args, "self_filter_hand_capsules", None) is None:
            ap.error("--real-hand-trail-carve 는 실물 손 capsule (--self-filter-hand-capsules) 의 부피를 지웁니다 — 함께 주십시오")
        if getattr(args, "esdf_backend", None) != "curobo" or not getattr(args, "fine_voxel", None):
            ap.error("--real-hand-trail-carve 는 cuRobo TSDF 의 미세 · 거친 계층 voxel 을 비웁니다 (--esdf-backend curobo --fine-voxel V)")
        if getattr(args, "hand_voxel_carve", "off") != "off":
            ap.error("--real-hand-trail-carve 와 --hand-voxel-carve 는 같은 자리 (hand_voxel_carve) 를 씁니다 — 하나만")
        hist = getattr(args, "real_hand_trail_history", None)
        if hist is not None and int(hist) < 0:
            ap.error("--real-hand-trail-history 는 0 이상")
        for f in ("real_hand_trail_current_mm", "real_hand_trail_grow_mm", "real_hand_trail_support_mm"):
            v = getattr(args, f, None)
            if v is not None and not (math.isfinite(float(v)) and float(v) >= 0.0):
                ap.error(f"--{f.replace('_', '-')} 는 0 이상 mm")
    if getattr(args, "self_filter_hand_capsules", None) is not None:
        try:
            self_filter_hand_capsules(args)   # 파일 · 형식 오류는 policy 를 올리기 전에
        except (OSError, ValueError, KeyError) as exc:
            ap.error(f"--self-filter-hand-capsules: {exc}")


def rby1_real_record_meta(args) -> dict:
    """RBY1-REAL — constraint-record meta keys, only for the flags that are on (default: `{}`, the meta as before)."""
    out: dict = {}
    if getattr(args, "self_filter_hand_capsules", None) is not None:
        out["self_filter_hand_capsules"] = {"path": str(args.self_filter_hand_capsules),
                                            "fingers": getattr(args, "self_filter_hand_fingers", "both")}
    if getattr(args, "noun_rule", "fruit") != "fruit":
        out["noun_rule"] = args.noun_rule
    if getattr(args, "real_hand_trail_carve", False):   # RBY1-REAL RHT
        out["real_hand_trail_carve"] = hand_voxel_carve_section(args)
    return out


#: RBY1-REAL — `--self-filter-hand-capsules` JSON 의 손 이름 → capsule 이 붙을 URDF link.
REAL_HAND_LINKS = {"left": "link_left_arm_6", "right": "link_right_arm_6"}


def self_filter_hand_capsules(args) -> list:
    """RBY1-REAL — `--self-filter-hand-capsules JSON` → `UrdfCapsule` list (role `self_filter_cover`) for the
    **self-filter** model, or `[]` when the flag is absent (then `build_ag3s` gets no key = the model as before).

    Each JSON capsule is a segment ``a → b`` (m, `link_<side>_arm_6` frame) with `radius` (m). The capsule frame's
    +z runs along ``b − a`` and its origin is the midpoint (`UrdfCapsule` convention). `--self-filter-hand-fingers`
    picks which sides keep their ``role == "fingers"`` capsule."""
    import json

    import numpy as np

    from AG3S.ag3s.robot_models.urdf_sphere_chain import COVER_ROLE, UrdfCapsule

    path = getattr(args, "self_filter_hand_capsules", None)
    if path is None:
        return []
    data = json.loads(pathlib.Path(path).read_text())
    frame = str(data.get("frame", ""))
    if not frame.startswith("link_<side>_arm_6"):
        raise ValueError(f"{path}: frame {frame!r} 는 link_<side>_arm_6 이어야 합니다")
    fingers = getattr(args, "self_filter_hand_fingers", "both")
    keep_fingers = {"both": {"left", "right"}, "left": {"left"}, "right": {"right"}, "none": set()}[fingers]
    out = []
    for side, entry in sorted(dict(data["sides"]).items()):
        if side not in REAL_HAND_LINKS:
            raise ValueError(f"{path}: 모르는 손 {side!r} (left · right)")
        for cap in entry["capsules"]:
            role = str(cap.get("role", ""))
            if role.startswith("fingers") and side not in keep_fingers:
                continue
            a, b, r = np.asarray(cap["a"], float), np.asarray(cap["b"], float), float(cap["radius"])
            if a.shape != (3,) or b.shape != (3,) or not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))) \
                    or not (np.isfinite(r) and r > 0.0):
                raise ValueError(f"{path}: {side} capsule 형식 오류 (a, b = 3 실수, radius > 0): {cap}")
            axis = b - a
            length = float(np.linalg.norm(axis))
            z = axis / length if length > 1e-9 else np.array([0.0, 0.0, 1.0])
            helper = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            x = np.cross(helper, z)
            x /= np.linalg.norm(x)
            origin = np.eye(4)
            origin[:3, :3] = np.stack([x, np.cross(z, x), z], axis=1)
            origin[:3, 3] = 0.5 * (a + b)
            out.append(UrdfCapsule(link=REAL_HAND_LINKS[side], origin=origin, radius=r, length=length,
                                   role=COVER_ROLE))
    if not out:
        raise ValueError(f"{path}: capsule 이 하나도 없습니다")
    return out


def reject_bad_flag_combinations(ap: argparse.ArgumentParser, args, *, seed_map_labels=None) -> None:
    """안전 계층을 끈 채 그 계층의 flag 를 준 조합을 시작할 때 막는다.

    아무 일도 안 하는 flag 를 받아 놓고 뜨면, 로그를 읽는 사람은 그것이 효과가 있었다고 믿는다.

    `seed_map_labels` (SL7): `--target-extent attention-surface` 가 받는 seed 지도의 추가 head. None (기본) = `--robot` 에서
    정한다 (`panda_seed_map_labels`: panda 는 Panda head, rby1 은 없음 = L10H7 만).
    """
    if seed_map_labels is None:
        seed_map_labels = panda_seed_map_labels(args)
    reject_ifg_s2serve_flags(ap, args)   # IFG-S2SERVE
    if getattr(args, "held_support_contact_finger_mm", None) is not None:   # SL16 HSC
        if not getattr(args, "held_support_contact", False):
            ap.error("--held-support-contact-finger-mm 는 --held-support-contact 와 함께만 읽힙니다")
        if float(args.held_support_contact_finger_mm) < 0.0:
            ap.error("--held-support-contact-finger-mm 는 0 이상이어야 합니다 (겹침 허용 깊이, mm)")
    if getattr(args, "reach_at_capture", False) and getattr(args, "latch_reach_hand_relative", False):
        # V11AB-pb1 (benchmark) and T46g (development) are two separate fixes of the same SL5b reach failure;
        # together T46g silently overwrites pb1's reach, so the run would be neither version.
        ap.error("--reach-at-capture (V11AB-pb1) 와 --latch-reach-hand-relative (T46g) 는 같은 SL5b reach "
                 "문제의 서로 다른 수정입니다. 하나만 주십시오")
    # T31 — 표를 줬는데 다른 출처가 쓰이면 그 실행은 적힌 표로 돈 것처럼 읽힌다.
    if getattr(args, "joint_ranges", None) and getattr(args, "limits_source", None) != "config":
        ap.error("--joint-ranges 는 --limits-source config 일 때만 읽힙니다 "
                 f"(지금 {getattr(args, 'limits_source', None)!r}). 둘을 같이 주십시오")
    if getattr(args, "limits_source", None) == "config" and not getattr(args, "joint_ranges", None):
        ap.error("--limits-source config 에는 --joint-ranges FILE 이 필요합니다")
    if args.shadow and args.no_safe:
        ap.error("--shadow 는 안전 계층이 돌아야 뜻이 있습니다 (--no-safe 는 그것을 끕니다). "
                 "shadow 는 '전부 계산하되 수정을 로봇에 보내지 않는' 실행이므로, 계산이 없으면 "
                 "그림자로 둘 것도 없습니다")
    if args.exclude_links and args.no_safe:
        ap.error("--exclude-links 는 제약 모델을 고치는 flag 입니다 (--no-safe 는 그 모델을 "
                 "아예 안 만듭니다). 그대로 띄우면 flag 가 아무 일도 안 하는데 link 를 뺐다고 "
                 "믿게 됩니다")
    if args.no_collision and args.no_safe:
        ap.error("--no-collision 은 **최적화기의 충돌 행만** 끄는 flag 입니다 (--no-safe 는 "
                 "최적화기를 아예 안 돌립니다). 둘을 같이 주면 뜻이 없습니다 — TO 가 안 도는데 "
                 "TO 의 제약을 끄는 것이므로, 그대로 띄우면 ablation 을 했다고 믿게 되는데 실은 "
                 "정책 청크가 그대로 나가는 서버가 뜹니다")
    weights = cost_overrides(args)
    if weights and args.no_safe:
        ap.error("--w-* 는 최적화기의 목적함수를 고치는 flag 입니다 (--no-safe 는 최적화기를 "
                 "아예 안 돌립니다). 그대로 띄우면 목적함수를 바꿨다고 믿게 되는데, 실은 "
                 "정책 청크가 그대로 나가는 서버가 뜹니다")
    # SUBTASK-g — **명시한** `--subtask-gate` (True) 만 거절한다. 안 준 것(None = 기본 on)은
    # 거절하지 않고 `resolve_subtask_gate` 가 gate 를 끄며 한 줄 남긴다.
    if getattr(args, "subtask_gate", None) is True and _label_unavailable(args):
        ap.error("--subtask-gate 는 attention 서버가 싣는 subtask label 을 AG3S 가 읽어야 뜻이 "
                 "있습니다 (--no-safe · --no-attention · --no-perception 은 그 중 하나를 끕니다). "
                 "그대로 띄우면 label 이 늘 없어 gate 가 아무것도 막지 않는데 켰다고 믿게 됩니다")
    if getattr(args, "subtask_probe", None) and (args.no_safe or args.no_attention
                                                 or getattr(args, "no_perception", False)):
        ap.error("--subtask-probe 는 attention 서버의 probe 를 고르는 flag 입니다 (--no-safe · "
                 "--no-attention · --no-perception 은 attention 서버를 안 만듭니다)")
    # T46c A12 (W1) — 인증 갈래는 gate on ∧ label home ∧ PLACED 에서만 열린다. label 이 안 오거나
    # gate 를 끈 조합이면 아무것도 안 하는 flag 다.
    if getattr(args, "placed_no_seed_certify", False):
        if _label_unavailable(args):
            ap.error("--placed-no-seed-certify 는 subtask label (attention 서버) 과 AG3S 인증 술어를 "
                     "읽는 flag 입니다 (--no-safe · --no-attention · --no-perception 은 그 중 하나를 "
                     "끕니다). 그대로 띄우면 효과가 있었다고 믿게 됩니다")
        if getattr(args, "subtask_gate", None) is False:
            ap.error("--placed-no-seed-certify 는 subtask gate on 에서만 열립니다 (--no-subtask-gate "
                     "와 같이 주면 아무 일도 하지 않습니다)")
    if args.target_field_policy != "relax" and args.no_safe:
        ap.error("--target-field-policy 는 안전 계층의 거리장 질의를 고치는 flag 입니다 "
                 "(--no-safe 는 그 계층을 아예 안 만듭니다). 그대로 띄우면 target 을 필드에서 "
                 "뺐다고 믿게 되는데, 실은 어떤 충돌 제약도 없는 서버가 뜹니다")
    if _policy_reads_target_free(args.target_field_policy):
        # T46f A14 — `none` (예외 없음) 은 target-free 계층을 만들지도 읽지도 않으므로 이 요구가 없다.
        # **서버가 뜨기 전에 막는다.** 이 두 조합은 첫 프레임에서 죽는데, 그때는 체크포인트
        # 두 벌이 이미 GPU 에 올라간 뒤이고 로컬은 이미 붙어 있다.
        if args.esdf_backend != "curobo":
            ap.error("--target-field-policy 는 target 없는 계층을 요구하고, 그 계층은 cuRobo "
                     "backend 만 만듭니다 (--esdf-backend curobo). legacy 로는 정책을 켰다고 "
                     "믿은 채 아무 일도 일어나지 않습니다")
        if not args.fine_voxel:
            ap.error("--target-field-policy 는 미세 계층 한 겹으로 만들어집니다. "
                     "--fine-voxel 0 은 단일 계층이므로 정책이 아무 일도 하지 않습니다")
    # T44 I1 (A1) — begin
    owned_given = [flag for flag, v in (("--owned-tie-voxels", args.owned_tie_voxels),
                                        ("--owned-max-dist-voxels", args.owned_max_dist_voxels),
                                        ("--owned-unowned", args.owned_unowned),
                                        # T46 F1 · F2
                                        ("--nontarget-evidence", args.nontarget_evidence),
                                        ("--nontarget-shell-voxels", args.nontarget_shell_voxels),
                                        ("--owned-ambiguous", args.owned_ambiguous))
                   if v is not None]
    if owned_given and args.target_exclusion != "ball-owned":
        ap.error(f"{', '.join(owned_given)} 는 --target-exclusion ball-owned 에서만 읽힙니다 — "
                 "그대로 띄우면 효과가 있었다고 믿게 됩니다")
    if args.target_exclusion != "ball" and not _policy_reads_target_free(args.target_field_policy):
        ap.error("--target-exclusion ball-owned 는 target 없는 계층에서 동작합니다 — "
                 "--target-field-policy exclude-authorized (또는 exclude-all) 와 함께 주십시오 "
                 "(relax · none 은 그 계층을 만들지 않습니다)")
    # T44 I1 (A1) — end
    # T46 F1 — begin
    if args.nontarget_shell_voxels is not None:
        if args.nontarget_evidence != "surface":
            ap.error("--nontarget-shell-voxels 는 --nontarget-evidence surface 에서만 읽힙니다 — "
                     "그대로 띄우면 효과가 있었다고 믿게 됩니다")
        if not (math.isfinite(args.nontarget_shell_voxels) and args.nontarget_shell_voxels > 0):
            ap.error(f"--nontarget-shell-voxels 는 유한한 양수입니다 (받은 값 {args.nontarget_shell_voxels})")
    # T46 F1 — end
    # AG3S-PRE-CORE-TO-STEMCAP — begin
    cap_on = getattr(args, "target_stem_cap", None) not in (None, "off")
    cap_given = [flag for flag, v in (("--stem-cap-radius-mm", getattr(args, "stem_cap_radius_mm", None)),
                                      ("--stem-cap-top-mm", getattr(args, "stem_cap_top_mm", None)),
                                      ("--stem-cap-bottom-fit-frac", getattr(args, "stem_cap_bottom_fit_frac", None)))
                 if v is not None]
    if cap_given and not cap_on:
        ap.error(f"{', '.join(cap_given)} 는 --target-stem-cap in_ball · full 에서만 읽힙니다 — "
                 "그대로 띄우면 효과가 있었다고 믿게 됩니다")
    if cap_on:
        if args.target_exclusion != "ball-owned":
            ap.error("--target-stem-cap 은 ball-owned 미세 target-free 계층에 거는 것입니다 — "
                     "--target-exclusion ball-owned 와 함께 주십시오")
        if getattr(args, "target_extent", None) in ("oracle-visible", "attention-surface"):
            ap.error(f"--target-extent {args.target_extent} 는 ball-owned 분할을 oracle 경로로 대신합니다 — "
                     "--target-stem-cap 은 그 분할에만 걸리므로 함께 주면 효과가 없습니다")
        for flag, v, ok in (("--stem-cap-radius-mm", getattr(args, "stem_cap_radius_mm", None), lambda x: x > 0),
                            ("--stem-cap-top-mm", getattr(args, "stem_cap_top_mm", None), lambda x: x >= 0),
                            ("--stem-cap-bottom-fit-frac", getattr(args, "stem_cap_bottom_fit_frac", None),
                             lambda x: True)):
            if v is not None and not (math.isfinite(v) and ok(v)):
                ap.error(f"{flag} 가 올바르지 않습니다 (radius > 0 · top ≥ 0 · 유한, 받은 값 {v})")
    # AG3S-PRE-CORE-TO-STEMCAP — end
    # T46e A13 — begin
    extent = getattr(args, "target_extent", None)
    oracle_on = extent in ("oracle-visible", "attention-surface")   # IFG-CL1: the same oracle path
    oracle_given = [flag for flag, v in (("--oracle-extent-identity", getattr(args, "oracle_extent_identity", None)),
                                         ("--oracle-max-dist-voxels", getattr(args, "oracle_max_dist_voxels", None)))
                    if v is not None]
    if getattr(args, "oracle_target_volume", False) and extent != "oracle-visible":   # SL13
        ap.error("--oracle-target-volume 은 --target-extent oracle-visible 에서만 읽힙니다 (attention-surface 포함 다른 extent 는 "
                 "정답 target 표본이 없거나 다른 경로입니다) — 그대로 띄우면 효과가 있었다고 믿게 됩니다")
    if oracle_given and not oracle_on:
        ap.error(f"{', '.join(oracle_given)} 는 --target-extent oracle-visible · attention-surface 에서만 읽힙니다 — "
                 "그대로 띄우면 효과가 있었다고 믿게 됩니다")
    # SL-GTTO — the GT grounding reads the code images the oracle extent stores (and requires from the client)
    if getattr(args, "grounding_source", "attention") == "oracle":
        if extent != "oracle-visible":
            ap.error("--grounding-source oracle 는 client 의 GT code 영상을 읽습니다 — 서버가 그것을 받는 것은 "
                     f"--target-extent oracle-visible 뿐입니다 (받은 값 {extent}); 함께 주십시오")
        if args.no_safe or getattr(args, "no_perception", False):
            ap.error("--grounding-source oracle 는 AG3S 의 grounding flag 입니다 (--no-safe · --no-perception 은 "
                     "그것을 안 만듭니다)")
    # SL-GTTO2 — the two GT flags act on the GT grounding only
    if getattr(args, "grasp_opening_rule_moved", None) is not None and not getattr(args, "grasp_opening_rule", False):   # SL-GTTO11
        ap.error("--grasp-opening-rule-moved 는 --grasp-opening-rule 의 attach 검사입니다 — 함께 주십시오")
    if getattr(args, "grasp_zone_keep_palm_obstacles", False) and not getattr(args, "grasp_zone_release", False):   # SL-SOTA13
        ap.error("--grasp-zone-keep-palm-obstacles 는 --grasp-zone-release 의 예외입니다 — 함께 주십시오")
    if getattr(args, "grasp_zone_keep_palm_steps", None) is not None:   # SL-SOTA14
        if not getattr(args, "grasp_zone_keep_palm_obstacles", False):
            ap.error("--grasp-zone-keep-palm-steps 는 --grasp-zone-keep-palm-obstacles 의 범위입니다 — 함께 주십시오")
        if int(args.grasp_zone_keep_palm_steps) < 1:
            ap.error("--grasp-zone-keep-palm-steps 는 1 이상이어야 합니다")
    if getattr(args, "grasp_opening_rule_reach_sticky", False) and not (   # SL-SOTA11
            getattr(args, "grasp_opening_rule", False) and getattr(args, "grasp_reach_sticky", False)):
        ap.error("--grasp-opening-rule-reach-sticky 는 --grasp-opening-rule · --grasp-reach-sticky 와 함께만")
    if getattr(args, "ee_action_qp_translation_only", False) and not getattr(args, "ee_action_qp", False):   # SL-QE2
        ap.error("--ee-action-qp-translation-only 는 --ee-action-qp 의 QP 변수만 줄입니다 — 함께 주십시오")
    if getattr(args, "ee_action_qp_rotation_release", False) and not (   # SL-SOTA10
            getattr(args, "ee_action_qp_translation_only", False) and getattr(args, "obstacle_row_patience", None) is not None):
        ap.error("--ee-action-qp-rotation-release 는 --ee-action-qp-translation-only · --obstacle-row-patience 와 함께만")
    if getattr(args, "graspable_hand_sized_mm", None) is not None and not (   # SL-SOTA18
            0.0 < float(args.graspable_hand_sized_mm) <= 500.0):
        ap.error("--graspable-hand-sized-mm 은 0 초과 500 이하의 길이 (mm) 입니다")
    if getattr(args, "attention_split_wide", False) and getattr(args, "attention_split_radius_mm", None) is None:   # SL-SOTA19
        ap.error("--attention-split-wide 는 --attention-split-radius-mm 의 재군집 반경을 씁니다 — 함께 주십시오")
    if getattr(args, "graspable_hand_sized_attention_top", False) and getattr(args, "graspable_hand_sized_mm", None) is None:
        ap.error("--graspable-hand-sized-attention-top 은 --graspable-hand-sized-mm 와 함께만")   # SL-SOTA18b
    if getattr(args, "ee_action_qp_scaled", False) and not getattr(args, "ee_action_qp", False):   # SL-GTTO11
        ap.error("--ee-action-qp-scaled 는 --ee-action-qp 의 QP 형태만 바꿉니다 — 함께 주십시오")
    for flag in ("oracle_admissible", "oracle_held_target", "oracle_destination", "oracle_robot_mask",
                 "oracle_obstacle_objects"):   # + SL-GTTO10 / 15 / 19
        if getattr(args, flag, False) and getattr(args, "grounding_source", "attention") != "oracle":
            ap.error(f"--{flag.replace('_', '-')} 는 --grounding-source oracle 에서만 읽힙니다 (GT 가 target 을 "
                     "말할 때만 뜻이 있다) — 그대로 띄우면 효과가 있었다고 믿게 됩니다")
    # IFG-CL2 — begin
    if getattr(args, "hybrid_identity", None) is not None and extent != "attention-surface-hybrid":
        ap.error("--hybrid-identity 는 --target-extent attention-surface-hybrid 에서만 읽힙니다 — "
                 "그대로 띄우면 효과가 있었다고 믿게 됩니다")
    v = getattr(args, "hybrid_other_exclude_voxels", None)   # IFG-CL2b
    if v is not None and extent != "attention-surface-hybrid":
        ap.error("--hybrid-other-exclude-voxels 는 --target-extent attention-surface-hybrid 에서만 읽힙니다 — "
                 "그대로 띄우면 효과가 있었다고 믿게 됩니다")
    if v is not None and not (math.isfinite(float(v)) and float(v) >= 0.0):
        ap.error(f"--hybrid-other-exclude-voxels 는 유한한 0 이상의 수여야 합니다 (받은 값 {v})")
    if extent == "attention-surface-hybrid":
        if getattr(args, "target_exclusion", "ball") != "ball-owned":
            ap.error("--target-extent attention-surface-hybrid 는 ball-owned 분할에 보호를 겁니다 — "
                     f"--target-exclusion ball-owned 와 함께 주십시오 (받은 값 {args.target_exclusion})")
        if not _policy_reads_target_free(args.target_field_policy):
            ap.error("--target-extent attention-surface-hybrid 는 target 없는 계층의 분할을 바꿉니다 — "
                     "--target-field-policy exclude-authorized (또는 exclude-all) 와 함께 주십시오 "
                     f"(받은 값 {args.target_field_policy}: relax · none 은 그 계층을 만들지 않습니다)")
        if args.no_safe or getattr(args, "no_perception", False):
            ap.error("--target-extent attention-surface-hybrid 는 AG3S 의 거리장을 고치는 flag 입니다 "
                     "(--no-safe · --no-perception 은 그것을 안 만듭니다)")
    # IFG-CL2 — end
    # T78 갈래 B — begin
    if getattr(args, "attention_surface_device", None) == "cuda":
        if extent != "attention-surface":
            ap.error("--attention-surface-device cuda 는 --target-extent attention-surface 의 표면 선택에만 걸립니다 "
                     f"(받은 --target-extent {extent!r}) — 그대로 띄우면 효과가 있었다고 믿게 됩니다")
        if args.no_safe or getattr(args, "no_perception", False):
            ap.error("--attention-surface-device cuda 는 AG3S 의 표면 선택을 옮기는 flag 입니다 "
                     "(--no-safe · --no-perception 은 그것을 안 만듭니다)")
    # T78 갈래 B — end
    # IFG-CL1 — begin
    if extent in ("attention-surface", "attention-surface-hybrid"):   # IFG-CL2: the same locked source
        from AG3S.trajopt.attention_source import parse_attention_source

        spec = getattr(args, "attention_source", None)
        try:
            src = None if spec is None else parse_attention_source(spec)
        except ValueError:
            src = None
        # --- T90 — begin: the hidden probe replaces the seed map (`seed_map_source_ok`)
        from AG3S.trajopt.attention_source import seed_map_source_ok

        if not seed_map_source_ok(src, seed_map_labels):
        # --- T90 — end
            ap.error(f"--target-extent {extent} 는 IFG LOCK 의 seed 지도 (noun L10H7) 로 고정된 방법입니다 — "
                     f"--attention-source noun_target:L10H7 와 함께 주십시오 (받은 값 {spec!r})"
                     + (f" (--robot panda: {', '.join(seed_map_labels)} 도 받습니다)" if seed_map_labels else ""))
        if args.no_attention:
            ap.error(f"--target-extent {extent} 는 attention 이 필요합니다 (--no-attention 과 함께 줄 수 없습니다)")
    if getattr(args, "robot_mask", None) == "render" and (args.no_safe or getattr(args, "no_perception", False)):
        ap.error("--robot-mask render 는 AG3S 의 depth mask 를 고치는 flag 입니다 "
                 "(--no-safe · --no-perception 은 그것을 안 만듭니다)")
    # IFG-CL1 — end
    # T78 갈래 A — begin
    t78 = [f for f, on in (("--surface-split", getattr(args, "surface_split", False)),
                           ("--surface-target-check", getattr(args, "surface_target_check", None) not in (None, "off")),
                           ("--surface-keep-last", getattr(args, "surface_keep_last", False)),
                           ("--surface-grasp-hold", getattr(args, "surface_grasp_hold", False)),
                           ("--surface-no-ball", getattr(args, "surface_no_ball", False)),
                           ("--surface-reattach-hull", getattr(args, "surface_reattach_hull", None) is not None),   # T78b
                           ("--surface-hull-fill", getattr(args, "surface_hull_fill", False)),   # T78b
                           ("--surface-seed-ats-gate", getattr(args, "surface_seed_ats_gate", False))) if on]   # SL7f
    if t78 and extent != "attention-surface":
        ap.error(f"{', '.join(t78)} 는 --target-extent attention-surface 의 영역 후처리입니다 — 그대로 띄우면 효과가 있었다고 "
                 "믿게 됩니다")
    if (getattr(args, "surface_grasp_hold", False) or getattr(args, "surface_no_ball", False)) \
            and not getattr(args, "surface_keep_last", False):
        ap.error("--surface-grasp-hold · --surface-no-ball 은 --surface-keep-last 와 함께만 줄 수 있습니다")
    if getattr(args, "surface_no_ball", False) and getattr(args, "target_free_coarse", False):
        ap.error("--surface-no-ball 은 공을 만들지 않습니다 — --target-free-coarse (공으로만 짓는 거친 계층) 와 함께 줄 수 없습니다")
    if getattr(args, "surface_split", False) and getattr(args, "attention_split_radius_mm", None) is None:
        from AG3S.ag3s.config import ClusteringConfig

        if ClusteringConfig.attention_split_radius is None:
            ap.error("--surface-split 은 --attention-split-radius-mm 의 재군집 반경을 씁니다")
    # T78b
    if getattr(args, "surface_reattach_hull", None) is not None:
        v = float(args.surface_reattach_hull)
        if not (math.isfinite(v) and v >= 0.0):
            ap.error(f"--surface-reattach-hull 은 0 이상의 유한한 mm 여야 합니다: {v}")
        if not getattr(args, "surface_split", False):
            ap.error("--surface-reattach-hull 은 --surface-split 이 버리려는 덩어리를 다시 붙입니다 — 함께만 줄 수 있습니다")
    if getattr(args, "surface_hull_fill", False) and not (getattr(args, "surface_keep_last", False)
                                                          and getattr(args, "surface_no_ball", False)):
        ap.error("--surface-hull-fill 은 --surface-keep-last · --surface-no-ball 과 함께만 줄 수 있습니다")
    # --- T78d — begin
    _t78d_reject(ap, args, extent)
    # --- T78d — end
    # --- T97 — begin
    _t97_reject(ap, args)
    # --- T97 — end
    # --- T78e — begin
    if getattr(args, "surface_memory_target_sticky", False):
        if extent != "attention-surface":
            ap.error("--surface-memory-target-sticky 는 --target-extent attention-surface 의 표본 기억 규칙입니다 — "
                     "그대로 띄우면 효과가 있었다고 믿게 됩니다")
        if not getattr(args, "surface_keep_last", False):
            ap.error("--surface-memory-target-sticky 는 --surface-keep-last 와 함께만 줄 수 있습니다")
    # --- T78e — end
    # --- T78f — begin
    if getattr(args, "surface_contact_allowance_mm", None) is not None:
        v = float(args.surface_contact_allowance_mm)
        if extent != "attention-surface":
            ap.error("--surface-contact-allowance-mm 는 --target-extent attention-surface 의 손 층 지우기 규칙입니다 — "
                     "그대로 띄우면 효과가 있었다고 믿게 됩니다")
        if not getattr(args, "surface_keep_last", False):
            ap.error("--surface-contact-allowance-mm 는 --surface-keep-last 와 함께만 줄 수 있습니다")
        from AG3S.ag3s.config import EsdfConfig

        md = getattr(args, "oracle_max_dist_voxels", None)
        reach = (float(EsdfConfig.oracle_max_dist_voxels if md is None else md)
                 * float(getattr(args, "fine_voxel", None) or getattr(args, "voxel", 0.0)) * 1e3)
        if not (math.isfinite(v) and 0.0 < v <= reach + 1e-9):
            ap.error(f"--surface-contact-allowance-mm 는 0 < M ≤ 후보 거리 ({reach:g} mm = oracle-max-dist-voxels × "
                     f"fine voxel) 여야 합니다: {v}")
    # --- T78f — end
    # --- T96 — begin
    _t96_reject(ap, args, extent)
    # --- T96 — end
    _t96c_reject(ap, args)   # T96c
    _t96d_reject(ap, args)   # T96d
    _t96e_reject(ap, args)   # T96e
    # T78 갈래 A — end
    if oracle_on:
        # T46f A14c — `none` (예외 없음, T46f A14) 도 `relax` 처럼 target-free 계층을 만들지 않는다: oracle 이 바꿀
        # 계층이 없다. `--links` (gripper_wrist 포함) 와는 무관하다 — 형상은 제약 모델, oracle 은 거리장이다.
        if not _policy_reads_target_free(args.target_field_policy):
            ap.error(f"--target-extent {extent} 는 target 없는 계층의 범위를 바꿉니다 — "
                     "--target-field-policy exclude-authorized (또는 exclude-all) 와 함께 주십시오 "
                     f"(받은 값 {args.target_field_policy}: relax · none 은 그 계층을 만들지 않습니다)")
        if args.no_safe or getattr(args, "no_perception", False):
            ap.error(f"--target-extent {extent} 는 AG3S 의 거리장을 고치는 flag 입니다 "
                     "(--no-safe · --no-perception 은 그것을 안 만듭니다)")
        if args.nontarget_evidence not in (None, "proximity") or args.owned_ambiguous not in (None, "keep"):
            ap.error(f"--target-extent {extent} 는 ball-owned 미세 계층의 분할을 oracle 경로로 대신합니다 — "
                     "--nontarget-evidence surface · --owned-ambiguous remove (T46 F1 · F2) 는 그 분할에만 걸리므로 "
                     "함께 주면 효과가 없습니다")
        md = getattr(args, "oracle_max_dist_voxels", None)
        if md is not None and not (math.isfinite(md) and md > 0):
            ap.error(f"--oracle-max-dist-voxels 는 유한한 양수입니다 (받은 값 {md})")
    # T46e A13 — end
    # T44c A5 — begin
    if args.target_free_coarse and not _policy_reads_target_free(args.target_field_policy):
        ap.error("--target-free-coarse 는 target 없는 계층에서 동작합니다 — "
                 "--target-field-policy exclude-authorized (또는 exclude-all) 와 함께 주십시오")
    # T44c A5 — end
    # T44c A6 — begin
    if args.target_free_coarse_sign_floor is not None and not args.target_free_coarse:
        ap.error("--target-free-coarse-sign-floor 는 --target-free-coarse 의 거친 target-free 계층에만 "
                 "걸립니다 — 함께 주십시오")
    # T44c A6 — end
    # T44e A8 — begin
    if args.target_free_coarse_support is not None and not args.target_free_coarse:
        ap.error("--target-free-coarse-support 는 --target-free-coarse 의 거친 target-free 계층에만 "
                 "걸립니다 — 함께 주십시오")
    # T44e A8 — end
    # T44b A4 — begin
    if getattr(args, "held_permission_parent_links", None) is not None:
        if args.held_permission_parent_links < 0:
            ap.error(f"--held-permission-parent-links 는 0 이상의 link 수입니다 "
                     f"(받은 값 {args.held_permission_parent_links})")
        if not getattr(args, "target_permission_strict", False):
            ap.error("--held-permission-parent-links 는 --target-permission-strict 에서만 읽힙니다 — "
                     "그대로 띄우면 효과가 있었다고 믿게 됩니다")
    rr = getattr(args, "attention_split_radius_mm", None)
    if rr is not None and not (math.isfinite(rr) and rr > 0.0):
        ap.error(f"--attention-split-radius-mm 는 양의 mm 입니다 (받은 값 {rr})")
    a4_ag3s = [f for f, on in (("--attention-split-radius-mm", rr is not None),
                               ("--attention-split-ratio-source",
                                getattr(args, "attention_split_ratio_source", None) is not None),
                               ("--attention-split-partition", getattr(args, "attention_split_partition", False)),
                               ("--split-supersedes-anchor", getattr(args, "split_supersedes_anchor", False))) if on]
    if a4_ag3s and (args.no_safe or getattr(args, "no_perception", False)):
        ap.error(f"{', '.join(a4_ag3s)} 는 AG3S target grounding 의 flag 입니다 (--no-safe · "
                 "--no-perception 은 그것을 안 만듭니다) — 빼고 띄우십시오")
    # T44b A4 — end
    if getattr(args, "latch_reach_kept_unseen", False) and not getattr(args, "latch_reach_hand_relative", False):
        ap.error("--latch-reach-kept-unseen 는 --latch-reach-hand-relative 의 손 기준 reach 에만 작용합니다 — "
                 "함께 주십시오")   # IFG-HSR
    if getattr(args, "real_carry_radius_mm", None) is not None and not getattr(args, "real_carry_attach", False):
        ap.error("--real-carry-radius-mm 는 --real-carry-attach 의 값입니다 — 함께 주십시오")   # RBY1-REAL RCV
    if getattr(args, "latch_carry_closing_only", False) and not getattr(args, "latch_carry_from_closing", False):
        ap.error("--latch-carry-closing-only 는 --latch-carry-from-closing 의 동작을 좁힙니다 — 함께 주십시오")   # RBY1-REAL RCC
    if getattr(args, "latch_carry_from_closing", False) and not getattr(args, "latch_reach_hand_relative", False):
        ap.error("--latch-carry-from-closing 는 --latch-reach-hand-relative 의 손 기준 reach 에만 작용합니다 — "
                 "함께 주십시오")   # IFG-HSR2
    if (getattr(args, "grasp_anchor_radius_mm", None) is not None and getattr(args, "grasp_anchor", None) is None
            and getattr(args, "grasp_goal_box", None) is None):
        ap.error("--grasp-anchor-radius-mm 는 --grasp-anchor 또는 --grasp-goal-box 와 함께만 씁니다")   # IFG-TOA / E1-B
    if getattr(args, "grasp_anchor_path_weight", None) is not None:   # AG3S-PRE-CORE-TO E1-C
        if getattr(args, "grasp_anchor", None) is None:
            ap.error("--grasp-anchor-path-weight 는 --grasp-anchor 의 경로 추종 항 가중치입니다 — --grasp-anchor 와 함께 주십시오")
        w = float(args.grasp_anchor_path_weight)
        if not (math.isfinite(w) and w >= 0.0):
            ap.error("--grasp-anchor-path-weight W 는 0 이상이어야 합니다")
    if getattr(args, "grasp_goal_box", None) is not None:              # AG3S-PRE-CORE-TO E1-B
        r = float(args.grasp_goal_box)
        if not (math.isfinite(r) and r > 0.0):
            ap.error("--grasp-goal-box MM 은 0 보다 커야 합니다")
        if getattr(args, "grasp_anchor", None) is not None:
            ap.error("--grasp-goal-box (E1-B, 비용 없는 목표 상자) 와 --grasp-anchor (IFG-TOA · E1-C, 비용) 는 함께 쓰지 "
                     "않습니다 — 하나만 주십시오")
    if getattr(args, "wrist_track_scale", None) is not None and not 0.0 < float(args.wrist_track_scale) < 1.0:
        ap.error("--wrist-track-scale 은 0 과 1 사이 (끝 제외) 값이어야 합니다")   # IFG-TOW
    if getattr(args, "grasp_anchor", None) is not None and not float(args.grasp_anchor) > 0.0:
        ap.error("--grasp-anchor W 는 0 보다 커야 합니다")   # IFG-TOA
    _t72b = [f for f, on in (("--grasp-set-track-scale", getattr(args, "grasp_set_track_scale", None) is not None),
                              ("--grasp-set-full-horizon", bool(getattr(args, "grasp_set_full_horizon", False))),
                              ("--grasp-set-field-only", bool(getattr(args, "grasp_set_field_only", False))),
                              ("--grasp-set-gate-mm", getattr(args, "grasp_set_gate_mm", None) is not None),
                              ("--grasp-set-budget-ms", getattr(args, "grasp_set_budget_ms", None) is not None)) if on]
    if _t72b and not getattr(args, "grasp_set_to", False):
        ap.error(f"{', '.join(_t72b)} 은 --grasp-set-to 와 함께만 줄 수 있습니다")   # T72 step 1 · T72b
    for flag, v in (("--grasp-set-gate-mm", getattr(args, "grasp_set_gate_mm", None)),
                    ("--grasp-set-budget-ms", getattr(args, "grasp_set_budget_ms", None))):
        if v is not None and not (math.isfinite(float(v)) and float(v) > 0.0):
            ap.error(f"{flag} 는 0 보다 큰 값이어야 합니다")
    if getattr(args, "grasp_set_to", False):   # T72
        clash = [f for f, on in (("--grasp-anchor", getattr(args, "grasp_anchor", None) is not None),
                                 ("--grasp-goal-box", getattr(args, "grasp_goal_box", None) is not None),
                                 ("--geo-grasp", bool(getattr(args, "geo_grasp", False)))) if on]
        if clash:
            ap.error(f"--grasp-set-to (T72 grasp 후보 집합 도달 제약) 은 {', '.join(clash)} 를 대신합니다 — 함께 줄 수 "
                     "없습니다")
        if getattr(args, "grasp_set_track_scale", None) is not None and not 0.0 < float(args.grasp_set_track_scale) <= 1.0:
            ap.error("--grasp-set-track-scale S 는 0 < S ≤ 1 이어야 합니다")
        if getattr(args, "no_safe", False) or getattr(args, "no_perception", False):
            ap.error("--grasp-set-to 는 SafePolicy 의 AG3S target 점군 · grasp latch 가 필요합니다 (--no-safe · "
                     "--no-perception 과 함께 줄 수 없습니다)")
    if (getattr(args, "grasp_goal_window", None) or "close") != "close" and getattr(args, "grasp_anchor", None) is None \
            and getattr(args, "grasp_goal_box", None) is None:
        ap.error("--grasp-goal-window widen 은 쥐기 목표 항 (--grasp-anchor) 또는 목표 상자 (--grasp-goal-box) 의 목표 행을 "
                 "넓히는 flag 입니다 — 둘 중 하나와 함께 주십시오")   # AG3S-PRE-CORE-TO-GGW
    if getattr(args, "continuity_after_grasp", False) and getattr(args, "w_continuity", None) is not None \
            and not float(args.w_continuity) > 0.0:
        ap.error("--continuity-after-grasp 는 연속성 항 (w_continuity > 0) 을 쥐기 전에 빼는 flag 입니다 — "
                 "--w-continuity 0 과 함께 주면 아무 일도 하지 않습니다")   # AG3S-PRE-CORE-TO-GGW
    if getattr(args, "deflection_rate_after_grasp", False) and not (
            getattr(args, "w_deflection_rate", None) is not None and float(args.w_deflection_rate) > 0.0):
        ap.error("--deflection-rate-after-grasp 는 --w-deflection-rate (> 0) 항을 쥐기 전에 빼는 flag 입니다 — "
                 "--w-deflection-rate 와 함께 주십시오")   # IFG-TOB
    t43t_ag3s = [name for name, on in (
        ("--closing-keep-geometry", getattr(args, "closing_keep_geometry", False)),
        ("--kept-geometry-follow", getattr(args, "kept_geometry_follow", False)),  # IFG-FOLLOW
        ("--free-space-carve / --robot-occupied-free / --tsdf-*-decay / --target-layer / --roi-carve",
         bool(dynamic_field_section(args))),  # AG3S-DYNAMIC-FIELD · AG3S-TASK-DYNAMIC-MAP
        ("--target-volume-exempt", getattr(args, "target_volume_exempt", False)),
        ("--latched-identity-hold", getattr(args, "latched_identity_hold", False)),
        ("--target-vacancy-release", getattr(args, "target_vacancy_release", False)),   # T81
        ("--identity-switch-window", getattr(args, "identity_switch_window", None) is not None),   # SL8b
        ("--identity-attention-release", getattr(args, "identity_attention_release", None) is not None),   # SL8b
        ("--refused-identity-release", getattr(args, "refused_identity_release", None) is not None),
        ("--supported-max-bottom-mm", getattr(args, "supported_max_bottom_mm", None) is not None),
        ("--held-slip-detach", getattr(args, "held_slip_detach", False)),
        ("--gripper-gap-opening", getattr(args, "gripper_gap_opening", False)),   # SL11 §5
        ("--latch-reach-hand-relative", getattr(args, "latch_reach_hand_relative", False)),  # T46g
        ("--latch-reach-kept-unseen", getattr(args, "latch_reach_kept_unseen", False)),  # IFG-HSR
        ("--latch-carry-from-closing", getattr(args, "latch_carry_from_closing", False)),  # IFG-HSR2
        ("--held-cover-cap-mm", getattr(args, "held_cover_cap_mm", None) is not None),
        ("--hold-follow-to", getattr(args, "hold_follow_to", None) is not None),
        ("--held-free-observed-mm", getattr(args, "held_free_observed_mm", None) is not None),
        ("--held-free-query-spheres", getattr(args, "held_free_query_spheres", False)),   # SL10d
        ("--hand-voxel-carve", getattr(args, "hand_voxel_carve", "off") != "off"))   # SL16 HVC
        if on]
    if not getattr(args, "target_vacancy_release", False) and any(
            getattr(args, f, None) is not None for f in _T81_THRESHOLDS):   # T81
        ap.error("--target-vacancy-delta-mm · -p-empty · -p-present · -min-points · -samples 는 "
                 "--target-vacancy-release 의 문턱입니다 — 함께 주십시오")
    reject_identity_rules_flags(ap, args)   # SL8b
    if t43t_ag3s and (args.no_safe or getattr(args, "no_perception", False)):
        ap.error(f"{', '.join(t43t_ag3s)} 는 AG3S / SafePolicy 의 flag 입니다 (--no-safe · "
                 "--no-perception 은 그것을 안 만듭니다) — 빼고 띄우십시오")
    # T57-A — begin
    reject_t57a_flags(ap, args)
    # T57-A — end
    reject_hsr6_flags(ap, args)   # AG3S-CORE-EVAL-HSR6
    reject_hsr5_flags(ap, args)   # T82
    reject_subtask_from_latch(ap, args)   # T92
    reject_subtask_from_phase_machine(ap, args)   # T91c
    reject_fm_guide(ap, args)   # T93
    if getattr(args, "held_cover_cap_mm", None) is not None and not (
            args.held_cover_cap_mm >= 0.0 and math.isfinite(args.held_cover_cap_mm)):
        ap.error(f"--held-cover-cap-mm 는 0 이상의 mm 입니다 (받은 값 {args.held_cover_cap_mm})")
    if getattr(args, "hold_follow_to", None) is not None and args.hold_follow_to < 1:
        ap.error(f"--hold-follow-to 는 1 이상의 청크 수입니다 (받은 값 {args.hold_follow_to})")
    # AG3S-TASK-DYNAMIC-MAP: both act on the cuRobo TSDFs; ① needs the followed geometry — without it a pushed
    # object's pixels miss the frozen geometry and enter the static TSDF (task §3).
    if ((getattr(args, "target_layer", False) or getattr(args, "roi_carve", False))
            and getattr(args, "esdf_backend", None) != "curobo"):
        ap.error("--target-layer · --roi-carve 는 cuRobo TSDF 에 걸립니다 (--esdf-backend curobo)")
    if getattr(args, "no_roi_carve", False) and getattr(args, "roi_carve_device", None) not in (None, "cpu"):
        ap.error("--roi-carve-device 는 관심 영역 지우기의 실행 위치입니다 — --no-roi-carve 와 함께 쓸 수 없습니다")
    if getattr(args, "no_roi_carve", False) and any(getattr(args, n, None) not in (None, False) for n in _ROI_CARVE_FLAGS):
        ap.error("--no-roi-carve 와 관심 영역 지우기 flag (--roi-carve · --roi-pad-mm · --roi-carve-footprint*) 는 함께 쓸 수 없습니다")
    if ((getattr(args, "roi_carve_footprint_pad_px", None) is not None or getattr(args, "roi_carve_footprint_robot", None) is not None)
            and not getattr(args, "roi_carve_footprint", False)):
        ap.error("--roi-carve-footprint-pad-px · --roi-carve-footprint-robot 는 --roi-carve-footprint 의 설정입니다 — 함께 주십시오")
    if getattr(args, "roi_carve_footprint_pad_px", None) is not None and args.roi_carve_footprint_pad_px < 0:
        ap.error(f"--roi-carve-footprint-pad-px 는 0 이상입니다 (받은 값 {args.roi_carve_footprint_pad_px})")
    if getattr(args, "roi_carve_footprint", False) and not getattr(args, "roi_carve", False):
        ap.error("--roi-carve-footprint 는 --roi-carve 의 판정 방식입니다 — 함께 주십시오")
    if getattr(args, "target_layer", False) and not getattr(args, "kept_geometry_follow", False):
        ap.error("--target-layer 는 --kept-geometry-follow 와 함께만 씁니다 (밀린 물체의 pixel 이 고정 형상과 "
                 "맞지 않아 정적 TSDF 로 들어간다)")
    for flag, name in (("--target-layer-tol-mm", "target_layer_tol_mm"),
                       ("--target-layer-reset-mm", "target_layer_reset_mm"), ("--roi-pad-mm", "roi_pad_mm")):
        v = getattr(args, name, None)
        if v is not None and not (math.isfinite(v) and v > 0.0):
            ap.error(f"{flag} 는 양수 mm 입니다 (받은 값 {v})")
    if (getattr(args, "held_free_observed_mm", None) is not None
            and getattr(args, "esdf_backend", None) != "curobo"):
        ap.error("--held-free-observed-mm 는 cuRobo TSDF 의 voxel 을 비웁니다 (--esdf-backend curobo)")
    if getattr(args, "held_free_query_spheres", False) and (
            getattr(args, "esdf_backend", None) != "curobo" or not getattr(args, "held_body_cover", False)):
        ap.error("--held-free-query-spheres 는 cuRobo TSDF 의 voxel 을 비웁니다 (--esdf-backend curobo) 그리고 "
                 "질의 구가 쥔 몸통 구일 때만 기존 구와 다릅니다 (--held-body-cover). 그대로 띄우면 효과가 "
                 "있었다고 믿게 됩니다 — 함께 주십시오")
    if getattr(args, "hand_voxel_carve", "off") != "off" and (
            getattr(args, "esdf_backend", None) != "curobo" or not getattr(args, "fine_voxel", None)):   # SL16 HVC
        ap.error("--hand-voxel-carve 는 cuRobo TSDF 의 미세 계층 voxel 을 비웁니다 (--esdf-backend curobo --fine-voxel V). "
                 "그대로 띄우면 효과가 있었다고 믿게 됩니다 — 함께 주십시오")
    if getattr(args, "hand_voxel_carve_mm", None) is not None:   # SL16 HVC
        mm = float(args.hand_voxel_carve_mm)
        if getattr(args, "hand_voxel_carve", "off") != "current":
            ap.error("--hand-voxel-carve-mm 는 --hand-voxel-carve current 의 키움입니다 (trail 의 4 mm · 20 mm 는 고정). "
                     "그대로 띄우면 값이 쓰였다고 믿게 됩니다 — current 와 함께 주십시오")
        if not (math.isfinite(mm) and mm > 0.0):
            ap.error(f"--hand-voxel-carve-mm 는 양수 mm 입니다 (받은 값 {mm})")
    if getattr(args, "held_body_cover", False) and (args.no_safe
                                                    or getattr(args, "no_perception", False)):
        ap.error("--held-body-cover 는 AG3S 의 쥔 물체 질의 구를 고치는 flag 입니다 "
                 "(--no-safe · --no-perception 은 AG3S 를 안 만듭니다). 그대로 띄우면 효과가 "
                 "있었다고 믿게 됩니다 — 빼고 띄우십시오")
    # --- T27 ------------------------------------------------------------------------------
    if args.no_limits and args.no_safe:
        ap.error("--no-limits 는 최적화기의 joint limit 행을 끄는 flag 입니다 (--no-safe 는 "
                 "최적화기를 아예 안 돌립니다). 그대로 띄우면 limit 을 뺐다고 믿게 되는데, 실은 "
                 "정책 청크가 그대로 나가는 서버가 뜹니다")
    if args.no_perception:
        if args.no_safe:
            ap.error("--no-perception 은 π0.5 → TO 를 돌리는 서버입니다 (--no-safe 는 TO 를 안 "
                     "돌립니다). 둘을 같이 주면 어느 서버인지 알 수 없습니다 — 정책만 서빙하려면 "
                     "--no-safe 하나만 주십시오")
        if args.shadow:
            ap.error("--no-perception 과 --shadow 는 같이 쓸 수 없습니다. shadow 는 '전부 "
                     "계산하되 로봇은 정책 원본을 실행' 이고, 지각이 없으면 그것은 --no-safe 와 "
                     "같습니다. E1/E2 는 refined 를 실행해야 합니다 (로컬 --safe-gate off)")
        # **AG3S 를 고치는 flag 는 이 서버에서 아무 일도 하지 않는다.** 받아 놓고 뜨면 그것이
        # 효과가 있었다고 믿게 된다 (이 함수의 머리말).
        inert = [flag for flag, given in (
            ("--exclude-links", bool(args.exclude_links)),
            ("--no-self-collision", bool(args.no_self_collision)),
            ("--target-field-policy", args.target_field_policy != "relax"),
            ("--static-geometry", bool(args.static_geometry) and args.static_geometry != "none"),
            ("--esdf-backend curobo", args.esdf_backend == "curobo"),
            ("--self-filter-*", bool(getattr(args, "self_filter_inflation_link", ()))
             or getattr(args, "self_filter_target_guard", None) is not None),
            ("--max-field-age-sec", args.max_field_age_sec is not None),
        ) if given]
        if inert:
            ap.error(f"--no-perception 서버에는 AG3S 가 없으므로 {', '.join(inert)} 가 아무 일도 "
                     "하지 않습니다. 그대로 띄우면 효과가 있었다고 믿게 됩니다 — 빼고 띄우십시오")
    if args.no_self_collision and args.no_safe:
        ap.error("--no-self-collision 은 제약 모델을 고치는 flag 입니다 (--no-safe 는 그 모델을 "
                 "아예 안 만듭니다). 그대로 띄우면 자기 충돌을 껐다고 믿게 되는데, 실은 어떤 "
                 "충돌 제약도 없는 서버가 뜹니다")
    # **`--capsule-radius-scale-link` 의 형식 오류는 여기서 죽는다.** `sphere_options` 가
    # 파싱하므로 아래 호출이 그것을 겸하는데, 그 예외는 argparse 가 아니라 traceback 으로
    # 나가고 그때는 체크포인트가 이미 올라간 뒤다.
    try:
        options = sphere_options(args)
    except ValueError as exc:
        ap.error(str(exc))
    if args.no_safe and options:
        ap.error("--sphere-* 는 제약 모델의 구를 고치는 flag 입니다 (--no-safe 는 그 모델을 "
                 "아예 안 만듭니다). 그대로 띄우면 팔을 가늘게 모델링했다고 믿은 채 안전 계층이 "
                 "꺼진 서버가 뜹니다")
    if args.no_perception and options:
        ap.error("--sphere-* 는 충돌 제약 모델의 구를 고치는 flag 입니다 (--no-perception 서버에는 "
                 "충돌 행이 없습니다). 그대로 띄우면 효과가 있었다고 믿게 됩니다")
    # T43 R — 같은 규율: 형식 오류는 체크포인트를 올리기 전에, 제약 모델이 없는 서버에서는 거절.
    cover = gripper_cover_options(args)
    if cover and (args.no_safe or args.no_perception):
        ap.error("--gripper-cover 는 제약 모델의 그리퍼 구를 더하는 flag 입니다 (--no-safe · "
                 "--no-perception 서버에는 그 모델의 충돌 행이 없습니다). 그대로 띄우면 효과가 "
                 "있었다고 믿게 됩니다")
    if finger_cover_options(args) and (args.no_safe or args.no_perception):
        ap.error("--finger-cover 는 제약 모델의 손가락 구를 바꾸는 flag 입니다 (--no-safe · "
                 "--no-perception 서버에는 그 모델의 충돌 행이 없습니다). 그대로 띄우면 효과가 "
                 "있었다고 믿게 됩니다")
    # T46f A14 — wrist cover: 같은 규율 (형식 오류도 여기서 죽는다).
    if wrist_cover_options(args) and (args.no_safe or args.no_perception):
        ap.error("--links gripper_wrist 는 제약 모델의 손목 형상을 바꾸는 집합입니다 (--no-safe · "
                 "--no-perception 서버에는 그 모델의 충돌 행이 없습니다). 그대로 띄우면 효과가 "
                 "있었다고 믿게 됩니다")
    # T45 A10 — palm cover: 같은 규율.
    if palm_cover_options(args) and (args.no_safe or args.no_perception):
        ap.error("--palm-cover on 은 제약 모델의 손바닥 구를 바꾸는 flag 입니다 (--no-safe · "
                 "--no-perception 서버에는 그 모델의 충돌 행이 없습니다). 그대로 띄우면 효과가 "
                 "있었다고 믿게 됩니다")
    # SC — palm shell: 같은 규율 + palm cover · gripper cover 와 함께 쓰지 않는다.
    if palm_shell_options(args) and (args.no_safe or args.no_perception):
        ap.error("--palm-shell 은 제약 모델의 손바닥 구를 바꾸는 flag 입니다 (--no-safe · --no-perception 서버에는 그 "
                 "모델의 충돌 행이 없습니다). 그대로 띄우면 효과가 있었다고 믿게 됩니다")
    if palm_shell_options(args) and (palm_cover_options(args) or gripper_cover_options(args)):
        ap.error("--palm-shell 은 --palm-cover · --gripper-cover 와 같이 쓰지 않습니다 (같은 손바닥을 두 번 고친다)")
    # SCM — 껍질 행 여유: --palm-shell 없이 · --obstacle-margin 0 이면 체크포인트를 올리기 전에 거절.
    if getattr(args, "palm_shell_margin", None) is not None:
        try:
            palm_shell_margin_overrides(args)
        except SystemExit as exc:
            ap.error(str(exc))
    # --- T96b — begin: 덮개 행 여유 — --palm-cover on 없이 · --obstacle-margin 0 이면 거절 (D27)
    if getattr(args, "palm_cover_margin", None) is not None:
        try:
            palm_cover_margin_overrides(args)
        except SystemExit as exc:
            ap.error(str(exc))
    # --- T96b — end
    # **self-filter flag 의 형식 오류도 여기서 죽는다** (T19). 모르는 link 이름은 모델이 있어야
    # 가를 수 있으므로 `AG3S` 생성자가 거절한다 — 그것도 체크포인트를 올리기 전이다.
    try:
        filter_options = self_filter_options(args)
    except ValueError as exc:
        ap.error(str(exc))
    if args.no_safe and filter_options:
        ap.error("--self-filter-* 는 AG3S 의 자기 필터를 고치는 flag 입니다 (--no-safe 는 AG3S 를 "
                 "아예 안 만듭니다). 그대로 띄우면 사과를 보존했다고 믿은 채 필터 자체가 없는 "
                 "서버가 뜹니다")
    # T31 — TO 가 없으면 limit 출처·SQP 예산 flag 는 아무 일도 안 한다.
    to_flags = [name for name, given in (
        ("--limits-source", getattr(args, "limits_source", "model_xml") != "model_xml"),
        ("--sqp-*", bool(sqp_overrides(args))),
        ("--qp-backend", getattr(args, "qp_backend", "osqp") != "osqp"),      # AG3S-PRE-CORE-TO E3-a
        ("--smooth-on-deviation", bool(getattr(args, "smooth_on_deviation", False))),   # SL11
        ("--observe-only", bool(getattr(args, "observe_only", False))),                  # SL11
    ) if given]
    if getattr(args, "smooth_on_deviation", False) and int(getattr(args, "to_multi_seed", 0) or 0) > 0:
        ap.error("--smooth-on-deviation 는 --to-multi-seed (seed 고르기 · GPU seed 풀이가 D2(Q) 를 따로 잰다) 와 함께 줄 수 "
                 "없습니다")   # SL11
    if args.no_safe and to_flags:
        ap.error(f"{', '.join(to_flags)} 는 TO 를 고치는 flag 입니다 (--no-safe 는 TO 를 아예 안 "
                 "돌립니다). 그대로 띄우면 효과가 있었다고 믿게 됩니다")
    for flag, value in (("--sqp-min-iterations", getattr(args, "sqp_min_iterations", None)),
                        ("--sqp-max-iterations", getattr(args, "sqp_max_iterations", None))):
        if value is not None and value < 1:
            ap.error(f"{flag} 는 1 이상이어야 합니다 (got {value})")
    if getattr(args, "passthrough_limit_tolerance", None) is not None:   # SL-GTTO15
        if not getattr(args, "passthrough_when_clear", False):
            ap.error("--passthrough-limit-tolerance 는 --passthrough-when-clear 와 함께만")
        if not (float(args.passthrough_limit_tolerance) > 0.0 and math.isfinite(float(args.passthrough_limit_tolerance))):
            ap.error(f"--passthrough-limit-tolerance 는 0 보다 커야 합니다 (got {args.passthrough_limit_tolerance})")
    if getattr(args, "oracle_obstacle_support", None) is not None and not getattr(args, "oracle_obstacle_objects", False):
        ap.error("--oracle-obstacle-support 는 --oracle-obstacle-objects 의 받침 찾기입니다 — 함께 주십시오")
    if getattr(args, "held_point_model_mm", None) is not None:   # SL-GTTO17
        if not getattr(args, "held_body_cover", False):
            ap.error("--held-point-model-mm 는 --held-body-cover 와 함께만 (몸통 덮개의 들어올림 규칙을 그대로 쓴다)")
        if not (5.0 <= float(args.held_point_model_mm) <= 60.0):
            ap.error(f"--held-point-model-mm 는 5 ~ 60 mm (got {args.held_point_model_mm})")
    if getattr(args, "passthrough_obstacle_full_horizon", False) and getattr(args, "passthrough_obstacle_tolerance_mm", None) is None:
        ap.error("--passthrough-obstacle-full-horizon 는 --passthrough-obstacle-tolerance-mm 와 함께만")
    if getattr(args, "passthrough_obstacle_beneath", False) and getattr(args, "passthrough_obstacle_tolerance_mm", None) is None:
        ap.error("--passthrough-obstacle-beneath 는 --passthrough-obstacle-tolerance-mm 의 행 분류입니다 — 함께 주십시오")
    if getattr(args, "obstacle_row_margin_mm", None) is not None:   # SL-SOTA1
        if getattr(args, "passthrough_obstacle_tolerance_mm", None) is None or not getattr(args, "ee_action_qp", False):
            ap.error("--obstacle-row-margin-mm 는 --passthrough-obstacle-tolerance-mm · --ee-action-qp 와 함께만")
        if not (float(args.obstacle_row_margin_mm) >= 0.0 and math.isfinite(float(args.obstacle_row_margin_mm))):
            ap.error(f"--obstacle-row-margin-mm 는 0 이상이어야 합니다 (got {args.obstacle_row_margin_mm})")
    if getattr(args, "obstacle_row_priority", None) is not None:   # SL-SOTA1
        if getattr(args, "obstacle_row_margin_mm", None) is None:
            ap.error("--obstacle-row-priority 는 --obstacle-row-margin-mm 와 함께만")
        if not (float(args.obstacle_row_priority) >= 1.0 and math.isfinite(float(args.obstacle_row_priority))):
            ap.error(f"--obstacle-row-priority 는 1 이상이어야 합니다 (got {args.obstacle_row_priority})")
    if getattr(args, "ee_action_qp_progress", None) is not None:   # SL-SOTA2
        if getattr(args, "passthrough_obstacle_tolerance_mm", None) is None or not getattr(args, "ee_action_qp", False):
            ap.error("--ee-action-qp-progress 는 --passthrough-obstacle-tolerance-mm · --ee-action-qp 와 함께만")
        if not (0.0 < float(args.ee_action_qp_progress) <= 1.0):
            ap.error(f"--ee-action-qp-progress 는 0 초과 1 이하 (got {args.ee_action_qp_progress})")
    if getattr(args, "scene_obstacle_held_reach_mm", None) is not None:   # SL-SOTA5
        if not getattr(args, "scene_obstacle_held_motion", False):
            ap.error("--scene-obstacle-held-reach-mm 는 --scene-obstacle-held-motion 과 함께만")
        if not (0.0 < float(args.scene_obstacle_held_reach_mm) <= 300.0):
            ap.error(f"--scene-obstacle-held-reach-mm 는 0 초과 300 이하 (got {args.scene_obstacle_held_reach_mm})")
    if getattr(args, "ee_action_qp_gate_rows", False):   # SL-SOTA4
        if getattr(args, "passthrough_obstacle_tolerance_mm", None) is None or not getattr(args, "ee_action_qp", False):
            ap.error("--ee-action-qp-gate-rows 는 --passthrough-obstacle-tolerance-mm · --ee-action-qp 와 함께만")
    if getattr(args, "obstacle_hand_beneath", False):   # SL-SOTA7
        if getattr(args, "passthrough_obstacle_tolerance_mm", None) is None:
            ap.error("--obstacle-hand-beneath 는 --passthrough-obstacle-tolerance-mm 와 함께만")
    if getattr(args, "obstacle_held_beneath_band_mm", None) is not None:   # SL-SOTA17
        if not getattr(args, "obstacle_hand_beneath", False):
            ap.error("--obstacle-held-beneath-band-mm 는 --obstacle-hand-beneath 와 함께만")
        if not 0.0 < float(args.obstacle_held_beneath_band_mm) <= 100.0:
            ap.error(f"--obstacle-held-beneath-band-mm 는 0 초과 100 이하 (got {args.obstacle_held_beneath_band_mm})")
    if getattr(args, "ee_action_qp_reference_floor", False):   # SL-AUD1
        if getattr(args, "passthrough_obstacle_tolerance_mm", None) is None or not getattr(args, "ee_action_qp", False):
            ap.error("--ee-action-qp-reference-floor 는 --passthrough-obstacle-tolerance-mm · --ee-action-qp 와 함께만")
        if getattr(args, "ee_action_qp_gate_rows", False):
            ap.error("--ee-action-qp-reference-floor 와 --ee-action-qp-gate-rows 는 같은 행의 floor 를 정한다: 하나만")
    if getattr(args, "ee_action_qp_limit_passthrough", False):   # SL-AUD2
        if not getattr(args, "ee_action_qp", False) or not getattr(args, "passthrough_when_clear", False):
            ap.error("--ee-action-qp-limit-passthrough 는 --ee-action-qp · --passthrough-when-clear 와 함께만")
    if getattr(args, "ee_action_qp_min_reach_mm", None) is not None:   # SL-AUD3
        if not getattr(args, "ee_action_qp_scaled", False):
            ap.error("--ee-action-qp-min-reach-mm 는 --ee-action-qp-scaled 와 함께만")
        if not 0.0 < float(args.ee_action_qp_min_reach_mm) <= 50.0:
            ap.error(f"--ee-action-qp-min-reach-mm 는 0 초과 50 이하 (got {args.ee_action_qp_min_reach_mm})")
    if getattr(args, "ee_action_qp_audit_fixes", False) and not getattr(args, "ee_action_qp", False):   # SL-AUD4
        ap.error("--ee-action-qp-audit-fixes 는 --ee-action-qp 와 함께만")
    if getattr(args, "ee_action_qp_max_delta", None) is not None:   # SL-AUD5
        if not getattr(args, "ee_action_qp", False):
            ap.error("--ee-action-qp-max-delta 는 --ee-action-qp 와 함께만")
        if not 0.0 < float(args.ee_action_qp_max_delta) <= 2.0:
            ap.error(f"--ee-action-qp-max-delta 는 0 초과 2 이하 (got {args.ee_action_qp_max_delta})")
    if getattr(args, "scene_obstacle_history_refilter", False) and not getattr(args, "scene_obstacle_objects", False):   # SL-AUD6
        ap.error("--scene-obstacle-history-refilter 는 --scene-obstacle-objects 와 함께만")
    if getattr(args, "destination_leader_outside_hand", False) and not getattr(args, "destination_held_leader", False):   # SL-AUD7
        ap.error("--destination-leader-outside-hand 는 --destination-held-leader 와 함께만")
    if getattr(args, "ee_action_qp_progress_release_off", False):   # SL-AUD8
        if getattr(args, "ee_action_qp_progress", None) is None or not getattr(args, "grasp_opening_rule", False):
            ap.error("--ee-action-qp-progress-release-off 는 --ee-action-qp-progress · --grasp-opening-rule 과 함께만")
    if getattr(args, "passthrough_arm_strict", False):   # ARMSTRICT
        if not getattr(args, "passthrough_when_clear", False) or getattr(args, "passthrough_obstacle_tolerance_mm", None) is None:
            ap.error("--passthrough-arm-strict 는 --passthrough-when-clear · --passthrough-obstacle-tolerance-mm 와 함께만")
    if getattr(args, "passthrough_arm_strict_no_wrist", False) and not getattr(args, "passthrough_arm_strict", False):   # ARMSTRICT-W
        ap.error("--passthrough-arm-strict-no-wrist 는 --passthrough-arm-strict 와 함께만")
    reject_tab3_flags(ap, args)   # TAB3 (all off: returns at once)
    reject_external_mask_flags(ap, args)   # ABL-M6 (off: returns at once)
    if getattr(args, "obstacle_row_patience", None) is not None:   # SL-SOTA3
        if getattr(args, "obstacle_row_margin_mm", None) is None:
            ap.error("--obstacle-row-patience 는 --obstacle-row-margin-mm 와 함께만")
        if int(args.obstacle_row_patience) < 1:
            ap.error(f"--obstacle-row-patience 는 1 이상 (got {args.obstacle_row_patience})")
    if getattr(args, "obstacle_surface_tol_mm", None) is not None:   # SL-SOTA1
        if getattr(args, "passthrough_obstacle_tolerance_mm", None) is None:
            ap.error("--obstacle-surface-tol-mm 는 --passthrough-obstacle-tolerance-mm 의 행 분류입니다 — 함께 주십시오")
        if not (float(args.obstacle_surface_tol_mm) >= 0.0 and math.isfinite(float(args.obstacle_surface_tol_mm))):
            ap.error(f"--obstacle-surface-tol-mm 는 0 이상이어야 합니다 (got {args.obstacle_surface_tol_mm})")
    if getattr(args, "passthrough_obstacle_tolerance_mm", None) is not None:   # SL-GTTO16
        if not getattr(args, "passthrough_when_clear", False):
            ap.error("--passthrough-obstacle-tolerance-mm 는 --passthrough-when-clear 와 함께만")
        if not (float(args.passthrough_obstacle_tolerance_mm) >= 0.0 and math.isfinite(float(args.passthrough_obstacle_tolerance_mm))):
            ap.error(f"--passthrough-obstacle-tolerance-mm 는 0 이상이어야 합니다 (got {args.passthrough_obstacle_tolerance_mm})")
    if getattr(args, "violation_tolerance_mm", None) is not None:   # SL-GTTO14
        if not getattr(args, "passthrough_when_clear", False):
            ap.error("--violation-tolerance-mm 는 --passthrough-when-clear 와 함께만 (pass-through 와 최종 판정에 같은 허용치)")
        if not (float(args.violation_tolerance_mm) > 0.0 and math.isfinite(float(args.violation_tolerance_mm))):
            ap.error(f"--violation-tolerance-mm 는 0 보다 커야 합니다 (got {args.violation_tolerance_mm})")
    if getattr(args, "passthrough_when_clear", False) and args.no_safe:   # T88
        ap.error("--passthrough-when-clear 는 TO 를 고치는 flag 입니다 (--no-safe 는 TO 를 아예 안 돌립니다). "
                 "그대로 띄우면 효과가 있었다고 믿게 됩니다")
    if int(getattr(args, "to_multi_seed", 0) or 0) < 0:
        ap.error(f"--to-multi-seed N 은 0 (꺼짐) 이상이어야 합니다 (got {args.to_multi_seed})")   # AG3S-PRE-CORE-TO E2
    # --- SL10 §2.2 — begin
    if getattr(args, "to_action_box_margin", None) is not None and not getattr(args, "to_action_box", False):
        ap.error("--to-action-box-margin 은 --to-action-box 의 여유입니다 (--to-action-box 와 함께만). "
                 "그대로 띄우면 효과가 있었다고 믿게 됩니다")
    if getattr(args, "to_action_box", False):
        margin = getattr(args, "to_action_box_margin", None)
        if margin is not None and not 0.0 <= float(margin) < 1.0:
            ap.error(f"--to-action-box-margin 은 0 이상 1 미만이어야 합니다 (got {margin})")
        if args.no_safe:
            ap.error("--to-action-box 는 TO 를 고치는 flag 입니다 (--no-safe 는 TO 를 아예 안 돌립니다)")
        if int(getattr(args, "to_multi_seed", 0) or 0) > 0 or getattr(args, "to_gpu_seeds", "off") != "off":
            ap.error("--to-action-box 는 --to-multi-seed · --to-gpu-seeds 와 함께 쓸 수 없습니다 (seed 풀이는 action "
                     "행 없이 풀리고 그 결과가 고를 수 있다)")
    # --- SL10 §2.2 — end
    if getattr(args, "response_model", "robosuite141") != "robosuite141" and args.no_safe:   # SL11
        ap.error("--response-model 은 TO 결과를 action 으로 되돌리는 변환의 모델입니다 (--no-safe 는 변환을 안 합니다)")
    if getattr(args, "to_gpu_seeds", "off") != "off":   # AG3S-PRE-CORE-TO E3-b
        if args.no_safe or int(getattr(args, "to_multi_seed", 0) or 0) <= 0:
            ap.error("--to-gpu-seeds curobo 는 --to-multi-seed N (> 0) 의 seed 를 GPU 에서 푸는 flag 입니다 (TO 가 있고 "
                     "N > 0 일 때만). 그대로 띄우면 효과가 있었다고 믿게 됩니다")
        from AG3S.trajopt.gpu_seeds import available as _gpu_seeds_available

        ok, why = _gpu_seeds_available()
        if not ok:
            ap.error(f"--to-gpu-seeds curobo: {why}")
    if getattr(args, "to_gpu_seeds_check", "all") != "all" and getattr(args, "to_gpu_seeds", "off") == "off":
        ap.error("--to-gpu-seeds-check first-pass 는 --to-gpu-seeds curobo 의 GPU 결과를 검사하는 순서입니다 "
                 "(--to-gpu-seeds curobo 와 함께만). 그대로 띄우면 효과가 있었다고 믿게 됩니다")
    if getattr(args, "qp_backend", "osqp") == "osqp-cuda" and not args.no_safe:   # AG3S-PRE-CORE-TO E3-a
        from AG3S.trajopt.qp import osqp_cuda_available

        ok, why = osqp_cuda_available()
        if not ok:
            ap.error(f"--qp-backend osqp-cuda: {why}")
    # `--plan-horizon` 은 여기서 한 번 읽어 본다. 잘못된 값이 서버를 띄운 뒤에 죽으면 그때는
    # 체크포인트 두 벌을 이미 GPU 에 올린 뒤다.
    try:
        resolve_plan_horizon(args.plan_horizon)
    except ValueError as exc:
        ap.error(str(exc))


def limits_overrides(args) -> dict:
    """`--limits-source` · `--model-xml` · `--joint-ranges` → `limits` 절 (T31 G1).

    `model_xml` 출처면 **서버가 로드한 바로 그 MJCF** 를 적는다 — `LimitsConfig.model_xml` 이 비면
    작업공간 기본 모델을 읽는데, `--model-xml` 이 다른 파일이면 한계와 시뮬레이터가 갈라진다.
    """
    source = getattr(args, "limits_source", None) or "model_xml"
    out: dict = {"source": source}
    if source == "model_xml":
        model_xml = getattr(args, "model_xml", None)
        if model_xml:
            out["model_xml"] = str(model_xml)
    elif source == "config":
        out["position_ranges"] = load_joint_ranges(getattr(args, "joint_ranges", None))
    return out


def load_joint_ranges(path) -> dict:
    """`--joint-ranges FILE` → ``{joint: [lower, upper]}``. YAML 이 JSON 을 포함하므로 YAML 로 읽는다."""
    if not path:
        raise SystemExit("--limits-source config 에는 --joint-ranges FILE 이 필요합니다 — 표 없는 "
                         "config 출처는 아무도 적지 않은 범위로 돕니다")
    import yaml

    data = yaml.safe_load(pathlib.Path(path).read_text()) or {}
    if not isinstance(data, dict):
        raise SystemExit(f"--joint-ranges {path}: {{joint: [lower, upper]}} 매핑이어야 합니다")
    return {str(k): [float(v) for v in pair] for k, pair in data.items()}


def apply_grasp_contact_flags(safe, args) -> dict:
    """V11AB-pb4 / pb5 SafePolicy switches from the CLI (all off by default = V11AB). Returns the applied values."""
    safe.latch_phase = bool(getattr(args, "latch_phase", False))
    safe.held_hand_exempt = bool(getattr(args, "held_hand_exempt", False))
    zone = getattr(args, "grasp_zone_mm", None)
    safe.grasp_zone_allowance = None if zone is None else float(zone) / 1000.0
    safe.grasp_zone_radius = float(getattr(args, "grasp_zone_radius_mm", 100.0) or 100.0) / 1000.0
    out = {"latch_phase": safe.latch_phase, "held_hand_exempt": safe.held_hand_exempt,
           "grasp_zone_allowance_m": safe.grasp_zone_allowance, "grasp_zone_radius_m": safe.grasp_zone_radius}
    # V11AB-pb6 / pb7 (SL5i) — set and reported only when on (off = the pb5 record, key for key).
    if getattr(args, "closing_hand_exempt", False):
        safe.closing_hand_exempt = True
        out["closing_hand_exempt"] = True
    if getattr(args, "occluded_certify", False):   # SL-GTTO6 F5 (off: no key)
        safe.occluded_certify = True
        out["occluded_certify"] = True
    if getattr(args, "no_target_certify", False):   # SL-PE6 (off: no key)
        safe.no_target_certify = True
        out["no_target_certify"] = True
    if getattr(args, "grasp_zone_release", False):   # SL-GTTO5 F4 (off: no key)
        safe.grasp_zone_release = True
        out["grasp_zone_release"] = True
    if getattr(args, "ee_action_qp_progress_release_off", False):   # SL-AUD8 (off: no key, no attribute)
        safe.progress_release_off = True
        out["progress_release_off"] = True
    if getattr(args, "grasp_zone_keep_palm_obstacles", False):   # SL-SOTA13 (off: no key, no attribute)
        tol_mm = getattr(args, "obstacle_surface_tol_mm", None)
        safe.grasp_zone_keep_palm_obstacles = (20.0 if tol_mm is None else float(tol_mm)) / 1000.0
        # the kept rows do not get the obstacle-row approach margin (--obstacle-row-margin-mm) on top of their own margin
        safe.grasp_zone_keep_palm_row_margin = float(getattr(args, "obstacle_row_margin_mm", None) or 0.0) / 1000.0
        out["grasp_zone_keep_palm_obstacles_m"] = safe.grasp_zone_keep_palm_obstacles
        out["grasp_zone_keep_palm_row_margin_m"] = safe.grasp_zone_keep_palm_row_margin
        if getattr(args, "grasp_zone_keep_palm_steps", None) is not None:   # SL-SOTA14 (off: no key, no attribute)
            safe.grasp_zone_keep_palm_steps = int(args.grasp_zone_keep_palm_steps)
            out["grasp_zone_keep_palm_steps"] = safe.grasp_zone_keep_palm_steps
    if getattr(args, "held_beneath_hand", False):   # SL-GTTO7 F3b (off: no key)
        safe.held_beneath_hand = True
        out["held_beneath_hand"] = True
    if getattr(args, "held_beneath_contact", False):   # SL-GTTO4 F3 (off: no key)
        safe.held_beneath_contact = True
        out["held_beneath_contact"] = True
    latch_opts = {k: True for k, flag in (("reach_sticky", "grasp_reach_sticky"),
                                          ("drop_from_open", "grasp_drop_from_open")) if getattr(args, flag, False)}
    if latch_opts:
        safe.set_latch_options(**latch_opts)
        out.update({f"latch_{k}": True for k in latch_opts})
    if getattr(args, "held_support_contact", False):
        # SL16 HSC -- set and reported only when on (off = the record as before, key for key).
        mm = getattr(args, "held_support_contact_finger_mm", None)
        safe.held_support_contact_m = (10.0 if mm is None else float(mm)) / 1000.0
        out["held_support_contact"] = {"finger_margin_m": safe.held_support_contact_m}
    if safe.latch_phase or safe.held_hand_exempt or safe.grasp_zone_allowance is not None or len(out) > 4:
        logging.warning("SafePolicy grasp contact rules (V11AB-pb4..pb7): %s", out)
    return out


def sqp_overrides(args) -> dict:
    """`--sqp-*` · `--no-limit-projection` 중 **준 것만** (T31 G2). 빈 dict 면 `SqpConfig` 기본값."""
    out: dict = {}
    for flag, key, cast in (("sqp_min_iterations", "min_iterations", int),
                            ("sqp_max_iterations", "max_iterations", int),
                            ("sqp_time_budget_ms", "time_budget_ms", float)):
        value = getattr(args, flag, None)
        if value is not None:
            out[key] = cast(value)
    if getattr(args, "no_limit_projection", False):
        out["limit_projection_fallback"] = False
    if getattr(args, "minimal_intervention_mm", None) is not None:
        # V11AB-pb2 — the minimal intervention gate (`SqpConfig.minimal_intervention`, m).
        out["minimal_intervention"] = float(args.minimal_intervention_mm) / 1000.0
    if int(getattr(args, "to_multi_seed", 0) or 0) > 0:
        out["multi_seed"] = int(args.to_multi_seed)   # AG3S-PRE-CORE-TO E2 (0 = off: no key)
    if getattr(args, "to_gpu_seeds", "off") != "off":
        out["gpu_seeds"] = str(args.to_gpu_seeds)     # AG3S-PRE-CORE-TO E3-b (off: no key)
    if getattr(args, "to_gpu_seeds_check", "all") != "all":
        out["gpu_seeds_check"] = str(args.to_gpu_seeds_check)   # E3-b first-pass (all: no key)
    return out


# --- T88 — begin ---
def passthrough_overrides(args) -> dict:
    """T88 — `--passthrough-when-clear` → `sqp.passthrough_when_clear`. Not given (default) → `{}`: no key."""
    out = {"passthrough_when_clear": True} if getattr(args, "passthrough_when_clear", False) else {}
    if getattr(args, "violation_tolerance_mm", None) is not None:   # SL-GTTO14
        out["passthrough_tolerance"] = float(args.violation_tolerance_mm) / 1000.0
    if getattr(args, "passthrough_limit_tolerance", None) is not None:   # SL-GTTO15
        out["passthrough_limit_tolerance"] = float(args.passthrough_limit_tolerance)
    if getattr(args, "passthrough_obstacle_tolerance_mm", None) is not None:   # SL-GTTO16
        out["passthrough_obstacle_tolerance"] = float(args.passthrough_obstacle_tolerance_mm) / 1000.0
    if getattr(args, "passthrough_obstacle_beneath", False):   # SL-GTTO16 A'
        out["passthrough_obstacle_beneath"] = True
    if getattr(args, "passthrough_obstacle_class_tests", False):   # SL-PE4
        out["passthrough_obstacle_class_tests"] = True
    if getattr(args, "passthrough_obstacle_full_horizon", False):   # SL-GTTO22
        out["passthrough_obstacle_full_horizon"] = True
    if getattr(args, "obstacle_row_margin_mm", None) is not None:   # SL-SOTA1
        out["obstacle_row_margin"] = float(args.obstacle_row_margin_mm) / 1000.0
    if getattr(args, "obstacle_row_priority", None) is not None:
        out["obstacle_row_priority"] = float(args.obstacle_row_priority)
    if getattr(args, "obstacle_surface_tol_mm", None) is not None:
        out["obstacle_object_surface_tolerance"] = float(args.obstacle_surface_tol_mm) / 1000.0
    if getattr(args, "obstacle_row_patience", None) is not None:   # SL-SOTA3
        out["obstacle_row_patience"] = int(args.obstacle_row_patience)
    if getattr(args, "ee_action_qp_gate_rows", False):   # SL-SOTA4
        out["ee_action_gate_rows"] = True
    if getattr(args, "obstacle_hand_beneath", False):   # SL-SOTA7
        out["obstacle_hand_beneath"] = True
    if getattr(args, "obstacle_held_beneath_band_mm", None) is not None:   # SL-SOTA17
        out["obstacle_held_beneath_band"] = float(args.obstacle_held_beneath_band_mm) / 1000.0
    if getattr(args, "ee_action_qp_reference_floor", False):   # SL-AUD1
        out["ee_action_reference_floor"] = True
    if getattr(args, "ee_action_qp_limit_passthrough", False):   # SL-AUD2
        out["ee_action_limit_passthrough"] = True
    if getattr(args, "ee_action_qp_min_reach_mm", None) is not None:   # SL-AUD3
        out["ee_action_min_reach"] = float(args.ee_action_qp_min_reach_mm) / 1000.0
    if getattr(args, "ee_action_qp_audit_fixes", False):   # SL-AUD4
        out["ee_action_audit_fixes"] = True
    if getattr(args, "ee_action_qp_max_delta", None) is not None:   # SL-AUD5
        out["ee_action_max_delta"] = float(args.ee_action_qp_max_delta)
    if getattr(args, "passthrough_arm_strict", False):   # ARMSTRICT
        out["passthrough_arm_strict"] = True
    if getattr(args, "passthrough_arm_strict_no_wrist", False):   # ARMSTRICT-W
        out["passthrough_arm_strict_no_wrist"] = True
    return out
# --- T88 — end ---


def announce_joint_limits(robot_model, layout, limits_config) -> dict:
    """**관절마다 URDF 대 사용값 표를 시작 로그에 찍는다** (T31 G1). 다르면 크게.

    표를 dict 로도 돌려준다 — 기록기 meta 에 실어 "이 실행이 어느 범위로 돌았나" 를 기록에서
    되짚을 수 있게 한다. T31 전 기록에는 이 키가 없고 그 실행들은 URDF 범위였다.
    """
    from AG3S.trajopt.limits import format_position_limit_table, position_limit_table

    log = logging.getLogger(__name__)
    table = position_limit_table(robot_model, layout, limits_config)
    text = format_position_limit_table(table)
    if table["n_differs"] or table["n_ctrl_mismatch"]:
        log.warning(
            "!!! TO JOINT POSITION LIMITS DIFFER FROM THE URDF ON %d OPTIMIZED JOINT(S) "
            "(source: %s) !!!\n%s\n"
            "    URDF 는 형상(구 모델·FK)에만 쓰인다. 속도·가속도 한계는 URDF 그대로다%s",
            table["n_differs"], table["source"], text,
            (f"\n    !!! {table['n_ctrl_mismatch']} joint(s): MJCF jnt_range ≠ actuator ctrlrange "
             "— 교집합을 쓴다 !!!") if table["n_ctrl_mismatch"] else "")
    else:
        log.info("%s", text)
    return table


def joint_limits_meta(limits_config) -> dict:
    """기록 meta 의 `joint_limits` — 출처와 (MJCF 면) 파일. 표 전체는 시작 로그에 있다."""
    from AG3S.trajopt.limits import limits_model_xml

    out = {"source": limits_config.source,
           "position_margin": float(limits_config.position_margin),
           "velocity_acceleration": "urdf"}
    if limits_config.source == "model_xml":
        out["model_xml"] = limits_model_xml(limits_config)
    elif limits_config.source == "config":
        out["position_ranges"] = {k: list(v) for k, v in
                                  dict(limits_config.position_ranges or {}).items()}
    if getattr(limits_config, "rest_start", False):
        # T41 b — 켰을 때만 키가 생긴다 (꺼진 기록의 meta 는 예전 그대로).
        out["rest_start"] = {"tolerance_rad": limits_config.rest_start_tolerance}
    if getattr(limits_config, "servo_model", False):
        # T43 Q — 같은 규약.
        out["servo_model"] = True
    return out


def sqp_meta(sqp_config) -> dict:
    """기록 meta 의 `sqp` — 반복 수 우선 예산과 투영 대비 (T31 G2)."""
    return {"min_iterations": int(sqp_config.min_iterations),
            "max_iterations": int(sqp_config.max_iterations),
            "time_budget_ms": float(sqp_config.time_budget_ms),
            "limit_projection_fallback": bool(sqp_config.limit_projection_fallback)}


def announce_path_check(to_config) -> None:
    """T43 Q — 켰을 때만 한 줄 (WARNING). 꺼져 있으면 아무것도 찍지 않는다."""
    servo = bool(getattr(to_config.limits, "servo_model", False))
    red = to_config.reduction
    sweep = bool(getattr(red, "sweep_check", False))
    if not (servo or sweep):
        return
    logging.warning(
        "TO path check (T43 Q): %s%s — 중간 자세 행 %d 개/제어 행, floor = min(0, q_now 의 여유)",
        "servo model (MJCF kp·kv·damping·armature, exec_feedback 속도 추정) · 각 행 끝 예측 자세"
        if servo else "관절 공간 보간",
        (f" · sweep ≤ {red.sweep_max_m * 1000:.1f} mm (행당 ≤ {red.sweep_max_samples} 조각)"
         if sweep else ""), red.sweep_rows_per_step)


def announce_sqp_budget(sqp_config) -> None:
    """SQP 예산을 한 줄로 — **반복 수 우선**이면 그렇다고, 투영 대비가 꺼져 있으면 크게 (T31 G2)."""
    log = logging.getLogger(__name__)
    log.info("TO SQP budget: at least %d iteration(s) before the %.0f ms wall-clock budget applies, "
             "at most %d (T31: iterations first — the simulation loop waits for the TO)",
             min(sqp_config.min_iterations, sqp_config.max_iterations),
             sqp_config.time_budget_ms, sqp_config.max_iterations)
    if not sqp_config.limit_projection_fallback:
        log.warning("!!! LIMIT PROJECTION FALLBACK IS OFF (--no-limit-projection) !!!\n"
                    "    limit 만 어긴 reference 에 받아들여진 후보가 없으면 거절된 QP 후보"
                    "(best_unaccepted)가 나간다 — T24 규칙")


def obstacle_overrides(args) -> dict:
    """`--obstacle-margin` · `--obstacle-margin-support` · `--target-volume-exempt` ·
    `--held-obstacle-margin` → `collision` 의 키 (T41 a · T43 T · T43 HM). 안 줬으면 `{}`."""
    out: dict = {}
    margin = float(getattr(args, "obstacle_margin", 0.0) or 0.0)
    if not margin >= 0.0:
        raise SystemExit(f"--obstacle-margin 은 0 이상이어야 합니다: {margin}")
    if margin > 0.0:
        out["obstacle_margin"] = margin
    if getattr(args, "obstacle_margin_support", False):
        if margin <= 0.0:
            raise SystemExit("--obstacle-margin-support 는 --obstacle-margin M (> 0) 과 함께 줘야 "
                             "합니다 — 혼자서는 아무 일도 하지 않습니다")
        out["obstacle_margin_support"] = True
    if getattr(args, "target_volume_exempt", False):
        # T43 T step 2 — rows nearest the target's carve-out volume are target rows.
        out["target_volume_exempt"] = True
    if getattr(args, "held_obstacle_margin", False):
        # T43 HM — the held rows are classified and margined like the robot rows.
        if margin <= 0.0:
            raise SystemExit("--held-obstacle-margin 은 --obstacle-margin M (> 0) 과 함께 줘야 "
                             "합니다 — 쥔 물체 행에 그 여유를 주는 스위치입니다")
        out["held_obstacle_margin"] = True
    nbc = getattr(args, "neighbour_contact_mm", None)
    if nbc is not None:
        # IFG-NBC — light contact of the grasping fingers with a neighbour object near the target.
        if not float(nbc) >= 0.0:
            raise SystemExit(f"--neighbour-contact-mm 은 0 이상이어야 합니다: {nbc}")
        out["neighbour_contact_depth"] = float(nbc) / 1000.0
        if float(nbc) == 0.0:
            # T67 ③ — 0 is "on, no overlap allowed" (not "off": off is the flag left out).
            out["neighbour_contact_at_zero"] = True
    npc = getattr(args, "neighbour_palm_contact_mm", None)
    if npc is not None:
        # AG3S-CORE-EVAL-A6 — light contact of the grasping palm with a neighbour object at the grasp moment.
        if not float(npc) > 0.0:
            raise SystemExit(f"--neighbour-palm-contact-mm 은 0 보다 커야 합니다: {npc}")
        out["neighbour_palm_contact_depth"] = float(npc) / 1000.0
    if getattr(args, "grasp_corridor_allow", False):
        # T83 — the grasp corridor contact allowance.
        out["grasp_corridor_allow"] = True
        ahead = getattr(args, "grasp_corridor_ahead_mm", None)
        if ahead is not None:
            if not (math.isfinite(float(ahead)) and float(ahead) >= 0.0):
                raise SystemExit(f"--grasp-corridor-ahead-mm 은 0 이상이어야 합니다: {ahead}")
            out["grasp_corridor_ahead"] = float(ahead) / 1000.0
        k = getattr(args, "grasp_corridor_min_target_points", None)
        if k is not None:
            if int(k) < 1:
                raise SystemExit(f"--grasp-corridor-min-target-points 는 1 이상이어야 합니다: {k}")
            out["grasp_corridor_min_target_points"] = int(k)
    elif (getattr(args, "grasp_corridor_ahead_mm", None) is not None
          or getattr(args, "grasp_corridor_min_target_points", None) is not None):
        raise SystemExit("--grasp-corridor-ahead-mm · --grasp-corridor-min-target-points 는 --grasp-corridor-allow 와 "
                         "함께 줘야 합니다 — 혼자서는 아무 일도 하지 않습니다")
    sso = getattr(args, "support_surface_offset_mm", None)
    if sso is not None:
        # T67 ① — the fine layers' support-surface offset.
        if not (math.isfinite(float(sso)) and float(sso) > 0.0):
            raise SystemExit(f"--support-surface-offset-mm 은 0 보다 커야 합니다: {sso}")
        if margin <= 0.0:
            raise SystemExit("--support-surface-offset-mm 은 --obstacle-margin M (> 0) 과 함께 줘야 합니다 — 지지면 분류 "
                             "(_obstacle_rows) 가 그때만 돈다")
        if getattr(args, "obstacle_margin_support", False):
            raise SystemExit("--support-surface-offset-mm 은 --obstacle-margin-support 와 함께 줄 수 없습니다 — 그때는 "
                             "어느 행도 지지면으로 분류되지 않아 아무 일도 하지 않습니다")
        out["support_surface_offset"] = float(sso) / 1000.0
    return out


# T44 I2 (A2) — begin
def attached_query_overrides(args) -> dict:
    """TAB3 row 7 — `--no-attached-query` → `collision.attached_query = False`. 안 줬으면 `{}`."""
    return {"attached_query": False} if getattr(args, "no_attached_query", False) else {}


def permission_overrides(args) -> dict:
    """`--target-permission-strict` → `collision.target_permission_strict` (T44 I2). 안 줬으면 `{}`."""
    return {"target_permission_strict": True} if getattr(args, "target_permission_strict",
                                                         False) else {}
# T44 I2 (A2) — end


def rest_start_overrides(args) -> dict:
    """`--rest-start` · `--rest-start-tolerance` → `limits` 의 키 (T41 b). 안 줬으면 `{}`."""
    out: dict = {}
    tol = getattr(args, "rest_start_tolerance", None)
    if getattr(args, "rest_start", False):
        out["rest_start"] = True
        if tol is not None:
            tol = float(tol)
            if not (math.isfinite(tol) and tol >= 0.0):
                raise SystemExit(f"--rest-start-tolerance 는 0 이상의 rad 이어야 합니다: {tol}")
            out["rest_start_tolerance"] = tol
    elif tol is not None:
        raise SystemExit("--rest-start-tolerance 는 --rest-start 와 함께 줘야 합니다 — 혼자서는 "
                         "아무 일도 하지 않습니다")
    return out


def path_overrides(args) -> tuple[dict, dict]:
    """`--servo-model` · `--sweep-*` → (`limits` 의 키, `reduction` 의 키) (T43 Q). 안 줬으면 둘 다 `{}`."""
    limits: dict = {}
    reduction: dict = {}
    servo = bool(getattr(args, "servo_model", False))
    sweep = bool(getattr(args, "sweep_check", False))
    if servo:
        limits["servo_model"] = True
    if sweep:
        reduction["sweep_check"] = True
    for flag, key, scale, needs in (("sweep_max_mm", "sweep_max_m", 1e-3, sweep),
                                    ("sweep_max_samples", "sweep_max_samples", None, sweep),
                                    ("sweep_rows_per_step", "sweep_rows_per_step", None,
                                     sweep or servo)):
        value = getattr(args, flag, None)
        if value is None:
            continue
        if not needs:
            raise SystemExit(f"--{flag.replace('_', '-')} 는 "
                             + ("--sweep-check" if flag != "sweep_rows_per_step"
                                else "--servo-model 또는 --sweep-check")
                             + " 와 함께 줘야 합니다 — 혼자서는 아무 일도 하지 않습니다")
        if not (math.isfinite(float(value)) and float(value) > 0):
            raise SystemExit(f"--{flag.replace('_', '-')} 는 0 보다 커야 합니다: {value}")
        reduction[key] = float(value) * scale if scale is not None else int(value)
    return limits, reduction


def qp_overrides(args) -> dict:
    """T43 TA — `--qp-eps` → the `qp` section (`{}` when not given = as before). AG3S-PRE-CORE-TO E3-a —
    `--qp-backend osqp-cuda` → `{"solver": "osqp-cuda"}` (the default `osqp` adds no key)."""
    backend = {"solver": "osqp-cuda"} if getattr(args, "qp_backend", "osqp") == "osqp-cuda" else {}
    eps = getattr(args, "qp_eps", None)
    if eps is None:
        return backend
    if not (math.isfinite(float(eps)) and float(eps) > 0.0):
        raise SystemExit(f"--qp-eps must be a finite value > 0, got {eps}")
    return {"eps_abs": float(eps), "eps_rel": float(eps), **backend}


def tp_collision_overrides(args) -> dict:
    """T43 TP — `--esdf-host-mirror` → the `collision` keys (`{}` when not given)."""
    return {"esdf_host_mirror": True} if getattr(args, "esdf_host_mirror", False) else {}


def tp_overrides(args) -> tuple[dict, dict, dict]:
    """T43 TP — `(horizon, sqp, qp)` keys for the flags actually given (all `{}` = as before)."""
    horizon: dict = {}
    sqp: dict = {}
    qp: dict = {}
    lookahead_on = getattr(args, "lookahead", None) not in (None, "off")
    stride = getattr(args, "lookahead_stride", None)
    if stride is not None:
        if not lookahead_on:
            raise SystemExit("--lookahead-stride 는 --lookahead obstacles 와 함께만 씁니다")
        if int(stride) < 1:
            raise SystemExit(f"--lookahead-stride must be >= 1, got {stride}")
        horizon["lookahead_stride"] = int(stride)
    if getattr(args, "sqp_warm_lookahead", False):
        if not lookahead_on:
            raise SystemExit("--sqp-warm-lookahead 는 --lookahead obstacles 와 함께만 씁니다")
        sqp["warm_start_lookahead"] = True
    if getattr(args, "to_fast_eval", False):
        sqp["fast_eval"] = True
    if getattr(args, "qp_warm_iterate", False):
        qp["warm_start_iterate"] = True
    eps = getattr(args, "qp_eps_after_first", None)
    if eps is not None:
        if not (math.isfinite(float(eps)) and float(eps) > 0.0):
            raise SystemExit(f"--qp-eps-after-first must be a finite value > 0, got {eps}")
        qp["eps_after_first"] = float(eps)
    max_iter = getattr(args, "qp_max_iter", None)
    if max_iter is not None:
        if int(max_iter) < 1:
            raise SystemExit(f"--qp-max-iter must be >= 1, got {max_iter}")
        qp["max_iter"] = int(max_iter)
    if getattr(args, "qp_accept_max_iter", False):
        qp["accept_max_iter"] = True
    return horizon, sqp, qp


def announce_tp(to_config) -> None:
    """T43 TP — say which compute-time options are on (nothing when all are off)."""
    from AG3S.trajopt.config import HorizonConfig, QpConfig

    log = logging.getLogger(__name__)
    on = []
    if to_config.collision.esdf_host_mirror:
        on.append("esdf_host_mirror")
    if to_config.sqp.fast_eval:
        on.append("fast_eval (bit-identical)")
    if to_config.sqp.warm_start_lookahead:
        on.append("warm_start_lookahead")
    if to_config.horizon.lookahead_stride != HorizonConfig.lookahead_stride:
        on.append(f"lookahead_stride={to_config.horizon.lookahead_stride}")
    q = to_config.qp
    if q.warm_start_iterate:
        on.append("qp.warm_start_iterate")
    if q.eps_after_first is not None:
        on.append(f"qp.eps_after_first={q.eps_after_first:g}")
    if q.max_iter != QpConfig.max_iter:
        on.append(f"qp.max_iter={q.max_iter}")
    if q.accept_max_iter:
        on.append("qp.accept_max_iter")
    if on:
        log.warning("TO compute options (T43 TP): %s", ", ".join(on))


def ta_overrides(args) -> tuple[dict, dict, dict]:
    """T43 TA — `(horizon, cost, limits)` keys for the flags actually given (all `{}` = as before)."""
    horizon: dict = {}
    cost: dict = {}
    limits: dict = {}
    if getattr(args, "lookahead", None) is not None:
        horizon["lookahead"] = str(args.lookahead)
    gate = getattr(args, "lookahead_gate_mm", None)
    if gate is not None:
        if getattr(args, "lookahead", None) in (None, "off"):
            raise SystemExit("--lookahead-gate-mm 는 --lookahead obstacles 와 함께만 씁니다")
        if str(gate).strip().lower() == "always":
            horizon["lookahead_gate"] = None
        else:
            try:
                horizon["lookahead_gate"] = float(gate) / 1000.0
            except ValueError:
                raise SystemExit(f"--lookahead-gate-mm: a number (mm) or 'always', got {gate!r}")
    # (B) `--w-deflection-rate` is one of `COST_WEIGHTS` and reaches the config via `cost_overrides`.
    mode = getattr(args, "servo_accel", None)
    tol = getattr(args, "servo_accel_tolerance_deg", None)
    weight = getattr(args, "servo_accel_weight", None)
    if (tol is not None or weight is not None) and mode in (None, "off"):
        raise SystemExit("--servo-accel-tolerance-deg / --servo-accel-weight 는 "
                         "--servo-accel strict|relaxed 와 함께만 씁니다")
    if mode is not None:
        limits["servo_accel"] = str(mode)
    if tol is not None:
        limits["servo_accel_tolerance"] = math.radians(float(tol))
    if weight is not None:
        limits["servo_accel_weight"] = float(weight)
    return horizon, cost, limits


def announce_ta(to_config) -> None:
    """T43 TA — say which of A / B / C is on (nothing when all are off)."""
    log = logging.getLogger(__name__)
    h, c, lim = to_config.horizon, to_config.cost, to_config.limits
    if h.lookahead != "off":
        log.warning("TO lookahead (T43 TA A): %s — plan %d steps, certify the first %d; the tail "
                    "sees obstacle rows only and is never certified; gate %s", h.lookahead,
                    h.planned, h.execution_length,
                    "none (always)" if h.lookahead_gate is None
                    else f"{h.lookahead_gate * 1000:.0f} mm (tail used only when the reference "
                         "comes that close to an obstacle in it)")
    if getattr(c, "smooth_on_deviation", False):
        log.warning("TO smoothness on the deviation (SL11): w_smooth=%g on D2(Q - Q_ref), not D2(Q)", c.w_smooth)
    if float(c.w_deflection_rate) > 0.0:
        log.warning("TO deflection rate (T43 TA B): w_deflection_rate=%g (‖ΔD‖², incl. the "
                    "executed boundary)", c.w_deflection_rate)
    if float(getattr(c, "w_grasp_tcp", 0.0)) > 0.0 or float(getattr(c, "w_grasp_goal", 0.0)) > 0.0:
        log.warning("TO grasp anchor (%s): w_grasp_tcp=%g w_grasp_goal=%g radius=%.0f mm — pre-grasp palm kept %sat the "
                    "frozen grasp goal", "IFG-TOA" if float(c.w_grasp_tcp) > 0.0 else "E1-C, no path term",
                    c.w_grasp_tcp, c.w_grasp_goal, c.grasp_anchor_radius * 1000.0,
                    "on the policy path and " if float(c.w_grasp_tcp) > 0.0 else "")
    if int(getattr(to_config.sqp, "multi_seed", 0) or 0) > 0:
        log.warning("TO multi-seed (AG3S-PRE-CORE-TO E2): %d seeds (policy · stay · palm detours 5/10 cm · joint noise "
                    "0.02/0.05 rad) re-solved only on chunks whose standard solve leaves a violation > %.2f mm; "
                    "recorded in to.metrics.multi_seed", to_config.sqp.multi_seed,
                    to_config.safety.violation_tolerance * 1000.0)
    # --- T88 — begin ---
    if getattr(to_config.sqp, "passthrough_when_clear", False):
        log.warning("TO passthrough when clear (T88): ON")
    # --- T88 — end ---
    if getattr(to_config.sqp, "gpu_seeds", "off") != "off":
        log.warning("TO GPU seeds (AG3S-PRE-CORE-TO E3-b): the %d seeds are optimized in one batched cuRobo L-BFGS "
                    "(joint tracking, smoothness, limits, collision on our field as a cuRobo world, grasp goal when an "
                    "anchor has goal rows) and each result is re-checked by our full check; recorded in "
                    "to.metrics.multi_seed.backend / gpu", to_config.sqp.multi_seed)
    if getattr(to_config.sqp, "gpu_seeds_check", "all") != "all":
        log.warning("TO GPU seeds check (AG3S-PRE-CORE-TO E3-b): %s — the GPU results are checked in the choosing "
                    "order (goal error, reference deviation) and the first that resolves is taken; the rest stay "
                    "unchecked (to.metrics.multi_seed.gpu.first_pass)", to_config.sqp.gpu_seeds_check)
    if float(getattr(c, "grasp_goal_box", 0.0)) > 0.0:
        log.warning("TO grasp-goal box (E1-B): ±%.1f mm per axis on %d goal rows from the policy's close row, slack "
                    "w_slack/10 (collision first), radius=%.0f mm — no palm cost", c.grasp_goal_box * 1000.0,
                    c.grasp_goal_rows, c.grasp_anchor_radius * 1000.0)
    if float(getattr(c, "wrist_track_scale", 1.0)) < 1.0:
        log.warning("TO wrist-weighted tracking (IFG-TOW): scale %g on arm joints %s within %.0f mm of the target, "
                    "pre-grasp only", c.wrist_track_scale, list(c.wrist_track_joints), c.wrist_track_radius * 1000.0)
    if getattr(to_config.safety, "recovery_retreat", False):
        s_ = to_config.safety
        log.warning("TO recovery retreat (IFG-REC): hold streak %d, empty-grasp streak %d, clear %.0f mm, %.3f rad/row, max %d",
                    s_.recovery_hold_streak, s_.recovery_empty_streak, s_.recovery_clear_m * 1000.0,
                    s_.recovery_step_rad, s_.recovery_max)
    if getattr(c, "deflection_rate_after_grasp", False):
        log.warning("TO deflection rate after grasp (IFG-TOB): the T43 TA B term is dropped on chunks "
                    "before the grasp (latch searching / latched / closing)")
    if getattr(c, "grasp_goal_window", "close") != "close":
        log.warning("TO grasp-goal window (AG3S-PRE-CORE-TO-GGW): %s — on anchored chunks the goal also takes the last "
                    "%d rows of the solved horizon when the close row is absent or beyond it, and the first %d rows when "
                    "the chunk starts closed (close row 0); recorded in grasp.anchor / to.metrics.grasp_anchor",
                    c.grasp_goal_window, c.grasp_goal_rows, c.grasp_goal_rows)
    if getattr(c, "continuity_after_grasp", False):
        log.warning("TO continuity after grasp (AG3S-PRE-CORE-TO-GGW): the continuity term (w_continuity=%g) is dropped "
                    "on chunks before the grasp (latch searching / latched / closing), kept from held on; "
                    "to.metrics.continuity_off_by = \"before_grasp: …\"", c.w_continuity)
    from AG3S.trajopt.config import QpConfig

    if to_config.qp.solver == "osqp-cuda":
        from AG3S.trajopt.qp import osqp_cuda_dir

        log.warning("TO QP backend (AG3S-PRE-CORE-TO E3-a): OSQP CUDA algebra (float32, PCG) from %s, CPU-build ADMM "
                    "defaults; a failed CUDA solve is re-solved by CPU OSQP, counted in to.metrics.qp_backend",
                    osqp_cuda_dir())
    if (to_config.qp.eps_abs, to_config.qp.eps_rel) != (QpConfig.eps_abs, QpConfig.eps_rel):
        log.warning("TO QP accuracy (T43 TA): OSQP eps_abs=%g eps_rel=%g", to_config.qp.eps_abs,
                    to_config.qp.eps_rel)
    if lim.servo_accel != "off":
        log.warning("TO servo accel (T43 TA C): %s, ε=%.3f° (a_C = ε·Δt²/κ per joint, "
                    "slack ×%g of w_slack; recorded in to.metrics.servo_accel)", lim.servo_accel,
                    math.degrees(lim.servo_accel_tolerance), lim.servo_accel_weight)


def trajopt_config_from_args(args):
    """CLI → `TrajOptConfig`. `SafePolicy` 경로와 `--no-perception` 경로가 **같은 함수**를 쓴다.

    **준 것만 넣는다.** 빈 dict 면 키가 없고, 그러면 `CostConfig` · `LimitsConfig` 기본값이 그대로다
    — 호출이 예전과 글자 그대로 같다는 뜻이다 (`sphere_options` 와 같은 규약).
    """
    from AG3S.trajopt.config import NO_LIMITS, TrajOptConfig

    weights = cost_overrides(args)
    ta_horizon, ta_cost, ta_limits = ta_overrides(args)
    weights = {**weights, **ta_cost}
    no_collision = bool(getattr(args, "no_collision", False)) or bool(
        getattr(args, "no_perception", False))
    limits = limits_overrides(args)
    tp_horizon, tp_sqp, tp_qp = tp_overrides(args)
    sqp = {**sqp_overrides(args), **tp_sqp, **passthrough_overrides(args)}   # T88: passthrough_overrides is {} unless given
    qp = {**qp_overrides(args), **tp_qp}
    path_limits, path_reduction = path_overrides(args)
    return TrajOptConfig.from_dict({
        "collision": {"backend": "esdf", "esdf_margin": args.esdf_margin,
                      "use_support_planes": False,
                      # T41 a — 준 것만 넣는다 (기본 off 면 키가 없다).
                      **obstacle_overrides(args),
                      # AG3S-PRE-CORE-TO SCM — 준 것만.
                      **palm_shell_margin_overrides(args),
                      **palm_cover_margin_overrides(args),     # T96b (D27) — 준 것만.
                      # T43 TP — 준 것만.
                      **tp_collision_overrides(args),
                      # T44 I2 (A2) — 준 것만.
                      **permission_overrides(args),
                      # T44b A4 (I2b CLI) — 준 것만.
                      **held_permission_overrides(args),
                      # TAB3 row 7 — 준 것만.
                      **attached_query_overrides(args),
                      # **기본값을 여기 다시 적지 않는다.** 켠 경우에는 키가 아예 없다.
                      **({"enabled": False} if no_collision else {})},
        **({"cost": weights} if weights else {}),
        # T27 — `--no-limits`. 무엇이 빠지고 무엇이 남는지는 `config.NO_LIMITS` 한 곳에.
        # T31 — position 범위의 출처 (`limits_overrides`): 기본은 `--model-xml` 의 MJCF.
        "limits": {**limits,
                   **(dict(NO_LIMITS) if getattr(args, "no_limits", False) else {}),
                   # T41 b — 준 것만 (기본 off 면 키가 없다).
                   **rest_start_overrides(args),
                   # T43 Q — 준 것만.
                   **path_limits,
                   # T43 TA (C) — 준 것만.
                   **ta_limits},
        **({"reduction": path_reduction} if path_reduction else {}),
        **({"sqp": sqp} if sqp else {}),
        # T43 TA — `--qp-eps`; T43 TP — `--qp-*`. Only when given.
        **({"qp": qp} if qp else {}),
        # 기하 인증 요구는 여기 **한 곳**에서만 켜고 끈다 (`--no-perception` 은 `ToOnlyPolicy` 가
        # 끈다 — 인증할 기하가 애초에 없다).
        "safety": {"require_certified_geometry": not args.allow_uncertified,
                   # IFG-REC — only when given.
                   **({"recovery_retreat": True} if getattr(args, "recovery_retreat", False) else {}),
                   # SL-GTTO14 — only when given.
                   **({"violation_tolerance": float(args.violation_tolerance_mm) / 1000.0}
                      if getattr(args, "violation_tolerance_mm", None) is not None else {})},
        # 다듬는 창. `execution` 이면 `horizon.execution_length` 를 따라가므로 실행 길이가
        # 두 번 적히지 않는다 (`config.PLAN_EXECUTION_WINDOW` 머리말).
        "horizon": {"plan_horizon": resolve_plan_horizon(args.plan_horizon), **ta_horizon,
                    **tp_horizon},
    })


def build_to_only_robot_model(model_xml: str, *, links: str):
    """`--no-perception` 의 TO 가 쓸 로봇 모델 — FK 와 joint limit 의 근거. AG3S 를 만들지 않는다.

    `SafePolicy` 경로와 **같은 builder** (`build_constraint_robot_model`) 와 같은 `--links` 필터다.
    충돌 행이 없으므로 구 범위는 FK 비용만 바꾼다 (gripper 가 가장 싸다).
    """
    import mujoco

    from AG3S.ag3s.experiments.reports.grounding_report import build_constraint_robot_model
    from AG3S.ag3s.experiments.sources.mujoco_source import TransportScene

    mj_model = mujoco.MjModel.from_xml_path(str(pathlib.Path(model_xml).resolve()))
    scene = TransportScene.attach(mj_model, mujoco.MjData(mj_model))
    return build_constraint_robot_model(scene, link_filter=constraint_link_filter(links))


def build_to_only_policy(policy, args):
    """`--no-perception` 서버의 정책. attention 사본·AG3S·거리장 기록기를 **만들지 않는다**."""
    from AG3S.trajopt.to_only_policy import ToOnlyPolicy, ToOnlyRecorder

    to_config = trajopt_config_from_args(args)
    horizon = to_config.horizon
    announce_no_perception()
    announce_limits_switch(to_config.limits)
    weights = cost_overrides(args)
    announce_cost_weights(weights)
    logging.info(
        "TO objective: w_track=%g w_smooth=%g w_continuity=%g w_slack=%g%s",
        to_config.cost.w_track, to_config.cost.w_smooth,
        to_config.cost.w_continuity, to_config.cost.w_slack,
        "" if weights else " (전부 기본값)")
    logging.info("TO plan window: %d of %d chunk steps (execution_length=%d)",
                 horizon.planned, horizon.horizon, horizon.execution_length)
    recorder = None
    if args.record_constraints:
        recorder = ToOnlyRecorder(args.record_constraints, meta={
            "config": args.config, "checkpoint": args.checkpoint,
            "model_xml": args.model_xml, "links": args.links,
            "perception": False, "plan_horizon": args.plan_horizon,
            **({"limits": "off"} if args.no_limits else {}),
            # T31 — position 범위의 출처. **항상 남긴다**: 기본값이 바뀌었으므로(URDF → MJCF)
            # 이 키가 없는 기록은 T31 전 = URDF 범위다.
            "joint_limits": joint_limits_meta(to_config.limits),
            "sqp": sqp_meta(to_config.sqp),
            **({"cost": weights} if weights else {}),
            "trajopt_config": to_config.to_dict()})
        logging.info("recording TO-only diagnostics to %s (reference · refined · 관절별 편차 · "
                     "limit overshoot · SQP metrics)", recorder.run_dir)
    served = ToOnlyPolicy(policy, robot_model=build_to_only_robot_model(
        args.model_xml, links=args.links), to_config=to_config, recorder=recorder)
    # T31 G1 — 관절별 URDF 대 사용값. 다르면 크게.
    announce_joint_limits(served.robot_model, served.layout, to_config.limits)
    announce_sqp_budget(to_config.sqp)
    announce_reference_payload()
    announce_execution_mode(False)
    return served


def exit_cleanly_on_sigterm() -> None:
    """SIGTERM 을 `SystemExit` 으로 바꾼다 (T38 B5) — 그래야 `atexit` 이 돈다.

    기록기가 background 로 쓰므로(`ConstraintRecordWriter(background=True)`), 종료 순간 큐에
    남은 청크는 `atexit` flush 가 써야 디스크에 남는다. 기본 SIGTERM 은 `atexit` 없이 프로세스를
    끝내고, 실험 스크립트는 서버를 `kill $PID` (SIGTERM) 로 멈춘다 (`outputs/verify/T34/p/
    run_chain_e3.sh`). 누가 이미 handler 를 달았으면 건드리지 않는다.
    """
    import signal

    if signal.getsignal(signal.SIGTERM) is signal.SIG_DFL:
        signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))


def main() -> None:
    ap = build_parser()
    args = ap.parse_args()
    reject_bad_flag_combinations(ap, args)
    reject_panda_only_flags(ap, args)   # SL10 §2.2
    reject_rby1_real_flags(ap, args)    # RBY1-REAL (default off: no-op)

    logging.basicConfig(level=logging.INFO, force=True)
    if args.blas_threads < 0:
        ap.error(f"--blas-threads must be >= 0, got {args.blas_threads}")
    if args.blas_threads:   # AG3S-PRE-CORE-TO D1 (0 = library default)
        from AG3S.trajopt.blas_threads import limit_blas_threads
        logging.warning("AG3S blas_threads: %s", limit_blas_threads(args.blas_threads))
    else:
        logging.warning("AG3S blas_threads: library default (--blas-threads 0)")
    apply_attention_surface_device(args)   # T78 갈래 B (no-op unless --attention-surface-device is given)
    try:
        prepare_run_outputs(args, {"record_constraints": "constraints"})
        configure_run_logging("serve_safe")
    except (ValueError, OSError) as exc:
        ap.error(str(exc))
    # SUBTASK-g — 기본 on 인 gate 를 bool 로 확정한다. 이 아래는 전부 bool 만 본다.
    gate_note = resolve_subtask_gate(args)
    if gate_note:
        logging.info(gate_note)
    # openpi 는 서브모듈이라 sys.path 에 올려야 한다 (`serve_policy.py` 와 같은 규칙).
    repo = pathlib.Path(__file__).resolve().parents[2]
    for path in (repo, repo / "third_party" / "openpi" / "src"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    if args.robot != "rby1":
        # SL5a — the Panda server (same SafePolicy, Panda profile / chunk adapter injected). rby1 never
        # reaches this line; everything below is the RB-Y1 server unchanged.
        from AG3S.adapters.panda import server as _panda_server

        return _panda_server.main(args, ap)

    from openpi.policies import policy_config as _policy_config
    from openpi.serving import websocket_policy_server
    from openpi.training import config as _config

    policy = _policy_config.create_trained_policy(
        _config.get_config(args.config), args.checkpoint, default_prompt=args.default_prompt)

    recorder = None  # SafePolicy 의 `ConstraintRecordWriter` (아래 else 분기에서만 생긴다)
    if args.no_safe:
        from AG3S.trajopt.policy_seed import SeededPolicy

        logging.info("safety layer OFF — serving the bare policy")
        # T39 — 요청의 맨 키 `policy_seed` 를 벗겨 소비하는 감싸개. 키가 없으면 obs 를 그대로 넘긴다.
        served = SeededPolicy(policy)
    elif args.no_perception:
        # T27 — π0.5 → TO 만. attention 두 번째 사본을 **올리지 않는다** (필요 없다).
        served = build_to_only_policy(policy, args)
    else:
        from AG3S.trajopt.safe_policy import SafePolicy

        served_policy = policy
        if not args.no_attention:
            from AG3S.trajopt.attention_policy import AttentionPolicy, load_attention_model

            logging.info("loading a second copy of the checkpoint for attention extraction")
            attn_model = load_attention_model(args.config, args.checkpoint)
            # SUBTASK-c — 같은 prefix pass 에서 subtask label 을 싣는다 (`clustering.subtask_probe_path`).
            # T57-A — 켰을 때만 인자를 준다 (안 주면 T57 전 AttentionPolicy 그대로).
            t57a: dict = {}
            if args.attention_source or task_gate_mode(args) != "off":
                from AG3S.trajopt.attention_source import (
                    NounTokens, load_noun_probe, log_source, parse_attention_source)

                source = (parse_attention_source(args.attention_source) if args.attention_source
                          else None)
                task_probe = (load_noun_probe(task_probe_path(args)) if task_gate_mode(args) != "off"
                              else None)
                t57a = {"attention_source": source, "task_probe": task_probe,
                        "default_prompt": args.default_prompt}
                if task_probe is not None or (source is not None and source.is_noun):
                    # RBY1-REAL — `--noun-rule libero` only; the default call is the T57-A one unchanged.
                    t57a["noun_tokens"] = (NounTokens.from_config(args.config)
                                           if getattr(args, "noun_rule", "fruit") == "fruit"
                                           else NounTokens.from_config(args.config, rule=args.noun_rule))
                    if getattr(args, "noun_rule", "fruit") != "fruit":
                        logging.warning("RBY1-REAL noun rule: %s (target noun = head word of 'pick up the <target> "
                                        "... and place it <prep> the <dest>', else the fruit rule)", args.noun_rule)
                log_source(source, task_probe)
                if getattr(args, "confidence_gate", "off") == "on":
                    # IFG-S2SERVE — the prefix layer-8 image residual rides on the result (never on the wire).
                    t57a["prefix_feature"] = True
            if hsr_gt_stage_on(args):
                # T85 — the stage is the client's MuJoCo truth: no HSR6 / HSR5 probe is loaded (classifier off).
                logging.warning("HSR-GT-STAGE (T85, analysis only): the 5 stages come from the client's MuJoCo ground truth "
                                "(pi05_infer --safe-gt-stage) · no HSR6 / HSR5 probe loaded · uses %s",
                                hsr6_flags_from_args(args).names())
            elif hsr6_flags_from_args(args) is not None:
                # AG3S-CORE-EVAL-HSR6 — the 6-phase probe on the same feature (off: no kwarg, AttentionPolicy as before).
                from AG3S.trajopt.hsr6 import load_hsr6_probe

                t57a["hsr6_probe"] = load_hsr6_probe(getattr(args, "hsr6_probe", None))
                logging.warning("HSR6: probe %s (%s) · uses %s · raw argmax per request", t57a["hsr6_probe"].name,
                                getattr(args, "hsr6_probe", None) or "shipped asset",
                                hsr6_flags_from_args(args).names())
            if hsr5_config_from_args(args) is not None and not hsr_gt_stage_on(args):   # T85: gt = no probe
                # T82 — the 5-stage probe on the hidden h_4 of the same noun prefix pass (off: no kwarg).
                announce_hsr5(args, t57a)
            served_policy = AttentionPolicy(policy, attn_model,
                                            subtask_probe=args.subtask_probe or "default", **t57a)
            probe = served_policy.subtask_probe
            logging.info("subtask label: %s · gate %s",
                         "OFF (probe 를 못 읽었다 — label 없음)" if probe is None
                         else f"probe {probe.name} ({args.subtask_probe or 'shipped asset'})",
                         "ON (place/home → 새 조작 대상 없음 · PLACED 뒤 home → 해제)"
                         if args.subtask_gate else "off (기록만)")

        if args.record_constraints:
            from AG3S.ag3s.experiments.sources.constraint_record import ConstraintRecordWriter

            meta_to_config = trajopt_config_from_args(args)

            # T38 B5 — npz 쓰기(≈ 245 ms/청크, 대부분 zipfile 압축)를 응답 경로 밖 스레드로.
            # 기록 내용 · 순서는 같다; 종료 시 flush (`exit_cleanly_on_sigterm` 참고).
            recorder = ConstraintRecordWriter(
                args.record_constraints, esdf_mode=args.record_constraints_esdf,
                background=True,
                meta={"config": args.config, "checkpoint": args.checkpoint,
                      "model_xml": args.model_xml, "links": args.links,
                      # shadow·exclude 일 때만 더한다 — 기본 기록을 T0 때와 같은 키 집합으로
                      # 둔다. 준 경우에는 반드시 남긴다: 어느 link 를 뺀 실행인지 모르는 기록은
                      # 다른 실행과 비교할 수 없다.
                      **({"shadow": True} if args.shadow else {}),
                      **({"exclude_links": list(args.exclude_links)}
                         if args.exclude_links else {}),
                      # **끈 경우에만 남긴다.** 켠 실행의 기록을 T0 때와 같은 키 집합으로
                      # 두면서, 끈 실행은 반드시 기록으로 구별된다 — 자기 충돌이 꺼진 기록을
                      # 켜진 것과 나란히 읽는 것이 이 flag 의 가장 나쁜 실패다.
                      **({"self_collision": False} if args.no_self_collision else {}),
                      # **기본이 아닐 때만 남긴다.** 같은 이유다 — target 이 필드에서 빠진
                      # 기록을 빠지지 않은 것과 나란히 읽는 것이 이 flag 의 가장 나쁜 실패다.
                      **({"target_field_policy": args.target_field_policy}
                         if args.target_field_policy != "relax" else {}),
                      # **끈 경우에만 남긴다.** 충돌이 꺼진 기록을 켜진 것과 나란히 읽는 것이
                      # 이 flag 의 가장 나쁜 실패다 (`self_collision` 과 같은 규약).
                      **({"collision": "off"} if args.no_collision else {}),
                      # T27 — 같은 규약. limit 이 꺼진 기록을 켜진 것과 나란히 읽으면 안 된다.
                      **({"limits": "off"} if args.no_limits else {}),
                      # T31 — position 범위의 출처와 SQP 예산. **항상 남긴다**: 기본값이 바뀌었으므로
                      # (URDF → MJCF, 1 → 2 반복) 이 키가 없는 기록은 T31 전이다.
                      "joint_limits": joint_limits_meta(meta_to_config.limits),
                      "sqp": sqp_meta(meta_to_config.sqp),
                      # **다듬는 창은 항상 남긴다.** T6f 에서 기본값이 32 → 실행 창으로
                      # 바뀌었으므로, 안 남기면 T6d 기록과 이 기록이 meta 로 구별되지 않는다 —
                      # 그리고 둘은 서로 다른 것을 재고 있다.
                      "plan_horizon": args.plan_horizon,
                      **({"sphere_options": sphere_options(args)}
                         if sphere_options(args) else {}),
                      # T43 R — 켰을 때만 키가 생긴다.
                      **({"gripper_cover": gripper_cover_options(args)}
                         if gripper_cover_options(args) else {}),
                      # T43 FC — 켰을 때만 키가 생긴다.
                      **({"finger_cover": finger_cover_options(args)}
                         if finger_cover_options(args) else {}),
                      # T45 A10 — 켰을 때만 키가 생긴다.
                      **({"palm_cover": palm_cover_options(args)}
                         if palm_cover_options(args) else {}),
                      # SC — 켰을 때만 키가 생긴다.
                      **({"palm_shell": palm_shell_options(args)}
                         if palm_shell_options(args) else {}),
                      # T46f A14 — 켰을 때만 (`--links gripper_wrist`) 키가 생긴다.
                      **({"wrist_cover": wrist_cover_options(args)}
                         if wrist_cover_options(args) else {}),
                      **({"self_filter": self_filter_options(args)}
                         if self_filter_options(args) else {}),
                      # SUBTASK-c — **항상 남긴다**: 이 키가 없는 기록은 SUBTASK-c 전이다.
                      "subtask": {"gate": bool(args.subtask_gate),
                                  "probe": args.subtask_probe or "shipped:kv_L4_v1",
                                  **subtask_from_latch_record_meta(args),   # T92 — only when on
                                  **subtask_from_phase_machine_record_meta(args),   # T91c — only when on
                                  # T46c A12 (W1) — 켰을 때만 키가 생긴다.
                                  **({"placed_no_seed_certify": True}
                                     if getattr(args, "placed_no_seed_certify", False) else {})},
                      # --- T93 — begin: 켰을 때만 키가 생긴다.
                      **fm_guide_record_meta(args),
                      # --- T93 — end
                      # T57-A — 켰을 때만 키가 생긴다.
                      **t57a_record_meta(args),
                      # IFG-CL1 — 켰을 때만 키가 생긴다.
                      **ifg_cl1_record_meta(args),
                      # IFG-S2SERVE — 켰을 때만 키가 생긴다.
                      **ifg_s2serve_record_meta(args),
                      # AG3S-CORE-EVAL-HSR6 — 켰을 때만 키가 생긴다.
                      **hsr6_record_meta(args),
                      # T82 — 켰을 때만 키가 생긴다.
                      **hsr5_record_meta(args),
                      **rby1_real_record_meta(args)})   # RBY1-REAL (only when on)
            # **시작할 때 거절한다.** 기록기가 이 backend 의 거리장을 실을 수 없으면 청크마다
            # 예외가 나고, 예전에는 그것이 `print` 한 줄이라 75 chunk 를 돌리고도 빈 디렉토리가
            # 남았다 (2026-09-28). 여기서 죽으면 체크포인트를 올리기 전이다.
            from AG3S.ag3s.experiments.sources.constraint_record import (
                SUPPORTED_ESDF_BACKENDS)

            if args.esdf_backend not in SUPPORTED_ESDF_BACKENDS:
                ap_error = f"--record-constraints 는 esdf backend {args.esdf_backend!r} 의 " \
                           f"거리장을 실을 수 없습니다 (지원: {list(SUPPORTED_ESDF_BACKENDS)}). " \
                           f"그대로 띄우면 청크마다 기록이 실패하고 끝나고 **빈 디렉토리**가 " \
                           f"남습니다 — 그러면 실행을 한 번 더 돌려야 합니다"
                raise SystemExit(ap_error)
            logging.info("recording AG3S constraint diagnostics to %s (esdf=%s, backend=%s)",
                         recorder.run_dir, args.record_constraints_esdf, args.esdf_backend)
            if args.record_constraints_esdf == "occupancy" and args.esdf_backend == "curobo":
                # 거절하지 않는다 — 격자 메타와 나머지 진단은 그대로 남는다. 다만 **점유 배열이
                # 안 남는다는 사실**을 시작할 때 말한다. 끝나고 `esdf_occupancy` 를 찾다가 없는
                # 것을 "점유가 비어 있었다" 로 읽는 것이 이 모드의 조용한 실패다.
                logging.warning(
                    "!!! --record-constraints-esdf occupancy 는 cuRobo backend 에서 점유 배열을 "
                    "남기지 않습니다 !!!\n"
                    "    block-sparse TSDF 에는 legacy 의 3 상태(FREE/OCCUPIED/UNKNOWN)에 "
                    "대응하는 배열이 없습니다. 격자 메타·계층 정보는 남고, **거리장 자체를 "
                    "보려면 `full` 을 쓰십시오** (계층마다 float16 격자를 싣습니다: 주 계층 · "
                    "coarse · target 없는 계층).")

        weights = cost_overrides(args)
        to_config = trajopt_config_from_args(args)
        horizon = to_config.horizon
        logging.info(
            "TO plan window: %d of %d chunk steps (execution_length=%d) — %s",
            horizon.planned, horizon.horizon, horizon.execution_length,
            "실행되는 창만 다듬는다: 회피를 미룰 뒷부분이 없다"
            if horizon.plans_execution_window_only else
            f"실행 창 뒤로 {horizon.planned - horizon.execution_length} 스텝을 더 계획한다 — "
            "예지력이 생기지만 **회피를 미룰 자리도 생긴다** (T6d)")
        logging.info("TO esdf_margin: %.1f mm (구 반지름과 합쳐야 중심 기준 요구 자유공간이다)",
                     to_config.collision.esdf_margin * 1000)
        if to_config.collision.obstacle_margin > 0.0:
            logging.warning(
                "TO obstacle_margin: %.1f mm — target 이 아닌 장애물 행만 max(esdf_margin, 이 값). "
                "지지면 %s · target · 쥔 물체 행은 제외 (T41 a)",
                to_config.collision.obstacle_margin * 1000,
                "포함" if to_config.collision.obstacle_margin_support else "제외")
        announce_palm_shell_margin(to_config.collision)                 # AG3S-PRE-CORE-TO SCM (off: no line)
        announce_palm_cover_margin(to_config.collision)                 # T96b (D27) (off: no line)
        if float(getattr(to_config.collision, "neighbour_contact_depth", 0.0)) > 0.0:
            c_ = to_config.collision
            logging.warning(
                "TO neighbour contact (IFG-NBC): fingers may overlap a neighbour obstacle by %.0f mm within %.0f mm of "
                "the target, palm within %.0f mm, pre-grasp only", c_.neighbour_contact_depth * 1000,
                c_.neighbour_contact_radius * 1000, c_.neighbour_contact_gate * 1000)
        if getattr(to_config.collision, "neighbour_contact_at_zero", False):
            logging.warning(
                "TO neighbour contact (IFG-NBC, T67 ③): ON at depth 0 — the window's finger–neighbour rows require "
                "d − r ≥ 0 (no overlap, no clearance) instead of the obstacle margin")
        if float(getattr(to_config.collision, "support_surface_offset", 0.0)) > 0.0:
            logging.warning(
                "TO support surface offset (T67 ①): +%.1f mm on robot rows classed support (table / floor) whose "
                "distance a fine tier answered (fine · target_free); gradient unchanged; obstacle / target / held rows "
                "and the coarse layer unchanged", to_config.collision.support_surface_offset * 1000)
        if getattr(to_config.cost, "grasp_set", False):
            k_ = to_config.cost
            logging.warning(
                "TO grasp set (T72): collision-aware grasp candidates (mu %.2f, <= %d, %.0f ms, IK, point checks + the "
                "TrajOpt's own hand / finger rows) scored J = track/sigma_q^2 (%.2f rad) + intent (%.0f mm, %.0f deg) + "
                "(1 - Q); eligible within %.0f mm / %.0f deg, switch below %.2f x J; reach box +-%.0f mm on %d rows "
                "from the close row (slack = w_slack), rotation weight %g; window = latched / closing with the palm "
                "site within %.0f mm (not withdrawn by HSR6 objective); recorded in grasp.grasp_set",
                k_.grasp_set_mu, k_.grasp_set_max_candidates, k_.grasp_set_time_budget_ms, k_.grasp_set_sigma_q,
                k_.grasp_set_sigma_p * 1000, k_.grasp_set_sigma_theta_deg, k_.grasp_set_max_pos * 1000,
                k_.grasp_set_max_rot_deg, k_.grasp_set_switch_ratio, k_.grasp_set_box * 1000, k_.grasp_set_rows,
                k_.grasp_set_w_rot, k_.grasp_set_gate * 1000)
            if k_.grasp_set_track_scale < 1.0 or k_.grasp_set_full_horizon or k_.grasp_set_field_only:
                logging.warning("TO grasp set step 1 / T72b: grasping-arm tracking x %.2f while the reach box is on, full "
                                "horizon %s, TrajOpt-field-only candidate check %s", k_.grasp_set_track_scale,
                                k_.grasp_set_full_horizon, k_.grasp_set_field_only)
        if float(getattr(to_config.collision, "neighbour_palm_contact_depth", 0.0)) > 0.0:
            c_ = to_config.collision
            logging.warning(
                "TO neighbour palm contact (AG3S-CORE-EVAL-A6): the grasping palm (hand body + palm shell) may overlap a "
                "neighbour obstacle (not target / support / held / destination) by %.0f mm within %.0f mm of the "
                "target, palm within %.0f mm, latch latched / closing only (not withdrawn by HSR6 objective)",
                c_.neighbour_palm_contact_depth * 1000, c_.neighbour_palm_contact_radius * 1000,
                c_.neighbour_palm_contact_gate * 1000)
        if getattr(to_config.collision, "grasp_corridor_allow", False):
            c_ = to_config.collision
            logging.warning(
                "TO grasp corridor carve (T83): pre-grasp (latch not held / placed), q_now corridor holds >= %d ATS "
                "target points -> obstacle seeds in the union of the q_now + planned-row corridors (pads' inner faces "
                "- %.0f mm, |y| <= pad + %.0f mm, %.0f mm past the tips .. palm face) are removed from the fine "
                "target-free tier only; seeds within %.0f mm of a support plane or below stay",
                c_.grasp_corridor_min_target_points, c_.grasp_corridor_margin_in * 1000,
                c_.grasp_corridor_margin_y * 1000, c_.grasp_corridor_ahead * 1000,
                c_.grasp_corridor_support_band * 1000)
        if getattr(to_config.collision, "held_obstacle_margin", False):
            logging.warning(
                "TO held_obstacle_margin: ON — 쥔 물체 행도 같은 분류: 장애물이 최근접이면 %.1f mm "
                "(목적지 규칙과 겹치면 큰 값). 지지면 · 쥔 물체 자신의 잔상 (attach 부피 + 2 voxel) "
                "은 제외 (T43 HM)", to_config.collision.obstacle_margin * 1000)
        # T44 I2 (A2) — begin
        if getattr(to_config.collision, "target_permission_strict", False):
            logging.warning(
                "TO target_permission_strict: ON — target 예외 (look-ahead · obstacle_margin · sweep) "
                "는 target 에 닿아도 되는 link 의 행만. ball_owned 필드면 target 판정은 "
                "d_free − d_main > voxel (T44 I2)")
        # T44 I2 (A2) — end
        if getattr(to_config.limits, "rest_start", False):
            tol = to_config.limits.rest_start_tolerance
            logging.warning(
                "TO rest_start: 직전 청크가 통째로 HOLD 인 청크는 정지 출발 범위로 푼다 — 첫 스텝 "
                "|Q0 − q_now| ≤ %s, 이후 a_max·dt² 씩 늘어난다 (T41 b)",
                "a_max·dt² (관절마다)" if tol is None else f"{tol:.4f} rad ({math.degrees(tol):.2f}°)")
        announce_path_check(to_config)
        announce_ta(to_config)
        announce_tp(to_config)
        announce_collision_switch(to_config.collision.enabled)
        announce_limits_switch(to_config.limits)
        announce_cost_weights(weights)
        logging.info(
            "TO objective: w_track=%g w_smooth=%g w_continuity=%g w_slack=%g%s",
            to_config.cost.w_track, to_config.cost.w_smooth,
            to_config.cost.w_continuity, to_config.cost.w_slack,
            "" if weights else " (전부 기본값)")
        announce_reference_payload()

        served = SafePolicy(
            served_policy,
            ag3s=ag3s_from_args(args, plan_horizon_steps=horizon.planned,
                                rows_per_step=to_config.reduction.rows_per_step),
            static_geometry=load_static_geometry(args.static_geometry, args.model_xml,
                                                 links=args.links),
            to_config=to_config,
            attention_fn=attention_extractor(),
            recorder=recorder,
            shadow=args.shadow,
            # T57-A — 켰을 때만 (기본 off = 인자 없음).
            **({"task_gate": task_gate_mode(args)} if task_gate_mode(args) != "off" else {}),
            # IFG-S2SERVE — 켰을 때만 (기본 off = 인자 없음).
            **({"held_3d": held_3d_from_args(args)} if getattr(args, "held_3d_rule", "off") == "on" else {}),
            # AG3S-CORE-EVAL-HSR6 — 켰을 때만 (기본 off = 인자 없음).
            **({"hsr6": hsr6_flags_from_args(args)} if hsr6_flags_from_args(args) is not None else {}),
            # SL6-A A9 — 기본 (all) 이 아닐 때만.
            **({"hsr6_objective_scope": args.hsr6_objective_scope}
               if getattr(args, "hsr6_objective_scope", "all") != "all" else {}),
            # T82 — 켰을 때만 (기본 off = 인자 없음).
            **({"hsr5": hsr5_config_from_args(args)} if hsr5_config_from_args(args) is not None else {}),
            **subtask_from_latch_kwargs(args),   # T92 — only when on (default off = no kwarg)
            # RBY1-REAL — only when --latch-revoke-chunks is given (default: no kwarg = LatchConfig() as before)
            # RBY1-REAL RGL (2026-11-20) — --real-gripper-latch adds empty_below = blocked_gap = 0 (default: no kwarg)
            **({"latch": __import__("AG3S.trajopt.grasp_latch", fromlist=["LatchConfig"]).LatchConfig(
                **({"revoke_chunks": int(args.latch_revoke_chunks)}
                   if getattr(args, "latch_revoke_chunks", None) is not None else {}),
                **({"empty_below": 0.0, "blocked_gap": 0.0} if getattr(args, "real_gripper_latch", False) else {}))}
               if (getattr(args, "latch_revoke_chunks", None) is not None
                   or getattr(args, "real_gripper_latch", False)) else {}),
            **subtask_from_phase_machine_kwargs(args),   # T91c — only when on (default off = no kwarg)
            **fm_guide_build(args, served_policy, _config.get_config(args.config).model),   # T93 — only when on (default off = no kwarg)
        )
        apply_grasp_contact_flags(served, args)
        if getattr(args, "latch_carry_closing_only", False):   # RBY1-REAL RCC (default off: attribute stays False)
            served.latch_carry_closing_only = True
        if getattr(args, "real_carry_attach", False):   # RBY1-REAL RCV (default off: attribute stays None)
            served.real_carry = {"radius_m": float(args.real_carry_radius_mm or 35.0) / 1000.0, "closed_max": 0.3,
                                 "open_min": 0.5, "floor_gap_m": 0.005, "max_len_m": 0.15}
        announce_subtask_from_latch(args)   # T92
        announce_subtask_from_phase_machine(args)   # T91c
        # **어느 모드로 떠 있는지 시작할 때 크게 말한다.** legacy backend 경고와 같은 이유다 —
        # 조용히 shadow 로 떠 있으면(또는 shadow 가 아닌 채로) 로그를 읽는 사람이 그 실행이
        # 로봇을 움직였는지 아닌지 알 방법이 없다.
        announce_execution_mode(args.shadow)
        # T31 G1 — TO 가 실제로 쓰는 로봇 모델로 표를 찍는다. 다르면 크게.
        announce_joint_limits(served.constraint_robot_model, served.layout, to_config.limits)
        announce_sqp_budget(to_config.sqp)
        if getattr(to_config.sqp, "gpu_seeds", "off") != "off":
            # AG3S-PRE-CORE-TO E3-b: build the GPU seed batches and capture their CUDA graphs before the first chunk
            from AG3S.trajopt.gpu_seeds import warm_up as _gpu_seeds_warm_up

            logging.warning("TO GPU seeds warm-up: %s", _gpu_seeds_warm_up(served.refiner.optimizer))

    if recorder is not None:
        exit_cleanly_on_sigterm()
    # T39 — seed 입구가 정책 RNG 에 닿는가. 못 닿아도 서버는 뜬다 (seed 를 안 보내는 실행은 그대로) —
    # seed 를 실은 요청이 오면 그때 크게 실패한다.
    import os

    from AG3S.trajopt.policy_seed import describe_rng_owner, describe_xla_determinism

    logging.info("%s", describe_rng_owner(served))
    logging.info("%s", describe_xla_determinism(os.environ.get("XLA_FLAGS")))
    logging.info("serving on port %d", args.port)
    websocket_policy_server.WebsocketPolicyServer(
        policy=served, host="0.0.0.0", port=args.port,
        metadata=getattr(served, "metadata", {}),
    ).serve_forever()


if __name__ == "__main__":
    main()

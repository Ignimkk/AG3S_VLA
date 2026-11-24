"""π0.5 → (SEAM) → AG3S → TO 를 서버 한 프로세스로 묶는 `BasePolicy` 데코레이터.

`PolicyRecorder` 가 이미 만들어 둔 자리를 쓴다 — 정책을 감싸는 정책. 그래서 `serve_policy.py`
나 openpi 의 어떤 파일도 고치지 않는다.

**왜 서버인가.** 로컬 배선(`trajopt/bringup.py`)을 실측해 보니 depth 렌더 167 ms + AG3S
393~628 ms 로 청크 예산 533 ms 를 1.4~2.7배 넘었다. 그 대부분은 CPU 소프트웨어 래스터라이저와
지각이고, 둘 다 GPU 서버에서 훨씬 싸다. 더 중요한 것은 attention 이다 — 정책 내부에서 나오는
값이라 서버 밖으로 꺼내려면 매 프레임 전송해야 하는데, 같은 프로세스 안이면 그냥 변수다.

**실행 여부는 여기서 정하지 않는다.** 이 클래스는 `safe` 를 계산해 실어 보내고 끝이다. 멈출지
실행할지는 로컬이 정한다. AG3S 가 기하 불확실성을 보고만 하고 결정하지 않는 것과 같은 계약이고,
이유도 같다 — 무엇이 허용 가능한 위험인지는 지각도 최적화도 알 수 없다.
"""

from __future__ import annotations

import dataclasses
import logging
import time
import traceback
from typing import Any, Callable, Optional, Sequence

import numpy as np

from AG3S.ag3s.types import subtask_no_target
from AG3S.trajopt import wire
from AG3S.trajopt.attention_source import IFG_PREFIX_L8_KEY
from AG3S.trajopt.config import TrajOptConfig
from AG3S.trajopt.grasp_latch import (
    CentroidIdentity,
    GraspLatch,
    GraspPhase,
    LatchConfig,
    grasp_signal_from_feedback,
)
from AG3S.trajopt.linearize import CollisionLinearizer, scene_from_constraint_set
from AG3S.trajopt.policy_seed import apply_request_seed
from AG3S.trajopt.refiner import TrajOptChunkRefiner
from AG3S.trajopt.types import ChunkLayout

__all__ = ["SafePolicy", "classify_violations", "VERDICT_POLICIES",
           "GRASP_CONTINUITY_OFF_PHASES", "grasp_continuity_off_reason", "DEFLECTION_RATE_OFF_PHASES",
           "continuity_after_grasp_off_reason"]


#: 어느 손이 어느 링크로 쥐는가. 로봇마다 다르므로 **주입**이지만, 기본값이 두 곳에서 필요하다 —
#: `SafePolicy` 가 `attach` 를 부를 때와, **그보다 먼저** AG3S 가 attached 슬롯을 예약할 때다.
DEFAULT_GRASP_LINKS: dict[str, tuple] = {
    "left": ("ee_finger_l1", ("ee_finger_l1", "ee_finger_l2")),
    "right": ("ee_finger_r1", ("ee_finger_r1", "ee_finger_r2")),
}


#: 쥔 물체가 **붙는** link — 손바닥 (T32 H2). 손가락 link(`DEFAULT_GRASP_LINKS` 의 첫 값)는 개도에 따라
#: 움직이므로 물체가 손가락 하나와 함께 움직였다 (T22 · T29). reach 는 여전히 손가락에서 잰다.
DEFAULT_HOLD_LINKS: dict[str, str] = {"left": "ee_left", "right": "ee_right"}


def hold_links_for(grasp_links: Optional[dict] = None,
                   hold_links: Optional[dict] = None) -> dict[str, str]:
    """손마다 쥔 물체가 붙는 link. `hold_links` 가 주어지면 그것, 기본 `grasp_links` 면 손바닥
    (`DEFAULT_HOLD_LINKS`), 직접 준 `grasp_links` 면 그 grasp link 자신 (예전 계약)."""
    links = grasp_links or DEFAULT_GRASP_LINKS
    if hold_links is not None:
        hold = dict(hold_links)
    elif grasp_links is None:
        hold = dict(DEFAULT_HOLD_LINKS)
    else:
        hold = {}
    return {str(h): str(hold.get(h) or v[0]) for h, v in links.items()}


#: AG3S-CORE-EVAL-A6 — the hold link's **site** (MJCF `left_ee` / `right_ee`, `pos="0 0 -0.1"` in `EE_BODY_L/R`, whose
#: frame is the URDF hold link `ee_<side>` exactly — checked by test): the point the "grasp moment" window measures from
#: the target centre. It is the point the scene-119 diagnosis measured (palm – apple 30–55 mm on the constrained
#: requests 11–14, task §2 basis of 60 mm); the hold link origin is 100 mm behind it (97–132 mm on the same requests).
HOLD_LINK_SITE_OFFSET_M = (0.0, 0.0, -0.100)

#: SL6-A A9 — `SafePolicy(hsr6_objective_scope=)` / `serve_safe --hsr6-objective-scope`: what HSR6 ④ withholds.
HSR6_OBJECTIVE_SCOPES = ("all", "nbc")


def hold_site_position(robot_model, q: np.ndarray, hold_link: str,
                       offset: Optional[Sequence[float]] = None) -> np.ndarray:
    """AG3S-CORE-EVAL-A6 — `(3,)` the hold link site (`offset` in the hold link frame, default
    `HOLD_LINK_SITE_OFFSET_M` = RB-Y1) at `q`. SL6-A: another robot passes its own site (Panda `panda_grip_site`)."""
    from AG3S.ag3s.constraints.attached import _link_pose_numeric

    T = np.asarray(_link_pose_numeric(robot_model, q, hold_link), np.float64)
    site = HOLD_LINK_SITE_OFFSET_M if offset is None else offset
    return T[:3, :3] @ np.asarray(site, np.float64) + T[:3, 3]


#: SL6-A — the RB-Y1 rule for the arm joints of a hand (index j = 0..6 within the arm): `{hand}_arm_{j}` (IFG-TOW
#: `cost.wrist_track_joints`, G1 IK / tracking). Another robot passes `SafePolicy(arm_joint_names={hand: (7 names)})`.
def rby1_arm_joint_name(hand: str, j: int) -> str:
    return f"{hand}_arm_{int(j)}"


def palm_contact_rows(robot_model, hold_link: str) -> np.ndarray:
    """AG3S-CORE-EVAL-A6 — `(S,)` bool: the spheres on the grasping hand's hold link (`ee_<side>`). That link carries
    the palm's hand-body spheres and (with `--palm-shell`) the palm-shell spheres (`gripper_cover.palm_shell_capsules`
    puts them on the palm link); the fingers are separate links (`ee_finger_*`, IFG-NBC)."""
    names = [str(n) for n in getattr(robot_model, "sphere_link_names", ())]
    return np.asarray([n == str(hold_link) for n in names], bool)


def grasp_parent_links(grasp_links: Optional[dict] = None,
                       hold_links: Optional[dict] = None) -> tuple[str, ...]:
    """AG3S 를 지을 때 `attached_parent_links=` 로 넘겨야 하는 링크들.

    **슬롯은 생성 시점에 예약된다.** `ConstraintBuilder` 의 심볼 그래프와 희소성이 거기서
    고정되므로 `attach()` 가 나중에 늘릴 수 없다. 안 넘기면 파지가 닫히는 **다음 프레임**에
    `_scene_fn` 이 `ValueError` 를 던지고, `refiner` 가 그것을 삼켜 **지각과 최적화가 통째로
    멈춘 채 응답만 계속 나간다** — 실측으로 잡은 결함이다 (2026-09-18, `run_0004` 프레임 10
    이후 14 프레임 동안 AG3S 가 한 번도 안 돌았다).
    """
    # T32 H2: 슬롯은 쥔 물체가 **붙는** link (기본 = 손바닥) 에 예약한다 — 손가락이 아니다.
    return tuple(hold_links_for(grasp_links, hold_links).values())


def held_slip_detach_enabled(ag3s) -> bool:
    """T43 Z3: AG3S 의 config 가 `clustering.held_slip_detach` 를 켰나. config 가 없는 AG3S (테스트
    stub) 는 False — 기본과 같다."""
    clustering = getattr(getattr(ag3s, "config", None), "clustering", None)
    return getattr(clustering, "held_slip_detach", False) is True


# T46g — begin
def latch_reach_hand_relative_enabled(ag3s) -> bool:
    """T46g (SL5b): AG3S 의 config 가 `clustering.latch_reach_hand_relative` 를 켰나. config 가 없는
    AG3S (테스트 stub) 는 False — 기본과 같다."""
    clustering = getattr(getattr(ag3s, "config", None), "clustering", None)
    return getattr(clustering, "latch_reach_hand_relative", False) is True
# T46g — end


def hold_follow_to_limit(ag3s) -> Optional[int]:
    """T43 Z6: AG3S 의 config 가 `clustering.hold_follow_to` (연속 한도) 를 켰나 — 정수 또는 None (off).
    config 가 없는 AG3S (테스트 stub) 는 None — 기본과 같다."""
    clustering = getattr(getattr(ag3s, "config", None), "clustering", None)
    value = getattr(clustering, "hold_follow_to", None)
    if value is None or isinstance(value, bool):
        return None
    return int(value)


#: T43 Z6 — refined 와 정책 reference 가 실행 창에서 이 이하로만 다르면 (rad) "TO 궤적이 아니다".
FOLLOW_TO_SAME_AS_REFERENCE_RAD = 1e-6


class SafePolicy:
    """정책 하나를 감싸 안전 판정이 붙은 청크를 돌려준다.

    Args:
        policy: 감쌀 것. π0.5 그 자체이거나 SEAM 이 이미 감싼 것. **여기서는 구분하지 않는다** —
            둘 다 `infer(obs) -> {"actions": [H, 14], ...}` 를 지킨다.
        ag3s: 구성된 `AG3S`.
        constraint_robot_model: AG3S 가 제약을 쓴 것과 **같은** 모델. 두 모델이 다르면 최적화기는
            한 곳의 기하를 피하면서 제약은 다른 곳을 설명하게 되고, 아무도 그 불일치를 보고하지
            않는다. 그래서 인자로 받지 않고 `ag3s.constraint_robot_model` 에서 꺼낸다.
        attention_fn: `(policy_obs, policy_result) -> {카메라: 맵}`. 정책이 attention 을 어떻게
            내놓는지는 체크포인트마다 다르므로 주입받는다. None 이면 attention 없이 돌고, 그러면
            AG3S 가 target 을 못 잡아 거리장이 target 을 파내지 않는다 — 제약이 더 보수적이
            되는, 안전한 방향의 실패다.
        shadow: **shadow 실행(T5)이면 True.** 서버가 하는 일은 하나도 줄지 않는다 — AG3S 지각·
            ESDF·SQP·판정이 그대로 돌고 `actions` 도 그대로 refined 다. 달라지는 것은 둘뿐이다:
            응답에 정책 원본 청크를 `actions_reference` 로 함께 싣고(그래야 로컬이 그것을
            실행할 수 있다), 연속성 기준을 **로봇이 실제로 실행한 쪽**으로 잡는다. 기본값
            False 에서는 응답도 내부 상태도 예전과 한 바이트도 다르지 않다.

        기하 인증을 요구할지는 **`to_config.safety.require_certified_geometry` 하나가 정한다.**
        여기에 같은 뜻의 두 번째 스위치를 두었다가 반쪽만 작동하는 것을 실측으로 확인했다 —
        SafePolicy 쪽만 끄면 sqp 가 여전히 상태를 VIOLATED 로 내려서, 위반이 0 mm 인데도
        모든 프레임이 hold 로 갔다. 스위치가 둘이면 언젠가 갈라지고, 갈라진 쪽이 안전 판정이면
        그 결과는 조용하다.
    """

    #: AG3S-CORE-EVAL-HSR6 — class defaults so objects built without `__init__` (test doubles) read "off".
    hsr6: Any = None
    _last_hsr6: dict = {}
    #: T82 — same reason (test doubles built without `__init__` read "HSR5 off").
    hsr5: Any = None
    _last_hsr5: dict = {}
    # --- T92 — begin
    #: T92 — same reason (test doubles built without `__init__` read "subtask label from the probe", as before).
    subtask_from_latch: bool = False
    _last_subtask_latch: dict = {}
    # --- T92 — end
    # --- T91c — begin
    #: T91c — same reason (test doubles built without `__init__` read "subtask label not from the phase machine", as before).
    subtask_from_phase_machine: bool = False
    _last_phase_machine: dict = {}
    _phase_gate: Any = None
    # --- T91c — end
    # --- T93 — begin
    #: T93 — same reason (test doubles built without `__init__` read "no flow guidance", as before).
    fm_guide: Any = None
    # --- T93 — end
    #: SL14 `--oracle-latch` (diagnostic, Panda server only): the latch's attach / detach follow the simulator's ground truth
    #: (`ag3s/oracle_grasp`). Class default = off (test doubles built without `__init__` read "evidence only", as before).
    oracle_latch: bool = False
    #: AG3S-CORE-EVAL-A6 — same reason (test doubles built without `__init__` read "no palm allowance record").
    _last_neighbour_palm_contact: dict = {}
    #: SL6-H (HSR6 ⑤) — same reason: no placement-contact record.
    _last_placement_contact: dict = {}
    #: SL16 HSC (`--held-support-contact`): the finger / palm overlap (m) the allowance accepts, `None` = off (class default so test
    #: doubles built without `__init__` read "off"), and this request's gate record.
    held_support_contact_m: Optional[float] = None
    _last_held_support_contact: dict = {}
    #: SL-GTTO4 F3 — same reason: the held-beneath contact rule off, no record.
    held_beneath_contact: bool = False
    held_beneath_hand: bool = False
    _last_held_beneath: dict = {}
    #: SL-GTTO5 F4 — same reason: the approach-zone release off.
    grasp_zone_release: bool = False
    #: SL-SOTA13 (`--grasp-zone-keep-palm-obstacles`): None (default) = the zone releases every authorized row; a number (m,
    #: the obstacle-object surface tolerance) = the hold links' obstacle-object rows are not released (`_grasp_contact`).
    grasp_zone_keep_palm_obstacles: Optional[float] = None
    grasp_zone_keep_palm_steps: Optional[int] = None   # SL-SOTA14: None = every horizon step (SL-SOTA13)
    #: SL-GTTO6 F5 — same reason: occluded frames stay uncertified for the TO.
    occluded_certify: bool = False
    #: SL6-A — robot injections, class defaults = the RB-Y1 behaviour (test doubles built without `__init__` too):
    #: HSR6 ④ scope (`"all"`: NBC, A4 and G1 withheld unless HSR6 = grasp), the arm joints by hand (None = the
    #: `{hand}_arm_{j}` rule), the NBC finger links by hand (None = grasp link minus trailing digits), the A6 site
    #: (None = `HOLD_LINK_SITE_OFFSET_M`).
    hsr6_objective_scope: str = "all"
    arm_joint_names: Optional[dict] = None
    neighbour_finger_links: Optional[dict] = None
    hold_site_offset_m: Optional[tuple] = None
    #: SL5a — the hand → index map (None = the RB-Y1 rule `0 if hand == "left" else 1`); class default for test doubles
    #: built without `__init__` (merge a0b16d0a: the T91c phase gate reads it).
    _hands: Optional[dict] = None
    #: T83 — same reason (test doubles built without `__init__` read "no grasp corridor record").
    _last_grasp_corridor: dict = {}
    #: T72 — same reason (test doubles built without `__init__` read "grasp set off").
    _grasp_set: Any = None
    #: SL10 §2.2 — `() -> ActionBox | None` of this chunk (Panda adapter), or None = no action-limit rows; class default
    #: for test doubles built without `__init__`.
    action_box_fn: Any = None

    def __init__(self, policy, *, ag3s, to_config: Optional[TrajOptConfig] = None,
                 attention_fn: Optional[Callable[[dict, dict], dict]] = None,
                 default_phase: str = "approach", recorder=None,
                 latch: Optional[LatchConfig] = None,
                 grasp_links: Optional[dict] = None,
                 hold_links: Optional[dict] = None,
                 placed_fn: Optional[Callable[[dict, Any], bool]] = None,
                 static_geometry: Optional[Sequence[Any]] = None,
                 shadow: bool = False,
                 verdict_policy: str = "reasons",
                 allowed_contact_pad_m: float = 0.01,
                 allow_unresolved_contact_tier: bool = False,
                 layout: Optional[ChunkLayout] = None,
                 gripper_columns: Optional[Sequence[int]] = None,
                 finger_map: Any = None,
                 hands: Optional[dict[str, int]] = None,
                 task_gate: str = "off",
                 task_gate_tau: Optional[float] = None,
                 held_3d: Any = None,
                 hsr6: Any = None,
                 hsr6_objective_scope: str = "all",
                 arm_joint_names: Optional[dict] = None,
                 neighbour_finger_links: Optional[dict] = None,
                 hold_site_offset_m: Optional[Sequence[float]] = None,
                 palm_links: Optional[Sequence[str]] = None,
                 geo_gripper: Optional[dict] = None,
                 hsr5: Any = None,
                 subtask_from_latch: bool = False,   # T92
                 subtask_from_phase_machine: bool = False,   # T91c
                 fm_guide: Any = None,   # T93
                 action_box_fn: Any = None):   # SL10 §2.2
        # SL5a — robot injection points (`layout`, `gripper_columns`, `finger_map`, `hands`). All None
        # (default) = the RB-Y1 behaviour below, unchanged: `ChunkLayout.rby1(model.joint_names)`,
        # `wire.gripper_columns(nq_opt // 2)`, `FingerJointMap` from the RB-Y1 client convention, and the
        # hand → index rule `0 if hand == "left" else 1` (index into `gripper_columns` and into the wire's
        # `[left, right]` gripper pairs). Another robot (`AG3S/adapters/panda`) passes its own.
        self._hands: Optional[dict[str, int]] = None if hands is None else {
            str(h): int(i) for h, i in dict(hands).items()}
        self._policy = policy
        #: SL10 §2.2 — see the class default. Called once per request after the policy ran (the adapter's conversion of
        #: this request's chunk is then the latest one); the box goes to the refiner as `context["action_box"]`.
        self.action_box_fn = action_box_fn
        #: AG3S-CORE-EVAL-HSR6 — the four uses of the 6-phase probe (`hsr6.Hsr6Flags`, `serve_safe --hsr6-*`). None or
        #: every flag off = off: no `result["hsr6"]` is read, every decision / record as before.
        self.hsr6 = hsr6 if (hsr6 is not None and bool(getattr(hsr6, "on", False))) else None
        #: SL6-A A9 — what HSR6 ④ (`--hsr6-objective`) withholds: `"all"` (default, AG3S-CORE-EVAL-HSR6) = the finger
        #: neighbour contact (NBC), the grasp-goal anchor (A4) and the geometric grasp goal (G1); `"nbc"` = NBC only.
        if hsr6_objective_scope not in HSR6_OBJECTIVE_SCOPES:
            raise ValueError(f"hsr6_objective_scope must be one of {HSR6_OBJECTIVE_SCOPES}, got {hsr6_objective_scope!r}")
        self.hsr6_objective_scope = str(hsr6_objective_scope)
        # SL6-A A3 — robot injections. None (default) = the RB-Y1 rule at each use (bit-identical): `{hand}_arm_{j}`
        # (IFG-TOW wrist joints, G1 IK / tracking), the NBC finger links = the grasp link name minus its trailing
        # digits, the A6 site `HOLD_LINK_SITE_OFFSET_M`. `palm_links` / `geo_gripper` are applied below (multi-seed
        # palm, G1 gripper spec).
        self.arm_joint_names = (None if arm_joint_names is None else
                                {str(h): tuple(str(n) for n in v) for h, v in dict(arm_joint_names).items()})
        self.neighbour_finger_links = (None if neighbour_finger_links is None else
                                       {str(h): tuple(str(n) for n in v) for h, v in dict(neighbour_finger_links).items()})
        self.hold_site_offset_m = (None if hold_site_offset_m is None
                                   else tuple(float(v) for v in hold_site_offset_m))
        #: this request's HSR6 record (`summary_json.hsr6`): phase, probabilities, and which rule changed a decision.
        self._last_hsr6: dict[str, Any] = {}
        #: T82 — the 5-stage HSR (`hsr5.Hsr5Config`, `serve_safe --hsr5`). None (default) = off: no `result["hsr5"]` is
        #: read, every decision / record / latch call as before. On: its stage replaces the 3-stage label at the
        #: subtask gate, the HSR6 phase of the `--hsr6-*` rules, the latch rule of the after-grasp deflection-rate /
        #: continuity terms, and adds the closing release (`hsr5` module docstring).
        self.hsr5 = hsr5
        #: this request's HSR5 record (`summary_json.hsr5`): stage, p, probe, ms, and per rule the stage source used.
        self._last_hsr5: dict[str, Any] = {}
        # --- T92 — begin
        #: T92 — `serve_safe --subtask-from-latch`: the 3-stage gate label (`AG3S.set_subtask`) is the one-hot of this
        #: request's grasp-latch phase (`latch_subtask_probabilities`), not the kv_L4_v1 probe's probabilities. False
        #: (default) = off: `_subtask_gate_input` and every record as before (no `subtask_source` key).
        self.subtask_from_latch = bool(subtask_from_latch)
        #: this request's record (`summary_json.subtask_source`): source · latch phase · label given to the gate.
        self._last_subtask_latch: dict[str, Any] = {}
        # --- T92 — end
        # --- T91c — begin
        #: T91c — `serve_safe --subtask-from-phase-machine`: the 3-stage gate label is the one-hot of the T91b `PhaseMachine`'s
        #: stage (`phase_gate.PhaseGate`: measured opening · hand site · ATS target · VLA chunk gripper · wrist depth between the
        #: fingertips), not the probe's probabilities and not the latch phase. False (default) = off: no `PhaseGate` is built,
        #: `_subtask_gate_input` and every record as before (no `phase_machine` key).
        self.subtask_from_phase_machine = bool(subtask_from_phase_machine)
        if self.subtask_from_phase_machine and (self.subtask_from_latch or self.hsr5 is not None):
            raise ValueError("subtask_from_phase_machine, subtask_from_latch and hsr5 are each a source of the gate label — give one")
        self._phase_gate = None          # built on the first request (needs `gripper_columns`, set further down)
        #: this request's record (`summary_json.phase_machine`): stage · label · evidence.
        self._last_phase_machine: dict[str, Any] = {}
        # --- T91c — end
        # --- T93 — begin
        #: T93 — `serve_safe --fm-guide`: a `fm_guide.FlowGuide`. None (default) = off: the refiner gets no `fm_resample`, no
        #: `to.metrics.fm_guide`. On: the VLA is still sampled as before (same call, same compiled graph); the noise it draws is
        #: read from the policy's key and a request whose chunk violates is resampled with it (see `fm_guide`).
        self.fm_guide = fm_guide
        # --- T93 — end
        #: IFG-S2SERVE — the training-free 3D held rule (`held_3d.Held3DRule`, `serve_safe --held-3d-rule on`), ANDed
        #: into the latch's attach checks (`_advance_grasp`). None (default) = off: checks · records as before.
        self.held_3d = held_3d
        #: **`safe` 를 무엇으로 정하나** (T23). `"reasons"`(기본) 는 `verdict_reasons` 에 HOLD 처리인
        #: 사유가 없을 때 `safe` 다 — 권한 link ↔ manipulated 접촉(`allowed_contact`) · 가려진
        #: target(`occluded_target`) · 예산 종료(`budget_only`) 는 실행이다. `"legacy"` 는 T23 전
        #: 그대로 `TrajOptStatus.safe` 다 (사유는 똑같이 계산해 싣는다 — 기록은 같다).
        if verdict_policy not in VERDICT_POLICIES:
            raise ValueError(f"verdict_policy must be one of {VERDICT_POLICIES}, "
                             f"got {verdict_policy!r}")
        self.verdict_policy = verdict_policy
        #: `allowed_contact` 판정의 **마지막 fallback** (manipulated 점군·구·라벨이 다 없을 때만)
        #: 에서 centroid 공에 더하는 여유 (m). 주 판정은 `_esdf_clearance` 와 같은 거리 일치 검사다.
        self.allowed_contact_pad_m = float(allowed_contact_pad_m)
        #: True 면 미세 창 밖(`coarse`·`window_edge`·`outside`) 계층이 답한 행도 `allowed_contact`
        #: 의 근거로 받는다. 기본 False — T21 의 규칙 (`curobo_field.RESOLVED_TIERS`: 창 밖 답은
        #: 접촉 허용의 근거가 못 된다). 그런 행은 `unverified` (HOLD) 로 간다.
        self.allow_unresolved_contact_tier = bool(allow_unresolved_contact_tier)
        # T57-A — begin. **HELD 중 task-aware 실행 gate** (T57 단계 2, 사용자 판정 6). `"off"` (기본) 는 아무
        # 것도 하지 않는다 (판정 · 기록 · 응답이 T57 전과 같다). `"on"`: latch 가 HELD 인데 정책이 실은 명사
        # probe (`result["task_probe"]`, T55 prereg v5 · τ 0.3 · p 1 · noun_ok 필요) 가 통과하지 않으면 그
        # 요청의 `verdict_reasons` 에 `task_not_ready` (HOLD) 를 더한다. `"shadow"`: 같은 값을 계산해 기록만
        # 한다 (사유를 더하지 않는다). 운반 · 놓기 단계 전이나 작업 완료를 인증하는 기능이 아니다 —
        # 물리적으로 보유 중이지만 지시한 대상을 보유했다는 신호가 부족하면 실행을 보류하는 기능이다.
        from AG3S.trajopt.attention_source import TASK_GATE_MODES, TASK_PROBE_TAU

        if task_gate not in TASK_GATE_MODES:
            raise ValueError(f"task_gate must be one of {TASK_GATE_MODES}, got {task_gate!r}")
        if task_gate == "on" and verdict_policy == "legacy":
            raise ValueError("task_gate='on' adds a verdict reason; verdict_policy='legacy' ignores reasons "
                             "(safe = TrajOptStatus.safe), so the gate would hold nothing")
        self.task_gate = str(task_gate)
        self.task_gate_tau = float(TASK_PROBE_TAU if task_gate_tau is None else task_gate_tau)
        #: 이번 요청의 gate 기록 (`summary_json.task_gate`, 응답 `task_gate`). off 이면 언제나 `{}`.
        self._last_task_gate: dict[str, Any] = {}
        # T57-A — end
        self.ag3s = ag3s
        self.to_config = to_config or TrajOptConfig.from_dict({
            "collision": {"backend": "esdf", "esdf_margin": 0.05, "use_support_planes": False},
        })
        self.attention_fn = attention_fn
        self.default_phase = default_phase
        #: V11AB-pb4 (benchmark branch, 2026-10-17) — the contact phase from the grasp latch. ``False`` (default) = V11AB:
        #: the phase is the request's ``ag3s/phase`` (the V11AB client always sends ``approach``), so an authorized
        #: finger must keep ``approach``'s 0.4 x safety margin (20 mm) from the target even while closing on it or
        #: holding it — a rim grasp and the carried bowl are then "violations" the optimizer pushes away
        #: (SL5d / SL5e: 57 of 102 reference-violating calls in LIBERO 10 were the gripper at the bowl itself).
        #: ``True`` = the latch's evidence picks V11AB's own phase rule: LATCHED -> ``pre_grasp`` (0.1 x),
        #: CLOSING / HELD -> ``grasp`` (contact permitted at ``contact_margin``, authorized links only); other latch
        #: states keep the request's phase. Margins of every other source and link are unchanged.
        self.latch_phase: bool = False
        #: V11AB-pb4 — HELD: the grasping hand's rows on the object it holds are dropped (`SceneSnapshot.grasp_contact`).
        self.held_hand_exempt: bool = False
        #: SL-GTTO4 F3 — HELD with an attached held object: SL6-H's placement-contact rule (the held object's own rows
        #: are not blocked by a surface beneath it, `CollisionLinearizer._placement_contact_margin`) on the latch alone,
        #: without HSR6 (`_held_beneath_contact`). Off = as before.
        self.held_beneath_contact: bool = False
        #: SL-GTTO7 F3b — with `held_beneath_contact`: the grasping hand's authorized rows get the same beneath test.
        self.held_beneath_hand: bool = False
        self._last_held_beneath: dict[str, Any] = {}
        #: V11AB-pb5 — LATCHED / CLOSING: the grasp zone (m allowance, m horizontal radius) for the hand's contact links
        #: on the target and the support right under it. ``None`` = off.
        self.grasp_zone_allowance: Optional[float] = None
        self.grasp_zone_radius: float = 0.10
        #: SL-GTTO5 F4 — LATCHED / CLOSING: the hand's authorized rows within `grasp_zone_radius` (horizontal) of the
        #: manipulated object are released whatever surface is nearest (cuRobo `plan_grasp`: no hand-world collision on
        #: the final approach). Off = as before.
        self.grasp_zone_release: bool = False
        #: SL-GTTO6 F5 — the TO (sqp: pass-through, status) reads an `occluded_target` frame (no target this frame, the
        #: rest certified, the manipulated object occluded with its contact permission kept) as certified, the way the
        #: verdict already executes it (`_occluded_certified`). Off = `geometry_certified` alone, as before.
        self.occluded_certify: bool = False
        #: SL-PE6 (`--no-target-certify`): a `no_target` frame with nothing latched / held, no contact permission and no
        #: target-free carve is certified with every surface an obstacle (`_no_target_strict`). Off = as before.
        self.no_target_certify: bool = False
        #: V11AB-pb7 (SL5i) — CLOSING with the latch evidence ``closed`` / ``not_empty`` / ``blocked`` all true (the fingers
        #: stopped on something): the held exemption's rule (the grasping hand's authorized rows on the manipulated object
        #: are dropped) applies to that call too. ``False`` (default) = pb6 / V11AB.
        self.closing_hand_exempt: bool = False
        self._last_contact_phase: Optional[dict[str, Any]] = None
        #: `ConstraintRecordWriter` 또는 None. `--safe-remote` 로 도는 청크는 서버 밖으로
        #: attention·grounding·거리장을 내보내지 않으므로, 진단하려면 여기서 남겨야 한다 —
        #: `AG3S/trajopt/bringup.py`의 `LivePipeline._record`와 같은 계약.
        self.recorder = recorder
        # SL10c — with a `full` recorder the pipeline keeps what it freed for the held object (record only; off otherwise)
        if getattr(recorder, "esdf_mode", None) == "full" and ag3s is not None:
            ag3s.record_held_free = True
        #: 조작 대상을 에피소드 상태로 붙드는 것 (F17 — grounding 은 무상태라 파지 순간
        #: attention 이 목적지로 넘어가면 권한이 엉뚱한 물체에 붙는다). `attach`/`detach` 를
        #: **언제** 불러야 하는지만 답하고, 부르는 것은 이 클래스다 — AG3S 는 그 결정을 하지
        #: 않는다는 계약(`attached.py` 머리말)이 그대로 남는다.
        #:
        #: **T22 — attach 는 파지 확인 뒤에.** 기본(`legacy_gripper_attach=False`)은 evidence 모드다:
        #: 실행 피드백의 적용 명령 · 측정 개도 · 조작 대상(T20) · reach 가 모두 맞을 때만 attach 하고,
        #: 그 판단은 **제약을 짓기 전에** 한다 (`_advance_grasp`). 계획값으로 attach 하는 경로는
        #: `legacy_gripper_attach=True` 로만 켜진다 (옛 기록 재생용).
        latch_cfg = latch or LatchConfig()
        if held_slip_detach_enabled(ag3s) and not latch_cfg.slip_detach:
            # T43 Z3 — `clustering.held_slip_detach` (`serve_safe --held-slip-detach`) 가 켜면 latch 도
            # 켠다. 끄는 길은 없다: 직접 `LatchConfig(slip_detach=True)` 를 준 호출자는 그대로다.
            import dataclasses as _dc

            latch_cfg = _dc.replace(latch_cfg, slip_detach=True)
        # T46g — begin
        if latch_reach_hand_relative_enabled(ag3s) and not latch_cfg.reach_hand_relative:
            # SL5b — `clustering.latch_reach_hand_relative` (`serve_safe --latch-reach-hand-relative`)
            # 가 켜면 latch 도 켠다 (T43 Z3 와 같은 길). 직접 준 `LatchConfig` 는 그대로다.
            import dataclasses as _dc

            latch_cfg = _dc.replace(latch_cfg, reach_hand_relative=True)
        # T46g — end
        #: T26: 목적지는 **AG3S 가 등록한 destination** 이다 (`ag3s.destination`). grounding 이름으로
        #: 배우던 길(파지 뒤의 target = 목적지)은 T26 뒤 target 이 사과로 남으므로 닫는다.
        self._latch = GraspLatch(latch_cfg, evidence=not latch_cfg.legacy_gripper_attach,
                                 external_destination=True)
        #: **T43 Z6 — HOLD 대신 TO 궤적 따르기** (`clustering.hold_follow_to`, `serve_safe
        #: --hold-follow-to N`). None (기본) = off: 판정 · 기록이 예전 그대로다. 정수 N = 연속 한도
        #: (`_follow_to`). `_follow_to_streak` 은 스스로 인증된 청크 뒤로 따른 청크 수다.
        self.follow_to_limit: Optional[int] = hold_follow_to_limit(ag3s)
        self._follow_to_streak = 0
        self._last_follow_to: dict[str, Any] = {}
        #: flag on 일 때만 채운다 — `classify_violations(keep_rows=True)` 의 행 (기록에는 싣지 않는다).
        self._last_violation_rows: Optional[list] = None
        #: attach/detach 가 일어날 때마다 +1 (T22). 제약이 어느 버전으로 지어졌는지와 비교해
        #: 어긋남을 검출한다 (`summary_json.grasp.state_version` / `constraint_version`).
        self._grasp_state_version = 0
        self._grasp_constraint_version: Optional[int] = None
        #: 이번 청크의 파지 판단 기록 (`summary_json.grasp`).
        self._last_grasp_record: dict[str, Any] = {}
        #: grounding 은 이름표를 주지 않으므로 무게중심으로 같은 물체인지 본다.
        self._identity = CentroidIdentity()
        #: 어느 손이 어느 링크로 쥐는가. 주입이다 — 로봇마다 다르고 추측할 수 없다.
        self.grasp_links = dict(grasp_links or DEFAULT_GRASP_LINKS)
        #: T32 H2: 손마다 쥔 물체가 붙는 link (기본 = 손바닥). reach 는 `grasp_links` 에서 잰다.
        self.hold_links = hold_links_for(grasp_links, hold_links)
        #: `(scene, constraint_set) -> bool`. 조작 대상이 목적지 안에 들어가 손에서 떨어졌는가.
        #: 기하 판정이라 외부가 준다 — 이 클래스도 잠금도 씬을 보지 않는다.
        self.placed_fn = placed_fn
        #: 아는 정적 기하 (`esdf.StaticBox` / `StaticPlane`) — 벽 · 선반 · 테이블 · 바닥.
        #: 거리장이 `min(복셀, 해석적)` 으로 답하게 해 미관측·격자 밖의 낙관을 없앤다 (N2 · E4:
        #: 실측 최대 낙관 +219.5 → +0.0 mm). **주입이다** — AG3S 도 이 클래스도 무엇이 고정
        #: 기하인지 알 수 없고, `phase` · 목적지와 같은 계약이다. `None` 이면 예전과 같이 돈다.
        self.static_geometry = tuple(static_geometry or ())
        #: shadow 실행인가. **판정은 하되 수정을 로봇에 보내지 않는** 실행이고, 이 클래스가
        #: 그것 때문에 바꾸는 것은 응답에 `actions_reference` 를 더하는 것과 연속성 기준을
        #: 실행된 쪽으로 잡는 것뿐이다. 계산은 하나도 건너뛰지 않는다 — shadow 의 목적이
        #: **전체 파이프라인을 돌린 결과**를 로봇을 움직이기 전에 보는 것이기 때문이다.
        self.shadow = bool(shadow)
        #: 이번 프레임에 AG3S 가 쓴 목적지 점 (**기록용 거울**, T26). 목적지를 정하는 것은 AG3S 다 —
        #: 인지 등록(`DestinationRegistry`) 또는 `ag3s.reset(destination_points=...)` 주입.
        self._destination_points = None
        #: 이번 청크가 AG3S 에 넘긴 실행 구간 (T21b/T26 §6) — 기록용 요약.
        self._last_execution_path: dict[str, Any] = {}
        #: 잠긴 이름이 마지막으로 target 으로 나왔을 때의 그 target. `attach` 가 이것을 쓴다 —
        #: 잠금이 걸린 뒤의 target 은 이미 목적지일 수 있으므로 지금 프레임 것을 쓰면 안 된다.
        self._latched_target = None

        # **파지가 닫히기 전에 여기서 죽는다.** attached 슬롯은 AG3S 생성 시점에 예약되고
        # `attach()` 가 나중에 늘릴 수 없다. 안 예약된 채로 두면 파지 다음 프레임에
        # `_scene_fn` 이 던지고 `refiner` 가 그것을 삼켜 **지각과 최적화가 통째로 멈춘 채
        # 응답만 계속 나간다** — 실측으로 14 프레임 동안 조용했다 (2026-09-18).
        # 시작할 때 큰 소리로 죽는 편이 낫다.
        builder = getattr(ag3s, "builder", None)
        reserved = tuple(getattr(builder, "attached_parent_links", ()) or ())
        missing = [p for p in self.hold_links.values() if p not in reserved]
        if missing:
            raise ValueError(
                f"AG3S reserved attached slots for {list(reserved)} but this SafePolicy grasps "
                f"with {missing}. Build AG3S with "
                f"attached_parent_links={grasp_parent_links(self.grasp_links)!r} — the slots are "
                "fixed at construction and attach() cannot add them later, so without this the "
                "pipeline dies silently on the frame after the grasp closes."
            )

        model = ag3s.constraint_robot_model
        if model is None:
            raise ValueError(
                "AG3S was built without a constraint robot model, so there is nothing to write "
                "collision constraints against")
        self.constraint_robot_model = model
        self.layout = ChunkLayout.rby1(model.joint_names) if layout is None else layout
        #: 그리퍼가 앉은 두 열, **레이아웃에서 유도한다**. 14D 는 `(6, 13)`, 16D 는 `(7, 15)` 다.
        #: 박아 두면 차원을 바꿀 때 엉뚱한 열을 그리퍼로 읽는다 — 이 프로젝트가 이미 밟았다:
        #: `_run_latch` 가 16D 에서 열 6(= `left_arm_6` 손목)을 그리퍼 개도로 읽고 있었고
        #: (T6f 에서 고쳤다), 손목 각도가 우연히 문턱을 넘으면 잠금이 파지로 오인한다. 증상이
        #: 궤적 오차가 아니라 **권한이 엉뚱한 물체에 붙는 것**으로 나오므로 조용하다.
        self.gripper_columns = (wire.gripper_columns(self.layout.nq_opt // 2) if gripper_columns is None
                                else tuple(int(c) for c in gripper_columns))
        if self._hands is not None:
            bad = {h: i for h, i in self._hands.items() if not 0 <= i < len(self.gripper_columns)}
            if bad or not self._hands:
                raise ValueError(f"hands {self._hands} must map each hand to an index of gripper_columns "
                                 f"{self.gripper_columns}")
        elif len(self.gripper_columns) != 2:
            raise ValueError(f"gripper_columns {self.gripper_columns} is not a (left, right) pair; pass "
                             "hands={hand: index} for a robot with another number of grippers")
        self.linearizer = CollisionLinearizer(model, self.layout, self.to_config.horizon.planned)
        self.refiner = TrajOptChunkRefiner(model, self.layout, self._scene_fn, self.to_config)
        #: T29 — 손가락 관절을 실제 개도로. 모델에 finger parameter 가 있으면 (RB-Y1
        #: `UrdfSphereChain`) 클라이언트의 gripper 규약(`pi05_infer.py` 의 `RBY1_GRIPPER_OPEN` ·
        #: `GRIPPER_L/R_JOINT`)을 **여기서 읽는다** — 못 읽으면 시작할 때 죽는다 (손가락이 조용히
        #: 닫힌 채 떠 있는 것이 T29 가 고치는 결함이다). 없는 모델(mock)은 예전 그대로.
        self._finger_map = (self._build_finger_map(model, getattr(ag3s, "robot_model", None))
                            if finger_map is None else finger_map)
        #: 이번 청크의 손가락 상태 기록 (`summary_json.finger_joints`).
        self._last_finger: dict[str, Any] = {}

        self._pending: dict[str, Any] = {}
        #: 연속성 기준의 **기본값** — 피드백이 없을 때 쓰는 "로봇이 실행했으리라 가정하는" 청크
        #: (closed loop 은 refined, shadow 는 reference). 피드백이 있으면 `_previous_plan` 과
        #: 피드백으로 다시 고른다 (`_continuity_input`).
        self._previous_chunk: Optional[np.ndarray] = None
        #: **계획 캐시** (T18) — 마지막으로 **보낸** 계획: `{"seq", "refined", "reference"}`.
        #: 실행 이력과 분리한다 (지침 §6.4). 무엇이 실행됐는지는 다음 요청의 피드백이 말한다.
        self._previous_plan: Optional[dict[str, Any]] = None
        #: 이번 청크가 받은 실행 피드백과 그것으로 한 일 — 기록(`summary_json`)과 응답 `notes` 용.
        self._last_feedback: dict[str, Any] = wire.no_exec_feedback("no request yet")
        self._last_continuity: dict[str, Any] = {}
        #: T41 b — 이 청크를 정지 출발 범위로 풀었나 (`limits.rest_start` 가 켜졌을 때만 채운다).
        self._last_rest_start: dict[str, Any] = {}
        #: T43 TA — the B / C history of this chunk (`_ta_history`); empty when both are off.
        self._last_ta_history: dict[str, Any] = {}
        #: T37 — 지난 청크에서 grasp latch 가 continuity 항을 껐나 (켜짐/꺼짐이 바뀔 때만 로그 한 줄).
        self._continuity_gate_on = False
        self._last_latch_signal: dict[str, Any] = {}
        self._last_constraint_set = None
        #: 이번 청크의 `SceneSnapshot` — 최적화기가 받은 것 그대로 (T23: 위반 행 분류용).
        self._last_snapshot = None
        #: 이번 청크의 판정 사유와 행 분류 (`summary_json.verdict`).
        self._last_reasons: Optional[list[dict[str, Any]]] = None
        self._last_classification: dict[str, Any] = {}
        self._last_debug: dict[str, Any] = {}
        self._last_attention_by_camera: dict[str, Any] = {}
        self._last_q_now: Optional[np.ndarray] = None
        #: IFG-HSR2 — `(frame, q)` of the request the latch entered CLOSING on (this grasp attempt), or None.
        self._closing_start: Optional[tuple[int, np.ndarray]] = None
        #: RBY1-REAL RCC (2026-11-20, `serve_safe --latch-carry-closing-only`, default False = as before): with
        #: `latch_carry_from_closing`, carry the unobserved centroid with the hand only after this attempt entered CLOSING.
        self.latch_carry_closing_only: bool = False
        #: RBY1-REAL RCV (2026-11-20, `serve_safe --real-carry-attach`, default None = as before): when the real gripper has
        #: closed (measured opening < `closed_max` under a closing command, after it was seen open), attach a known volume
        #: on the palm -- a vertical column of spheres (radius `radius_m`) from the finger centre down to the support plane --
        #: instead of waiting for the evidence latch and its perception geometry. basket_left bottle injection (H6B,
        #: outputs/2026-11-20_rby1_real_basket_left_ag3s sec. 11): the carried cup hit the bottle in 12/12 first threats --
        #: the latch was HELD on only 176/428 carry requests (`reach` from the visible bottom of a tall cup 133 mm > 120 mm)
        #: and the HELD spheres came from a cup fragment 6.5 cm off, covering none of the lower cup.
        self.real_carry: Optional[dict[str, float]] = None
        self._rc_state: dict[str, Any] = {"open_seen": False, "attached": False}
        #: IFG-TOA — the frozen pre-grasp palm goal (`_grasp_anchor_gate`), or None.
        self._grasp_goal: Optional[dict[str, Any]] = None
        self._last_grasp_anchor: dict[str, Any] = {}
        self._last_wrist_track: dict[str, Any] = {}   # IFG-TOW
        self._last_neighbour_contact: dict[str, Any] = {}   # IFG-NBC
        self._last_neighbour_palm_contact: dict[str, Any] = {}   # AG3S-CORE-EVAL-A6
        self._last_placement_contact: dict[str, Any] = {}        # SL6-H (HSR6 ⑤)
        self._last_grasp_corridor: dict[str, Any] = {}           # T83
        #: IFG-REC — retreat-and-retry recovery state (`_recovery_observe` / `_recovery_chunk`).
        self._recovery: Optional[dict[str, Any]] = None
        self._recovery_count = 0
        self._recovery_hist: list[dict[str, Any]] = []
        self._rec_streaks = {"hold": 0, "empty": 0}
        self._last_recovery: dict[str, Any] = {}
        self._chunk_index = -1
        #: 기록 실패 횟수. **첫 실패만 크게 외치고** 그 뒤는 한 줄씩 — 같은 문장을 75 번
        #: 읽게 하면 읽는 사람이 로그를 건너뛰기 시작한다.
        self._record_failures = 0
        #: 정책 RNG seed (T39). `_seed_applied` 는 **이 요청**에 적용한 값, `_episode_seed` 는 이
        #: 에피소드(마지막 reset 뒤)에 적용한 값. 둘 다 없으면 `None` — RNG 가 서버 순서대로 이어진다.
        self._seed_applied: Optional[int] = None
        self._episode_seed: Optional[int] = None
        #: AG3S-GEO-GRASP — the geometric 6-D grasp goal (`geo_grasp.py`), only with `cost.geo_grasp` (else None:
        #: no candidate, no goal, every request as before).
        self._geo = None
        if bool(getattr(self.to_config.cost, "geo_grasp", False)):
            from AG3S.trajopt.geo_grasp import GeoGraspController

            self._geo = GeoGraspController(
                self.to_config.cost, self.constraint_robot_model, self.layout, self.hold_links, self.gripper_columns,
                float(self._latch.config.gripper_closed_below), self.to_config.limits,
                horizon=int(self.to_config.horizon.planned), execution_length=int(self.to_config.horizon.execution_length),
                # SL6-A A8 — only when injected (None = the RB-Y1 gripper spec and `{hand}_arm_` joints, as before)
                **({"gripper_specs": dict(geo_gripper)} if geo_gripper else {}),
                **({"arm_joints": dict(self.arm_joint_names)} if self.arm_joint_names is not None else {}))
        if palm_links is not None:
            # SL6-A A3 — the hold links multi-seed (`sqp._seed_geometry`) tries as "the palm" (default
            # `multi_seed.PALM_LINKS` = the RB-Y1 palms). Set on both optimizers (the window optimizer seeds too).
            for opt in (self.refiner.optimizer, getattr(self.refiner.optimizer, "window_optimizer", None)):
                if opt is not None:
                    opt.palm_links = tuple(str(n) for n in palm_links)
        #: T72 — the collision-aware grasp set as a reach constraint (`grasp_set.py`), only with `cost.grasp_set` (else
        #: None: no candidate, no reach box, every request and record as before).
        self._grasp_set = None
        if bool(getattr(self.to_config.cost, "grasp_set", False)):
            from AG3S.trajopt.grasp_set import GraspSetController

            self._grasp_set = GraspSetController(
                self.to_config.cost, self.constraint_robot_model, self.layout, self.hold_links, self.gripper_columns,
                float(self._latch.config.gripper_closed_below), self.to_config.limits,
                horizon=int(self.to_config.horizon.planned), w_track=float(self.to_config.cost.w_track))

    # --- BasePolicy 인터페이스 -----------------------------------------------------------
    @property
    def metadata(self) -> dict[str, Any]:
        meta = dict(getattr(self._policy, "metadata", {}) or {})
        meta.update({
            "safe_policy": True,
            "constraint_spheres": int(self.linearizer.n_spheres),
            "collision_backend": self.to_config.collision.backend,
            "esdf_margin_m": float(self.to_config.collision.esdf_margin),
            "planned_horizon": int(self.to_config.horizon.planned),
        })
        # **shadow 일 때만 키를 더한다.** 로컬이 접속하자마자 짝이 맞는지 보는 근거이고
        # (`SafeRemoteClient` 가 생성자에서 검사한다), 없을 때 `False` 를 넣지 않는 것은
        # 기본 메타데이터를 T0 때와 같게 두기 위해서다.
        if self.shadow:
            meta["shadow"] = True
        # T41 a — 같은 규약: 켰을 때만 키가 생긴다 (client 기록에서 어느 설정으로 돌았는지 본다).
        obstacle_margin = float(getattr(self.to_config.collision, "obstacle_margin", 0.0) or 0.0)
        if obstacle_margin > 0.0:
            meta["obstacle_margin_m"] = obstacle_margin
            meta["obstacle_margin_support"] = bool(self.to_config.collision.obstacle_margin_support)
            if getattr(self.to_config.collision, "held_obstacle_margin", False):
                meta["held_obstacle_margin"] = True                     # T43 HM
            if getattr(self.to_config.collision, "palm_shell_margin", None) is not None:
                # AG3S-PRE-CORE-TO SCM — 같은 규약 (켰을 때만).
                meta["palm_shell_margin_m"] = float(self.to_config.collision.palm_shell_margin)
            if getattr(self.to_config.collision, "palm_cover_margin", None) is not None:
                # T96b (D27) — 같은 규약 (켰을 때만).
                meta["palm_cover_margin_m"] = float(self.to_config.collision.palm_cover_margin)
        # T46c A12 (W1) — 같은 규약: 켰을 때만 키가 생긴다 (placed · home 의 `no_seed` 인증).
        clustering = getattr(getattr(self.ag3s, "config", None), "clustering", None)
        if getattr(clustering, "placed_no_seed_certify", False) is True:
            meta["placed_no_seed_certify"] = True
        # T46e A13 — 같은 규약: oracle extent 서버일 때만 키가 생긴다. client 는 이 키를 보고 segmentation 을
        # 안 보내는 자신을 접속 즉시 거절한다 (`SafeRemoteClient._check_server_metadata`).
        # T57-A — 같은 규약: gate (on · shadow) 일 때만 키가 생긴다.
        if self.task_gate != "off":
            meta["task_gate"] = {"mode": self.task_gate, "tau": self.task_gate_tau}
        if self._oracle_extent_on():
            meta[wire.ORACLE_SEG_REQUIRED] = True
            meta["target_extent"] = "oracle_visible"
            meta["oracle_extent_identity"] = str(getattr(self.ag3s.config.esdf, "oracle_extent_identity",
                                                         "pipeline"))
        if self.oracle_latch:   # SL14 — same convention: the key exists only on an `--oracle-latch` server
            meta[wire.ORACLE_GRASP_REQUIRED] = True
        # IFG-CL1 — 같은 규약: 켰을 때만 키가 생긴다. attention-surface 는 client 에 segmentation 을 요구하지 않는다
        # (code 영상은 서버가 만든다) — `ORACLE_SEG_REQUIRED` 는 싣지 않는다.
        esdf = getattr(getattr(self.ag3s, "config", None), "esdf", None)
        if getattr(esdf, "target_extent", "estimated") == "attention_surface":
            meta["target_extent"] = "attention_surface"
            meta["oracle_extent_identity"] = str(getattr(esdf, "oracle_extent_identity", "pipeline"))
        if getattr(esdf, "target_extent", "estimated") == "attention_surface_hybrid":   # IFG-CL2
            meta["target_extent"] = "attention_surface_hybrid"
            meta["surface_hybrid_identity"] = str(getattr(esdf, "surface_hybrid_identity", "both"))
            meta["surface_hybrid_other_exclude_voxels"] = float(   # IFG-CL2b
                getattr(esdf, "surface_hybrid_other_exclude_voxels", 0.0))
        if getattr(esdf, "robot_mask", "spheres") == "render":
            meta["robot_mask"] = "render"
        # IFG-S2SERVE — 같은 규약: 켰을 때만 키가 생긴다.
        if self._confidence_gate_on():
            meta["confidence_gate"] = self.ag3s.confidence_gate.record_meta()
        if self.held_3d is not None:
            meta["held_3d_rule"] = {"max_m": float(self.held_3d.max_m),
                                    "grip_closed": float(self.held_3d.grip_closed)}
        if self.hsr6 is not None:
            meta["hsr6"] = {"flags": self.hsr6.names()}     # AG3S-CORE-EVAL-HSR6 — same rule: only when on
            if self.hsr6_objective_scope != "all":
                meta["hsr6"]["objective_scope"] = self.hsr6_objective_scope   # SL6-A A9 (key only when not default)
        if self.hsr5 is not None:
            meta["hsr5"] = self.hsr5.record()               # T82 — same rule: only when on
            if getattr(self.hsr5, "gt_stage", False):       # --- T85 — begin
                meta[wire.GT_STAGE_REQUIRED] = True         # the client must send the MuJoCo stage (pairing check)
            # --- T85 — end
        return meta

    def _confidence_gate_on(self) -> bool:
        """IFG-S2SERVE — this server's AG3S carries a confidence gate (`AG3S(confidence_gate=...)`)."""
        return getattr(self.ag3s, "confidence_gate", None) is not None

    def _oracle_extent_on(self) -> bool:
        """T46e A13 — `esdf.target_extent == "oracle_visible"` on this server's AG3S."""
        esdf = getattr(getattr(self.ag3s, "config", None), "esdf", None)
        return getattr(esdf, "target_extent", "estimated") == "oracle_visible"

    def reset(self) -> None:
        """에피소드 경계. SEAM·AG3S·TO 의 내부 상태와 warm-start 를 **모두** 버린다.

        하나라도 남기면 다음 에피소드의 첫 청크가 지난 에피소드의 씬을 warm-start 로 받는다.
        보통은 조금 나쁜 초기값에 그치지만, 물체가 옮겨졌다면 사라진 장애물을 피하려 애쓰는
        궤적이 나온다.
        """
        for obj in (self._policy, self.ag3s, self.refiner):
            reset = getattr(obj, "reset", None)
            if callable(reset):
                reset()
        self._previous_chunk = None
        self._previous_plan = None
        self._last_constraint_set = None
        self._last_snapshot = None
        self._last_reasons = None
        self._last_classification = {}
        # 잠금도 에피소드 상태다. 남기면 다음 과제가 지난 과제의 조작 대상을 물려받는다.
        self._latch.reset()
        self._identity.reset()
        self._rc_state = {"open_seen": False, "attached": False}   # RBY1-REAL RCV
        self._follow_to_streak = 0
        self._last_follow_to = {}
        self._last_violation_rows = None
        self._destination_points = None
        self._last_execution_path = {}
        self._latched_target = None
        self._last_debug = {}
        self._last_attention_by_camera = {}
        self._last_q_now = None
        self._closing_start = None   # IFG-HSR2
        if getattr(self, "_geo", None) is not None:
            self._geo.reset()        # AG3S-GEO-GRASP
        if getattr(self, "_grasp_set", None) is not None:
            self._grasp_set.reset()  # T72
        self._grasp_goal = None      # IFG-TOA
        self._last_grasp_anchor = {}
        self._last_wrist_track = {}  # IFG-TOW
        self._last_neighbour_contact = {}  # IFG-NBC
        self._last_neighbour_palm_contact = {}  # AG3S-CORE-EVAL-A6
        self._last_placement_contact = {}       # SL6-H (HSR6 ⑤)
        self._last_grasp_corridor = {}          # T83
        self._recovery = None        # IFG-REC
        self._recovery_count = 0
        self._recovery_hist = []
        self._rec_streaks = {"hold": 0, "empty": 0}
        self._last_recovery = {}
        self._pending = {}
        self._last_continuity = {}
        self._last_rest_start = {}
        self._continuity_gate_on = False
        self._episode_seed = None
        self._last_latch_signal = {}
        self._grasp_state_version = 0
        self._grasp_constraint_version = None
        self._last_grasp_record = {}
        self._last_finger = {}
        self._last_task_gate = {}
        self._last_hsr6 = {}         # AG3S-CORE-EVAL-HSR6
        self._last_hsr5 = {}         # T82
        self._last_subtask_latch = {}   # T92
        # --- T91c — begin
        self._last_phase_machine = {}
        if getattr(self, "_phase_gate", None) is not None:
            self._phase_gate.reset()
        # --- T91c — end
        for lin in self._finger_linearizers():
            lin.set_joint_parameter_path(None)

    # ------------------------------------------------------------------------------------
    def infer(self, obs: dict[str, Any], **kwargs) -> dict[str, Any]:
        started = time.monotonic()
        timing: dict[str, float] = {}
        policy_obs, scene = wire.strip_request(obs)
        seq = int(scene.get("seq", 0))

        if scene.get("reset"):
            self.reset()

        # T39 — 정책 RNG seed. **이 요청의 `policy.infer` 바로 앞**에서 다시 놓는다 (reset 뒤). 없으면
        # 아무것도 안 한다 — RNG 는 서버 순서대로 이어진다 (T39 전 동작).
        self._seed_applied = apply_request_seed(self._policy, scene, seq=seq)
        if self._seed_applied is not None:
            self._episode_seed = self._seed_applied
            print(f"[safe_policy] seq={seq} policy_seed={self._seed_applied} "
                  "(policy RNG re-keyed before this request's infer)")

        # --- T93 — begin: read the noise this request's sample is about to be drawn with (a pure function of the policy's key,
        # which `infer` below then advances as always) so that the guided resample can reuse it. `infer` itself is called exactly
        # as without the flag — no `noise=` — so the first sample runs the same compiled graph and stays bit-identical.
        fm_noise, fm_skip = None, None
        if self.fm_guide is not None:
            try:
                fm_noise = self.fm_guide.peek_noise()
            except Exception as exc:  # noqa: BLE001 — no guidance for this request, the policy is sampled as without the flag
                traceback.print_exc()
                fm_skip = f"noise unavailable ({type(exc).__name__}: {exc})"
            if self._recovery is not None:
                fm_skip = "recovery retreat (the chunk is not the VLA's)"
        # --- T93 — end
        t = time.monotonic()
        result = self._policy.infer(policy_obs, **kwargs)
        chunk = np.asarray(result["actions"], np.float64)
        timing["infer"] = (time.monotonic() - t) * 1000.0
        # IFG-S2SERVE — the layer-8 feature never goes on the wire (only `AttentionPolicy(prefix_feature=True)` adds it).
        gate_feature = None
        if isinstance(result, dict) and IFG_PREFIX_L8_KEY in result:
            result = dict(result)
            gate_feature = result.pop(IFG_PREFIX_L8_KEY)
        # IFG-REC — while a retreat is active the policy's chunk is replaced by the retreat (off: untouched).
        self._last_recovery = {}
        if self._recovery is not None:
            chunk = self._recovery_chunk(chunk, policy_obs.get("state"))

        attention = {}
        if self.attention_fn is not None:
            try:
                attention = self.attention_fn(policy_obs, result) or {}
            except Exception:  # noqa: BLE001 — attention 실패가 정책을 죽이면 안 된다
                traceback.print_exc()

        # **직전 청크의 실행 사실** (T18). 없으면 `available=False` 와 이유 — 키가 언제나 있다.
        feedback = wire.unpack_exec_feedback(scene)
        self._last_feedback = feedback
        # latch 가 안 돈 프레임(씬 없음)에 지난 프레임의 신호가 남아 기록되지 않게 먼저 지운다.
        self._last_latch_signal = {}
        self._last_grasp_record = {}
        self._grasp_constraint_version = None
        # 씬을 못 얻은 청크가 지난 청크의 스냅샷으로 분류되지 않게 (T23).
        self._last_snapshot = None

        # `_scene_fn` 이 읽을 것들. refiner 가 콜백을 부를 때 인자로 넘길 수 없는 값이라
        # 여기 둔다 — 콜백 계약(`context -> (scene, q_now, certified)`)을 바꾸지 않으려는 것이다.
        self._last_finger = {}
        self._pending = {"scene": scene, "attention": attention, "timing": timing,
                         "chunk": chunk, "exec_feedback": feedback,
                         # T29: 정책 관측의 16D state — gripper 열이 촬영 시점 측정 개도다.
                         "state": policy_obs.get("state"),
                         # SUBTASK-c: `AttentionPolicy` 가 실은 subtask label (없으면 None).
                         "subtask": result.get("subtask") if isinstance(result, dict) else None}
        # --- T91c — begin: a request whose `_scene_fn` does not run must not report the previous request's stage
        self._last_phase_machine = {}
        # --- T91c — end
        # T57-A — 켰을 때만 (off 이면 `_pending` 도 T57 전과 같다).
        self._last_task_gate = {}
        if self.task_gate != "off":
            self._pending["task_probe"] = result.get("task_probe") if isinstance(result, dict) else None
        if isinstance(result, dict) and result.get("attention_source") is not None:
            self._pending["attention_source"] = result.get("attention_source")
        if self.hsr5 is not None:
            # T82 — this request's 5-stage label (raw argmax; None = no label) and its record (before HSR6: ① – ④ read it).
            # --- T85 — begin: --hsr-gt-stage reads the client's MuJoCo stage as a classifier-shaped record (same code after)
            if getattr(self.hsr5, "gt_stage", False):
                from AG3S.trajopt.hsr5 import gt_stage_record

                self._hsr5_start(gt_stage_record(wire.unpack_gt_stage(scene)))
                self._last_hsr5["stage_source"] = "gt"
            else:
                # --- T85 — end
                self._hsr5_start(result.get("hsr5") if isinstance(result, dict) else None)
        if self.hsr6 is not None:
            # AG3S-CORE-EVAL-HSR6 — this request's 6-phase label (raw argmax; None = no label) and its record.
            self._hsr6_start(result.get("hsr6") if isinstance(result, dict) else None)
        if self._confidence_gate_on():
            # IFG-S2SERVE — this request's prefix layer-8 image feature (None = extraction failed → `no_feature`),
            # consumed by this request's AG3S frame; also clears the last frame's gate record.
            self.ag3s.set_gate_feature(gate_feature)

        previous, executed_steps = self._continuity_input(feedback)
        context: dict[str, Any] = {"t_step": seq, "previous_physical_chunk": previous}
        # --- T93 — begin: the refiner may resample the VLA with this request's observation and noise (key exists only with the flag)
        if self.fm_guide is not None:
            context["fm_resample"] = self.fm_guide.bind(policy_obs, fm_noise, skip=fm_skip)
        # --- T93 — end
        if executed_steps is not None:
            context["previous_executed_steps"] = executed_steps
        # T41 b — 직전 청크가 통째로 HOLD 였으면 로봇은 q_now 에 정지해 있다. 꺼져 있으면 `{}` 이고
        # context 에 키가 생기지 않는다 (refiner 호출이 예전 그대로).
        self._last_rest_start = self._rest_start(feedback)
        if self._last_rest_start.get("applied"):
            context["start_at_rest"] = True
        # T43 Q — the servo observer propagates the applied rows of the previous chunk to this
        # capture (`servo.ServoObserver`). Only with `limits.servo_model`: otherwise no key.
        if getattr(self.to_config.limits, "servo_model", False):
            context["servo_feedback"] = {"feedback": feedback, "seq": seq}
        # T43 TA (B, C) — the executed history. Only the keys whose flag is on (else none at all).
        self._last_ta_history = {}
        history = self._ta_history(feedback)
        context.update(history)
        if self.action_box_fn is not None:
            box = self.action_box_fn()
            if box is not None:
                context["action_box"] = box
        if self.held_support_contact_m is not None:
            self._last_held_support_contact = {}   # SL16 HSC -- this request's gate record is set in `_scene_fn`
        t = time.monotonic()
        refined = self.refiner.refine(chunk, context)
        timing["trajopt"] = (time.monotonic() - t) * 1000.0 - timing.get("ag3s", 0.0)
        if self._last_neighbour_palm_contact:
            self._neighbour_palm_contact_result()   # AG3S-CORE-EVAL-A6 (off: the record is {} and this never runs)
        if self._last_placement_contact:
            self._hsr6_placement_contact_result()   # SL6-H (HSR6 ⑤; off: the record is {} and this never runs)
        refined = np.asarray(refined, np.float64)
        if self._grasp_set is not None:
            self._grasp_set_result(refined)         # T72 (off: never runs)
        self._last_continuity.update(
            {k: v for k, v in (getattr(self.refiner, "last_continuity", None) or {}).items()})
        # 연속성 기준은 **로봇이 실제로 실행한 청크**여야 한다 — `_continuity_reference` 가
        # "앞 execution_length 스텝은 이미 실행됐다" 를 전제로 꼬리를 잘라 쓰기 때문이다
        # (`refiner.py:179-195`). shadow 에서 로봇이 실행하는 것은 reference 이므로 그것을
        # 물려준다. refined 를 물려주면 SQP 가 **날아간 적 없는 궤적**에서 이어지는 것으로
        # 계획하고, 그 오차는 어디에도 안 찍힌다.
        #
        # **T18 부터 이것은 피드백이 없을 때의 기본값이다.** 피드백이 오면 다음 요청에서
        # `_previous_plan` 과 그 피드백으로 다시 고른다 (`_continuity_input`) — 여기서 저장하는
        # 것은 *"보낸 계획"* 이지 *"실행된 것"* 이 아니다 (지침 §6.4).
        self._previous_chunk = chunk if self.shadow else refined
        self._previous_plan = {"seq": seq, "refined": refined, "reference": chunk}

        refined = self._preserve_grippers(chunk, refined)
        geo_hold = None
        if self._geo is not None and self._last_q_now is not None:
            # AG3S-GEO-GRASP: defer the close while the planned hand is off the grasp; stop on a failed control
            refined, geo_hold = self._geo.close_gate(refined, self._last_q_now)
        verdict = self._verdict(chunk)
        if geo_hold:
            reason = {"kind": "geo_grasp_failed", "action": "hold", "detail": geo_hold}
            verdict.safe = False
            verdict.notes.append(geo_hold)
            verdict.verdict_reasons = list(verdict.verdict_reasons or []) + [reason]
            # the chunk record reads `_last_reasons` (pilot 2026-10-26: the HOLD happened but was missing there)
            self._last_reasons = list(self._last_reasons or []) + [reason]
            print(f"[safe_policy] seq={seq} HOLD — {geo_hold}")
        # 응답 `notes` 에 **피드백을 받았는가** 한 줄 (T18). 로컬 기록만 보고도 서버가 이 청크를
        # 계획할 때 무엇을 알았는지 읽을 수 있어야 한다.
        verdict.notes.extend(self._feedback_notes())
        timing["total"] = (time.monotonic() - started) * 1000.0

        if self.recorder is not None:
            self._record(seq, chunk, refined)

        ag3s_block = self._ag3s_block(verdict)
        if ag3s_block is not None:
            # **서버 로그에도 사유를 남긴다.** 첫 live smoke 에서 응답에도 서버 로그에도 없어서
            # 왜 절반이 HOLD 인지 알 수 없었다 (2026-09-25). 와이어에만 싣고 여기 안 찍으면
            # 로컬 기록을 못 얻는 상황(수동 실행·정책만 띄운 세션)에서 같은 일이 되풀이된다.
            from AG3S.ag3s.runtime import degradation

            print(f"[safe_policy] seq={seq} ag3s={ag3s_block['status']} "
                  f"(validity={ag3s_block['validity']}, "
                  f"grounding={ag3s_block['grounding_status']}) — "
                  + (degradation.explain(ag3s_block["notes"])
                     or "; ".join(ag3s_block["notes"][:2]) or "no reason recorded"))

        # **판정 사유도 서버 로그에** (T23). `budget_only` 만 있는 청크는 조용히 둔다 — 거의 매
        # 청크가 예산으로 끝나므로 그 줄은 다른 것을 밀어낸다.
        if any(r.get("kind") != "budget_only" for r in (self._last_reasons or ())):
            print(f"[safe_policy] seq={seq} verdict={'execute' if verdict.safe else 'HOLD'} — "
                  + "; ".join(f"{r['kind']}: {r['detail']}" for r in self._last_reasons))

        extra = {k: v for k, v in result.items() if k != "actions"}
        if self.task_gate != "off":
            # T57-A — 요청마다 gate 기록 (task_ready · probe_p · noun_ok · latch_state · task_gate_applied).
            extra["task_gate"] = _jsonable(self._last_task_gate)
            g = self._last_task_gate
            print(f"[safe_policy] seq={seq} task_gate={self.task_gate} latch={g.get('latch_state')} "
                  f"p={g.get('probe_p')} noun_ok={g.get('noun_ok')} task_ready={g.get('task_ready')} "
                  f"applied={g.get('task_gate_applied')}")
        if self._seed_applied is not None:
            # T39 — 적용했다는 회신. 적용한 요청에만 — 없는 요청의 응답은 T39 전과 같다.
            extra[wire.POLICY_SEED] = self._seed_applied
        # **`actions` 는 shadow 에서도 refined 다.** 서버는 자기가 계산한 것을 그대로 말하고,
        # 무엇을 실행할지는 로컬이 고른다 — `SafetyVerdict` 가 판정이지 명령이 아닌 것과 같은
        # 계약이다.
        #
        # **원본 청크는 이제 closed loop 에서도 싣는다** (T9). 그 전까지는 shadow 에서만 실었고,
        # 그 이유는 키의 있음/없음이 **모드의 신호**였기 때문이다. 그 겸직을 끊었다 — 모드는
        # `shadow=` 인자가 명시적으로 말하고, `actions_reference` 는 데이터일 뿐이다.
        #
        # 왜 지금 필요한가: 충돌 제약이 하나도 활성이 아닌 판에서도 TO 가 청크를 고치므로
        # (실행 창 안 중앙값 2.6°, 최대 8.8°), 남은 변형은 전부 목적함수가 만든 것이다. 그 크기를
        # closed loop 에서 재려면 `actions`(refined) 옆에 원본이 있어야 한다. 대가는 응답 크기다
        # (planning 기록 한 줄 19,837 B → shadow 수준 36,704 B).
        return wire.pack_response(refined, verdict, seq=seq, timing_ms=timing,
                                  field=self._field_provenance(),
                                  actions_reference=chunk,
                                  shadow=self.shadow,
                                  ag3s=ag3s_block,
                                  to=self._to_block(),
                                  extra=extra)

    def _ta_history(self, feedback: dict[str, Any]) -> dict[str, np.ndarray]:
        """T43 TA — `{"deflection_history", "command_history"}` for the refiner, only for the flags
        that are on (`cost.w_deflection_rate > 0` · `limits.servo_accel != "off"`).

        | key | value | when |
        |---|---|---|
        | `command_history` | ``(nq_opt, 2)`` the last two applied arm rows (`exec_feedback.applied_arm`, HOLD rows included — what `d.ctrl` held) | ≥ 2 applied rows in the feedback |
        | `deflection_history` | ``(nq_opt,)`` last applied row − the previous plan's reference at that row | that row executed the plan, and the feedback is for the plan cached here |

        Facts only: anything missing or mismatched gives no key, and the reason is recorded
        (`summary_json.ta_history`).
        """
        cost_on = float(getattr(self.to_config.cost, "w_deflection_rate", 0.0) or 0.0) > 0.0
        accel_on = getattr(self.to_config.limits, "servo_accel", "off") != "off"
        if not (cost_on or accel_on):
            return {}
        rec: dict[str, Any] = {}
        out: dict[str, np.ndarray] = {}
        nq = int(self.layout.nq_opt)
        arm = None
        if feedback.get("available") and feedback.get("applied_arm") is not None:
            arm = np.asarray(feedback["applied_arm"], np.float64)
            if arm.ndim != 2 or arm.shape[1] != nq:
                rec["note"] = f"applied_arm has shape {arm.shape}, expected (n, {nq})"
                arm = None
        else:
            rec["note"] = "no exec_feedback"
        if accel_on:
            if arm is not None and arm.shape[0] >= 2:
                out["command_history"] = np.ascontiguousarray(arm[-2:].T)
                rec["command"] = "applied_arm[-2:]"
            else:
                rec["command"] = None
        if cost_on:
            plan = self._previous_plan
            executed = list(feedback.get("executed") or [])
            why = None
            if arm is None or not executed:
                why = "no applied rows"
            elif not executed[-1]:
                why = "last row was a HOLD"
            elif plan is None or int(plan.get("seq", -1)) != int(feedback.get("seq", -2)):
                why = "feedback is not for the cached plan"
            else:
                ref = self.layout.chunk_to_trajectory(np.asarray(plan["reference"], np.float64))
                row = len(executed) - 1
                if row >= ref.shape[1]:
                    why = f"row {row} is outside the previous reference"
                else:
                    out["deflection_history"] = arm[-1] - ref[:, row]
                    rec["deflection"] = {"row": row, "max_abs_rad": float(
                        np.abs(out["deflection_history"]).max(initial=0.0))}
            if why is not None:
                rec["deflection"] = None
                rec["deflection_note"] = why
        self._last_ta_history = rec
        return out

    def _continuity_input(self, feedback: dict[str, Any]
                          ) -> tuple[Optional[np.ndarray], Optional[int]]:
        """연속성 항에 줄 `(이전 청크, 실행된 스텝 수)`. 실행 수가 `None` 이면 refiner 가 K 를 가정한다.

        **계획 캐시와 실행 이력을 여기서 잇는다** (지침 §6.4). 캐시(`_previous_plan`)는 서버가
        **보낸** 것이고, 피드백은 로컬이 **실행한** 것이다:

        | 피드백 | 이전 청크 | 실행 수 | 결과 |
        |---|---|---|---|
        | 없음 (`available=False`) | `_previous_chunk` (예전 기본값) | `None` | K 스텝 실행을 **가정** (예전 그대로) |
        | seq 가 캐시와 다름 | `None` | — | 어느 계획이 실행됐는지 모른다 → 연속성 항 없음 |
        | `n_exec == 0` (HOLD) | 캐시 | `0` | refiner 가 `None` 을 낸다 — 날지 않은 궤적의 꼬리를 쓰지 않는다 |
        | 앞에서부터 `k` 스텝 실행 | 로컬이 **고른** 쪽 (refined/reference) | `k` | 인덱스 `k` 부터 정렬 |
        | 실행이 앞에서부터가 아니다 | `None` | — | 정렬 기준이 없다 |
        """
        plan = self._previous_plan
        info: dict[str, Any] = {
            "plan_seq": None if plan is None else int(plan["seq"]),
            "feedback_seq": feedback.get("seq"),
            "previous_chunk": None,
            "n_exec": feedback.get("n_exec"),
        }
        self._last_continuity = info
        if not feedback.get("available"):
            info["mode"] = "assumed (no feedback)"
            if self._previous_chunk is not None:
                info["previous_chunk"] = "reference" if self.shadow else "refined"
            return self._previous_chunk, None
        if plan is None:
            info["mode"] = "no cached plan (first chunk after reset or server restart)"
            return None, None
        if int(feedback["seq"]) != int(plan["seq"]):
            info["mode"] = (f"feedback is about seq {feedback['seq']} but the cached plan is "
                            f"seq {plan['seq']} — which plan executed is unknown")
            return None, None
        flags = list(feedback.get("executed") or ())
        n_exec = int(feedback["n_exec"])
        prefix = next((i for i, f in enumerate(flags) if not f), len(flags))
        if n_exec != prefix:
            info["mode"] = (f"execution was not a prefix ({flags}); no alignment exists")
            return None, None
        which = feedback.get("executed_chunk")
        if which not in ("refined", "reference"):
            which = "reference" if self.shadow else "refined"
        info["mode"] = "feedback"
        info["previous_chunk"] = which if n_exec > 0 else None
        return np.asarray(plan[which], np.float64), n_exec

    def _rest_start(self, feedback: dict[str, Any]) -> dict[str, Any]:
        """T41 b — 이 청크의 계획을 **정지 상태에서 출발**시키나. `limits.rest_start` 가 꺼져 있으면 `{}`.

        정지라고 아는 경우는 하나다: 직전 청크의 **모든 스텝이 HOLD** 였다 (`exec_feedback.n_exec == 0`).
        HOLD 는 한 자세를 8 스텝 명령하므로 로봇은 그 안에 멈춘다 (T41 c: `measured` · `fixed` 모두 8 스텝
        값과 64 스텝 값의 차이 < 0.1°). 일부만 HOLD 였거나 피드백이 없으면 속도를 모른다 — 적용하지 않는다.
        """
        if not getattr(self.to_config.limits, "rest_start", False):
            return {}
        out: dict[str, Any] = {"enabled": True, "applied": False,
                               "tolerance_rad": self.to_config.limits.rest_start_tolerance}
        if not feedback.get("available"):
            out["reason"] = f"no exec_feedback ({feedback.get('reason')}); velocity unknown"
            return out
        n_exec, n_steps = int(feedback.get("n_exec") or 0), int(feedback.get("n_steps") or 0)
        if n_steps > 0 and n_exec == 0:
            out.update(applied=True,
                       reason=(f"previous chunk seq {feedback.get('seq')} was held for all "
                               f"{n_steps} steps (hold_kind={feedback.get('hold_kind')}); "
                               "the robot is at rest at q_now"))
        else:
            out["reason"] = (f"previous chunk seq {feedback.get('seq')} executed {n_exec}/{n_steps} "
                             "steps; the robot is not known to be at rest")
        return out

    def _feedback_notes(self) -> list[str]:
        """응답 `notes` 에 더할 줄. 피드백 한 줄 + (있으면) 연속성·latch 신호 한 줄씩."""
        fb = self._last_feedback
        if fb.get("available"):
            line = f"피드백 수신: seq {fb['seq']}, exec {fb['n_exec']}/{fb['n_steps']}"
            if fb.get("n_hold"):
                line += f" (HOLD {fb.get('hold_kind')}: {fb['n_hold']} steps)"
        else:
            line = f"피드백 없음: {fb.get('reason', '')}"
        notes = [line]
        cont = self._last_continuity or {}
        if fb.get("available") and cont.get("mode") and cont.get("mode") != "feedback":
            notes.append(f"continuity reference dropped: {cont['mode']}")
        elif fb.get("available") and not cont.get("used") and cont.get("aligned_from_step") == 0:
            notes.append("continuity reference dropped: previous chunk did not execute (n_exec=0)")
        latch = self._last_latch_signal or {}
        if latch.get("source") == "planned":
            notes.append(latch["note"])
        # T41 b — 정지 출발 범위로 푼 청크만 한 줄 (꺼져 있으면 notes 가 예전 그대로).
        rest = self._last_rest_start or {}
        if rest.get("applied"):
            record = ((getattr(self.refiner.last_result, "metrics", None) or {}).get("rest_start")
                      if self.refiner.last_result is not None else None) or {}
            line = "rest start: " + str(rest.get("reason"))
            if record:
                line += (f"; plan step 0 is {np.degrees(record['step0_offset_rad']):.2f} deg from "
                         f"q_now (policy {np.degrees(record['reference_step0_offset_rad']):.2f} deg)")
            notes.append(line)
        # T22 — 파지 상태가 **바뀐** 청크(attach · detach · 거절 · 상태 전이)만 한 줄.
        grasp = self._last_grasp_record or {}
        if grasp.get("transition") and grasp.get("note"):
            notes.append(f"grasp: {grasp['note']}")
        return notes

    def _to_block(self) -> Optional[dict[str, Any]]:
        """**최적화기가 몇 번 돌았고 무엇에 걸렸나** (T15). 없으면 `None` — 키가 안 실린다.

        `notes` 의 문장으로는 셀 수 없었다. *"청크가 바뀌었다면 몇 번 돌았나"* 가 언제나 다음
        질문이고, 그때 기록이 없으면 실행을 한 번 더 해야 한다 — 같은 결핍에 여섯 번 막혔다.

        `collision_enabled` 를 여기 함께 싣는다. 이 설정으로 돈 기록이 *"위반 0"* 으로 읽히면 안
        되고, `notes` 는 사람이 읽는 쪽이라 기계가 세려면 값이 있어야 한다.
        """
        result = self.refiner.last_result
        metrics = dict(getattr(result, "metrics", None) or {}) if result is not None else {}
        if result is None:
            return None
        return {
            "status": getattr(getattr(result, "status", None), "value", None),
            "iterations": int(getattr(result, "iterations", 0) or 0),
            "solve_ms": round(float(getattr(result, "solve_time_ms", 0.0) or 0.0), 3),
            "sqp_iterations": int(metrics.get("sqp_iterations", 0) or 0),
            "qp_iterations": int(metrics.get("qp_iterations", 0) or 0),
            "max_iterations": int(metrics.get("max_iterations", 0) or 0),
            "time_budget_ms": float(metrics.get("time_budget_ms", 0.0) or 0.0),
            "time_budget_hit": bool(metrics.get("time_budget_hit", False)),
            "max_iterations_hit": bool(metrics.get("max_iterations_hit", False)),
            "collision_enabled": bool(metrics.get("collision_enabled", True)),
            # T37 — 이 청크의 목적함수에 continuity 항이 있었나 · 없으면 왜 (로컬 기록에서도 센다).
            "continuity_active": bool(metrics.get("continuity_active", False)),
            "continuity_reason": metrics.get("continuity_reason"),
            # T41 b — 정지 출발 범위로 푼 청크에만 키가 생긴다.
            **({"rest_start": _jsonable(metrics["rest_start"])} if "rest_start" in metrics else {}),
            # T43 Q — servo / sweep rows: only when on.
            **({"path_check": _jsonable(metrics["path_check"])} if "path_check" in metrics else {}),
            # V11AB-pb4 / pb5 — grasp contact rows changed on this chunk's plan (only when on).
            **({"grasp_contact": dict(getattr(getattr(getattr(self.refiner, "optimizer", None), "linearizer", None),
                                              "_last_grasp_contact", None) or {})}
               if (self.held_hand_exempt or self.grasp_zone_allowance is not None or self.closing_hand_exempt
                   or self.grasp_zone_release)
               else {}),
            # SL16 HSC -- {applied, latch, held_rows_exempt, finger_rows_allowed, n_rows}: the gate of this request and, when it
            # applied, the rows the returned trajectory's final check let touch (only with `--held-support-contact`).
            **({"held_support_contact": self._held_support_contact_record(metrics)}
               if self.held_support_contact_m is not None else {}),
            # V11AB-pb4 — the contact phase the constraints were built with (only when the latch picked it).
            **({"contact_phase": dict(self._last_contact_phase)}
               if self.latch_phase and self._last_contact_phase else {}),
            # V11AB-pb2 — minimal intervention gate (only when on).
            **({"minimal_intervention": _jsonable(metrics["minimal_intervention"])}
               if "minimal_intervention" in metrics else {}),
            # SL10 §2.2 — the Panda controller's action limit rows (only with `--to-action-box`).
            **({"action_box": _jsonable(metrics["action_box"])} if "action_box" in metrics else {}),
            # SL-GTTO4 F3 — only when on.
            **({"held_beneath_contact": self._held_beneath_record()} if self.held_beneath_contact else {}),
            # SL-GTTO5 — T88's pass-through decision (reason: clear / collision / path / limit, reference violation);
            # only when `sqp.passthrough_when_clear` put it in the metrics (record only).
            **({"passthrough_clear": _jsonable(metrics["passthrough_clear"])}
               if "passthrough_clear" in metrics else {}),
            **({"ee_action_qp": _jsonable(metrics["ee_action_qp"])}          # SL-GTTO9 F7 (only when it ran)
               if "ee_action_qp" in metrics else {}),
            "reference_deviation": round(
                float(getattr(result, "reference_deviation", 0.0) or 0.0), 6),
        }

    def _ag3s_block(self, verdict: wire.SafetyVerdict) -> Optional[dict[str, Any]]:
        """`ag3s_status` 가 `ok` 가 아닐 때의 **사유**. `ok` 면 `None` — 키가 안 실린다.

        **이 블록이 없어서 첫 live smoke 가 막혔다** (2026-09-25). 2 청크 중 1 개가
        `max_violation_m = 0.0` 인데 `degraded` 로 HOLD 됐고, 궤적이 아니라 기하 인증이 실패한
        것인데 **왜인지가 응답에도 서버 로그에도 없었다.** 사유는 줄곧 여기 있었다 —
        `CollisionConstraintSet.notes` 다. 나가는 길이 없었을 뿐이다: 응답의 `notes` 는
        `TrajOptResult.notes`(최적화기 쪽)이고 지각 쪽이 아니다.

        **`ok` 일 때 `None` 인 것이 요구사항이다.** 정상 프레임의 응답이 T0 때와 한 바이트도
        달라지면 회귀 기준선이 재현되지 않는다.

        `reasons` 가 비는 일은 없다 — `degradation.ensure_reason` 이 마지막 관문에서 채운다.
        비어 있다면 그것은 **옛 서버**라는 뜻이고, 그 조합(`status != ok` + 빈 블록)을 로컬이
        구분할 수 있게 두는 것이 `unpack_ag3s` 가 상태 객체를 만들지 않는 이유다.
        """
        from AG3S.ag3s.runtime import degradation

        if verdict.ag3s_status == "ok":
            return None
        cs = self._last_constraint_set
        notes = [str(n) for n in (getattr(cs, "notes", ()) or ())]
        block: dict[str, Any] = {
            "status": verdict.ag3s_status,
            "validity": getattr(getattr(cs, "validity", None), "value", "unknown"),
            "grounding_status": getattr(
                getattr(cs, "grounding_status", None), "value", "unknown"),
            "reasons": degradation.reasons(notes),
            "notes": notes,
        }
        if cs is None:
            # 제약 집합이 아예 없다 = 씬을 못 얻었다. 그 이유는 refiner 가 붙들고 있다
            # (`_field_provenance` 가 쓰는 것과 같은 값) — 여기서도 싣는다. 그러지 않으면
            # `status: no_geometry` 만 나가고 왜 지각이 안 돌았는지는 다시 서버 안에 남는다.
            why = getattr(self.refiner, "last_failure", None)
            block["notes"] = [
                "AG3S produced no constraint set for this chunk"
                + (f": {why}" if why else "")]
            block["reasons"] = []
        return block

    def _field_provenance(self):
        """이번 청크의 거리장 출처. 없으면 `unavailable` 로 **이유를 달아** 돌려준다.

        서버는 `new` 나 `unavailable` 만 찍는다 — planning frame 마다 AG3S 를 돌리므로
        여기서 필드를 이어 쓰는 경로가 없다. `carried` 와 `stale` 은 청크 하나가 덮는
        8 개 control frame 에서 생기고, 클라이언트가
        `FieldProvenance.applied_by_client()` 로 채운다.
        """
        from AG3S.ag3s.fields.provenance import FieldProvenance

        cs = self._last_constraint_set
        if cs is None:
            failure = getattr(self.refiner, "last_failure", None)
            return FieldProvenance.unavailable(
                "AG3S did not produce a constraint set for this chunk"
                + (f": {failure}" if failure else ""))
        field = getattr(cs, "esdf", None)
        if field is None:
            return FieldProvenance.unavailable(
                f"the constraint set carried no ESDF field (status={cs.status.value}, "
                f"backend={self.ag3s.config.esdf.backend})")
        prov = getattr(field, "provenance", None)
        if prov is None:
            # 필드는 있는데 도장이 없다 = builder 가 안 찍은 것이다. 조용히 `new` 로
            # 만들어 주면 배선 결함이 정상으로 보이므로 그렇게 하지 않는다.
            return FieldProvenance.unavailable(
                f"the {type(field).__name__} carried no provenance stamp — the builder did "
                "not set it, so this chunk's geometry cannot be dated")
        return prov

    # ------------------------------------------------------------------------------------
    def _scene_fn(self, context: Optional[dict]):
        """refiner 계약. 예외를 삼키지 않는다 — refiner 가 감싸고 노트를 낸다."""
        scene = self._pending.get("scene", {})
        observations = wire.unpack_camera_observations(
            scene, robot_model=self.ag3s.robot_model,
            attention=self._pending.get("attention"),
        )
        if not observations:
            # 카메라가 하나도 없다. 예외 대신 None 을 돌려주면 refiner 가 정책 청크를 그대로
            # 통과시키고 노트를 남긴다. 그 프레임은 `safe=False` 로 나가므로 로컬이 hold 한다.
            self._last_constraint_set = None
            raise ValueError("no camera observations in the request")

        manipulators = list(scene.get("active_manipulators", ()) or ())
        # **T29: 손가락 관절을 먼저 놓는다** — 이번 프레임의 모든 FK (self-filter · depth mask ·
        # 미세 창 · reach · attach · TO) 가 촬영 시점 개도를 보게. 파지 판단(reach)보다 앞이다.
        self._apply_finger_state()
        # **파지 상태를 먼저 갱신한다** (T22, 지침 §6.3: 피드백 → 파지 상태 → 기하 → TO).
        # attach/detach 가 이번 프레임의 거리장(쥔 물체 파내기 · target-free 계층)과 제약(attached
        # 행 · 접촉 허용)에 바로 들어가야 한다. 뒤에서 하면 한 프레임 늦고, 그 프레임을 다시 지으려면
        # `process_multi_debug` 를 두 번 불러야 해서 grounding 의 프레임 수·ESDF 증분이 두 번 센다.
        if self._latch.evidence:
            self._advance_grasp(observations, manipulators)
        self._grasp_constraint_version = self._grasp_state_version
        # T26 §4: 닫힘 시도부터 놓을 때까지 조작 대상이 바뀌면 안 된다 — 바뀌면 attach 전 프레임에
        # 사과가 손가락의 거리장으로 돌아온다. AG3S 는 이 동안 도전자를 세지 않는다.
        set_grasp = getattr(self.ag3s, "set_grasp_active", None)
        if callable(set_grasp):
            set_grasp(self._latch.phase in (GraspPhase.CLOSING, GraspPhase.HELD))
        # T43 T 3(a): the pick target is locked (LATCHED) or closing. AG3S reads it only with
        # `clustering.latched_identity_hold` (off by default — then this is a stored bool, unused).
        set_latched = getattr(self.ag3s, "set_grasp_latched", None)
        if callable(set_latched):
            set_latched(self._latch.phase in (GraspPhase.LATCHED, GraspPhase.CLOSING))
        # SUBTASK-c: 이번 요청의 subtask label 과 latch 가 PLACED 인지 (B3). label 이 없으면 None —
        # AG3S 는 그것을 "label 없음" 으로 센다. **PLACED 만** 넘긴다: T34 의 거짓 attach 회수도
        # detach 지만 놓은 것이 아니다 (회수 뒤 phase 는 LATCHED). gate (`clustering.subtask_gate`)
        # 가 꺼져 있으면 AG3S 는 기록만 한다.
        set_subtask = getattr(self.ag3s, "set_subtask", None)
        if callable(set_subtask):
            set_subtask(self._subtask_gate_input())
        set_placed = getattr(self.ag3s, "set_placed", None)
        if callable(set_placed):
            set_placed(self._latch.phase is GraspPhase.PLACED)
        if self.hsr6 is not None and self.hsr6.held_gate:
            self._hsr6_held_gate()          # AG3S-CORE-EVAL-HSR6 ② (off: AG3S is never told)
        # T46e A13 — the request's GT segmentation, only for an oracle-extent server (off: not even unpacked).
        if self._oracle_extent_on():
            set_oracle = getattr(self.ag3s, "set_oracle_segmentation", None)
            if callable(set_oracle):
                set_oracle(wire.unpack_oracle_segmentation(scene))

        newest = max(observations, key=lambda o: o.timestamp)
        execution_path = self._execution_path(np.asarray(newest.robot_state, np.float64))
        if bool(getattr(getattr(getattr(self.ag3s, "config", None), "clustering", None), "close_seed_grounding", False)):
            self._close_seed_request(np.asarray(newest.robot_state, np.float64), manipulators)   # SL-PE1 (off: never)
        # T83 — the grasp corridor of this request (off: AG3S is never told).
        if bool(getattr(self.to_config.collision, "grasp_corridor_allow", False)):
            self._grasp_corridor_request(np.asarray(newest.robot_state, np.float64), manipulators)

        t = time.monotonic()
        # `process_multi_debug` 는 `process_multi` 와 **같은 계산**이고 중간 결과를 버리지 않고
        # 돌려줄 뿐이다 (`AG3S.process_multi`는 이 호출의 [0]이다) — 기록기가 없어도 비용이 없다.
        constraint_set, debug = self.ag3s.process_multi_debug(
            observations,
            phase=self._contact_phase(scene.get("phase") or self.default_phase),
            active_manipulators=manipulators,
            # 목적지는 **AG3S 가 가진 것**이다 (T26 — 인지 등록 또는 reset 주입). 여기서 넘기지
            # 않는다: 넘기면 AG3S 는 그것을 주입으로 받아 등록보다 앞세운다.
            static_geometry=self.static_geometry or None,
            # T21b/T26 §6: 정책 reference 청크의 **실행 창** (K = execution_length) 행 — 미세 창이
            # 손이 지금 있는 곳뿐 아니라 이번 청크 동안 지나갈 곳을 덮는다.
            **({} if execution_path is None else {"execution_path": execution_path}),
        )
        self._pending.setdefault("timing", {})["ag3s"] = (time.monotonic() - t) * 1000.0
        self._last_constraint_set = constraint_set
        self._last_debug = debug
        self._run_latch(constraint_set, observations, manipulators)
        self._finish_grasp_record(constraint_set)
        if self._last_grasp_corridor:
            self._grasp_corridor_finish()   # T83 (off: the record is {} and this never runs)
        if self.hsr6 is not None and self.hsr6.held_gate:
            self._hsr6_held_gate_result()   # AG3S-CORE-EVAL-HSR6 ② — did the withdrawal change this frame's held spheres
        # T37 (K1): 이번 청크의 **최종** latch 상태로 continuity 항을 정한다 (`_run_latch` 뒤 — 기록의
        # `grasp.state` 와 같은 값). refiner 는 `scene_fn` 다음에 같은 `context` 로 기준을 고른다.
        # AG3S-PRE-CORE-TO-GGW: T37's gate, then (same place, same final latch state) the continuity term before the grasp.
        off = self._continuity_off_reason()
        if context is not None:
            if off:
                context["continuity_off"] = off
            else:
                context.pop("continuity_off", None)
            # IFG-TOB: same place, same final latch state — the deflection-rate term before the grasp.
            rate_off = self._deflection_rate_gate()
            if rate_off:
                context["deflection_rate_off"] = rate_off
                context.pop("deflection_history", None)
            else:
                context.pop("deflection_rate_off", None)
            # IFG-REC: same place, same final latch state — history and the recovery triggers.
            self._recovery_observe(np.asarray(newest.robot_state, np.float64), manipulators)
            # IFG-TOA: same place, same final latch state — the pre-grasp palm anchor.
            anchor = self._grasp_anchor_gate(np.asarray(newest.robot_state, np.float64), manipulators)
            if anchor is not None and self.hsr6 is not None:
                anchor = self._hsr6_a4_gate(anchor, np.asarray(newest.robot_state, np.float64),
                                            manipulators)  # AG3S-CORE-EVAL-HSR6 ④ (off: never called)
            if anchor is not None:
                context["grasp_anchor"] = anchor
            else:
                context.pop("grasp_anchor", None)
            # IFG-TOW: same place, same final latch state — wrist-weighted tracking near the target.
            scale = self._wrist_track_gate(np.asarray(newest.robot_state, np.float64), manipulators)
            if scale is not None:
                context["joint_track_scale"] = scale
            else:
                context.pop("joint_track_scale", None)
            if self._geo is not None:
                # AG3S-GEO-GRASP: same place, same final latch state — task state, 6-D goal, B2 tracking.
                self._geo_request(np.asarray(newest.robot_state, np.float64), manipulators, context, constraint_set,
                                  debug)
        self._last_attention_by_camera = {
            o.camera_id: np.asarray(o.attention_map)
            for o in observations if getattr(o, "attention_map", None) is not None
        }

        snapshot = scene_from_constraint_set(
            constraint_set, self.linearizer.robot_radii, self.to_config,
            held_capture=self._held_capture_for_scene())
        gc = self._grasp_contact(constraint_set)
        if gc is not None:
            snapshot = dataclasses.replace(snapshot, grasp_contact=gc)
        if snapshot is not None and self.hsr6 is not None and self.hsr6.target_exempt:
            snapshot = self._hsr6_target_gate(snapshot, constraint_set)   # AG3S-CORE-EVAL-HSR6 ③ (off: never called)
        if snapshot is not None and self.hsr6 is not None and self.hsr6.placement_contact:
            snapshot = self._hsr6_placement_contact(snapshot)   # SL6-H (HSR6 ⑤; off: never called)
        if self.held_support_contact_m is not None:
            snapshot = self._held_support_contact(snapshot, manipulators)   # SL16 HSC (off: never called)
        if snapshot is not None and self.held_beneath_contact:
            snapshot = self._held_beneath_contact(snapshot)     # SL-GTTO4 F3 (off: never called)
        # 판정이 위반 행을 **최적화기가 본 것과 같은 씬으로** 다시 분류한다 (T23, `_verdict`).
        self._last_snapshot = snapshot
        # 촬영 시점 중 **가장 최신** 자세가 TO 가 계획을 시작하는 곳이다. AG3S 도 같은 규칙을
        # 쓰므로 (`process_multi` 의 robot_state 기본값) 둘이 어긋나지 않는다.
        q_now = np.asarray(
            max(observations, key=lambda o: o.timestamp).robot_state, np.float64)
        self._last_q_now = q_now
        # SUBTASK-e: 판정(`_verdict`)과 **같은 규칙**. 여기서 다르면 sqp 가 `violated` 로 내린 청크를
        # 판정이 인증됐다고 읽는다 (또는 그 반대) — HOLD 를 만드는 두 곳이 같은 술어를 쓴다.
        certified = geometry_certified(constraint_set)
        if not certified and self.no_target_certify and self._no_target_strict(constraint_set):
            certified = True     # SL-PE6 (off: never reached); the verdict gives `no_target_strict`
        if not certified and self.occluded_certify and self._occluded_certified(constraint_set):
            certified = True     # SL-GTTO6 F5 (off: never reached); the verdict keeps its `occluded_target` reason
        # IFG-NBC: the grasping fingers' light contact with a neighbour object (pre-grasp, near the target).
        nbc = self._neighbour_contact_gate(q_now, manipulators)
        if nbc is not None:
            import dataclasses as _dc

            snapshot = _dc.replace(snapshot, neighbour_contact=nbc)
            self._last_snapshot = snapshot
        # AG3S-CORE-EVAL-A6: the grasping palm's light contact with a neighbour object at the grasp moment. The verdict
        # reads `_last_snapshot` (the same scene the optimizer and its final check saw).
        npc = self._neighbour_palm_contact_gate(q_now, manipulators)
        if npc is not None and snapshot is not None:
            import dataclasses as _dc

            snapshot = _dc.replace(snapshot, neighbour_palm_contact=npc)
            self._last_snapshot = snapshot
        if self._grasp_set is not None and context is not None:
            # T72 — last: the candidates are checked against this very snapshot (the scene the TrajOpt solves on).
            self._grasp_set_request(q_now, manipulators, context, debug, snapshot)
        return snapshot, q_now, certified

    REAL_CARRY_LABEL = "real_carry"

    def _real_carry_geometry(self, q: np.ndarray, hand: str, parent_link: str, allowed) -> tuple[Any, dict]:
        """RBY1-REAL RCV — the palm-attached column: sphere centres on the vertical through the finger centre (mean of the
        grasping fingers' constraint spheres at `q`; without finger spheres, the finger link origins), from that centre down to `bottom + 0.2 r`, spacing r/2
        (at most `constraint.max_attached_primitives` spheres, evenly spread), where bottom =
        the highest support plane under the fingers + `floor_gap_m` (no plane: centre - `max_len_m`). Parent = the hold link."""
        from AG3S.ag3s.constraints.attached import _link_pose_numeric
        from AG3S.ag3s.robot_models.held_object import HELD_ROLE
        from AG3S.ag3s.types import AttachedCollisionGeometry, Primitive, PrimitiveType
        from AG3S.trajopt.linearize import support_planes_of

        rc = self.real_carry
        r = float(rc["radius_m"])
        model = self.constraint_robot_model
        hold = self.hold_links.get(hand, parent_link)
        fingers = [f for f in allowed if f != hold]
        C, _ = model.sphere_centers_numeric(np.asarray(q, np.float64))
        names = np.asarray(model.sphere_link_names)
        m = np.isin(names, fingers)
        if m.any():
            top = np.asarray(C, np.float64)[m].mean(axis=0)
        elif fingers:            # a model without finger spheres: the finger link origins
            top = np.mean([_link_pose_numeric(model, np.asarray(q, np.float64), f)[:3, 3] for f in fingers], axis=0)
        else:
            raise ValueError(f"no grasping finger links in {tuple(allowed)}")
        planes = (np.zeros((0, 4)) if self._last_constraint_set is None
                  else np.asarray(support_planes_of(self._last_constraint_set), np.float64).reshape(-1, 4))
        zs = [float((p[3] - p[0] * top[0] - p[1] * top[1]) / p[2]) for p in planes if p[2] > 0.9]
        zs = [z for z in zs if z < top[2] - 0.02]
        bottom = (max(zs) + float(rc["floor_gap_m"])) if zs else top[2] - float(rc["max_len_m"])
        # lowest centre at bottom + 0.2 r: the bottom sphere reaches 0.8 r below the object's foot, so the foot edge (radius up
        # to ~r) is still inside it once lifted. With + 0.6 r (H6D) the column ended at the cup's foot and the foot edge hit
        # the bottle 0.9-2.8 cm deep in 11/12 first threats (support planes are not obstacles for held rows, T34 J1).
        z_low = min(top[2], bottom + 0.2 * r)
        # spacing r/2, but never more spheres than the constraint keeps (`constraint.max_attached_primitives`, default 4:
        # beyond it the rest is dropped and the frame is `geometry_incomplete` -> HOLD on every request, H6C 18:52)
        cap = int(getattr(getattr(getattr(self.ag3s, "config", None), "constraint", None), "max_attached_primitives", 4) or 4)
        n = min(cap, max(1, int(np.ceil((top[2] - z_low) / (0.5 * r))) + 1))
        centres_base = np.array([[top[0], top[1], z] for z in np.linspace(top[2], z_low, n)])
        Ti = np.linalg.inv(_link_pose_numeric(model, np.asarray(q, np.float64), hold))
        centres_parent = centres_base @ Ti[:3, :3].T + Ti[:3, 3]
        prims = [Primitive(type=PrimitiveType.SPHERE, center=c, dimensions=np.array([r, r, r]), semantic_role=HELD_ROLE)
                 for c in centres_parent]
        geom = AttachedCollisionGeometry(parent_link=str(hold), T_parent_object=np.eye(4), primitives=prims,
                                         allowed_contact_links=frozenset(str(a) for a in allowed),
                                         label=self.REAL_CARRY_LABEL)
        info = {"top_m": [round(float(v), 4) for v in top], "bottom_z_m": round(float(bottom), 4),
                "support_z_m": None if not zs else round(max(zs), 4), "n_spheres": int(n), "radius_m": r,
                "hold_link": str(hold)}
        return geom, info

    def _real_carry_step(self, q: np.ndarray, signal, hand: str, parent_link: str, allowed) -> dict:
        """RBY1-REAL RCV — attach / detach the palm column from the measured gripper alone (see `real_carry`)."""
        from AG3S.ag3s.constraints.attached import AttachRejected

        rc, st = self.real_carry, self._rc_state
        rec: dict[str, Any] = {"action": None, "opening": signal.opening, "last_command": signal.last_command}
        att = getattr(self.ag3s, "attached", None)
        if st["attached"] and (att is None or getattr(att, "label", None) != self.REAL_CARRY_LABEL):
            st["attached"] = False          # detached elsewhere (latch detach / reset)
        op = signal.opening
        if not signal.available or op is None:
            rec["why"] = "no gripper feedback"
        elif op >= float(rc["open_min"]):
            st["open_seen"] = True
            if st["attached"]:
                self.ag3s.detach()
                self._grasp_state_version += 1
                st["attached"] = False
                rec["action"] = "detach_opened"
        elif (not st["attached"] and st["open_seen"] and att is None and op < float(rc["closed_max"])
              and signal.last_command is not None
              and float(signal.last_command) < float(self._latch.config.gripper_closed_below)):
            try:
                geom, info = self._real_carry_geometry(q, hand, parent_link, allowed)
                rec.update(info)
                self.ag3s.attach(geom, robot_state=q, parent_link=info["hold_link"], allowed_contact_links=allowed,
                                 label=self.REAL_CARRY_LABEL, hold_link=info["hold_link"])
                self._grasp_state_version += 1
                st["attached"] = True
                rec["action"] = "attach"
                print(f"[safe_policy] real_carry attach: opening {op:.3f}, column {info['n_spheres']} spheres "
                      f"r {info['radius_m'] * 1000:.0f} mm, bottom z {info['bottom_z_m']:.3f}")
            except (AttachRejected, ValueError) as exc:
                rec["rejected"] = exc.record() if isinstance(exc, AttachRejected) else f"{type(exc).__name__}: {exc}"
        rec["attached"] = bool(st["attached"])
        rec["open_seen"] = bool(st["open_seen"])
        return rec

    def _close_seed_request(self, q_now: np.ndarray, manipulators) -> None:
        """SL-PE1 — where the incoming chunk closes the hand, given to AG3S before this request's grounding.

        The seed is `fingertip_alignment`'s `plan_close` tip (finger-tip midpoint at the first chunk row whose gripper
        command for this hand is below the latch threshold, planned arm pose, fingers at the measured opening) — the
        quantity recorded as `grasp.tip_alignment.plan_close` since T43. Only before anything is attached (latch
        SEARCHING / LATCHED / CLOSING): once held the closed command names the held object, not a target. Record:
        `grasp.close_seed`."""
        rec: dict[str, Any] = {"seed_m": None, "row": None, "phase": self._latch.phase.value}
        seed = None
        try:
            if (self._latch.phase in (GraspPhase.SEARCHING, GraspPhase.LATCHED, GraspPhase.CLOSING)
                    and getattr(self.ag3s, "attached", None) is None):
                hand, parent_link, allowed = self._grasp_hand(manipulators)
                hold = self.hold_links.get(hand, parent_link)
                fingers = tuple(f for f in allowed if f != hold)
                out = fingertip_alignment(
                    self.constraint_robot_model, q_now, fingers, hold, np.zeros(3),
                    chunk=self._pending.get("chunk"), layout=self.layout,
                    gripper_column=self.gripper_columns[self._hand_index(hand)],
                    closed_below=float(self._latch.config.gripper_closed_below))
                pc = out.get("plan_close")
                if pc:
                    seed = np.asarray(pc["tip_m"], np.float64)
                    rec.update(seed_m=[round(float(v), 5) for v in seed], row=int(pc["row"]))
            else:
                rec["why"] = "attached or not before the grasp"
        except Exception as exc:  # noqa: BLE001 — no seed: grounding runs on attention as without the flag
            rec["error"] = f"{type(exc).__name__}: {exc}"
            seed = None
        self.ag3s.set_close_seed(seed)
        if isinstance(self._last_grasp_record, dict):
            self._last_grasp_record["close_seed"] = rec

    def _grasp_set_request(self, q_now: np.ndarray, manipulators, context: dict, debug, snapshot) -> None:
        """T72 — the grasp set of this request (`GraspSetController.request`) and its reach anchor in `context`.
        Record: `summary_json.grasp.grasp_set`; `timing_ms.grasp_set`. HSR6 ④ is not consulted (task §2c)."""
        t = time.monotonic()
        hand, parent_link, _ = self._grasp_hand(manipulators)
        cloud = (debug or {}).get("filtered_cloud")
        pts = None if cloud is None else np.asarray(getattr(cloud, "points", cloud), np.float64)
        win_rec: dict[str, Any] = {}
        win = None
        if self._latch.phase in (GraspPhase.LATCHED, GraspPhase.CLOSING):
            win = self._grasp_moment_window(np.asarray(q_now, np.float64), manipulators,
                                            float(self.to_config.cost.grasp_set_gate), win_rec)
        lin = getattr(getattr(self.refiner, "optimizer", None), "linearizer", None)   # the solver's own linearizer
        if lin is None:
            lin = self.linearizer
        anchor = self._grasp_set.request(
            phase=self._latch.phase.value, hand=hand, grasp_link=str(parent_link),
            manip=getattr(self.ag3s, "manipulated", None), cloud_points=pts, q_now=q_now,
            chunk=np.asarray(self._pending.get("chunk"), np.float64), window=win, window_rec=win_rec,
            scene=snapshot, linearizer=lin,
            track_scale=context.get("joint_track_scale"))
        if anchor is not None:
            context["grasp_anchor"] = anchor
            k = float(self.to_config.cost.grasp_set_track_scale)
            if k < 1.0:
                # T72 step 1: the grasping arm follows the VLA less while the reach box is on (G1 B2 pattern).
                names = [str(self.layout.joint_names[i]) for i in self.layout.q_indices]
                scale = np.array([k if nm.startswith(f"{hand}_arm_") else 1.0 for nm in names], np.float64)
                base = context.get("joint_track_scale")
                context["joint_track_scale"] = scale if base is None else np.asarray(base, np.float64) * scale
                if isinstance(self._grasp_set.last, dict):
                    self._grasp_set.last["track_scale"] = k
        self._pending.setdefault("timing", {})["grasp_set"] = (time.monotonic() - t) * 1000.0
        if isinstance(self._last_grasp_record, dict):
            self._last_grasp_record["grasp_set"] = self._grasp_set.last

    def _grasp_set_result(self, refined: np.ndarray) -> None:
        """T72 — after the solve: `reach_err_mm` etc. of the returned chunk, and the TrajOpt solve time."""
        result = getattr(self.refiner, "last_result", None)
        self._grasp_set.reach_record(refined, None if result is None else float(result.solve_time_ms))

    def _geo_request(self, q_now: np.ndarray, manipulators, context: dict, constraint_set, debug) -> None:
        """AG3S-GEO-GRASP — run the task state, set this chunk's 6-D goal / B2 tracking in `context`, record."""
        t = time.monotonic()
        hand, _, _ = self._grasp_hand(manipulators)
        cloud = (debug or {}).get("filtered_cloud")
        pts = None if cloud is None else np.asarray(getattr(cloud, "points", cloud), np.float64)
        chunk = np.asarray(self._pending.get("chunk"), np.float64)
        geo = self._geo
        geo.step(phase=self._latch.phase.value, hand=hand, manip=getattr(self.ag3s, "manipulated", None),
                 cloud_points=pts, q_now=q_now, chunk=chunk,
                 allowed_links=tuple(sorted(self._authorized_links(constraint_set))),
                 field=getattr(constraint_set, "esdf", None))
        geo_state = geo.anchor_state() if self.hsr6 is not None else None
        anchor = geo.anchor(q_now, chunk)
        if anchor is not None and not self._hsr6_objective_ok(q_now, manipulators, term="g1"):
            # AG3S-CORE-EVAL-HSR6 ④ — G1 produced its goal; HSR6 is not grasp: the slot stays empty this chunk.
            geo.withdraw_anchor(geo_state, f"hsr6 objective gate: phase {self._hsr6_phase()}")
            self._hsr6_changed("objective", True, {"g1_withdrawn": True})
            anchor = None
        prev = context.get("grasp_anchor")      # this chunk's E1-C grasp-goal anchor (A4), set just before, or None
        if prev is not None:
            # AG3S-CORE-EVAL-G1 option (a): with both on, say which term holds the slot on this chunk (geo record and
            # the A4 gate record `grasp.anchor`; `to.metrics.grasp_anchor.variant` says it too). Absent with A4 off.
            replaced = anchor is not None
            if replaced:
                import dataclasses

                anchor = dataclasses.replace(anchor, replaced_variant=str(prev.variant))
            geo.last.setdefault("anchor", {})["slot"] = "geo" if replaced else str(prev.variant)
            if isinstance(self._last_grasp_anchor, dict) and self._last_grasp_anchor:
                self._last_grasp_anchor["replaced_by_geo"] = replaced
        if anchor is not None:
            context["grasp_anchor"] = anchor
        off = geo.continuity_off()
        if off and not context.get("continuity_off"):
            context["continuity_off"] = off
        names = [str(self.layout.joint_names[i]) for i in self.layout.q_indices]
        scale = geo.track_scale(names)
        if scale is not None:
            base = context.get("joint_track_scale")
            context["joint_track_scale"] = scale if base is None else np.asarray(base, np.float64) * scale
        self._pending.setdefault("timing", {})["geo_grasp"] = (time.monotonic() - t) * 1000.0
        geo.last["ms"] = round((time.monotonic() - t) * 1000.0, 2)
        if isinstance(self._last_grasp_record, dict):
            self._last_grasp_record["geo"] = geo.last

    # --- T82: HSR5 ---------------------------------------------------------------------------------------------
    def _hsr5_start(self, record: Any) -> None:
        """This request's HSR5 label into `_pending` and a fresh `summary_json.hsr5` record (only with --hsr5)."""
        from AG3S.trajopt.hsr5 import stage_of

        self._pending["hsr5"] = record
        p = record.get("p") if isinstance(record, dict) else None
        self._last_hsr5 = {
            "stage": stage_of(record),
            "p": None if not isinstance(p, dict) else {str(k): float(v) for k, v in p.items()},
            "argmax": record.get("argmax") if isinstance(record, dict) else None,
            "probe": record.get("probe") if isinstance(record, dict) else None,
            "ms": record.get("ms") if isinstance(record, dict) else None,
            # per rule that read a stage on this request: "hsr5" (the 5-stage label) or "latch" (no label → the
            # after-grasp terms' latch rule); a rule that did not run on this request has no key
            "source": {},
        }

    def _hsr5_stage(self) -> Optional[str]:
        """This request's HSR5 stage (raw argmax), None without a label or with HSR5 off."""
        if self.hsr5 is None:
            return None
        from AG3S.trajopt.hsr5 import stage_of

        return stage_of(self._pending.get("hsr5"))

    def _hsr5_source(self, rule: str, source: str = "hsr5") -> None:
        if self._last_hsr5:
            self._last_hsr5["source"][rule] = source

    def _subtask_gate_input(self) -> Optional[dict[str, float]]:
        """This request's `AG3S.set_subtask` input: off = the 3-stage probe's probabilities (as before); T82 --hsr5 =
        the 5-stage label's one-hot (approach · grasp → pick, carry · place → place, retreat → home; None = no label
        this request), debounced by AG3S as the 3-stage label was."""
        # --- T92 — begin: the label from this request's latch phase; the probe is not read here (off: skipped, below as before)
        if self.subtask_from_latch:
            phase = getattr(getattr(self, "_latch", None), "phase", None)
            p = latch_subtask_probabilities(phase)
            self._last_subtask_latch = {
                "source": "latch", "phase": getattr(phase, "value", None),
                "label": None if p is None else max(p, key=p.get)}
            return p
        # --- T92 — end
        # --- T91c — begin: the label from the phase machine (off: skipped, below as before)
        if self.subtask_from_phase_machine:
            return self._phase_machine_gate_input()
        # --- T91c — end
        if self.hsr5 is None:
            return _subtask_probabilities(self._pending.get("subtask"))
        from AG3S.trajopt.hsr5 import subtask3_probabilities

        self._hsr5_source("subtask_gate")
        return subtask3_probabilities(self._hsr5_stage())

    # --- T91c — begin
    def _phase_machine_gate_input(self) -> Optional[dict[str, float]]:
        """T91c — this request's `AG3S.set_subtask` input from the T91b phase machine (`phase_gate.PhaseGate`).

        Stepped **once per request** (the result is kept in `_pending["t91c"]`; `_scene_fn` may run again for the same request).
        The target / destination are `ag3s.manipulated` / `ag3s.destination` as they stand now = the previous request's (the label
        goes to AG3S before this request's grounding). An error here never kills the request: the label is None (= no label, as for
        a probe that did not answer) and the record says why (`error`)."""
        cached = self._pending.get("t91c")
        if cached is not None:
            return cached[0]
        try:
            p, rec = self._phase_machine_step()
        except Exception as exc:  # noqa: BLE001 — a label failure must not kill the policy call (as the probe's)
            traceback.print_exc()
            p, rec = None, {"source": "phase_machine", "stage": None, "label": None, "error": f"{type(exc).__name__}: {exc}"}
        self._last_phase_machine = rec
        self._pending["t91c"] = (p, rec)
        return p

    def _phase_machine_step(self) -> tuple[Optional[dict[str, float]], dict[str, Any]]:
        from AG3S.trajopt.phase_gate import WRIST_CAMERA, PhaseGate

        if self._phase_gate is None:
            self._phase_gate = PhaseGate(self.gripper_columns)
        scene = self._pending.get("scene", {}) or {}
        manipulators = list(scene.get("active_manipulators", ()) or ())
        hand, parent_link, _ = self._grasp_hand(manipulators)
        measured, _src = self._measured_openings()
        # hand site at the newest camera's robot state (the q `_scene_fn` plans from), same frame as the ATS centroids
        cams = [c for c in (scene.get("cameras", ()) or ()) if scene.get(f"robot_state/{c}") is not None]
        ee = None
        if cams:
            newest = max(cams, key=lambda c: float(scene.get(f"stamp/{c}", 0.0)))
            ee = hold_site_position(self.constraint_robot_model, np.asarray(scene[f"robot_state/{newest}"], np.float64),
                                    self.hold_links.get(hand, parent_link))
        manip = getattr(self.ag3s, "manipulated", None)
        dest = getattr(self.ag3s, "destination", None)
        chunk = self._pending.get("chunk")
        col = self._phase_gate.columns[hand if hand in self._phase_gate.columns else "left"]
        chunk_g = None
        if chunk is not None and getattr(chunk, "ndim", 0) == 2 and chunk.shape[1] > col:
            chunk_g = np.asarray(chunk[:, col], np.float64)
        return self._phase_gate.step(
            hand=hand, gripper_raw=measured.get(hand), ee_pos=ee,
            target_pos=None if manip is None else getattr(manip, "centroid", None),
            target_fresh=manip is not None and str(getattr(manip, "state", "")) == "visible",
            destination_pos=None if dest is None else dest.centroid, chunk_gripper=chunk_g,
            wrist_depth_mm=scene.get(f"depth/{WRIST_CAMERA.get(hand, 'wrist_cam_l')}"))
    # --- T91c — end

    def _hsr5_after_grasp(self, rule: str) -> Optional[bool]:
        """T82 — the after-grasp terms on (True) / off (False) by the stage; None = no stage (latch rule)."""
        from AG3S.trajopt.hsr5 import after_grasp_on

        on = after_grasp_on(self._hsr5_stage())
        self._hsr5_source(rule, "latch" if on is None else "hsr5")
        return on

    # --- AG3S-CORE-EVAL-HSR6 ------------------------------------------------------------------------------------
    def _hsr6_start(self, record: Any) -> None:
        """This request's HSR6 label into `_pending` and a fresh `summary_json.hsr6` record (only with a flag on)."""
        from AG3S.trajopt.hsr6 import phase_of

        self._pending["hsr6"] = record
        self._last_placement_contact = {}    # SL6-H (HSR6 ⑤) — this request's record is set in `_scene_fn`
        self._last_held_beneath = {}         # SL-GTTO4 F3 — likewise
        p = record.get("p") if isinstance(record, dict) else None
        self._last_hsr6 = {
            "phase": phase_of(record),
            "p": None if not isinstance(p, dict) else {str(k): float(v) for k, v in p.items()},
            "probe": record.get("probe") if isinstance(record, dict) else None,
            "flags": self.hsr6.names(),
            # H4 — per flag that is on: did it change a decision of the current rule on this request
            # (T67 `objective_window` widens ④ and has no decision of its own: no key)
            "changed": {name: False for name in self.hsr6.names() if name != "objective_window"},
            "detail": {},
        }
        if getattr(self, "hsr6_objective_scope", "all") != "all":
            self._last_hsr6["objective_scope"] = self.hsr6_objective_scope   # SL6-A A9 (key only when not default)
        if self.hsr5 is not None:
            # T82 — `phase` stays the HSR6 probe's own argmax (comparison); the rules read `rule_phase` (from HSR5).
            from AG3S.trajopt.hsr5 import rule_phase6

            self._last_hsr6.update(rule_phase=rule_phase6(self._hsr5_stage()), phase_source="hsr5")
            for name in self._last_hsr6["changed"]:
                self._hsr5_source(f"hsr6_{name}")

    def _hsr6_phase(self) -> Optional[str]:
        """This request's HSR6 phase (raw argmax), None without a label or with HSR6 off."""
        if self.hsr6 is None:
            return None
        if self.hsr5 is not None:
            # T82 — with --hsr5 the four rules read the 5-stage label (carry → transport, place → placement).
            from AG3S.trajopt.hsr5 import rule_phase6

            return rule_phase6(self._hsr5_stage())
        from AG3S.trajopt.hsr6 import phase_of

        return phase_of(self._pending.get("hsr6"))

    def _hsr6_objective_ok(self, q_now: Optional[np.ndarray] = None, manipulators=None, *, term: str = "nbc") -> bool:
        """④ — True when the objective term `term` (`"nbc"` · `"a4"` · `"g1"`) may stay (flag off, or HSR6 = grasp).

        SL6-A A9: with `hsr6_objective_scope = "nbc"` the A4 / G1 goals are never withheld; a request where the
        default scope (`"all"`) would have withheld one is recorded (`hsr6.detail.objective.<term>_kept_by_scope`)
        without counting as a change. Scope `"all"` (default) = the rule as before for every term.

        T67 ② (`Hsr6Flags.objective_window`): also HSR6 = approach with the A6 "grasp moment" window open at `q_now`
        (`_hsr6_objective_window`). Without `q_now` the window cannot be measured and stays closed. The scope and the
        window are refused together at start (`serve_safe.reject_hsr6_flags`, merge 2026-11-03)."""
        if self.hsr6 is None or not self.hsr6.objective:
            return True
        from AG3S.trajopt.hsr6 import OBJECTIVE_WINDOW_PHASE, objective_allowed

        phase = self._hsr6_phase()
        window = None
        if getattr(self.hsr6, "objective_window", False) and phase == OBJECTIVE_WINDOW_PHASE:
            window = self._hsr6_objective_window(q_now, manipulators)
        ok = objective_allowed(phase, window=window)
        if not ok and term != "nbc" and getattr(self, "hsr6_objective_scope", "all") == "nbc":
            self._hsr6_changed("objective", False, {f"{term}_kept_by_scope": True})
            return True
        return ok

    def _hsr6_objective_window(self, q_now: Optional[np.ndarray], manipulators) -> bool:
        """T67 ② — the A6 "grasp moment" window (`_grasp_moment_window`, gate `collision.neighbour_palm_contact_gate`)
        for ④ on an approach request. Record: `summary_json.hsr6.detail.objective.window` (`open`, `gate_mm`, `latch`,
        `hand` · `link` · `site_to_target_mm` when measured, `reason` when closed)."""
        gate = float(self.to_config.collision.neighbour_palm_contact_gate)
        rec: dict[str, Any] = {"open": False, "gate_mm": round(gate * 1000.0, 1),
                               "latch": getattr(self._latch.phase, "value", str(self._latch.phase))}
        if q_now is None:
            rec["reason"] = "no q_now"
        else:
            rec["open"] = self._grasp_moment_window(np.asarray(q_now, np.float64), manipulators, gate, rec) is not None
        if self._last_hsr6:
            self._last_hsr6["detail"].setdefault("objective", {})["window"] = rec
        return bool(rec["open"])

    def _hsr6_changed(self, rule: str, changed: bool, detail: Optional[dict] = None) -> None:
        rec = self._last_hsr6
        if not rec:
            return
        rec["changed"][rule] = bool(rec["changed"].get(rule, False) or changed)
        if detail:
            rec["detail"].setdefault(rule, {}).update(detail)

    def _hsr6_a4_gate(self, anchor, q_now: Optional[np.ndarray] = None, manipulators=None):
        """④ — the A4 close-row goal the existing rule gave this chunk, or None when HSR6 is not grasp (T67 ②: or the
        approach window is closed)."""
        if self._hsr6_objective_ok(q_now, manipulators, term="a4"):
            return anchor
        if isinstance(self._last_grasp_anchor, dict):
            self._last_grasp_anchor.update(active=False, hsr6_withdrawn=True)
        self._hsr6_changed("objective", True, {"a4_withdrawn": True})
        return None

    def _hsr6_target_gate(self, snapshot, constraint_set):
        """③ — in retreat with nothing held, the snapshot with no target permission (the placed target is an
        obstacle for every robot row); otherwise the snapshot as built."""
        from AG3S.trajopt.hsr6 import strip_target_permission, withdraw_target_exemption

        if getattr(constraint_set, "attached", None) is not None or not withdraw_target_exemption(self._hsr6_phase()):
            return snapshot
        snapshot, rec = strip_target_permission(snapshot)
        self._hsr6_changed("target_exempt", rec["changed"], {"stripped": rec["stripped"]})
        return snapshot

    def _hsr6_held_gate(self) -> None:
        """② — the held-object allowance for this request, before AG3S builds the frame: HSR6 ∉ {approach, retreat}
        (labelled) ∧ (finger `blocked` this request ∨ latch HELD) — `hsr6.held_allowance` (fixed AG3S-CORE-EVAL-A6 §3:
        HSR6 = grasp ∧ HELD keeps it)."""
        from AG3S.trajopt.hsr6 import held_allowance

        checks = (((self._last_grasp_record or {}).get("evidence") or {}).get("checks") or {})
        held = self._latch.phase is GraspPhase.HELD
        allowed = held_allowance(self._hsr6_phase(), latch_held=held, blocked=checks.get("blocked") is True)
        set_allow = getattr(self.ag3s, "set_held_allowance", None)
        if callable(set_allow):
            set_allow(allowed)
        if self._last_hsr6:
            self._last_hsr6["detail"].setdefault("held_gate", {}).update(
                allowed=allowed, latch_held=held, blocked=checks.get("blocked"))

    def _hsr6_placement_contact(self, snapshot):
        """⑤ (SL6-H, task SL6 §11 H1) — on this request's final latch state: HSR6 = placement ∧ (latch HELD ∨ (CLOSING ∧
        evidence `closed` ∧ `blocked`)) (`hsr6.placement_contact_ok`) **and** an attached held object in the snapshot →
        the snapshot with `placement_contact` (the optimizer releases the held rows whose nearest surface is beneath the
        held object, `CollisionLinearizer._placement_contact_margin`). Otherwise the snapshot as built. Every call is
        recorded (`hsr6.detail.placement_contact`): `on` (the condition), `attached`, `applied` (= on ∧ attached), and
        after the solve the released rows (`_hsr6_placement_contact_result`). On without an attached object (CLOSING,
        nothing attached yet): nothing changes and the record says so."""
        from AG3S.trajopt.hsr6 import placement_contact_ok, placement_contact_spec

        phase = self._hsr6_phase()
        latch = getattr(self._latch.phase, "value", str(self._latch.phase))
        ev = getattr(self._latch.last_grasp, "evidence", None) or {}
        checks = ev.get("checks") or {}
        lift = bool(getattr(self.hsr6, "placement_contact_lift", False))   # SL10e (off: the call as before)
        on = placement_contact_ok(phase, latch=latch, checks=checks, **({"lift": True} if lift else {}))
        pts = getattr(snapshot, "attached_points", None)
        attached = pts is not None and len(pts) > 0
        applied = bool(on and attached and getattr(snapshot, "esdf", None) is not None)
        rec: dict[str, Any] = {"on": bool(on), "phase": phase, "latch": latch, "closed": checks.get("closed"),
                               "blocked": checks.get("blocked"), "attached": bool(attached), "applied": applied,
                               "n_held_rows": int(len(pts)) if attached else 0,
                               "rows_released": 0, "held_rows_released": 0}
        if lift:   # SL10e -- key only when the flag is on
            from AG3S.trajopt.hsr6 import PLACEMENT_LIFT_RULE

            rec["phase_rule"] = PLACEMENT_LIFT_RULE
        if on and not attached:
            rec["reason"] = "no attached held object: no held rows to release"
        elif on and not applied:
            rec["reason"] = "no field"
        self._last_placement_contact = rec
        if self._last_hsr6:
            self._last_hsr6["detail"]["placement_contact"] = rec
        if not applied:
            return snapshot
        return dataclasses.replace(snapshot, placement_contact=placement_contact_spec())

    def _held_support_contact(self, snapshot, manipulators=None):
        """SL16 HSC (`--held-support-contact`) -- on this request's final latch state: the call is **actually holding** when the
        latch is HELD (including the HELD that `--grasp-opening-rule` sets) or CLOSING with the evidence `closed` ∧ `blocked`
        (the condition of HSR6 ⑤, `hsr6.PLACEMENT_CONTACT_CHECKS`) -- in every HSR6 phase, the phase is not asked. Then the
        snapshot gets `held_support_contact` (the optimizer lets the held rows and the grasping hand's finger / palm rows touch
        the surface beneath them, `CollisionLinearizer._held_support_contact_margin`); otherwise the snapshot as built.
        The hand's rows are the spheres of its fingers (`grasp_links[hand]`) and of its hold link (`hold_links[hand]`, the palm
        incl. the palm shell). The record `self._last_held_support_contact` = {applied, latch, ...}; after the solve the row counts
        of the returned trajectory join it (`_to_block`)."""
        from AG3S.trajopt.hsr6 import PLACEMENT_BENEATH_COS, PLACEMENT_CONTACT_CHECKS

        latch = getattr(self._latch.phase, "value", str(self._latch.phase))
        ev = getattr(self._latch.last_grasp, "evidence", None) or {}
        checks = ev.get("checks") or {}
        holding = bool(latch == "held" or (latch == "closing"
                                           and all(checks.get(k) is True for k in PLACEMENT_CONTACT_CHECKS)))
        rec: dict[str, Any] = {"applied": False, "latch": latch}
        self._last_held_support_contact = rec
        if snapshot is None or not holding:
            if snapshot is not None:
                rec["reason"] = "not holding"
            return snapshot
        hand, parent_link, allowed = self._grasp_hand(manipulators)
        links = {str(parent_link), str(self.hold_links.get(hand, parent_link)), *(str(x) for x in allowed)}
        names = [str(n) for n in getattr(self.constraint_robot_model, "sphere_link_names", ())]
        rows = np.asarray([n in links for n in names], bool)
        if getattr(snapshot, "esdf", None) is None:
            rec["reason"] = "no field"
            return snapshot
        rec.update(applied=True, hand_links=sorted(links), n_hand_spheres=int(rows.sum()),
                   finger_margin_m=float(self.held_support_contact_m))
        return dataclasses.replace(snapshot, held_support_contact={
            "cos_min": PLACEMENT_BENEATH_COS, "footprint_tol_m": None, "hand_rows": rows,
            "finger_margin_m": float(self.held_support_contact_m)})

    def _held_support_contact_record(self, metrics: dict) -> dict[str, Any]:
        """SL16 HSC -- this request's `held_support_contact` record: the gate (`_held_support_contact`) with, when it applied, the
        row counts the returned trajectory's final check reported (`to.metrics.held_support_contact`); zeros when it did not."""
        rec = {"applied": False, "latch": None, **dict(self._last_held_support_contact or {})}
        counts = metrics.get("held_support_contact") if rec["applied"] else None
        rec["held_rows_exempt"] = int((counts or {}).get("held_rows_exempt", 0))
        rec["finger_rows_allowed"] = int((counts or {}).get("finger_rows_allowed", 0))
        rec["n_rows"] = int((counts or {}).get("n_rows", 0))
        return _jsonable(rec)

    def _held_beneath_contact(self, snapshot):
        """SL-GTTO4 F3 (`--held-beneath-contact`) — latch HELD ∧ an attached held object in the snapshot ∧ a field →
        the snapshot with SL6-H's `placement_contact` spec (`hsr6.placement_contact_spec`: the held object's own query
        rows whose nearest surface lies beneath it, inside its xy footprint, cannot bind; hand / finger / arm rows and
        surfaces beside or above keep their margins). Unlike SL6-H the trigger is the grasp latch only (no HSR6 phase:
        SL6-H's classifier said `transport` over the plate, so the rule rarely ran). An already set spec (SL6-H on and
        active) is kept. Record `self._last_held_beneath` (`to.held_beneath_contact`, with the final check's released
        rows)."""
        from AG3S.trajopt.hsr6 import placement_contact_spec

        latch = getattr(self._latch.phase, "value", str(self._latch.phase))
        pts = getattr(snapshot, "attached_points", None)
        attached = pts is not None and len(pts) > 0
        field = getattr(snapshot, "esdf", None) is not None
        applied = bool(latch == "held" and attached and field)
        self._last_held_beneath = {"latch": latch, "attached": bool(attached), "applied": applied,
                                   "n_held_rows": int(len(pts)) if attached else 0}
        if not applied or getattr(snapshot, "placement_contact", None) is not None:
            return snapshot
        spec = placement_contact_spec()
        if self.held_beneath_hand:
            spec = {**spec, "hand_rows": True}     # SL-GTTO7 F3b
        return dataclasses.replace(snapshot, placement_contact=spec)

    def _held_beneath_record(self) -> dict:
        """SL-GTTO4 F3 — this request's `_last_held_beneath` + the final check's released rows (`to.metrics`)."""
        rec = dict(self._last_held_beneath or {})
        if rec.get("applied"):
            result = getattr(self.refiner, "last_result", None)
            rows = (getattr(result, "metrics", None) or {}).get("placement_contact") if result is not None else None
            if isinstance(rows, dict):
                rec["rows_released"] = int(rows.get("rows_released", 0) or 0)
                rec["held_rows_released"] = int(rows.get("held_rows_released", 0) or 0)
                if rows.get("min_clearance_released_m") is not None:
                    rec["min_clearance_released_m"] = round(float(rows["min_clearance_released_m"]), 6)
                if "hand_rows_released" in rows:   # SL-GTTO7 F3b
                    rec["hand_rows_released"] = int(rows["hand_rows_released"])
        return rec

    def _hsr6_placement_contact_result(self) -> None:
        """⑤ — after the solve: the held rows the returned trajectory's final check released
        (`to.metrics.placement_contact`, `sqp._finish`) into the record; `changed` when at least one row was released."""
        rec = self._last_placement_contact
        if not rec.get("applied"):
            self._hsr6_changed("placement_contact", False)
            return
        result = getattr(self.refiner, "last_result", None)
        rows = ((getattr(result, "metrics", None) or {}).get("placement_contact")
                if result is not None else None)
        rows = dict(rows) if isinstance(rows, dict) else None
        rec["final_check"] = rows
        if rows is not None:
            rec["rows_released"] = int(rows.get("rows_released", 0) or 0)
            rec["held_rows_released"] = int(rows.get("held_rows_released", 0) or 0)
            if rows.get("min_clearance_released_m") is not None:
                rec["min_clearance_released_m"] = float(rows["min_clearance_released_m"])
        self._hsr6_changed("placement_contact", rec["rows_released"] > 0)

    def _hsr6_held_gate_result(self) -> None:
        """② — whether this frame's held spheres lost the support lift because of the gate (`AG3S.held_record`)."""
        held = getattr(self.ag3s, "held_record", None)
        frame = ((held or {}).get("body_cover") or {}).get("frame") if isinstance(held, dict) else None
        # the body-cover frame record is rewritten on every frame something is held (`_frame_held_attached`)
        withdrawn = bool(isinstance(frame, dict) and frame.get("hsr6_lift_withdrawn"))
        self._hsr6_changed("held_gate", withdrawn, {"lift_withdrawn": withdrawn} if withdrawn else None)

    def _held_capture_for_scene(self):
        """T43 HM — `AG3S.held_capture_spheres` (where the held object was when the grasp closed)
        for `scene_from_constraint_set`, only with `collision.held_obstacle_margin` or (T43 TA A)
        `horizon.lookahead` on — the tail drops the held object's remnant rows; else None."""
        if not (getattr(self.to_config.collision, "held_obstacle_margin", False)
                or getattr(self.to_config.horizon, "lookahead", "off") != "off"):
            return None
        return getattr(self.ag3s, "held_capture_spheres", None)

    # --- T29: finger joints ---------------------------------------------------------------
    @staticmethod
    def _build_finger_map(constraint_model, filter_model):
        """`FingerJointMap` over the model that has finger parameters, or None (mock models)."""
        for model in (constraint_model, filter_model):
            if model is not None and getattr(model, "param_joint_names", ()):
                from AG3S.ag3s.robot_models.gripper_state import FingerJointMap

                return FingerJointMap(model)
        return None

    def _finger_linearizers(self) -> list:
        out = [self.linearizer]
        optimizer = getattr(self.refiner, "optimizer", None)
        lin = getattr(optimizer, "linearizer", None)
        if lin is not None and lin is not self.linearizer:
            out.append(lin)
        return [x for x in out if getattr(x, "param_names", ())]

    def _hand_index(self, hand: str) -> int:
        """SL5a — the hand's index into `gripper_columns` and into the wire's `[left, right]` gripper
        pairs (`exec_feedback`). Default (no `hands=`): `0 if hand == "left" else 1`, as before."""
        if self._hands is None:
            return 0 if hand == "left" else 1
        return self._hands[str(hand)]

    def _hand_items(self) -> list[tuple[str, int]]:
        """SL5a — `[(hand, index)]` in order. Default: `[("left", 0), ("right", 1)]`, as before."""
        if self._hands is None:
            return [("left", 0), ("right", 1)]
        return list(self._hands.items())

    def _measured_openings(self) -> tuple[dict[str, float], str]:
        """`({hand: norm}, source)` — 촬영 시점 측정 개도 (클라이언트 규약, 1 = 열림).

        1순위는 정책 관측 16D `state` 의 gripper 열 (`self.gripper_columns`, 16D = 7 · 15) 이다 —
        클라이언트 `build_obs` 가 `|qpos| / |RBY1_GRIPPER_OPEN|` 로 쓴 값이고, 같은 요청의 카메라와
        같은 순간에 찍힌다. 없으면 실행 피드백의 `measured_gripper` (같은 식, T18). 둘 다 없으면 빈 dict.
        손과 열은 `_hand_items` (SL5a; 기본 = 왼 · 오른).
        """
        state = self._pending.get("state")
        hands = self._hand_items()
        cols = [self.gripper_columns[i] for _, i in hands]
        if state is not None:
            arr = np.asarray(state, np.float64).reshape(-1)
            if arr.shape[0] > max(cols) and np.all(np.isfinite(arr[cols])):
                return ({h: float(arr[c]) for (h, _), c in zip(hands, cols)},
                        ",".join(f"state[{c}]" for c in cols))
        fb = self._pending.get("exec_feedback") or {}
        if fb.get("available") and fb.get("measured_gripper") is not None:
            mg = np.asarray(fb["measured_gripper"], np.float64).reshape(-1)
            index = [i for _, i in hands]
            if mg.shape[0] > max(index) and np.all(np.isfinite(mg[index])):
                return ({h: float(mg[i]) for h, i in hands},
                        f"exec_feedback.measured_gripper (seq {fb.get('seq')})")
        return {}, "none"

    def _apply_finger_state(self) -> None:
        """손가락 관절 — AG3S 두 모델(촬영 시점 측정값)과 TO 창(스텝별 포락선)에 (T29).

        | 어디 | 값 |
        |---|---|
        | self-filter · 제약 모델의 numeric FK (이번 프레임) | 측정 개도 |
        | TO 창 스텝 0 | 측정 개도 |
        | TO 창 스텝 k ≥ 1 | `max(측정, max(clip(명령[0..k], 0, 1)))` (`gripper_state.opening_envelope`) |

        손가락은 결정 변수가 아니다 — linearizer 의 parameter 이고 Jacobian 은 팔 관절만이다.
        """
        fmap = self._finger_map
        if fmap is None:
            return
        measured, source = self._measured_openings()
        set_fingers = getattr(self.ag3s, "set_finger_joints", None)
        if not measured:
            if callable(set_fingers):
                set_fingers(None, record={"source": "model_default",
                                          "note": "no gripper opening in the request"})
            for lin in self._finger_linearizers():
                lin.set_joint_parameter_path(None)
            self._last_finger = {"source": "model_default",
                                 "note": "no gripper opening in the request (state/feedback)"}
            return
        values = fmap.joint_values(measured)
        record = {"source": source, "opening_norm": dict(measured), "joints": dict(values)}
        if callable(set_fingers):
            set_fingers(values, record=record)
        else:  # AG3S 가 이 메서드를 모르면 모델에 직접
            for model in (getattr(self.ag3s, "robot_model", None), self.constraint_robot_model):
                setter = getattr(model, "set_joint_parameters", None)
                if callable(setter):
                    names = set(getattr(model, "param_joint_names", ()))
                    setter({k: v for k, v in values.items() if k in names})
        chunk = self._pending.get("chunk")
        cols = {h: self.gripper_columns[i] for h, i in self._hand_items()}
        commanded: dict[str, np.ndarray] = {}
        if chunk is not None and len(chunk) and chunk.ndim == 2 and chunk.shape[1] > max(cols.values()):
            commanded = {h: np.asarray(chunk[:, c], np.float64) for h, c in cols.items()}
        path_record: dict[str, Any] = {}
        for lin in self._finger_linearizers():
            default = self.constraint_robot_model.param_vector()
            P, openings = fmap.path(measured, commanded, lin.horizon, default=default)
            # 모델의 parameter 순서와 map 의 순서는 같은 모델에서 왔다 — 다르면 여기서 죽는다.
            if tuple(lin.param_names) != tuple(fmap.param_joint_names):
                raise ValueError(f"finger parameter order differs: linearizer {lin.param_names} "
                                 f"vs map {fmap.param_joint_names}")
            lin.set_joint_parameter_path(P)
            path_record = {"horizon": int(lin.horizon),
                           "opening_norm": {h: [round(float(x), 4) for x in v]
                                            for h, v in openings.items()},
                           "commanded_available": bool(commanded)}
        self._last_finger = {**record, "model": "envelope(measured, running max of clip(cmd,0,1))",
                             "plan": path_record,
                             "convention": fmap.convention.record()}

    def _execution_path(self, q_now: np.ndarray) -> Optional[np.ndarray]:
        """`(K, nq)` — 정책 reference 청크의 실행 창을 전체 로봇 상태 벡터로 (T21b, T26 §6).

        refiner 는 `scene_fn` 을 reference 보다 먼저 부르지만, 청크 자체는 `infer` 가 이미 받아
        `_pending["chunk"]` 에 두었다. 자유 관절은 청크 열에서(`ChunkLayout.chunk_to_trajectory`),
        나머지(토르소 등)는 `q_now` 에서 채운다 — linearizer 가 FK 에 넣는 것과 같은 `full_q` 다.
        청크나 자세가 모양이 맞지 않으면 넘기지 않고(AG3S 는 `q_now` 창으로 물러난다) 이유를 남긴다.
        """
        chunk = self._pending.get("chunk")
        K = int(self.to_config.horizon.execution_length)
        self._last_execution_path = {"rows": 0, "source": None, "note": None}
        if chunk is None or not len(chunk):
            self._last_execution_path["note"] = "no reference chunk"
            return None
        if q_now.shape[0] != self.layout.nq_model:
            self._last_execution_path["note"] = (
                f"q_now has {q_now.shape[0]} entries, layout expects {self.layout.nq_model}")
            return None
        try:
            traj = self.layout.chunk_to_trajectory(np.asarray(chunk, np.float64))[:, :K]
            path = self.layout.full_q(traj, q_now).T
        except ValueError as exc:
            self._last_execution_path["note"] = f"{type(exc).__name__}: {exc}"
            return None
        self._last_execution_path = {"rows": int(path.shape[0]), "source": "reference",
                                     "execution_length": K, "note": None}
        return path

    def _run_latch(self, constraint_set, observations, manipulators) -> None:
        """잠금을 한 프레임 돌리고, 그것이 말할 때만 `attach`/`detach` 를 부른다.

        **판단과 호출이 여기서 만난다.** 잠금은 씬을 보지 않고 이름·점수·그리퍼만 보며,
        AG3S 는 파지 성공을 판정하지 않는다. 그 둘 사이를 잇는 것이 이 메서드다.

        예외를 삼키지 않는다 — 잠금이 조용히 죽으면 쥔 물체가 optimizer 에서 사라지고, 그것이
        E3(쥔 물체가 optimizer 에 도달하지 않는다)가 만들던 바로 그 구멍이다.
        """
        target = getattr(constraint_set, "target", None)
        label = self._identity.label(getattr(target, "centroid", None))
        if target is not None and label is not None and label == self._latch.manipulated:
            # 잠긴 이름이 지금도 target 으로 나온다 — attach 가 쓸 기하를 갱신해 둔다.
            self._latched_target = target

        hand = (manipulators or ["left"])[0]
        parent_link, allowed = self.grasp_links.get(
            str(hand), self.grasp_links.get("left", ("ee_finger_l1", ())))
        gripper = self._latch_gripper_signal(str(hand))

        placed = False
        # evidence 모드에서는 성공 판정도 `_advance_grasp` 가 (측정 개도와 함께) 본다 — 여기서
        # 다시 부르지 않는다.
        if self.placed_fn is not None and self._latch.holding and not self._latch.evidence:
            placed = bool(self.placed_fn(self._pending.get("scene", {}), constraint_set))

        # T26: 목적지는 AG3S 가 등록(또는 주입받은) destination 이다. 잠금에는 그 이름만 준다.
        destination = getattr(self.ag3s, "destination", None)
        self._latch.set_destination(None if destination is None else destination.label)
        self._destination_points = (None if destination is None
                                    else np.asarray(destination.points, np.float64))

        metrics = getattr(target, "metrics", {}) or {}
        event = self._latch.update(
            label=label,
            score=float(getattr(target, "confidence", 0.0) or 0.0),
            runner_up=float(metrics.get("runner_up_score", 0.0) or 0.0),
            gripper=gripper,
            placed=placed,
        )

        # **evidence 모드(T22 기본)에서는 `update` 가 attach/detach 를 내지 않는다** — 그 판단은
        # 제약을 짓기 전에 `_advance_grasp` 가 했다. 아래는 `legacy_gripper_attach=True` 의 옛 경로다.
        if event.attach and self._latched_target is not None:
            from AG3S.ag3s.constraints.attached import AttachRejected

            q = np.asarray(
                max(observations, key=lambda o: o.timestamp).robot_state, np.float64)
            try:
                self.ag3s.attach(self._latched_target, robot_state=q, parent_link=parent_link,
                                 allowed_contact_links=allowed, label="manipulated",
                                 reach=self._latch.config.reach,
                                 hold_link=self.hold_links.get(str(hand), parent_link))
                self._grasp_state_version += 1
                self._last_grasp_record.update({
                    "mode": "legacy_gripper", "transition": True,
                    "note": f"legacy: {event.note} (제약은 이 프레임 뒤에 붙는다)"})
            except AttachRejected as exc:
                ev = self._latch.revert_attach(exc.reason)
                self._last_grasp_record.update({
                    "mode": "legacy_gripper", "transition": True, "note": ev.note,
                    "rejected": exc.record()})
        elif event.detach:
            self.ag3s.detach()
            self._grasp_state_version += 1
            # T26: 목적지는 AG3S 의 것이고 에피소드 동안 남는다 (여기서 지우지 않는다).
            if not self._latch.evidence:
                self._last_grasp_record.update({
                    "mode": "legacy_gripper", "transition": True,
                    "note": f"legacy: {event.note}"})

        # (T26 전: "잠금이 목적지를 확정했고 지금 target 이 그것이면 그 점구름" — T26 뒤 target 은
        # 파지 뒤에도 사과이므로 그 길은 목적지를 영영 못 잡거나 사과를 목적지로 잡는다. 위에서
        # AG3S 의 destination 을 읽는 것으로 바꿨다.)

    def _grasp_contact(self, constraint_set) -> Optional[dict]:
        """V11AB-pb4 / pb5 — `SceneSnapshot.grasp_contact` from the latch, or None when both rules are off.

        The authorized links are the ones the constraints were built with (`_authorized_links`, the clearance policy's
        contact links: palm + fingers), the same set the verdict classifies with — not the latch's grasp links (the
        fingers only, which left the palm out in the first pb4/pb5 runs, commit 38722284)."""
        if (not self.held_hand_exempt and self.grasp_zone_allowance is None and not self.closing_hand_exempt
                and not self.grasp_zone_release):
            return None
        names = list(getattr(self.constraint_robot_model, "sphere_link_names", ()) or ())
        allowed = set(self._authorized_links(constraint_set))
        manip = getattr(self.ag3s, "manipulated", None)
        centroid = None if manip is None or getattr(manip, "centroid", None) is None else np.asarray(manip.centroid, np.float64)
        out = {"latch": getattr(self._latch.phase, "value", str(self._latch.phase)),
               "authorized": np.asarray([n in allowed for n in names], bool),
               "held_exempt": bool(self.held_hand_exempt),
               "zone_allowance": None if self.grasp_zone_allowance is None else float(self.grasp_zone_allowance),
               "zone_radius": float(self.grasp_zone_radius), "centroid": centroid}
        if self.closing_hand_exempt:
            out["closing_exempt"] = self.closing_exempt_now()
        if getattr(self, "progress_release_off", False) and getattr(self._latch, "_rule_released", False):
            out["released"] = True   # SL-AUD8 (off: no key): the opening rule released and nothing is being grasped again
        if self.grasp_zone_release:   # SL-GTTO5 F4 (off: no key)
            out["zone_release"] = True
            keep_tol = getattr(self, "grasp_zone_keep_palm_obstacles", None)
            if keep_tol is not None:   # SL-SOTA13 (off: no key) — the palm = the hold links (the fingers stay released)
                palms = set(dict(getattr(self, "hold_links", None) or {}).values())
                out["zone_keep_palm_obstacles"] = {"links": np.asarray([n in palms for n in names], bool),
                                                   "surface_tol": float(keep_tol),
                                                   "row_margin": float(getattr(self, "grasp_zone_keep_palm_row_margin", 0.0) or 0.0)}
                keep_steps = getattr(self, "grasp_zone_keep_palm_steps", None)
                if keep_steps is not None:   # SL-SOTA14 (off: no key)
                    out["zone_keep_palm_obstacles"]["steps"] = int(keep_steps)
        return out

    #: V11AB-pb7: the latch checks that together say "the fingers closed and stopped on something".
    CLOSING_EXEMPT_CHECKS = ("closed", "not_empty", "blocked")

    def closing_exempt_now(self) -> bool:
        """V11AB-pb7 — this call's latch state is CLOSING and its evidence has `CLOSING_EXEMPT_CHECKS` all true."""
        if self._latch.phase is not GraspPhase.CLOSING:
            return False
        ev = getattr(self._latch.last_grasp, "evidence", None) or {}
        checks = ev.get("checks") or {}
        return all(checks.get(k) is True for k in self.CLOSING_EXEMPT_CHECKS)

    def set_latch_options(self, **changes) -> None:
        """Replace fields of the grasp latch's `LatchConfig` (V11AB-pb6 CLI switches; call before the first request)."""
        import dataclasses as _dc

        cfg = _dc.replace(self._latch.config, **changes)
        self._latch.config = cfg
        self._latch._manipulated._cfg = cfg
        self._latch._destination._cfg = cfg

    #: V11AB-pb4: latch state -> V11AB contact phase rule (`latch_phase`).
    LATCH_CONTACT_PHASE = {GraspPhase.LATCHED: "pre_grasp", GraspPhase.CLOSING: "grasp", GraspPhase.HELD: "grasp"}

    def _contact_phase(self, requested: str) -> str:
        """The phase AG3S builds contact margins with. V11AB: the request's. pb4 (`latch_phase`): from the latch."""
        phase = requested
        if self.latch_phase:
            phase = self.LATCH_CONTACT_PHASE.get(self._latch.phase, requested)
        self._last_contact_phase = {"requested": str(requested), "applied": str(phase),
                                    "source": "latch" if (self.latch_phase and phase != requested) else "request",
                                    "latch": getattr(self._latch.phase, "value", str(self._latch.phase))}
        return phase
    def _held_3d_target_centre(self) -> Optional[np.ndarray]:
        """IFG-S2SERVE — the 3D held rule's target centre: the **previous request's** grounded target centroid
        (`_last_constraint_set.target`). The attach decision runs before this request's grounding, so this lags one
        request behind the offline same-frame definition. None (no target that frame) → gripper condition only.
        (Lead decision 2026-10-19: not `ag3s.manipulated.centroid` — the last observed geometry can stay near the
        hand after a slip / loss.)"""
        target = getattr(self._last_constraint_set, "target", None)
        centroid = getattr(target, "centroid", None)
        return None if centroid is None else np.asarray(centroid, np.float64).reshape(3)

    def _grasp_hand(self, manipulators) -> tuple[str, str, Any]:
        hand = str((manipulators or ["left"])[0])
        parent_link, allowed = self.grasp_links.get(
            hand, self.grasp_links.get("left", ("ee_finger_l1", ())))
        return hand, parent_link, allowed

    # T46g — begin
    def _hand_relative_reach(self, model, q, parent_link: str, hand: str, manip,
                             observed: Optional[float]) -> dict[str, Any]:
        """SL5b — reach of an **unobserved** manipulated object, carried with the hand (flag on only).

        The manipulated centroid stays where the object was last seen while it is occluded
        (`TargetConfirm`, T20); lifted in the closing hand it is then 128–372 mm from the finger
        (SL5b) and `reach` refuses the grasp. Here the centroid rides the hold link (the palm the
        attach snapshot rides, T32 H2) from the state of the frame it was observed in
        (`AG3S.manipulated_seen_state`) to `q`:

            c_now = T_hold(q) · T_hold(q_seen)⁻¹ · c_seen,   reach = |c_now − origin_parent(q)|

        The palm, not the finger: finger joints are model parameters set to **this** frame's
        opening (T29), so a finger pose at `q_seen` would mix two openings; the palm does not move
        with them. Returns `{source: observed|hand_relative, reach_m, observed_reach_m, reason, ...}`;
        `observed` (reach unchanged) when the object is visible or the observation state is unknown.
        """
        from AG3S.ag3s.constraints.attached import _link_pose_numeric, carried_point, parent_reach

        hold = self.hold_links.get(hand, parent_link)
        out: dict[str, Any] = {
            "source": "observed", "observed_reach_m": observed, "reach_m": None, "reason": None,
            "carry_link": hold, "seen_frame": None,
            "last_seen_frame": None if manip is None else int(manip.last_seen_frame),
            "hand_shift_since_seen_mm": None, "centroid_carried_m": None,
            "q_seen": None, "centroid_now": None}
        if manip is None:
            out["reason"] = "no_manipulated_object"
            return out
        kept_fn = getattr(self.ag3s, "manipulated_kept_this_frame", None)
        kept = bool(kept_fn()) if callable(kept_fn) else False
        kept_on = bool(getattr(getattr(getattr(self.ag3s, "config", None), "clustering", None),
                               "latch_reach_kept_unseen", False))
        if kept_on:
            out["kept_geometry"] = kept   # IFG-HSR: recorded only with the flag (T46g record as is otherwise)
        if str(manip.state) == "visible" and not kept:
            # IFG-HSR: a closing-kept geometry (flag `latch_reach_kept_unseen`) is not an observation.
            out["reason"] = "visible"
            return out
        seen_fn = getattr(self.ag3s, "manipulated_seen_state", None)
        seen = seen_fn() if callable(seen_fn) else None
        if seen is None:
            out["reason"] = "seen_state_unknown"
            return out
        frame, q_seen = int(seen[0]), np.asarray(seen[1], np.float64).reshape(-1)
        out["seen_frame"] = frame
        if self._carry_from_closing():
            # IFG-HSR2: the object does not ride the hand before the fingers close — start the carry at the
            # closing start when the pin is older (the pose between the pin and the closing is the approach).
            cs = self._closing_start
            out["carry_start"] = "seen"
            out["closing_start_frame"] = None if cs is None else int(cs[0])
            if cs is not None and int(cs[0]) > frame and len(cs[1]) == len(q_seen):
                frame, q_seen = int(cs[0]), np.asarray(cs[1], np.float64).reshape(-1)
                out["carry_start"] = "closing_start"
            out["carry_frame"] = frame
            if cs is None and self.latch_carry_closing_only:
                # RBY1-REAL RCC: no CLOSING yet in this attempt -> the object has not ridden the hand; observed reach.
                out["reason"] = "before_closing"
                return out
        if q_seen.shape[0] != q.shape[0]:
            out["reason"] = f"seen_state_length {q_seen.shape[0]} != {q.shape[0]}"
            return out
        try:
            c_now = carried_point(model, q_seen, q, hold, manip.centroid)
            r = parent_reach(model, q, parent_link, c_now)
            shift = float(np.linalg.norm(_link_pose_numeric(model, q, hold)[:3, 3]
                                         - _link_pose_numeric(model, q_seen, hold)[:3, 3]))
        except Exception as exc:  # noqa: BLE001 — FK 실패는 옮길 수 없다는 뜻, 관측 reach 그대로
            out["reason"] = f"{type(exc).__name__}: {exc}"
            return out
        out.update(source="hand_relative", reach_m=float(r), q_seen=q_seen, centroid_now=c_now,
                   centroid_carried_m=[round(float(v), 5) for v in c_now],
                   hand_shift_since_seen_mm=round(shift * 1000.0, 2))
        return out
    # T46g — end

    def _carry_from_closing(self) -> bool:
        """IFG-HSR2 — `clustering.latch_carry_from_closing` (False when there is no AG3S config)."""
        return bool(getattr(getattr(getattr(self.ag3s, "config", None), "clustering", None),
                            "latch_carry_from_closing", False))

    def _advance_grasp(self, observations, manipulators) -> None:
        """**제약을 짓기 전에** 파지 상태를 갱신하고, 잠금이 말할 때만 `attach`/`detach` 를 부른다 (T22).

        입력은 셋이고 **계획 청크는 없다**:

        * 직전 청크의 실행 피드백 (T18) — 실제로 적용된 gripper 명령, 촬영 시점 측정 개도.
          피드백이 없으면(옛 클라이언트) 상태를 바꾸지 않고 이유를 남긴다.
        * 조작 대상 (T20 `AG3S.manipulated`) — id · 상태 · 마지막 관측 기하. **이번 프레임의
          grounding 은 아직 안 돌았으므로 직전 프레임까지의 것이다.** 파지 순간 물체는 테이블
          위에 있거나 손가락 사이라 한 청크 동안 거의 안 움직인다 — 그 가정을 `alignment` 에 남긴다.
        * 지금 자세 (촬영 시점 중 최신) — parent link 원점 ↔ 조작 대상 centroid 거리 = reach.

        `AG3S.attach` 가 reach 로 거절하면 잠금을 닫힘 시도로 되돌린다 (`revert_attach`).
        """
        if self._pending.get("grasp_observed"):
            return                      # 같은 요청에서 두 번 세지 않는다 (`would_violate` 등)
        self._pending["grasp_observed"] = True
        from AG3S.ag3s.constraints.attached import (
            AttachRejected,
            _link_pose_numeric,
            parent_reach,
        )

        hand, parent_link, allowed = self._grasp_hand(manipulators)
        cfg = self._latch.config
        signal = grasp_signal_from_feedback(
            self._pending.get("exec_feedback"), self._hand_index(hand),
            cfg.gripper_closed_below)
        newest = max(observations, key=lambda o: o.timestamp)
        q = np.asarray(newest.robot_state, np.float64)
        manip = getattr(self.ag3s, "manipulated", None)
        usable = bool(manip is not None and getattr(manip, "usable", False))

        model = self.constraint_robot_model
        reach = None
        alignment: dict[str, Any] = {
            "q_stamp": float(newest.timestamp),
            "pipeline_frame": int(getattr(self.ag3s, "frame_index", -1)),
            "geometry_frame": None if manip is None else int(manip.last_seen_frame),
            "geometry_time": None if manip is None else manip.last_seen_time,
            "geometry_age_frames": None if manip is None else int(manip.age_frames),
            "hand_shift_mm": None,
        }
        reach_context = None
        q_reach = None
        if manip is not None:
            try:
                q_reach = q
                if getattr(self.ag3s, "reach_at_capture", False):
                    # V11AB-pb1: reach at the pose the manipulated geometry was observed with
                    # (`AG3S.reach_at_capture`); the hand-now distance is kept in the record.
                    q_cap = self.ag3s.capture_state(int(manip.last_seen_frame))
                    alignment["reach_now_mm"] = round(parent_reach(model, q, parent_link, manip.centroid) * 1000.0, 2)
                    if q_cap is not None and len(q_cap) == len(q):
                        q_reach = q_cap
                        alignment["reach_state"] = f"capture frame {int(manip.last_seen_frame)}"
                    else:
                        alignment["reach_state"] = "now (no capture state kept)"
                reach = parent_reach(model, q_reach, parent_link, manip.centroid)
                if cfg.reach_sticky:
                    # V11AB-pb6 — what this reach was measured against (kept with the latch's sticky pass).
                    reach_context = {"geometry_frame": alignment["geometry_frame"],
                                     "reach_state": alignment.get("reach_state", "now")}
                if self._last_q_now is not None and len(self._last_q_now) == len(q):
                    # 직전 요청 이후 parent link 원점이 움직인 거리 — 조작 대상 기하(직전 프레임
                    # 관측)와 지금 자세 사이의 시점 차이가 얼마나 비싼가.
                    origin_now = _link_pose_numeric(model, q, parent_link)[:3, 3]
                    alignment["hand_shift_mm"] = round(parent_reach(
                        model, self._last_q_now, parent_link, origin_now) * 1000.0, 2)
            except Exception as exc:  # noqa: BLE001 — FK 실패는 "reach 모름" 이다, 파지 확인 불가
                alignment["reach_error"] = f"{type(exc).__name__}: {exc}"
                reach = None
        # T46g — begin
        # SL5b: flag 가 켜졌고 조작 대상이 이번에 관측되지 않았으면, reach 는 마지막 관측 centroid 를 손과
        # 함께 지금 자세로 옮긴 점에서 잰다. 관측됐거나 옮길 수 없으면 (관측 frame 의 자세를 모름) 위의
        # 값 그대로다 (fail-closed: stale reach 는 거절 쪽이다). 꺼지면 아무것도 하지 않는다.
        reach_carry = None
        if cfg.reach_hand_relative:
            reach_carry = self._hand_relative_reach(model, q, parent_link, hand, manip, reach)
            if reach_carry["source"] == "hand_relative":
                reach = reach_carry["reach_m"]
        # T46g — end

        placed = False
        if (self.placed_fn is not None and self._latch.holding
                and self._last_constraint_set is not None):
            # 직전 프레임의 제약 집합으로 판정한다 — 이번 것은 아직 없다. 측정 개도가 열렸을 때만
            # 쓰인다 (`observe_grasp`).
            placed = bool(self.placed_fn(self._pending.get("scene", {}),
                                         self._last_constraint_set))

        phase_before = self._latch.phase
        # T34 J2: 쥔 동안 직전 프레임에 조작 대상이 관측됐으면 쥔 구와 비교한 측정 (없으면 None).
        held_observation = None
        if self._latch.holding:
            held_fn = getattr(self.ag3s, "held_observation", None)
            held_observation = held_fn() if callable(held_fn) else None
        # IFG-S2SERVE — the 3D held rule, ANDed into the attach checks (off: no kwarg, the call as before).
        held3d = None
        if self.held_3d is not None:
            openings, _ = self._measured_openings()
            held3d = self.held_3d.evaluate(
                state16=self._pending.get("state"), gripper_columns=self.gripper_columns,
                robot_state=q, openings=openings, target_centre=self._held_3d_target_centre())
        event = self._latch.observe_grasp(
            signal, reach_m=reach,
            manipulated_id=None if manip is None else int(manip.id),
            manipulated_state=None if manip is None else str(manip.state),
            placed=placed, held_observation=held_observation,
            **({"reach_context": reach_context} if cfg.reach_sticky else {}),   # V11AB-pb6 (off: no kwarg)
            **({} if held3d is None else {"extra_checks": {"held_3d": held3d["held_3d"]}}),
            # AG3S-CORE-EVAL-HSR6 ① — only with the flag (off: no kwarg, the call as before).
            **({"attach_assist": {"phase": self._hsr6_phase()}}
               if self.hsr6 is not None and self.hsr6.attach_assist else {}),
            # T82 — the closing release, only with --hsr5 (off: no kwarg, the call as before).
            **({"closing_release": {"stage": self._hsr5_stage(), "frames": int(self.hsr5.release_frames)}}
               if self.hsr5 is not None else {}))
        if self.hsr5 is not None and "closing_release" in (event.evidence or {}):
            self._hsr5_source("closing_release")
        if cfg.opening_rule_reach_sticky:
            # SL-SOTA11 — the geometry whose reach passed in this closing attempt, with the pose it was observed with. The
            # close seed may re-ground the target once the hand lifts (E1a t0 e11: bowl -> ramekin on the next frame), so
            # the attach that the latch's pass decides snapshots THIS geometry, not the latest one.
            st = (event.evidence or {}).get("reach_sticky")
            if st is None:                       # no closing attempt with a closed command: nothing carries over
                self._rs_pass_geometry = None
            elif st.get("now") and usable and q_reach is not None:
                self._rs_pass_geometry = {"geometry": manip.geometry, "state": np.array(q_reach, np.float64),
                                          "id": int(manip.id), "frame": alignment.get("geometry_frame")}
        oracle_rec = None
        if self.oracle_latch:   # SL14 (off: this block does not exist for the call)
            event, oracle_rec = self._oracle_latch_pre(event, phase_before, signal.opening)
        if self._carry_from_closing():
            # IFG-HSR2: remember the request this grasp attempt entered CLOSING on; forget it when the latch
            # leaves CLOSING / HELD (opened, revoked, placed) — a new attempt starts a new carry.
            if self._latch.phase in (GraspPhase.CLOSING, GraspPhase.HELD):
                if self._closing_start is None:
                    self._closing_start = (int(getattr(self.ag3s, "frame_index", -1)), q.copy())
            else:
                self._closing_start = None
        rejected = None
        revoked = None
        assisted = bool(((event.evidence or {}).get("attach_assist") or {}).get("assisted"))
        # RBY1-REAL RCV: the real-carry volume is already on the palm -> the latch's HELD keeps it (no perception snapshot).
        rc_keep = bool(event.attach and self.real_carry is not None and self._rc_state["attached"]
                       and getattr(self.ag3s, "attached", None) is not None)
        if event.attach and not rc_keep:
            try:
                if not usable:
                    raise AttachRejected("manipulated object has no usable geometry",
                                         parent_link=parent_link)
                # V11AB-pb6: the latch's sticky reach pass is AG3S's reach gate too (`AG3S.attach(reach_sticky=)`).
                sticky = (event.evidence or {}).get("reach_sticky") if cfg.reach_sticky else None
                # T46g — begin
                # hand-relative reach 로 통과했으면 마지막 관문도 같은 점을 재고, 스냅샷은 그 centroid 를
                # 관측한 frame 의 자세로 짓는다 (T32 H2 의 `_state_by_frame` 은 16 frame 만 남는다).
                carry = {}
                if reach_carry is not None and reach_carry["source"] == "hand_relative":
                    carry = {"geometry_state": reach_carry["q_seen"],
                             "reach_centroid": reach_carry["centroid_now"]}
                # T46g — end
                attach_geometry = manip.geometry
                kept = getattr(self, "_rs_pass_geometry", None) if cfg.opening_rule_reach_sticky else None
                if (kept is not None and sticky and sticky.get("used") and sticky.get("same_object")
                        and kept["id"] == int(manip.id)):   # SL-SOTA11 (off / not used: the latest geometry, as before)
                    attach_geometry = kept["geometry"]
                    carry = {**carry, "geometry_state": kept["state"]}
                    event.evidence["reach_sticky"]["attach_geometry_frame"] = kept["frame"]
                self.ag3s.attach(attach_geometry, robot_state=q, parent_link=parent_link,
                                 allowed_contact_links=allowed, label="manipulated",
                                 reach=cfg.reach,
                                 hold_link=self.hold_links.get(hand, parent_link),
                                 **({"reach_sticky": sticky} if sticky and sticky.get("same_object") else {}),
                                 **carry)  # T46g
                self._grasp_state_version += 1
            except AttachRejected as exc:
                rejected = exc.record()
                event = self._latch.revert_attach(exc.reason)
            if assisted:
                # AG3S-CORE-EVAL-HSR6 ① — the strong rule would not have attached on this request.
                self._hsr6_changed("attach_assist", rejected is None,
                                   {"assisted_attach": rejected is None,
                                    "rejected_by_ag3s": None if rejected is None else rejected.get("reason")})
        elif event.detach:
            self.ag3s.detach()
            self._grasp_state_version += 1
            self._rc_state["attached"] = False   # RBY1-REAL RCV: whatever was attached is gone
            # T26: 목적지는 AG3S 의 것이고 에피소드 동안 남는다 (여기서 지우지 않는다).
            if event.revoked:
                # T34 J2: 거짓 attach 회수. 조작 대상은 쥔 구가 아니라 다시 **자기 anchor**(마지막으로
                # 관측된 기하)로 대표된다 — detach 로 쥔 구가 빠지고, 잠금이 LATCHED 라 아래
                # `set_grasp_active(False)` 가 동결을 푼다. 기록에는 그 anchor 를 남긴다.
                revoked = {"reasons": list(((event.evidence or {}).get("revoke") or {})
                                           .get("reasons") or ()),
                           "held_observation": held_observation,
                           "anchor": None if manip is None else getattr(manip, "anchor", None)}
                print(f"[safe_policy] attach_revoked: {event.note}")
            elif event.slipped:
                # T43 Z3: 닫힌 채 손에서 빠졌다 — 열림 놓기와 같은 PLACED 뒤처리 (아래 기록 · 다음 줄들).
                print(f"[safe_policy] held_slip: {event.note}")

        if oracle_rec is not None and oracle_rec.get("held") is not None:   # SL14
            self._oracle_latch_post(oracle_rec, manip=manip, q=q, parent_link=parent_link, allowed=allowed, hand=hand,
                                    opening=signal.opening, reach=reach)
        self._last_grasp_record = {
            "mode": "evidence",
            "hand": hand,
            "parent_link": parent_link,
            "hold_link": self.hold_links.get(hand, parent_link),
            "state": self._latch.phase.value,
            "state_before": phase_before.value,
            "transition": bool(event.attach or event.detach or rejected is not None
                               or self._latch.phase is not phase_before),
            "attach": bool(event.attach),
            "detach": bool(event.detach),
            "rejected": rejected,
            # T34 J2: `{reasons, held_observation, anchor}` when this detach revoked a false attach.
            "attach_revoked": revoked,
            "note": event.note,
            "evidence": dict(event.evidence or {}),
            "alignment": alignment,
        }
        if oracle_rec is not None:
            self._last_grasp_record["oracle"] = oracle_rec   # SL14 — {held, overrode, evidence_state, ...}, only with --oracle-latch
        if cfg.placed_rearm:
            # SL14 `--placed-rearm` — key only with the flag: True on the request the latch left PLACED for SEARCHING.
            self._last_grasp_record["rearm"] = bool((event.evidence or {}).get("rearm"))
        if cfg.opening_rule:
            # SL14 `--grasp-opening-rule` -- key only with the flag: {applied, decision, opening, last_command, reach_mm}.
            self._last_grasp_record["opening_rule"] = dict(
                (event.evidence or {}).get("opening_rule")
                or {"applied": False, "decision": None, "opening": signal.opening, "last_command": None, "reach_mm": None})
        if cfg.slip_detach:
            # T43 Z3 — flag 가 켜졌을 때만 싣는다 (꺼지면 기록이 Z3 전과 같다). 근거는 `evidence.slip`.
            self._last_grasp_record["held_slip"] = bool(event.slipped)
        if held3d is not None:
            # IFG-S2SERVE — flag 가 켜졌을 때만 (hand_d · held_3d · held_gripper; attach 판정에 쓴 값은 checks.held_3d).
            self._last_grasp_record["held_3d"] = held3d
        # T46g — begin
        if reach_carry is not None:
            # flag 가 켜졌을 때만 싣는다 (꺼지면 기록이 T46g 전과 같다). `reach_mm` 은 latch 가 쓴 값이다.
            ev = self._last_grasp_record["evidence"]
            ev["reach_source"] = reach_carry["source"]
            ev["reach_observed_mm"] = (None if reach_carry["observed_reach_m"] is None
                                       else round(float(reach_carry["observed_reach_m"]) * 1000.0, 2))
            ev["reach_hand_relative_mm"] = (None if reach_carry["reach_m"] is None
                                            else round(float(reach_carry["reach_m"]) * 1000.0, 2))
            ev["reach_carry"] = {k: reach_carry[k] for k in (
                "reason", "carry_link", "seen_frame", "last_seen_frame",
                "hand_shift_since_seen_mm", "centroid_carried_m") + (
                ("kept_geometry",) if "kept_geometry" in reach_carry else ()) + tuple(
                k for k in ("carry_start", "closing_start_frame", "carry_frame") if k in reach_carry)}  # IFG-HSR2
        # T46g — end
        # T43 T (측정만): 손끝 중점 ↔ AG3S target centroid. 판단에 쓰지 않는다 — 기록 키 하나.
        if manip is not None:
            try:
                fingers = tuple(f for f in allowed if f != self.hold_links.get(hand, parent_link))
                col = self.gripper_columns[self._hand_index(hand)]
                self._last_grasp_record["tip_alignment"] = {
                    "definition": TIP_ALIGNMENT_DEFINITION,
                    "manipulated_id": int(manip.id), "manipulated_state": str(manip.state),
                    **fingertip_alignment(
                        model, q, fingers, self.hold_links.get(hand, parent_link),
                        manip.centroid, chunk=self._pending.get("chunk"), layout=self.layout,
                        gripper_column=col, closed_below=float(cfg.gripper_closed_below))}
            except Exception as exc:  # noqa: BLE001 — 측정이 판정을 죽이지 않는다
                self._last_grasp_record["tip_alignment"] = {
                    "error": f"{type(exc).__name__}: {exc}"}
        if self.real_carry is not None:   # RBY1-REAL RCV (off: this block does not exist for the call)
            rc_rec = self._real_carry_step(q, signal, hand, parent_link, allowed)
            rc_rec["latch_attach_kept_volume"] = rc_keep
            self._last_grasp_record["real_carry"] = rc_rec
        if self._last_grasp_record["transition"]:
            print(f"[safe_policy] grasp {phase_before.value} -> {self._latch.phase.value}: "
                  f"{event.note}")

    # --- SL14 `--oracle-latch` ------------------------------------------------------------------------------------
    def _oracle_request(self) -> Optional[dict]:
        """The request's ``ag3s/oracle_grasp`` = ``{"held": bool, "target_body": str}``, or None when the client sent none."""
        og = (self._pending.get("scene") or {}).get(wire.ORACLE_GRASP)
        if not isinstance(og, dict) or "held" not in og:
            return None
        return {"held": bool(og["held"]), "target_body": None if og.get("target_body") is None else str(og["target_body"])}

    def _oracle_latch_pre(self, event, phase_before, opening):
        """After the evidence latch updated: while the latch was HELD, the evidence's own revoke / slip / placed detach is
        void when the oracle still says held (the latch returns to HELD, ``ag3s`` is never told to detach). The record
        ``{held, overrode, evidence_state}`` is completed by :meth:`_oracle_latch_post`."""
        req = self._oracle_request()
        rec = {"held": None if req is None else req["held"], "overrode": None,
               "evidence_state": self._latch.phase.value, "evidence_attach": bool(event.attach),
               "evidence_detach": bool(event.detach),
               "target_body": None if req is None else req["target_body"]}
        if req is None:
            rec["error"] = "the request carries no ag3s/oracle_grasp (the evidence latch ran alone)"
            return event, rec
        if req["held"] and phase_before is GraspPhase.HELD and event.detach:
            self._latch.force_hold(opening)
            event = dataclasses.replace(
                event, phase=GraspPhase.HELD, attach=False, detach=False, revoked=False, slipped=False,
                note=event.note + " [oracle-latch: 정답은 아직 쥠 — detach 취소]")
            rec["suppressed_detach"] = True
        return event, rec

    def _oracle_latch_post(self, rec, *, manip, q, parent_link, allowed, hand, opening, reach) -> None:
        """Make the latch (and ``ag3s``' attached object) agree with the oracle: held and not HELD -> attach; not held and HELD ->
        detach and SEARCHING; not held and PLACED -> SEARCHING (a new grasp is allowed)."""
        from AG3S.ag3s.constraints.attached import AttachRejected

        held = bool(rec["held"])
        if held and not self._latch.holding:
            geom, source = None, None
            if manip is not None and getattr(manip, "usable", False) and getattr(manip, "geometry", None) is not None:
                geom, source = manip.geometry, "manipulated"
            elif self._latched_target is not None:
                geom, source = self._latched_target, "latched_target"
            elif getattr(getattr(self, "_last_constraint_set", None), "target", None) is not None:
                geom, source = self._last_constraint_set.target, "attention_target"
            if geom is None:
                rec["attach_failed"] = "no geometry candidate (no manipulated object, latched target or attention target)"
                return
            try:
                # reach=None: the oracle says the object is between the fingers, the reach gate is not asked again
                self.ag3s.attach(geom, robot_state=q, parent_link=parent_link, allowed_contact_links=allowed,
                                 label="manipulated", reach=None, hold_link=self.hold_links.get(hand, parent_link))
            except AttachRejected as exc:
                rec["attach_failed"] = exc.record()
                return
            self._grasp_state_version += 1
            self._latch.force_hold(opening)
            rec["overrode"] = "attach"
            rec["held_source"] = source
            rec["reach_mm"] = None if reach is None else round(float(reach) * 1000.0, 2)
        elif not held and self._latch.holding:
            self.ag3s.detach()
            self._grasp_state_version += 1
            self._latch.force_release()
            rec["overrode"] = "detach"
        elif not held and self._latch.phase is GraspPhase.PLACED:
            self._latch.force_release()
            rec["rearmed_from_placed"] = True

    def _grasp_continuity_gate(self) -> Optional[str]:
        """이 청크에서 continuity 항을 끌 사유, 또는 `None` (T37 K1).

        `cost.grasp_continuity_off` (기본 False — O2 · T37 K1 뒤 기본 off, 켜려면
        `{"cost": {"grasp_continuity_off": true}}`) 가 True 이고 latch 가 `closing` · `held` 이면 끈다.
        continuity 기준은 직전 청크의 꼬리(정책이 **그때** 낸 손 자리)다. 닫는 동안과 쥔 동안 정책은
        매 청크 손 자리를 파지에 맞춰 고쳐 내는데, 기준이 손을 옛 자리로 끌어 손끝이 파지 자리에서
        벗어난다 — T35.diag: E3b ep1808 r1 t=120 · r2 t=112 (`closing`) 의 손끝 편차 19.6 / 34.7 mm
        가 continuity 만 끄면 0.0 mm. 나머지 항 · 제약(충돌 · limit · smoothness)은 그대로다.
        상태가 바뀌어 켜짐/꺼짐이 달라질 때 서버 로그에 한 줄 남긴다.
        """
        phase = self._latch.phase
        off = grasp_continuity_off_reason(
            phase, bool(getattr(self.to_config.cost, "grasp_continuity_off", False)))
        was = self._continuity_gate_on
        self._continuity_gate_on = off is not None
        if self._continuity_gate_on != was:
            print(f"[safe_policy] continuity term "
                  f"{'OFF — ' + off if off else 'back ON (grasp latch ' + phase.value + ')'}")
        return off

    def _deflection_rate_gate(self) -> Optional[str]:
        """IFG-TOB — why this chunk drops the deflection-rate term, or `None`.

        Only with `cost.deflection_rate_after_grasp` and `cost.w_deflection_rate > 0`: the term is dropped
        while the grasp latch is `searching` · `latched` · `closing` (`DEFLECTION_RATE_OFF_PHASES`).
        """
        cost = self.to_config.cost
        if not (getattr(cost, "deflection_rate_after_grasp", False)
                and float(getattr(cost, "w_deflection_rate", 0.0) or 0.0) > 0.0):
            return None
        if self.hsr5 is not None:
            # T82 — the term is on in carry · place · retreat (no stage: the latch rule below)
            on = self._hsr5_after_grasp("deflection_rate")
            if on is not None:
                return None if on else f"hsr5 {self._hsr5_stage()} (cost.deflection_rate_after_grasp)"
        phase = self._latch.phase
        if phase not in DEFLECTION_RATE_OFF_PHASES:
            return None
        return f"grasp latch {phase.value} (cost.deflection_rate_after_grasp)"

    def _continuity_off_reason(self) -> Optional[str]:
        """This chunk's `context["continuity_off"]`: T37's `_grasp_continuity_gate` (always evaluated — it logs its own
        on/off changes), else AG3S-PRE-CORE-TO-GGW's `_continuity_after_grasp_gate`. The two options are exclusive
        (`CostConfig.validate`); with `continuity_after_grasp` off this is `_grasp_continuity_gate()` as before."""
        return self._grasp_continuity_gate() or self._continuity_after_grasp_gate()

    def _continuity_after_grasp_gate(self) -> Optional[str]:
        """AG3S-PRE-CORE-TO-GGW — why this chunk drops the continuity term, or `None`.

        Only with `cost.continuity_after_grasp` and `cost.w_continuity > 0`: the term is dropped while the grasp latch is
        `searching` · `latched` · `closing` (`DEFLECTION_RATE_OFF_PHASES`, the IFG-TOB phases) and kept from `held` on.
        The reason goes to the refiner as `context["continuity_off"]` and is recorded in `to.metrics.continuity_off_by`.
        """
        cost = self.to_config.cost
        enabled = (bool(getattr(cost, "continuity_after_grasp", False))
                   and float(getattr(cost, "w_continuity", 0.0) or 0.0) > 0.0)
        if enabled and self.hsr5 is not None:
            # T82 — the term is on in carry · place · retreat (no stage: the latch rule below)
            on = self._hsr5_after_grasp("continuity")
            if on is not None:
                return None if on else f"before_grasp: hsr5 {self._hsr5_stage()} (cost.continuity_after_grasp)"
        return continuity_after_grasp_off_reason(self._latch.phase, enabled)

    # --- IFG-REC: retreat-and-retry recovery ---------------------------------------------------------------
    def _recovery_on(self) -> bool:
        return bool(getattr(getattr(self.to_config, "safety", None), "recovery_retreat", False))

    def _recovery_observe(self, q_now: np.ndarray, manipulators) -> None:
        """IFG-REC — per request (inside `_scene_fn`, final latch state): log the pose, update the two streaks and
        arm a retreat for the next request when one reaches its limit. Off (`safety.recovery_retreat` False): nothing.

        * hold streak: the previous chunk was held whole (`exec_feedback.n_hold == n_steps`) for a collision verdict,
          latch latched / closing.
        * empty streak: latch closing, the grasp evidence says the fingers settled (`settled`) at the commanded opening
          (`blocked` False — nothing between them).
        Target: the latest earlier pose whose palm (hold link) was >= `safety.recovery_clear_m` from the manipulated
        centroid for the same object, else the oldest logged pose of this attempt.
        """
        if not self._recovery_on():
            return
        from AG3S.ag3s.constraints.attached import _link_pose_numeric

        cfg = self.to_config.safety
        phase = self._latch.phase
        manip = getattr(self.ag3s, "manipulated", None)
        hand, parent_link, _ = self._grasp_hand(manipulators)
        link = self.hold_links.get(hand, parent_link)
        state16 = self._pending.get("state")
        rec: dict[str, Any] = self._last_recovery if self._last_recovery else {}
        self._last_recovery = rec
        if isinstance(self._last_grasp_record, dict) and self._last_grasp_record:
            self._last_grasp_record["recovery"] = rec
        palm_d = None
        if manip is not None:
            palm = np.asarray(_link_pose_numeric(self.constraint_robot_model, q_now, link)[:3, 3], np.float64)
            palm_d = float(np.linalg.norm(palm - np.asarray(manip.centroid, np.float64).reshape(3)))
        pre_grasp = phase in (GraspPhase.LATCHED, GraspPhase.CLOSING)
        if not pre_grasp:
            self._recovery_hist = []
            self._rec_streaks = {"hold": 0, "empty": 0}
        elif state16 is not None:
            self._recovery_hist.append({"frame": int(getattr(self.ag3s, "frame_index", -1)),
                                        "state": np.asarray(state16, np.float64).reshape(-1).copy(),
                                        "palm_to_target_m": palm_d, "manip_id": None if manip is None else int(manip.id)})
            self._recovery_hist = self._recovery_hist[-40:]
        if self._recovery is not None or not pre_grasp:
            rec.update(active=self._recovery is not None, streaks=dict(self._rec_streaks), count=self._recovery_count)
            return
        fb = self._pending.get("exec_feedback") or {}
        held_whole = bool(fb.get("available")) and int(fb.get("n_hold") or 0) > 0 \
            and int(fb.get("n_hold") or 0) >= int(fb.get("n_steps") or 0) \
            and "collision" in str(fb.get("hold_reason") or "")
        self._rec_streaks["hold"] = self._rec_streaks["hold"] + 1 if held_whole else 0
        checks = ((self._last_grasp_record or {}).get("evidence") or {}).get("checks") or {}
        empty = (phase is GraspPhase.CLOSING and bool(checks.get("settled")) and checks.get("blocked") is False)
        self._rec_streaks["empty"] = self._rec_streaks["empty"] + 1 if empty else 0
        rec.update(streaks=dict(self._rec_streaks), count=self._recovery_count, palm_to_target_mm=(
            None if palm_d is None else round(palm_d * 1000.0, 1)))
        reason = ("deadlock" if self._rec_streaks["hold"] >= int(cfg.recovery_hold_streak)
                  else "empty_grasp" if self._rec_streaks["empty"] >= int(cfg.recovery_empty_streak) else None)
        if reason is None or self._recovery_count >= int(cfg.recovery_max):
            if reason is not None:
                rec["skipped"] = f"{reason}: recovery_max {cfg.recovery_max} reached"
            return
        mid = None if manip is None else int(manip.id)
        past = self._recovery_hist[:-1]
        target = next((h for h in reversed(past) if h["manip_id"] == mid and h["palm_to_target_m"] is not None
                       and h["palm_to_target_m"] >= float(cfg.recovery_clear_m)), past[0] if past else None)
        if target is None:
            rec["skipped"] = f"{reason}: no earlier pose logged"
            return
        self._recovery = {"reason": reason, "target": target["state"].copy(), "target_frame": target["frame"],
                          "target_palm_to_target_mm": (None if target["palm_to_target_m"] is None
                                                       else round(target["palm_to_target_m"] * 1000.0, 1)),
                          "armed_frame": int(getattr(self.ag3s, "frame_index", -1)), "requests": 0}
        self._recovery_count += 1
        self._rec_streaks = {"hold": 0, "empty": 0}
        rec.update(armed=reason, target_frame=target["frame"], count=self._recovery_count,
                   target_palm_to_target_mm=self._recovery["target_palm_to_target_mm"])
        print(f"[safe_policy] recovery ({reason}): retreat to the pose of frame {target['frame']} "
              f"(palm {self._recovery['target_palm_to_target_mm']} mm from the target), #{self._recovery_count}")

    def _recovery_chunk(self, chunk: np.ndarray, state16) -> np.ndarray:
        """IFG-REC — the retreat chunk: arm joints from the measured 16-D state toward the target state at <=
        `safety.recovery_step_rad` per row, grippers open (1.0); padding columns as the policy gave them. Ends the
        retreat when the arms are within 0.02 rad of the target at the start of a request, or after 8 requests."""
        rv = self._recovery
        cfg = self.to_config.safety
        out = np.asarray(chunk, np.float64).copy()
        if state16 is None:
            self._recovery = None
            self._last_recovery = {"ended": "no state"}
            return out
        cur = np.asarray(state16, np.float64).reshape(-1).copy()
        tgt = np.asarray(rv["target"], np.float64).reshape(-1)
        grip = [int(c) for c in self.gripper_columns]
        arm = [i for i in range(min(cur.size, tgt.size)) if i not in grip]
        remaining = float(np.max(np.abs(tgt[arm] - cur[arm]))) if arm else 0.0
        rv["requests"] += 1
        if remaining < 0.02 or rv["requests"] > 8:
            self._last_recovery = {"ended": "reached" if remaining < 0.02 else "request limit",
                                   "reason": rv["reason"], "requests": rv["requests"] - 1,
                                   "remaining_rad": round(remaining, 4)}
            self._recovery = None
            print(f"[safe_policy] recovery ({rv['reason']}) ended: {self._last_recovery['ended']} — the policy has control")
            return out
        step = float(cfg.recovery_step_rad)
        for i in range(out.shape[0]):
            cur[arm] = cur[arm] + np.clip(tgt[arm] - cur[arm], -step, step)
            out[i, arm] = cur[arm]
            out[i, grip] = 1.0
        self._last_recovery = {"active": True, "reason": rv["reason"], "request": rv["requests"],
                               "target_frame": rv["target_frame"], "remaining_rad": round(remaining, 4)}
        return out

    def _neighbour_contact_gate(self, q_now: np.ndarray, manipulators) -> Optional[dict]:
        """IFG-NBC — this chunk's `SceneSnapshot.neighbour_contact`, or None. Only with `collision.neighbour_contact_depth` > 0.

        On: latch `latched` / `closing`, a manipulated object, no revoked attach, and the grasping hand's hold link (palm)
        at `q_now` within `collision.neighbour_contact_gate` of the object's centroid. The rows: the grasping hand's finger
        spheres (link name = the hand's grasp link without its trailing digits, e.g. `ee_finger_l`). Record:
        `self._last_neighbour_contact` (also `grasp.neighbour_contact` in the chunk record).
        """
        col = self.to_config.collision
        depth = float(getattr(col, "neighbour_contact_depth", 0.0) or 0.0)
        self._last_neighbour_contact = {}
        at_zero = bool(getattr(col, "neighbour_contact_at_zero", False))     # T67 ③ (`--neighbour-contact-mm 0`)
        if depth <= 0.0 and not at_zero:
            return None
        from AG3S.ag3s.constraints.attached import _link_pose_numeric

        rec: dict[str, Any] = {"active": False, "depth_mm": round(depth * 1000.0, 1)}
        self._last_neighbour_contact = rec
        if isinstance(self._last_grasp_record, dict) and self._last_grasp_record:
            self._last_grasp_record["neighbour_contact"] = rec
        phase = self._latch.phase
        manip = getattr(self.ag3s, "manipulated", None)
        if phase not in (GraspPhase.LATCHED, GraspPhase.CLOSING) or manip is None:
            rec["reason"] = "phase " + phase.value if manip is not None else "no target"
            return None
        if bool((self._last_grasp_record or {}).get("attach_revoked")):
            rec["reason"] = "revoked"
            return None
        hand, parent_link, _ = self._grasp_hand(manipulators)
        link = self.hold_links.get(hand, parent_link)
        centre = np.asarray(manip.centroid, np.float64).reshape(3)
        palm = np.asarray(_link_pose_numeric(self.constraint_robot_model, q_now, link)[:3, 3], np.float64)
        dist = float(np.linalg.norm(palm - centre))
        rec.update(hand=hand, palm_to_target_mm=round(dist * 1000.0, 1))
        if dist > float(col.neighbour_contact_gate):
            rec["reason"] = "palm outside the gate"
            return None
        names = [str(n) for n in self.constraint_robot_model.sphere_link_names]
        fingers = (self.neighbour_finger_links or {}).get(hand) if self.neighbour_finger_links is not None else None
        if fingers is None:
            prefix = str(parent_link).rstrip("0123456789")      # RB-Y1 rule: `ee_finger_l1` -> `ee_finger_l*`
            mask = np.array([n.startswith(prefix) for n in names], bool)
            what = f"a link {prefix}*"
        else:
            mask = np.array([n in set(fingers) for n in names], bool)   # SL6-A A3: the injected finger links
            what = f"the links {list(fingers)}"
        if not mask.any():
            rec["reason"] = f"no sphere of {what}"
            return None
        if not self._hsr6_objective_ok(q_now, manipulators, term="nbc"):
            # AG3S-CORE-EVAL-HSR6 ④ — the existing rule allows the neighbour contact; HSR6 is not grasp: withheld.
            rec.update(hsr6_withdrawn=True, reason=f"hsr6 objective gate: phase {self._hsr6_phase()}")
            self._hsr6_changed("objective", True, {"nbc_withdrawn": True})
            return None
        rec.update(active=True, links=sorted({n for n, m in zip(names, mask) if m}), n_spheres=int(mask.sum()))
        out = {"links_mask": mask, "depth": depth, "centre": centre, "radius": float(col.neighbour_contact_radius)}
        if at_zero and depth <= 0.0:
            out["at_zero"] = True          # T67 ③ — on at depth 0 (the linearizer reads depth 0 alone as off)
        return out

    def _neighbour_palm_contact_gate(self, q_now: np.ndarray, manipulators) -> Optional[dict]:
        """AG3S-CORE-EVAL-A6 — this chunk's `SceneSnapshot.neighbour_palm_contact`, or None. Only with
        `collision.neighbour_palm_contact_depth` > 0 (`--neighbour-palm-contact-mm`).

        The "grasp moment" window (task §2, fixed before results): latch `latched` / `closing` (not held), a
        manipulated object, no revoked attach, and the grasping hand's hold link **site** (`hold_site_position`, MJCF
        `left_ee` / `right_ee`) at `q_now` within `collision.neighbour_palm_contact_gate` (60 mm) of the object's
        centroid. The same conditions as IFG-NBC with
        a narrower gate; **HSR6 ④ does not withdraw it** (the window is its own). The rows: every sphere on the hold
        link (`ee_<side>`: hand-body spheres + palm-shell spheres). Record: `self._last_neighbour_palm_contact`, also
        `grasp.neighbour_palm_contact` in the chunk record (`active` = window on, `reason` when off; after the solve
        `rows` = what the returned trajectory's final check relaxed, `_neighbour_palm_contact_result`).
        """
        col = self.to_config.collision
        depth = float(getattr(col, "neighbour_palm_contact_depth", 0.0) or 0.0)
        self._last_neighbour_palm_contact = {}
        if depth <= 0.0:
            return None
        rec: dict[str, Any] = {"active": False, "depth_mm": round(depth * 1000.0, 1),
                               "gate_mm": round(float(col.neighbour_palm_contact_gate) * 1000.0, 1)}
        self._last_neighbour_palm_contact = rec
        if isinstance(self._last_grasp_record, dict) and self._last_grasp_record:
            self._last_grasp_record["neighbour_palm_contact"] = rec
        win = self._grasp_moment_window(q_now, manipulators, float(col.neighbour_palm_contact_gate), rec)
        if win is None:
            return None
        link, centre = win
        mask = palm_contact_rows(self.constraint_robot_model, link)
        if not mask.any():
            rec["reason"] = f"no sphere on the link {link}"
            return None
        rec.update(active=True, n_spheres=int(mask.sum()))
        return {"links_mask": mask, "depth": depth, "centre": centre,
                "radius": float(col.neighbour_palm_contact_radius)}

    def _grasp_moment_window(self, q_now: np.ndarray, manipulators, gate: float,
                             rec: dict[str, Any]) -> Optional[tuple[str, np.ndarray]]:
        """The "grasp moment" window of AG3S-CORE-EVAL-A6 (shared with T67 ②'s ④ window): `(hold link, target
        centroid)` when open, else None. Open = latch `latched` / `closing`, a manipulated object, no revoked attach, and
        the grasping hand's hold link site (`hold_site_position`, MJCF `left_ee` / `right_ee`) at `q_now` within `gate`
        (m) of the object's centroid. Fills `rec`: `reason` when closed; `hand` · `link` · `site_to_target_mm` once
        measured."""
        phase = self._latch.phase
        manip = getattr(self.ag3s, "manipulated", None)
        if phase not in (GraspPhase.LATCHED, GraspPhase.CLOSING) or manip is None:
            rec["reason"] = "phase " + phase.value if manip is not None else "no target"
            return None
        if bool((self._last_grasp_record or {}).get("attach_revoked")):
            rec["reason"] = "revoked"
            return None
        hand, parent_link, _ = self._grasp_hand(manipulators)
        link = self.hold_links.get(hand, parent_link)
        centre = np.asarray(manip.centroid, np.float64).reshape(3)
        site = hold_site_position(self.constraint_robot_model, q_now, link, self.hold_site_offset_m)
        dist = float(np.linalg.norm(site - centre))
        rec.update(hand=hand, link=str(link), site_to_target_mm=round(dist * 1000.0, 1))
        if dist > float(gate):
            rec["reason"] = "palm outside the gate"
            return None
        return link, centre

    def _neighbour_palm_contact_result(self) -> None:
        """AG3S-CORE-EVAL-A6 — after the solve: what the returned trajectory's final check relaxed
        (`to.metrics.neighbour_palm_contact`, `sqp._finish`) into the gate record as `rows`."""
        rec = self._last_neighbour_palm_contact
        if not rec.get("active"):
            return
        result = getattr(self.refiner, "last_result", None)
        rows = ((getattr(result, "metrics", None) or {}).get("neighbour_palm_contact")
                if result is not None else None)
        rec["rows"] = dict(rows) if isinstance(rows, dict) else None

    def _grasp_corridor_request(self, q_now: np.ndarray, manipulators) -> None:
        """T83 — hand AG3S this request's grasp corridor (`AG3S.set_grasp_corridor`). Only with
        `collision.grasp_corridor_allow` (`--grasp-corridor-allow`); off: AG3S is never told and no record is written.

        Before `process_multi_debug` (the carve is part of this frame's field). Pre-grasp only: latch `held` /
        `placed` → AG3S is told None. The corridors (`AG3S/ag3s/grasp/corridor.py`, task §1 · §1b): pose 0 at
        `q_now` with the measured finger opening, then every planned row of the VLA reference chunk
        (`ChunkLayout.chunk_to_trajectory`, up to the TrajOpt horizon) with that row's finger joints from the TrajOpt
        finger path (`_apply_finger_state`: measured, then the commanded envelope). AG3S decides whether it applies
        (>= `grasp_corridor_min_target_points` of this frame's manipulated points in the `q_now` corridor) and carves
        the fine target-free tier. Record: `self._last_grasp_corridor` → `grasp.corridor` (`_grasp_corridor_finish`).
        """
        col = self.to_config.collision
        self._last_grasp_corridor = {}
        if not bool(getattr(col, "grasp_corridor_allow", False)):
            return
        set_corridor = getattr(self.ag3s, "set_grasp_corridor", None)
        t0 = time.monotonic()
        rec: dict[str, Any] = {"active": False, "reason": None, "n_target_in": None, "n_rows_swept": None,
                               "n_seeds_carved": None}
        self._last_grasp_corridor = rec
        phase = self._latch.phase
        request = None
        if phase in (GraspPhase.HELD, GraspPhase.PLACED):
            rec["reason"] = "phase " + phase.value
        elif not callable(set_corridor):
            rec["reason"] = "AG3S has no set_grasp_corridor"
        else:
            try:
                request, why = self._grasp_corridor_build(np.asarray(q_now, np.float64), manipulators)
            except (ValueError, IndexError, KeyError) as exc:
                # no corridor this request (the frame is built as without the flag) — recorded, never silent
                request, why = None, f"corridor not built: {type(exc).__name__}: {exc}"
            if request is None:
                rec["reason"] = why
        if callable(set_corridor):
            set_corridor(request)
        rec["request_ms"] = round((time.monotonic() - t0) * 1e3, 3)

    def _grasp_corridor_build(self, q_now: np.ndarray, manipulators):
        """T83 — `(GraspCorridorRequest | None, why)` for `q_now` and the planned rows (see `_grasp_corridor_request`)."""
        from AG3S.ag3s.grasp.corridor import GraspCorridorRequest, corridor_pose, hand_corridor_spec
        from AG3S.ag3s.grasp.gripper import spec_for

        col = self.to_config.collision
        hand, parent_link, _ = self._grasp_hand(manipulators)
        link = str(self.hold_links.get(hand, parent_link))
        model = self.constraint_robot_model
        cache = self.__dict__.setdefault("_grasp_corridor_specs", {})
        key = (hand, link, str(parent_link))
        if key not in cache:
            cache[key] = hand_corridor_spec(model, link, str(parent_link).rstrip("0123456789"))
        spec, why = cache[key]
        if spec is None:
            return None, why
        poses = [corridor_pose(model, q_now, None, spec)]
        chunk = self._pending.get("chunk")
        rows_note = None
        if chunk is not None and len(chunk) and q_now.shape[0] == self.layout.nq_model:
            lin = (self._finger_linearizers() or [self.linearizer])[0]
            H = int(getattr(lin, "horizon", 0) or 0)
            try:
                traj = self.layout.chunk_to_trajectory(np.asarray(chunk, np.float64))
                full = self.layout.full_q(traj[:, :H] if H else traj, q_now).T
            except ValueError as exc:
                full, rows_note = None, f"{type(exc).__name__}: {exc}"
            P = None
            if full is not None and getattr(lin, "param_names", ()) and callable(getattr(lin, "param_path", None)):
                P = np.asarray(lin.param_path(), np.float64)
            if full is not None:
                for k in range(full.shape[0]):
                    params = None if P is None or k >= P.shape[1] else P[:, k]
                    poses.append(corridor_pose(model, full[k], params, spec))
        else:
            rows_note = "no reference chunk rows (q_now only)"
        g = spec_for(hand)
        R, t, lo, hi = (np.asarray(v) for v in zip(*poses))
        req = GraspCorridorRequest(
            R=R, t=t, lo=lo, hi=hi, pad_half_y=float(g.pad_half_y), z_tip=float(g.pad_z[0]),
            z_palm=float(g.palm.lo[2]), ahead=float(col.grasp_corridor_ahead),
            margin_in=float(col.grasp_corridor_margin_in), margin_y=float(col.grasp_corridor_margin_y),
            support_band=float(col.grasp_corridor_support_band),
            min_target_points=int(col.grasp_corridor_min_target_points),
            info={"hand": hand, "hold_link": link, "fingers": list(spec["fingers"]),
                  **({} if rows_note is None else {"rows_note": rows_note})})
        return req, ""

    def _grasp_corridor_finish(self) -> None:
        """T83 — after `process_multi_debug`: AG3S's corridor record (`AG3S.grasp_corridor_record`) into
        `self._last_grasp_corridor`, and that into the chunk record as `grasp.corridor`. Off: never runs."""
        rec = self._last_grasp_corridor
        if not rec:
            return
        ag = getattr(self.ag3s, "grasp_corridor_record", None)
        if isinstance(ag, dict) and ag:
            ms = rec.get("request_ms")
            rec.clear()
            rec.update(ag)
            rec["request_ms"] = ms
        elif rec.get("reason") is None:
            rec["reason"] = "AG3S did not build the field this request"
        if isinstance(self._last_grasp_record, dict):
            self._last_grasp_record["corridor"] = rec

    def _wrist_track_gate(self, q_now: np.ndarray, manipulators) -> Optional[np.ndarray]:
        """IFG-TOW — this chunk's per-joint tracking scale `(nq_opt,)`, or None. Only with `cost.wrist_track_scale` < 1.

        On: latch `latched` / `closing`, a manipulated object, no revoked attach, and the grasping hand's hold link
        (palm) at `q_now` within `cost.wrist_track_radius` of the object's centroid. The grasping arm's
        `cost.wrist_track_joints` get the scale, every other joint 1. Record: `self._last_wrist_track`
        (also `grasp.wrist_track` in the chunk record).
        """
        cost = self.to_config.cost
        s = float(getattr(cost, "wrist_track_scale", 1.0))
        self._last_wrist_track = {}
        if s >= 1.0:
            return None
        from AG3S.ag3s.constraints.attached import _link_pose_numeric

        rec: dict[str, Any] = {"active": False, "scale": s}
        self._last_wrist_track = rec
        if isinstance(self._last_grasp_record, dict) and self._last_grasp_record:
            self._last_grasp_record["wrist_track"] = rec
        phase = self._latch.phase
        manip = getattr(self.ag3s, "manipulated", None)
        if phase not in (GraspPhase.LATCHED, GraspPhase.CLOSING) or manip is None:
            rec["reason"] = "phase " + phase.value if manip is not None else "no target"
            return None
        if bool((self._last_grasp_record or {}).get("attach_revoked")):
            rec["reason"] = "revoked"
            return None
        hand, parent_link, _ = self._grasp_hand(manipulators)
        link = self.hold_links.get(hand, parent_link)
        palm = np.asarray(_link_pose_numeric(self.constraint_robot_model, q_now, link)[:3, 3], np.float64)
        dist = float(np.linalg.norm(palm - np.asarray(manip.centroid, np.float64).reshape(3)))
        rec.update(hand=hand, palm_to_target_mm=round(dist * 1000.0, 1))
        if dist > float(cost.wrist_track_radius):
            rec["reason"] = "palm outside the radius"
            return None
        names = [str(self.layout.joint_names[i]) for i in self.layout.q_indices]
        arm = (self.arm_joint_names or {}).get(hand) if self.arm_joint_names is not None else None
        wanted = ({rby1_arm_joint_name(hand, j) for j in cost.wrist_track_joints} if arm is None
                  else {arm[int(j)] for j in cost.wrist_track_joints})     # SL6-A A3: injected arm joints
        scale = np.array([s if n in wanted else 1.0 for n in names], np.float64)
        rec.update(active=True, joints=[n for n in names if n in wanted])
        return scale

    def _grasp_anchor_gate(self, q_now: np.ndarray, manipulators) -> Optional[Any]:
        """IFG-TOA — this chunk's `GraspAnchor`, or None. Only with `cost.w_grasp_tcp` / `cost.w_grasp_goal` > 0, or
        (AG3S-PRE-CORE-TO E1-B) `cost.grasp_goal_box` > 0 — same goal, same conditions, the anchor carries the box.

        Goal: on the first pre-grasp request (latch `latched` / `closing`) whose policy chunk plans a close for the hand
        (gripper command < `gripper_closed_below`), the hold-link (palm) origin at that row — FK of the policy chunk with
        the other joints at `q_now` — is frozen, if it lies within `cost.grasp_goal_max_from_target` of the manipulated
        object's centroid. Cleared when the latch leaves latched / closing, an attach is revoked or the target changes.
        Anchor: the goal is set and the palm at `q_now` is within `cost.grasp_anchor_radius` of it. Record:
        `self._last_grasp_anchor` (also `grasp.anchor` in the chunk record).
        """
        cost = self.to_config.cost
        w_t = float(getattr(cost, "w_grasp_tcp", 0.0) or 0.0)
        w_g = float(getattr(cost, "w_grasp_goal", 0.0) or 0.0)
        # AG3S-PRE-CORE-TO E1-B: the goal box rides the same gate and the same frozen goal (0 = off).
        box = float(getattr(cost, "grasp_goal_box", 0.0) or 0.0)
        self._last_grasp_anchor = {}
        if not (w_t > 0.0 or w_g > 0.0 or box > 0.0):
            return None
        from AG3S.ag3s.constraints.attached import _link_pose_numeric
        from AG3S.trajopt.grasp_anchor import GraspAnchor

        rec: dict[str, Any] = {"active": False}
        self._last_grasp_anchor = rec
        if isinstance(self._last_grasp_record, dict) and self._last_grasp_record:
            self._last_grasp_record["anchor"] = rec   # the chunk record's `grasp.anchor` (same dict, filled below)
        phase = self._latch.phase
        manip = getattr(self.ag3s, "manipulated", None)
        revoked = bool((self._last_grasp_record or {}).get("attach_revoked"))
        goal = self._grasp_goal
        if (phase not in (GraspPhase.LATCHED, GraspPhase.CLOSING) or manip is None or revoked
                or (goal is not None and goal["manip_id"] != int(manip.id))):
            if goal is not None:
                rec["cleared"] = ("revoked" if revoked else "phase " + phase.value if phase not in
                                  (GraspPhase.LATCHED, GraspPhase.CLOSING) else "no target" if manip is None
                                  else "target changed")
            self._grasp_goal = None
            rec["reason"] = rec.get("cleared") or ("phase " + phase.value if manip is not None else "no target")
            return None
        hand, parent_link, _ = self._grasp_hand(manipulators)
        link = self.hold_links.get(hand, parent_link)
        chunk = np.asarray(self._pending.get("chunk"), np.float64)
        col = self.gripper_columns[0 if hand == "left" else 1]
        closes = np.flatnonzero(chunk[:, col] < float(self._latch.config.gripper_closed_below))
        close_row = int(closes[0]) if closes.size else None
        rec.update(hand=hand, link=link, close_row=close_row)
        model = self.constraint_robot_model
        if self._grasp_goal is None and close_row is not None:
            traj = self.layout.chunk_to_trajectory(chunk)
            full = self.layout.full_q(traj[:, close_row:close_row + 1], q_now)[:, 0]
            g = np.asarray(_link_pose_numeric(model, full, link)[:3, 3], np.float64)
            off = float(np.linalg.norm(g - np.asarray(manip.centroid, np.float64).reshape(3)))
            rec["goal_to_target_mm"] = round(off * 1000.0, 1)
            if off <= float(cost.grasp_goal_max_from_target):
                self._grasp_goal = {"goal": g, "manip_id": int(manip.id), "frame": int(getattr(self.ag3s, "frame_index", -1)),
                                    "close_row": close_row, "link": link}
                rec["frozen"] = True
            else:
                rec["reason"] = "goal too far from the target centroid"
        goal = self._grasp_goal
        if goal is None:
            rec.setdefault("reason", "no close planned yet")
            return None
        palm = np.asarray(_link_pose_numeric(model, q_now, goal["link"])[:3, 3], np.float64)
        dist = float(np.linalg.norm(palm - goal["goal"]))
        rec.update(goal_m=[round(float(v), 5) for v in goal["goal"]], goal_frame=goal["frame"],
                   palm_to_goal_mm=round(dist * 1000.0, 1))
        if dist > float(cost.grasp_anchor_radius):
            rec["reason"] = "palm outside the anchor radius"
            return None
        rec["active"] = True
        window = str(getattr(cost, "grasp_goal_window", "close") or "close")
        anchor = GraspAnchor(link=goal["link"], goal=goal["goal"], close_row=close_row, w_tcp=w_t, w_goal=w_g,
                             goal_rows=int(getattr(cost, "grasp_goal_rows", 3)),
                             **({"goal_box": box} if box > 0.0 else {}),
                             **({"goal_window": window} if window != "close" else {}))
        if window != "close":
            # AG3S-PRE-CORE-TO-GGW: the rule and the goal rows on each horizon the refiner may solve (the plan and, with
            # look-ahead, the execution window); the rows actually solved are in `to.metrics.grasp_anchor`.
            h = self.to_config.horizon
            horizons = sorted({int(h.planned)} | ({int(h.lookahead_from)} if h.lookahead_from is not None else set()))
            rec.update(goal_window=window,
                       goal_rows_by_horizon={str(H): [int(k) for k in np.flatnonzero(anchor.goal_mask(H))]
                                             for H in horizons},
                       goal_window_rule_by_horizon={str(H): anchor.goal_window_rule(H) for H in horizons})
        return anchor

    def _finish_grasp_record(self, constraint_set) -> None:
        """제약을 지은 뒤 — 이번 제약이 어느 파지 상태로 지어졌는지 기록에 싣는다 (T22).

        `constraint_version` 은 `process_multi_debug` 를 부르기 **직전**의 상태 버전이고,
        `state_version` 은 지금 것이다. 둘이 다르면 이 청크의 제약은 낡은 파지 상태로 지어졌다
        (legacy 경로의 attach 가 그렇다).
        """
        rec = self._last_grasp_record
        if not rec:
            rec = {"mode": "evidence" if self._latch.evidence else "legacy_gripper",
                   "state": self._latch.phase.value, "transition": False}
            self._last_grasp_record = rec
        rec["state"] = self._latch.phase.value
        rec["state_version"] = int(self._grasp_state_version)
        rec["constraint_version"] = (None if self._grasp_constraint_version is None
                                     else int(self._grasp_constraint_version))
        attached = getattr(self.ag3s, "attached", None)
        in_cs = getattr(constraint_set, "attached", None)
        rec["attached_in_constraints"] = in_cs is not None
        rec["constraints_match_state"] = (in_cs is attached
                                          and rec["constraint_version"] == rec["state_version"])
        rec["attached"] = None if attached is None else {
            "label": getattr(attached, "label", None),
            "parent_link": getattr(attached, "parent_link", None),
            "source_candidate_id": getattr(attached, "source_candidate_id", None),
            "attached_at": getattr(attached, "attached_at", None),
            "n_points": (0 if getattr(attached, "points", None) is None
                         else int(len(attached.points))),
            # T32 H2: the held spheres (parent frame) and how they were fitted.
            "n_spheres": len(getattr(attached, "primitives", ()) or ()),
            "held": getattr(self.ag3s, "held_record", None),
        }
        if rec["attached"] is not None and not bool(getattr(self.to_config.collision, "attached_query", True)):
            rec["attached"]["queried"] = False   # TAB3 row 7: held, but no query spheres in the TO / final check (off: no key)

    def _latch_gripper_signal(self, hand: str) -> Optional[float]:
        """latch 가 볼 gripper 값. **측정 개도(피드백)가 먼저**, 없으면 계획 첫 행 (T18).

        예전에는 언제나 계획 청크의 첫 행이었다 — TO 판정과 클라이언트 실행 **전**의 값이다.
        T16 에서 닫힘이 제안됐지만 HOLD 로 실행되지 않았을 때 latch 는 그 제안을 닫힘으로 읽을 수
        있었다 (지침 §6.1). 측정 개도는 **이번 요청의 촬영 시점**에 잰 값이므로 직전 청크가 실제로
        손을 닫았는지를 말한다.

        **latch 의 판단 규칙은 바꾸지 않는다** (문턱 `gripper_closed_below` 그대로, T22 의 일).
        바뀌는 것은 입력의 출처이고, 그 출처를 `_last_latch_signal` 에 남긴다.
        """
        chunk = self._pending.get("chunk")
        planned = None
        if chunk is not None and len(chunk):
            column = self.gripper_columns[self._hand_index(hand)]
            if chunk.shape[1] > column:
                planned = float(chunk[0, column])
        fb = self._pending.get("exec_feedback") or {}
        if fb.get("available"):
            measured = np.asarray(fb["measured_gripper"], np.float64)
            value = float(measured[self._hand_index(hand)])
            self._last_latch_signal = {
                "hand": hand, "source": "measured", "value": value, "planned_first_row": planned,
                "note": f"gripper signal = measured (feedback seq {fb['seq']}, {hand} {value:.3f})"}
            return value
        self._last_latch_signal = {
            "hand": hand, "source": "planned", "value": planned, "planned_first_row": planned,
            "note": "gripper signal = planned (no feedback)"}
        return planned

    def _record(self, seq: int, reference: np.ndarray, refined: np.ndarray) -> None:
        """진단 기록. `bringup.LivePipeline._record`와 같은 계약 — 예외가 정책을 죽이면 안 된다.

        `--safe-remote` 로 도는 청크는 attention·grounding·거리장이 서버 밖으로 나가지 않으므로
        (응답은 안전 판정과 카메라별 attention 셀 하나뿐), 이것이 로컬 `--record-constraints`와
        동급으로 서버 쪽 파이프라인을 진단할 수 있는 유일한 자리다.
        """
        self._chunk_index += 1
        try:
            cs = self._last_constraint_set
            clearance = None
            centres = radii = None
            result = self.refiner.last_result
            if cs is not None and getattr(cs, "esdf", None) is not None and result is not None:
                all_centres = self.linearizer.sphere_states(
                    result.trajectory, self._last_q_now)[0]
                radii = self.linearizer.robot_radii
                # 계획 지평 전체의 여유거리 — 첫 스텝만 재면 TO 의 판정(지평 전체를 본다)과
                # 기록이 어긋나 "TO 는 violated 인데 기록은 위반 0" 이 나온다.
                clearance = (np.asarray(cs.esdf.distance(all_centres.reshape(-1, 3)), np.float64)
                             .reshape(all_centres.shape[:2])
                             - radii[None, :] - float(self.to_config.collision.esdf_margin))
                centres = all_centres[0]
            held_record = self._held_record(cs, result)
            self.recorder.record(
                t_step=seq, chunk_index=self._chunk_index,
                constraint_set=cs, debug=self._last_debug,
                reference_chunk=reference, refined_chunk=refined,
                sphere_centres=centres, sphere_radii=radii,
                sphere_link_names=getattr(self.linearizer.robot_model, "sphere_link_names", None),
                clearance=clearance, to_result=result,
                attention_maps=self._last_attention_by_camera,
                occupancy=self._occupancy(),
                summary_extra=self._exec_summary(),
                **({} if held_record is None else {"held_record": held_record}),
            )
        except Exception as exc:  # noqa: BLE001
            # **조용히 넘기지 않는다.** 2026-09-28 에 이 자리가 `print` 한 줄이라 75 chunk 가
            # 전부 실패하고도 실행이 끝까지 갔고, 끝나고 나온 것은 **빈 디렉토리**였다
            # (`'CuroboEsdfField' object has no attribute 'max_distance'`). 기록을 남기려고
            # 켠 flag 가 아무것도 남기지 않는 것은 실행을 한 번 더 돌려야 한다는 뜻이다.
            self._record_failures += 1
            log = logging.getLogger(__name__)
            if self._record_failures == 1:
                log.warning(
                    "!!! CONSTRAINT RECORDING IS FAILING — THIS RUN WILL HAVE NO RECORD !!!\n"
                    "    seq=%d: %s: %s\n"
                    "    디렉토리는 만들어져 있고 파일은 0 개입니다. 실행을 끝까지 돌려도 볼 "
                    "것이 없으므로 **지금 멈추고 고치는 편이 낫습니다.**\n%s",
                    seq, type(exc).__name__, exc, traceback.format_exc())
            else:
                log.warning("[safe_policy] constraint record failed at seq=%d (%d 번째): %s: %s",
                            seq, self._record_failures, type(exc).__name__, exc)

    def _held_record(self, cs, result) -> Optional[dict[str, Any]]:
        """SL10c — held object geometry + support planes for the record, only with a `full` recorder (else None).

        Read-only (`held_record.build_held_record`). A failure here must not cost the chunk its record: it is written as
        `held_geometry_record = {"error": ...}` and logged.
        """
        if getattr(self.recorder, "esdf_mode", None) != "full":
            return None
        try:
            from AG3S.trajopt.held_record import build_held_record

            return build_held_record(
                constraint_set=cs, snapshot=self._last_snapshot,
                linearizer=getattr(getattr(self.refiner, "optimizer", None), "linearizer", None),
                trajectory=getattr(result, "trajectory", None), q_now=self._last_q_now,
                held_capture=getattr(self.ag3s, "held_capture_spheres", None),
                held_free=getattr(self.ag3s, "held_free_record", None),
                finger_plan=(self._last_finger or {}).get("plan"))
        except Exception as exc:  # noqa: BLE001
            logging.getLogger(__name__).warning("[safe_policy] held record failed: %s: %s", type(exc).__name__, exc)
            return {"arrays": {}, "summary": {"error": f"{type(exc).__name__}: {exc}"}}

    def _exec_summary(self) -> dict[str, Any]:
        """`summary_json` 에 실을 `exec_feedback` 계열 세 키 (T18). **셋 다 언제나 실린다.**

        | 키 | 무엇 |
        |---|---|
        | `exec_feedback` | 이 요청이 실어 온 직전 청크의 실행 사실. 없으면 `{"available": false, "reason"}` |
        | `exec_continuity` | 연속성 항이 무엇을 근거로 정렬했나 (`previous_chunk` 가 `null` 이면 항 없음) |
        | `exec_latch_signal` | latch 가 본 gripper 값과 그 출처 (`measured` / `planned`) |
        """
        return {
            "exec_feedback": wire.exec_feedback_jsonable(self._last_feedback),
            "exec_continuity": dict(self._last_continuity or {}),
            "exec_latch_signal": dict(self._last_latch_signal or {}),
            # T22 — 파지 상태 · 근거 · 상태/제약 버전. 씬이 없어 latch 가 안 돈 청크는 `{}`.
            "grasp": _jsonable(self._last_grasp_record or {}),
            # T26 §6 — AG3S 에 넘긴 실행 구간 (행 수 · 출처, 못 넘겼으면 이유).
            "execution_path": _jsonable(self._last_execution_path or {}),
            # T29 — 손가락 관절: 측정 개도 · 출처 · 관절값 · TO 창의 스텝별 개도.
            "finger_joints": _jsonable(self._last_finger or {}),
            # T39 — 정책 RNG seed. `applied` 는 이 요청에 적용한 값, `episode` 는 이 에피소드의 값.
            # 둘 다 `null` 이면 seed 없이 서버 순서대로 이어진 noise 다.
            "policy_seed": {"applied": self._seed_applied, "episode": self._episode_seed},
            # T41 b — `limits.rest_start` 가 켜졌을 때만 (적용 여부 · 이유). 꺼져 있으면 키가 없다.
            **({"rest_start": _jsonable(self._last_rest_start)} if self._last_rest_start else {}),
            # T43 TA — the B / C history this chunk used. Only with those flags on.
            **({"ta_history": _jsonable(self._last_ta_history)}
               if getattr(self, "_last_ta_history", None) else {}),
            # T57-A — 켰을 때만 키가 생긴다: 쓰인 attention source (flag 를 준 경우) 와 HELD gate 기록.
            **({"attention_source": _jsonable(self._pending["attention_source"])}
               if self._pending.get("attention_source") is not None else {}),
            **({"task_gate": _jsonable(self._last_task_gate)} if self.task_gate != "off" else {}),
            # AG3S-CORE-EVAL-HSR6 — only when on: phase · p · per rule whether it changed a decision (H4).
            **({"hsr6": _jsonable(self._last_hsr6)} if self.hsr6 is not None else {}),
            # T82 — only with --hsr5: stage · p · probe · ms · per rule the stage source.
            **({"hsr5": _jsonable(self._last_hsr5)} if self.hsr5 is not None else {}),
            # T92 — only with --subtask-from-latch: subtask_source="latch" · the latch phase · the label given to the gate.
            **({"subtask_source": "latch", "subtask_latch": _jsonable(self._last_subtask_latch)}
               if self.subtask_from_latch else {}),
            # --- T91c — begin: only with --subtask-from-phase-machine: subtask_source="phase_machine" · stage · label · evidence.
            **({"subtask_source": "phase_machine", "phase_machine": _jsonable(self._last_phase_machine)}
               if self.subtask_from_phase_machine else {}),
            # --- T91c — end
            # IFG-S2SERVE — 켰을 때만: 이번 frame 의 경보 기록 (gate_score · gate_alert · gate_why · ms · 적용 여부).
            **({"confidence_gate": _jsonable(self.ag3s.confidence_gate_record())}
               if self._confidence_gate_on() else {}),
            # T23 — 판정 사유와 위반 행 분류. `reasons` 가 `None` 이면 판정 전(기록 순서상 없음).
            "verdict": _jsonable({
                "policy": self.verdict_policy,
                "reasons": self._last_reasons,
                "classification": self._last_classification or {},
                # T43 Z6 — 켰을 때만 키가 생긴다.
                **({"follow_to": self._last_follow_to or {}}
                   if self.follow_to_limit is not None else {}),
            }),
        }

    def _occupancy(self):
        """세 상태 점유 배열. `EsdfField` 가 아니라 그것을 만든 builder 안에 있다."""
        builder = getattr(self.ag3s, "_esdf_builder", None)
        return None if builder is None else getattr(builder, "_occupancy", None)

    def _preserve_grippers(self, original: np.ndarray, refined: np.ndarray) -> np.ndarray:
        """그리퍼 열은 정책이 낸 값 그대로. TO 는 그 열의 변수를 갖지도 않는다.

        `ChunkLayout` 이 이미 그리퍼를 결정 변수에서 빼고 `template` 로 되돌려 놓지만, 여기서
        한 번 더 강제한다. 이 두 열이 조용히 바뀌면 손이 엉뚱한 순간에 열리고, 그것은 궤적
        오차와 달리 눈에 띄지 않는다.

        열은 `self.gripper_columns` — **레이아웃에서 유도한 것**이고 모듈 상수가 아니다.
        `wire.GRIPPER_COLUMNS` 는 기본 차원(16D)의 편의값이라 14D 레이아웃에서는 손목 열을
        지키고 그리퍼를 최적화에 내준다.
        """
        out = np.array(refined, np.float64, copy=True)
        for col in self.gripper_columns:
            if col < out.shape[1]:
                out[:, col] = original[:, col]
        return out

    def _verdict(self, policy_chunk: np.ndarray) -> wire.SafetyVerdict:
        result = self.refiner.last_result
        if self.follow_to_limit is not None:
            self._last_follow_to = {}
            self._last_violation_rows = None
        cs = self._last_constraint_set
        ag3s_status = getattr(getattr(cs, "status", None), "value", "no_geometry")
        certified = geometry_certified(cs)
        notes = list(getattr(result, "notes", ()) or ())
        self._last_reasons = None
        self._last_classification = {}

        if result is None:
            # 씬을 못 얻었다. 정책 청크가 그대로 나가고, 그것은 검증된 적이 없다.
            #
            # **왜 못 얻었는지를 응답에 싣는다.** 예전에는 "no scene was available" 한 줄뿐이라,
            # 파지 다음 프레임부터 파이프라인이 통째로 멈춘 것을 14 프레임 동안 아무도 몰랐다
            # (2026-09-18, 원인은 `attached_parent_links` 미예약). 원인 문자열이 여기 있으면
            # 응답만 보고도 알 수 있다.
            #
            # **`verdict_reasons` 를 싣지 않는다** (T23). 최적화기가 돌지 않았으니 나눌 사유가
            # 없고, 이 응답의 모양은 T23 전과 같다 — 로컬은 `safe=False` · `geometry_certified=False`
            # 에서 `uncertified` 를 유도한다 (`wire.derive_verdict_reasons`). 기록에는 남긴다.
            why = getattr(self.refiner, "last_failure", None)
            self._last_reasons = [wire.make_reason(
                "uncertified", "no scene: the optimizer did not run"
                + (f" — {why}" if why else ""), carried_on_wire=False)]
            if self.task_gate != "off":
                # T57-A — 기록만 (이 청크는 사유 없이 HOLD 다; latch 는 이번 요청에 돌지 않았다).
                self._last_reasons = self._task_gate(self._last_reasons, scene=False)
            return wire.SafetyVerdict(
                ag3s_status=ag3s_status, geometry_certified=False,
                trajopt_status="no_solution", max_violation_m=float("inf"), safe=False,
                notes=notes + ["no scene was available; the policy chunk is unverified"
                               + (f" — {why}" if why else "")])

        status = getattr(result.status, "value", "unknown")
        violation = float(result.max_violation)
        # **그 위반을 만든 행이 무엇이었나.** 숫자는 줄곧 나갔지만 신원은 최적화기 안에만
        # 있었고, `T5f` 가 그 때문에 막혔다 (`sqp._finish` → `metrics`).
        pair = (getattr(result, "metrics", None) or {}).get("max_violation_pair")
        # **사유를 나눈다** (T23, 지침 §8.3 · §9). `TrajOptStatus.safe` 는 `violated` 하나에 파지
        # 접촉 · 가려진 target · 진짜 충돌을 섞는다 — T16 의 25/34 HOLD 가 그것이었다.
        reasons = self._reasons(result, cs, certified, violation, pair)
        if self.follow_to_limit is not None and self.verdict_policy != "legacy":
            reasons = self._follow_to(result, reasons, policy_chunk)
        if self.task_gate != "off":
            # T57-A — latch 상태 (`_scene_fn` 의 최종 phase) 와 이번 요청의 명사 probe 가 준비된 뒤, 최종
            # 판정 직전. 다른 사유는 건드리지 않는다.
            reasons = self._task_gate(reasons)
        action, holding = wire.gate_decision(reasons)
        if self.verdict_policy == "legacy":
            # T23 전 그대로. 기하 미인증은 이미 그 안에 들어가 있다 — sqp 가
            # `safety.require_certified_geometry` 를 보고 상태를 내린다.
            safe = bool(getattr(result.status, "safe", False))
        else:
            safe = action == "execute"
        self._last_reasons = reasons
        if reasons:
            notes.append(_reasons_note(reasons, safe=safe, policy=self.verdict_policy))
        return wire.SafetyVerdict(
            ag3s_status=ag3s_status, geometry_certified=certified, trajopt_status=status,
            max_violation_m=violation, safe=safe, notes=notes,
            max_violation_pair=pair, verdict_reasons=reasons)

    # --- 판정 사유 (T23) ------------------------------------------------------------------
    def _reasons(self, result, cs, certified: bool, violation: float,
                 pair: Optional[dict]) -> list[dict[str, Any]]:
        """`verdict_reasons` — 기하 인증 · 최적화기 종료 · 위반 행 · 예산을 각각 본다.

        순서는 기록을 읽는 순서다 (지각 → 최적화기 → 궤적). 판정은 `wire.gate_decision` 이
        사유 **전부**를 보고 내린다 — 하나라도 HOLD 면 HOLD 다.
        """
        reasons: list[dict[str, Any]] = []
        status = getattr(result.status, "value", "unknown")
        metrics = dict(getattr(result, "metrics", None) or {})
        tolerance = float(self.to_config.safety.violation_tolerance)

        if not certified:
            reasons.append(self._certification_reason(cs))
        elif subtask_no_target(cs):
            # SUBTASK-e: 인증된 기하지만 target 이 없다 — 실행되는 청크에도 "왜" 가 남게.
            reasons.append(self._subtask_no_target_reason(cs))
        if status in ("solver_failed", "unconstrained"):
            reasons.append(wire.make_reason(
                "unverified", f"trajopt_status={status}: the returned chunk was not checked "
                "against the scene", trajopt_status=status))
        elif violation > tolerance:
            reasons.extend(self._violation_reasons(result, cs, pair, tolerance))
        budget = bool(metrics.get("time_budget_hit") or metrics.get("max_iterations_hit")
                      or status == "feasible")
        if budget and status not in ("solver_failed", "unconstrained") and not any(
                r["kind"] in ("collision", "unverified") for r in reasons):
            reasons.append(wire.make_reason(
                "budget_only", f"the solve stopped on its "
                f"{'time budget' if metrics.get('time_budget_hit') else 'iteration cap'} "
                f"({metrics.get('sqp_iterations')} iteration(s)); the final check passed",
                time_budget_hit=bool(metrics.get("time_budget_hit")),
                max_iterations_hit=bool(metrics.get("max_iterations_hit")),
                sqp_iterations=metrics.get("sqp_iterations")))
        return reasons

    # --- T57-A: HELD 중 task-aware 실행 gate ---------------------------------------------
    def _task_gate(self, reasons: list[dict[str, Any]], *, scene: bool = True) -> list[dict[str, Any]]:
        """사용자 판정 6 그대로::

            task_ready = held and probe_pass
            if task_gate_enabled and held and not probe_pass:
                verdict_reasons.add("task_not_ready")

        `held` = latch 의 **이번 요청 최종** phase 가 HELD (`_scene_fn` 의 `_advance_grasp` · `_run_latch` 뒤 —
        기록 `grasp.state` 와 같은 값). `probe_pass` = 이번 요청의 `result["task_probe"]` 가 ``ok`` (명사를 찾았고
        p 를 계산했다) 이고 ``p ≥ τ`` (T55 prereg τ 0.3, 지속 p = 1 — 이번 요청 하나). probe 가 없거나 깨졌으면
        통과가 아니다 (fail closed). HELD 가 아니면 사유를 더하지 않는다. 다른 사유 · attach / detach ·
        TargetConfirm · 외부 Phase 는 바꾸지 않는다. shadow 는 같은 값을 계산해 기록만 한다.
        """
        probe = self._pending.get("task_probe")
        probe = probe if isinstance(probe, dict) else None
        p = None if probe is None else probe.get("p")
        p = float(p) if isinstance(p, (int, float)) and np.isfinite(float(p)) else None
        noun_ok = bool(probe is not None and probe.get("noun_ok"))
        probe_ok = bool(probe is not None and probe.get("ok") and noun_ok and p is not None)
        probe_pass = bool(probe_ok and p >= self.task_gate_tau)
        phase = self._latch.phase
        held = phase is GraspPhase.HELD
        task_ready = bool(held and probe_pass)
        applied = bool(self.task_gate == "on" and held and not probe_pass)
        why = ("" if probe_pass else
               "no task_probe in the policy result" if probe is None else
               (probe.get("error") or ("noun not found" if not noun_ok else "probe gave no finite p"))
               if not probe_ok else
               f"p {p:.4f} < tau {self.task_gate_tau:g}")
        self._last_task_gate = {
            "mode": self.task_gate, "seq": int(self._pending.get("scene", {}).get("seq", 0)),
            "task_ready": task_ready, "probe_p": p, "probe_pass": probe_pass, "noun_ok": noun_ok,
            "noun": None if probe is None else probe.get("noun"),
            "feature_sha1": None if probe is None else probe.get("feature_sha1"),
            "latch_state": phase.value, "held": held, "tau": self.task_gate_tau,
            "task_gate_applied": applied, "why_not_ready": why,
            **({} if scene else {"scene": False, "on_wire": False}),
        }
        if not applied:
            return reasons
        if (self.follow_to_limit is not None
                and (self._last_follow_to or {}).get("decision") == "follow_to"):
            # T43 Z6 의 한도는 "스스로 인증된 청크 뒤로 **따른** 청크 수" 다. 이 청크는 이 gate 가 HOLD 하므로
            # 따르지 않았다 — `_follow_to` 가 올린 streak 을 되돌린다 (판정 · 다른 사유는 그대로).
            self._follow_to_streak = max(0, int(self._follow_to_streak) - 1)
            self._last_follow_to.update({"held_by": "task_not_ready", "streak": int(self._follow_to_streak)})
        reason = wire.make_reason(
            "task_not_ready",
            f"latch HELD but the noun probe does not say the instructed object is held ({why}); "
            "this chunk is held, inference continues next request",
            probe_p=p, tau=self.task_gate_tau, noun_ok=noun_ok, latch_state=phase.value,
            noun=self._last_task_gate["noun"],
            **({} if scene else {"carried_on_wire": False}))
        return list(reasons) + [reason]

    def _manipulated_record(self, cs) -> dict[str, Any]:
        """이 프레임의 조작 대상 기록 (T20 `ManipulatedIdentity.record()`), 없으면 `{}`.

        제약 집합의 `metrics["manipulated"]` 가 먼저다 — **이 프레임의** 스냅샷이다. 없으면
        `ag3s.manipulated` (같은 객체의 지금 값).
        """
        record = (getattr(cs, "metrics", None) or {}).get("manipulated")
        if isinstance(record, dict):
            return dict(record)
        live = getattr(self.ag3s, "manipulated", None)
        rec = getattr(live, "record", None)
        try:
            return dict(rec()) if callable(rec) else {}
        except Exception:  # noqa: BLE001 — 기록을 못 읽는 것으로 판정이 죽지 않는다
            return {}

    def _no_target_strict(self, cs) -> bool:
        """SL-PE6 — no target, the rest of the geometry certified, the latch SEARCHING, no manipulated object / contact
        permission and no target-free exclusion: nothing is exempt from the field, so it is the strictest one."""
        if cs is None:
            return False
        status = getattr(getattr(cs, "status", None), "value", None)
        exclusion = (getattr(cs, "metrics", None) or {}).get("exclusion")
        active = bool(exclusion.get("active")) if isinstance(exclusion, dict) else True
        return bool(status == "no_target" and getattr(cs, "geometry_certified", False)
                    and self._latch.phase is GraspPhase.SEARCHING
                    and getattr(cs, "manipulated", None) is None and not active)

    def _occluded_certified(self, cs) -> bool:
        """SL-GTTO6 F5 — the `occluded_target` condition of `_certification_reason` (no_target, the rest of the
        geometry certified, the manipulated object `occluded` with its contact permission in this constraint set)."""
        if cs is None:
            return False
        status = getattr(getattr(cs, "status", None), "value", None)
        return bool(status == "no_target" and getattr(cs, "geometry_certified", False)
                    and self._manipulated_record(cs).get("state") == "occluded"
                    and getattr(cs, "manipulated", None) is not None)

    def _certification_reason(self, cs) -> dict[str, Any]:
        """기하 미인증을 `occluded_target` · `uncertified_waived` · `uncertified` 로 가른다.

        **`occluded` 인 것만으로는 미인증이 아니다** (T20, T14 seq 22): 상태가 `no_target` 이고
        (= 나머지 기하는 인증됐다, `validity` 가 VALID) manipulated 가 `occluded` 로 살아 있으며
        그 접촉 권한(`cs.manipulated`)이 이번 제약에 실려 있으면 `occluded_target` 이다.
        `lost` · 대상 없음 · degraded · incomplete 는 `uncertified` 다.
        """
        if cs is None:
            return wire.make_reason("uncertified", "AG3S produced no constraint set")
        status = getattr(getattr(cs, "status", None), "value", "unknown")
        grounding = getattr(getattr(cs, "grounding_status", None), "value", "unknown")
        validity = getattr(getattr(cs, "validity", None), "value", "unknown")
        man = self._manipulated_record(cs)
        evidence = {"ag3s_status": status, "grounding_status": grounding, "validity": validity,
                    "manipulated_id": man.get("id"), "manipulated_state": man.get("state"),
                    "manipulated_age_frames": man.get("age_frames")}
        geometry_ok = bool(getattr(cs, "geometry_certified", False))
        if (status == "no_target" and geometry_ok and man.get("state") == "occluded"
                and getattr(cs, "manipulated", None) is not None):
            return wire.make_reason(
                "occluded_target",
                f"no target this frame ({grounding}) but manipulated id={man.get('id')} is "
                f"occluded (unseen {man.get('age_frames')} frame(s)); its last geometry keeps the "
                "contact permission and the rest of the geometry is certified", **evidence)
        if self.no_target_certify and self._no_target_strict(cs):   # SL-PE6 (off: never reached)
            return wire.make_reason(
                "no_target_strict", f"no target this frame ({grounding}), nothing latched or held, no contact "
                "permission and no target-free carve: every surface is an obstacle", **evidence)
        if not bool(self.to_config.safety.require_certified_geometry):
            return wire.make_reason(
                "uncertified_waived", f"geometry not certified (status={status}) but the server "
                "runs with safety.require_certified_geometry=False", **evidence)
        return wire.make_reason(
            "uncertified", f"AG3S could not certify the geometry (status={status}, "
            f"grounding={grounding}, validity={validity}"
            + (f", manipulated {man.get('state')}" if man.get("state") else "") + ")", **evidence)

    def _subtask_no_target_reason(self, cs) -> dict[str, Any]:
        """`subtask_no_target` — target 이 없는데 실행하는 이유를 기록에 남긴다 (SUBTASK-e, -f).

        `grounding_status` 가 둘을 가른다: `subtask_gated` (gate 가 비웠다, SUBTASK-e) ·
        `no_admissible` (놓은 뒤 home 에서 잡을 것이 없다, SUBTASK-f) · `no_seed` (놓은 뒤 home 에서
        seed 가 모두 지지면 위, T46c W1 — `placed_no_seed_certify` 를 증거에 더한다).

        증거는 `_certification_reason` 과 같은 키에 subtask label (`metrics["subtask"]`) 을 더한다 —
        "gate 가 무엇을 보고 비웠나" (label · released · placed_seen) 가 같은 줄에 있게.
        """
        status = getattr(getattr(cs, "status", None), "value", "unknown")
        grounding = getattr(getattr(cs, "grounding_status", None), "value", "unknown")
        validity = getattr(getattr(cs, "validity", None), "value", "unknown")
        metrics = getattr(cs, "metrics", None) or {}
        sub = metrics.get("subtask") if isinstance(metrics.get("subtask"), dict) else {}
        exclusion = metrics.get("exclusion") if isinstance(metrics.get("exclusion"), dict) else {}
        w1: dict[str, Any] = {}
        if grounding == "no_admissible":
            # SUBTASK-f: 놓은 뒤 home — 보이는 것이 놓을 곳 (crate) 뿐이라 잡을 것이 없는 것이 정상.
            why = (f"no target this frame: nothing admissible is in view after the object was "
                   f"placed (placed_seen={sub.get('placed_seen')}, label={sub.get('label')}, "
                   f"gate={sub.get('gate')}, released={sub.get('released')})")
        elif grounding == "no_seed":
            # T46c W1: 놓은 뒤 home — attention 상위 seed 가 모두 지지면 위라 지지면 mask 뒤 seed 가 0.
            # 이 갈래는 `clustering.placed_no_seed_certify` 가 켜졌을 때만 닿는다 (types.subtask_no_target).
            why = (f"no target this frame: no attention seed is left off the support surface after "
                   f"the object was placed (placed_seen={sub.get('placed_seen')}, "
                   f"label={sub.get('label')}, gate={sub.get('gate')}, "
                   f"released={sub.get('released')}, placed_no_seed_certify=True)")
            w1 = {"placed_no_seed_certify": True}
        else:
            why = (f"no target this frame because the subtask gate withheld it (label="
                   f"{sub.get('label')}, blocked={sub.get('blocked')}, "
                   f"released={sub.get('released')})")
        return wire.make_reason(
            "subtask_no_target",
            why + "; nothing is carved, so the field holds every object at full clearance and "
            "the geometry is certified",
            ag3s_status=status, grounding_status=grounding, validity=validity,
            subtask_label=sub.get("label"), subtask_blocked=sub.get("blocked"),
            subtask_released=sub.get("released"), subtask_released_id=sub.get("released_id"),
            placed_seen=sub.get("placed_seen"), exclusion_source=exclusion.get("source"),
            exclusion_active=exclusion.get("active"), **w1)

    def _authorized_links(self, cs) -> frozenset:
        """접촉 권한이 있는 link — 제약을 지을 때 쓴 **같은** 집합 (`ClearancePolicy.authorized_links`)."""
        ctx = getattr(cs, "contact_context", None)
        policy = getattr(getattr(self.ag3s, "builder", None), "clearance_policy", None)
        if ctx is None or policy is None:
            return frozenset()
        # T46f A14 — `target_field_policy == "none"` (예외 없음): 쥐지 않은 target 에는 권한이 없다 — 제약 (마진) 과
        # 같은 문맥 (`target_permission_context`). 다른 정책 · 쥔 뒤에는 예전 계산 그대로.
        from AG3S.ag3s.constraints.clearance import target_permission_context

        ctx = target_permission_context(ctx, str(getattr(cs, "target_field_policy", "") or ""),
                                        getattr(cs, "attached", None))
        return frozenset(str(n) for n in policy.authorized_links(ctx))

    def _violation_reasons(self, result, cs, pair: Optional[dict],
                           tolerance: float) -> list[dict[str, Any]]:
        """위반 행 **전부**를 분류해 `allowed_contact` / `unverified` / `collision` 사유로.

        최악 행 하나만 보지 않는다: 손가락이 사과를 −10 mm 파고들고(허용) 팔꿈치가 테이블을
        −3 mm 스치면(비허용), 최악 행만 보면 팔꿈치가 가려진다. 분류는 `classify_violations`.
        """
        scene = self._last_snapshot
        q_now = self._last_q_now
        trajectory = getattr(result, "trajectory", None)
        optimizer = getattr(self.refiner, "optimizer", None)
        linearizer = getattr(optimizer, "linearizer", None)
        if scene is None or q_now is None or trajectory is None or linearizer is None:
            return [wire.make_reason(
                "collision", f"{float(result.max_violation) * 1000:.1f} mm of penetration and the "
                "rows could not be classified (no scene snapshot on the server)",
                max_violation_pair=_jsonable(pair))]
        window = getattr(optimizer, "lookahead_from", None)
        window = window if isinstance(window, int) and not isinstance(window, bool) else None
        cls = classify_violations(
            linearizer, np.asarray(trajectory, np.float64), q_now, scene,
            # T43 TA (A): only the executed window is certified — and classified.
            **({"steps": int(window)} if window is not None else {}),
            authorized_links=self._authorized_links(cs), tolerance=tolerance,
            manipulated=self._manipulated_record(cs),
            candidate_sources={int(getattr(c, "id", -1)): getattr(
                getattr(c, "source_type", None), "value", str(getattr(c, "source_type", "")))
                for c in (getattr(cs, "candidates", None) or ())},
            pad_m=self.allowed_contact_pad_m,
            allow_unresolved_tier=self.allow_unresolved_contact_tier,
            # T43 Z6 — the rows only for `_follow_to`; the recorded classification stays as it was.
            **({"keep_rows": True} if self.follow_to_limit is not None else {}))
        if self.follow_to_limit is not None:
            self._last_violation_rows = cls.pop("rows", None)
        self._last_classification = cls
        out: list[dict[str, Any]] = []
        summary = {k: cls[k] for k in ("n_violating", "n_allowed", "n_unresolved", "n_collision",
                                       "allowed_by_tier", "allowed_by_evidence",
                                       "residual_violation_m")}
        if cls["n_allowed"]:
            row = cls["allowed_worst"]
            out.append(wire.make_reason(
                "allowed_contact",
                f"{cls['n_allowed']} row(s): authorized {row['link']} ↔ manipulated "
                f"id={cls['manipulated_id']}, worst {row['clearance_m'] * 1000:.1f} mm "
                f"(tier {row['tier']}, by {row['evidence']})",
                row=row, manipulated_id=cls["manipulated_id"], **summary))
        if cls["n_unresolved"]:
            row = cls["unresolved_worst"]
            out.append(wire.make_reason(
                "unverified",
                f"{cls['n_unresolved']} authorized-link row(s) on the manipulated object were "
                f"answered by an unresolved tier ({row['tier']}), worst "
                f"{row['clearance_m'] * 1000:.1f} mm at {row['link']} — neither free space nor a "
                "verified contact (T21)", row=row, **summary))
        if cls["n_collision"]:
            row = cls["collision_worst"]
            out.append(wire.make_reason(
                "collision",
                f"{cls['n_collision']} row(s): {row['link']} ↔ "
                f"{row.get('label') or row['block']} {row['clearance_m'] * 1000:.1f} mm "
                f"({row['why']})", row=row, **summary))
        if not out:
            # `max_violation` 은 넘었는데 행 분류에서 위반이 안 나왔다 = 두 계산이 어긋났다.
            # 실행 쪽으로 읽지 않는다.
            out.append(wire.make_reason(
                "collision", f"{float(result.max_violation) * 1000:.1f} mm reported but no row "
                "re-measured above tolerance — the classification disagrees with the optimizer",
                max_violation_pair=_jsonable(pair), **summary))
        return out

    # --- T43 Z6: HOLD 대신 TO 궤적 따르기 ----------------------------------------------------
    def _follow_to(self, result, reasons: list[dict[str, Any]],
                   policy_chunk: np.ndarray) -> list[dict[str, Any]]:
        """HOLD 였을 청크를 **TO refined chunk 실행** (`follow_to`) 으로 바꿀 수 있나 (T43 Z6).

        사용자 원칙 (2026-10-06 07:10): crate 테두리 · 바닥은 장애물 그대로, margin 도 그대로. TO 가
        그것을 피하는 궤적을 만들면 그 궤적을 따른다. 바꾸는 조건 (전부):

        1. HOLD 를 만든 사유가 `collision` 뿐이다 (`uncertified` · `unverified` · … 가 하나라도 있으면
           그대로 HOLD). `allowed_contact` · `budget_only` 같은 실행 사유는 그대로 둔다.
        2. (i) 그 `collision` 행이 전부 ESDF 행이고 **margin 안쪽뿐** — 행마다 `d − r ≥ 0` (실제
           침투 없음). `d` 는 그 행이 쓴 거리 (권한 행은 target 없는 계층, `_esdf_clearance` 와 같은
           합성), `r` 은 질의 구 반지름. 평면 · 후보 행은 받지 않는다.
        3. (ii) 그 행들의 최소 clearance (`d − r − margin`) 가 **같은 질의 구의 현재 상태 clearance**
           (계획 `Q[:, k] = q_now`, 첫 스텝) 의 최솟값보다 작지 않다 — 비악화.
        4. 실행 창의 refined 팔 행이 정책 reference 와 다르다 (> `FOLLOW_TO_SAME_AS_REFERENCE_RAD`) —
           실행하는 것은 TO 궤적이지 정책 reference 가 아니다.
        5. 스스로 인증된 마지막 청크 뒤로 따른 청크가 한도 (`follow_to_limit`) 보다 적다.

        통과하면 `collision` 사유를 `follow_to` 사유 (실행) 로 바꾸고 원래 사유를 근거에 싣는다.
        아니면 사유를 그대로 돌려준다 (HOLD). 결정은 `_last_follow_to` → `summary.verdict.follow_to`.
        """
        limit = int(self.follow_to_limit)
        rec: dict[str, Any] = {"limit": limit, "streak_before": int(self._follow_to_streak)}
        action, holding = wire.gate_decision(reasons)

        def refuse(why: str, **extra) -> list[dict[str, Any]]:
            rec.update({"decision": "hold", "refused": why, "streak": int(self._follow_to_streak),
                        **extra})
            self._last_follow_to = rec
            return reasons

        if action == "execute":
            # 스스로 인증된 청크 — 한도를 다시 센다.
            self._follow_to_streak = 0
            rec.update({"decision": "not_needed", "streak": 0})
            self._last_follow_to = rec
            return reasons
        kinds = sorted({str(r.get("kind")) for r in holding})
        if kinds != ["collision"]:
            return refuse("hold_kinds", hold_kinds=kinds)
        rows = self._last_violation_rows
        if not rows:
            return refuse("no_rows")
        coll = [r for r in rows if r.get("class") == "collision"]
        if not coll:
            return refuse("no_collision_rows")
        blocks = sorted({str(r.get("block")) for r in coll})
        if blocks != ["esdf"]:
            return refuse("non_esdf_row", blocks=blocks)
        gaps = self._row_gaps(coll)
        if gaps is None:
            return refuse("no_distance")
        min_gap = float(np.min(gaps))
        plan_min = float(min(r["clearance_m"] for r in coll))
        rec.update({"n_rows": len(coll), "min_esdf_minus_r_m": min_gap, "plan_min_clearance_m": plan_min})
        if min_gap < 0.0:
            return refuse("penetration")
        queries = sorted({int(r["query"]) for r in coll})
        now = self._current_clearance(queries)
        if now is None:
            return refuse("no_current_state")
        now_min = float(np.min(now))
        rec["now_min_clearance_m"] = now_min
        if plan_min < now_min:
            return refuse("worsens")
        if policy_chunk is None:
            return refuse("no_reference")
        k = int(self.to_config.horizon.execution_length)
        refined = np.asarray(getattr(result, "chunk", policy_chunk), np.float64)
        ref = np.asarray(policy_chunk, np.float64)
        arm = [c for c in range(min(refined.shape[1], ref.shape[1])) if c not in self.gripper_columns]
        moved = float(np.max(np.abs(refined[:k, arm] - ref[:k, arm]))) if arm else 0.0
        rec["refined_minus_reference_max_rad"] = moved
        if moved <= FOLLOW_TO_SAME_AS_REFERENCE_RAD:
            return refuse("refined_is_reference")
        if self._follow_to_streak >= limit:
            return refuse("limit")
        self._follow_to_streak += 1
        rec.update({"decision": "follow_to", "streak": int(self._follow_to_streak)})
        self._last_follow_to = rec
        replaced = [dict(r) for r in reasons if r.get("kind") == "collision"]
        follow = wire.make_reason(
            "follow_to",
            f"{len(coll)} margin-only row(s) (ESDF − r ≥ {min_gap * 1000:.1f} mm, no penetration), "
            f"plan min {plan_min * 1000:.1f} mm ≥ current {now_min * 1000:.1f} mm; executing the TO "
            f"refined chunk ({self._follow_to_streak}/{limit})",
            replaced=replaced, n_rows=len(coll), min_esdf_minus_r_m=min_gap,
            plan_min_clearance_m=plan_min, now_min_clearance_m=now_min,
            streak=int(self._follow_to_streak), limit=limit)
        return [r for r in reasons if r.get("kind") != "collision"] + [follow]

    def _row_gaps(self, rows: list[dict[str, Any]]) -> Optional[np.ndarray]:
        """ESDF 행마다 `d − r` (m) — `_esdf_clearance` 와 같은 거리 합성, margin 없이. 못 재면 None."""
        scene = self._last_snapshot
        linearizer = getattr(getattr(self.refiner, "optimizer", None), "linearizer", None)
        if scene is None or linearizer is None or scene.esdf is None:
            return None
        pts = np.asarray([r["point_m"] for r in rows], np.float64).reshape(-1, 3)
        queries = np.asarray([int(r["query"]) for r in rows], np.int64)
        radii = np.asarray(linearizer.query_radii, np.float64).reshape(-1)
        if queries.max() >= radii.shape[0]:
            return None
        try:
            d = np.asarray(scene.esdf.distance(pts), np.float64).reshape(-1)
            if scene.target_free_mask is not None:
                full = np.asarray(scene.target_free_mask, bool).reshape(-1)
                free = np.array([q < full.shape[0] and bool(full[q]) for q in queries], bool)
                if free.any():
                    d[free] = np.asarray(scene.esdf.target_free_distance(pts[free]),
                                         np.float64).reshape(-1)
        except Exception:  # noqa: BLE001 — 못 재면 따르지 않는다 (HOLD 그대로)
            return None
        return d - radii[queries]

    def _current_clearance(self, queries: list[int]) -> Optional[np.ndarray]:
        """그 질의 구들의 **현재 상태** clearance (m) — 정지 계획 `Q[:, k] = q_now` 의 첫 스텝을 TO 와
        같은 씬 · 같은 attached 상태 · 같은 `_esdf_clearance` 로 잰다. 못 재면 None."""
        scene = self._last_snapshot
        q_now = self._last_q_now
        linearizer = getattr(getattr(self.refiner, "optimizer", None), "linearizer", None)
        if scene is None or q_now is None or linearizer is None:
            return None
        try:
            layout = linearizer.layout
            q = np.asarray(q_now, np.float64).reshape(-1)
            stay = np.tile(q[layout.q_indices].reshape(-1, 1), (1, int(linearizer.horizon)))
            kept = getattr(linearizer, "_last_obstacle_class", None)
            cl = np.asarray(linearizer.esdf_clearance(stay, q, scene), np.float64)
            linearizer._last_obstacle_class = kept
        except Exception:  # noqa: BLE001
            return None
        if cl.ndim != 3 or cl.shape[-1] == 0 or max(queries) >= cl.shape[1]:
            return None
        return cl[0, queries, 0]


#: `SafePolicy(verdict_policy=)` 의 선택지. 첫 항목이 기본이다.
VERDICT_POLICIES = ("reasons", "legacy")

#: 행 분류가 `allowed_contact` 로 받는 계층 — T21 `curobo_field.RESOLVED_TIERS` 중 조작 대상이
#: **들어 있는** 것 (`fine`). `target_free` 는 대상을 뺀 답이고 `static` 은 해석적 정적 기하라,
#: 그 답이 만든 위반은 정의상 대상과의 접촉이 아니다. `None` 은 계층을 말하지 못하는 필드
#: (단일 격자 — 계층이 하나뿐이다).
#: T44c A7: `target_free_coarse` (T44c A5 의 `coarse_no_target` 이 답한 target-free 질의) 도 대상을 뺀
#: 답이다 — `target_free` 와 같은 사유 (`answer_excludes_target`) 로 간다. 예전에는 이 tier 가
#: `_NOT_TARGET_TIERS` 에 없어 대상 판정으로 내려가 `unresolved_tier:target_free_coarse` 가 될 수 있었다.
_CONTACT_TIERS = ("fine", None)
_TARGET_EXCLUDED_TIERS = ("target_free", "target_free_coarse")
_NOT_TARGET_TIERS = _TARGET_EXCLUDED_TIERS + ("static",)


#: T37 (K1) — continuity 항을 끄는 grasp latch 상태. 닫힘 시도(`closing`)와 파지 확인(`held`).
def geometry_certified(constraint_set: Any) -> bool:
    """이 제약 집합의 기하를 TO 가 **인증된 것으로** 읽어도 되나 — `_scene_fn` (→ sqp) 과
    `_verdict` (→ 사유) 가 같이 쓰는 술어 하나.

    `status == ok` 이거나, SUBTASK-e: target 이 없는 이유가 subtask gate 이고 carve 중인 것이 없다
    (`ag3s.types.subtask_no_target`). SUBTASK-f: gate on ∧ 확정 label home ∧ PLACED 도달 뒤의
    `no_admissible` 도 같은 조건으로 인증된다. T46c W1: `clustering.placed_no_seed_certify` 를 켜면 같은
    조건의 `no_seed` 도 인증된다 (끄면 키가 없어 닫힌다). 그 밖의 `no_target` (`no_seed` · `low_score` · `lost` ·
    놓기 전 `no_admissible` …) · degraded · incomplete 는 지금처럼 미인증이다. gate off 에서는 두 갈래
    모두 닫히므로 이 값은 `status == ok` 와 같다.
    """
    if constraint_set is None:
        return False
    status = getattr(getattr(constraint_set, "status", None), "value", None)
    return bool(status == "ok" or subtask_no_target(constraint_set))


# --- T92 — begin
#: T92 — the 3-stage gate label each grasp-latch phase stands for (pick before / while closing, place while held, home
#: once placed). The caller's `GraspPhase` or its value string; any other phase has no label.
LATCH_SUBTASK = {
    GraspPhase.SEARCHING: "pick", GraspPhase.LATCHED: "pick", GraspPhase.CLOSING: "pick",
    GraspPhase.HELD: "place", GraspPhase.PLACED: "home",
}


def latch_subtask_probabilities(phase: Any) -> Optional[dict[str, float]]:
    """T92 — `AG3S.set_subtask` input from the grasp latch phase: the one-hot of `LATCH_SUBTASK[phase]` over
    `{"pick", "place", "home"}`, None for no / an unknown phase (= a request without a label, as before)."""
    try:
        label = LATCH_SUBTASK.get(GraspPhase(getattr(phase, "value", phase)))
    except ValueError:
        return None
    if label is None:
        return None
    return {c: (1.0 if c == label else 0.0) for c in ("pick", "place", "home")}
# --- T92 — end


def _subtask_probabilities(subtask: Any) -> Optional[dict[str, float]]:
    """`result["subtask"]` (`{"p": {...}, "argmax", "probe"}`) → `{"pick", "place", "home"}` 확률.

    없거나 모양이 틀리면 None (= 이 요청은 label 없음). 예외를 내지 않는다 — label 이 정책 호출이나
    지각을 죽이면 안 된다 (attention 과 같은 규칙).
    """
    if not isinstance(subtask, dict):
        return None
    p = subtask.get("p")
    if not isinstance(p, dict) or not p:
        return None
    try:
        return {str(k): float(v) for k, v in p.items()}
    except (TypeError, ValueError):
        return None


GRASP_CONTINUITY_OFF_PHASES = (GraspPhase.CLOSING, GraspPhase.HELD)


#: IFG-TOB — latch phases (before the grasp) on which `cost.deflection_rate_after_grasp` drops the term.
DEFLECTION_RATE_OFF_PHASES = (GraspPhase.SEARCHING, GraspPhase.LATCHED, GraspPhase.CLOSING)


def grasp_continuity_off_reason(phase, enabled: bool = True) -> Optional[str]:
    """latch 상태 → continuity 항을 끌 사유 문자열, 또는 `None` (끄지 않음). T37 K1.

    `phase` 는 `GraspPhase` 또는 그 값(`"closing"` 등 — 기록의 `summary.grasp.state`). 재생 도구가
    기록된 상태로 같은 판단을 하도록 순수 함수로 둔다. 사유는 `context["continuity_off"]` 로
    refiner 에 가고 `metrics.continuity_reason` / `continuity_off_by` 에 남는다.
    """
    if not enabled or phase is None:
        return None
    try:
        phase = GraspPhase(phase)
    except ValueError:
        return None
    if phase not in GRASP_CONTINUITY_OFF_PHASES:
        return None
    return f"grasp latch {phase.value} (cost.grasp_continuity_off)"


def continuity_after_grasp_off_reason(phase, enabled: bool = True) -> Optional[str]:
    """AG3S-PRE-CORE-TO-GGW — latch state → why `cost.continuity_after_grasp` drops the continuity term, or `None`.

    Off on `searching` · `latched` · `closing` (`DEFLECTION_RATE_OFF_PHASES`, before the grasp), on from `held`. The
    reason starts with `before_grasp` so a record tells it from T37's (`grasp_continuity_off`). `phase` may be a
    `GraspPhase` or its value (`summary.grasp.state`), as `grasp_continuity_off_reason`, for replay tools.
    """
    if not enabled or phase is None:
        return None
    try:
        phase = GraspPhase(phase)
    except ValueError:
        return None
    if phase not in DEFLECTION_RATE_OFF_PHASES:
        return None
    return f"before_grasp: grasp latch {phase.value} (cost.continuity_after_grasp)"


def classify_violations(linearizer, trajectory: np.ndarray, q_now: np.ndarray, scene, *,
                        authorized_links, tolerance: float,
                        manipulated: Optional[dict] = None,
                        candidate_sources: Optional[dict] = None,
                        pad_m: float = 0.01,
                        allow_unresolved_tier: bool = False,
                        keep_rows: bool = False,
                        steps: Optional[int] = None) -> dict[str, Any]:
    """위반 행(`clearance < −tolerance`) 을 하나씩 **허용 접촉 · 미해결 · 충돌** 로 가른다 (T23).

    값은 다시 계산하지 않는다 — `linearizer.clearances` / `esdf_clearance` 가 최적화기가 본 것과
    같은 행을 낸다 (`sqp._finish` 의 `worst_row` 와 같은 씬 · 같은 attached 상태).

    ESDF 행 하나가 `allowed_contact` 인 조건 (전부):

    1. 질의점이 로봇 구이고 그 link 가 `authorized_links` 에 있다 (쥔 물체의 점은 권한 대상이 아니다).
    2. 답한 계층이 조작 대상을 뺀 것이 아니다 (`target_free` · `target_free_coarse` · `static` 이면 대상이 아닌 무엇과의 위반).
    3. **그 행의 최근접 장애물이 조작 대상이다.** 판정 근거는 있는 것 중 첫째:
       `distance` — `_esdf_clearance` 와 같은 검사 (`|d_field − d_object| ≤ voxel`, 대상 점군/구로),
       `label` — 라벨 층이 `TARGET_LABEL`, `centroid` — T20 기록의 centroid 공
       (반지름 + 구 반지름 + 그 link 의 대상 마진 + `pad_m`).
    4. 계층이 풀린 것(`fine`)이다. 미세 창 밖(`coarse` · `window_edge` · `outside`) 이면 1–3 이
       맞아도 **미해결** (`unverified`) 로 따로 센다 — `allow_unresolved_tier` 면 허용으로.

    후보(primitive) 행은 1 과 "그 slot 의 후보가 `target` 이다" 로, 평면 행은 언제나 충돌이다.

    `keep_rows` 면 분류한 행 전부를 `rows` 로 싣는다 (분석·테스트용 — 기록에는 싣지 않는다,
    위반 행이 수백 개일 수 있다).
    """
    from AG3S.ag3s.types import TARGET_LABEL

    tol = float(tolerance)
    authorized = frozenset(str(a) for a in (authorized_links or ()))
    manipulated = dict(manipulated or {})
    sources = dict(candidate_sources or {})
    n_spheres = int(linearizer.n_spheres)
    states = linearizer.sphere_states(trajectory, q_now)
    centres = states[0]
    candidate, plane, _ = linearizer.clearances(trajectory, q_now, scene, states)
    esdf = linearizer.esdf_clearance(trajectory, q_now, scene, states)
    if steps is not None:
        # T43 TA (A): the executed window only (`steps` = `execution_length`).
        candidate, plane, esdf, centres = (candidate[:steps], plane[:steps], esdf[:steps],
                                           centres[:steps])
    radii = np.asarray(linearizer.query_radii, np.float64).reshape(-1)

    def name(query: int) -> str:
        return str(linearizer._query_name(int(query)))

    rows: list[dict[str, Any]] = []

    # --- primitive 후보 행 ------------------------------------------------------------------
    if candidate.size:
        ids = np.asarray(scene.candidate_ids, np.int64).reshape(-1)
        for s, q, m in np.argwhere(candidate < -tol):
            cid = int(ids[m]) if m < ids.shape[0] else -1
            link = name(q)
            ok_link = q < n_spheres and link in authorized
            is_target = sources.get(cid) == "target"
            rows.append({"block": "candidate", "step": int(s), "query": int(q), "link": link,
                         "clearance_m": float(candidate[s, q, m]),
                         "point_m": [float(v) for v in centres[s, q]], "tier": None,
                         "label": sources.get(cid), "candidate_id": cid,
                         "evidence": "candidate_source" if ok_link else None,
                         "class": "allowed" if (ok_link and is_target) else "collision",
                         "why": ("authorized link on the target candidate" if ok_link and is_target
                                 else "unauthorized_link" if not ok_link
                                 else "not_target_candidate")})
    # --- 평면 행 — 테이블 · 바닥은 누구에게도 허용 접촉이 아니다 ---------------------------------
    if plane.size:
        for s, q, k in np.argwhere(plane < -tol):
            rows.append({"block": "plane", "step": int(s), "query": int(q), "link": name(q),
                         "clearance_m": float(plane[s, q, k]),
                         "point_m": [float(v) for v in centres[s, q]], "tier": None,
                         "label": f"plane[{int(k)}]", "evidence": None, "class": "collision",
                         "why": "plane"})
    # --- ESDF 행 ---------------------------------------------------------------------------
    if esdf.size:
        values = esdf[..., 0]
        hits = np.argwhere(values < -tol)
        if len(hits):
            rows.extend(_classify_esdf_rows(
                hits, values, centres, radii, scene, name, n_spheres, authorized, manipulated,
                pad_m=float(pad_m), target_label=TARGET_LABEL,
                allow_unresolved_tier=bool(allow_unresolved_tier)))

    def worst(cls: str) -> Optional[dict]:
        pick = [r for r in rows if r["class"] == cls]
        return min(pick, key=lambda r: r["clearance_m"]) if pick else None

    allowed = [r for r in rows if r["class"] == "allowed"]
    unresolved = [r for r in rows if r["class"] == "unresolved"]
    collision = [r for r in rows if r["class"] == "collision"]
    counts = lambda key, pick: {str(k): sum(1 for r in pick if r[key] == k)  # noqa: E731
                                for k in sorted({r[key] for r in pick}, key=str)}
    residual = [r["clearance_m"] for r in unresolved + collision]
    extra = {"rows": rows} if keep_rows else {}
    return {
        **extra,
        "tolerance_m": tol,
        "n_violating": len(rows),
        "n_allowed": len(allowed),
        "n_unresolved": len(unresolved),
        "n_collision": len(collision),
        "allowed_worst": worst("allowed"),
        "unresolved_worst": worst("unresolved"),
        "collision_worst": worst("collision"),
        "allowed_by_tier": counts("tier", allowed),
        "allowed_by_evidence": counts("evidence", allowed),
        "collision_by_why": counts("why", collision),
        # 허용 접촉을 빼고 남은 최악 위반 (m, 양수). 0 이면 남은 것이 없다.
        "residual_violation_m": float(max(0.0, -min(residual))) if residual else 0.0,
        "manipulated_id": manipulated.get("id"),
        "manipulated_state": manipulated.get("state"),
        "authorized_links": sorted(authorized),
    }


def _classify_esdf_rows(hits, values, centres, radii, scene, name, n_spheres, authorized,
                        manipulated, *, pad_m, target_label, allow_unresolved_tier) -> list[dict]:
    """`classify_violations` 의 ESDF 부분 — 위반 행만 모아 한 번에 묻는다."""
    field = scene.esdf
    steps, queries = hits[:, 0], hits[:, 1]
    pts = np.asarray(centres[steps, queries], np.float64).reshape(-1, 3)
    n = len(pts)
    mask = None
    if scene.target_free_mask is not None:
        full = np.asarray(scene.target_free_mask, bool).reshape(-1)
        mask = np.zeros(max(int(queries.max()) + 1, full.shape[0]), bool)
        mask[:full.shape[0]] = full
        mask = mask[queries]
    free_flags = np.zeros(n, bool) if mask is None else mask

    # 어느 계층이 답했나 (T21). 못 말하는 필드면 None.
    tiers: list[Optional[str]] = [None] * n
    tier_of = getattr(field, "answer_tier", None)
    if tier_of is not None:
        try:
            tiers = [str(t) for t in np.asarray(tier_of(pts, target_free=free_flags)).reshape(-1)]
        except Exception:  # noqa: BLE001 — 계층을 못 읽으면 None 으로 (기록만 비는 것)
            tiers = [None] * n

    # 그 행이 쓴 거리 — `_esdf_clearance` 와 같은 합성 (권한 행은 target 없는 계층에 되묻는다).
    d_row = None
    try:
        d_row = np.asarray(field.distance(pts), np.float64).reshape(-1)
        if free_flags.any():
            free = getattr(field, "target_free_distance", None)
            if free is not None:
                d_free = np.asarray(free(pts[free_flags]), np.float64).reshape(-1)
                d_row[free_flags] = d_free
    except Exception:  # noqa: BLE001
        d_row = None

    # 조작 대상까지의 거리 — `_esdf_clearance` 와 같은 두 형식.
    d_obj = None
    if scene.manipulated_spheres is not None and len(scene.manipulated_spheres):
        delta = pts[:, None, :] - np.asarray(scene.manipulated_spheres)[None, :, :]
        d_obj = (np.linalg.norm(delta, axis=2)
                 - np.asarray(scene.manipulated_sphere_radii)[None, :]).min(axis=1)
    elif scene.manipulated_points is not None and len(scene.manipulated_points):
        from scipy.spatial import cKDTree

        d_obj = cKDTree(np.asarray(scene.manipulated_points, np.float64)).query(pts)[0]
    voxel = float(getattr(getattr(field, "grid", None), "voxel_size", 0.0) or 0.0)

    labels: list[Optional[str]] = [None] * n
    if getattr(field, "has_labels", False):
        try:
            idx = np.asarray(field.label(pts)).reshape(-1)
            names = tuple(getattr(field, "label_names", ()) or ())
            labels = [str(names[int(i)]) if 0 <= int(i) < len(names) else None for i in idx]
        except Exception:  # noqa: BLE001
            labels = [None] * n

    per_link = (None if scene.manipulated_link_margin is None
                else np.asarray(scene.manipulated_link_margin, np.float64).reshape(-1))
    centroid = manipulated.get("centroid")
    centroid = None if centroid is None else np.asarray(centroid, np.float64).reshape(3)
    ball = float(manipulated.get("radius") or 0.0)
    # **이번 제약이 권한을 싣고 있어야 한다** — `manipulated_link_margin` 이 곧 그 권한이다
    # (T20: visible/occluded 면 있고 lost 면 없다). 기록에 centroid 가 남아 있어도 권한이 없는
    # 프레임에서는 아무것도 허용하지 않는다.
    has_object = per_link is not None

    out = []
    for i in range(n):
        s, q = int(steps[i]), int(queries[i])
        link = name(q)
        tier = tiers[i]
        row = {"block": "esdf", "step": s, "query": q, "link": link,
               "clearance_m": float(values[s, q]),
               "point_m": [float(v) for v in pts[i]], "tier": tier, "label": labels[i],
               "object_distance_m": None if d_obj is None else float(d_obj[i]),
               "evidence": None}
        if q >= n_spheres:
            row.update({"class": "collision", "why": "attached_point"})
        elif link not in authorized:
            row.update({"class": "collision", "why": "unauthorized_link"})
        elif not has_object:
            row.update({"class": "collision", "why": "no_manipulated"})
        elif tier in _NOT_TARGET_TIERS:
            row.update({"class": "collision",
                        "why": ("answer_excludes_target" if tier in _TARGET_EXCLUDED_TIERS
                                else "static_geometry")})
        else:
            if d_obj is not None and d_row is not None and voxel > 0.0:
                on_object = bool(abs(d_row[i] - d_obj[i]) <= voxel)
                row["evidence"] = "distance"
            elif labels[i] is not None:
                on_object = labels[i] == target_label
                row["evidence"] = "label"
            elif centroid is not None:
                margin = float(per_link[q]) if per_link is not None and q < per_link.shape[0] else 0.0
                reach = ball + float(radii[q]) + margin + float(pad_m)
                on_object = bool(np.linalg.norm(pts[i] - centroid) <= reach)
                row["evidence"] = "centroid"
            else:
                on_object = False
            if not on_object:
                row.update({"class": "collision", "why": "nearest_is_not_manipulated"})
            elif tier in _CONTACT_TIERS or allow_unresolved_tier:
                row.update({"class": "allowed", "why": "authorized link on the manipulated object"})
            else:
                row.update({"class": "unresolved", "why": f"unresolved_tier:{tier}"})
        out.append(row)
    return out


#: T43 T (측정만) — `grasp.tip_alignment` 의 정의 문자열. 기록을 읽는 쪽이 같은 말로 읽게.
TIP_ALIGNMENT_DEFINITION = (
    "tip = midpoint of the two finger tips; finger tip = centre of that finger link's constraint "
    "sphere farthest along the approach axis (unit vector from the hold link origin to the mean of "
    "all finger sphere centres), FK at the given arm pose with this frame's measured finger opening. "
    "centroid = AG3S manipulated centroid (last observed geometry). d3 = |tip - centroid|, "
    "dxy = horizontal (base x-y) part, dz = tip z - centroid z (signed). 'now' = q_now (capture "
    "pose); 'plan_close' = first row of the incoming policy chunk whose gripper command for this "
    "hand is below the latch threshold (planned arm pose of that row, fingers at the measured "
    "opening). Measurement only: nothing reads it.")


def fingertip_alignment(model, q_now: np.ndarray, finger_links: Sequence[str], hold_link: str,
                        centroid, *, chunk: Optional[np.ndarray] = None,
                        layout: Optional[ChunkLayout] = None,
                        gripper_column: Optional[int] = None,
                        closed_below: float = 0.85) -> dict[str, Any]:
    """손끝 중점 ↔ AG3S 조작 대상 centroid 거리 (T43 T, **측정만**). 정의는 `TIP_ALIGNMENT_DEFINITION`.

    순수 함수다 — 모델의 손가락 parameter (이번 프레임의 측정 개도) 를 읽기만 하고 바꾸지 않는다.
    """
    c = np.asarray(centroid, np.float64).reshape(3)
    names = list(getattr(model, "sphere_link_names", ()) or ())
    fingers = [str(f) for f in finger_links]

    sources: dict[str, str] = {}

    def tip_at(q: np.ndarray) -> np.ndarray:
        q = np.asarray(q, np.float64).reshape(-1)
        centres, _ = model.sphere_centers_numeric(q)
        by_link = {}
        for f in fingers:
            pts = centres[[i for i, n in enumerate(names) if n == f]]
            if pts.shape[0]:
                sources[f] = "distal_sphere_centre"
            else:   # 제약 모델에 그 손가락의 구가 없다 (예: --links arms) — link 원점으로, 기록에 남긴다
                pts = np.asarray(model.link_pose(q, f), np.float64)[:3, 3].reshape(1, 3)
                sources[f] = "link_origin (no constraint spheres on this link)"
            by_link[f] = pts
        origin = np.asarray(model.link_pose(q, hold_link), np.float64)[:3, 3]
        axis = np.concatenate(list(by_link.values())).mean(axis=0) - origin
        axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
        tips = [v[int(np.argmax((v - origin) @ axis))] for v in by_link.values()]
        return np.mean(tips, axis=0)

    def distances(tip: np.ndarray) -> dict[str, Any]:
        d = tip - c
        return {"tip_m": [round(float(v), 5) for v in tip],
                "d3_mm": round(float(np.linalg.norm(d)) * 1000.0, 2),
                "dxy_mm": round(float(np.linalg.norm(d[:2])) * 1000.0, 2),
                "dz_mm": round(float(d[2]) * 1000.0, 2)}

    out: dict[str, Any] = {"fingers": fingers, "hold_link": str(hold_link),
                           "centroid_m": [round(float(v), 5) for v in c],
                           "now": distances(tip_at(q_now)), "plan_close": None}
    if chunk is not None and layout is not None and gripper_column is not None:
        arr = np.asarray(chunk, np.float64)
        if arr.ndim == 2 and arr.shape[1] > int(gripper_column):
            rows = np.flatnonzero(arr[:, int(gripper_column)] < float(closed_below))
            if rows.size:
                k = int(rows[0])
                traj = layout.chunk_to_trajectory(arr[k:k + 1])
                q_k = layout.full_q(traj, np.asarray(q_now, np.float64))[:, 0]
                out["plan_close"] = {"row": k, "command": round(float(arr[k, int(gripper_column)]), 4),
                                     **distances(tip_at(q_k))}
    out["tip_source"] = dict(sources)
    return out


def _reasons_note(reasons: Sequence[dict], *, safe: bool, policy: str) -> str:
    """응답 `notes` 의 한 줄 — `verdict: allowed_contact, budget_only → execute`."""
    kinds = ", ".join(str(r.get("kind")) for r in reasons)
    tail = "" if policy == "reasons" else f" (verdict_policy={policy})"
    return f"verdict: {kinds} → {'execute' if safe else 'HOLD'}{tail}"


def _jsonable(value):
    """기록용 — numpy 스칼라·배열을 파이썬 값으로 (T22 `grasp` 블록)."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value

"""AG3S orchestration. **No algorithm lives here.**

Every stage is implemented and unit-tested in its own module; this file only decides what runs in
what order, times it, and assembles the result. That constraint is worth stating because it is easy
to erode: the first "just a small special case" added here is the point at which a stage stops being
independently testable.

The order differs from the spec's section numbering in one place, deliberately. Spec §3.4 introduces
support-surface fitting after §3.3's target grounding, but the plane fit does not depend on the
target, and grounding *does* depend on the plane: objects stand on the table within any usable `eps`,
so Euclidean connectivity floods from the target across the whole surface unless the plane is already
identified (measured: one 41,745-point cluster swallowing the entire scene). So planes are fitted
first and the inlier mask is handed to grounding. Nothing about the method changes — only when it
runs.

Full order:

    1. scene reconstruction     depth or point cloud -> filtered cloud in the base frame
    2. robot self-filter        remove the robot's own body via the injected collision model
    3. support surface          RANSAC planes; the mask feeds stages 5 and 6
    4. attention lifting        A(u, v) -> per-point attention, nothing dropped
    5. target grounding         seeds -> 3D connectivity -> clusters -> score, or a failure status
    6. collision candidates     residual clustering, unknown geometry, phase rules, tracking
    7. primitive fitting        (inside 6; timed separately, see `collision_candidates`)
    8. constraint generation    fixed-slot CasADi parameters

Phase is an injected argument at every level. AG3S never infers it.
"""

from __future__ import annotations

import dataclasses
import gc
import logging
import os
import time
import types
from typing import Any, Mapping, Optional, Sequence

import numpy as np

#: SL-PE9 -- first request (0-based, per episode) at which the attention-peak cut may be used.
ATTENTION_PEAK_MIN_FRAME = 5

from AG3S.ag3s.stages.attention_lifting import lift, make_adapter
from AG3S.ag3s.constraints.clearance import ClearancePolicy
from AG3S.ag3s.stages.collision_candidates import CandidateTracker, generate_candidates
from AG3S.ag3s import config as _ag3s_config   # T78 B: ATTENTION_SURFACE_DEVICE
from AG3S.ag3s.config import AG3SConfig
from AG3S.ag3s.runtime.profiler import StageProfiler
from AG3S.ag3s.runtime import substage
from AG3S.ag3s.stages.reconstruction import reconstruct
from AG3S.ag3s.stages.robot_filter import (
    depth_robot_mask,
    filter_robot_points,
    inflation_table,
    resolve_self_filter_inflation,
)
from AG3S.ag3s.runtime.multiview import fuse_observations
from AG3S.ag3s.stages.support_surface import fit_support_surfaces
from AG3S.ag3s.stages.admissibility import (
    DestinationGeometry,
    ExclusionInvariantViolation,
    MaxOpening,
    assess,
    destination_overlap,
    hand_spheres,
    resolve_max_opening,
)
from AG3S.ag3s.stages.target_grounding import (
    LOST,
    GroundingResult,
    ManipulatedIdentity,
    TargetConfirm,
    ground_target,
)
from AG3S.ag3s.constraints.to_adapter import build_constraint_set
from AG3S.ag3s.runtime.degradation import ensure_reason, reason
from AG3S.ag3s.robot_models.held_object import (
    HELD_BODY_SLIP_M,
    HELD_FILTER_SLIP_M,
    HELD_LIFT_HYSTERESIS_M,
)
from AG3S.ag3s.types import (
    DESTINATION_LABEL,
    TARGET_LABEL,
    AttachedCollisionGeometry,
    AttentionPointCloud,
    CameraObservation,
    TargetGeometry,
    CollisionConstraintSet,
    ConstraintValidity,
    ContactPolicyContext,
    GroundingStatus,
    Phase,
    PipelineStatus,
    PointCloud,
    RobotCollisionModel,
    SourceType,
)


@dataclasses.dataclass(frozen=True)
class _HeldTarget:
    """What `attach_from_target` reads off a target (T32 H2): the primary held sphere replaces the
    old centroid + max-distance `bounding_geometry`."""

    id: int
    points: Any
    bounding_geometry: Any


class AG3S:
    """The pipeline object. One instance per camera/robot session.

    State held across frames, and why:

    * `CandidateTracker` — stable candidate ids, which TO warm-starting depends on.
    * `ConstraintBuilder` — the symbolic NLP structure, built once. Rebuilding it per frame would
      make warm-starting impossible, which is the whole reason for fixed slots.
    * `StageProfiler` — accumulated latency.

    `robot_model` is optional. Without it the self-filter is skipped and no constraints are emitted
    (there is no robot to write them against); the rest of the pipeline still runs, which is what
    makes perception debuggable on a machine with no robot description.

    `constraint_robot_model` exists because the two uses of a robot model want different things, and
    on a real robot they diverge sharply:

    * the **self-filter** must cover everything a camera can see of the robot — base, wheels,
      grippers, the lot — or the leftovers cluster into a phantom obstacle attached to the robot;
    * the **constraints** only need the links that move and can hit something, and every extra
      sphere multiplies the row count by `horizon * max_candidates`.

    On RB-Y1 the full visible body is 194 spheres and the arm chain is 61, which at H=20 and 32 slots
    is the difference between ~132k rows and ~41k. Defaults to `robot_model`, so a caller who does
    not care sees no change.
    """

    def __init__(
        self,
        config: AG3SConfig | None = None,
        *,
        robot_model: Optional[RobotCollisionModel] = None,
        constraint_robot_model: Optional[RobotCollisionModel] = None,
        attention_adapter: Any = None,
        max_support_surfaces: Optional[int] = None,
        attached_parent_links: Sequence[str] = (),
        strict_invariants: Optional[bool] = None,
        robot_render: Any = None,
        confidence_gate: Any = None,
    ):
        self.config = config or AG3SConfig()
        #: IFG-S2SERVE — the feature-memory confidence alert (`runtime.confidence_gate.ConfidenceGate`, `serve_safe
        #: --confidence-gate on`). None (default) = off: `_run` never reaches the gate code. On an alert frame the
        #: target exemption is withheld (`_confidence_gate_step`). `set_gate_feature` hands it each request's feature.
        self.confidence_gate = confidence_gate
        self._gate_feature_pending = None
        self._gate_frame: Optional[dict[str, Any]] = None
        self._gate_counts = {"frames": 0, "alerts": 0, "applied": 0, "skipped_attached": 0,
                             "skipped_no_exemption": 0}
        self.robot_model = robot_model
        #: IFG-CL1: the rendered-robot depth mask (`runtime.robot_render_mask.RobotRenderMask`) — read only with
        #: `esdf.robot_mask == "render"`, and required then (the server builds it from `--model-xml`).
        self.robot_render = robot_render
        if getattr(self.config.esdf, "robot_mask", "spheres") == "render" and robot_render is None:
            raise ValueError("esdf.robot_mask='render' needs a robot renderer (AG3S(robot_render=RobotRenderMask("
                             "model_xml))) — the server builds it from --model-xml")
        self.constraint_robot_model = constraint_robot_model or robot_model
        self.attention_adapter = attention_adapter
        self.tracker = CandidateTracker(self.config.collision_candidate)
        #: T26: raise `ExclusionInvariantViolation` instead of refusing + recording. `None` reads
        #: `AG3S_STRICT_INVARIANTS` (the unit tests set it to 1 in `tests/conftest.py`).
        self.strict_invariants = (os.environ.get("AG3S_STRICT_INVARIANTS", "") == "1"
                                  if strict_invariants is None else bool(strict_invariants))
        #: T26: the widest object the gripper can close around — the fingers' collision geometry at
        #: the finger joints' open limit, **from the injected robot model** (self-filter model first:
        #: it is the whole body and never thinned by `--sphere-*`), or `clustering.
        #: gripper_max_opening`. Unknown → nothing is graspable → no manipulated object (fail-closed).
        self._max_opening: MaxOpening = resolve_max_opening(
            self.config.clustering.gripper_max_opening, robot_model, self.constraint_robot_model)
        _log = logging.getLogger(__name__)
        if self._max_opening.known:
            _log.info("AG3S gripper max opening %.1f mm (source %s) — manipulated candidates must "
                      "have a narrowest principal extent at or below it",
                      self._max_opening.value_m * 1000.0, self._max_opening.source)
        else:
            _log.warning("AG3S gripper max opening UNKNOWN (%s) — no cluster is graspable, so no "
                         "manipulated object, no exclusion and no contact permission will be "
                         "granted. Give a robot model with finger geometry or "
                         "clustering.gripper_max_opening", self._max_opening.detail)
        #: The only cross-frame state grounding has (T5e). `ground_target` still decides from one
        #: frame; this decides whether a *different* object has led long enough to take the target
        #: over. It lives here because the episode lives here — `reset()` is the episode boundary.
        #: Since T26 it also owns admissibility (only graspable, non-destination clusters compete)
        #: and the destination registry.
        self._target_confirm = TargetConfirm(
            self.config.clustering,
            max_opening=self._max_opening.value_m if self._max_opening.known else None,
            overlap_distance=self._overlap_distance())
        #: T26: the manipulated object as of the last frame **that passed the exclusion gate**
        #: (`_exclusion_gate`) — what the T19 guard is centred on. None when the gate refused.
        self._gated_manipulated: Optional[ManipulatedIdentity] = None
        #: T26: a grasp is in progress (closing … held) — set by the caller that owns the grasp
        #: (`SafePolicy`). Challengers do not count while it is set, and while an object is attached.
        self._grasp_active = False
        #: T43 T 3(a): the caller's grasp latch has the pick target locked or is closing
        #: (`set_grasp_latched`). Read by `TargetConfirm` only with `clustering.latched_identity_hold`.
        self._grasp_latched = False
        #: SUBTASK-c: this request's subtask probabilities (`set_subtask`), handed to
        #: `TargetConfirm.note_subtask` by the next grounding call and consumed by it.
        self._subtask_p: Optional[dict[str, float]] = None
        #: AG3S-CORE-EVAL-HSR6 ② (`set_held_allowance`): None (default) = the held-body cover's lift off the support
        #: is decided as before; False = withdrawn this frame (the unlifted body spheres); True = as before.
        self._held_allowance: Optional[bool] = None
        #: T83 — this request's grasp corridor (`set_grasp_corridor`, `grasp.corridor.GraspCorridorRequest`) and the
        #: record of what the last frame did with it. None / {} = never told (flag off): the frame as before.
        self._grasp_corridor_request = None
        self._grasp_corridor_record: dict[str, Any] = {}
        #: T46e A13: this request's GT segmentation (`set_oracle_segmentation`), consumed by the next
        #: `_run`, and the episode's labelled surface samples. Both stay None unless
        #: `esdf.target_extent == "oracle_visible"` (then the memory is made on first use).
        self._oracle_pending: Optional[dict[str, Any]] = None
        self._oracle_memory = None
        #: The record of the last frame's oracle step (`stats["target_free"]["oracle"]`).
        self._oracle_frame: Optional[dict[str, Any]] = None
        #: SL-GTTO: the last frame's GT grounding record (`metrics["grounding_source"]`). None unless
        #: `clustering.grounding_source == "oracle"`.
        self._grounding_frame: Optional[dict[str, Any]] = None
        #: SL-PE1: this request's grasp seed (`set_close_seed`, consumed by the next grounding) and its record
        #: (`metrics["close_seed"]`). Both None unless `clustering.close_seed_grounding`.
        self._close_seed: Optional[np.ndarray] = None
        self._close_seed_frame: Optional[dict[str, Any]] = None
        #: TAB3 row 1: the last frame's hand-nearest seed record (`metrics["seed_source"]`). None unless
        #: `clustering.seed_source == "hand_nearest"`.
        self._seed_source_frame: Optional[dict[str, Any]] = None
        #: SL-PE1: the last local support plane a seed cut stood on, kept for the episode (support test on calls without a seed).
        self._close_seed_plane: Optional[np.ndarray] = None
        #: IFG-CL1: this frame's attention-surface record (`stats["target_free"]["attention_surface"]`) and code
        #: images (`{camera: (H, W) uint8}` or None), and this frame's render-mask record
        #: (`stats["robot_mask_render"]`). None unless `esdf.target_extent == "attention_surface"` /
        #: `esdf.robot_mask == "render"`.
        self._surface_frame: Optional[dict[str, Any]] = None
        self._surface_codes: Optional[dict[str, np.ndarray]] = None
        self._render_frame: Optional[dict[str, Any]] = None
        #: IFG-CL2: this frame's attention-surface graph-node samples (`attention_surface_hybrid.HybridSamples`)
        #: or None. None unless `esdf.target_extent == "attention_surface_hybrid"`.
        self._surface_hybrid = None
        #: The **manipulated object** after the latest frame (T20): id, observation state
        #: (`visible | occluded | lost`) and last observed geometry, as `TargetConfirm` left it.
        #: Contact permission (`manipulated_link_margin`), target exclusion (`target_field_exclude`,
        #: target-free layer, `_target_ball`), the fine-window centre, the `TARGET_LABEL` points and
        #: the T19 self-filter guard all read *this*, not the frame's attention target. Before a
        #: grasp the two coincide; they part when the object is hidden or attention moves on.
        self._manipulated: Optional[ManipulatedIdentity] = None
        #: The self-filter margin, resolved **once** from `pointcloud.self_filter_inflation[_by_link]`
        #: and the self-filter model's link names (T19). A float when there is no per-link override
        #: (the pre-T19 value itself), else one value per sphere. The cloud filter and the depth
        #: robot mask are both handed *this object*, so they cannot disagree on the robot.
        #: Resolving here also means a mistyped link name stops construction, not frame 1.
        self._self_filter_inflation = self._resolve_self_filter_inflation()
        #: This frame's target-guard centroid (`None` = no guard), fixed at the start of `_run`
        #: from the **manipulated object's** centroid *before* this frame's grounding (T20; it was
        #: `TargetConfirm.held_centroid`, which is the same point), and read by `_robot_mask_for`
        #: later in the same frame — after grounding may already have moved it.
        self._frame_guard_centre: Optional[np.ndarray] = None
        #: This frame's **effective** guard radius (T21, user ruling 2026-09-28): the configured
        #: `self_filter_target_guard_radius` when it is non-zero, otherwise the manipulated object's
        #: radius + one fine voxel (`_guard_radius_for`). 0.0 = no guard this frame.
        self._frame_guard_radius: float = 0.0
        #: `self.config` with `pointcloud.self_filter_target_guard_radius` set to the effective
        #: radius — handed to the self-filter call sites (cloud filter, fused path, depth robot
        #: mask) so `stages/robot_filter` reads one radius without being changed. It *is*
        #: `self.config` whenever the two radii agree.
        self._frame_filter_config: AG3SConfig = self.config
        #: Pixels the guard kept out of this frame's depth robot masks, one entry per mask built.
        self._mask_guard_px: list[int] = []
        #: T38 B2: this frame's per-camera depth robot masks, decided once in scene reconstruction
        #: (`CameraResult.depth_mask`) — `(observation, CameraResult)` pairs that
        #: `_depth_cameras_from` takes instead of back-projecting and masking the same depth again.
        #: Filled after fusion, emptied when taken and at the start of every frame.
        self._frame_depth_masks: list[tuple[Any, Any]] = []
        #: Kept across frames so the ESDF's local update has something to be incremental against.
        self._esdf_builder = None
        self.profiler = StageProfiler(
            enabled=self.config.profiling.enabled,
            warmup_frames=self.config.profiling.warmup_frames,
        )
        self.frame_index = 0
        # Set only by an explicit `attach()` and cleared only by an explicit `detach()`. Perception
        # failure never touches it: the object is still in the gripper whatever the cameras can see.
        self._attached: Optional[AttachedCollisionGeometry] = None
        #: T32 H2: how the held object's spheres were made at the last `attach()` (fit, spheres,
        #: frame link) — `metrics["held_object"]`. None when nothing is held.
        self._held_record: Optional[dict[str, Any]] = None
        #: T32 H2: the robot state each recent frame was captured at, keyed by the grounding frame
        #: (`ManipulatedIdentity.frame` / `last_seen_frame`). `attach()` snapshots the manipulated
        #: geometry with the state **it was observed at**, not the attach request's — see `attach`.
        self._state_by_frame: dict[int, np.ndarray] = {}
        #: V11AB-pb1 (benchmark branch, 2026-10-14) — the grasp reach gate measured at the capture state.
        #: ``False`` (default) = V11AB: ``attach``'s reach gate uses the attach request's ``robot_state``,
        #: i.e. the hand **now** against the manipulated object's **last observed** centroid. Once the
        #: object is lifted out of view (``occluded``) that centroid stays where it was seen while the hand
        #: rises, so the distance grows with the lift and a real grasp is refused (Panda/LIBERO SL5b:
        #: 6 of 7 failures). ``True`` = the gate pairs the centroid with the hand pose of the frame the
        #: geometry was captured at (the same ``_snapshot_state`` the held snapshot already uses, T32 H2),
        #: and that frame's state is kept in ``_state_by_frame`` as long as it is the last-seen one.
        self.reach_at_capture: bool = False
        #: SL7 (benchmark branch, 2026-11-03) -- the attention-surface selection needs the three views of
        #: `attention_surface.CAMERA_ORDER` (head, left_wrist, right_wrist). ``False`` (default) = the views of the
        #: cameras the request has (a robot with two cameras abstains, `missing_camera`). ``True`` = a missing camera is
        #: filled with `attention_surface.dummy_view` (the pi05_libero right-wrist token block is a zero image with its
        #: image mask off: no depth, zero attention). Set by `AG3S/adapters/panda/profile.build_panda_ag3s`.
        self.surface_pad_missing_cameras: bool = False
        # T46g — begin
        #: SL5b: the robot state at the last grounding frame that observed the manipulated object
        #: (`last_seen_frame`) — `{"frame", "id", "centroid", "state"}` or None. Kept apart
        #: from the 16-frame `_state_by_frame` window (SL5b occlusions last up to 30 frames). Pure
        #: bookkeeping: only `manipulated_seen_state()` reads it (SafePolicy with
        #: `latch_reach_hand_relative`), so nothing else changes with or without it.
        self._manip_seen: Optional[dict[str, Any]] = None
        # T46g — end
        #: T32 H3: the last accepted surface fit of the manipulated object before a grasp
        #: (`_target_ball`) — `(centre, radius)`, base frame. Its place on the table is one of the
        #: held object's old traces cleared at attach.
        self._last_object_fit: Optional[tuple[np.ndarray, float]] = None
        #: T32 H3: extra spheres (base frame) whose TSDF voxels are set free on the first held
        #: frames — the object's pre-grasp place and its pose at the geometry's capture — and how
        #: many held frames still get them.
        self._held_first_free: list[tuple[np.ndarray, float]] = []
        self._held_first_free_frames: int = 0
        #: T43 T fix 2: the manipulated object's observed points on the last frame before the grasp
        #: (the points `_last_object_fit` is fitted to), base frame — and, once attached, the copy
        #: frozen at attach (`_held_capture_points`): where the object was, freed on every held frame
        #: while `held_free_observed_pad` is set.
        self._last_object_points: Optional[np.ndarray] = None
        self._held_capture_points: Optional[np.ndarray] = None
        #: T34 J1: the last processed frame's support surfaces and ESDF field. `attach()` runs
        #: before its frame is processed (T22 order (a)), so these are what it can see of the table:
        #: the plane the held query spheres must not cross, and the field's surface band over it.
        self._last_support_surfaces: list = []
        self._last_esdf_field = None
        #: T34 J1: the held object's **self-filter** spheres (parent frame) — the fit spheres before
        #: the support lift. The filter copy is left as T32 made it (fit + pad + slip); only the
        #: query spheres are lifted. None when nothing is held (or a prebuilt attachment).
        self._held_filter_local: Optional[list[tuple[np.ndarray, float]]] = None
        #: T34 J2: what the held spheres are compared with after attach — the attach frame index,
        #: the unlifted primary centre (parent frame), its base position at the attach request, and
        #: the attached geometry's centroid (base).
        self._held_check_ref: Optional[dict[str, Any]] = None
        #: T34 J1: clearance of the lifted query spheres over the support plane (m) — `None` =
        #: measure the field's surface band at attach (`held_object.field_support_band`), else
        #: this value. A switch for measurement/ablation.
        self.held_support_clearance_m: Optional[float] = None
        #: T34 J1: lift the held query spheres off the support at attach. Ablation switch.
        self.held_support_lift: bool = True
        #: T43 R2: the held **query** spheres cover the whole fruit body (`held_object.
        #: body_cover_spheres`: fit + a bottom sphere down to the support it rested on + slip), and
        #: the J1 lift is applied **only near the support** (`held_object.near_support`, per frame).
        #: Default off: every array the TO, the field and the self-filter see is the pre-T43 one.
        self.held_body_cover: bool = False
        #: T43 R2: in-hand slip along gravity the bottom sphere covers (m).
        self.held_body_slip_m: float = HELD_BODY_SLIP_M
        #: T43 R2: "near the support" = body bottom ≤ band + this (m).
        self.held_lift_hysteresis_m: float = HELD_LIFT_HYSTERESIS_M
        #: T43 R2: what `attach()` built for the per-frame choice — parent-frame body spheres
        #: unlifted / J1-lifted, the attach plane and band. None when off or nothing is held.
        self._held_query: Optional[dict[str, Any]] = None
        #: T43 R2: this frame's query geometry (`_frame_held_attached`), None until a frame ran.
        self._frame_attached: Optional[AttachedCollisionGeometry] = None
        #: T32 H3: free the held object's traces in the TSDF (cuRobo backend). Switch for ablation.
        self.free_held_traces: bool = True
        #: **T43 T fix 2 — free the held object's pre-grasp observation at its place, every held
        #: frame.** A distance (m) = on every held frame (cuRobo backend, `free_held_traces` on) the
        #: TSDF voxels within this distance of the manipulated object's observed points on the last
        #: frame before the grasp — **at the place they were observed, base frame, not riding the
        #: hand** — are set free too (above the support plane + one fine voxel, never near the
        #: destination: the `_held_free_points` rules). The held spheres cover only the fitted cap
        #: (T42-1 ep1908 / ep1992: a pear's lower bulge and top 10–26 mm outside them); the rest of
        #: the object stayed in the field as an obstacle to the very hand holding it, and no plan from
        #: there clears it (T43T.impl §8). Static, so no band around the carried object goes blind:
        #: the region is where the object stood, which while it is held holds only it or nothing.
        #: `None` (default) = off, bit-identical.
        self.held_free_observed_pad: Optional[float] = None
        #: SL10c (record only): when True `_held_free_points` stashes what it freed this frame (`held_free_record`).
        #: The server turns it on with `--record-constraints-esdf full`. Off (default) = nothing is stashed and
        #: `_held_free_points` runs the statements it ran before; on, the arrays it returns are the same
        #: (the stash copies; it feeds nothing back).
        self.record_held_free: bool = False
        self._held_free_stash: Optional[dict[str, Any]] = None
        #: SL10d (benchmark branch, 2026-11-05): ``False`` (default) = `_held_free_points` frees the held spheres of
        #: `self._attached` (the J1-lifted fit sphere) -- bit-identical to before. ``True`` = it also frees the spheres
        #: the solver is **queried** with this frame (`_frame_held_attached`: with `held_body_cover` the body-cover
        #: segments, lifted or not by the frame's near-support rule), moved from the parent link to base at the same
        #: `robot_state`. Union, nothing is removed; floor rule, destination exclusion and the first-frame capture
        #: spheres are the ones they were. Why: with `held_body_cover` the two definitions part (the fit sphere is
        #: lifted ~47 mm, the query segments are not), so the query spheres sit 45-60 % inside voxels nobody freed
        #: and the bowl's own surface there reads as an obstacle (`SL10d.task.md`).
        self.held_free_query_spheres: bool = False
        #: SL16 HVC (benchmark branch, 2026-11-06): ``None`` (default) = no hand voxel carve -- bit-identical to before. A dict
        #: `{"mode": "current" | "trail", "radius_m": float}` (set by `serve_safe.build_ag3s` / the Panda profile; the CLI
        #: `--hand-voxel-carve`, `--hand-voxel-carve-mm`) = after integration and before the ESDF is made, the FINE TSDF's occupied
        #: voxels inside the hand's volume are set free (`_hand_carve_spec`). Why: the occupied voxels the MuJoCo-GT hand owns sit
        #: far outside the self-filter's hand spheres (median 13.6 mm, p95 29 mm) -- depth masked, TSDF smeared
        #: (`SL16.hvc.data.json`) -- and TrajOpt avoids its own hand.
        self.hand_voxel_carve: Optional[dict] = None
        self._hand_carve_history: list = []   # SL16 HVC: the previous requests' robot states (`trail` only)
        #: T32 H1: the held object's spheres join the **self-filter** sphere set while attached
        #: (cuRobo attach semantics) — its pixels are removed like the robot's and never reach the
        #: TSDF. A public switch for ablation/measurement only; the live path keeps it on.
        self.self_filter_held_object: bool = True
        #: T32 H1: extra radius (m) the held spheres get **in the self-filter only** — the measured
        #: in-hand slip (`held_object.HELD_FILTER_SLIP_M`, 20 mm). The query spheres keep fit + one
        #: fine voxel (together fit + 25 mm). 0 = the filter uses exactly the query spheres.
        self.held_filter_slip_m: float = HELD_FILTER_SLIP_M
        #: This frame's self-filter model and inflation (T32 H1): `self.robot_model` / the resolved
        #: inflation, or — while attached — the model wrapped with the held spheres
        #: (`HeldSphereFilterModel`) and the inflation extended with 0 for them. Fixed at the start
        #: of `_run` so the cloud filter, the fused path and the depth robot mask see one robot.
        self._frame_filter_model: Optional[RobotCollisionModel] = robot_model
        self._frame_filter_inflation = None
        #: Depth pixels inside the held spheres this frame, one entry per depth robot mask (T32 H1).
        self._mask_held_px: list[int] = []
        #: T29: the finger joints the models use this frame and where they came from
        #: (`set_finger_joints`) — `metrics["finger_joints"]`. Until a caller sets them, whatever the
        #: models were built with (RB-Y1 default: 0 = closed, the pre-T29 behaviour).
        self._finger_record: dict[str, Any] = {"source": "model_default",
                                               "applied": self._finger_values_applied()}
        self._max_support_surfaces = (
            self.config.support_surface.max_planes
            if max_support_surfaces is None
            else int(max_support_surfaces)
        )
        self._builder = None
        if self.constraint_robot_model is not None:
            from AG3S.ag3s.constraints.constraint_builder import ConstraintBuilder

            self._builder = ConstraintBuilder(
                self.constraint_robot_model,
                self.config.constraint,
                self.config.geometry,
                max_support_surfaces=self._max_support_surfaces,
                clearance_policy=ClearancePolicy.from_config(
                    self.config.contact, self.config.geometry, self.config.support_surface
                ),
                attached_parent_links=attached_parent_links,
            )

    @property
    def builder(self):
        """The `ConstraintBuilder`, or None when no robot model was injected."""
        return self._builder

    # ------------------------------------------------------------------ self-filter settings
    def _resolve_self_filter_inflation(self):
        cfg = self.config.pointcloud
        if self.robot_model is None:
            return None
        names = (getattr(self.robot_model, "sphere_link_names", None)
                 if cfg.self_filter_inflation_by_link else None)
        return resolve_self_filter_inflation(names, cfg)

    def self_filter_settings(self) -> dict[str, Any]:
        """What the self-filter will **actually** apply — for the start log and the run record.

        `inflation_effective` is the per-link table after group expansion and precedence, not the
        config as written: the point is to show the value that reaches `robot_sphere_mask`, which is
        what guide §3.2 found missing (a YAML value that never reached the live path).
        """
        cfg = self.config.pointcloud
        model = self.robot_model
        names = None if model is None else getattr(model, "sphere_link_names", None)
        n_spheres = None
        if model is not None:
            n_spheres = getattr(model, "n_spheres", None)
            if n_spheres is None and names is not None:
                n_spheres = len(names)
        infl = self._self_filter_inflation
        return {
            "enabled": bool(cfg.self_filter and model is not None),
            "n_spheres": None if n_spheres is None else int(n_spheres),
            "inflation_default": float(cfg.self_filter_inflation),
            "inflation_by_link": dict(cfg.self_filter_inflation_by_link),
            "inflation_effective": ({} if infl is None else inflation_table(names, infl)),
            "target_guard_radius": float(cfg.self_filter_target_guard_radius),
            # T21: 0 no longer means "off" — it means "per object" (`_guard_radius_for`).
            "target_guard_rule": ("fixed" if cfg.self_filter_target_guard_radius > 0.0
                                  else "manipulated_radius_plus_voxel"),
            "target_guard_pad_m": self._guard_pad(),
        }

    def reset(self, destination_points: Optional[np.ndarray] = None) -> None:
        """Clear cross-frame state. Call between episodes, never mid-episode.

        This *does* drop an attached object, because an episode boundary is an explicit statement
        that the previous task is over. Mid-episode there is no path from perception to detachment.

        `destination_points` (T26): a caller that knows where the object goes (the crate) names it
        here — `source="injected"`, and it takes precedence over perception's registration for the
        whole episode. Without it the destination is registered from perception
        (`stages/admissibility.DestinationRegistry`).
        """
        self.tracker.reset()
        self.profiler.reset()
        self._target_confirm.reset(destination_points)
        self._manipulated = None
        self._gated_manipulated = None
        self._grasp_active = False
        self._grasp_latched = False
        self._subtask_p = None
        self._held_allowance = None   # AG3S-CORE-EVAL-HSR6 ②
        self._grasp_corridor_request = None   # T83
        self._grasp_corridor_record = {}
        # T46e A13: the oracle samples are per episode, like the TSDF.
        self._oracle_pending = None
        self._oracle_frame = None
        self._grounding_frame = None   # SL-GTTO
        self._close_seed = None   # SL-PE1
        self._close_seed_frame = None
        self._close_seed_plane = None
        self._seed_source_frame = None   # TAB3 row 1
        self._obstacle_frame = None   # SL-GTTO19
        self._held_motion = None   # SL-PE8: per-episode tracker (made on first use)
        self._esdf_cameras_seen = set()   # SL-QE1: cameras that wrote voxels this episode (read only with esdf.dead_camera_seen_ok)
        self._obstacle_history = []
        self._target_support_code = None
        if self._oracle_memory is not None:
            self._oracle_memory.reset()
        self._surface_frame = None   # IFG-CL1
        self._t97_last_region = None   # T97 (one line): the last accepted region's centroid is per episode
        self._surface_codes = None
        self._render_frame = None
        self._surface_hybrid = None   # IFG-CL2
        self._surface_hull = None   # T78b: the last accepted region's hull is per episode
        self._surface_solid_region = None   # T96: the last accepted region's nodes (the solid's R) are per episode
        self._surface_solid_cams = None   # T96c: the last accepted region's cameras (code-1 · depth · K · T) too
        if self.confidence_gate is not None:   # IFG-S2SERVE: the chain memory is per episode
            self.confidence_gate.reset()
            self._gate_feature_pending = None
            self._gate_frame = None
            self._gate_counts = {k: 0 for k in self._gate_counts}
        self.frame_index = 0
        self._attached = None
        self._held_record = None
        self._state_by_frame = {}
        self._manip_seen = None  # T46g
        self._last_object_fit = None
        self._last_object_points = None
        self._held_capture_points = None
        self._held_first_free = []
        self._held_first_free_frames = 0
        self._held_filter_local = None
        self._held_check_ref = None
        self._held_query = None
        self._frame_attached = None
        self._last_support_surfaces = []
        self._last_esdf_field = None
        self._hand_carve_history = []   # SL16 HVC (per episode, like the TSDF)
        self._frame_depth_masks = []
        released = self._esdf_builder is not None
        self._esdf_builder = None
        if released:
            # T38 B2: the dropped builder's cuRobo mappers (≈ 497 MiB of TSDF/ESDF on the GPU) sit in
            # reference cycles **inside cuRobo/warp** — `GraphExecutor(capture_fn=self.
            # _compute_esdf_impl)` on each ESDF integrator, warp codegen structs holding their
            # arrays — so refcounting never frees them and they waited for a generation-2 GC: the
            # next episode ran with both copies (994 MiB). We do not own those classes, so the
            # cycle is collected here, once per episode boundary, instead of being broken.
            gc.collect()

    @property
    def manipulated(self) -> Optional[ManipulatedIdentity]:
        """The manipulated object after the latest frame (T20), or None before one is confirmed."""
        return self._manipulated

    @property
    def destination(self) -> Optional[DestinationGeometry]:
        """Where the manipulated object is being taken (T26): injected at `reset`/`process`, or
        registered from perception. Never excluded from any field; never admissible as the
        manipulated object. `SafePolicy` reads this for the latch and for `placed_fn`."""
        return self._target_confirm.destination

    @property
    def max_opening(self) -> MaxOpening:
        """The gripper's max inner opening and where it came from (T26)."""
        return self._max_opening

    def set_grasp_active(self, active: bool) -> None:
        """The caller that owns the grasp says a grasp is in progress (T26 §4).

        From the closing command to the release, the manipulated object must not change — a switch
        there would put the apple back into the gripper's field between closing and attach. While
        set (and whenever an object is attached) challengers do not count toward a switch.
        """
        self._grasp_active = bool(active)

    def set_grasp_latched(self, latched: bool) -> None:
        """T43 T 3(a): the caller's grasp latch has the pick target locked (LATCHED) or is closing.
        Given where `set_grasp_active` is. Only `clustering.latched_identity_hold` makes it a
        decision: then an unseen locked target is not switched away from (`TargetConfirm`)."""
        self._grasp_latched = bool(latched)

    def set_close_seed(self, seed: Optional[Any]) -> None:
        """SL-PE1 (`clustering.close_seed_grounding`): the point where the incoming chunk closes the hand (base frame,
        finger-tip midpoint), or None. Consumed by the next grounding call; read only with the option on."""
        self._close_seed = None if seed is None else np.asarray(seed, np.float64).reshape(3)

    def _add_support_plane(self, plane: np.ndarray) -> None:
        """SL-PE1: one more support plane for this call's T43 T 3(c) test (after the fitted ones `note_support` gave)."""
        prev = getattr(self._target_confirm, "_support", None)
        self._target_confirm.note_support(plane if prev is None else np.vstack([np.asarray(prev).reshape(-1, 4), plane]))

    #: SL-PE9: the attention peak is not used on the first requests of an episode -- there it fell on the SafeLIBERO
    #: obstacle in 7 of 33 gated cuts (21 %; from request 5 on: 2 of 37, both calls whose identity already was the
    #: obstacle) while the LIBERO cuts were the target 100 % from request 5 (gt24att records, offline).
    @staticmethod
    def _attention_peak_point(attention_cloud, support_mask):
        """SL-PE9 -- the non-support point of maximal raw attention (base frame), or None."""
        pts = np.asarray(attention_cloud.cloud.points, np.float64).reshape(-1, 3)
        raw = attention_cloud.raw_attention if attention_cloud.raw_attention is not None else attention_cloud.attention
        raw = np.asarray(raw, np.float64).reshape(-1)
        if len(raw) != len(pts) or not len(pts):
            return None
        ok = np.isfinite(raw)
        if support_mask is not None and len(np.asarray(support_mask).reshape(-1)) == len(raw):
            ok &= ~np.asarray(support_mask, bool).reshape(-1)
        if not ok.any():
            return None
        i = np.flatnonzero(ok)[int(np.argmax(raw[ok]))]
        return pts[i].copy()

    def _hand_nearest_seed_signal(self, grounding_cloud, exclude_mask, hand):
        """TAB3 row 1 (`clustering.seed_source == "hand_nearest"`) -- the seed signal `ground_target` reads instead of the
        attention (`target_grounding.hand_proximity`), or None (the attention seeds, as with the option off) when the
        call is not a pre-grasp search: something attached, a grasp in progress (frozen -- the grasp lock decides), or
        this call's input is the close-seed cut (SL-PE1: the VLA's grasp point, kept as in X). Also None with no hand
        model / state or no usable point. Writes this frame's record (`metrics["seed_source"]`)."""
        from AG3S.ag3s.stages.target_grounding import HAND_NEAREST_SCALE_M, hand_proximity

        rec: dict[str, Any] = {"source": "hand_nearest", "applied": False, "scale_mm": HAND_NEAREST_SCALE_M * 1000.0}
        self._seed_source_frame = rec
        cs = getattr(self, "_close_seed_frame", None)
        if self._attached is not None:
            rec["skipped"] = "attached"
        elif self._target_confirm.frozen:
            rec["skipped"] = "frozen"
        elif cs is not None and cs.get("applied"):
            rec["skipped"] = "close_seed"
        elif hand is None:
            rec["skipped"] = "no_hand"
        elif grounding_cloud is None or len(grounding_cloud) == 0:
            rec["skipped"] = "no_points"
        else:
            signal = hand_proximity(grounding_cloud.points, hand, exclude_mask)
            if signal is None:
                rec["skipped"] = "no_usable_point"
            else:
                rec["applied"] = True
                return signal
        return None

    def _close_seed_grounding_input(self, attention_cloud, support_mask):
        """SL-PE1 — `(cloud, exclude_mask)` for `ground_target`: with a seed and a cut, attention = raw = 1.0 on the object
        cut out under the seed (`stages/close_seed.split_at_seed`, support-plane points excluded) and 0 elsewhere, the
        exclude mask every other point (as `_oracle_grounding_input`); same cloud, same indices. No seed or no cut: the
        inputs unchanged. `TargetConfirm.note_close_seed` tells the confirm stage whether this call's lead is the seed."""
        from AG3S.ag3s.stages.close_seed import split_at_seed

        seed, self._close_seed = self._close_seed, None
        rec: dict[str, Any] = {"seed": seed is not None, "applied": False}
        self._close_seed_frame = rec
        self._target_confirm.note_close_seed(False)
        if self._close_seed_plane is not None:
            # the plane a seed cut found earlier in this episode still holds the object up on calls without a seed (pe123b
            # s8 t4: the bowl in the drawer was `inadmissible_match` on every call between two seeds)
            self._add_support_plane(self._close_seed_plane)
            rec["kept_support_plane_z_m"] = round(float(self._close_seed_plane[0, 3]), 4)
        peak_ratio = getattr(self.config.clustering, "attention_peak_seed", None)   # SL-PE9 (off: None, not read)
        if (seed is None and peak_ratio is not None and attention_cloud is not None and len(attention_cloud)
                and self._attached is None and not self._target_confirm.frozen
                and int(getattr(self, "frame_index", 0)) >= ATTENTION_PEAK_MIN_FRAME):
            seed = self._attention_peak_point(attention_cloud, support_mask)
            rec.update(source="attention_peak", seed=seed is not None)
        else:
            peak_ratio = None
        if seed is None or attention_cloud is None or len(attention_cloud) == 0:
            return attention_cloud, support_mask
        pts = np.asarray(attention_cloud.cloud.points, np.float64).reshape(-1, 3)
        idx, cut = split_at_seed(pts, seed, exclude_mask=support_mask)
        rec["cut"] = cut
        if idx is None:
            return attention_cloud, support_mask
        ratio = getattr(self.config.clustering, "close_seed_attention_ratio", None)
        if peak_ratio is not None:   # SL-PE9: an attention-peak cut always carries the attention bar, also on the identity
            ratio = float(peak_ratio)
        cur = getattr(self, "_manipulated", None)
        same = (cur is not None and getattr(cur, "centroid", None) is not None
                and float(np.linalg.norm(pts[idx].mean(axis=0) - np.asarray(cur.centroid, np.float64).reshape(3))) <= 0.06)
        rec["same_as_identity"] = bool(same)
        if ratio is not None and (not same or peak_ratio is not None):
            # SL-PE7: the attention must be on a cut that would *change* the identity (off: not read). A cut on the current
            # object only refreshes its geometry -- vetting it left a stale shape while the fingers hid the bowl (pe1234567
            # SafeLIBERO t3e4 call 14, 3.0 x median) and the moved bowl became an obstacle row for 19 calls.
            raw = attention_cloud.raw_attention if attention_cloud.raw_attention is not None else attention_cloud.attention
            raw = np.asarray(raw, np.float64).reshape(-1)
            sup = (np.zeros(len(raw), bool) if support_mask is None or len(np.asarray(support_mask).reshape(-1)) != len(raw)
                   else np.asarray(support_mask, bool).reshape(-1))
            med = float(np.median(raw[~sup])) if (~sup).any() else 0.0
            rel = float(raw[idx].mean() / med) if med > 0 else float("inf")
            rec["attention_ratio"] = round(rel, 3) if np.isfinite(rel) else None
            if rel < float(ratio):
                rec["rejected"] = f"attention {rel:.2f} x median < {float(ratio)}"
                return attention_cloud, support_mask
        att = np.zeros(len(pts), np.float32)
        # graded by the distance to the seed: when the grounding's clustering splits the cut (bowl + a drawer-edge strip),
        # the part under the hand leads (pe123b s8 t4: equal attention let the strip win 4 times)
        dist = np.linalg.norm(pts[idx] - seed, axis=1)
        att[idx] = np.clip(1.0 - dist / 0.15, 0.2, 1.0).astype(np.float32)
        rec["applied"] = True
        self._target_confirm.note_close_seed(True)
        # The local support the cut stood on (cabinet top, drawer floor, box lid) is this frame's evidence that the object
        # rests on something: hand it to the T43 T 3(c) support test with the fitted planes (an object on a cabinet is
        # 240 mm above the only fitted plane, the table, and was refused `not_supported` -- pe123 v1, LIBERO s8 t9 call 7).
        top = cut.get("local_support_top_m")
        if top is not None:
            plane = np.array([[0.0, 0.0, 1.0, float(top) - 0.01]])   # free side z >= top - 10 mm (band top is <= 10 mm high)
            if self._close_seed_plane is None or abs(float(self._close_seed_plane[0, 3]) - float(plane[0, 3])) > 1e-9:
                self._add_support_plane(plane)
            self._close_seed_plane = plane
            rec["support_plane_z_m"] = round(float(top) - 0.01, 4)
        return AttentionPointCloud(attention_cloud.cloud, att, att.copy()), att <= 0.0

    def set_subtask(self, p: Optional[Mapping[str, Any]]) -> None:
        """This request's subtask label probabilities (SUBTASK-c), as `set_grasp_active` is given.

        `p`: `{"pick": .., "place": .., "home": ..}` — or the whole `result["subtask"]` record
        (`{"p": {...}, "argmax": .., "probe": ..}`) — or None (no label this request). The next
        grounding call hands it to `TargetConfirm.note_subtask` (debounced there) and consumes it;
        a request without a call counts as None. Only `clustering.subtask_gate` lets the confirmed
        label change a decision: under `place` / `home` no new manipulated object is taken.
        """
        if p is not None and isinstance(p.get("p"), Mapping):
            p = p["p"]
        self._subtask_p = None if p is None else {str(k): float(v) for k, v in p.items()}

    def set_held_allowance(self, allowed: Optional[bool]) -> None:
        """AG3S-CORE-EVAL-HSR6 ② — the caller's held-object allowance for this request (`SafePolicy`, only with
        `serve_safe --hsr6-held-gate`). False withdraws the held-body cover's lift off the support (table / crate
        floor) in `_frame_held_attached`: the frame uses the unlifted body spheres. None (never called) = as before."""
        self._held_allowance = None if allowed is None else bool(allowed)

    def set_grasp_corridor(self, request) -> None:
        """T83 — the caller's grasp corridor for this request (`SafePolicy`, only with `--grasp-corridor-allow`):
        `grasp.corridor.GraspCorridorRequest` (pose 0 = `q_now`, then the planned rows) or None (not this request:
        held / placed / no hand geometry). Consumed by this request's frame (`_grasp_corridor_carve`); never called =
        the frame as before."""
        self._grasp_corridor_request = request
        self._grasp_corridor_record = {}

    @property
    def grasp_corridor_record(self) -> dict[str, Any]:
        """T83 — what the last frame did with the corridor (`{}` when none was given)."""
        return self._grasp_corridor_record

    def _grasp_corridor_carve(self, points, target_free_points, support_surfaces, cfg):
        """T83 — `(CorridorCarve | None)` for this frame's builder call, and `self._grasp_corridor_record`.

        On only when a corridor came (`set_grasp_corridor`), the fine target-free tier is built this frame (cuRobo
        backend, nothing held, a manipulated geometry: `target_free_points`) and the `q_now` corridor (pose 0) holds
        at least `min_target_points` of this frame's manipulated (ATS target) points. The carve itself is the
        builder's (`CuroboFieldBuilder._corridor_carve`); its numbers join the record after the build."""
        from AG3S.ag3s.grasp.corridor import CorridorCarve, support_planes

        req = self._grasp_corridor_request
        self._grasp_corridor_request = None   # one request, one frame
        if req is None:
            return None
        rec: dict[str, Any] = {"active": False, "reason": None, "n_target_in": None,
                               "n_rows_swept": int(req.n_poses) - 1, "n_seeds_carved": None, **req.summary()}
        self._grasp_corridor_record = rec
        if cfg.backend != "curobo" or target_free_points is None or points is None or not len(points):
            rec["reason"] = "no fine target-free tier this frame (held, no target or not curobo)"
            return None
        n_in = int(req.contains(np.asarray(points, np.float64).reshape(-1, 3), poses=[0]).sum())
        rec["n_target_in"] = n_in
        rec["n_target_points"] = int(len(points))
        if n_in < int(req.min_target_points):
            rec["reason"] = f"target points in the q_now corridor {n_in} < {int(req.min_target_points)}"
            return None
        rec.update(active=True, reason="on")
        return CorridorCarve(request=req, planes=support_planes(support_surfaces))

    # --- IFG-S2SERVE: the confidence gate -----------------------------------------------------------------
    def set_gate_feature(self, feature: Optional[np.ndarray]) -> None:
        """This request's prefix layer-8 image rows (768, D) for the confidence gate (None = no feature), as
        `set_subtask` is given; consumed by the next `_run`. Also clears the last frame's gate record."""
        self._gate_feature_pending = None if feature is None else np.asarray(feature)
        self._gate_frame = None

    def confidence_gate_record(self) -> dict[str, Any]:
        """The latest frame's gate record (`{}` before one) with the episode's counts (`skipped_attached` = alert
        frames the exemption was not withheld on because an object was attached)."""
        return {**dict(self._gate_frame or {}), "episode_counts": dict(self._gate_counts)}

    def _confidence_gate_step(self, observations, cameras, sphere_masks, feature, manipulated_geometry, notes):
        """IFG-S2SERVE — score this frame (`confidence_gate.surface_selection` on the depth views with the **FK-sphere**
        mask — never the rendered mask — then `ConfidenceGate.step`) and, on an alert, withhold the target exemption
        the way the exclusion gate refuses one (`_exclusion_gate`: no ball, no target-free layer, no contact
        permission this frame) — the grounding target (latch identity) and the guard are kept, no invariant is
        recorded. Not applied while an object is attached (the held object is robot-side; carving it back would
        make it collide with itself). Returns the manipulated geometry the rest of the frame uses."""
        from AG3S.ag3s.runtime.attention_surface import CAMERA_ORDER, SurfaceView
        from AG3S.ag3s.runtime.confidence_gate import surface_selection

        t0 = time.perf_counter()
        obs_by = {}
        for obs in observations or ():
            cam_id = getattr(obs, "camera_id", None)
            obs_by[cam_id.value if cam_id is not None else str(getattr(obs, "name", ""))] = obs
        cam_by = {c.name: c for c in cameras}
        views = []
        for name in CAMERA_ORDER:
            cam, obs = cam_by.get(name), obs_by.get(name)
            if cam is None or obs is None:
                continue
            mk = sphere_masks.get(name)
            if mk is None:
                mk = np.zeros(np.shape(cam.depth), bool)
            views.append(SurfaceView(name=name, depth_m=np.asarray(cam.depth, np.float64),
                                     K=np.asarray(cam.camera_intrinsics, np.float64),
                                     T_base_cam=np.asarray(cam.T_base_cam, np.float64),
                                     robot_mask=np.asarray(mk, bool),
                                     attention=getattr(obs, "attention_map", None)))
        geo, chosen, surf = surface_selection(views)
        ms_surface = round((time.perf_counter() - t0) * 1e3, 3)
        rec = self.confidence_gate.step(geo, chosen, feature)
        rec["ms"] = {"surface": ms_surface, **{f"gate_{k}": v for k, v in rec["ms"].items()}}
        rec["surface"] = {k: surf.get(k) for k in ("applied", "why", "n_selected_nodes", "selected_centroid",
                                                     "n_eligible_patches", "seed_patches")}
        rec["surface"]["ms"] = surf.get("ms")
        rec["frame_index"] = int(self.frame_index)
        rec["applied"] = False
        rec["skip"] = None
        counts = self._gate_counts
        counts["frames"] += 1
        if rec["gate_alert"]:
            counts["alerts"] += 1
            if self._attached is not None:
                rec["skip"] = "attached"
                counts["skipped_attached"] += 1
            elif manipulated_geometry is None:
                rec["skip"] = "no_exemption"   # nothing to withhold this frame
                counts["skipped_no_exemption"] += 1
            else:
                rec["applied"] = True
                counts["applied"] += 1
                manipulated_geometry = None
                notes.append(
                    f"confidence gate: feature-memory score {rec['gate_score']:.4f} < {rec['threshold']:.4f} — the "
                    "target exemption is withheld this frame (no target-free layer, no contact permission; the "
                    "target stays an obstacle)")
        rec["ms"]["total"] = round((time.perf_counter() - t0) * 1e3, 3)
        self._gate_frame = rec
        return manipulated_geometry

    def set_oracle_segmentation(self, seg: Optional[Mapping[str, Any]]) -> None:
        """T46e A13 — this request's GT segmentation, as `set_subtask` is given (consumed by the next frame).

        `seg`: `{"labels": {camera_id value: (H, W) uint8 code image}, "meta": {"target", "codes", …}}`
        (`wire.unpack_oracle_segmentation`, keyed like `CameraObservation.camera_id`) or None (no segmentation in
        this request). Read only with `esdf.target_extent == "oracle_visible"`; otherwise ignored (nothing is
        stored, every record and value is as before).
        """
        if getattr(self.config.esdf, "target_extent", "estimated") != "oracle_visible":
            self._oracle_pending = None
            return
        self._oracle_pending = None if seg is None else dict(seg)

    def _oracle_update(self, observations, cameras=None) -> dict[str, Any]:
        """T46e — fold this request's segmentation into the episode's samples. Returns the frame record.

        ABL-M6: a code image the *server* made from an external segmenter mask (`meta["robot_mask"] == "server"`,
        `adapters.panda.external_mask`) has no robot code; its robot pixels are set to code 0 here from this frame's
        TSDF robot mask (`cameras[i].robot_mask`, the same mask the TSDF integrates without), as the simulator code
        image has them. A client code image (no such key) is folded as before.
        """
        seg, self._oracle_pending = self._oracle_pending, None
        mem = self._oracle_memory_or_new()
        rec: dict[str, Any] = {"segmentation": seg is not None}
        if seg is None or not observations:
            rec["memory"] = {"n_samples": len(mem), "update": mem.n_updates, "updated": False}
            return rec
        labels, meta = dict(seg.get("labels") or {}), dict(seg.get("meta") or {})
        if meta.get("robot_mask") == "server":   # ABL-M6 (off: key never present, labels as received)
            labels, rec["robot_masked_px"] = self._oracle_server_robot_codes(labels, cameras)
        return self._oracle_fold(observations, labels, meta, rec)

    @staticmethod
    def _oracle_server_robot_codes(labels: Mapping[str, Any], cameras) -> tuple[dict[str, Any], dict[str, Optional[int]]]:
        """ABL-M6 — `labels` with each camera's TSDF robot-mask pixels set to code 0 (`CODE_NONE`), and the count per
        camera (None = no mask for that camera: the labels are kept as they are)."""
        from AG3S.ag3s.runtime.oracle_segmentation import CODE_NONE

        masks = {getattr(c, "name", None): getattr(c, "robot_mask", None) for c in (cameras or ())}
        out, n = {}, {}
        for key, lab in labels.items():
            lab = np.asarray(lab, np.uint8)
            m = masks.get(key)
            if m is None or np.asarray(m).size != lab.size:
                out[key], n[key] = lab, None
                continue
            m = np.asarray(m, bool).reshape(lab.shape)
            lab = lab.copy()
            lab[m] = CODE_NONE
            out[key], n[key] = lab, int(m.sum())
        return out, n

    def _oracle_memory_or_new(self):
        """The episode's `OracleMemory`, made on first use (T46e; IFG-CL1 shares it)."""
        from AG3S.ag3s.runtime.oracle_segmentation import OracleMemory

        cfg = self.config.esdf
        if self._oracle_memory is None:
            fine = float(getattr(cfg, "fine_voxel_size", 0.0) or cfg.voxel_size)
            max_d = float(getattr(cfg, "oracle_max_dist_voxels", 6.0)) * fine
            # --- T78e — begin: target-sticky memory cells (`esdf.surface_memory_target_sticky`, off = newest wins)
            t78e = ({"target_sticky": True} if bool(getattr(cfg, "surface_memory_target_sticky", False)) else {})
            # --- T78e — end
            # --- T96d — begin: the memory keeps its "ever target" cells (`esdf.surface_solid_dn_ever_target`, off = not)
            t96d = ({"track_ever_target": True}
                    if bool(getattr(cfg, "surface_solid_owned", False))
                    and bool(getattr(cfg, "surface_solid_dn_ever_target", False)) else {})
            # --- T96d — end
            # cell = half a fine voxel; ROI margin ≥ 2 × the candidate reach (`oracle_visible_split`); carving
            # tolerance = two fine voxels (a sample is dropped only when a ray clearly passed beyond it).
            self._oracle_memory = OracleMemory(cell=0.5 * fine, roi_margin=2.0 * max_d + fine,
                                               carve_tol=2.0 * fine, depth_min=float(cfg.depth_min),
                                               depth_max=float(cfg.depth_max),
                                               # the truncation band of the TSDF the fine tiers read
                                               band_depth=float(cfg.fine_truncation), **t78e, **t96d)   # T96d
        return self._oracle_memory

    def _oracle_fold(self, observations, labels: Mapping[str, Any], meta: Mapping[str, Any],
                     rec: dict[str, Any]) -> dict[str, Any]:
        """Fold code images `{camera_id value: (H, W) uint8}` into the episode's memory with this request's depth."""
        from AG3S.ag3s.runtime.oracle_segmentation import OracleView

        mem = self._oracle_memory_or_new()
        scale = float(self.config.pointcloud.depth_scale)
        views = []
        for obs in observations:
            cam_id = getattr(obs, "camera_id", None)
            key = cam_id.value if cam_id is not None else str(getattr(obs, "name", ""))
            lab = labels.get(key)
            if lab is None or getattr(obs, "depth", None) is None:
                continue
            T = (np.asarray(obs.resolve_T_base_cam(self.robot_model), np.float64)
                 if hasattr(obs, "resolve_T_base_cam") else np.asarray(obs.T_base_cam, np.float64))
            views.append(OracleView(depth_m=np.asarray(obs.depth, np.float64) * scale,
                                    K=np.asarray(obs.camera_intrinsics, np.float64), T_base_cam=T,
                                    labels=np.asarray(lab), name=key))
        rec["cameras"] = [v.name for v in views]
        rec["target"] = meta.get("target")
        t0 = time.monotonic()
        rec["memory"] = {**mem.update(views, legend=meta.get("codes")), "updated": True,
                         "update_ms": round((time.monotonic() - t0) * 1e3, 3)}
        return rec

    def _oracle_evidence(self, geometry, ball=None):
        """T46e — `(OracleVisibleEvidence | None, record)` for this frame's target-free layer.

        Which object: `esdf.oracle_extent_identity` — `pipeline` = the object the manipulated geometry lies on
        (`OracleMemory.instance_of`, nearest sample within one fusion voxel, majority ≥ ½), `gt` = the GT target.
        None (→ the estimated extent this frame) when there is no segmentation memory, no geometry, the object is
        not resolved or it has no visible sample yet; the record says why.
        """
        from AG3S.ag3s.runtime.oracle_segmentation import oracle_evidence

        cfg = self.config.esdf
        ev, rec = oracle_evidence(
            self._oracle_memory, np.zeros((0, 3)) if geometry is None else geometry.points,
            radius=float(self.config.timing.fusion_voxel_size),
            identity=str(getattr(cfg, "oracle_extent_identity", "pipeline")),
            max_dist_voxels=float(getattr(cfg, "oracle_max_dist_voxels", 6.0)),
            # the support guard = the ball's z_min (the same table protection as `ball` / `ball_owned`)
            z_floor=None if ball is None else float(ball.z_min))
        if bool(getattr(cfg, "oracle_target_volume", False)) and ev is not None:   # SL13 (off: the evidence as is)
            ev = dataclasses.replace(ev, target_volume=True)
        return ev, {**dict(self._oracle_frame or {}), **rec}

    # --- SL-GTTO — begin
    def _oracle_grounding_input(self, attention_cloud, support_mask, fusion):
        """SL-GTTO §2-1 — `(cloud, exclude_mask, record)` for `ground_target` from this request's GT code images.

        A fused point is a **code-1 point** when every observation of it (camera + pixel, `FusedPointCloud` CSR
        block) that falls on a code image of this request reads code 1 (`oracle_segmentation.CODE_TARGET`) and at
        least one does: a voxel that also holds a neighbour / table / robot pixel is not the target. The cloud
        grounding gets is the same cloud (same indices, so every consumer of `point_indices` is unchanged) with
        attention = raw attention = 1.0 on code-1 points and 0 elsewhere; the exclude mask is every non-code-1
        point (connectivity and seeds only on code-1 points, support fit not consulted — the GT says these points
        are the target). The segmentation is read, not consumed (`_oracle_update` folds it into the memory later
        in the frame). No fusion, no segmentation or no code-1 point → an **empty** cloud: grounding sees no
        geometry (`NO_GEOMETRY`) and `TargetConfirm` keeps / ages its last geometry as on any frame without one.
        """
        from AG3S.ag3s.runtime.oracle_segmentation import CODE_TARGET

        n = len(attention_cloud)
        rec: dict[str, Any] = {"source": "oracle", "n_cloud": int(n), "n_code1": 0, "n_mixed": 0,
                               "n_unlabelled": int(n), "n_code1_on_support": 0, "cameras": []}
        empty = AttentionPointCloud(PointCloud.empty(self.config.frame_id), np.zeros(0, np.float32),
                                    np.zeros(0, np.float32))
        seg = self._oracle_pending
        labels = dict((seg or {}).get("labels") or {})
        rec["target"] = ((seg or {}).get("meta") or {}).get("target")
        if fusion is None:
            rec["why"] = "no_fusion"
            return empty, None, rec
        if not labels:
            rec["why"] = "no_segmentation"
            return empty, None, rec
        fused = fusion.cloud
        if n == 0 or fused.n_observations == 0 or len(fused) != n:
            rec["why"] = "no_points" if n == 0 else "cloud_mismatch"
            return empty, None, rec
        no_label = np.uint8(255)
        obs_code = np.full(fused.n_observations, no_label, np.uint8)
        for ci, cam in enumerate(fused.cameras):
            lab = labels.get(getattr(cam, "value", str(cam)))
            if lab is None:
                continue
            lab = np.asarray(lab)
            sel = np.flatnonzero(fused.obs_camera == ci)
            if not sel.size:
                continue
            rec["cameras"].append(getattr(cam, "value", str(cam)))
            uv = fused.obs_uv[sel]
            h, w = lab.shape[:2]
            inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
            codes = np.full(sel.size, no_label, np.uint8)
            codes[inside] = lab[uv[inside, 1], uv[inside, 0]]   # (u, v) = (column, row), OpenCV rows
            obs_code[sel] = codes
        starts = fused.obs_offset[:-1]
        labelled = np.add.reduceat((obs_code != no_label).astype(np.int64), starts)
        ones = np.add.reduceat((obs_code == CODE_TARGET).astype(np.int64), starts)
        code1 = (labelled > 0) & (ones == labelled)
        rec.update({"n_code1": int(code1.sum()), "n_mixed": int(((ones > 0) & ~code1).sum()),
                    "n_unlabelled": int((labelled == 0).sum())})
        if support_mask is not None and len(support_mask) == n:
            rec["n_code1_on_support"] = int((code1 & np.asarray(support_mask, bool)).sum())
        if not code1.any():
            rec["why"] = "no_code1_point"
            return empty, None, rec
        rec["why"] = None
        att = code1.astype(np.float32)
        return AttentionPointCloud(attention_cloud.cloud, att, att.copy()), ~code1, rec
    # --- SL-GTTO — end

    # --- SL-GTTO10 F8a — begin
    def _oracle_destination_points(self, fusion):
        """SL-GTTO10 F8a (`clustering.oracle_destination`) — `(points or None, record)`: the fused points (base frame) whose
        every labelled observation reads the code the client's legend gives the BDDL destination
        (`ag3s/oracle_seg_meta["destination"]`), the same unanimity rule as the code-1 points of
        `_oracle_grounding_input`. `None` when the client named no destination, the legend has no code for it, or no
        point carries it this frame (the caller then keeps the last injection)."""
        seg = self._oracle_pending
        meta = dict((seg or {}).get("meta") or {})
        labels = dict((seg or {}).get("labels") or {})
        name = meta.get("destination")
        rec: dict[str, Any] = {"name": name, "code": None, "n_points": 0, "why": None}
        code = (meta.get("codes") or {}).get(str(name)) if name else None
        if not name:
            rec["why"] = "no_destination_named"
            return None, rec
        if code is None:
            rec["why"] = "destination_not_in_legend"
            return None, rec
        rec["code"] = int(code)
        if fusion is None or not labels:
            rec["why"] = "no_fusion" if fusion is None else "no_segmentation"
            return None, rec
        fused = fusion.cloud
        if len(fused) == 0 or fused.n_observations == 0:
            rec["why"] = "no_points"
            return None, rec
        no_label = np.uint8(255)
        obs_code = np.full(fused.n_observations, no_label, np.uint8)
        for ci, cam in enumerate(fused.cameras):
            lab = labels.get(getattr(cam, "value", str(cam)))
            if lab is None:
                continue
            lab = np.asarray(lab)
            sel = np.flatnonzero(fused.obs_camera == ci)
            if not sel.size:
                continue
            uv = fused.obs_uv[sel]
            h, w = lab.shape[:2]
            inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
            codes = np.full(sel.size, no_label, np.uint8)
            codes[inside] = lab[uv[inside, 1], uv[inside, 0]]
            obs_code[sel] = codes
        starts = fused.obs_offset[:-1]
        labelled = np.add.reduceat((obs_code != no_label).astype(np.int64), starts)
        hits = np.add.reduceat((obs_code == np.uint8(code)).astype(np.int64), starts)
        mask = (labelled > 0) & (hits == labelled)
        rec["n_points"] = int(mask.sum())
        if not mask.any():
            rec["why"] = "no_destination_point"
            return None, rec
        pts = np.asarray(fused.points, np.float64).reshape(-1, 3)[mask]
        rec["centroid"] = [round(float(v), 4) for v in pts.mean(axis=0)]
        return pts, rec
    # --- SL-GTTO10 F8a — end

    # --- SL-GTTO19 (A'') — begin
    def _oracle_code_of_points(self, fusion):
        """Per fused point: the GT code when every labelled observation agrees, else 255 (unlabelled / mixed)."""
        seg = self._oracle_pending
        labels = dict((seg or {}).get("labels") or {})
        fused = fusion.cloud
        no_label = np.uint8(255)
        obs_code = np.full(fused.n_observations, no_label, np.uint8)
        for ci, cam in enumerate(fused.cameras):
            lab = labels.get(getattr(cam, "value", str(cam)))
            if lab is None:
                continue
            lab = np.asarray(lab)
            sel = np.flatnonzero(fused.obs_camera == ci)
            if not sel.size:
                continue
            uv = fused.obs_uv[sel]
            h, w = lab.shape[:2]
            inside = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
            codes = np.full(sel.size, no_label, np.uint8)
            codes[inside] = lab[uv[inside, 1], uv[inside, 0]]
            obs_code[sel] = codes
        starts = fused.obs_offset[:-1]
        labelled = (obs_code != no_label)
        first = np.full(len(starts), 255, np.int64)
        # the code of the first labelled observation of each point, then: all labelled observations equal to it
        idx = np.arange(fused.n_observations)
        lab_idx = np.where(labelled, idx, fused.n_observations)
        first_i = np.minimum.reduceat(lab_idx, starts)
        has = first_i < fused.n_observations
        first[has] = obs_code[first_i[has]]
        point_of_obs = np.repeat(np.arange(len(starts)), np.diff(np.append(starts, fused.n_observations)))
        bad = labelled & (obs_code.astype(np.int64) != first[point_of_obs])
        mixed = np.add.reduceat(bad.astype(np.int64), starts) > 0
        first[mixed] = 255
        return first

    def _oracle_obstacle_points(self, fusion):
        """SL-GTTO19 (`clustering.oracle_obstacle_objects`) — `(points (K, 3) base or None, record)`: the GT obstacle-object
        surface handed to the TO. Codes: every legend code >= 3 except the destination's and the target's support (the code
        with the most points under the target's footprint, 0-30 mm below its lowest point, fixed once per episode); code 1 =
        target, 2 = static, 0 = robot are never obstacles here. 15 mm voxel centroids, union of the last 3 requests."""
        seg = self._oracle_pending
        meta = dict((seg or {}).get("meta") or {})
        legend = {str(k): int(v) for k, v in (meta.get("codes") or {}).items()}
        rec: dict[str, Any] = {"n_points": 0, "why": None}
        if fusion is None or not (seg or {}).get("labels") or len(fusion.cloud) == 0 or fusion.cloud.n_observations == 0:
            rec["why"] = "no_segmentation"
            hist = [h for h in getattr(self, "_obstacle_history", []) if len(h)]
            return (np.concatenate(hist) if hist else None), rec
        code = self._oracle_code_of_points(fusion)
        pts = np.asarray(fusion.cloud.points, np.float64).reshape(-1, 3)
        dest = legend.get(str(meta.get("destination"))) if meta.get("destination") else None
        if getattr(self, "_target_support_code", None) is None:
            tgt = pts[code == 1]
            if len(tgt) >= 10:
                from scipy.spatial import cKDTree
                zmin = float(tgt[:, 2].min())
                cand = (code >= 3) & (code != 255) & (pts[:, 2] <= zmin + 0.005) & (pts[:, 2] >= zmin - 0.03)
                under = str(getattr(getattr(getattr(self, "config", None), "clustering", None),
                                    "oracle_obstacle_support", "near")) == "under"
                base = tgt[tgt[:, 2] <= zmin + 0.01] if under else tgt   # SL-GTTO21: the target's base only
                if cand.any() and len(base):
                    near = cKDTree(base[:, :2]).query(pts[cand, :2])[0] <= (0.01 if under else 0.03)
                    vals, counts = np.unique(code[cand][near], return_counts=True)
                    if len(vals) and counts.max() >= 10:
                        self._target_support_code = int(vals[np.argmax(counts)])
        excluded = {c for c in (dest, getattr(self, "_target_support_code", None)) if c is not None}
        obst_codes = sorted(c for c in set(legend.values()) if c >= 3 and c not in excluded)
        mask = np.isin(code, obst_codes)
        sel = pts[mask]
        if len(sel):
            key = np.floor(sel / 0.015).astype(np.int64)
            _, inv = np.unique(key, axis=0, return_inverse=True)
            inv = inv.reshape(-1)
            sums = np.zeros((inv.max() + 1, 3))
            np.add.at(sums, inv, sel)
            sel = sums / np.bincount(inv)[:, None]
        hist = list(getattr(self, "_obstacle_history", []))[-2:] + [sel]
        self._obstacle_history = hist
        allp = [h for h in hist if len(h)]
        out = np.concatenate(allp) if allp else None
        names = {v: k for k, v in legend.items()}
        rec.update(n_points=0 if out is None else int(len(out)), n_this_frame=int(len(sel)),
                   obstacle_objects=[names.get(c, str(c)) for c in obst_codes],
                   excluded={"destination": names.get(dest) if dest is not None else None,
                             "target_support": names.get(getattr(self, "_target_support_code", None))})
        return out, rec
    def _held_points_now(self, robot_state) -> Optional[np.ndarray]:
        """SL-PE3 — the attached object's snapshot points where the hand holds them at `robot_state` (base frame), or
        None when nothing is attached / no pose."""
        if self._attached is None or robot_state is None:
            return None
        from AG3S.ag3s.constraints.attached import base_frame_points

        try:
            pts = base_frame_points(self._attached, self.constraint_robot_model, np.asarray(robot_state, np.float64))
        except Exception:  # noqa: BLE001 — no pose: nothing extra is excluded (the SL-GTTO20 rules still apply)
            return None
        return pts if len(pts) else None

    def _held_motion_mask(self, pts, comp, robot_state=None, held=False, preheld_geometry=None):
        """SL-PE8 (`clustering.scene_obstacle_held_motion`) -- bool mask over the non-support cloud `pts`: the points that
        moved with the hand while held (`stages.held_motion`), widened to a whole 15 mm component when at least half of the
        component is such points and every point of it lies within the tracker's reach of the fingertips (a component that
        reaches farther, e.g. the bowl merged with a neighbour, keeps its other points). None = no pose this request."""
        from AG3S.ag3s.stages.held_motion import HeldMotionTracker, hand_pose_and_tip

        if self._held_motion is None:
            reach = getattr(getattr(getattr(self, "config", None), "clustering", None),
                            "scene_obstacle_held_motion_reach", None)   # SL-SOTA5 (None: as before)
            self._held_motion = HeldMotionTracker(**({} if reach is None else {"reach_min_m": float(reach)}))
        T, tip, _hold = hand_pose_and_tip(self.constraint_robot_model, robot_state)
        if T is None:
            self._held_motion.last = {"why": "no_hand_pose"}
            return None
        m = self._held_motion.update(pts, T, tip, bool(held), preheld_geometry)
        if m.any() and tip is not None:
            reach = self._held_motion._reach
            inside = np.linalg.norm(pts - np.asarray(tip, np.float64).reshape(1, 3), axis=1) <= reach
            for c in np.unique(comp[m]):
                if c <= 0:
                    continue
                cm = comp == c
                if (m & cm).sum() * 2 >= cm.sum() and inside[cm].all():
                    m = m | cm
        return m

    def _scene_obstacle_points(self, cloud, support_mask, target_points, destination_points, held_points=None,
                               held_motion=None, target_cut=False, history_refilter=False):
        """SL-GTTO20 (`clustering.scene_obstacle_objects`) — `(points (K, 3) or None, record)`: the obstacle-object surface
        from AG3S's own perception (no GT). Connected components of the self-filtered, non-support cloud on a 15 mm grid;
        excluded: components within 15 mm of the manipulated object's points (the last observed geometry while occluded /
        held), components with points under its footprint 0-30 mm below its lowest point (its support), components within
        15 mm of the perceived destination. Voxel centroids of the rest, union of the last 3 requests."""
        from scipy import ndimage
        from scipy.spatial import cKDTree

        v = 0.015
        pts = np.asarray(getattr(cloud, "points", cloud), np.float64).reshape(-1, 3)
        if support_mask is not None and len(np.asarray(support_mask).reshape(-1)) == len(pts):
            pts = pts[~np.asarray(support_mask, bool).reshape(-1)]
        rec: dict[str, Any] = {"source": "scene", "n_points": 0}
        sel = np.zeros((0, 3))
        excluded = None   # SL-AUD6: the cloud points this request does not call an obstacle object
        if len(pts):
            lo = pts.min(axis=0)
            ijk = np.floor((pts - lo) / v).astype(np.int64)
            dims = ijk.max(axis=0) + 1
            if int(np.prod(dims)) <= 8_000_000:
                occ = np.zeros(tuple(int(x) for x in dims), bool)
                occ[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
                lab, n = ndimage.label(occ, structure=np.ones((3, 3, 3), bool))
                comp = lab[ijk[:, 0], ijk[:, 1], ijk[:, 2]]
                drop = set()
                tgt = None if target_points is None else np.asarray(target_points, np.float64).reshape(-1, 3)
                tree = cKDTree(pts)
                cut_drop = np.zeros(len(pts), bool)
                if tgt is not None and len(tgt) and target_cut:
                    # SL-PE11: drop the manipulated object by POINTS -- within 15 mm of its points, plus the object re-cut
                    # at its centre (`split_at_seed`: local support band and flat walls removed). A component-wide drop
                    # also removed an obstacle touching the bowl (pe12345789 SafeLIBERO t3 e2 / e4: book / mug voxels
                    # 123-174 -> 0 the moment the identity became the bowl, then the hand hit them).
                    from AG3S.ag3s.stages.close_seed import split_at_seed
                    cut_drop = cKDTree(tgt).query(pts)[0] <= v
                    idx, _cut = split_at_seed(pts, tgt.mean(axis=0))
                    if idx is not None:
                        cut_drop[np.asarray(idx, np.int64)] = True
                    rec["target_cut"] = {"n_dropped": int(cut_drop.sum()), "recut": idx is not None}
                if tgt is not None and len(tgt):
                    if not target_cut:
                        for ids in tree.query_ball_point(tgt, v):
                            drop.update(int(comp[i]) for i in ids)
                    zmin = float(tgt[:, 2].min())
                    under = (pts[:, 2] <= zmin + 0.005) & (pts[:, 2] >= zmin - 0.03)
                    base = tgt[tgt[:, 2] <= zmin + 0.01]   # SL-GTTO21: only what is under the target's base
                    if under.any():
                        near = cKDTree(base[:, :2]).query(pts[under, :2])[0] <= 0.01
                        if target_cut:   # SL-PE11: the band points themselves, not their components
                            cut_drop[np.flatnonzero(under)[near]] = True
                        else:
                            drop.update(int(c) for c in np.unique(comp[under][near]))
                n_target_support = len(drop)
                if held_points is not None and len(held_points):   # SL-PE3: the object in the hand now
                    before = len(drop)
                    for ids in tree.query_ball_point(np.asarray(held_points, np.float64).reshape(-1, 3), v):
                        drop.update(int(comp[i]) for i in ids)
                    rec["n_dropped_held"] = len(drop) - before
                if destination_points is not None and len(destination_points):
                    for ids in tree.query_ball_point(np.asarray(destination_points, np.float64).reshape(-1, 3), v):
                        drop.update(int(comp[i]) for i in ids)
                keep = ~np.isin(comp, sorted(drop)) & (comp > 0) & ~cut_drop
                if held_motion is not None:   # SL-PE8: what moved with the hand is the held object, not an obstacle
                    hm = self._held_motion_mask(pts, comp, **held_motion)
                    rec["held_motion"] = dict(self._held_motion.last) if self._held_motion is not None else None
                    if hm is not None:
                        rec["held_motion"]["n_removed_total"] = int((keep & hm).sum())
                        keep &= ~hm
                if history_refilter:
                    excluded = pts[~keep]
                sel = pts[keep]
                if len(sel):
                    key = np.floor(sel / v).astype(np.int64)
                    _, inv = np.unique(key, axis=0, return_inverse=True)
                    inv = inv.reshape(-1)
                    sums = np.zeros((inv.max() + 1, 3))
                    np.add.at(sums, inv, sel)
                    sel = sums / np.bincount(inv)[:, None]
                rec.update(n_components=int(n), n_dropped_target_support=n_target_support,
                           n_dropped_total=len(drop), has_target=tgt is not None,
                           has_destination=destination_points is not None)
            else:
                rec["why"] = "grid too large"
        older = list(getattr(self, "_obstacle_history", []))[-2:]
        if history_refilter:
            # SL-AUD6: the two remembered requests carry their own exclusions. What this request excludes (the manipulated
            # object and its support band, the destination, the held object) is excluded from them too, by points: a
            # remembered point within one 15 mm cell of an excluded cloud point goes. Kept filtered for the next request.
            n_removed = 0
            if excluded is not None and len(excluded) and any(len(h) for h in older):
                tree_x = cKDTree(excluded)
                kept = []
                for h in older:
                    if len(h):
                        far = tree_x.query(h)[0] > v
                        n_removed += int((~far).sum())
                        h = h[far]
                    kept.append(h)
                older = kept
            rec["history_refilter"] = {"n_removed": n_removed, "n_excluded_now": 0 if excluded is None else int(len(excluded))}
        hist = older + [sel]
        self._obstacle_history = hist
        allp = [h for h in hist if len(h)]
        out = np.concatenate(allp) if allp else None
        rec.update(n_points=0 if out is None else int(len(out)), n_this_frame=int(len(sel)))
        return out, rec
    # --- SL-GTTO19 (A'') — end

    # --- SL-GTTO2 F2 — begin
    def _oracle_held_target_mask(self, cameras):
        """SL-GTTO2 F2 (`clustering.oracle_held_target`) — `cameras` with this request's code-1 pixels added to each
        camera's TSDF depth mask while a grasp is active (closing) or an object is attached.

        The GT names the held object's pixels; while it is in the hand they are the robot's, as the self-filter
        already treats the held spheres (T32 H1: masked = not integrated, neither surface nor free space). The
        held-sphere self-filter leaves part of the object unmasked (SL-GTTO2.impl.md ②: 40–160 px per held frame,
        thousands while closing), and the TSDF then holds a surface plus its truncation band (60 mm on the coarse
        tier) where the attached spheres and the hand are checked. A camera whose mask changes gets its host depth
        (`device_depth=None`), so the GPU fast path cannot integrate the old mask. Nothing else changes: the fused
        cloud and grounding are as before. Record: `metrics["grounding_source"]["held_target_mask"]`.
        """
        from AG3S.ag3s.runtime.oracle_segmentation import CODE_TARGET

        held = self._attached is not None
        active = held or bool(self._grasp_active)
        rec: dict[str, Any] = {"active": bool(active), "phase": "held" if held else ("closing" if active else None),
                               "n_px": {}, "n_px_new": {}}
        if self._grounding_frame is not None:
            self._grounding_frame["held_target_mask"] = rec
        if not active:
            return cameras
        labels = dict((self._oracle_pending or {}).get("labels") or {})
        if not labels:
            rec["why"] = "no_segmentation"
            return cameras
        out = []
        for cam in cameras:
            lab = labels.get(cam.name)
            depth = np.asarray(cam.depth)
            if lab is None or np.asarray(lab).shape[:2] != depth.shape[:2]:
                out.append(cam)
                continue
            target = np.asarray(lab).reshape(depth.shape[:2]) == CODE_TARGET
            old = (np.zeros(depth.shape[:2], bool) if cam.robot_mask is None
                   else np.asarray(cam.robot_mask, bool).reshape(depth.shape[:2]))
            rec["n_px"][cam.name] = int(target.sum())
            rec["n_px_new"][cam.name] = int((target & ~old).sum())
            if rec["n_px_new"][cam.name]:
                cam = dataclasses.replace(cam, robot_mask=old | target, device_depth=None)
            out.append(cam)
        rec["why"] = None
        return out
    # --- SL-GTTO2 F2 — end

    # --- SL-GTTO15 — begin
    def _oracle_robot_mask(self, cameras):
        """SL-GTTO15 (`clustering.oracle_robot_mask`) — `cameras` with this request's GT code-0 pixels that carry a valid
        depth (the robot) added to each camera's TSDF depth mask, every request. Record:
        `metrics["grounding_source"]["robot_mask"]` = {n_px, n_px_new} per camera (new = not already in the sphere mask)."""
        from AG3S.ag3s.runtime.oracle_segmentation import CODE_NONE

        rec: dict[str, Any] = {"n_px": {}, "n_px_new": {}}
        if self._grounding_frame is not None:
            self._grounding_frame["robot_mask"] = rec
        labels = dict((self._oracle_pending or {}).get("labels") or {})
        if not labels:
            rec["why"] = "no_segmentation"
            return cameras
        out = []
        for cam in cameras:
            lab = labels.get(cam.name)
            depth = np.asarray(cam.depth)
            if lab is None or np.asarray(lab).shape[:2] != depth.shape[:2]:
                out.append(cam)
                continue
            d = depth.reshape(depth.shape[:2])
            robot = (np.asarray(lab).reshape(depth.shape[:2]) == CODE_NONE) & np.isfinite(d) & (d > 0.0)
            old = (np.zeros(depth.shape[:2], bool) if cam.robot_mask is None
                   else np.asarray(cam.robot_mask, bool).reshape(depth.shape[:2]))
            rec["n_px"][cam.name] = int(robot.sum())
            rec["n_px_new"][cam.name] = int((robot & ~old).sum())
            if rec["n_px_new"][cam.name]:
                cam = dataclasses.replace(cam, robot_mask=old | robot, device_depth=None)
            out.append(cam)
        rec["why"] = None
        return out
    # --- SL-GTTO15 — end

    def _surface_memory_evidence(self, geometry, support_surfaces, ball):
        """T78 A3 (`esdf.surface_keep_last`) — `(OracleVisibleEvidence, record)` from the memory's code-1 samples.

        The memory holds only accepted regions (abstained / rejected requests are carved, not folded), so the samples
        to remove are **all** code-1 samples (identity = the accepted surface regions, `oracle_evidence(identity="gt")`;
        the pipeline identity — which object the manipulated points lie on — is computed and recorded only). This
        request's region if it was accepted, else the last accepted ones. No sample yet → an **empty** evidence: the
        hand layer removes nothing (never the ball, never the points).

        Support guard (`z_floor`): the ball's `z_min` (as `_oracle_evidence`), or with `esdf.surface_no_ball` the
        support plane under the code-1 samples' centroid + `target_ball_pad_voxels` fine voxels (`_target_ball`'s
        rule, at the region instead of the ball centre; None when no plane lies below the centroid)."""
        from AG3S.ag3s.fields.curobo_builder import OracleVisibleEvidence
        from AG3S.ag3s.runtime.oracle_segmentation import CODE_TARGET, oracle_evidence

        cfg = self.config.esdf
        mem = self._oracle_memory_or_new()
        tp, op = mem.evidence(CODE_TARGET)
        z_floor, z_src = (None, "none")
        if bool(getattr(cfg, "surface_no_ball", False)):
            if len(tp):
                c = tp.mean(axis=0)
                plane_z = self._support_plane_z(support_surfaces, c)
                if plane_z is not None and np.isfinite(plane_z) and plane_z < float(c[2]):
                    voxel = float(getattr(cfg, "fine_voxel_size", 0.0) or cfg.voxel_size)
                    z_floor = float(plane_z) + float(getattr(cfg, "target_ball_pad_voxels", 1.0)) * voxel
                    z_src = "support_plane_under_region"
        elif ball is not None:
            z_floor, z_src = float(ball.z_min), "ball_z_min"
        ev, rec = oracle_evidence(
            mem, np.zeros((0, 3)) if geometry is None else geometry.points,
            radius=float(self.config.timing.fusion_voxel_size), identity="gt",
            max_dist_voxels=float(getattr(cfg, "oracle_max_dist_voxels", 6.0)), z_floor=z_floor)
        surf = self._surface_frame or {}
        rec = {**dict(self._oracle_frame or {}), **rec, "identity_mode": "surface_memory",
               "z_floor_source": z_src, "z_floor_m": z_floor,
               "region_source": ("this_request" if surf.get("applied")
                                 else "last_accepted" if len(tp) else "none_yet"),
               "n_target_samples": int(len(tp))}
        if ev is None:
            # No accepted region yet (or no manipulated geometry — the record says which): remove nothing.
            ev = OracleVisibleEvidence(target_points=np.zeros((0, 3)), other_points=op,
                                       max_dist_voxels=float(getattr(cfg, "oracle_max_dist_voxels", 6.0)),
                                       info={"code": int(CODE_TARGET), "empty": True}, code=int(CODE_TARGET),
                                       z_floor=z_floor)
            rec.update({"applied": False, "removes_nothing": True,
                        "why": f"keep_last_no_region ({rec.get('why')})"})
        return ev, rec

    # --- T78b — begin: hull fill of the hand layer just before the grasp (`esdf.surface_hull_fill`) -----------------
    def _surface_hull_store(self, region, dropped) -> dict:
        """T78b — keep this request's accepted region as the hull the fill uses (`self._surface_hull`, per episode; a
        request without an accepted region — abstain · A2 · A4 hold — keeps the last one). Returns the record."""
        from AG3S.ag3s.runtime.attention_surface_post import convex_hull

        hull, why = convex_hull(region.pos)
        if hull is None:
            return {"stored": False, "why": why, "n_nodes": int(len(region))}
        hull["dropped_points"] = np.asarray(dropped, np.float64).reshape(-1, 3)
        hull["frame_index"] = int(self.frame_index)
        self._surface_hull = hull
        return {"stored": True, "n_nodes": hull["n_points"], "n_vertices": hull["n_vertices"],
                "volume_cm3": round(hull["volume"] * 1e6, 3), "n_dropped_points": int(len(hull["dropped_points"]))}

    def _grasp_palm_points(self, robot_state, contact_context) -> tuple[list, str]:
        """T78b — the grasping palm point of each gripper whose finger is contact-authorized this frame: the mean of the
        two finger links' constraint spheres at `robot_state` (≈ the MJCF `<side>_ee` site between the fingers), else the
        mean of the finger link origins. `([points], source)`; no model / state / authorized finger → `([], why)`."""
        model = self.constraint_robot_model
        if model is None or robot_state is None:
            return [], "no_robot_state"
        links = self._authorized_links(contact_context)
        pairs_fn = getattr(model, "gripper_joint_pairs", None)
        if not links or not callable(pairs_fn):
            return [], "no_authorized_gripper"
        q = np.asarray(robot_state, np.float64).reshape(-1)
        names = [str(n) for n in getattr(model, "sphere_link_names", ()) or ()]
        centres = None
        out, src = [], "finger_spheres"
        for pair in pairs_fn():
            kids = tuple(str(c) for c in pair.get("children", ()))
            if not (set(kids) & links or str(pair.get("parent_link")) in links):
                continue
            idx = [i for i, n in enumerate(names) if n in kids]
            if idx:
                if centres is None:
                    centres = np.asarray(model.sphere_centers_numeric(q)[0], np.float64)
                out.append(centres[idx].mean(axis=0))
            elif callable(getattr(model, "link_pose", None)):
                out.append(np.mean([np.asarray(model.link_pose(q, k), np.float64)[:3, 3] for k in kids], axis=0))
                src = "finger_origins"
        return out, (src if out else "no_authorized_gripper")

    def _surface_hull_fill(self, ev, rec, support_surfaces, robot_state, contact_context):
        """T78b (`esdf.surface_hull_fill`) — `(evidence, record)`: in the window just before the grasp (latch latched ·
        closing — `set_grasp_latched` / `set_grasp_active` — or the grasping palm within `surface_hull_fill_palm_mm` of
        the hull centroid) the evidence carries the last accepted region's hull (`curobo_builder.HullFill`, +1 fine
        voxel; protected = voxels holding the dropped components' samples; guard = the A5 `z_floor`, else the support
        plane under the hull centroid + pad). Outside the window, or with no hull / guard, the evidence is unchanged.
        Record `oracle["hull_fill"]` (applied / why, window, palm distance, hull volume, age); the builder adds the voxel
        counts (`stats["target_free"]["hull_fill"]`)."""
        from AG3S.ag3s.fields.curobo_builder import HullFill

        cfg = self.config.esdf
        t0 = time.perf_counter()
        hull = getattr(self, "_surface_hull", None)
        fine = float(getattr(cfg, "fine_voxel_size", 0.0) or cfg.voxel_size)
        hf: dict[str, Any] = {"applied": False, "latched": bool(self._grasp_latched),
                              "grasp_active": bool(self._grasp_active)}
        if hull is None:
            hf["why"] = "no_accepted_region"
        else:
            hf.update({"hull_source": ("this_request" if hull["frame_index"] == int(self.frame_index)
                                       else "last_accepted"),
                       "hull_age_frames": int(self.frame_index) - int(hull["frame_index"]),
                       "volume_cm3": round(hull["volume"] * 1e6, 3)})
            palms, hf["palm_source"] = self._grasp_palm_points(robot_state, contact_context)
            palm_mm = (None if not palms else
                       float(min(np.linalg.norm(p - hull["centroid"]) for p in palms)) * 1e3)
            hf["palm_mm"] = None if palm_mm is None else round(palm_mm, 1)
            near = palm_mm is not None and palm_mm <= float(cfg.surface_hull_fill_palm_mm)
            hf["window"] = ("latched" if self._grasp_latched else "grasp_active" if self._grasp_active
                            else "palm_near" if near else None)
            z_floor, z_src = ev.z_floor, "oracle_z_floor"
            if z_floor is None:
                plane_z = self._support_plane_z(support_surfaces, hull["centroid"])
                z_floor, z_src = ((None, "none") if plane_z is None or not np.isfinite(plane_z) else
                                  (float(plane_z) + float(getattr(cfg, "target_ball_pad_voxels", 1.0)) * fine,
                                   "support_plane_under_hull"))
            hf["z_floor_source"] = z_src
            if hf["window"] is None:
                hf["why"] = "outside_window"
            elif z_floor is None:
                hf["why"] = "no_support_guard"
            else:
                ev = dataclasses.replace(ev, hull_fill=HullFill(
                    equations=hull["equations"], lo=hull["lo"], hi=hull["hi"], pad_m=fine,
                    protect_points=hull["dropped_points"], z_floor=float(z_floor),
                    info={"window": hf["window"], "hull_source": hf["hull_source"],
                          "volume_cm3": hf["volume_cm3"]}))
                hf["applied"] = True
        hf["ms"] = round((time.perf_counter() - t0) * 1e3, 3)
        return ev, {**rec, "hull_fill": hf}
    # --- T78b — end

    # --- T96 — begin: target solid ownership of the hand layer (`esdf.surface_solid_owned`) ----------------------------
    def _surface_solid_store(self, region) -> dict:
        """T96 — keep this request's accepted region nodes as the solid's R (`self._surface_solid_region`, per episode;
        a request without an accepted region — abstain · A2 · A4 hold — keeps the last one). Returns the record."""
        pos = np.asarray(region.pos, np.float64).reshape(-1, 3)
        if not len(pos):
            return {"stored": False, "why": "empty_region", "n_nodes": 0}
        self._surface_solid_region = {"pos": pos.copy(), "frame_index": int(self.frame_index)}
        return {"stored": True, "n_nodes": int(len(pos))}

    def _surface_solid(self, ev, support_surfaces):
        """T96 (`esdf.surface_solid_owned`) — `(evidence with `SolidOwned`, record)`.

        S = convex hull of R (the last accepted region's nodes) ∪ R⊥ (R projected perpendicularly onto the support plane
        under R's centroid — the plane `_support_plane_z` takes its z from, `_support_surface_under`). The evidence always
        carries τ (the protection applies to the surface · band paths even without a solid); the solid itself is absent
        (`applied` False, `why`) when there is no accepted region, no plane below the centroid, no support guard
        (`ev.z_floor` — the solid never reaches the table without it) or a degenerate hull. No ball, no apple geometry.
        The record is `target_exclusion.attention_surface.solid` (the builder adds the voxel counts after the build)."""
        from AG3S.ag3s.fields.curobo_builder import SolidOwned
        from AG3S.ag3s.runtime.attention_surface_post import convex_hull

        cfg = self.config.esdf
        t0 = time.perf_counter()
        tau = float(cfg.surface_solid_protect_mm) * 1e-3
        delta = float(cfg.surface_solid_dilate_mm) * 1e-3
        so: dict[str, Any] = {"applied": False, "protect_mm": float(cfg.surface_solid_protect_mm),
                              "dilate_mm": float(cfg.surface_solid_dilate_mm)}
        # --- T96b — begin: d_N without the support-plane samples (D28): the plane of R⊥ + the RANSAC inlier threshold
        dn_mode = str(getattr(cfg, "surface_solid_dn_support", "exclude"))
        dn: dict[str, Any] = {}
        so.update({"dn_support": dn_mode, "dn_support_applied": False})
        # --- T96b — end
        solid = SolidOwned(protect_m=tau, dilate_m=delta, info={"dn_support": dn_mode})   # T96b: + info
        sr = getattr(self, "_surface_solid_region", None)
        if sr is None:
            so["why"] = "no_accepted_region"
        else:
            R = sr["pos"]
            c = R.mean(axis=0)
            so.update({"region_source": ("this_request" if sr["frame_index"] == int(self.frame_index)
                                         else "last_accepted"),
                       "region_age_frames": int(self.frame_index) - int(sr["frame_index"]),
                       "n_region_nodes": int(len(R))})
            plane = self._support_surface_under(support_surfaces, c)
            # --- T96b — begin (D28): this plane's samples leave d_N (τ protection too, with or without a hull)
            if plane is not None and dn_mode == "exclude":
                dn = {"dn_plane": np.r_[np.asarray(plane.normal, np.float64).reshape(3), float(plane.offset)],
                      "dn_threshold_m": float(self.config.support_surface.distance_threshold)}
                so.update({"dn_support_applied": True, "dn_threshold_mm": round(dn["dn_threshold_m"] * 1e3, 6)})
                solid = SolidOwned(protect_m=tau, dilate_m=delta, info={"dn_support": dn_mode}, **dn)
            # --- T96b — end
            if plane is None:
                so["why"] = "no_support_plane"
            elif ev.z_floor is None:
                so["why"] = "no_support_guard"
            else:
                n = np.asarray(plane.normal, np.float64).reshape(3)
                nn = float(np.linalg.norm(n))
                n, off = n / nn, float(plane.offset) / nn
                R_perp = R - (R @ n - off)[:, None] * n[None, :]
                pts = np.vstack([R, R_perp])
                hull, why = convex_hull(pts)
                so.update({"n_projected": int(len(R_perp)), "support_surface_id": int(getattr(plane, "id", -1)),
                           "plane_z_at_centroid_m": float((off - n[0] * c[0] - n[1] * c[1]) / n[2]),
                           "z_floor_m": float(ev.z_floor)})
                if hull is None:
                    so["why"] = f"degenerate_hull ({why})"
                else:
                    so.update({"applied": True, "volume_cm3": round(float(hull["volume"]) * 1e6, 3),
                               "n_vertices": int(hull["n_vertices"])})
                    solid = SolidOwned(protect_m=tau, dilate_m=delta, equations=hull["equations"], lo=hull["lo"],
                                       hi=hull["hi"], target_points=pts,
                                       info={"region_source": so["region_source"],
                                             "volume_cm3": so["volume_cm3"], "dn_support": dn_mode},   # T96b
                                       **dn)                                                             # T96b (D28)
                    # --- T96c — begin: the camera-ray shadow of this solid's region (off: nothing)
                    if getattr(cfg, "surface_solid_shadow_mm", None) is not None:
                        solid, so["shadow"] = self._surface_solid_shadow(solid, sr)
                    # --- T96c — end
        # --- T96c — begin: no solid this request → no shadow either (recorded)
        if getattr(cfg, "surface_solid_shadow_mm", None) is not None and "shadow" not in so:
            so["shadow"] = {"applied": False, "why": "no_solid", "shadow_mm": float(cfg.surface_solid_shadow_mm)}
        # --- T96c — end
        # --- T96d — begin: d_N's samples without the memory cells ever labelled target (off: nothing)
        if bool(getattr(cfg, "surface_solid_dn_ever_target", False)):
            from AG3S.ag3s.runtime.oracle_segmentation import CODE_TARGET

            mem = self._oracle_memory_or_new()
            dn_op, n_drop = mem.evidence_dn(CODE_TARGET)
            ev = dataclasses.replace(ev, dn_other_points=dn_op)
            so["dn_ever_target"] = {"applied": True, "n_ever_target_cells": int(len(mem.ever_target_keys)),
                                    "n_other_samples": int(len(ev.other_points)),
                                    "n_dn_ever_target_dropped_memory": int(n_drop)}
        # --- T96d — end
        so["ms"] = round((time.perf_counter() - t0) * 1e3, 3)
        return dataclasses.replace(ev, solid=solid), so
    # --- T96 — end

    # --- T96c — begin: the camera-ray shadow of the target (`esdf.surface_solid_shadow_mm`) ---------------------------
    def _surface_solid_shadow_store(self, views, codes) -> dict:
        """T96c — keep this accepted request's cameras next to its region (`self._surface_solid_cams`, per episode):
        per camera with code-1 pixels, the code-1 mask (the accepted region after A1), its depth, `K`, `T_base_cam`.
        Same frame index as `_surface_solid_store` (the shadow is used only when the two match)."""
        from AG3S.ag3s.runtime.oracle_segmentation import CODE_TARGET

        cams, rec = [], {}
        for v in views:
            img = codes.get(v.name)
            if img is None:
                continue
            m = np.asarray(img) == CODE_TARGET
            n = int(m.sum())
            if not n:
                continue
            cams.append({"name": str(v.name), "target": m, "depth_m": np.asarray(v.depth_m, np.float64).copy(),
                         "K": np.asarray(v.K, np.float64).copy(), "T_base_cam": np.asarray(v.T_base_cam, np.float64).copy()})
            rec[str(v.name)] = n
        self._surface_solid_cams = {"cameras": cams, "frame_index": int(self.frame_index)}
        return {"stored": bool(cams), "n_target_px": rec}

    def _surface_solid_shadow(self, solid, sr):
        """T96c — `(solid with `SolidShadow`, record)`. The cameras of the request whose region `sr` is (same frame
        index); box = S's AABB ± L. Missing / mismatched cameras → the solid as is (`applied` False, `why`)."""
        from AG3S.ag3s.fields.curobo_builder import ShadowCamera, SolidShadow

        L = float(self.config.esdf.surface_solid_shadow_mm) * 1e-3
        rec: dict[str, Any] = {"applied": False, "shadow_mm": round(L * 1e3, 6)}
        st = getattr(self, "_surface_solid_cams", None)
        if st is None or not st["cameras"]:
            rec["why"] = "no_cameras"
            return solid, rec
        if int(st["frame_index"]) != int(sr["frame_index"]):
            rec["why"] = "camera_frame_mismatch"
            return solid, rec
        cams = tuple(ShadowCamera(name=c["name"], target=c["target"], depth_m=c["depth_m"], K=c["K"],
                                  T_base_cam=c["T_base_cam"]) for c in st["cameras"])
        sh = SolidShadow(length_m=L, cameras=cams, lo=solid.lo - L, hi=solid.hi + L,
                         info={"cameras": [c.name for c in cams]})
        rec.update({"applied": True, "cameras": {c.name: int(c.target.sum()) for c in cams},
                    "box_lo_m": [round(float(x), 6) for x in sh.lo], "box_hi_m": [round(float(x), 6) for x in sh.hi]})
        return dataclasses.replace(solid, shadow=sh), rec
    # --- T96c — end

    # --- IFG-CL1: rendered-robot mask · attention-surface code images --------------------------------
    def _apply_render_mask(self, observations, cameras):
        """IFG-CL1 (`esdf.robot_mask == "render"`) — `(cameras, sphere masks, render masks)`.

        Each camera's TSDF mask becomes **sphere mask ∪ render mask** (`RobotRenderMask.masks`: the robot rendered at
        that camera's capture `robot_state` with this frame's measured finger opening, |depth − render| ≤ 10 mm). The
        sphere mask stays: it also covers the held object's spheres, the target guard and the inflation the render
        does not model. A changed camera loses its pre-masked device depth (the TSDF uploads the host depth with the
        union mask). `sphere masks` / `render masks` = `{camera: (H, W) bool | None}` for the attention-surface graph
        (which uses the render mask alone, as offline R6 did). A render failure keeps the sphere masks and is recorded
        (`stats["robot_mask_render"]["error"]`).
        """
        obs_by = {}
        for obs in observations or ():
            cam_id = getattr(obs, "camera_id", None)
            obs_by[cam_id.value if cam_id is not None else str(getattr(obs, "name", ""))] = obs
        spheres = {c.name: c.robot_mask for c in cameras}
        views = [{"name": c.name, "depth_m": c.depth, "K": c.camera_intrinsics, "T_base_cam": c.T_base_cam,
                  "robot_state": getattr(obs_by.get(c.name), "robot_state", None)} for c in cameras]
        rec: dict[str, Any] = {"applied": False}
        missing = [v["name"] for v in views if v["robot_state"] is None]
        if missing or not views:
            rec["why"] = f"no_robot_state:{','.join(missing)}" if missing else "no_cameras"
            self._render_frame = rec
            return cameras, spheres, {}
        openings = (self._finger_record or {}).get("opening_norm")
        try:
            masks, mrec = self.robot_render.masks(views, openings=openings)
        except Exception as exc:  # noqa: BLE001 — fall back to the sphere masks, loudly and on record
            logging.getLogger(__name__).warning("IFG-CL1 render mask failed — this frame keeps the sphere masks: %s",
                                                exc, exc_info=True)
            rec.update({"why": "render_failed", "error": f"{type(exc).__name__}: {exc}"})
            self._render_frame = rec
            return cameras, spheres, {}
        rec.update(mrec)
        rec["finger_source"] = "measured" if openings else "keyframe"
        out, render = [], {}
        for cam, mk in zip(cameras, masks):
            render[cam.name] = mk
            if mk is None:
                out.append(cam)
                continue
            sph = cam.robot_mask
            union = mk if sph is None else (np.asarray(sph, bool) | mk)
            c = rec["cameras"].setdefault(cam.name, {})
            c["n_sphere_px"] = 0 if sph is None else int(np.asarray(sph, bool).sum())
            c["n_union_px"] = int(union.sum())
            c["n_render_only_px"] = int((mk & ~np.asarray(sph, bool)).sum()) if sph is not None else int(mk.sum())
            out.append(dataclasses.replace(cam, robot_mask=union, device_depth=None))
        rec["applied"] = any(m is not None for m in masks)
        self._render_frame = rec
        return out, spheres, render

    def _t78_on(self) -> bool:
        """T78 갈래 A — is any attention-surface post-processing flag on (`esdf.surface_*`)? Off = IFG-CL1 as is."""
        e = self.config.esdf
        return bool(getattr(e, "surface_split", False) or getattr(e, "surface_keep_last", False)
                    or getattr(e, "surface_grasp_hold", False) or getattr(e, "surface_no_ball", False)
                    or str(getattr(e, "surface_target_check", "off")) != "off")

    # --- T78d — begin
    def _surface_crease_params(self):
        """T78d — `attention_surface_crease.CreaseParams` of `esdf.surface_crease_*`, or None (`surface_crease_cut` off:
        `select_target_surface` gets `crease=None`, the LOCK graph as is)."""
        if not bool(getattr(self.config.esdf, "surface_crease_cut", False)):
            return None
        from AG3S.ag3s.runtime.attention_surface_crease import from_esdf

        return from_esdf(self.config.esdf)

    def _surface_crease_kwargs(self) -> dict:
        """T78d — `{}` when off (the `select_target_surface` call is the T78 B call), else `{"crease": params}`."""
        p = self._surface_crease_params()
        return {} if p is None else {"crease": p}
    # --- T78d — end

    # --- T97 — begin: hand freeze of the crease region (`esdf.surface_crease_hand_freeze_mm`, None = off)
    def _t97_freeze_check(self) -> Optional[dict]:
        """T97 §1.2 — None when off, else the `freeze` record: `applied` iff the latch is searching · latched · closing
        (nothing attached, not placed, not HELD), a region was accepted earlier this episode, and the grasping palm
        point (`_grasp_palm_points`, this request's `robot_state` · contact context) lies within
        `surface_crease_hand_freeze_mm` of that region's centroid. Applied → this request selects no region (the A4
        rule: carve only), so the hand layer keeps the last accepted region (selected with the hand far)."""
        e = self.config.esdf
        d_mm = getattr(e, "surface_crease_hand_freeze_mm", None)
        if d_mm is None:
            return None
        placed = bool(getattr(self._target_confirm, "_placed_seen", False))
        latch = ("attached" if self._attached is not None else "placed" if placed
                 else "closing" if (self._grasp_active and self._grasp_latched)
                 else "held" if self._grasp_active else "latched" if self._grasp_latched else "searching")
        fz: dict[str, Any] = {"applied": False, "d_mm": float(d_mm), "latch": latch}
        last = getattr(self, "_t97_last_region", None)
        if last is None:
            fz["why"] = "no_accepted_region"
            return fz
        fz["region_age_frames"] = int(self.frame_index) - int(last["frame_index"])
        if latch not in ("searching", "latched", "closing"):
            fz["why"] = "outside_latch_window"
            return fz
        robot_state, context = getattr(self, "_t97_freeze_inputs", (None, None))
        palms, fz["palm_source"] = self._grasp_palm_points(robot_state, context)
        if not palms:
            fz["why"] = "no_palm"
            return fz
        palm_mm = float(min(np.linalg.norm(np.asarray(p, np.float64) - last["centroid"]) for p in palms)) * 1e3
        fz["palm_mm"] = round(palm_mm, 1)
        if palm_mm > float(d_mm):
            fz["why"] = "palm_far"
            return fz
        fz["applied"] = True
        return fz
    # --- T97 — end

    def _attention_surface_update(self, observations, cameras, sphere_masks, render_masks,
                                  ats_points=None) -> dict[str, Any]:
        """IFG-CL1 (`esdf.target_extent == "attention_surface"`) — this request's code images from attention + depth
        (`runtime.attention_surface.select_target_surface`), folded into the oracle memory. Returns the oracle record
        (`segmentation` = whether a code image was made). The surface record is `self._surface_frame`.

        T78 갈래 A (`esdf.surface_*`, all off by default — then this is IFG-CL1 call for call): A4 skips the selection
        while a grasp is in progress, A1 cuts the region (`attention_surface_post.split_region`), A2 rejects a region
        that is not the ATS target `ats_points` (the manipulated geometry the caller passes), A3 carves (does not fold)
        the memory on a request without an accepted region. The record is `self._surface_frame["t78"]`."""
        from AG3S.ag3s.runtime.attention_surface import (
            ARM_RENDER, ARM_SPHERES, CAMERA_ORDER, SurfaceView, pad_missing_views, select_target_surface)

        if self._t78_on():
            return self._attention_surface_update_t78(observations, cameras, sphere_masks, render_masks, ats_points)
        render_on = getattr(self.config.esdf, "robot_mask", "spheres") == "render"
        obs_by = {}
        for obs in observations or ():
            cam_id = getattr(obs, "camera_id", None)
            obs_by[cam_id.value if cam_id is not None else str(getattr(obs, "name", ""))] = obs
        cam_by = {c.name: c for c in cameras}
        views, mask_src = [], {}
        for name in CAMERA_ORDER:
            cam, obs = cam_by.get(name), obs_by.get(name)
            if cam is None or obs is None:
                continue
            mk = render_masks.get(name) if render_on else None
            mask_src[name] = "render" if mk is not None else "spheres"
            if mk is None:
                mk = sphere_masks.get(name)
            if mk is None:
                mk = np.zeros(np.shape(cam.depth), bool)
                mask_src[name] = "none"
            views.append(SurfaceView(name=name, depth_m=np.asarray(cam.depth, np.float64),
                                     K=np.asarray(cam.camera_intrinsics, np.float64),
                                     T_base_cam=np.asarray(cam.T_base_cam, np.float64),
                                     robot_mask=np.asarray(mk, bool),
                                     attention=getattr(obs, "attention_map", None)))
        if self.surface_pad_missing_cameras:   # SL7 (off: the views as they are)
            views, padded = pad_missing_views(views)
            mask_src.update({name: "dummy" for name in padded})
        res = select_target_surface(views, arm=ARM_RENDER if render_on else ARM_SPHERES,
                                    device=_ag3s_config.ATTENTION_SURFACE_DEVICE,   # T78 B
                                    **self._surface_crease_kwargs())   # T78d (off: no kwarg, the T78 B call)
        surf = dict(res.record)
        surf["robot_mask_source"] = mask_src
        self._surface_frame = surf
        self._surface_codes = res.codes
        rec: dict[str, Any] = {"segmentation": res.codes is not None, "source": "attention_surface"}
        if res.codes is None:
            mem = self._oracle_memory_or_new()
            rec["memory"] = {"n_samples": len(mem), "update": mem.n_updates, "updated": False}
            return rec
        return self._oracle_fold(observations, res.codes,
                                 {"target": None, "codes": {"attention_surface": 1}}, rec)

    # --- T78 갈래 A: attention-surface region post-processing (`esdf.surface_*`) ------------------------------
    def _surface_views(self, observations, cameras, sphere_masks, render_masks):
        """The `SurfaceView`s (`CAMERA_ORDER`) and robot-mask sources of `_attention_surface_update` (same rule)."""
        from AG3S.ag3s.runtime.attention_surface import CAMERA_ORDER, SurfaceView, pad_missing_views

        render_on = getattr(self.config.esdf, "robot_mask", "spheres") == "render"
        obs_by = {}
        for obs in observations or ():
            cam_id = getattr(obs, "camera_id", None)
            obs_by[cam_id.value if cam_id is not None else str(getattr(obs, "name", ""))] = obs
        cam_by = {c.name: c for c in cameras}
        views, mask_src = [], {}
        for name in CAMERA_ORDER:
            cam, obs = cam_by.get(name), obs_by.get(name)
            if cam is None or obs is None:
                continue
            mk = render_masks.get(name) if render_on else None
            mask_src[name] = "render" if mk is not None else "spheres"
            if mk is None:
                mk = sphere_masks.get(name)
            if mk is None:
                mk = np.zeros(np.shape(cam.depth), bool)
                mask_src[name] = "none"
            views.append(SurfaceView(name=name, depth_m=np.asarray(cam.depth, np.float64),
                                     K=np.asarray(cam.camera_intrinsics, np.float64),
                                     T_base_cam=np.asarray(cam.T_base_cam, np.float64),
                                     robot_mask=np.asarray(mk, bool),
                                     attention=getattr(obs, "attention_map", None)))
        if self.surface_pad_missing_cameras:   # SL7 (off: the views as they are)
            views, padded = pad_missing_views(views)
            mask_src.update({name: "dummy" for name in padded})
        return views, mask_src, render_on

    def _oracle_carve(self, observations) -> dict[str, Any]:
        """T78 A3 — carve (not fold) the oracle memory with this request's depth (`OracleMemory.carve_only`)."""
        from AG3S.ag3s.runtime.oracle_segmentation import OracleView

        mem = self._oracle_memory_or_new()
        scale = float(self.config.pointcloud.depth_scale)
        views = []
        for obs in observations or ():
            if getattr(obs, "depth", None) is None:
                continue
            T = (np.asarray(obs.resolve_T_base_cam(self.robot_model), np.float64)
                 if hasattr(obs, "resolve_T_base_cam") else np.asarray(obs.T_base_cam, np.float64))
            d = np.asarray(obs.depth, np.float64) * scale
            views.append(OracleView(depth_m=d, K=np.asarray(obs.camera_intrinsics, np.float64), T_base_cam=T,
                                    labels=np.zeros(d.shape, np.uint8)))
        t0 = time.monotonic()
        out = mem.carve_only(views) if views else {"n_carved": 0, "n_samples": len(mem), "update": mem.n_updates}
        return {**out, "updated": False, "carved": True, "carve_ms": round((time.monotonic() - t0) * 1e3, 3)}

    def _attention_surface_update_t78(self, observations, cameras, sphere_masks, render_masks,
                                      ats_points) -> dict[str, Any]:
        """T78 갈래 A — `_attention_surface_update` with the `esdf.surface_*` steps (see there and
        `runtime.attention_surface_post`). Accepted region → folded into the memory as before. No accepted region
        (abstain, A2 `not_ats_target`): `surface_keep_last` carves the memory (no fold), otherwise nothing changes
        (IFG-CL1). A4 hold: nothing is selected, nothing is folded; the memory is carved only."""
        from AG3S.ag3s.runtime.attention_surface import ARM_RENDER, ARM_SPHERES, graph_config, select_target_surface
        from AG3S.ag3s.runtime import attention_surface_post as post_mod

        e = self.config.esdf
        t0 = time.perf_counter()
        post: dict[str, Any] = {"surface_split": bool(e.surface_split),
                                "surface_target_check": str(e.surface_target_check),
                                "surface_keep_last": bool(e.surface_keep_last),
                                "surface_grasp_hold": bool(e.surface_grasp_hold),
                                "surface_no_ball": bool(e.surface_no_ball), "ms": {}}
        mem = self._oracle_memory_or_new()
        rec: dict[str, Any] = {"segmentation": False, "source": "attention_surface"}
        if e.surface_grasp_hold and (self._grasp_active or self._attached is not None):
            # A4: no selection, no fold — the last accepted region stands. The memory is still carved (only samples
            # this request's depth sees through go, the TSDF's own free-space rule: a pushed object's old surface).
            post["hold"] = {"grasp_active": bool(self._grasp_active), "attached": self._attached is not None}
            self._surface_frame = {"applied": False, "why": "grasp_hold", "t78": post}
            self._surface_codes = None
            rec["memory"] = {**self._oracle_carve(observations), "frozen": True}
            post["ms"]["total"] = round((time.perf_counter() - t0) * 1e3, 3)
            return rec
        # --- T97 — begin: hand freeze (off: `_t97_freeze_check` is None, nothing here runs)
        freeze = self._t97_freeze_check()
        if freeze is not None:
            post["freeze"] = freeze
            if freeze["applied"]:   # the A4 rule: no selection, no fold, carve only — the last accepted region stands
                self._surface_frame = {"applied": False, "why": "crease_hand_freeze", "freeze": freeze, "t78": post}
                self._surface_codes = None
                rec["memory"] = {**self._oracle_carve(observations), "frozen": True}
                post["ms"]["total"] = round((time.perf_counter() - t0) * 1e3, 3)
                return rec
        # --- T97 — end
        views, mask_src, render_on = self._surface_views(observations, cameras, sphere_masks, render_masks)
        if bool(getattr(e, "surface_seed_ats_gate", False)):   # SL7f (off: the views as they are)
            views, post["seed_ats_gate"] = post_mod.ats_gate_views(views, ats_points)
        res = select_target_surface(views, arm=ARM_RENDER if render_on else ARM_SPHERES,
                                    device=_ag3s_config.ATTENTION_SURFACE_DEVICE,   # T78 B
                                    **self._surface_crease_kwargs())   # T78d (off: no kwarg, the T78 B call)
        surf = dict(res.record)
        surf["robot_mask_source"] = mask_src
        codes = res.codes
        hull_fill = bool(getattr(e, "surface_hull_fill", False))   # T78b
        dropped = np.zeros((0, 3))                                  # T78b: samples of the components A1 dropped
        solid = bool(getattr(e, "surface_solid_owned", False))     # T96
        if codes is not None and (e.surface_split or str(e.surface_target_check) != "off" or hull_fill or solid):
            t1 = time.perf_counter()
            region = post_mod.region_from_codes(views, codes, voxel=float(graph_config().voxel))
            post["region"] = post_mod.extent_record(region)
            if e.surface_split:   # A1
                c = self.config.clustering
                if c.attention_split_radius is None:
                    raise ValueError("esdf.surface_split 는 clustering.attention_split_radius 의 재군집 반경을 씁니다 — "
                                     "split 이 꺼진 설정 (null) 에서는 켤 수 없습니다")
                mo = self._max_opening
                keep, post["split"] = post_mod.split_region(
                    region, max_opening=mo.value_m if mo.known else None, radius=float(c.attention_split_radius),
                    min_points=int(c.min_points), min_ratio=float(c.attention_split_ratio),
                    partition=bool(c.attention_split_partition),
                    partition_min_drop=float(c.attention_partition_min_drop),
                    **({} if getattr(e, "surface_reattach_hull_mm", None) is None      # T78b
                       else {"reattach_hull": float(e.surface_reattach_hull_mm) * 1e-3}))
                if post["split"]["applied"]:
                    if hull_fill:   # T78b
                        dropped = post_mod.pixel_points(views, region, ~keep)
                    codes = post_mod.restrict_codes(codes, region, keep)
                    region = post_mod.subset(region, keep)
                    post["region_after_split"] = post_mod.extent_record(region)
            if str(e.surface_target_check) != "off":   # A2
                ok, post["target_check"] = post_mod.target_check(region, ats_points)
                if not ok:
                    codes = None
                    surf["selection_applied"] = bool(surf.get("applied"))
                    surf["applied"] = False
                    surf["why"] = "not_ats_target"
            if hull_fill and codes is not None:   # T78b: this request's accepted region → the hull the fill uses
                post["hull"] = self._surface_hull_store(region, dropped)
            if solid and codes is not None:   # T96: this request's accepted region → the solid's R
                post["solid_region"] = self._surface_solid_store(region)
            # --- T96c — begin: the same request's cameras → the shadow path (only when on; stored with the region)
            if (solid and codes is not None and getattr(e, "surface_solid_shadow_mm", None) is not None
                    and (post.get("solid_region") or {}).get("stored")):
                post["solid_shadow_views"] = self._surface_solid_shadow_store(views, codes)
            # --- T96c — end
            post["ms"]["post"] = round((time.perf_counter() - t1) * 1e3, 3)
        post["ms"]["total"] = round((time.perf_counter() - t0) * 1e3, 3)
        surf["t78"] = post
        self._surface_frame = surf
        self._surface_codes = codes
        if codes is None:
            if e.surface_keep_last:
                rec["memory"] = self._oracle_carve(observations)
            else:
                rec["memory"] = {"n_samples": len(mem), "update": mem.n_updates, "updated": False}
            return rec
        # --- T97 — begin: this accepted region's centroid → the hand-freeze reference (only when on)
        if getattr(e, "surface_crease_hand_freeze_mm", None) is not None:
            reg = post.get("region_after_split") or post.get("region") or {}
            c = reg.get("centroid") or surf.get("selected_centroid")
            if c is not None:
                self._t97_last_region = {"centroid": np.asarray(c, np.float64), "frame_index": int(self.frame_index)}
        # --- T97 — end
        rec["segmentation"] = True
        return self._oracle_fold(observations, codes, {"target": None, "codes": {"attention_surface": 1}}, rec)

    # --- IFG-CL2: attention-surface protection of the `ball_owned` split ---------------------------------------
    def _attention_surface_hybrid_update(self, observations, cameras, sphere_masks, render_masks) -> None:
        """IFG-CL2 (`esdf.target_extent == "attention_surface_hybrid"`) — this request's LOCK selection
        (`select_target_surface`, the same views and robot mask as `_attention_surface_update`) and its graph-node
        samples (`attention_surface_hybrid.hybrid_samples`). Sets `_surface_frame` (record), `_surface_codes` (code
        images, recorded) and `_surface_hybrid` (samples, None on abstain); the oracle memory is not touched.
        `_build_esdf` turns the samples into the protection (`_hybrid_protect`)."""
        from AG3S.ag3s.runtime.attention_surface import (
            ARM_RENDER, ARM_SPHERES, CAMERA_ORDER, SurfaceView, select_target_surface)
        from AG3S.ag3s.runtime.attention_surface_hybrid import hybrid_samples

        render_on = getattr(self.config.esdf, "robot_mask", "spheres") == "render"
        obs_by = {}
        for obs in observations or ():
            cam_id = getattr(obs, "camera_id", None)
            obs_by[cam_id.value if cam_id is not None else str(getattr(obs, "name", ""))] = obs
        cam_by = {c.name: c for c in cameras}
        views, mask_src = [], {}
        for name in CAMERA_ORDER:
            cam, obs = cam_by.get(name), obs_by.get(name)
            if cam is None or obs is None:
                continue
            mk = render_masks.get(name) if render_on else None
            mask_src[name] = "render" if mk is not None else "spheres"
            if mk is None:
                mk = sphere_masks.get(name)
            if mk is None:
                mk = np.zeros(np.shape(cam.depth), bool)
                mask_src[name] = "none"
            views.append(SurfaceView(name=name, depth_m=np.asarray(cam.depth, np.float64),
                                     K=np.asarray(cam.camera_intrinsics, np.float64),
                                     T_base_cam=np.asarray(cam.T_base_cam, np.float64),
                                     robot_mask=np.asarray(mk, bool),
                                     attention=getattr(obs, "attention_map", None)))
        res = select_target_surface(views, arm=ARM_RENDER if render_on else ARM_SPHERES, keep_debug=True)
        surf = dict(res.record)
        surf["robot_mask_source"] = mask_src
        t0 = time.perf_counter()
        self._surface_hybrid = hybrid_samples(res)
        surf.setdefault("ms", {})["samples"] = round((time.perf_counter() - t0) * 1e3, 3)
        self._surface_frame = surf
        self._surface_codes = res.codes

    def _hybrid_protect(self, geometry_points, ball):
        """IFG-CL2 — `(SurfaceProtectEvidence | None, record)` for this frame (`attention_surface_hybrid.hybrid_evidence`
        with the identity rule `esdf.surface_hybrid_identity` and the oracle path's radius, one fusion voxel).
        IFG-CL2b: the other nodes within `esdf.surface_hybrid_other_exclude_voxels` fusion voxels of the same geometry
        points are dropped from the other evidence (0 = IFG-CL2)."""
        from AG3S.ag3s.runtime.attention_surface_hybrid import hybrid_evidence

        return hybrid_evidence(self._surface_hybrid, self._surface_frame,
                               np.zeros((0, 3)) if geometry_points is None else geometry_points, ball,
                               radius=float(self.config.timing.fusion_voxel_size),
                               rule=str(getattr(self.config.esdf, "surface_hybrid_identity", "both")),
                               other_exclude_voxels=float(
                                   getattr(self.config.esdf, "surface_hybrid_other_exclude_voxels", 0.0)))

    @property
    def subtask_label(self) -> Optional[str]:
        """The confirmed subtask label after the latest grounding call (None before one)."""
        return self._target_confirm.subtask_label

    def set_placed(self, placed: bool) -> None:
        """The caller that owns the grasp latch says it is in PLACED (SUBTASK-c B3), given where
        `set_grasp_active` is. Sticky for the episode (`reset()` clears it). With
        `clustering.subtask_gate` on and a confirmed `home` label, the placed manipulated object is
        then released — nothing is carved from it on. A revoked false attach is not PLACED."""
        self._target_confirm.note_placed(bool(placed))

    def set_finger_joints(self, values: Optional[Mapping[str, float]], *,
                          record: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        """The finger joints **at capture time** for both robot models (T29).

        Before T29 every finger joint was pinned at 0 (closed) because it is not in `q`, so with the
        gripper open the model fingers sat in the middle of the object between the real fingers: the
        self-filter deleted the apple there and the constraints saw the apple inside the fingers.
        The caller that knows the measured opening (`SafePolicy`: the 16D state's gripper columns
        through `robot_models/gripper_state`) sets it here before `process*`; every numeric FK in
        this frame — self-filter, depth robot mask, fine window, attach, reach — then uses it.

        `values = None` restores each model's construction defaults (closed). Models without
        finger parameters (`set_joint_parameters`) are skipped. `record` is stored verbatim with the
        applied values in `metrics["finger_joints"]` from the next frame on. Returns that record.
        """
        seen: set[int] = set()
        for model in (self.robot_model, self.constraint_robot_model):
            setter = getattr(model, "set_joint_parameters", None)
            if model is None or not callable(setter) or id(model) in seen:
                continue
            seen.add(id(model))
            names = tuple(getattr(model, "param_joint_names", ()) or ())
            setter(None if values is None
                   else {k: float(v) for k, v in values.items() if k in names})
        self._finger_record = {
            "source": "model_default" if values is None else "caller",
            **dict(record or {}),
            "set_by_caller": values is not None,
            "applied": self._finger_values_applied(),
        }
        return dict(self._finger_record)

    def _finger_values_applied(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for role, model in (("self_filter", self.robot_model),
                            ("constraint", self.constraint_robot_model)):
            values = getattr(model, "joint_parameters", None) if model is not None else None
            if isinstance(values, dict):
                out[role] = {k: float(v) for k, v in values.items()}
        return out

    @property
    def finger_record(self) -> dict[str, Any]:
        """What `metrics["finger_joints"]` carries (T29)."""
        return self._finger_frame_record()

    def _finger_frame_record(self) -> dict[str, Any]:
        """This frame's finger joints, **read back from the models** (T29).

        `source`: whatever `set_finger_joints` was told (`set_by_caller: true`; SafePolicy says
        `state[7],state[15]` or `exec_feedback...`);
        `model_state` = someone set the models directly (offline: `camera_observation` from the
        MuJoCo scene); `model_default` = nobody did — the fingers are at the construction default
        (closed), which leaks open fingers through the self-filter now that `link_*_arm_5`'s
        oversized URDF capsule no longer hides them. That case is warned about once.
        """
        rec = dict(self._finger_record)
        rec["applied"] = self._finger_values_applied()
        if not rec.get("set_by_caller"):
            defaults = [getattr(m, "joint_parameters_are_default", True)
                        for m in (self.robot_model, self.constraint_robot_model)
                        if m is not None and getattr(m, "param_joint_names", ())]
            rec["source"] = "model_default" if all(defaults) else "model_state"
            if defaults and all(defaults) and not getattr(self, "_warned_finger_default", False):
                self._warned_finger_default = True
                logging.getLogger(__name__).warning(
                    "AG3S: finger joints are at the model default (closed) — nobody set the "
                    "measured opening (AG3S.set_finger_joints / SafePolicy / camera_observation). "
                    "With open hands the finger points survive the self-filter and the constraint "
                    "fingers sit between the real ones (T29)")
        return rec

    def _overlap_distance(self) -> float:
        """`clustering.destination_overlap_distance`, or one cloud voxel (T26)."""
        cfg = self.config
        if cfg.clustering.destination_overlap_distance is not None:
            return float(cfg.clustering.destination_overlap_distance)
        voxel = float(cfg.pointcloud.voxel_size)
        return voxel if voxel > 0.0 else float(cfg.clustering.eps)

    def admissibility_of(self, points: np.ndarray):
        """`Admissibility` of an arbitrary point set against this AG3S's max opening and its
        current destination — the same rule grounding applies to clusters (T26)."""
        cfg = self.config.clustering
        return assess(np.asarray(points, np.float64).reshape(-1, 3), extents=None,
                      max_opening_m=self._max_opening.value_m if self._max_opening.known else None,
                      destination=self.destination, overlap_distance=self._overlap_distance(),
                      overlap_fraction=float(cfg.destination_overlap_fraction),
                      hand_sized_m=getattr(cfg, "graspable_hand_sized", None))

    # ------------------------------------------------------- explicit grasp state, injected
    @property
    def attached(self) -> Optional[AttachedCollisionGeometry]:
        """The object AG3S believes is in the gripper, or None.

        T43 R2 (`held_body_cover`): after a frame ran, the geometry that frame's constraint set
        carries (same object) — its primitives are that frame's query spheres. Off: `_attached`.
        """
        if self._attached is not None and self._held_query is not None \
                and self._frame_attached is not None:
            return self._frame_attached
        return self._attached

    def attach(
        self,
        geometry: AttachedCollisionGeometry | TargetGeometry,
        *,
        robot_state: Optional[np.ndarray] = None,
        parent_link: Optional[str] = None,
        allowed_contact_links: Any = (),
        label: str = "attached_object",
        timestamp: Optional[float] = None,
        reach: Optional[float] = None,
        hold_link: Optional[str] = None,
        geometry_state: Optional[np.ndarray] = None,
        reach_sticky: Optional[Mapping[str, Any]] = None,
        reach_centroid: Optional[np.ndarray] = None,
    ) -> AttachedCollisionGeometry:
        """Record an externally confirmed grasp. **AG3S never calls this itself.**

        **T32 H2 — a `TargetGeometry` is attached as fitted spheres on the palm.** The observed
        points are fitted with a sphere (`robot_models.held_object.fit_surface_sphere`: the centre
        of a convex object from its one visible side, radius ≤ half the max opening); the primary
        sphere is that fit + one fine voxel of pad, and observed points still outside it (stem,
        leaf) get a small cover sphere each (`covering_spheres`, ≤ `max_attached_primitives` in
        all). The snapshot rides `hold_link`: `None` = the palm the grasping finger hangs from
        (`palm_link_for`) when the constraint builder reserved it, else `parent_link` itself. The
        reach gate below is still measured from `parent_link` (the grasping finger, T22). These
        spheres are the held object from here on: self-filter spheres (H1), query spheres for the
        optimizer, the field's seed exclusion. `held_record` says how they were made.

        **The snapshot uses the state the geometry was captured at** (`geometry_state`; `None` =
        looked up for the manipulated object's `last_seen_frame`, else `robot_state`). The attach
        request comes one request (8 steps) or more after the geometry was observed (T22 order (a),
        T30 F4 `settled`), and by then the hand has moved — by the lift, in the recordings: the
        pre-T32 snapshot at the attach request's q put the held points 12–46 mm off the apple
        (T31-diag D3); at the capture q the fitted centre is 1.5–3.5 mm off (T32a §2). The reach gate
        still uses `robot_state` (where the hand is now).

        Pass an `AttachedCollisionGeometry` to attach a known shape, or a `TargetGeometry` together
        with `robot_state` and `parent_link` to snapshot what perception last fitted. Either way the
        result is a snapshot: from here on the object's existence is a fact about the gripper, not a
        claim about what the cameras can see.

        There is deliberately no grasp detector behind this. AG3S cannot tell a closed gripper
        holding a cup from a closed gripper holding nothing, and guessing would mean either an
        invisible object or a phantom one attached to the hand.

        **It does refuse the impossible (T22).** `reach` (m) bounds the distance between the parent
        link's origin and the object's centroid; beyond it the call raises `AttachRejected` with the
        measured distance and changes nothing. This is the last gate behind whoever decided the
        grasp: T14 seq 26 snapshotted a cluster 636 mm from `ee_finger_l1` and the phantom then
        violated −3.1 mm at the grasp instant. `SafePolicy` always passes `LatchConfig.reach`
        (default `attached.DEFAULT_ATTACH_REACH_M`, provisional — see there).

        `reach=None` (the default for direct callers) skips the check, so existing callers keep
        their behaviour: `trajopt/experiments/grasp_damage.py` attaches MuJoCo's true apple to
        `link_left_arm_6`, whose origin is ~270 mm from the apple (T17 FK), and a hand-sized default
        would refuse it. A limit only means something relative to a parent link.

        **V11AB-pb6 — `reach_sticky`** (benchmark branch, SL5i; ``None`` default = unchanged). The caller's grasp latch
        already saw the reach gate pass **within this closing attempt** (`LatchConfig.reach_sticky`: the object does
        not move before it is grasped, so "the hand was within reach of it" does not change inside one attempt; a later
        capture re-measured it at 123-133 mm in SL5g pb5-C). Pass the latch's ``evidence["reach_sticky"]`` (with a
        ``passed`` record) and the distance is still measured but no longer refused; ``held_record["reach_gate"]``
        keeps the measured value, the limit and the latch's pass. Without a ``passed`` record the gate is as above.
        T46g (SL5b): `reach_centroid` (base frame) replaces the geometry's centroid **in the reach
        gate only** — `SafePolicy` with `clustering.latch_reach_hand_relative` passes the occluded
        object's last observed centroid carried with the hand to `robot_state`, the same point its
        latch measured. `None` (default) = the geometry's centroid, as before.

        The attach frame is the given `parent_link`. With a finger link (the default grasp links are
        `ee_finger_l1`/`ee_finger_r1`) the snapshot rides on that finger, so any later change of the
        gripper opening moves the object with that finger rather than with the hand — callers should
        attach only once the opening has settled (the T22 latch does).
        """
        from AG3S.ag3s.constraints.attached import (
            AttachRejected,
            _link_pose_numeric,
            attach_from_target,
            attached_reach,
            parent_reach,
        )

        # **T26 — only an admissible object is ever held.** Attach grants contact permission to the
        # gripper and carves the object out of the field; the crate must never get either. Same
        # rule as grounding (narrowest principal extent ≤ max opening, not the destination), on the
        # points being attached. Extents are rotation-invariant, so parent-frame points serve.
        pts = getattr(geometry, "points", None)
        if (pts is None or not len(np.asarray(pts).reshape(-1, 3))) \
                and isinstance(geometry, AttachedCollisionGeometry):
            pts = self._primitive_surface_points(geometry)
        if pts is None or not len(np.asarray(pts).reshape(-1, 3)):
            raise AttachRejected(
                "inadmissible: the geometry has no points, so it cannot be shown to be graspable",
                parent_link=None if parent_link is None else str(parent_link))
        pts = np.asarray(pts, np.float64).reshape(-1, 3)
        if isinstance(geometry, AttachedCollisionGeometry):
            T = np.asarray(geometry.T_parent_object, np.float64)
            # For the destination overlap the points must be in the base frame; without a pose the
            # extent test still applies and the overlap is checked on the base-frame path only.
            adm = self.admissibility_of(pts @ T[:3, :3].T + T[:3, 3]) if robot_state is None \
                else self.admissibility_of(self._attached_in_base(geometry, robot_state, pts))
        else:
            adm = self.admissibility_of(pts)
        if not adm.admissible:
            raise AttachRejected(
                f"inadmissible ({adm.reason}): narrowest extent "
                f"{'?' if adm.narrowest_extent_m is None else f'{adm.narrowest_extent_m * 1000.0:.1f}'}"
                f" mm vs max opening "
                f"{'?' if adm.max_opening_m is None else f'{adm.max_opening_m * 1000.0:.1f}'} mm, "
                f"destination overlap {adm.destination_overlap:.2f}",
                parent_link=None if parent_link is None else str(parent_link))

        sticky_pass = (dict(reach_sticky["passed"]) if reach_sticky and reach_sticky.get("passed")
                       else None)
        reach_gate: Optional[dict] = None
        if isinstance(geometry, AttachedCollisionGeometry):
            if reach is not None:
                dist = attached_reach(geometry)
                if sticky_pass is not None:
                    reach_gate = self._sticky_reach_gate(dist, reach, sticky_pass)
                elif dist is not None and dist > float(reach):
                    raise AttachRejected(
                        f"reach: attached geometry centroid is {dist * 1000.0:.1f} mm from "
                        f"{geometry.parent_link!r}'s origin, over the {float(reach) * 1000.0:.0f} mm "
                        "limit", reach_m=dist, limit_m=float(reach),
                        parent_link=geometry.parent_link)
            self._attached = geometry
            self._held_query = None
            self._frame_attached = None
            # A prebuilt attachment keeps its own primitives (they are the held object's spheres
            # for the self-filter and the optimizer); nothing is fitted.
            self._held_record = {"mode": "prebuilt", "frame_link": geometry.parent_link,
                                 "n_spheres": len(geometry.primitives),
                                 **({} if reach_gate is None else {"reach_gate": reach_gate})}
            return self._attached
        if robot_state is None or parent_link is None:
            raise ValueError(
                "attaching a TargetGeometry needs the robot_state the grasp closed in and the "
                "parent_link it closed on; a later state would bake in however far the arm has moved"
            )
        if self.constraint_robot_model is None:
            raise ValueError("attaching needs a robot model to invert the parent link's pose")

        if reach is not None:
            centroid = getattr(geometry, "centroid", None)
            if centroid is None and getattr(geometry, "points", None) is not None \
                    and len(geometry.points):
                centroid = np.asarray(geometry.points, np.float64).reshape(-1, 3).mean(axis=0)
            if reach_centroid is not None:  # T46g
                centroid = np.asarray(reach_centroid, np.float64).reshape(3)
            if centroid is None:
                raise AttachRejected("reach: the target has neither a centroid nor points, so "
                                     "its distance to the hand cannot be checked",
                                     limit_m=float(reach), parent_link=str(parent_link))
            reach_state = robot_state
            if self.reach_at_capture:
                # V11AB-pb1: the centroid against the hand pose it was observed with (see __init__).
                reach_state = self._snapshot_state(geometry, robot_state, geometry_state)[0]
            dist = parent_reach(self.constraint_robot_model, reach_state, str(parent_link),
                                centroid)
            if sticky_pass is not None:
                reach_gate = self._sticky_reach_gate(dist, reach, sticky_pass)
            elif dist > float(reach):
                raise AttachRejected(
                    f"reach: target centroid is {dist * 1000.0:.1f} mm from {parent_link!r}'s "
                    f"origin, over the {float(reach) * 1000.0:.0f} mm limit",
                    reach_m=dist, limit_m=float(reach), parent_link=str(parent_link))

        frame_link = self._resolve_hold_link(str(parent_link), hold_link)
        primitives, held_record = self._held_primitives(pts)
        snap_state, snap_source = self._snapshot_state(geometry, robot_state, geometry_state)
        T_snap = _link_pose_numeric(self.constraint_robot_model, snap_state, frame_link)
        T_now = _link_pose_numeric(self.constraint_robot_model, robot_state, frame_link)
        T_parent = np.linalg.inv(T_snap)
        # T34 J1: the fit spheres as T32 made them are the self-filter copy (and the first-frame
        # TSDF free spheres at the capture pose); the query spheres are lifted off the support.
        fit_primitives = list(primitives)
        cap_record = None
        if self._held_cover_cap is not None:
            # T43 Z6 — the query copy only; the self-filter keeps the fit spheres above.
            primitives, cap_record = self._cap_query_primitives(pts, primitives)
        primitives, support_record = self._lift_off_support(primitives, T_now @ T_parent)
        if cap_record is not None:
            primitives, cap_record["n_removed_after_lift"] = self._dedupe_primitives(primitives)
            held_record["cap"] = cap_record
        # `attach_from_target` reads `id`, `points` and `bounding_geometry` only; the primary sphere
        # stands in for the old centroid + max-distance bounding sphere, the covers ride along.
        snapshot_of = _HeldTarget(id=int(getattr(geometry, "id", -1)), points=geometry.points,
                                  bounding_geometry=primitives[0])
        allowed = frozenset(str(link) for link in allowed_contact_links) | {frame_link}
        self._attached = attach_from_target(
            snapshot_of,
            robot_model=self.constraint_robot_model,
            robot_state=snap_state,
            parent_link=frame_link,
            allowed_contact_links=allowed,
            label=label,
            timestamp=time.time() if timestamp is None else float(timestamp),
            extra_primitives=primitives[1:],
        )

        def to_parent(p):
            return T_parent[:3, :3] @ np.asarray(p.center, np.float64) + T_parent[:3, 3]

        self._held_filter_local = [(to_parent(p), float(p.dimensions[0])) for p in fit_primitives]
        g_pts = np.asarray(geometry.points, np.float64).reshape(-1, 3)
        self._held_check_ref = {
            "frame": int(self.frame_index),
            "primary_fit_local": self._held_filter_local[0][0].copy(),
            "primary_fit_radius": float(self._held_filter_local[0][1]),
            "primary_fit_at_attach": (T_now[:3, :3] @ self._held_filter_local[0][0] + T_now[:3, 3]),
            "object_centroid_at_attach": (np.asarray(geometry.centroid, np.float64).reshape(3)
                                          if getattr(geometry, "centroid", None) is not None
                                          else g_pts.mean(axis=0)),
        }
        self._held_query = None
        self._frame_attached = None
        if self.held_body_cover:
            body_record = self._attach_body_cover(pts, frame_link, T_parent, T_now @ T_parent,
                                                  support_record)
            held_record["body_cover"] = body_record
        if support_record.get("applied"):
            held_record["fit_spheres"] = held_record.get("spheres")
            held_record["spheres"] = [
                {"centre_m": [round(float(v), 6) for v in p.center],
                 "radius_mm": round(float(p.dimensions[0]) * 1000.0, 3)} for p in primitives]
        self._held_record = {
            **held_record,
            "grasp_link": str(parent_link),
            "frame_link": frame_link,
            "snapshot_state": snap_source,
            # T34 J1: how the query spheres were lifted off the support (plane, band, per sphere).
            "support": support_record,
            "filter_spheres_parent_frame": [
                {"centre_m": [round(float(v), 6) for v in c], "radius_mm": round(r * 1000.0, 3)}
                for c, r in self._held_filter_local],
            "first_free_spheres": len(self._arm_first_free(fit_primitives, snap_state)),
            # T43 T fix 2 — only with `held_free_observed_pad` set.
            **({} if self.held_free_observed_pad is None else {"capture_free": {
                "pad_mm": round(float(self.held_free_observed_pad) * 1000.0, 2),
                "n_points": 0 if self._held_capture_points is None
                else int(len(self._held_capture_points))}}),
            "hand_shift_since_capture_mm": round(
                float(np.linalg.norm(T_now[:3, 3] - T_snap[:3, 3])) * 1000.0, 2),
            # V11AB-pb6 — only when the caller passed a sticky reach pass.
            **({} if reach_gate is None else {"reach_gate": reach_gate}),
            "spheres_parent_frame": [
                {"centre_m": [round(float(v), 6) for v in (T_parent[:3, :3] @ p.center
                                                          + T_parent[:3, 3])],
                 "radius_mm": round(float(p.dimensions[0]) * 1000.0, 3)} for p in primitives],
        }
        return self._attached

    @staticmethod
    def _sticky_reach_gate(dist, reach, sticky_pass: dict) -> dict:
        """V11AB-pb6 — the reach gate's record when the latch's pass stands in for it (`attach(reach_sticky=)`)."""
        over = dist is not None and float(dist) > float(reach)
        return {"sticky": True, "dist_mm": None if dist is None else round(float(dist) * 1000.0, 2),
                "limit_mm": round(float(reach) * 1000.0, 2), "over_limit": bool(over),
                "decided_by": "latch_pass" if over else "measured", "latch_pass": dict(sticky_pass)}

    def _lift_off_support(self, primitives, T_rel) -> tuple[list, dict]:
        """T34 J1 — the held **query** spheres do not cross the support surface at attach.

        The object rests on the support when it is grasped, so a sphere reaching below the plane is
        fit error (T33: all 9 attaches put the primary sphere's bottom 1.8–10.1 mm under the table
        top; every E3b HOLD chunk was that held sphere against the table). Each sphere's centre is
        raised along the plane normal until its bottom clears the support at **both** instants the
        object was on it: at the geometry's capture pose (the snapshot, base frame of `primitives`)
        it clears the plane itself, and at the attach request's pose (`T_rel` = T_now · T_snap⁻¹;
        the hand may have pressed down since the capture — T33 E3b ep1800 r2: 10 mm) it clears the
        plane + the field's surface band, because from that pose on the optimizer reads the table
        through the field, which puts d = 0 up to ~8.8 mm above the plane (T33, 9 of 9 attaches).
        Radii are kept (`held_object.lift_off_support` says why lifting, not capping).

        The plane is the last processed frame's (`_last_support_surfaces`, the rule of
        `_support_plane_z` under the primary sphere's centre); the band is measured in the last
        field (`held_object.field_support_band`) unless `held_support_clearance_m` is set. No plane
        → nothing changes (recorded). Returns `(primitives, record)`.
        """
        from AG3S.ag3s.robot_models.held_object import (
            HELD_SUPPORT_BAND_FALLBACK_M,
            field_support_band,
            lift_off_support,
            support_plane_under,
        )
        from AG3S.ag3s.types import Primitive

        rec: dict[str, Any] = {"applied": False}
        if not self.held_support_lift:
            rec["reason"] = "switched_off"
            return primitives, rec
        primary = np.asarray(primitives[0].center, np.float64)
        plane = support_plane_under(self._last_support_surfaces, primary)
        if plane is None:
            rec["reason"] = "no_support_plane_under_the_object"
            return primitives, rec
        normal, offset, surface = plane
        rec["plane"] = {"normal": [round(float(v), 6) for v in normal],
                        "offset_m": round(float(offset), 6),
                        "surface_id": int(getattr(surface, "id", -1))}
        if self.held_support_clearance_m is not None:
            clearance, source = float(self.held_support_clearance_m), "given"
        else:
            band, band_rec = (None, {"reason": "no_field"})
            if self._last_esdf_field is not None:
                band, band_rec = field_support_band(self._last_esdf_field, normal, offset, primary)
            rec["band"] = band_rec
            if band is not None:
                clearance, source = band, "field_band"
            elif self._last_esdf_field is not None:
                clearance, source = HELD_SUPPORT_BAND_FALLBACK_M, "fallback"
            else:
                clearance, source = 0.0, "no_field"
        rec["clearance_source"] = source
        spheres = [(np.asarray(p.center, np.float64), float(p.dimensions[0])) for p in primitives]
        # Capture pose: the plane itself (geometry — the object was not below its support). Attach
        # request pose: the plane + the field's band (what the optimizer's held↔table row reads from
        # here on). Measured on T33: lifts 7.9–29.3 mm (`T34.impl.md` §1).
        lifted, lift_rec = lift_off_support(spheres, normal, offset, clearance=clearance,
                                            relative_poses=[T_rel], snapshot_clearance=0.0)
        rec.update(lift_rec)
        rec["applied"] = True
        out = [dataclasses.replace(p, center=np.asarray(c, np.float64))
               if isinstance(p, Primitive) else p for p, (c, _) in zip(primitives, lifted)]
        return out, rec

    def held_observation(self) -> Optional[dict[str, Any]]:
        """T34 J2 — the latest frame's view of the held object against the held spheres, or None.

        None when nothing is held, when the manipulated object was **not observed** in the latest
        frame (`last_seen_frame != frame`: while really held its pixels are erased by the
        self-filter, so it is normally unobserved — nothing to compare), or when that observation
        is not after the attach. Otherwise the measurement of
        `held_object.held_observation_check` at the state that frame was captured at, plus the
        held primary sphere's self-filter radius (fit + pad) and the frame. The decision is
        `trajopt.grasp_latch`'s (`LatchConfig.revoke_*`).
        """
        ref = self._held_check_ref
        manip = self._manipulated
        if self._attached is None or ref is None or manip is None:
            return None
        frame = int(manip.frame)
        if int(manip.last_seen_frame) != frame or frame < int(ref["frame"]):
            return None
        q = self._state_by_frame.get(frame)
        if q is None or self.constraint_robot_model is None:
            return None
        from AG3S.ag3s.constraints.attached import _link_pose_numeric
        from AG3S.ag3s.robot_models.held_object import held_observation_check

        T = _link_pose_numeric(self.constraint_robot_model, q, self._attached.parent_link)
        centre = T[:3, :3] @ ref["primary_fit_local"] + T[:3, 3]
        out = held_observation_check(
            observed_centroid=manip.centroid, held_centre=centre,
            held_centre_at_attach=ref["primary_fit_at_attach"],
            object_centroid_at_attach=ref["object_centroid_at_attach"])
        out.update({"frame": frame, "attach_frame": int(ref["frame"]),
                    "held_radius_m": float(ref["primary_fit_radius"]),
                    "n_points": (0 if getattr(manip, "geometry", None) is None
                                 else int(len(np.asarray(manip.geometry.points).reshape(-1, 3)))),
                    "state": str(manip.state)})
        return out

    def _arm_first_free(self, primitives, snap_state) -> list:
        """T32 H3: the spheres (base) freed in the TSDF on the first held frames — the held spheres
        at the geometry's capture pose (where the object was when last integrated) and the
        manipulated object's last pre-grasp fit + one fine voxel (its place on the table)."""
        extra = [(np.asarray(p.center, np.float64).copy(), float(p.dimensions[0]))
                 for p in primitives]                 # base frame at `snap_state`
        if self._last_object_fit is not None:
            c, r = self._last_object_fit
            extra.append((np.asarray(c, np.float64).copy(), float(r) + self._guard_pad()))
        self._held_first_free = extra
        self._held_first_free_frames = 2
        # T43 T fix 2: the last pre-grasp observation, frozen at attach (freed every held frame).
        self._held_capture_points = (
            None if self.held_free_observed_pad is None or self._last_object_points is None
            else self._last_object_points.copy())
        return extra

    def capture_state(self, frame: int) -> Optional[np.ndarray]:
        """The robot state grounding frame ``frame`` was captured at (T32 H2 history), or None."""
        q = self._state_by_frame.get(int(frame))
        return None if q is None else np.asarray(q, np.float64).copy()

    def _snapshot_state(self, geometry, robot_state, geometry_state):
        """`(q, source)` to snapshot `geometry` with (T32 H2): explicit > the frame the manipulated
        object's geometry was last observed in > the attach request's `robot_state`."""
        if geometry_state is not None:
            return np.asarray(geometry_state, np.float64), "given"
        manip = self._manipulated
        if manip is not None and getattr(manip, "geometry", None) is geometry:
            q = self._state_by_frame.get(int(manip.last_seen_frame))
            if q is not None and len(q) == len(np.asarray(robot_state).reshape(-1)):
                return q, f"frame {int(manip.last_seen_frame)} (manipulated last seen)"
        return np.asarray(robot_state, np.float64), "attach_request"

    # T46g — begin
    def _note_manipulated_seen(self, manipulated, robot_state) -> None:
        """SL5b: pin the state of the last frame that **observed** the manipulated object
        (`last_seen_frame == frame`) — the same frame `_snapshot_state` (T32 H2) snapshots with, kept
        past the 16-frame window. A seen frame that keeps the anchor (`subset_kept_anchor`,
        `closing_keep_geometry`) counts: the object was seen at the anchor's place then (the
        association accepted it there), which is what the carry starts from."""
        if int(manipulated.last_seen_frame) != int(manipulated.frame):
            return
        if self.manipulated_kept_this_frame():
            # IFG-HSR: the closing-kept geometry is the pre-closing observation, not this frame's —
            # keep the pin of the frame that observed it and mark it as still standing through here.
            pin = self._manip_seen
            if (pin is not None and pin["id"] == int(manipulated.id)
                    and np.array_equal(pin["centroid"], np.asarray(manipulated.centroid, np.float64).reshape(3))):
                pin["through"] = int(manipulated.frame)
            return
        self._manip_seen = {"frame": int(manipulated.frame), "id": int(manipulated.id),
                            "centroid": np.asarray(manipulated.centroid, np.float64).reshape(3).copy(),
                            "state": np.asarray(robot_state, np.float64).reshape(-1).copy()}

    def manipulated_kept_this_frame(self) -> bool:
        """IFG-HSR — the latest grounding kept the pre-closing geometry (`closing_kept_geometry`) and
        `clustering.latch_reach_kept_unseen` is on: the manipulated object's geometry is not this
        frame's observation. False when the flag is off (T46g as is)."""
        if not getattr(self.config.clustering, "latch_reach_kept_unseen", False):
            return False
        from AG3S.ag3s.stages.target_grounding import CLOSING_KEPT_GEOMETRY

        decision = self._target_confirm.last
        return decision is not None and getattr(decision, "reason", None) == CLOSING_KEPT_GEOMETRY

    def manipulated_seen_state(self) -> Optional[tuple[int, np.ndarray]]:
        """SL5b — `(frame, q)`: the manipulated object's `last_seen_frame` and the robot state that
        frame was captured at. None when unknown: nothing manipulated, no pin for that frame / id,
        or the centroid changed since without an observation (then a caller must not pretend to
        know where the hand was). Read by `SafePolicy` only with
        `clustering.latch_reach_hand_relative`; reading it changes nothing."""
        manip, pin = self._manipulated, self._manip_seen
        if manip is None or pin is None or pin["id"] != int(manip.id) \
                or int(manip.last_seen_frame) not in (pin["frame"], pin.get("through")):
            return None
        if not np.array_equal(pin["centroid"],
                              np.asarray(manip.centroid, np.float64).reshape(3)):
            return None
        return int(pin["frame"]), pin["state"].copy()
    # T46g — end

    def _resolve_hold_link(self, parent_link: str, hold_link: Optional[str]) -> str:
        """The link the held object's snapshot rides (T32 H2). See `attach`."""
        reserved = tuple(getattr(self._builder, "attached_parent_links", ()) or ())
        if hold_link is not None:
            if reserved and str(hold_link) not in reserved:
                raise ValueError(
                    f"hold_link={hold_link!r} has no reserved attached slots (reserved: "
                    f"{list(reserved)}); pass it in attached_parent_links= when building AG3S")
            return str(hold_link)
        from AG3S.ag3s.robot_models.held_object import palm_link_for

        palm = palm_link_for(self.constraint_robot_model, parent_link)
        if palm is not None and (not reserved or palm in reserved):
            return palm
        return parent_link

    def _held_fit_input(self, points):
        """`(points, fit, max_radius)` — the trimmed observed points (base) and their sphere fit."""
        from AG3S.ag3s.constraints.attached import trim_outliers
        from AG3S.ag3s.robot_models.held_object import fit_surface_sphere

        pts = np.asarray(points, np.float64).reshape(-1, 3)
        keep = trim_outliers(pts, 0.020, 3)
        if int(keep.sum()) >= 4:
            pts = pts[keep]
        max_r = 0.5 * self._max_opening.value_m if self._max_opening.known else None
        return pts, fit_surface_sphere(pts, max_radius=max_r), max_r

    def _attach_body_cover(self, points, frame_link, T_parent, T_rel, support_record) -> dict:
        """T43 R2 — the held body's query spheres (parent frame), unlifted and J1-lifted.

        `points` are the observed points (base frame at the capture pose), `T_parent` the inverse
        palm pose at that pose, `T_rel` = T_now · T_snap⁻¹ (the attach request pose, as J1). The
        support the object rested on is the J1 plane (`support_record["plane"]`; else the last
        frame's plane under the fit); the lift is J1's rule (`lift_off_support`, capture pose →
        the plane, attach pose → plane + the band J1 measured) on the **body** spheres. Which of
        the two a frame uses is decided per frame (`_frame_held_attached`). Returns the record.
        """
        from AG3S.ag3s.robot_models.held_object import (
            body_cover_spheres,
            lift_off_support,
            support_plane_under,
        )

        pts, fit, max_r = self._held_fit_input(points)
        slots = int(getattr(self._builder, "max_attached", 0) or 0) or 4
        plane = None
        if isinstance(support_record.get("plane"), dict):
            pl = support_record["plane"]
            plane = (np.asarray(pl["normal"], np.float64), float(pl["offset_m"]))
        else:
            found = support_plane_under(self._last_support_surfaces, fit.centre)
            if found is not None:
                plane = (found[0], float(found[1]))
        body, rec = body_cover_spheres(pts, fit, pad=self._guard_pad(), support=plane,
                                       slip=float(self.held_body_slip_m), max_spheres=slots,
                                       max_radius=max_r)
        cap = self._held_cover_cap
        if cap is not None:
            # T43 Z6 — radius ≤ observed half-width + cap, centre within cap of the observed body
            # centre, duplicates removed; the lift below is computed on the capped spheres.
            from AG3S.ag3s.robot_models.held_object import cap_held_spheres, held_cap_reference

            if rec.get("segments_reason") == "elongated":
                ref = {"skip": "elongated"}
            else:
                ref = held_cap_reference(pts, fit, body_radius=float(rec["body_radius_mm"]) / 1000.0)
            if "skip" in ref:
                rec["cap"] = {"applied": False, **ref}
            else:
                body, cap_rec = cap_held_spheres(body, ref["centre"], ref["half_width"], cap)
                rec["cap"] = {"applied": True, "basis": ref["basis"], **cap_rec}
        band = None
        lifted = body
        if support_record.get("applied") and plane is not None:
            band = float(support_record.get("clearance_mm", 0.0)) / 1000.0
            lifted, lift_rec = lift_off_support(body, plane[0], plane[1], clearance=band,
                                                relative_poses=[T_rel], snapshot_clearance=0.0)
            rec["lift"] = lift_rec
            if cap is not None:
                # Two body spheres lifted to the same height become one (T43 Z1: duplicates).
                from AG3S.ag3s.robot_models.held_object import dedupe_spheres

                lifted, n_dup = dedupe_spheres(lifted)
                rec["cap"]["n_removed_after_lift"] = int(n_dup)
        else:
            rec["lift"] = {"applied": False, "reason": support_record.get("reason")}

        def local(spheres):
            return [(T_parent[:3, :3] @ np.asarray(c, np.float64) + T_parent[:3, 3], float(r))
                    for c, r in spheres]

        self._held_query = {"parent_link": str(frame_link), "body": local(body),
                            "lifted": local(lifted), "plane": plane, "band": band,
                            # the lift direction (the attach plane's normal) in the parent frame
                            "lift_dir": (None if plane is None else
                                         T_parent[:3, :3] @ np.asarray(plane[0], np.float64))}
        # --- SL-GTTO17 (B) — begin: the TO's held query rows = a shell of small spheres on the observed points
        #     (`held_object.point_model_spheres`); the body spheres above stay for the self-filter / spec / records.
        spacing = getattr(self, "held_point_model_m", None)
        if spacing is not None:
            from AG3S.ag3s.robot_models.held_object import point_model_spheres

            pbody, prec = point_model_spheres(pts, float(spacing), support=plane)
            plifted = pbody
            if pbody and band is not None and plane is not None:
                plifted, plift = lift_off_support(pbody, plane[0], plane[1], clearance=band,
                                                  relative_poses=[T_rel], snapshot_clearance=0.0)
                prec["lift_max_mm"] = round(max([float(p.get("lift_mm", 0.0) or 0.0)
                                                 for p in plift.get("spheres", [])] or [0.0]), 3)
            if pbody:
                self._held_query["points"] = local(pbody)
                self._held_query["points_lifted"] = local(plifted)
            rec["point_model"] = prec
        # --- SL-GTTO17 (B) — end
        rec["band_mm"] = None if band is None else round(band * 1000.0, 3)
        rec["hysteresis_mm"] = round(float(self.held_lift_hysteresis_m) * 1000.0, 3)
        rec["body_parent_frame"] = [
            {"centre_m": [round(float(v), 6) for v in c], "radius_mm": round(r * 1000.0, 3)}
            for c, r in self._held_query["body"]]
        rec["lifted_parent_frame"] = [
            {"centre_m": [round(float(v), 6) for v in c], "radius_mm": round(r * 1000.0, 3)}
            for c, r in self._held_query["lifted"]]
        return rec

    def _frame_held_attached(self, robot_state, surfaces, execution_path=None):
        """T43 R2 — the attached geometry this frame's constraint set carries.

        Off (`held_body_cover` False, or nothing / a prebuilt attachment held): `self._attached`
        itself. On: `_attached` with its primitives replaced by the body spheres — J1-lifted if
        the body is **near the support** at `robot_state` or anywhere on `execution_path` (the
        policy's reference rows this chunk executes, T21; `held_object.near_support`: some body
        sphere's bottom within band + `held_lift_hysteresis_m` of the highest horizontal plane
        under the body; the planes are this frame's support surfaces plus the attach plane, the
        band J1's), else unlifted. The path matters for place: the chunk that lowers the fruit to
        the crate floor (8 mm above the table plane; the floor is no support surface of its own)
        starts 50–100 mm above it. Lifted spheres are raised further (per sphere, along J1's
        palm-fixed direction) by what this frame's poses need to clear plane + band — J1 measured
        the attach pose only. The decision is recorded on `held_record["body_cover"]["frame"]`.
        """
        held = self._attached
        query = self._held_query
        self._held_point_frame = None   # SL-GTTO17 (B): set below only with the point model
        if held is None or query is None:
            return held
        from AG3S.ag3s.constraints.attached import _link_pose_numeric
        from AG3S.ag3s.robot_models.held_object import (
            HELD_ROLE,
            near_support,
            support_plane_under,
        )
        from AG3S.ag3s.types import Primitive, PrimitiveType

        body = query["body"]
        near, gap, plane_rec, gap_now, near_row = False, None, None, None, None
        poses: list = []                       # (T_parent, plane normal, offset) per state
        if robot_state is not None and self.constraint_robot_model is not None \
                and query["band"] is not None:
            states = [np.asarray(robot_state, np.float64).reshape(-1)]
            if execution_path is not None:
                path = np.asarray(execution_path, np.float64)
                if path.ndim == 2 and path.shape[1] == states[0].shape[0]:
                    states.extend(path)
            radii = np.asarray([r for _, r in body], np.float64)
            planes = list(surfaces or ())
            if query["plane"] is not None:
                planes.append(types.SimpleNamespace(normal=query["plane"][0],
                                                    offset=query["plane"][1], id=-2))
            for i, q in enumerate(states):
                T = _link_pose_numeric(self.constraint_robot_model, q, query["parent_link"])
                centres = np.asarray([T[:3, :3] @ c + T[:3, 3] for c, _ in body], np.float64)
                found = support_plane_under(planes, centres[0])
                if found is None:
                    continue
                poses.append((T, np.asarray(found[0], np.float64), float(found[1])))
                n_i, g_i = near_support(centres, radii, found[0], found[1], band=query["band"],
                                        hysteresis=float(self.held_lift_hysteresis_m))
                if i == 0:
                    gap_now = g_i
                if gap is None or g_i < gap:
                    gap = g_i
                    plane_rec = {"surface_id": int(getattr(found[2], "id", -1)),
                                 "offset_m": round(float(found[1]), 6)}
                if n_i and not near:
                    near, near_row = True, i
        # AG3S-CORE-EVAL-HSR6 ② — the lift is an allowance (the held body may sit on the support); withdrawn = unlifted.
        withdrawn = bool(near and self._held_allowance is False)
        if withdrawn:
            near = False
        chosen = query["lifted"] if near else body
        extra_mm = None
        if near and query.get("lift_dir") is not None:
            # J1 was measured at the attach pose. While the body stays near the support the hand may
            # press lower (T42 ep983 pear: 3.7 mm, ten chunks later) — the lifted spheres must clear
            # plane + band at this frame's poses too (robot_state and the reference path), so each
            # is raised further along the same palm-fixed direction by what the lowest pose needs.
            u = np.asarray(query["lift_dir"], np.float64)
            band = float(query["band"])
            raised = []
            extra_mm = []
            for c, r in chosen:
                need = 0.0
                for T, n, off in poses:
                    gap_i = float(n @ (T[:3, :3] @ c + T[:3, 3])) - off - r
                    gain = float(n @ (T[:3, :3] @ u))
                    if gain > 0.1:
                        need = max(need, (band - gap_i) / gain)
                raised.append((np.asarray(c, np.float64) + max(0.0, need) * u, r))
                extra_mm.append(round(max(0.0, need) * 1000.0, 3))
            chosen = raised
        prims = [Primitive(type=PrimitiveType.SPHERE, center=np.asarray(c, np.float64).copy(),
                           dimensions=np.full(3, float(r)), semantic_role=HELD_ROLE)
                 for c, r in chosen]
        self._frame_attached = dataclasses.replace(held, primitives=prims)
        # --- SL-GTTO17 (B) — begin: the point-model spheres, chosen (lifted / not) and raised exactly as the body above
        if query.get("points") is not None:
            pchosen = query["points_lifted"] if near else query["points"]
            if near and query.get("lift_dir") is not None:
                u = np.asarray(query["lift_dir"], np.float64)
                band = float(query["band"])
                pc = np.asarray([c for c, _ in pchosen], np.float64)
                pr = np.asarray([r for _, r in pchosen], np.float64)
                need = np.zeros(len(pc))
                for T, n, off in poses:
                    gain = float(n @ (T[:3, :3] @ u))
                    if gain > 0.1:
                        gap_i = (pc @ T[:3, :3].T + T[:3, 3]) @ n - off - pr
                        need = np.maximum(need, (band - gap_i) / gain)
                pc = pc + np.maximum(need, 0.0)[:, None] * u[None, :]
                pchosen = [(pc[i], float(pr[i])) for i in range(len(pc))]
            self._held_point_frame = (str(query["parent_link"]),
                                      [(np.asarray(c, np.float64), float(r)) for c, r in pchosen])
        # --- SL-GTTO17 (B) — end
        if isinstance(self._held_record, dict) and isinstance(
                self._held_record.get("body_cover"), dict):
            # New dicts, never mutated: a record handed out for an earlier frame keeps its values.
            self._held_record = {
                **self._held_record,
                "body_cover": {**self._held_record["body_cover"], "frame": {
                    "frame": int(self.frame_index), "near_support": bool(near),
                    # 0 = robot_state, i ≥ 1 = execution_path[i − 1]; None = not near
                    "near_row": near_row,
                    # per sphere, the lift added to J1's for this frame's poses (mm); None = unlifted
                    "extra_lift_mm": extra_mm,
                    "min_bottom_gap_mm": None if gap is None else round(gap * 1000.0, 3),
                    "bottom_gap_now_mm": None if gap_now is None else round(gap_now * 1000.0, 3),
                    "plane": plane_rec,
                    # AG3S-CORE-EVAL-HSR6 ② — only when the caller set an allowance (off: the keys above only).
                    **({} if self._held_allowance is None else {
                        "held_allowance": bool(self._held_allowance), "hsr6_lift_withdrawn": withdrawn})}},
                # The TO's query spheres this frame (what the pre-T43 key always meant).
                "spheres_parent_frame": [
                    {"centre_m": [round(float(v), 6) for v in c],
                     "radius_mm": round(r * 1000.0, 3)} for c, r in chosen],
            }
        return self._frame_attached

    def _held_primitives(self, points) -> tuple[list, dict]:
        """Observed points (base) → `[primary, *covers]` sphere `Primitive`s (base) + record (H2)."""
        from AG3S.ag3s.robot_models.held_object import covering_spheres
        from AG3S.ag3s.types import Primitive, PrimitiveType

        pts, fit, max_r = self._held_fit_input(points)
        slots = int(getattr(self._builder, "max_attached", 0) or 0) or 4
        spheres, rec = covering_spheres(pts, fit, pad=self._guard_pad(), max_spheres=slots)
        from AG3S.ag3s.robot_models.held_object import HELD_ROLE

        prims = [Primitive(type=PrimitiveType.SPHERE, center=c, dimensions=np.full(3, float(r)),
                           semantic_role=HELD_ROLE) for c, r in spheres]
        rec["max_radius_mm"] = None if max_r is None else round(max_r * 1000.0, 3)
        return prims, rec

    @property
    def _held_cover_cap(self) -> Optional[float]:
        """T43 Z6 — `clustering.held_cover_cap` (m) or None (off)."""
        cap = getattr(getattr(self.config, "clustering", None), "held_cover_cap", None)
        return None if cap is None else float(cap)

    def _cap_query_primitives(self, points, primitives) -> tuple[list, dict]:
        """T43 Z6 on the H2 query spheres (body cover off): cap + dedupe. `(primitives, record)`."""
        from AG3S.ag3s.robot_models.held_object import (
            HELD_ROLE,
            cap_held_spheres,
            held_cap_reference,
        )
        from AG3S.ag3s.types import Primitive, PrimitiveType

        pts, fit, _ = self._held_fit_input(points)
        ref = held_cap_reference(pts, fit)
        if "skip" in ref:
            return list(primitives), {"applied": False, **ref}
        spheres = [(np.asarray(p.center, np.float64), float(p.dimensions[0])) for p in primitives]
        capped, rec = cap_held_spheres(spheres, ref["centre"], ref["half_width"],
                                       float(self._held_cover_cap))
        prims = [Primitive(type=PrimitiveType.SPHERE, center=c, dimensions=np.full(3, float(r)),
                           semantic_role=HELD_ROLE) for c, r in capped]
        return prims, {"applied": True, "basis": ref["basis"], **rec}

    @staticmethod
    def _dedupe_primitives(primitives) -> tuple[list, int]:
        """T43 Z6 — drop duplicate / contained sphere primitives (after the J1 lift)."""
        from AG3S.ag3s.robot_models.held_object import dedupe_spheres

        spheres = [(np.asarray(p.center, np.float64), float(p.dimensions[0])) for p in primitives]
        kept, n = dedupe_spheres(spheres)
        if not n:
            return list(primitives), 0
        out, i = [], 0
        for p in primitives:
            if i < len(kept) and np.array_equal(np.asarray(p.center, np.float64), kept[i][0]) \
                    and float(p.dimensions[0]) == kept[i][1]:
                out.append(p)
                i += 1
        return out, int(n)

    @property
    def held_record(self) -> Optional[dict[str, Any]]:
        """How the held object's spheres were made at the last `attach()` (T32 H2), or None."""
        return None if self._attached is None or self._held_record is None \
            else dict(self._held_record)

    @property
    def held_capture_spheres(self) -> Optional[np.ndarray]:
        """`(K, 4)` `[cx, cy, cz, r]` (base frame) — where the held object was when the grasp
        closed: the volume freed in the TSDF on the first held frames (`_arm_first_free`: the fit
        spheres at the capture pose, the pre-grasp place + one guard pad). Read-only; `None` when
        nothing is held or the attach did not arm it (prebuilt geometry). T43 HM: the TO reads it
        to tell the held object's own remnant from an obstacle (`linearize._held_rows_class`)."""
        if self._attached is None or not self._held_first_free:
            return None
        return np.asarray([[*np.asarray(c, np.float64).reshape(3), float(r)]
                           for c, r in self._held_first_free], np.float64).reshape(-1, 4)

    @staticmethod
    def _primitive_surface_points(geometry) -> Optional[np.ndarray]:
        """Six extreme points per bounding sphere of a points-less attachment (object frame →
        parent frame through `T_parent_object`), so its extent can be tested like a cluster's."""
        from AG3S.ag3s.stages.geometry import to_spheres

        out = []
        for primitive in geometry.primitives:
            for local, radius in to_spheres(primitive):
                c = np.asarray(local, np.float64).reshape(3)
                out.extend(c + float(radius) * d for d in np.vstack([np.eye(3), -np.eye(3)]))
        if not out:
            return None
        return np.asarray(out, np.float64)

    def _attached_in_base(self, geometry, robot_state, local_points) -> np.ndarray:
        """A prebuilt attachment's points in the base frame at `robot_state` (for the overlap)."""
        from AG3S.ag3s.constraints.attached import _link_pose_numeric

        try:
            T_base_parent = _link_pose_numeric(self.constraint_robot_model, robot_state,
                                               geometry.parent_link)
        except Exception:  # noqa: BLE001 — no pose: fall back to the parent frame (extent still holds)
            T_base_parent = np.eye(4)
        T = T_base_parent @ np.asarray(geometry.T_parent_object, np.float64)
        return local_points @ T[:3, :3].T + T[:3, 3]

    def detach(self) -> Optional[AttachedCollisionGeometry]:
        """Record an externally confirmed release. Returns what was let go, or None.

        The only way an attached object leaves. Grounding failure, occlusion and camera dropout all
        deliberately have no path here: the robot does not put an object down because it stopped
        being able to see it.
        """
        released, self._attached = self._attached, None
        self._held_record = None
        self._held_first_free = []
        self._held_first_free_frames = 0
        self._held_capture_points = None
        self._held_filter_local = None
        self._held_check_ref = None
        self._held_query = None
        self._frame_attached = None
        return released

    # ------------------------------------------------------------------------------------
    def process(self, **kwargs: Any) -> CollisionConstraintSet:
        """Run one frame. Returns the `CollisionConstraintSet` a TO consumes.

        Exactly one of `depth` or `pointcloud` is required. `attention_map` may be omitted, in which
        case grounding reports `NO_ATTENTION` and every piece of geometry is treated as a
        conservative collision candidate — which is the correct degradation, not an error.
        """
        return self._run(**kwargs)[0]

    def process_multi(
        self,
        observations: Sequence[CameraObservation],
        **kwargs: Any,
    ) -> CollisionConstraintSet:
        """Run one frame from several cameras, fused into a single base-frame scene.

        Each observation carries its own capture timestamp and its own `robot_state`, and is placed
        with the kinematics of that instant. There is no `robot_state` argument here on purpose: a
        single current `q` applied to three cameras is the bug this method exists to prevent.

        `robot_state` for the *constraints* — the configuration the TO plans from — is taken from the
        newest observation, since that is the freshest thing AG3S has been told about the robot.
        """
        return self.process_multi_debug(observations, **kwargs)[0]

    def process_multi_debug(
        self,
        observations: Sequence[CameraObservation],
        **kwargs: Any,
    ) -> tuple[CollisionConstraintSet, dict[str, Any]]:
        """`process_multi`, plus the fusion result and the intermediate clouds."""
        observations = list(observations)
        kwargs.setdefault(
            "robot_state",
            max(observations, key=lambda o: o.timestamp).robot_state if observations else None,
        )
        kwargs.setdefault(
            "timestamp", max((o.timestamp for o in observations), default=None) or None
        )
        return self._run(observations=observations, **kwargs)

    def process_debug(self, **kwargs: Any) -> tuple[CollisionConstraintSet, dict[str, Any]]:
        """`process`, plus the intermediate artifacts.

        Exists for `visualization` and for tests that need to see a stage's input as well as its
        output. Kept separate so the production path never pays to retain clouds it will not use.
        """
        return self._run(**kwargs)

    def _run(
        self,
        *,
        attention_map: Any = None,
        depth: Optional[np.ndarray] = None,
        pointcloud: Optional[np.ndarray] = None,
        camera_intrinsics: Optional[np.ndarray] = None,
        T_base_cam: Optional[np.ndarray] = None,
        robot_state: Optional[np.ndarray] = None,
        phase: Phase | str = Phase.TRANSIT,
        image_hw: Optional[tuple[int, int]] = None,
        uv: Optional[np.ndarray] = None,
        timestamp: Optional[float] = None,
        active_manipulators: Any = None,
        contact_context: Optional[ContactPolicyContext] = None,
        observations: Optional[Sequence[CameraObservation]] = None,
        destination_points: Optional[np.ndarray] = None,
        static_geometry: Optional[Sequence[Any]] = None,
        execution_path: Optional[np.ndarray] = None,
    ) -> tuple[CollisionConstraintSet, dict[str, Any]]:
        """The single implementation behind `process`, `process_debug` and `process_multi`.

        `execution_path` (T21): the robot states — same vector as `robot_state`, one row per step —
        the policy's reference chunk will pass through during the **executed** window (K steps).
        Only the fine-window placement reads it (`_build_esdf`); without it the window is placed
        from `robot_state` alone and `esdf.stats["window"]["hand_source"]` says `q_now`.

        With `observations`, stages 1, 2 and 4 are replaced by the multi-camera front end in
        `multiview`; stages 3, 5, 6 and 8 are byte-for-byte the same code operating on the fused
        cloud. That is the point of `FusedPointCloud.as_pointcloud()` — fusion is a change to where
        the points come from, not to what happens to them.
        """
        cfg = self.config
        phase = Phase.parse(phase)
        # Phase alone does not say which hand is grasping, and AG3S must not guess. With no
        # manipulator named, the context authorizes nobody and every link keeps full clearance.
        context = contact_context or ContactPolicyContext.make(phase, active_manipulators)
        ts = time.time() if timestamp is None else float(timestamp)
        profiler = self.profiler
        substage.pop()   # AG3S-GPU-STAGES M1: nothing left over from an earlier frame that returned early
        notes: list[str] = []
        # T19 target guard: the manipulated object's centroid *before* this frame (T20 — the object
        # being grasped, not whatever attention led with), frozen for the whole frame so the cloud
        # filter (stage 2) and the depth robot mask (stage 8, after grounding) use the same one.
        # Any state, `lost` included: the guard asserts nothing about the object, it only keeps
        # the fingers' margin from erasing it where it was last seen, which is how it can re-appear.
        # T21 (user ruling 2026-09-28): the radius is the configured one when non-zero, otherwise
        # this object's radius + one fine voxel — set per object, no number baked in.
        # T26: only a manipulated object that passed the exclusion gate last frame is guarded.
        self._frame_guard_radius = self._guard_radius_for(self._gated_manipulated)
        self._frame_guard_centre = (
            self._gated_manipulated.centroid.copy()
            if self._frame_guard_radius > 0.0 and self._gated_manipulated is not None else None)
        self._frame_filter_config = self._config_with_guard_radius(self._frame_guard_radius)
        self._mask_guard_px = []
        self._frame_depth_masks = []
        # IFG-CL1: per-frame records (set again by the ESDF stage when its flag is on).
        self._surface_frame = None
        self._surface_codes = None
        self._render_frame = None
        self._surface_hybrid = None   # IFG-CL2
        gate_feature = None
        if self.confidence_gate is not None:   # IFG-S2SERVE: this request's feature, consumed here
            gate_feature, self._gate_feature_pending = self._gate_feature_pending, None
            self._gate_frame = {"gate_score": None, "gate_alert": False, "gate_why": "no_depth_cameras",
                                "applied": False, "frame_index": int(self.frame_index)}
        # T32 H1: while an object is held, its spheres are part of the robot for the self-filter.
        self._prepare_frame_filter()

        fusion = None
        if observations is not None:
            # 1 + 2 + 4, fused. Each camera is reconstructed and self-filtered at its own capture
            # instant, then merged on a base-frame voxel grid with provenance retained.
            with profiler.stage("scene_reconstruction"):
                fusion = fuse_observations(
                    observations,
                    # `cfg` with this frame's effective guard radius (T21) — identical otherwise.
                    self._frame_filter_config,
                    robot_model=self._frame_filter_model,
                    attention_adapter=self.attention_adapter,
                    now=timestamp,
                    self_filter_inflation=self._frame_filter_inflation,
                    self_filter_guard_centre=self._frame_guard_centre,
                    # T38 B2: decide the self-filter once per camera at full resolution; the TSDF
                    # (stage 8) reuses the same pixel masks.
                    with_depth_mask=cfg.collision_backend in ("esdf", "both"),
                )
                self._frame_depth_masks = list(zip(observations, fusion.per_camera))
            cloud = fusion.pointcloud
            recon_stats = self._fused_recon_stats(fusion)
            filter_enabled = cfg.pointcloud.self_filter and self.robot_model is not None
            filter_stats = {
                "n_in": fusion.metrics["n_points_before_fusion"] + fusion.metrics["n_self_filtered"],
                "n_removed": fusion.metrics["n_self_filtered"],
                "n_out": fusion.metrics["n_points_before_fusion"],
                "enabled": filter_enabled,
                **self._guard_stats(
                    filter_enabled,
                    sum(fusion.metrics.get("n_self_filter_guard_protected", {}).values())),
            }
            profiler.record("robot_self_filter", 0.0)  # timed inside the fusion stage
            notes.extend(fusion.notes)
        else:
            # 1. scene reconstruction -----------------------------------------------------
            with profiler.stage("scene_reconstruction"):
                cloud, recon_stats = reconstruct(
                    depth=depth,
                    pointcloud=pointcloud,
                    camera_intrinsics=camera_intrinsics,
                    T_base_cam=T_base_cam,
                    uv=uv,
                    config=cfg.pointcloud,
                    frame_id=cfg.frame_id,
                )
        validity = ConstraintValidity.VALID if fusion is None else fusion.validity
        if recon_stats["capped"]:
            notes.append(reason(
                "pointcloud_capped",
                f"point cloud capped at max_points={cfg.pointcloud.max_points} "
                f"(from {recon_stats['n_voxel']}); voxel grown to "
                f"{recon_stats['final_voxel_size'] * 1000:.1f} mm in "
                f"{recon_stats['n_growth_steps']} step(s)",
            ))
            # Coarser is not incomplete: growing the voxel keeps a representative in every occupied
            # cell, so nothing physical went unobserved. Index selection makes no such promise.
            validity = ConstraintValidity.worst(validity, ConstraintValidity.DEGRADED)
        if not recon_stats["covered"]:
            notes.append(
                "the point cloud could not be reduced to max_points while preserving spatial "
                "coverage; some geometry is unrepresented"
            )
            validity = ConstraintValidity.worst(validity, ConstraintValidity.INCOMPLETE)

        # 2. robot self-filter ------------------------------------------------------------
        raw_cloud = cloud
        if fusion is None:
            with profiler.stage("robot_self_filter"):
                cloud, filter_stats = filter_robot_points(
                    cloud, self._frame_filter_model, robot_state,
                    self._frame_filter_config.pointcloud,
                    inflation=self._frame_filter_inflation,
                    guard_centre=self._frame_guard_centre,
                )

        # 3. support surfaces -------------------------------------------------------------
        with profiler.stage("support_surface"):
            surfaces, support_mask = fit_support_surfaces(cloud, cfg.support_surface, timestamp=ts)
        self._last_support_surfaces = list(surfaces)   # T34 J1: the plane `attach()` lifts off

        # 4. attention lifting ------------------------------------------------------------
        with profiler.stage("attention_lifting"):
            if fusion is not None:
                # Already lifted per camera and aggregated by max over each fused point's
                # observations. Rebuilding it here from a single map would need a single camera.
                attention_cloud = AttentionPointCloud(cloud, fusion.attention, fusion.raw_attention)
            else:
                # `image_hw` 를 주지 않으면 `lift` 는 **걸러지고 남은 클라우드의 uv 최댓값**으로
                # 해상도를 추정한다. 클라우드는 깊이 유효성·`range_max`·로봇 자기 필터를 이미
                # 거친 뒤라 이미지 경계에 못 닿는 일이 흔하고, 그러면 attention 맵이 틀린 크기로
                # 펼쳐진다 (F9). 실측에서 최대 57 픽셀 — attention 셀 한 칸(40 px)이 넘는다 —
                # 어긋났고, run_0004 의 두 프레임에서 **target 물체 자체가 바뀌었다**.
                #
                # 그런데 그 참값은 여기 이미 있다. `depth` 가 바로 attention 맵이 대응하는 그
                # 이미지다. 걸러진 점들에서 되짚는 것보다 언제나 옳다.
                hw = image_hw
                if hw is None and depth is not None:
                    hw = tuple(int(x) for x in np.asarray(depth).shape[:2])
                attention_cloud = self._lift(
                    cloud, attention_map, hw, camera_intrinsics, T_base_cam
                )

        # 5. target grounding -------------------------------------------------------------
        # T26: a per-call destination is an injection (sticky until `reset`), and it must be known
        # *before* grounding — it is part of what makes a cluster inadmissible.
        if destination_points is not None and len(destination_points):
            self._target_confirm.inject_destination(destination_points)
        # T26 §4: no switch while a grasp is in progress or an object is attached.
        self._target_confirm.freeze(self._grasp_active or self._attached is not None)
        self._target_confirm.note_latched(self._grasp_latched)
        # T43 T step 2: closing, nothing attached yet (read only with closing_keep_geometry).
        self._target_confirm.note_pre_attach_grasp(self._grasp_active and self._attached is None)
        # T43 T 3(c): this frame's support planes (read only with `clustering.supported_max_bottom`).
        self._target_confirm.note_support(
            np.asarray([[*np.asarray(sf.normal, np.float64).reshape(3), float(sf.offset)]
                        for sf in surfaces], np.float64).reshape(-1, 4) if surfaces else None)
        # SUBTASK-c: this request's subtask label (consumed here; None when the caller gave none).
        self._target_confirm.note_subtask(self._subtask_p)
        self._subtask_p = None
        # T32b S3: the hands at this frame's state — challengers do not count while the manipulated
        # object is hidden by the hand (`TargetConfirm.note_hand`, consumed by this grounding call).
        hand_now = self._hand_for_grounding(robot_state)
        self._target_confirm.note_hand(hand_now)
        if self._target_confirm.vacancy_release:   # T81: this request's depth for the vacancy rule (off: not called)
            self._target_confirm.note_views(self._vacancy_views(observations, depth, camera_intrinsics, T_base_cam))
        # --- SL-GTTO — begin: GT grounding input (`clustering.grounding_source == "oracle"`; off: the attention
        # cloud and the support mask exactly as before, nothing recorded)
        grounding_cloud, grounding_exclude = attention_cloud, support_mask
        self._grounding_frame = None
        if cfg.clustering.grounding_source == "oracle":
            grounding_cloud, grounding_exclude, self._grounding_frame = self._oracle_grounding_input(
                attention_cloud, support_mask, fusion)
            # --- SL-GTTO10 F8a — begin: the GT destination is injected (off: not called, nothing recorded)
            if cfg.clustering.oracle_destination:
                dest_pts, dest_rec = self._oracle_destination_points(fusion)
                if self._grounding_frame is not None:
                    self._grounding_frame["destination"] = dest_rec
                if dest_pts is not None:
                    self._target_confirm.inject_destination(dest_pts)
            # --- SL-GTTO10 F8a — end
            if getattr(cfg.clustering, "oracle_obstacle_objects", False):   # SL-GTTO19 (off: not called)
                self._obstacle_frame = self._oracle_obstacle_points(fusion)
        # --- SL-GTTO — end
        if getattr(cfg.clustering, "close_seed_grounding", False):   # SL-PE1 (off: not called, nothing recorded)
            grounding_cloud, grounding_exclude = self._close_seed_grounding_input(grounding_cloud, grounding_exclude)
        seed_signal = None   # TAB3 row 1 (off: None, the call below is the earlier one)
        if getattr(cfg.clustering, "seed_source", "attention") == "hand_nearest":
            seed_signal = self._hand_nearest_seed_signal(grounding_cloud, grounding_exclude, hand_now)
        with profiler.stage("target_grounding"):
            grounding = ground_target(
                grounding_cloud,
                cfg.clustering,
                seed_percentile=cfg.attention.seed_percentile,
                seed_threshold=cfg.attention.seed_threshold,
                exclude_mask=grounding_exclude,
                min_radius=cfg.geometry.min_radius,
                timestamp=ts,
                confirm=self._target_confirm,
                **({"seed_signal": seed_signal} if seed_signal is not None else {}),
            )
        if fusion is not None and grounding.target is not None:
            grounding = dataclasses.replace(
                grounding,
                target=self._with_camera_provenance(grounding.target, fusion, grounding_cloud),
            )
        if self._close_seed_frame is not None:   # SL-PE1: what grounding returned on the seed input
            self._close_seed_frame["status"] = getattr(grounding.status, "value", str(grounding.status))
            self._close_seed_frame["n_target_points"] = (
                0 if grounding.target is None else int(len(grounding.target.point_indices)))
            self._close_seed_frame["switched"] = bool(getattr(self._target_confirm, "close_seed_switched", False))
        if self._seed_source_frame is not None:   # TAB3 row 1: what grounding returned on the hand-nearest seeds
            rec = self._seed_source_frame
            rec["status"] = getattr(grounding.status, "value", str(grounding.status))
            tgt = grounding.target
            rec["n_target_points"] = 0 if tgt is None else int(len(tgt.point_indices))
            gap = None if tgt is None or hand_now is None or not len(tgt.point_indices) else hand_now.gap(tgt.points)
            rec["target_hand_gap_mm"] = None if gap is None else round(float(gap) * 1000.0, 1)
        if self._grounding_frame is not None:   # SL-GTTO: what grounding returned on the GT input
            self._grounding_frame["status"] = getattr(grounding.status, "value", str(grounding.status))
            self._grounding_frame["n_target_points"] = (
                0 if grounding.target is None else int(len(grounding.target.point_indices)))
            # --- SL-GTTO2 F1 — begin: what admissibility would have refused (None = not evaluated this call)
            if cfg.clustering.oracle_admissible:
                self._grounding_frame["oracle_admissible"] = True
                self._grounding_frame["admissibility_would_refuse"] = self._target_confirm.last_would_refuse
                self._target_confirm.last_would_refuse = None
                self._grounding_frame["exclusion_gate_would_refuse"] = None
            # --- SL-GTTO2 F1 — end
        # T20: what the consumers below refer to. `geometry` is this frame's observation when
        # `visible`, the last one when `occluded`; `lost` (or nothing confirmed yet) means none.
        self._manipulated = manipulated = self._target_confirm.manipulated
        if manipulated is not None and robot_state is not None:
            # T32 H2: which q this frame's geometry was captured at (for `attach`'s snapshot).
            self._state_by_frame[int(manipulated.frame)] = np.asarray(robot_state, np.float64).copy()
            keep = {int(manipulated.last_seen_frame)} if self.reach_at_capture else set()
            for old_frame in sorted(self._state_by_frame)[:-16]:
                if old_frame not in keep:
                    del self._state_by_frame[old_frame]
            self._note_manipulated_seen(manipulated, robot_state)  # T46g
        # T26 §3: **exclusion geometry only from an admissible manipulated object.** The gate
        # re-checks the evidence (narrowest extent ≤ max opening, not the destination); on failure
        # nothing is excluded, nothing is permitted, and `invariant_violation` is recorded (raised
        # in strict mode). `_target_ball`, the target-free layer, the fine-window object box,
        # `TARGET_LABEL`, `manipulated_link_margin` / `target_field_exclude` and the next frame's
        # guard all read `manipulated_geometry` from here.
        manipulated_geometry, invariant = self._exclusion_gate(manipulated)
        self._gated_manipulated = manipulated if manipulated_geometry is not None else None
        # T43 T 3(b): a destination-overlap refusal, counted (a release only with the option on).
        self._target_confirm.note_exclusion_refused(
            invariant is not None and invariant.get("destination_overlap_now") is not None)
        if invariant is not None:
            notes.append(reason("invariant_violation", invariant["detail"]))
            if grounding.target is not None:
                # The same object must not reach the primitive path's TARGET relaxation either.
                grounding = dataclasses.replace(grounding, target=None,
                                                status=GroundingStatus.NO_ADMISSIBLE)
        destination = self._target_confirm.destination
        destination_points = None if destination is None else destination.points
        if getattr(cfg.clustering, "scene_obstacle_objects", False):   # SL-GTTO20 (off: not called)
            self._obstacle_frame = self._scene_obstacle_points(
                cloud, support_mask, None if manipulated_geometry is None else getattr(manipulated_geometry, "points", None),
                destination_points,
                **({"held_points": self._held_points_now(robot_state)}   # SL-PE3 (off: the call is unchanged)
                   if getattr(cfg.clustering, "scene_obstacle_held_exclude", False) else {}),
                **({"held_motion": {"robot_state": robot_state, "held": self._attached is not None,   # SL-PE8 (off: unchanged)
                                    "preheld_geometry": None if manipulated_geometry is None
                                    else getattr(manipulated_geometry, "points", None)}}
                   if getattr(cfg.clustering, "scene_obstacle_held_motion", False) else {}),
                **({"target_cut": True} if getattr(cfg.clustering, "scene_obstacle_target_cut", False) else {}),   # SL-PE11
                **({"history_refilter": True}   # SL-AUD6 (off: the call is unchanged)
                   if getattr(cfg.clustering, "scene_obstacle_history_refilter", False) else {}))
        if self._target_confirm.destinations.last_event == "registered":
            notes.append(
                f"destination registered from perception: id={destination.id}, "
                f"{len(destination.points)} point(s), extents "
                f"{[round(float(v) * 1000.0) for v in destination.extents_m]} mm (not graspable, "
                f"led {self._target_confirm.frames} frame(s) at score ≥ "
                f"{self._target_confirm.switch_min_score}); it stays in every field")
        decision = self._target_confirm.last
        if (decision is not None and decision.reason == "inadmissible_match"
                and manipulated is not None):
            adm = decision.admissibility
            notes.append(
                f"manipulated object id={manipulated.id}: the cluster at its place is inadmissible "
                f"({'?' if adm is None else adm.reason}; narrowest "
                f"{'?' if adm is None or adm.narrowest_extent_m is None else round(adm.narrowest_extent_m * 1000.0, 1)}"
                " mm) — merged with the fingers or the destination; the last admissible geometry "
                "stands in (occluded)")
        if manipulated is not None and manipulated.state == LOST:
            # The reason code T20 asks for, distinct from `no_seed`: *which* object and for how long.
            notes.append(
                f"lost(id={manipulated.id}, age={manipulated.age_frames}): the manipulated object "
                f"has been unobserved for {manipulated.age_frames} frame(s) "
                f"(> clustering.target_lost_frames={self._target_confirm.lost_frames}); "
                "no challenger is named in its place"
            )
        if self._target_confirm.subtask_released is not None:
            notes.append(
                f"subtask gate: confirmed 'home' after PLACED — manipulated id="
                f"{self._target_confirm.subtask_released} released (no exclusion from it on)")
        if self._target_confirm.subtask_blocked is not None:
            notes.append(
                f"subtask gate: confirmed label {self._target_confirm.subtask_label!r} — "
                f"{self._target_confirm.subtask_blocked} blocked (no new manipulated object while "
                "placing / homing; the current one is kept)")
        if grounding.target is None:
            notes.append(
                f"no target ({grounding.status.value}); all geometry held at full clearance"
                + (f" — none of {len(grounding.clusters)} cluster(s) is admissible (graspable at "
                   f"max opening {self._max_opening.record()['value_mm']} mm and off the "
                   "destination)" if grounding.status is GroundingStatus.NO_ADMISSIBLE
                   and invariant is None else "")
            )
            if manipulated_geometry is not None:
                notes.append(
                    f"manipulated object id={manipulated.id} {manipulated.state} "
                    f"({manipulated.age_frames} frame(s) unobserved): contact permission and "
                    "target exclusion keep its last observed geometry"
                )
        else:
            decision = self._target_confirm.last
            if decision is not None and decision.mode in ("hold", "switch", "occluded"):
                # Said out loud only when the hysteresis did something, because a frame where it
                # overruled the highest-scoring cluster is otherwise indistinguishable from one
                # where it agreed. Not a `reason(...)`: nothing is degraded — the target is named
                # with full geometry either way.
                notes.append(
                    f"target {decision.mode} (rank {decision.rank}, challenger at "
                    f"{decision.streak}/{decision.frames} frames"
                    + (f"; id={decision.manipulated_id} unobserved {decision.age_frames} "
                       "frame(s), last observed geometry stands in"
                       if decision.mode == "occluded" else "")
                    + ")"
                )

        # 6 + 7. collision candidates and primitive fitting -------------------------------
        # Skipped entirely when the field is the only thing the optimizer will read. See
        # `EsdfConfig.emit_candidates` for why that is the default rather than an optimisation.
        primitive_path = (cfg.collision_backend != "esdf") or cfg.esdf.emit_candidates
        if not primitive_path:
            candidates, candidate_stats = [], {}
            notes.append(
                "collision_backend=esdf: the primitive candidate set was not built; the collision "
                "constraint comes from the ESDF and the target is named by grounding "
                "(esdf.emit_candidates turns it back on)"
            )
        if primitive_path:
              with profiler.stage("collision_candidates"):
                candidates, candidate_stats = generate_candidates(
                    cloud,
                    phase=phase,
                    target=grounding.target,
                    support_surfaces=surfaces,
                    support_mask=support_mask,
                    config=cfg.collision_candidate,
                    geometry_config=cfg.geometry,
                    contact_config=cfg.contact,
                    tracker=self.tracker,
                    timestamp=ts,
                )
        if primitive_path:
            profiler.record("primitive_fitting", candidate_stats.get("primitive_fit_ms", 0.0))
        if candidate_stats.get("n_overflow"):
            notes.append(reason(
                "candidate_overflow",
                f"{candidate_stats['n_overflow_points']} point(s) beyond "
                f"max_clusters={cfg.collision_candidate.max_clusters} / "
                f"unknown_min_points={cfg.collision_candidate.unknown_min_points} were folded into "
                f"{candidate_stats['n_overflow']} conservative aggregate(s)",
            ))
            validity = ConstraintValidity.worst(validity, ConstraintValidity.DEGRADED)
        if candidate_stats.get("n_unassigned_points"):
            # The only path that actually loses points, and only under `overflow_groups: 0`.
            notes.append(
                f"{candidate_stats['n_unassigned_points']} point(s) were discarded: "
                "collision_candidate.overflow_groups is 0, so there was no aggregate to hold them"
            )
            validity = ConstraintValidity.worst(validity, ConstraintValidity.INCOMPLETE)

        # 8. constraint generation --------------------------------------------------------
        with profiler.stage("constraint_generation"):
            # 8b. ESDF backend ------------------------------------------------------------
            # Built here, before the constraint set is assembled, because this is the only scope
            # that still has the raw depth. It runs *after* candidate generation on purpose:
            # whether the target is carved out of the field follows the same contact rule the
            # clearance policy uses, and that rule needs the grounded target to already exist.
            esdf_field = None
            if cfg.collision_backend in ("esdf", "both"):
                cameras = self._depth_cameras_from(
                    observations, depth, camera_intrinsics, T_base_cam, robot_state)
                self._frame_depth_masks = []
                # IFG-CL1: the rendered-robot mask joins the sphere mask in the TSDF (off: not called).
                sphere_masks, render_masks = None, {}
                if getattr(cfg.esdf, "robot_mask", "spheres") == "render":
                    with profiler.stage("robot_render_mask"):
                        cameras, sphere_masks, render_masks = self._apply_render_mask(observations, cameras)
                # --- SL-GTTO2 F2 — begin: the held GT target's pixels are masked out of the TSDF (off: not called)
                if cfg.clustering.oracle_held_target:
                    cameras = self._oracle_held_target_mask(cameras)
                # --- SL-GTTO2 F2 — end
                if getattr(cfg.clustering, "oracle_robot_mask", False):   # SL-GTTO15 (off: not called)
                    cameras = self._oracle_robot_mask(cameras)
                # T46e A13: fold this request's GT segmentation into the episode's samples (every frame,
                # target or not — the TSDF accumulates every frame too). Off: not called, nothing stored.
                extent = getattr(cfg.esdf, "target_extent", "estimated")
                if extent == "oracle_visible":
                    self._oracle_frame = self._oracle_update(observations, cameras)
                elif extent == "attention_surface":
                    # --- T97 — begin: the hand-freeze inputs (only when on)
                    if getattr(cfg.esdf, "surface_crease_hand_freeze_mm", None) is not None:
                        self._t97_freeze_inputs = (robot_state, context)
                    # --- T97 — end
                    # IFG-CL1: the same memory, fed with the server's attention-surface code images.
                    with profiler.stage("attention_surface"):
                        self._oracle_frame = self._attention_surface_update(
                            observations, cameras,
                            sphere_masks if sphere_masks is not None else {c.name: c.robot_mask for c in cameras},
                            render_masks,
                            # T78 A2: the ATS target the region is checked against (only with `esdf.surface_*`).
                            **({"ats_points": None if manipulated_geometry is None else manipulated_geometry.points}
                               if self._t78_on() else {}))
                elif extent == "attention_surface_hybrid":
                    # IFG-CL2: the same selection; its graph nodes protect the `ball_owned` split (no oracle memory).
                    with profiler.stage("attention_surface"):
                        self._attention_surface_hybrid_update(
                            observations, cameras,
                            sphere_masks if sphere_masks is not None else {c.name: c.robot_mask for c in cameras},
                            render_masks)
                # IFG-S2SERVE: the confidence alert — before anything reads `manipulated_geometry` for the field
                # (off: not called). The FK-sphere masks (`sphere_masks` when the render mask is on).
                if self.confidence_gate is not None:
                    with profiler.stage("confidence_gate"):
                        manipulated_geometry = self._confidence_gate_step(
                            observations, cameras,
                            sphere_masks if sphere_masks is not None else {c.name: c.robot_mask for c in cameras},
                            gate_feature, manipulated_geometry, notes)
                # T44 I1: the non-target evidence `ball_owned` compares against — computed only
                # when that exclusion is on (the default `ball` never builds it: same calls as before).
                # T44c A5: the target-free coarse tier reads the same evidence (shared coarse voxels
                # keep their obstacle seeds) — with `ball` too.
                # AG3S-TASK-DYNAMIC-MAP ①: the target TSDF's pixel ownership reads the same evidence (any policy).
                nontarget = None
                if (cfg.esdf.backend == "curobo"
                        and manipulated_geometry is not None
                        and (((getattr(cfg.esdf, "target_exclusion", "ball") == "ball_owned"
                               or bool(getattr(cfg.esdf, "target_free_coarse", False)))
                              and self.config.constraint.excludes_target_from_field)
                             or bool(getattr(cfg.esdf, "target_layer", False)))):
                    nontarget = self._nontarget_points(cloud, support_mask, manipulated_geometry)
                # T44e A8: the support plane's inlier points the target-free coarse tier removes its
                # seeds by — only with `target_free_coarse_support == "exclude"` (default `keep`: same call).
                support_cloud = None
                # T44e A8b: `exclude_target` reads the same evidence.
                if (nontarget is not None and bool(getattr(cfg.esdf, "target_free_coarse", False))
                        and getattr(cfg.esdf, "target_free_coarse_support", "keep")
                        in ("exclude", "exclude_target")):
                    support_cloud = np.asarray(cloud.points, np.float64)
                # RBY1-REAL RHT: the trail carve's support evidence (only with that mode: the call as before otherwise).
                rht_obs = ({"observed_points": np.asarray(cloud.points, np.float64)}
                           if (self.hand_voxel_carve or {}).get("mode") == "real_trail" else {})
                with profiler.stage("esdf"):
                    esdf_field, esdf_notes = self._build_esdf(
                        # T20: the manipulated object's geometry (last observed when occluded) —
                        # fine-window centre, target-free layer, `_target_ball`, `TARGET_LABEL`.
                        cameras, manipulated_geometry,
                        # 지원면은 **테이블에 구멍을 내지 않기 위해** 필요하다 (T13). AG3S 가
                        # 이미 뽑아 둔 평면을 쓴다 — 여기서 z 를 추측하지 않는다.
                        support_surfaces=surfaces,
                        support_points=(cloud.points[support_mask]
                                        if cfg.esdf.exclude_support_surfaces
                                        and support_mask is not None else None),
                        destination_points=destination_points,
                        static_geometry=static_geometry,
                        robot_state=robot_state,
                        # T21: the fine window follows the authorized links' swept volume.
                        contact_context=context,
                        execution_path=execution_path,
                        # age 의 기준은 **적분한 관측 중 가장 최신의 촬영 시각**이다.
                        # `q_now` 를 고르는 규칙(`safe_policy._scene_fn`)과 같게 둔다 —
                        # 둘이 어긋나면 "이 자세에서 이 필드" 라는 짝이 깨진다.
                        observed_at=(max(float(o.timestamp) for o in observations)
                                     if observations else ts),
                        frame_id=self.config.frame_id,
                        frame_index=self.frame_index,
                        **({} if nontarget is None else {"nontarget": nontarget}),
                        **({} if support_cloud is None else {"support_cloud": support_cloud}),
                        **rht_obs)
                notes.extend(esdf_notes)
                self._last_esdf_field = esdf_field     # T34 J1: the field band `attach()` measures
                if esdf_field is not None:
                    # G2 (`docs/AG3S_REVIEW_LOG.md` Step 4): an unobserved field used to produce a
                    # *note* and nothing else, so a frame whose collision field was entirely empty
                    # still reported `validity: valid` / `geometry_certified: True` — and in
                    # `collision_backend: esdf` the field is the only obstacle source. This is
                    # verbatim the failure `ConstraintValidity`'s own docstring names: "an empty
                    # VALID set means AG3S looked and there is nothing there, while INCOMPLETE means
                    # AG3S cannot tell you what is there. Rendering the second as the first is how a
                    # robot drives into an unmodelled wall."
                    stats = esdf_field.stats
                    # block-sparse backend 에서 "아무것도 안 봤다" 의 직접 신호는 할당된
                    # 블록이 0 개인 것이다. dense 의 `n_free`/`n_occupied` 는 그쪽에 없다.
                    nothing_observed = int(stats.get("n_active_blocks", -1)) == 0
                    if nothing_observed or (int(stats.get("n_free", 0)) == 0
                                            and int(stats.get("n_occupied", 0)) == 0):
                        # Not one voxel was observed either way: the integration produced no
                        # information at all. A genuinely empty workspace still yields FREE voxels
                        # along the rays that passed through it, so this only fires on failure —
                        # wrong depth units, wrong extrinsics, a bounds box the cameras cannot see.
                        notes.append(
                            "the ESDF integrated no observations at all (every voxel unknown); the "
                            "collision field is empty and cannot be certified — check the depth "
                            "units (pointcloud.depth_scale), the extrinsics and esdf.bounds_*"
                        )
                        validity = ConstraintValidity.worst(
                            validity, ConstraintValidity.INCOMPLETE)
                    elif esdf_field.unknown_fraction is None:
                        # **"모른다" 를 0 으로 읽지 않는다.** block-sparse TSDF 는 "보고 지나간
                        # 자유 공간" 과 "한 번도 안 본 곳" 을 구분하지 못하므로 legacy 의
                        # per-voxel UNKNOWN 비율에 대응하는 값이 없다 (F16 — 블록-스파스가
                        # 만드는 새 안전 질문). 지금은 보수적으로 `DEGRADED` 로 두고 그 이유를
                        # 노트에 싣는다. **이 정책은 미정이다** — 매 프레임 인증이 내려가면
                        # 안전 게이트가 통째로 막히므로, 대안(절두체 기반 관측 부피 측정 /
                        # 질의점 단위 판정)을 재고 정한다.
                        # **노트만 남기고 인증은 내리지 않는다** (2026-09-22 판정). 전역
                        # 비율은 block-sparse 에 대응하는 값이 없고, 있어도 이 씬에서는 격자의
                        # 대부분이 팔이 닿지 못하는 허공이라 판정 기준이 되기에 부적절하다.
                        # 인증은 아래 `_esdf_coverage` 가 **로봇 구와 쥔 물체가 지나가는 곳**의
                        # 관측 여부로 한다.
                        fo = stats.get("frustum_observation") or {}
                        seen = fo.get("observed_fraction")
                        notes.append(
                            "this backend has no dense per-voxel UNKNOWN count (a block-sparse "
                            "TSDF leaves 'seen through, free' and 'never looked at' both "
                            f"unallocated); {int(stats.get('n_active_blocks', -1))} block(s) "
                            "allocated"
                            + ("" if seen is None else
                               f", frustum estimate {seen:.1%} of the workspace box observed")
                            + ". Certification comes from the swept-volume observation check "
                              "instead of a global fraction"
                        )
                    elif esdf_field.unknown_fraction >= cfg.esdf.unknown_report_threshold:
                        notes.append(reason(
                            "esdf_unknown_fraction",
                            f"{esdf_field.unknown_fraction:.1%} of the ESDF volume was never "
                            f"observed (threshold "
                            f"{cfg.esdf.unknown_report_threshold:.1%}) and is treated as "
                            f"{cfg.esdf.unknown_policy} by esdf.unknown_policy",
                        ))
                        # "represented, but ... partially observed" — the enum's own words for
                        # DEGRADED. Still usable; no longer certified.
                        validity = ConstraintValidity.worst(
                            validity, ConstraintValidity.DEGRADED)
                    # G3/G4 — the two *partial* failures G2 cannot see, because a field that is
                    # wrong is not the same as a field that is empty.
                    cover_notes, cover_validity = self._esdf_coverage(esdf_field, robot_state)
                    notes.extend(cover_notes)
                    validity = ConstraintValidity.worst(validity, cover_validity)

            constraint_set = self._constraints(
                esdf=esdf_field,
                destination_points=destination_points,
                execution_path=execution_path,
                # Planes still live in the spec, so it is built whenever a support surface survived.
                # In pure-field mode there is neither a candidate nor a plane to pack.
                build_spec=primitive_path or bool(surfaces),
                candidates=candidates,
                surfaces=surfaces,
                grounding=grounding,
                manipulated_geometry=manipulated_geometry,
                robot_state=robot_state,
                phase=phase,
                timestamp=ts,
                notes=notes,
                context=context,
                validity=validity,
                metrics={
                    **(fusion.metrics if fusion is not None else {}),
                    "n_points_raw": recon_stats["n_raw"],
                    "n_points_voxel": recon_stats["n_voxel"],
                    "n_points_final": recon_stats["n_final"],
                    "final_voxel_size_m": recon_stats["final_voxel_size"],
                    **({} if esdf_field is None else
                       {"esdf": {k: v for k, v in esdf_field.stats.items()
                                 if k != "per_camera"}}),
                    "n_points_self_filtered": filter_stats["n_removed"],
                    "self_filter_enabled": filter_stats["enabled"],
                    "self_filter": self._self_filter_frame_stats(filter_stats),
                    "n_support_points": int(support_mask.sum()),
                    "target_grounding_status": grounding.status.value,
                    # T20 §3: `{id, state, age_frames, centroid, radius, n_points,
                    # last_seen_frame, switched_from, frame}` or None. The only way to tell,
                    # after the fact, whether contact permission was alive on an occluded frame.
                    "manipulated": (None if manipulated is None else manipulated.record())
                    if self._target_confirm.vacancy_record is None else   # T81 (off: the line above)
                    (manipulated.record() if manipulated is not None else
                     {"id": None, "state": "none", "vacancy": dict(self._target_confirm.vacancy_record)}),
                    # T26: this frame's admissibility (per cluster, score order), the destination
                    # and the exclusion-gate verdict. `exclusion` is added after the set is built.
                    "admissibility": self._admissibility_frame_record(),
                    "destination": (None if destination is None else {
                        **destination.record(),
                        "event": self._target_confirm.destinations.last_event}),
                    "gripper_max_opening": {"value_mm": self._max_opening.record()["value_mm"],
                                            "source": self._max_opening.source},
                    # T29: the finger joints both models used this frame (self-filter and
                    # constraint FK) and their provenance (`set_finger_joints`).
                    "finger_joints": self._finger_frame_record(),
                    # SUBTASK-c: the subtask label this frame and what the gate did with it.
                    "subtask": self._subtask_frame_record(),
                    # T32 H2: the held object's spheres (fit, pad, frame link) or None.
                    "held_object": self.held_record,
                    "invariant_violation": invariant,
                    "target_confidence": (
                        0.0 if grounding.target is None else float(grounding.target.confidence)
                    ),
                    "n_object": candidate_stats.get("n_object", 0),
                    "n_unknown": candidate_stats.get("n_unknown", 0),
                    "n_overflow": candidate_stats.get("n_overflow", 0),
                    "n_overflow_points": candidate_stats.get("n_overflow_points", 0),
                    "n_unassigned_points": candidate_stats.get("n_unassigned_points", 0),
                    "overflow_containment_rate": candidate_stats.get(
                        "overflow_containment_rate", 1.0
                    ),
                    "overflow_excess_volume_ratio": candidate_stats.get(
                        "overflow_excess_volume_ratio", 0.0
                    ),
                    **self._clearance_metrics(context, grounding.target is not None),
                },
            )

        # T26 §4: which mechanism keeps the manipulated object out of the gripper's field this frame.
        constraint_set.metrics["exclusion"] = self._exclusion_record(
            constraint_set, manipulated_geometry, context, robot_state)
        if self.confidence_gate is not None:   # IFG-S2SERVE (off: no key)
            constraint_set.metrics["confidence_gate"] = dict(self._gate_frame or {})
        if self._grounding_frame is not None:   # SL-GTTO (`grounding_source == "oracle"` only; off: no key)
            constraint_set.metrics["grounding_source"] = dict(self._grounding_frame)
        if self._close_seed_frame is not None:   # SL-PE1 (off: no key)
            constraint_set.metrics["close_seed"] = dict(self._close_seed_frame)
        if getattr(self, "_seed_source_frame", None) is not None:   # TAB3 row 1 (off: no key)
            constraint_set.metrics["seed_source"] = dict(self._seed_source_frame)
        of = getattr(self, "_obstacle_frame", None)
        if of is not None:   # SL-GTTO19 (off: None, nothing attached)
            object.__setattr__(constraint_set, "obstacle_object_points", of[0])
            constraint_set.metrics["obstacle_objects"] = of[1]
        profiler.end_frame()
        self.frame_index += 1
        profile = profiler.last_frame_ms()
        if substage.ENABLED:   # AG3S-GPU-STAGES M1 (`--profile-substages`; off: no key)
            profile.update({f"sub.{k}": v for k, v in substage.pop().items()})
        object.__setattr__(constraint_set, "profile", profile)
        object.__setattr__(
            constraint_set,
            "notes",
            constraint_set.notes + self._stat_notes(recon_stats, filter_stats, candidate_stats),
        )
        debug = {
            "raw_cloud": raw_cloud,
            "filtered_cloud": cloud,
            "attention_cloud": attention_cloud,
            "seed_indices": grounding.seed_indices,
            "support_mask": support_mask,
            "grounding": grounding,
            "reconstruction_stats": recon_stats,
            "self_filter_stats": filter_stats,
            "candidate_stats": candidate_stats,
            "fusion": fusion,
        }
        if getattr(cfg.esdf, "target_extent", "estimated") in ("attention_surface", "attention_surface_hybrid"):
            # IFG-CL1 (· CL2): this frame's code images (None = abstained) — `--record-constraints` stores them.
            debug["attention_surface_codes"] = self._surface_codes
        return constraint_set, debug

    def _hand_sized(self, adm) -> bool:
        """SL-SOTA18 -- the gate's twin of `admissibility.graspable(..., hand_sized_m)`: False unless
        `clustering.graspable_hand_sized` is set and the object's largest extent is at or under it."""
        hand = getattr(self.config.clustering, "graspable_hand_sized", None)
        return bool(hand is not None and len(adm.extents_m) and max(adm.extents_m) <= float(hand) + 1e-12)

    # --- T26: the exclusion gate and its record ---------------------------------------------
    def _exclusion_gate(self, manipulated: Optional[ManipulatedIdentity]):
        """`(geometry | None, invariant_violation record | None)` — exclusion only from an
        admissible manipulated object (T26 §3).

        Not a limit: an inadmissible object should never have become the manipulated object
        (`TargetConfirm` admits only graspable, off-destination clusters). Arriving here without
        the evidence is a bug, so it is refused **and** recorded (raised in strict mode). Checked:
        the identity carries `admissibility`; it was `admissible`; its narrowest extent is at or
        under *this* AG3S's max opening; and its geometry does not overlap the destination as it
        stands **now** (the destination may have been registered after the object was adopted).
        """
        if manipulated is None or not manipulated.usable:
            return None, None
        adm = manipulated.admissibility
        cfg = self.config.clustering
        opening = self._max_opening.value_m if self._max_opening.known else None
        problem = None
        overlap_now = None
        if adm is None:
            problem = "no admissibility evidence on the manipulated object"
        elif not adm.admissible:
            problem = f"the manipulated object's last observation was inadmissible ({adm.reason})"
        elif opening is None or adm.narrowest_extent_m is None:
            problem = "the gripper's max opening or the object's extent is unknown"
        elif adm.narrowest_extent_m > opening + 1e-12 and not self._hand_sized(adm):
            problem = (f"narrowest extent {adm.narrowest_extent_m * 1000.0:.1f} mm exceeds the max "
                       f"opening {opening * 1000.0:.1f} mm")
        else:
            overlap_now = destination_overlap(manipulated.points, self.destination,
                                              self._overlap_distance())
            if (self.destination is not None
                    and overlap_now >= float(cfg.destination_overlap_fraction)):
                problem = (f"it overlaps the destination id={self.destination.id} "
                           f"({overlap_now:.2f} of its points)")
        if problem is None:
            return manipulated.geometry, None
        # --- SL-GTTO2 F1 — begin: the GT target is not refused here either; the refusal is recorded only
        if cfg.oracle_admissible:
            if self._grounding_frame is not None:
                self._grounding_frame["exclusion_gate_would_refuse"] = {
                    "detail": problem, "manipulated_id": int(manipulated.id),
                    "destination_overlap_now": overlap_now}
            return manipulated.geometry, None
        # --- SL-GTTO2 F1 — end
        record = {
            "detail": (f"exclusion geometry refused for manipulated id={manipulated.id}: {problem}; "
                       "no ball, no target-free layer, no guard, no contact permission this frame"),
            "manipulated_id": int(manipulated.id),
            "admissibility": None if adm is None else adm.record(),
            "max_opening_mm": None if opening is None else round(opening * 1000.0, 2),
            "destination_overlap_now": overlap_now,
            "destination_id": None if self.destination is None else int(self.destination.id),
        }
        if self.strict_invariants:
            raise ExclusionInvariantViolation(record["detail"], record)
        logging.getLogger(__name__).error("invariant_violation: %s", record["detail"])
        return None, record

    def _subtask_frame_record(self) -> dict[str, Any]:
        """`metrics["subtask"]` — `{p, argmax, label, gate, blocked, would_block, streak, frames}`.

        `label` is the confirmed (debounced) label; `blocked` what the gate blocked this frame
        (`first` | `switch` | None, always None with the gate off); `would_block` the same question
        answered with the gate on — the shadow record for a gate-off run.
        """
        tc = self._target_confirm
        rec = tc.subtask.record()
        return {"p": rec["p"], "argmax": rec["argmax"], "label": rec["label"],
                "gate": bool(tc.subtask_gate), "blocked": tc.subtask_blocked,
                "would_block": tc.subtask_would_block, "streak": rec["streak"],
                "frames": rec["frames"],
                # B3: released the placed manipulated object this frame (and which id).
                "released": tc.subtask_released is not None,
                "released_id": tc.subtask_released, "placed_seen": bool(tc.placed_seen),
                # T46c A12 (W1): the certification predicate (`types.subtask_no_target`) reads it
                # here, next to gate / label / placed_seen. Only when on — off, the record is the
                # one before (no key).
                **({"placed_no_seed_certify": True}
                   if self.config.clustering.placed_no_seed_certify else {})}

    def _admissibility_frame_record(self) -> Optional[dict]:
        """This frame's clusters' admissibility, score order — the evidence behind `first`/`switch`."""
        adm = self._target_confirm.last_admissibility
        decision = self._target_confirm.last
        if adm is None:
            return None
        return {
            "max_opening_mm": self._max_opening.record()["value_mm"],
            "n_clusters": len(adm),
            "n_admissible": sum(1 for a in adm if a.admissible),
            "clusters": [a.record() for a in adm],
            "decision": None if decision is None else {
                "mode": decision.mode, "rank": decision.rank, "reason": decision.reason,
                "frozen": decision.frozen,
                # T43 T 3(a) / 3(b) — keys only when the option is on (off: the record is unchanged).
                **({"latched": bool(self._grasp_latched), "latched_hold": decision.latched_hold}
                   if self._target_confirm.latched_identity_hold else {}),
                **({"refused_streak": self._target_confirm.refused_streak,
                    "refused_released": self._target_confirm.refused_released}
                   if self._target_confirm.refused_release_frames is not None else {}),
                # SL8b — keys only when a window vote / attention release is configured.
                **({"identity": self._target_confirm.identity_record}
                   if self._target_confirm.identity_rules_on else {})},
            **({"support": self._target_confirm.last_support}
               if self._target_confirm.supported_max_bottom is not None else {}),
            "destination_streak": self._target_confirm.destinations.streak,
        }

    def _exclusion_record(self, constraint_set, manipulated_geometry, context, robot_state):
        """`metrics["exclusion"]` — `{active, source, mechanism, ...}` (T26 §4).

        `source`: `attached` once an object is attached (it is carved out of the field and rides the
        hand as robot geometry), `manipulated` before that (target-free layer and/or contact margin
        on the authorized links), `none` when neither holds. `active` says the mechanism actually
        applies to at least one authorized link this frame. The grasp is continuous iff no frame
        between the closing command and the release reads `none`.
        """
        authorized = sorted(self._authorized_links(context))
        cs_manip = getattr(constraint_set, "manipulated", None)
        mechanism: list[str] = []
        if self._attached is not None:
            source = "attached"
            if cs_manip is not None and getattr(cs_manip, "source", None) == "attached":
                mechanism.append("attached_query")
            esdf = getattr(constraint_set, "esdf", None)
            if (robot_state is not None and self.constraint_robot_model is not None
                    and esdf is not None):
                # T32 H3: `held_free` = the held volume is set free in the TSDF (cuRobo);
                # `attached_carve` = its seeds are excluded (legacy / points-only attachments).
                freed = ((getattr(esdf, "stats", None) or {}).get("held_free") or {})
                mechanism.append("held_free" if freed.get("n_points") else "attached_carve")
            if int(getattr(self._frame_filter_model, "n_held", 0) or 0):
                # T32 H1: its pixels are removed by the self-filter like the robot's.
                mechanism.append("self_filter")
            active = bool(mechanism)
        elif manipulated_geometry is not None:
            source = "manipulated"
            if getattr(constraint_set, "target_field_exclude", None) is not None:
                mechanism.append("target_free_layer")
            if getattr(constraint_set, "manipulated_link_margin", None) is not None:
                mechanism.append("contact_margin")
            active = bool(mechanism) and bool(authorized)
        else:
            source, active = "none", False
        manip = self._manipulated
        return {
            "active": bool(active),
            "source": source,
            "mechanism": mechanism,
            "authorized_links": authorized,
            "manipulated_id": None if manip is None else int(manip.id),
            "manipulated_state": None if manip is None else str(manip.state),
            "attached_label": None if self._attached is None else self._attached.label,
            "grasp_active": bool(self._grasp_active),
        }

    # --- helpers, kept thin on purpose ---------------------------------------------------
    def _lift(self, cloud, attention_map, image_hw, camera_intrinsics, T_base_cam):
        if attention_map is None or cloud.is_empty:
            # A frame with no attention still has geometry, and that geometry still has to be
            # avoided. Zero attention makes grounding report NO_ATTENTION and stage 6 fall back to
            # treating everything conservatively.
            return AttentionPointCloud(cloud, np.zeros(len(cloud), np.float32))
        adapter = self.attention_adapter or make_adapter(attention_map, self.config.attention)
        return lift(
            cloud,
            attention_map,
            self.config.attention,
            adapter=adapter,
            image_hw=image_hw,
            camera_intrinsics=camera_intrinsics,
            T_base_cam=T_base_cam,
        )

    def _constraints(
        self, *, candidates, surfaces, grounding, robot_state, phase, timestamp, notes, context,
        validity=ConstraintValidity.VALID, metrics=None, esdf=None, build_spec=True,
        destination_points=None, manipulated_geometry=None, execution_path=None,
    ):
        # T43 R2: the held query spheres of this frame. Off: `self._attached` itself (same object).
        attached = self._frame_held_attached(robot_state, surfaces, execution_path)
        hp = getattr(self, "_held_point_frame", None)
        if hp is not None and attached is not None:
            # SL-GTTO17 (B): the TO reads its held query spheres here (`linearize.scene_from_constraints`)
            metrics = {**dict(metrics or {}), "held_point_model": {
                "parent_link": hp[0], "spheres": [[*(round(float(v), 6) for v in c), round(r, 6)] for c, r in hp[1]]}}
        # 목적지 마진은 `ClearancePolicy` 에서 나온다 — 마진이 나오는 곳은 하나여야 하고,
        # 소비 쪽(trajopt)은 그 값을 다시 계산하지 않고 읽기만 한다.
        has_destination = destination_points is not None and len(destination_points) > 0
        destination_label = DESTINATION_LABEL if has_destination else None
        destination_margin = None
        if has_destination:
            policy = getattr(self._builder, "clearance_policy", None)
            if policy is None:
                policy = ClearancePolicy.from_config(
                    self.config.contact, self.config.geometry, self.config.support_surface)
            destination_margin = float(policy.full_margin(SourceType.DESTINATION))
        if self._builder is None:
            return CollisionConstraintSet(
                constraints=None,
                candidates=list(candidates),
                target=grounding.target,
                support_surfaces=list(surfaces),
                robot_state=np.zeros(0) if robot_state is None else robot_state,
                phase=phase,
                timestamp=timestamp,
                frame_id=self.config.frame_id,
                status=(
                    PipelineStatus.NO_GEOMETRY
                    if not candidates and not surfaces
                    else PipelineStatus.DEGRADED
                ),
                grounding_status=grounding.status,
                frame_index=self.frame_index,
                # `build_constraint_set` 을 거치지 않는 유일한 경로이므로 마지막 관문도
                # 여기서 한 번 더 지난다 — 관문이 한 곳뿐이면 이 분기가 그 밖에 남는다.
                notes=ensure_reason(
                    notes + [reason(
                        "no_robot_model",
                        f"no robot model injected; {len(list(candidates))} candidate(s) and "
                        f"{len(list(surfaces))} support surface(s) were found but no constraints "
                        "were generated against them")],
                    degraded=True),
                # There is geometry but nothing to write constraints against. That is not a certified
                # scene, and calling it VALID would let a caller read "no constraints" as "clear".
                validity=ConstraintValidity.worst(validity, ConstraintValidity.DEGRADED),
                contact_context=context,
                metrics=dict(metrics or {}),
                attached=attached,
                esdf=esdf,
                destination_label=destination_label,
                destination_margin=destination_margin,
            )
        return build_constraint_set(
            self._builder,
            candidates=candidates,
            support_surfaces=surfaces,
            target=grounding.target,
            robot_state=np.zeros(self._builder.nq) if robot_state is None else robot_state,
            phase=phase,
            grounding_status=grounding.status,
            frame_id=self.config.frame_id,
            frame_index=self.frame_index,
            timestamp=timestamp,
            notes=notes,
            contact_context=context,
            validity=validity,
            metrics=metrics,
            attached=attached,
            esdf=esdf,
            build_spec=build_spec,
            destination_label=destination_label,
            destination_margin=destination_margin,
            manipulated_geometry=manipulated_geometry,
        )

    def _esdf_coverage(self, field, robot_state):
        """`(notes, validity)` — does the field actually cover what it is asked about?

        G2 catches a field that observed *nothing*. These two catch a field that is populated but
        does not cover the question being asked, which reports as a perfectly healthy frame
        (`docs/AG3S_REVIEW_LOG.md` Step 4).

        **G3 — a camera that contributed nothing.** Measured on a healthy RB-Y1 frame every camera
        writes 13k-150k voxels, so `n_updated == 0` is not a quiet frame, it is a broken one: wrong
        extrinsics, a dead driver, depth entirely outside `esdf.depth_min/max`. This check only
        became possible once E5 was fixed — before that all three cameras collapsed onto the key
        `"camera"` and overwrote each other, so a dead camera was not merely unreported but
        unobservable.

        **G4 — a robot sphere outside the grid.** `EsdfField.distance` answers `outside_distance`
        for any query beyond the grid, so a sphere out there reads as free space no matter what is
        actually next to it (E4). AG3S knows the constraint model and this frame's `q`, so it can
        say so *before* the optimizer plans, which is worth more than the query-time counter
        `EsdfField.outside_query_fraction` that only trajopt would ever see. Measured over the whole
        `run_0004` rollout: the `arms` constraint model (120 spheres, the default) never leaves the
        default grid, so this does not fire on the healthy path; the whole-body model has 25 spheres
        permanently outside — `base`, `wheel_l`, `wheel_r`, `link_torso_0`, all below the grid floor
        — which is true, is the documented reason `--constraint-links arms` is the default, and is
        exactly the sort of thing that should be said out loud rather than left implicit.
        """
        notes: list[str] = []
        validity = ConstraintValidity.VALID

        per_camera = field.stats.get("per_camera", {}) or {}
        dead = sorted(n for n, s in per_camera.items() if int(s.get("n_updated", 0)) == 0)
        if getattr(self.config.esdf, "dead_camera_seen_ok", False):   # SL-QE1 (off: not read, bit-identical)
            seen = getattr(self, "_esdf_cameras_seen", None)
            if seen is None:
                seen = self._esdf_cameras_seen = set()
            alive = sorted(n for n in dead if n in seen and int(per_camera[n].get("n_in_range_px", 0)) > 0)
            seen.update(n for n, s in per_camera.items() if int(s.get("n_updated", 0)) > 0)
            if alive:
                notes.append(reason(
                    "esdf_camera_outside_workspace",
                    f"camera(s) {', '.join(alive)} wrote voxels earlier in this episode and have in-range depth "
                    f"({', '.join(str(int(per_camera[n].get('n_in_range_px', 0))) for n in alive)} px) but every point "
                    "falls outside the workspace bounds this frame; not counted as a dead camera"))
                dead = [n for n in dead if n not in alive]
        if dead and len(dead) < len(per_camera):
            notes.append(reason(
                "esdf_dead_camera",
                f"camera(s) {', '.join(dead)} contributed no voxels to the ESDF this frame "
                f"({len(dead)} of {len(per_camera)}); the field is built from the remaining "
                "view(s) only — check their extrinsics and depth range",
            ))
            validity = ConstraintValidity.worst(validity, ConstraintValidity.DEGRADED)

        model = self.constraint_robot_model
        if model is not None and robot_state is not None:
            centres, radii = model.sphere_centers_numeric(np.asarray(robot_state, np.float64))
            centres = np.asarray(centres, np.float64).reshape(-1, 3)
            radii = np.asarray(radii, np.float64).reshape(-1)
            # **관측 판정은 여기서 하지 않는다 — 지평이 여기 없다.**
            #
            # 2026-09-22 판정은 "로봇 구와 attached object 가 실제로 지나가는 swept volume 의
            # 관측 여부를 안전 게이트로 쓴다" 였다. 그 판정은 맞지만 **이 자리가 아니다.**
            # AG3S 는 현재 프레임의 `q` 만 알고, 현재 자세의 구 중심은 **정의상 로봇 안에**
            # 있다. 그것을 관측 판정하면 미지 장애물 부피가 아니라 self-occlusion 을 잰다.
            #
            # 실측 (seed 101, 구 120 개): 구 중심을 판정하면 63 개가 미관측으로 나오는데,
            # 그 구들은 첫 표면보다 **중앙 87.2 mm 뒤**에 있고 반지름은 중앙 26 mm 다 —
            # 자기 몸이나 다른 로봇 부위에 가려진 것이다 (관측된 구는 뒤 깊이 중앙 28.5 mm).
            # 마스킹한 depth 로 재면 113/120 까지 갔는데 그것은 더 심한 동어반복이었다
            # (로봇이 자기를 지웠으니 자기가 안 보인다).
            #
            # 그래서 필드는 `observation` probe 를 **들고 나가고**, 판정은 지평의 미래 스텝
            # 구 위치에서 한다 — 그 자리는 trajopt 이고, T4 의 합격 조건 "전체 계획 지평의
            # 로봇 구와 attached point 가 coarse coverage 안에 있다" 와 같은 곳이다.
            # **거친 계층의 범위를 본다.** 2계층 필드에서 `field.grid` 는 *가장 미세한* 계층
            # 이고 (그쪽이 E1 의 target 판정 허용오차에 맞는 선택이다), 미세 창은 관심 영역만
            # 덮으므로 팔 구 대부분이 당연히 그 밖에 있다. 그것을 G4(로봇 구가 격자 밖이면
            # 무조건 자유로 읽히는데 아무도 경고 안 한다)로 세면 **매 프레임 degraded** 가
            # 나고 안전 게이트가 통째로 막힌다 — F14(하네스가 만든 가짜 카메라 지연)와 같은
            # 모양의 오진이다. `CuroboEsdfField` 가 이 경로를 위해 `coverage_grid` 를 따로
            # 두고 있고, 여기가 그것을 읽는 자리다.
            cover = getattr(field, "coverage_grid", None) or field.grid
            lower, upper = cover.origin, cover.upper
            outside = np.any(
                (centres - radii[:, None] < lower) | (centres + radii[:, None] > upper), axis=1
            )
            if outside.any():
                names = getattr(model, "sphere_link_names", None)
                where = (f" ({', '.join(sorted(set(str(names[i]) for i in np.flatnonzero(outside))))})"
                         if names is not None and len(names) == outside.size else "")
                notes.append(reason(
                    "spheres_outside_grid",
                    f"{int(outside.sum())} of {outside.size} constraint sphere(s) lie outside the "
                    f"ESDF grid{where}; the field answers "
                    f"{field.outside_distance:+.2f} m for them regardless of what is there, so they "
                    "are not constrained by it — widen esdf.bounds_lower/upper or exclude those "
                    "links",
                ))
                validity = ConstraintValidity.worst(validity, ConstraintValidity.DEGRADED)
        return notes, validity

    def _robot_mask_for(self, depth, K, T_base_cam, robot_state):
        """`(H, W)` True where a depth pixel is the robot itself, or `None` when unknowable.

        The point cloud is already self-filtered by `robot_filter`; the ESDF integrates raw depth
        and so needs the same exclusion applied in image space. Without it the arm is written into
        the obstacle field and every frame reports the robot colliding with itself — measured at
        130 of 194 spheres in violation before this existed.

        The masked rays become **unobserved**, not free. What is behind the arm this frame is not
        something the camera saw.

        In the fused path this is no longer called per frame (T38 B2): scene reconstruction decides
        the same mask once per camera and `_depth_cameras_from` takes it from there. It stays the
        entry point for the single-camera path and for callers outside `_run`.
        """
        result = self._depth_robot_mask(depth, K, T_base_cam, robot_state)
        if result is None:
            return None
        self._note_depth_mask(result)
        return result.mask

    def _depth_robot_mask(self, depth, K, T_base_cam, robot_state):
        """`DepthRobotMask` of one depth image under this frame's self-filter, or None."""
        from AG3S.ag3s.stages.reconstruction import backproject

        model = self._frame_filter_model
        if model is None or robot_state is None:
            return None
        cfg = self.config.pointcloud
        if not cfg.self_filter:
            return None
        cloud = backproject(depth, K, T_base_cam, cfg)
        if cloud.uv is None or len(cloud) == 0:
            return None
        # Same decision as the cloud filter (T19): the inflation object resolved at construction
        # and this frame's guard centroid. T32 H1: the model carries the held spheres while attached
        # (`_prepare_frame_filter`); their pixel count comes out of the same pass.
        return depth_robot_mask(
            cloud, np.asarray(depth).shape, model, np.asarray(robot_state, np.float64),
            self._frame_filter_config.pointcloud,
            inflation=self._frame_filter_inflation, guard_centre=self._frame_guard_centre)

    def _note_depth_mask(self, result) -> None:
        """Count one depth robot mask into this frame's metrics (guard · held pixels)."""
        self._mask_guard_px.append(result.n_guard_protected_px)
        if result.n_held_px is not None:
            self._mask_held_px.append(result.n_held_px)

    def _take_frame_depth_mask(self, obs):
        """This frame's precomputed `DepthRobotMask` for `obs` (T38 B2), removed once taken."""
        for i, (seen, result) in enumerate(self._frame_depth_masks):
            if seen is obs:
                del self._frame_depth_masks[i]
                return getattr(result, "depth_mask", None)
        return None

    def _vacancy_views(self, observations, depth, camera_intrinsics, T_base_cam) -> list:
        """T81: this request's cameras for `TargetConfirm.note_views` — depth in metres (`pointcloud.depth_scale`),
        K, camera → base (wrist cameras by FK, as `_depth_cameras_from`) and the robot pixels the scene
        reconstruction already decided (T38 B2, looked at — not taken; None when there are none)."""
        from AG3S.ag3s.stages.target_vacancy import VacancyView

        scale = float(self.config.pointcloud.depth_scale)
        if not observations:
            if depth is None or camera_intrinsics is None or T_base_cam is None:
                return []
            return [VacancyView("camera", np.asarray(depth, np.float64) * scale,
                                np.asarray(camera_intrinsics, np.float64), np.asarray(T_base_cam, np.float64))]
        pre = {id(seen): getattr(result, "depth_mask", None) for seen, result in self._frame_depth_masks}
        out = []
        for obs in observations:
            if getattr(obs, "depth", None) is None:
                continue
            T = (np.asarray(obs.resolve_T_base_cam(self.robot_model), np.float64)
                 if hasattr(obs, "resolve_T_base_cam") else np.asarray(obs.T_base_cam, np.float64))
            mask = getattr(obs, "robot_mask", None)
            if mask is None and pre.get(id(obs)) is not None:
                mask = pre[id(obs)].mask
            cam_id = getattr(obs, "camera_id", None)
            out.append(VacancyView(cam_id.value if cam_id is not None else str(getattr(obs, "name", "camera")),
                                   np.asarray(obs.depth, np.float64) * scale,
                                   np.asarray(obs.camera_intrinsics, np.float64), T, mask))
        return out

    def _hand_for_grounding(self, robot_state):
        """`HandSpheres` for T32b S3 at `robot_state`, or None (S3 then suppresses nothing).

        **The constraint model first**, then the bare self-filter model. T32b calibrated the 30 mm
        reach on the recorded constraint spheres (`sphere_centres/radii`: palm + fingers, 6.2 / 3.3
        mm); the self-filter model's palm carries T29 cover capsules up to ~37 mm, which would make
        the hand ~30 mm "thicker" than the reach was measured with. Never the held-object wrapper
        (`_frame_filter_model`): a held sphere is not the hand.

        Finger joints: both models carry this frame's measured opening (`set_finger_joints`, T29 —
        `SafePolicy` sets them from the request's `state` before `process*`), and
        `sphere_centers_numeric` uses them. `robot_state` is the one the constraints are built at
        (the newest observation's, `process_multi_debug`).
        """
        if robot_state is None:
            return None
        for model in (self.constraint_robot_model, self.robot_model):
            hand = hand_spheres(model, robot_state)
            if hand is not None:
                return hand
        return None

    def _prepare_frame_filter(self) -> None:
        """This frame's self-filter model + inflation (T32 H1, cuRobo attach semantics).

        Nothing held (or the switch off, or no self-filter model): the model and the inflation
        resolved at construction — the pre-T32 arithmetic exactly. Held: the model wrapped with the
        held object's spheres (`attached_spheres`, parent frame; FK'd per capture `q` with the
        **constraint** model — the one `attach()` snapshotted with), and the inflation extended with
        **0** for them: the spheres cover the object by construction (fit + pad), so inflating them
        would only erase what is next to the object.
        """
        self._mask_held_px = []
        self._frame_filter_model = self.robot_model
        self._frame_filter_inflation = self._self_filter_inflation
        held = self._attached
        if held is None or self.robot_model is None or not self.self_filter_held_object:
            return
        from AG3S.ag3s.constraints.attached import attached_spheres
        from AG3S.ag3s.robot_models.held_object import (
            HeldSphereFilterModel,
            extend_inflation,
        )

        spheres = attached_spheres(held)
        if not spheres:
            return
        from AG3S.ag3s.robot_models.held_object import held_spheres_of

        if held_spheres_of(held) and self._held_filter_local:
            # T34 J1: the self-filter copy is the fit as T32 made it — the support lift is for
            # the query spheres only.
            spheres = [(np.asarray(c, np.float64).copy(), float(r))
                       for c, r in self._held_filter_local]
        if held_spheres_of(held) and float(self.held_filter_slip_m) > 0.0:
            # T32: the fitted held spheres + the measured in-hand slip (filter only).
            spheres = [(c, float(r) + float(self.held_filter_slip_m)) for c, r in spheres]
        model = HeldSphereFilterModel(self.robot_model, spheres, held.parent_link,
                                      pose_model=self.constraint_robot_model or self.robot_model)
        n_robot = int(model.n_spheres) - model.n_held
        self._frame_filter_model = model
        self._frame_filter_inflation = extend_inflation(
            self._self_filter_inflation, n_robot, model.n_held)

    def _guard_pad(self) -> float:
        """One **fine** voxel (m) — the same voxel `_target_ball` pads with (T21 guard rule)."""
        esdf = self.config.esdf
        return float(getattr(esdf, "fine_voxel_size", None) or esdf.voxel_size)

    def _guard_radius_for(self, manipulated: Optional[ManipulatedIdentity]) -> float:
        """The T19 guard radius for this frame (T21, user ruling 2026-09-28).

        `pointcloud.self_filter_target_guard_radius` when it is non-zero; when it is 0, the
        manipulated object's radius (`ManipulatedIdentity.radius`, bounding sphere of its last
        observation) + one fine voxel, so it is set **per object** rather than as a number.
        No manipulated object (or one with no geometry) → 0.0, no guard.
        """
        configured = float(self.config.pointcloud.self_filter_target_guard_radius)
        if configured > 0.0:
            return configured
        if manipulated is None or manipulated.geometry is None:
            return 0.0
        radius = float(manipulated.radius)
        if not np.isfinite(radius) or radius <= 0.0:
            return 0.0
        return radius + self._guard_pad()

    def _config_with_guard_radius(self, radius: float) -> AG3SConfig:
        """`self.config` with the effective guard radius, or `self.config` itself if unchanged."""
        pc = self.config.pointcloud
        if float(pc.self_filter_target_guard_radius) == float(radius):
            return self.config
        return dataclasses.replace(
            self.config,
            pointcloud=dataclasses.replace(pc, self_filter_target_guard_radius=float(radius)))

    def _guard_stats(self, enabled: bool, n_protected: int) -> dict[str, Any]:
        """The guard fields of `filter_robot_points`' stats, for the fused path that has no call."""
        radius = float(self._frame_guard_radius)
        active = bool(enabled and radius > 0.0 and self._frame_guard_centre is not None)
        return {
            "guard_enabled": radius > 0.0,
            "guard_active": active,
            "guard_radius": radius,
            "guard_centroid": (None if not active
                               else [float(x) for x in self._frame_guard_centre.reshape(3)]),
            "n_guard_protected": int(n_protected) if active else 0,
        }

    def _self_filter_frame_stats(self, filter_stats: dict[str, Any]) -> dict[str, Any]:
        """`metrics["self_filter"]`: the margin applied and what the target guard did this frame.

        `n_guard_protected_points` counts cloud points (per camera before fusion), and
        `n_guard_protected_depth_px` depth pixels kept out of the TSDF robot masks — two views of
        the same decision, reported separately because they are counted on different inputs.
        """
        cfg = self.config.pointcloud
        return {
            "inflation_default": float(cfg.self_filter_inflation),
            "inflation_by_link": dict(cfg.self_filter_inflation_by_link),
            "guard_enabled": bool(filter_stats.get("guard_enabled", False)),
            "guard_active": bool(filter_stats.get("guard_active", False)),
            "guard_radius": float(filter_stats.get("guard_radius", 0.0)),
            # T21: where the radius came from — "fixed" (config) or "manipulated" (radius + voxel).
            "guard_radius_rule": ("fixed" if cfg.self_filter_target_guard_radius > 0.0
                                  else "manipulated_radius_plus_voxel"),
            "guard_centroid": filter_stats.get("guard_centroid"),
            "n_guard_protected_points": int(filter_stats.get("n_guard_protected", 0)),
            "n_depth_masks": len(self._mask_guard_px),
            "n_guard_protected_depth_px": int(sum(self._mask_guard_px)),
            # T32 H1: the held object's spheres in this frame's self-filter (0 = nothing held) and
            # the depth pixels inside them (removed from the TSDF like the robot's).
            "n_held_spheres": int(getattr(self._frame_filter_model, "n_held", 0) or 0),
            "held_filter_slip_m": (float(self.held_filter_slip_m)
                                   if getattr(self._frame_filter_model, "n_held", 0) else None),
            "n_held_depth_px": int(sum(self._mask_held_px)),
        }

    def _depth_cameras_from(self, observations, depth, camera_intrinsics, T_base_cam,
                            robot_state=None):
        """`CameraDepth` list from whichever front end this frame used. Empty when depth is absent.

        A caller that supplied a bare point cloud has no depth image, and the projective TSDF needs
        one — it decides *free* space from what a ray passed through, which a point cloud cannot
        say. That case returns nothing and the pipeline notes it rather than silently building a
        field out of surface points alone, which would mark everything else unobserved.

        **`pointcloud.depth_scale` is applied here** (G1, `docs/AG3S_REVIEW_LOG.md` Step 4). The
        depth image's units are a property of the *input*, not of whoever consumes it, so both
        consumers must decode them the same way: `reconstruction.backproject` scales, and until this
        was fixed the TSDF did not. With the documented `depth_scale: 0.001` for uint16-millimetre
        depth — what a real sensor and `--record-depth` both deliver — the cloud came out in metres
        while the field integrated the raw millimetre numbers, every ray fell outside
        `esdf.depth_max`, and the collision field ended up **entirely empty while the frame still
        reported `status: ok`**. `_robot_mask_for` is deliberately given the *unscaled* depth: it
        goes through `backproject`, which applies the scale itself.
        """
        from AG3S.ag3s.fields.esdf import CameraDepth

        scale = float(self.config.pointcloud.depth_scale)
        out = []
        if observations:
            for obs in observations:
                d = getattr(obs, "depth", None)
                if d is None:
                    continue
                K = np.asarray(obs.camera_intrinsics, np.float64)
                # `self.robot_model` 를 반드시 넘겨야 한다. 손목 카메라는 `T_base_cam` 대신
                # `mount_link` + `T_link_cam` 으로 오고, 그 조합은 FK 없이는 풀리지 않는다.
                # 인자를 빼면 head/wrist 관측에서 ESDF 경로 전체가 예외로 죽는다.
                T = (np.asarray(obs.resolve_T_base_cam(self.robot_model), np.float64)
                     if hasattr(obs, "resolve_T_base_cam")
                     else np.asarray(obs.T_base_cam, np.float64))
                d = np.asarray(d, np.float64)
                mask = getattr(obs, "robot_mask", None)
                device_depth = None
                if mask is None:
                    # Each observation carries the `q` it was captured at, so the mask is built
                    # with *that* configuration — the same rule the fused cloud follows.
                    # T38 B2: scene reconstruction already decided it for this observation.
                    pre = self._take_frame_depth_mask(obs)
                    if pre is not None:
                        self._note_depth_mask(pre)
                        mask = pre.mask
                        # T38 B4: the GPU front end already holds this depth (× the same scale)
                        # and its mask on the device — the TSDF takes it from there.
                        if (getattr(pre, "device", None) is not None
                                and float(self._frame_filter_config.pointcloud.depth_scale) == scale):
                            device_depth = pre.masked_depth_f32_device()
                    else:
                        mask = self._robot_mask_for(d, K, T, getattr(obs, "robot_state", None))
                # E5 (`docs/AG3S_REVIEW_LOG.md` Step 2): `CameraObservation` names itself via
                # `camera_id`, not `camera`/`name` — those two never existed on it, so all three
                # real cameras fell back to the same literal `"camera"` and silently overwrote each
                # other in `EsdfField.stats["per_camera"]`. `camera_id` is tried first now; the old
                # fallbacks stay for any duck-typed observation that only has those.
                cam_id = getattr(obs, "camera_id", None)
                name = (cam_id.value if cam_id is not None
                        else str(getattr(obs, "camera", getattr(obs, "name", "camera"))))
                out.append(CameraDepth(
                    name=name, depth=d * scale, camera_intrinsics=K, T_base_cam=T,
                    robot_mask=mask, device_depth=device_depth))
        elif depth is not None and camera_intrinsics is not None and T_base_cam is not None:
            d = np.asarray(depth, np.float64)
            K = np.asarray(camera_intrinsics, np.float64)
            T = np.asarray(T_base_cam, np.float64)
            out.append(CameraDepth("camera", d * scale, K, T,
                                   robot_mask=self._robot_mask_for(d, K, T, robot_state)))
        return out

    def _build_esdf(self, depth_cameras, target, *, support_surfaces=(), support_points=None,
                    destination_points=None, static_geometry=None, robot_state=None,
                    observed_at=None, frame_id="", frame_index=-1, contact_context=None,
                    execution_path=None, nontarget=None, support_cloud=None, observed_points=None):
        """Integrate this frame into the ESDF and return `(field, notes)`.

        `observed_points` (RBY1-REAL RHT) -- this frame's fused, self-filtered cloud; given only with
        `hand_voxel_carve` mode `real_trail` (its trail frees only voxels this cloud does not support).

        `support_cloud` (T44e A8) — the fused cloud the support surfaces were fitted on, given only with
        `esdf.target_free_coarse_support == "exclude"`; the plane under the target ball and its inlier
        points go to the builder as `support_seed_evidence` (`_support_seed_evidence`).
        T44e A8b: also with `"exclude_target"` — then the evidence carries `inlier_threshold_m`
        (`support_surface.distance_threshold`, the footprint evidence's minimum height above the plane).

        `target` is the **manipulated object's** geometry since T20 (`AG3S.manipulated`; the last
        observed one while it is `occluded`, None when `lost`), not the frame's attention target.
        It decides what the target-free layer removes (`_target_ball`) — and only that.

        **Where** the fine / target-free window sits is decided by the hand (T21, guide §5.1): the
        contact-authorized links' spheres at `robot_state` and along `execution_path`, padded by
        radius + margin + interpolation voxels, unioned with the manipulated object's box when that
        fits (`_fine_window_request` → `curobo_builder.place_fine_window`). The result, and which
        tier answered the authorized links' query points, is in `field.stats["window"]`.

        The builder is kept on the instance rather than rebuilt: that is the only way the local
        update means anything, since a fresh grid has nothing to be incremental against.
        """
        cfg = self.config.esdf
        if self.record_held_free:
            self._held_free_stash = None   # SL10c: a frame that frees nothing must not show the last frame's spheres
        if not depth_cameras:
            return None, ["esdf backend requested but no camera depth was supplied; "
                          "the field was not built and the primitive candidates stand alone"]
        if self._esdf_builder is None:
            # **필드 구현만 갈아탄다.** 아래의 정책은 backend 와 무관하게 그대로다 — E1 이
            # 금지한 target carving, 목적지 라벨(F18), 쥔 물체(A2), 해석적 기하(N2) 의 결정은
            # 여기서 내려지고 builder 는 그것을 받는 쪽이다.
            #
            # `curobo` 일 때 `EsdfBuilder` 를 **만들지 않는다.** 만들면 legacy 가 조용히
            # 도는 것이고, `AG3S_TOTAL_TEST_Prompt.md` 의 T0 은 그것을 즉시 실패 조건으로
            # 둔다. 조용히 흐르는 것을 막으려면 갈림길이 여기 하나여야 한다.
            if cfg.backend == "curobo":
                from AG3S.ag3s.fields.curobo_builder import CuroboFieldBuilder
                self._esdf_builder = CuroboFieldBuilder(cfg)
            else:
                from AG3S.ag3s.fields.esdf import EsdfBuilder
                self._esdf_builder = EsdfBuilder(cfg)

        if cfg.backend == "curobo":
            # **프레임마다 본다.** 위 갈림길은 첫 프레임에 한 번만 지나가므로, 거기서만 확인하면
            # 그 뒤에 다른 경로가 legacy 를 만들어도 모른다. 출처 도장은 *쓰인* 필드가 무엇인지
            # 말해 주지만 만들어만 놓은 것은 안 잡는다 — 그래서 생성 횟수를 따로 센다.
            from AG3S.ag3s.fields.esdf import EsdfBuilder
            if EsdfBuilder.instances_created:
                raise RuntimeError(
                    f"esdf.backend='curobo' 인데 legacy EsdfBuilder 가 이 프로세스에서 "
                    f"{EsdfBuilder.instances_created} 번 만들어졌다. T0 의 즉시 실패 조건이다 — "
                    "누가 만들었는지 찾아 없앤다. 두 backend 가 한 프로세스에 공존하면 어느 "
                    "필드가 판정에 쓰였는지 기록만 보고는 되짚을 수 없다.")

        # 예전엔 여기서 `contact.rule_for(phase).contact_permission`을 보고 target을 필드에서
        # 통째로 carve() 했다 (E1, `docs/AG3S_REVIEW_LOG.md` Step 2). 문제: 필드는 익명이라
        # "누가 묻는지"를 모른다 — GRASP phase가 되면 그 물체는 잡는 손끝뿐 아니라 몸통·전완·
        # 반대팔에게도 사라졌다. 대신 필드는 **항상** target을 그대로 담아 두고,
        # `to_adapter.build_constraint_set`가 채우는 `manipulated_link_margin` (구별 마진, 권한 있는
        # 링크만 완화)이 trajopt의 `_esdf_clearance`에서 그 구별을 한다 — MoveIt의 Allowed
        # Collision Matrix, cuRobo의 attached-object 패턴과 같은 "지우지 말고 질의 쪽에서
        # 봐준다" 방식. `cfg.exclude_target`는 이제 이 경로에서 쓰이지 않는다 (config.py 참고).
        points = None if target is None else np.asarray(target.points, np.float64)
        # 목적지는 **주입**이다. AG3S 는 과제를 모르므로 어느 물체가 목적지인지 알 수 없다 —
        # phase 와 같은 계약이다. 라벨을 달아 두면 필드가 "가장 가까운 표면이 목적지인가" 를
        # 답할 수 있고, 그래야 그 표면에만 얇은 마진을 걸 수 있다 (F18).
        labelled = None
        if destination_points is not None and len(destination_points):
            labelled = {DESTINATION_LABEL: np.asarray(destination_points, np.float64)}
        # **target 도 라벨로 싣는다** (T8b) — `destination` 과 같은 규약이다. 라벨은 target 을
        # 필드에서 빼지 **않는다.** "지금 가장 가까운 표면이 target 인가" 를 물을 수 있게 할
        # 뿐이고, 그것은 진단용이다 (어느 로봇 구가 사과 때문에 막혀 있는지 — T8a 가 묻는 질문).
        # 완화 판정 자체는 라벨에 기대지 않는다: 거친 격자에서 값(삼선형)과 라벨(최근접 격자점)이
        # 어긋나는 자리가 하필 파지하는 자리다 (`CuroboEsdfField.target_free_distance`).
        #
        # **쥔 것이 없을 때만 싣는다.** 쥔 뒤에는 그 물체가 attached 경로로 필드에서 파이고
        # (아래 `attached_points`) 로봇 쪽 질의점이 된다 — 그래서 제외의 근거가 끊기지 않는다
        # (T26 §4: 파지 전 = manipulated, 파지 후 = attached, `metrics["exclusion"]`).
        # T26 전에는 "쥔 뒤의 target 은 목적지(crate)" 라는 이유를 적었다. 이제 target 은 파지
        # 뒤에도 사과이고, crate 는 admissible 이 아니라 이 인자로 들어올 수 없다.
        nothing_held = self._attached is None
        if (nothing_held and not self._grasp_active and points is not None and len(points)
                and self.free_held_traces):
            # T32 H3: where the object sits before the grasp (its surface fit, last frame before the
            # closing started — while closing the fingers cut the surface) — the TSDF voxels there
            # are set free once it is attached (`_arm_first_free`).
            from AG3S.ag3s.robot_models.held_object import fit_surface_sphere

            mo = self._max_opening
            fit = fit_surface_sphere(np.asarray(points, np.float64),
                                     max_radius=0.5 * mo.value_m if mo.known else None)
            if fit.accepted:
                self._last_object_fit = (fit.centre.copy(), float(fit.radius))
            if self.held_free_observed_pad is not None:
                # T43 T fix 2 — the same frame's observed points (freed at their place once held).
                self._last_object_points = np.asarray(points, np.float64).reshape(-1, 3).copy()
        if nothing_held and points is not None and len(points):
            labelled = dict(labelled or {})
            labelled[TARGET_LABEL] = np.asarray(points, np.float64)
        # target 없는 계층은 **정책이 요구할 때만** 만든다. 기본(`relax`)에서는 이 인자가
        # `None` 이고 프레임 비용이 예전과 같다.
        policy = self.config.constraint.target_field_policy
        target_free_points = None
        target_free_ball = None
        if (self.config.constraint.excludes_target_from_field and nothing_held
                and points is not None and len(points)):
            if cfg.backend != "curobo":
                raise ValueError(
                    f"constraint.target_field_policy={policy!r} 는 target 없는 계층을 요구하고, "
                    "그 계층은 cuRobo backend 만 만듭니다 (`CuroboFieldBuilder`). legacy "
                    "EsdfBuilder 로는 정책을 켰다고 믿은 채 아무 일도 일어나지 않으므로 여기서 "
                    "멈춥니다 — esdf.backend='curobo' 로 두거나 정책을 'relax' 로 두십시오")
            if not getattr(cfg, "fine_voxel_size", None):
                raise ValueError(
                    f"constraint.target_field_policy={policy!r} 는 미세 계층을 요구합니다 "
                    "(target 없는 계층은 그 한 겹으로 만들어집니다). "
                    "esdf.fine_voxel_size 가 비어 있어 단일 계층으로 돌고 있으므로, 켠 정책이 "
                    "아무 일도 하지 않습니다 — 값을 주거나 정책을 'relax' 로 두십시오")
            target_free_points = np.asarray(points, np.float64)
            # **점이 아니라 기하 범위로 지운다** (T13, 사용자 판정 "중심 + 반지름, 다만 테이블 면
            # 위로만"). 점으로는 사과를 **한 voxel도 지우지 못했다** — 표본점 112 개(그중 seed
            # 72 개)에 표면이 2,203 voxel 이고, 거리장은 성긴 제거에 꿈쩍하지 않는다.
            # T78 A5 (`esdf.surface_no_ball`, attention_surface only): no ball — the surface region is the extent.
            target_free_ball = None if bool(getattr(cfg, "surface_no_ball", False)) else self._target_ball(
                target_free_points, support_surfaces,
                voxel=float(getattr(cfg, "fine_voxel_size", 0.0) or cfg.voxel_size))
        # 쥔 물체는 **양쪽에 동시에 있으면 안 된다** (A2). 파지가 닫히는 순간 그 물체는
        # 로봇 쪽 질의점이 되므로 (E3 — 쥔 물체가 optimizer 에 도달하지 않는다), 장애물 쪽에서는
        # 빠져야 한다. 안 빼면 자기 자신에게 부딪히고 그 행은 **어떤 해로도 못 푼다**.
        #
        # **E1(조작 대상을 필드에서 파내면 손끝뿐 아니라 전신에게 사라진다)과 다른 경우다.**
        # E1 이 금지한 것은 *아직 안 쥔* target 을 파내는 것이었다. 쥔 뒤에는 로봇의 일부이고,
        # 로봇을 depth 에서 지우는 것과 같은 처리다. 그래서 `attach()` 가 불린 뒤에만 돈다.
        # T32 H3: with the cuRobo backend the held object's volume is set **free in the TSDF**
        # (`_held_free_points`) — the TSDF then holds no surface there to seed, so the per-frame seed
        # exclusion of that same volume is **retired** (measured: E3b ep1807 r1 · E3a r3, freeing
        # with vs without seed exclusion gave identical trails, table spot, held-sphere minimum and
        # crate voxels; T32a §H3). The seed exclusion stays for the paths that do not free: legacy
        # backend, `free_held_traces=False`, pre-T32 (points-only) attachments.
        held_free = None
        if cfg.backend == "curobo" and self._attached is not None and robot_state is not None \
                and self.free_held_traces and self.constraint_robot_model is not None:
            held_free = self._held_free_points(robot_state, support_surfaces, destination_points,
                                               execution_path=execution_path)
        # AG3S-DYNAMIC-FIELD D2: the volume the robot body occupies now → free (off: None, the call as before).
        robot_free = None
        if cfg.backend == "curobo" and bool(getattr(cfg, "robot_occupied_free", False)) \
                and robot_state is not None:
            robot_free = self._robot_free_spheres(robot_state, support_surfaces, destination_points)
        # SL16 HVC: the hand's volume now (and, `trail`, before) -> free in the fine TSDF (off: None, the call as before).
        hand_carve = None
        if self.hand_voxel_carve is not None and cfg.backend == "curobo":
            _t_spec = time.perf_counter()
            hand_carve = self._hand_carve_spec(robot_state, support_surfaces, destination_points, points, target_free_ball,
                                               observed_points=observed_points)
            if hand_carve is not None and hand_carve.get("mode") == "real_trail":   # RBY1-REAL RHT timing
                hand_carve["t_spec_ms"] = round(1e3 * (time.perf_counter() - _t_spec), 1)
        attached_points = None
        if (held_free is None and self._attached is not None and robot_state is not None
                and self.constraint_robot_model is not None):
            from AG3S.ag3s.constraints.attached import attached_points_in_base
            # **`attach()` 가 쓴 것과 같은 모델이어야 한다.** 점은 그 모델의 parent link 프레임에
            # 스냅샷돼 있고, 다른 모델로 되돌리면 물체가 조용히 엉뚱한 자리에서 파인다.
            attached_points = self._held_seed_points(robot_state, support_surfaces)
            if attached_points is None:
                attached_points = attached_points_in_base(
                    self._attached, robot_model=self.constraint_robot_model,
                    robot_state=robot_state)
        # **창의 배치 (T21)** — 손이 정한다. 제외(`target_free_ball`)는 위에서 manipulated 가
        # 정했고 여기서 넓히지 않는다 (지침 §5.3-3: 창 확대 ≠ 제외 영역 확대).
        window_request = None
        if cfg.backend == "curobo":
            window_request = self._fine_window_request(
                robot_state, execution_path, contact_context, points)
        # T46 F1 — `ball_owned` 미세 계층의 non-target 근거에서 target 자신의 표면 점을 더 뺀다
        # (`esdf.nontarget_evidence == "surface"` 일 때만; 기본 `proximity` 는 이 kwarg 를 만들지 않는다).
        owned_nontarget = None
        if (nontarget is not None and target_free_ball is not None
                and getattr(cfg, "target_exclusion", "ball") == "ball_owned"
                and getattr(cfg, "nontarget_evidence", "proximity") == "surface"):
            from AG3S.ag3s.fields.curobo_builder import nontarget_surface_evidence

            fine = float(getattr(cfg, "fine_voxel_size", 0.0) or cfg.voxel_size)
            drop, f1 = nontarget_surface_evidence(
                nontarget["points"], target_free_points, target_free_ball,
                shell_m=float(getattr(cfg, "nontarget_shell_voxels", 2.0)) * fine,
                tie_m=float(getattr(cfg, "owned_tie_voxels", 1.0)) * fine)
            owned_nontarget = np.asarray(nontarget["points"], np.float64).reshape(-1, 3)[~drop]
            # the record (`stats["target_free"]["nontarget"]`): the coarse tier's evidence count stays
            # `n_points`; the fine `ball_owned` evidence is `n_points_owned`.
            nontarget = {**nontarget, "evidence": f1, "n_points_owned": int(len(owned_nontarget))}
        # T46e A13 — the GT extent of the fine target-free layer (`esdf.target_extent == "oracle_visible"` only).
        oracle_evidence = None
        oracle_record = None
        solid_record = None   # T96 (None = off)
        extent = getattr(cfg, "target_extent", "estimated")
        if extent in ("oracle_visible", "attention_surface"):
            if target_free_points is None:
                oracle_record = {**dict(self._oracle_frame or {}), "applied": False,
                                 "why": "no_target_free_layer"}
            elif extent == "attention_surface" and bool(getattr(cfg, "surface_keep_last", False)):
                # T78 A3: the accepted regions' samples (this request's, else the last ones); none → nothing removed.
                oracle_evidence, oracle_record = self._surface_memory_evidence(
                    target, support_surfaces, target_free_ball)
                if bool(getattr(cfg, "surface_hull_fill", False)):   # T78b
                    oracle_evidence, oracle_record = self._surface_hull_fill(
                        oracle_evidence, oracle_record, support_surfaces, robot_state, contact_context)
                # --- T78f — begin: target contact allowance of the hand layer (None = off, the evidence as is)
                if getattr(cfg, "surface_contact_allowance_mm", None) is not None and oracle_evidence is not None:
                    allow_mm = float(cfg.surface_contact_allowance_mm)
                    oracle_evidence = dataclasses.replace(oracle_evidence, contact_allowance_m=allow_mm * 1e-3)
                    oracle_record = {**oracle_record, "allowance_mm": allow_mm, "n_allowance_extra": None}
                # --- T78f — end
                # --- T96 — begin: the target solid S ⊕ δ and the neighbour band τ of the hand layer (off: nothing)
                if bool(getattr(cfg, "surface_solid_owned", False)) and oracle_evidence is not None:
                    oracle_evidence, solid_record = self._surface_solid(oracle_evidence, support_surfaces)
                # --- T96 — end
            elif extent == "attention_surface" and not (self._surface_frame or {}).get("applied"):
                # IFG-CL1: no region this frame → the estimated extent (the memory is not used either).
                oracle_record = {**dict(self._oracle_frame or {}), "applied": False,
                                 "why": f"attention_surface_abstained ({(self._surface_frame or {}).get('why')})"}
            else:
                oracle_evidence, oracle_record = self._oracle_evidence(target, target_free_ball)
        # IFG-CL2 — the attention-surface protection of the `ball_owned` fine split (`attention_surface_hybrid` only).
        hybrid_protect = None
        hybrid_record = None
        if extent == "attention_surface_hybrid":
            if target_free_points is None:
                hybrid_record = {"applied": False, "why": "no_target_free_layer"}
            else:
                hybrid_protect, hybrid_record = self._hybrid_protect(target_free_points, target_free_ball)
        support_evidence = (None if support_cloud is None or target_free_ball is None
                            else self._support_seed_evidence(support_cloud, support_surfaces,
                                                             target_free_ball))
        if (support_evidence is not None
                and getattr(cfg, "target_free_coarse_support", "keep") == "exclude_target"):
            # T44e A8b: points within the RANSAC inlier threshold of the plane are not footprint evidence.
            support_evidence["inlier_threshold_m"] = float(
                self.config.support_surface.distance_threshold)
        # AG3S-TASK-DYNAMIC-MAP ① · ② (off: None, the call as before).
        target_layer = (self._target_layer_request(points, nontarget, support_surfaces)
                        if cfg.backend == "curobo" and bool(getattr(cfg, "target_layer", False)) else None)
        roi_points = ([points, destination_points]
                      if cfg.backend == "curobo" and bool(getattr(cfg, "roi_carve", False)) else None)
        # T83 — the grasp corridor carve of the fine target-free tier (None unless the caller gave a corridor).
        corridor = (self._grasp_corridor_carve(points, target_free_points, support_surfaces, cfg)
                    if self._grasp_corridor_request is not None else None)
        field = self._esdf_builder.update(depth_cameras, target_points=points,
                                          **({} if corridor is None else {"grasp_corridor": corridor}),
                                          **({} if target_layer is None else {"target_layer": target_layer}),
                                          **({} if roi_points is None else {"roi_points": roi_points}),
                                          exclude_target=False,
                                          **({} if window_request is None
                                             else {"fine_window": window_request}),
                                          # 파내는 것이 아니라 **한 겹 더 만드는 것**이다 (T8b).
                                          # 본 계층은 한 복셀도 바뀌지 않는다.
                                          **({} if target_free_points is None else {
                                              "target_free_points": target_free_points,
                                              "target_free_label": TARGET_LABEL,
                                              "target_free_ball": target_free_ball}),
                                          support_points=support_points,
                                          attached_points=attached_points,
                                          # T32 H3: the held object's old traces → free.
                                          **({} if held_free is None
                                             else {"held_free_points": held_free}),
                                          # AG3S-DYNAMIC-FIELD D2 (only when on).
                                          **({} if robot_free is None
                                             else {"robot_free_spheres": robot_free}),
                                          # SL16 HVC (only when on).
                                          **({} if hand_carve is None
                                             else {"hand_carve": hand_carve}),
                                          labelled_points=labelled,
                                          # 아는 정적 기하 — **주입**이다. AG3S 는 무엇이 벽이고
                                          # 무엇이 선반인지 알 수 없다 (phase·목적지와 같은 계약).
                                          static_geometry=static_geometry,
                                          # 출처. age 의 기준은 **관측 시각**이다 — 서버
                                          # monotonic 은 프로세스마다 원점이 달라 클라이언트가
                                          # 자기 시계와 견줄 수 없다.
                                          observed_at=observed_at,
                                          frame_id=frame_id, frame_index=frame_index,
                                          # T44 I1: only `ball_owned` with a ball reads it — the
                                          # default `ball` call is the same call as before.
                                          # T44c A5: and the target-free coarse tier (any method).
                                          **({"nontarget_points": (None if nontarget is None
                                                                   else nontarget["points"])}
                                             if target_free_ball is not None
                                             and (getattr(cfg, "target_exclusion", "ball")
                                                  == "ball_owned"
                                                  or bool(getattr(cfg, "target_free_coarse",
                                                                  False))) else {}),
                                          # T44e A8: only with `target_free_coarse_support == "exclude"`.
                                          **({"support_seed_evidence": support_evidence}
                                             if support_evidence is not None else {}),
                                          # T46 F1: only with `nontarget_evidence == "surface"`.
                                          **({"owned_nontarget_points": owned_nontarget}
                                             if owned_nontarget is not None else {}),
                                          # T46e A13: only with `target_extent == "oracle_visible"` and samples.
                                          **({"oracle_evidence": oracle_evidence}
                                             if oracle_evidence is not None else {}),
                                          # IFG-CL2: only with `attention_surface_hybrid` and the guard on.
                                          **({"surface_protect": hybrid_protect}
                                             if hybrid_protect is not None else {}))
        self._record_geometry_version(field, target, frame_index, nontarget)
        if self.hand_voxel_carve is not None and cfg.backend == "curobo":   # SL16 HVC
            stats = getattr(field, "stats", None)
            if isinstance(stats, dict) and "hand_voxel_carve" not in stats:   # no spec this frame: say so, not silence
                stats["hand_voxel_carve"] = {"mode": self.hand_voxel_carve["mode"],
                                             "r_mm": round(float(self._hand_carve_radius_m()) * 1000.0, 6),
                                             "n_voxels_freed": 0, "applied": False,
                                             "why": "no_robot_state_or_model" if hand_carve is None else "builder_wrote_no_record"}
        if corridor is not None:   # T83 — the builder's carve numbers into the corridor record
            stats = getattr(field, "stats", None)
            carve = ((stats.get("target_free") or {}).get("grasp_corridor")
                     if isinstance(stats, dict) else None) or {}
            self._grasp_corridor_record.update(
                n_seeds_carved=carve.get("n_seeds_carved"), carve={k: v for k, v in carve.items()
                                                                   if k not in ("carved_ijk", "origin")})
        if oracle_record is not None:
            stats = getattr(field, "stats", None)
            if isinstance(stats, dict) and isinstance(stats.get("target_free"), dict):
                stats["target_free"]["oracle"] = oracle_record
                if extent == "attention_surface":   # IFG-CL1
                    stats["target_free"]["attention_surface"] = dict(self._surface_frame or {})
        # --- SL13 — begin: the GT target volume's numbers into the oracle record (only with `esdf.oracle_target_volume`)
        if bool(getattr(cfg, "oracle_target_volume", False)) and oracle_record is not None:
            stats = getattr(field, "stats", None)
            tv = ((stats.get("target_free") or {}).get("target_volume") if isinstance(stats, dict) else None) or {}
            oracle_record["volume_applied"] = bool(tv.get("applied", False)) and oracle_evidence is not None
            oracle_record["volume_n_removed"] = int(tv.get("n_extra_removed", 0))
            oracle_record["volume_n_voxels"] = int(tv.get("n_volume_voxels", 0))
            oracle_record["volume_n_seeds"] = int(tv.get("n_seeds_in_volume", 0))
            oracle_record["volume_degenerate_hull"] = bool(tv.get("degenerate_hull", False))
            oracle_record["volume_bbox_lo"] = tv.get("bbox_lo")
            oracle_record["volume_bbox_hi"] = tv.get("bbox_hi")
        # --- SL13 — end
        # --- T78f — begin: the builder's allowance count into `target_exclusion.oracle` (only when on)
        if oracle_record is not None and "allowance_mm" in oracle_record:
            stats = getattr(field, "stats", None)
            split = (((stats.get("target_free") or {}).get("oracle_split") if isinstance(stats, dict) else None)
                     or {})
            oracle_record["n_allowance_extra"] = split.get("n_allowance_extra")   # None = the builder did not split
        # --- T78f — end
        # --- T96 — begin: `target_exclusion.attention_surface.solid` = the pipeline record + the builder's voxel counts
        if bool(getattr(cfg, "surface_solid_owned", False)) and extent == "attention_surface":
            stats = getattr(field, "stats", None)
            tf = stats.get("target_free") if isinstance(stats, dict) else None
            if isinstance(tf, dict) and isinstance(tf.get("attention_surface"), dict):
                sr = (dict(solid_record) if solid_record is not None
                      else {"applied": False, "why": (oracle_record or {}).get("why", "no_evidence")})
                sr["voxels"] = ((tf.get("oracle_split") or {}).get("solid"))   # None = the builder did not split
                tf["attention_surface"]["solid"] = sr
        # --- T96 — end
        if hybrid_record is not None:   # IFG-CL2
            stats = getattr(field, "stats", None)
            if isinstance(stats, dict) and isinstance(stats.get("target_free"), dict):
                stats["target_free"]["attention_surface_hybrid"] = hybrid_record
                stats["target_free"]["attention_surface"] = dict(self._surface_frame or {})
        if getattr(cfg, "robot_mask", "spheres") == "render":   # IFG-CL1
            stats = getattr(field, "stats", None)
            if isinstance(stats, dict):
                stats["robot_mask_render"] = dict(self._render_frame or {})
        notes = []
        if window_request is not None:
            notes = self._window_query_report(
                field, window_request,
                target_free=target_free_points is not None
                and bool(getattr(field, "has_target_free", False)),
                margin=self._fine_window_pads()[0])
        return field, notes

    def _target_layer_request(self, points, nontarget, support_surfaces):
        """AG3S-TASK-DYNAMIC-MAP ① — this frame's `TargetLayerRequest` (`esdf.target_layer` only).

        Held (attached) → `held=True` (the builder resets the target TSDF and routes nothing). No manipulated
        points → an empty request (also a reset). Otherwise the manipulated points, the non-target evidence
        (`_nontarget_points`), the floor = support plane under the object + one fine voxel (`_guard_pad`, the
        `TargetBall` rule: never the table) and the centre = surface-sphere fit (else the point mean) for ①-b.
        """
        from AG3S.ag3s.fields.curobo_builder import TargetLayerRequest
        from AG3S.ag3s.robot_models.held_object import fit_surface_sphere

        cfg = self.config.esdf
        if self._attached is not None:
            return TargetLayerRequest(held=True)
        if points is None or not len(points):
            return TargetLayerRequest()
        pts = np.asarray(points, np.float64).reshape(-1, 3)
        mo = self._max_opening
        fit = fit_surface_sphere(pts, max_radius=0.5 * mo.value_m if mo.known else None)
        centre = fit.centre.copy() if fit.accepted else pts.mean(axis=0)
        z_plane = self._support_plane_z(support_surfaces, centre)
        return TargetLayerRequest(
            target_points=pts,
            nontarget_points=None if nontarget is None else nontarget["points"],
            tol=float(cfg.target_layer_pixel_tol),
            z_floor=None if z_plane is None else float(z_plane) + self._guard_pad(),
            centre=centre)

    def _nontarget_points(self, cloud, support_mask, geometry) -> dict:
        """T44 I1 — the observed **non-target** points `ball_owned` compares against.

        `cloud` (the fused, self-filtered cloud grounding ran on) minus the target's points minus the
        support surface. The robot is already out (self-filter). Which target points to drop:

        | `source` | when | how |
        |---|---|---|
        | `indices` | `geometry.point_indices` index **this** cloud (checked: `cloud[idx] == points`) | drop those indices |
        | `proximity` | the geometry is an older frame's (`occluded`) — its indices mean nothing here | drop cloud points within one fine voxel of a target point |

        Returns `{"points": (N, 3), "source", "n_cloud", "n_target_dropped", "n_support_dropped"}`.
        """
        pts = np.asarray(getattr(cloud, "points", cloud), np.float64).reshape(-1, 3)
        n = len(pts)
        keep = np.ones(n, bool)
        n_support = 0
        if support_mask is not None and len(support_mask) == n:
            sm = np.asarray(support_mask, bool)
            n_support = int(sm.sum())
            keep &= ~sm
        tp = np.asarray(geometry.points, np.float64).reshape(-1, 3)
        idx = np.asarray(getattr(geometry, "point_indices", ()), np.int64).reshape(-1)
        source = "proximity"
        if (len(idx) == len(tp) and len(idx) and int(idx.min()) >= 0 and int(idx.max()) < n
                and np.allclose(pts[idx], tp, rtol=0.0, atol=1e-9)):
            source = "indices"
            drop = np.zeros(n, bool)
            drop[idx] = True
        else:
            cfg = self.config.esdf
            radius = float(getattr(cfg, "fine_voxel_size", 0.0) or cfg.voxel_size)
            drop = np.zeros(n, bool)
            if len(tp) and n:
                from scipy.spatial import cKDTree

                d, _ = cKDTree(tp).query(pts, k=1)
                drop = d <= radius
        n_target = int((drop & keep).sum())
        keep &= ~drop
        out = {"points": pts[keep], "source": source, "n_cloud": int(n),
               "n_target_dropped": n_target, "n_support_dropped": n_support}
        if (source == "proximity"
                and getattr(self.config.esdf, "target_exclusion", "ball") == "ball_owned"
                and getattr(self.config.esdf, "nontarget_evidence", "proximity") != "proximity"):
            # T46 F1 (c) — why the indices path was not taken (recorded only with F1 on: the
            # default's stats stay bit-identical).
            out["proximity_reason"] = self._proximity_reason(idx, tp, pts, geometry)
        return out

    def _proximity_reason(self, idx, tp, pts, geometry) -> dict:
        """T46 F1 (c) — why `_nontarget_points` fell back to `proximity`: `why` (`no_indices` = the geometry
        is a stand-in with empty `point_indices` — an anchor / occluded / closing geometry of an older
        frame · `length_mismatch` · `out_of_range` · `points_mismatch`), the stand-in flags of the
        geometry's metrics, the gated identity's state / last observed frame and this request's frame."""
        n = len(pts)
        if not len(idx):
            why = "no_indices"
        elif len(idx) != len(tp):
            why = "length_mismatch"
        elif int(idx.min()) < 0 or int(idx.max()) >= n:
            why = "out_of_range"
        else:
            why = "points_mismatch"
        metrics = dict(getattr(geometry, "metrics", {}) or {})
        flags = sorted(k for k in ("manipulated_occluded", "manipulated_subset_kept_anchor",
                                   "manipulated_unsplit_kept_anchor")
                       if float(metrics.get(k, 0.0) or 0.0) >= 1.0)
        ident = getattr(self, "_gated_manipulated", None)
        return {"why": why, "stand_in_flags": flags,
                "grasp_active": bool(getattr(self, "_grasp_active", False)),
                "manipulated_state": None if ident is None else str(ident.state),
                "observed_frame": (None if ident is None
                                   else int(getattr(ident, "last_seen_frame", -1))),
                "request_frame": int(getattr(self, "frame_index", -1))}

    def _record_geometry_version(self, field, target, frame_index, nontarget) -> None:
        """T44 I0 — `stats["target_free"]["geometry_version"]`: which request and which observed
        geometry the target-free layer was built from (`request_seq` = this AG3S call's
        `frame_index`, `point_indices_sha1` = first 12 hex of the target's `point_indices`), and
        where `ball_owned`'s non-target evidence came from. Recorded in every mode."""
        stats = getattr(field, "stats", None)
        if not isinstance(stats, dict) or not isinstance(stats.get("target_free"), dict):
            return
        import hashlib

        ident = getattr(self, "_gated_manipulated", None)
        idx = (None if target is None
               else np.asarray(getattr(target, "point_indices", ()), np.int64).reshape(-1))
        stats["target_free"]["geometry_version"] = {
            "request_seq": int(frame_index),
            "manipulated_id": None if ident is None else int(ident.id),
            "manipulated_state": None if ident is None else str(ident.state),
            "observed_frame": (None if ident is None
                               else int(getattr(ident, "last_seen_frame", -1))),
            "n_points": 0 if idx is None else int(len(idx)),
            "point_indices_sha1": (None if idx is None
                                   else hashlib.sha1(idx.tobytes()).hexdigest()[:12]),
        }
        if nontarget is not None:
            stats["target_free"]["nontarget"] = {
                k: v for k, v in nontarget.items() if k != "points"} | {
                "n_points": int(len(nontarget["points"]))}

    def _held_seed_points(self, robot_state, support_surfaces) -> Optional[np.ndarray]:
        """The held spheres' **volume** as fine-voxel grid points (base) — what the field's seed
        exclusion removes (T32 H1), or None when the attachment has no spheres (points-only).

        Before T32 the exclusion used the 25–33 radius-0 snapshot points, so only *their* voxels
        lost their seeds and the rest of the apple surface stayed an obstacle (T31-diag: fine value
        at the apple centre down to −24 mm). The spheres are what the optimizer now queries with,
        so the field must not hold a surface inside them — "a query, not an obstacle" (A2) on the
        same set. Why it is still needed after H1: the TSDF surfaces integrated **before** attach
        (the apple on the table, the closing/settle requests) sit exactly inside the spheres at
        attach, and no ray can clear them any more — the self-filter now masks those very pixels
        (a masked ray is unobserved, not free). Per frame and non-destructive (seeds only, the TSDF
        is untouched). Points below the support plane under the sphere + one fine voxel are
        dropped — the `TargetBall` rule — so a sphere resting on the table does not erase the table.
        """
        from AG3S.ag3s.constraints.attached import _link_pose_numeric
        from AG3S.ag3s.robot_models.held_object import held_spheres_of, sphere_volume_points

        held = self._attached
        local = None if held is None else held_spheres_of(held)
        if not local:
            return None
        T = _link_pose_numeric(self.constraint_robot_model, np.asarray(robot_state, np.float64),
                               held.parent_link)
        spheres = [(T[:3, :3] @ c + T[:3, 3], r) for c, r in local]
        spacing = self._guard_pad()
        z_plane = self._support_plane_z(support_surfaces, spheres[0][0])
        z_min = None if z_plane is None else float(z_plane) + spacing
        pts = sphere_volume_points(spheres, spacing, z_min=z_min)
        return pts if len(pts) else None

    def _robot_free_spheres(self, robot_state, support_surfaces, destination_points):
        """AG3S-DYNAMIC-FIELD D2 — the robot body now, as the spheres whose occupied TSDF voxels the builder frees.

        The self-filter model's spheres at `robot_state` (the whole body the depth mask removes, plus the
        held spheres while attached), each shrunk by `esdf.robot_free_shrink` so an object the fingers
        touch keeps its surface. Per sphere the floor is the support plane under it + pad (never a hole in
        the table); voxels within two pads of the destination are kept (the crate is never eroded) — the
        `_held_free_points` rules. The builder tests only its occupied voxels (`inside_robot_spheres`), so
        no volume is sampled. None when there is no model or nothing remains.
        """
        model = self._frame_filter_model
        if model is None:
            return None
        centers, radii = model.sphere_centers_numeric(np.asarray(robot_state, np.float64))
        c = np.asarray(centers, np.float64).reshape(-1, 3)
        r = np.asarray(radii, np.float64).reshape(-1) - float(getattr(self.config.esdf, "robot_free_shrink", 0.005))
        keep = r > 0.0
        if not keep.any():
            return None
        c, r = c[keep], r[keep]
        pad = self._guard_pad()
        z_min = np.full(len(c), -np.inf)
        for i, ci in enumerate(c):   # the floor under each sphere (the body spans the table edge)
            z_plane = self._support_plane_z(support_surfaces, ci)
            if z_plane is not None:
                z_min[i] = float(z_plane) + pad
        dest = (None if destination_points is None or not len(destination_points)
                else np.asarray(destination_points, np.float64).reshape(-1, 3))
        return {"centres": c, "radii": r, "z_min": z_min, "destination": dest, "dest_pad": 2.0 * pad}

    #: SL16 HVC -- the previous requests the `trail` mode remembers; the margin of their spheres; how far from the hand now a voxel
    #: may still be freed (task `SL16.task.md` 3.1).
    HAND_CARVE_HISTORY = 8
    HAND_CARVE_TRAIL_M = 0.004
    HAND_CARVE_NEAR_M = 0.020
    #: The self-filter model's hand links (Panda; the RB-Y1 server refuses the flag).
    HAND_CARVE_LINKS = ("panda_hand", "panda_leftfinger", "panda_rightfinger")

    #: RBY1-REAL RHT -- the real RB-Y1 hand in the self-filter model: the real hand capsules (`--self-filter-hand-capsules`,
    #: on `link_<side>_arm_6`), the URDF hold links and the gripper fingers.
    REAL_HAND_LINK_KEYS = ("arm_6", "ee_", "finger", "gripper")

    def _hand_carve_radius_m(self) -> float:
        spec = self.hand_voxel_carve or {}
        if spec.get("mode") == "real_trail":
            return float(spec.get("trail_grow_m", 0.0))
        return float(self.HAND_CARVE_TRAIL_M if spec.get("mode") == "trail" else spec.get("radius_m", 0.0))

    def _hand_carve_spec(self, robot_state, support_surfaces, destination_points, target_points, target_ball,
                         observed_points=None):
        """SL16 HVC -- the volume whose occupied FINE-TSDF voxels the builder frees (`hand_carve_hits`), or None.

        `current`: the hand's (`HAND_CARVE_LINKS`) self-filter spheres at `robot_state`, each grown by `radius_m`.
        `trail`: the same links' spheres at each of the previous `HAND_CARVE_HISTORY` requests' states and now, grown by
        `HAND_CARVE_TRAIL_M`, restricted to voxels within `HAND_CARVE_NEAR_M` of the hand now (an older position is trusted to have
        been looked at again). (The finger opening of the past states is the one the model holds now.)
        Both: nothing below the support plane under a sphere (+ one fine voxel), nothing near the destination (D2's rules), nothing
        inside the manipulated target (its removal ball and its observed points, one fine voxel of margin).
        """
        mode = self.hand_voxel_carve["mode"]
        real = mode == "real_trail"   # RBY1-REAL RHT
        history = int(self.hand_voxel_carve.get("history", self.HAND_CARVE_HISTORY)) if real else self.HAND_CARVE_HISTORY
        past = list(self._hand_carve_history)
        if robot_state is not None:   # remember this request's state for the next ones
            self._hand_carve_history = (past + [np.asarray(robot_state, np.float64).copy()])[-history:]
        model = self._frame_filter_model
        if model is None or robot_state is None:
            return None
        links = np.asarray([str(n) for n in model.sphere_link_names])
        if real:
            sel = np.asarray([any(k in n for k in self.REAL_HAND_LINK_KEYS) for n in links], bool)
        else:
            sel = np.isin(links, self.HAND_CARVE_LINKS)
        if not sel.any():
            return None

        def hand_at(state):
            c, r = model.sphere_centers_numeric(np.asarray(state, np.float64))
            return np.asarray(c, np.float64).reshape(-1, 3)[sel], np.asarray(r, np.float64).reshape(-1)[sel]

        c0, r0 = hand_at(robot_state)
        pad = self._guard_pad()
        spec = {"mode": mode}
        if mode == "current":
            grow = float(self.hand_voxel_carve["radius_m"])
            centres, radii = c0, r0 + grow
            spec.update(r_m=grow)
        elif real:
            # RBY1-REAL RHT: the real hand (capsules) now, grown by `current_grow_m`, is freed as it is (the hand is there now:
            # what the self-filter left of it is the hand); the hand at the previous `history` requests, grown by `trail_grow_m`,
            # is freed only where this frame's observed cloud has no point within `support_m` (a ghost of the moving hand / the
            # object in it, which a static obstacle seen now is not).
            g_cur = float(self.hand_voxel_carve["current_grow_m"])
            g_tr = float(self.hand_voxel_carve["trail_grow_m"])
            parts = [hand_at(q) for q in past]
            n_raw = len(c0) * (1 + len(parts))
            # RBY1-REAL RHG (2026-11-21, `held_gated`): the held object's spheres now are not freed as they are -- they join the
            # trail (freed only where this frame observes no point), so an obstacle touching the held object stays in the field
            held_now = (np.asarray([n.startswith("held:") for n in links[sel]], bool)
                        if self.hand_voxel_carve.get("held_gated") else np.zeros(len(c0), bool))
            cur = {"centres": c0[~held_now], "radii": r0[~held_now] + g_cur}
            if held_now.any():
                parts = parts + [(c0[held_now], r0[held_now])]
            if parts:
                tc = np.concatenate([c for c, _ in parts])
                tr = np.concatenate([r for _, r in parts]) + g_tr
                # a hand that did not move (the idle hand, a pause) repeats its spheres every request: one sphere per
                # 5 mm cell and radius (mm), the largest kept -- the union is the same up to the 5 mm cell
                key = np.concatenate([np.floor(tc / 0.005), np.round(tr * 1000.0)[:, None]], axis=1)
                _, first = np.unique(key, axis=0, return_index=True)
                tc, tr = tc[first], tr[first]
                centres = np.concatenate([cur["centres"], tc])
                radii = np.concatenate([cur["radii"], tr])
            else:
                centres, radii = cur["centres"], cur["radii"]
            obs = None if observed_points is None or not len(observed_points) else np.asarray(observed_points, np.float64).reshape(-1, 3)
            spec.update(r_m=g_tr, current=cur, support_points=obs, support_m=float(self.hand_voxel_carve["support_m"]),
                        history=len(past), current_mm=g_cur * 1000.0, support_mm=float(self.hand_voxel_carve["support_m"]) * 1000.0,
                        links=sorted(set(links[sel].tolist())), n_observed=0 if obs is None else int(len(obs)),
                        n_spheres_raw=int(n_raw), free_weight=float(self.hand_voxel_carve.get("free_weight", 1.0)),
                        **({"held_gated": int(held_now.sum())} if self.hand_voxel_carve.get("held_gated") else {}))
        else:
            grow = self.HAND_CARVE_TRAIL_M
            parts = [hand_at(q) for q in past] + [(c0, r0)]
            centres = np.concatenate([c for c, _ in parts])
            radii = np.concatenate([r for _, r in parts]) + grow
            spec.update(r_m=grow, near={"centres": c0, "radii": r0 + self.HAND_CARVE_NEAR_M},
                        near_mm=self.HAND_CARVE_NEAR_M * 1000.0, history=len(past))
        z_min = np.full(len(centres), -np.inf)
        for i, ci in enumerate(centres):   # the floor under each sphere (the hand spans the table edge)
            z_plane = self._support_plane_z(support_surfaces, ci)
            if z_plane is not None:
                z_min[i] = float(z_plane) + pad
        dest = (None if destination_points is None or not len(destination_points)
                else np.asarray(destination_points, np.float64).reshape(-1, 3))
        ball = None
        if target_ball is not None:
            ball = (np.asarray(target_ball.centre, np.float64).reshape(3), float(target_ball.radius) + pad)
        pts = None if target_points is None or not len(target_points) else np.asarray(target_points, np.float64).reshape(-1, 3)
        spec.update(centres=centres, radii=radii, z_min=z_min, destination=dest, dest_pad=2.0 * pad,
                    protect_ball=ball, protect_points=pts, protect_tol=pad)
        return spec

    def _held_free_points(self, robot_state, support_surfaces, destination_points, execution_path=None):
        """Points whose TSDF voxels are set **free** this frame (T32 H3), or None.

        The held spheres at `robot_state` (every held frame), plus on the first held frames the
        spheres at the geometry's capture pose and the object's pre-grasp place
        (`_arm_first_free`). Measured need (T32a §H3): H1 stops new integration, but the table spot
        and the frames between closing and attach stay in the TSDF — nothing clears them, since
        the rays through them are masked or the hand still occludes them.

        Only voxels the held object can occupy: points below the support plane + one fine voxel
        are dropped (the `TargetBall` rule — never a hole in the table), and so are points within
        two fine voxels of the destination (the crate the object is lowered into is never eroded).
        Sampled at half a TSDF voxel so every voxel whose centre is inside is hit.
        """
        from AG3S.ag3s.constraints.attached import _link_pose_numeric
        from AG3S.ag3s.robot_models.held_object import (
            held_spheres_of,
            points_near,
            sphere_volume_points,
        )

        held = self._attached
        local = held_spheres_of(held)
        if not local:
            return None
        T = _link_pose_numeric(self.constraint_robot_model, np.asarray(robot_state, np.float64),
                               held.parent_link)
        spheres = [(T[:3, :3] @ c + T[:3, 3], r) for c, r in local]
        n_held_spheres = len(spheres)
        first_frames_left = int(self._held_first_free_frames)
        if self._held_first_free_frames > 0:
            spheres = spheres + list(self._held_first_free)
            self._held_first_free_frames -= 1
        n_before_query = len(spheres)
        if self.held_free_query_spheres:
            # SL10d: + the spheres the solver is queried with this frame (same definition, same `robot_state`).
            # Appended after the first-frame spheres; the floor / destination rules below apply to them too.
            query_held = self._frame_held_attached(robot_state, support_surfaces, execution_path)
            query_local = held_spheres_of(query_held) or []
            Tq = _link_pose_numeric(self.constraint_robot_model, np.asarray(robot_state, np.float64),
                                    query_held.parent_link)
            spheres = spheres + [(Tq[:3, :3] @ c + Tq[:3, 3], r) for c, r in query_local]
        cfg = self.config.esdf
        tsdf_voxel = float(getattr(cfg, "tsdf_voxel_size", None) or cfg.voxel_size)
        pad = self._guard_pad()
        z_plane = self._support_plane_z(support_surfaces, spheres[0][0])
        pts = sphere_volume_points(spheres, 0.5 * tsdf_voxel,
                                   z_min=None if z_plane is None else float(z_plane) + pad)
        n_sphere_points = len(pts)
        n_observed_points = 0
        if self.held_free_observed_pad is not None and self._held_capture_points is not None:
            # T43 T fix 2: the pre-grasp observation at its place (static), same floor rule.
            obs = points_near(self._held_capture_points, float(self.held_free_observed_pad),
                              0.5 * tsdf_voxel)
            if z_plane is not None:
                obs = obs[obs[:, 2] >= float(z_plane) + pad]
            n_observed_points = len(obs)
            pts = np.vstack([pts, obs]) if len(obs) else pts
        n_before_destination = len(pts)
        if len(pts) and destination_points is not None and len(destination_points):
            from scipy.spatial import cKDTree

            d, _ = cKDTree(np.asarray(destination_points, np.float64).reshape(-1, 3)).query(
                pts, distance_upper_bound=2.0 * pad)
            pts = pts[~np.isfinite(d)]
        if self.record_held_free:
            # SL10c (record only): what this call freed, in the frame the TSDF is in (base). `first` marks the spheres
            # that come from `_held_first_free` (present on the first two held frames only); the held spheres at
            # `robot_state` come first. Copies — the arrays above are not touched.
            self._held_free_stash = {
                "spheres": np.asarray([[*np.asarray(c, np.float64).reshape(3), float(r)] for c, r in spheres],
                                      np.float64).reshape(-1, 4),
                "first": (np.arange(len(spheres)) >= n_held_spheres) & (np.arange(len(spheres)) < n_before_query),
                "z_min_m": None if z_plane is None else float(z_plane) + float(pad),
                "support_plane_z_m": None if z_plane is None else float(z_plane),
                "guard_pad_m": float(pad),
                "tsdf_voxel_m": float(tsdf_voxel),
                "sample_step_m": 0.5 * float(tsdf_voxel),
                "first_frames_left_before": first_frames_left,
                "n_held_spheres": int(n_held_spheres),
                "n_sphere_points_after_floor": int(n_sphere_points),
                "n_observed_points": int(n_observed_points),
                "observed_pad_m": (None if self.held_free_observed_pad is None
                                   else float(self.held_free_observed_pad)),
                "n_points_before_destination": int(n_before_destination),
                "destination_exclusion_m": (2.0 * float(pad) if destination_points is not None
                                            and len(destination_points) else None),
                "n_points_freed": int(len(pts)),
                # SL10d: only with the switch on (off: the keys the record always had)
                **({"query_spheres_added": int(len(spheres) - n_before_query)} if self.held_free_query_spheres else {}),
            }
        return pts if len(pts) else None

    @property
    def held_free_record(self) -> Optional[dict[str, Any]]:
        """SL10c — what `_held_free_points` freed on the latest frame (`record_held_free` on), else None. Read-only copy."""
        stash = self._held_free_stash
        if stash is None:
            return None
        return {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in stash.items()}

    def _authorized_links(self, contact_context) -> frozenset:
        """Contact-authorized links for this frame — the **same** set the target-free mask and the
        contact margin use (`ClearancePolicy.authorized_links`), so "the hand the window follows"
        and "the links that may pass through the object" cannot part."""
        if contact_context is None:
            return frozenset()
        if self._builder is not None:
            return frozenset(self._builder.clearance_policy.authorized_links(contact_context))
        links: set[str] = set()
        for manipulator in contact_context.active_manipulators:
            links.update(self.config.contact.links_for(manipulator))
        return frozenset(links)

    def _fine_window_pads(self) -> tuple[float, float]:
        """`(margin, interpolation pad)` in metres for the fine window (T21).

        margin = `esdf.fine_window_margin`, or `geometry.safety_margin` when that is null — the
        clearance the ESDF rows demand, so no second number; interpolation pad =
        `esdf.fine_window_pad_voxels` × the fine voxel.
        """
        cfg = self.config.esdf
        fine = float(getattr(cfg, "fine_voxel_size", None) or cfg.voxel_size)
        margin = (float(self.config.geometry.safety_margin) if cfg.fine_window_margin is None
                  else float(cfg.fine_window_margin))
        return margin, float(cfg.fine_window_pad_voxels) * fine

    def _fine_window_request(self, robot_state, execution_path, contact_context, points):
        """`FineWindowRequest` for this frame (T21). Pure numpy — FK through
        `constraint_robot_model.sphere_centers_numeric`, no cuRobo.

        Hand = the contact-authorized links' spheres at `robot_state` (step 0) then at each row
        of `execution_path` (priority order: now → executed steps). Missing any of robot state,
        model or authorized links leaves the hand empty and the window falls back to the
        manipulated centroid (`basis="manipulated"`) — recorded, not silent.

        The hand is computed under `placement="target_centroid"` too: the old rule ignores it for
        placement, but the record still says where the hand was relative to the window — that is
        the before/after comparison T21 is judged on.
        """
        from AG3S.ag3s.fields.curobo_builder import FineWindowRequest

        cfg = self.config.esdf
        margin, interp = self._fine_window_pads()
        placement = str(cfg.fine_window_placement)
        base = dict(manipulated_points=points, manipulated_pad=interp, placement=placement,
                    hand_pad=margin + interp)
        model = self.constraint_robot_model
        links = self._authorized_links(contact_context)
        if model is None or robot_state is None or not links:
            return FineWindowRequest(**base, hand_source="none", links=tuple(sorted(links)))
        names = [str(n) for n in getattr(model, "sphere_link_names", ()) or ()]
        idx = np.asarray([i for i, n in enumerate(names) if n in links], np.int64)
        if not idx.size:
            return FineWindowRequest(**base, hand_source="none", links=tuple(sorted(links)))
        nq = int(model.nq)
        states = [np.asarray(robot_state, np.float64).reshape(-1)]
        if execution_path is not None:
            path = np.asarray(execution_path, np.float64)
            path = path.reshape(-1, path.shape[-1]) if path.size else path.reshape(0, nq)
            states.extend(path)
        for i, q in enumerate(states):
            if q.shape[0] != nq:
                # 조용히 버리면 창이 손을 놓친 채 "hand_swept" 로 기록된다.
                raise ValueError(
                    f"fine window: {'robot_state' if i == 0 else f'execution_path[{i - 1}]'} has "
                    f"{q.shape[0]} entries but the constraint model expects nq={nq}")
        centres, radii = [], None
        for q in states:
            c, r = model.sphere_centers_numeric(q)
            centres.append(np.asarray(c, np.float64)[idx])
            if radii is None:
                radii = np.asarray(r, np.float64).reshape(-1)[idx]
        return FineWindowRequest(
            **base, hand_centres=np.stack(centres), hand_radii=radii,
            hand_source="q_now" if len(states) == 1 else "q_now+path",
            links=tuple(names[i] for i in idx))

    @staticmethod
    def _window_query_report(field, request, *, target_free: bool,
                             margin: float = 0.0) -> list[str]:
        """Which tier answered the authorized links' query points (T21 §2·§3). Returns notes.

        Adds `field.stats["window"]["authorized_query"]`. A query point answered by `coarse` or
        `outside` is **not** a fine-resolution answer: it is recorded and noted, never read as
        free space or as a successful contact permission (guide §5.3). A `window_edge` answer is
        a lower bound (`b`, distance to the window boundary); it settles the row only when the
        bound alone already clears `radius + margin` (`n_bounded`), otherwise it is unresolved too.
        """
        from AG3S.ag3s.fields.curobo_field import count_tiers, unresolved_rows

        stats = getattr(field, "stats", None)
        window = None if stats is None else stats.get("window")
        # 미세 계층이 없는 설정(단일 계층)에는 "창 밖" 이 없다 — 보고할 것이 없다.
        if window is None or window.get("basis") is None or request.hand_centres is None:
            return []
        tier_of = getattr(field, "answer_tier", None)
        if tier_of is None:
            return []
        centres = request.hand_centres
        n_steps, n_spheres = centres.shape[:2]
        pts = centres.reshape(-1, 3)
        tiers = np.asarray(tier_of(pts, target_free=target_free))
        inside = np.zeros(len(pts), bool)
        if window.get("lower_m") is not None:
            lo = np.asarray(window["lower_m"], np.float64)
            hi = np.asarray(window["upper_m"], np.float64)
            inside = np.all((pts >= lo) & (pts <= hi), axis=1)
        value = (field.target_free_distance(pts) if target_free else field.distance(pts))
        radii = np.tile(np.asarray(request.hand_radii, np.float64), n_steps)
        unresolved, bounded = unresolved_rows(tiers, np.asarray(value) - radii - float(margin))
        now = slice(0, n_spheres)
        window["authorized_query"] = {
            "n_points": int(len(pts)),
            "n_steps": int(n_steps),
            "n_spheres": int(n_spheres),
            "target_free": bool(target_free),
            "fraction_in_window": float(inside.mean()) if len(pts) else None,
            "fraction_in_window_now": float(inside[now].mean()) if n_spheres else None,
            "by_tier": count_tiers(tiers),
            "by_tier_now": count_tiers(tiers[now]),
            "n_unresolved": int(unresolved.sum()),
            "n_bounded": int(bounded.sum()),
            "margin_m": float(margin),
        }
        notes = []
        if window.get("basis") == "overflow":
            notes.append(
                f"fine window overflow ({window.get('overflow')}): the hand's swept box ∪ the "
                f"manipulated box does not fit {window.get('extent_m')} m; placed hand-first, "
                f"{window.get('n_steps_covered')}/{window.get('n_steps')} step(s) covered, "
                f"manipulated covered={window.get('manipulated_covered')}")
        if unresolved.any():
            by = {k: v for k, v in count_tiers(tiers[unresolved]).items() if v}
            notes.append(
                f"fine window: {int(unresolved.sum())}/{len(pts)} authorized-link query point(s) "
                f"({request.hand_source}, links {', '.join(request.links)}) are answered by "
                f"{by} — not at fine resolution"
                + (" and not by the target-free layer" if target_free else "")
                + "; these rows are unverified, not free space and not a contact permission")
        return notes

    def _target_ball(self, points, support_surfaces, *, voxel: float):
        """target 점구름 → `TargetBall`, 또는 **`None`** (안전하게 물러난다).

        사용자 판정이 *"중심 + 반지름, 다만 테이블 면 위로만"* 이다. 이 함수는 그 셋을 **재서**
        정한다 — 숫자를 박지 않는다. 사과·오렌지·배가 다 다르고, 무엇을 썼는지는 시작 로그와
        기록(`stats["target_free"]["ball"]`)에 그대로 실린다.

        | 값 | 어떻게 |
        |---|---|
        | 중심 | **관측 표면에 맞춘 구의 중심** (T32 S1, `fit_surface_sphere`); 맞춤이 물러나면 centroid |
        | 반지름 | `max(중심까지 거리의 target_ball_quantile 분위수, 맞춘 반지름)` + 여유 `pad × voxel` |
        | `z_min` | **지원면** 평면 z (centroid 의 x·y 에서) + 여유 `pad × voxel` |

        **`z_min` 을 못 얻으면 `None` 을 돌려준다.** 그러면 호출자는 지금 동작(점 제외)으로
        물러난다 — 사과는 안 지워지지만 **테이블에 구멍이 나지 않는다.** 조용히 물러나지 않는다:
        builder 의 시작 로그가 "제외 방식 = 점" 을 크게 적고, 기록의 `mode` 가 `"points"` 로 남는다.
        테이블을 지우는 쪽이 최악이기 때문에 이 방향으로 닫는다 — 팔이 테이블을 통과해도 아무도
        막지 않는 것보다, 사과를 못 잡는 것이 낫다.

        지원면을 **평면으로** 읽는 이유: AG3S 는 테이블을 반평면으로 뽑는다 (`SupportSurface`,
        `n · p = d`). 점구름의 최소 z 를 쓰면 사과 밑면의 관측 노이즈가 그대로 절단면이 된다.
        """
        from AG3S.ag3s.fields.curobo_builder import TargetBall

        from AG3S.ag3s.robot_models.held_object import fit_surface_sphere

        pts = np.asarray(points, np.float64).reshape(-1, 3)
        if not len(pts):
            return None
        cfg = self.config.esdf
        quantile = float(getattr(cfg, "target_ball_quantile", 1.0))
        pad = float(getattr(cfg, "target_ball_pad_voxels", 1.0)) * float(voxel)
        # T32 S1: the centre is the **sphere fitted to the observed surface** (a convex fruit's
        # centre from its one visible side), not the centroid of that side — the centroid sits on
        # the seen face and the ball missed the apple's back by a median 4.4 mm once T31b split
        # merged clusters. The radius covers both the observed points (as before) and the fitted
        # sphere (the unseen back). The fit's radius is capped at half the max opening (nothing
        # graspable is larger); a surface that is not a sphere falls back to the centroid rule.
        mo = getattr(self, "_max_opening", None)
        fit = fit_surface_sphere(
            pts, max_radius=(0.5 * mo.value_m if mo is not None and mo.known else None))
        centre = fit.centre
        spread = np.linalg.norm(pts - centre[None, :], axis=1)
        raw = float(np.quantile(spread, np.clip(quantile, 0.0, 1.0)))
        if fit.accepted:
            raw = max(raw, float(fit.radius))
        radius = raw + pad
        plane_z = self._support_plane_z(support_surfaces, centre)
        if plane_z is None or not np.isfinite(radius) or radius <= 0.0:
            return None
        if plane_z >= centre[2] + radius:
            # 평면이 공보다 위에 있다 = 그 평면은 이 target 의 받침이 아니다. 지울 것이 없으므로
            # 물러난다 — 엉뚱한 평면으로 자르면 공 전체가 살거나 전체가 지워진다.
            return None
        return TargetBall(
            centre=centre, radius=radius, z_min=float(plane_z) + pad,
            provenance={
                "n_points": int(len(pts)),
                "radius_quantile": quantile,
                "radius_raw_mm": round(raw * 1000.0, 3),
                # T32 S1: how the centre was found (`surface_fit` | `centroid` + reason).
                "centre_method": fit.method,
                "fit": fit.record(),
                "pad_mm": round(pad * 1000.0, 3),
                "support_plane_z_m": float(plane_z),
                "voxel_mm": round(float(voxel) * 1000.0, 3),
            })

    @classmethod
    def _support_seed_evidence(cls, cloud_points, support_surfaces, ball) -> Optional[dict]:
        """T44e A8 — the support surface **under the target ball** and its inlier points, or `None`.

        The surface is picked by the same rule as `_support_plane_z` (horizontal, `|n_z| > 0.9`, below the
        ball centre, the highest) — the one whose z made the ball's `z_min`. Its points are
        `cloud_points[surface.point_indices]` (the cloud `fit_support_surfaces` ran on). Other planes (a
        crate floor, the floor) are not support evidence here: the target-free coarse tier keeps them.
        `{"points": (P, 3), "plane": [n_x, n_y, n_z, offset], "surface_id", "z_at_centre_m"}`.
        """
        surface = cls._support_surface_under(support_surfaces, ball.centre)
        if surface is None:
            return None
        pts = np.asarray(cloud_points, np.float64).reshape(-1, 3)
        idx = np.asarray(getattr(surface, "point_indices", ()), np.int64).reshape(-1)
        idx = idx[(idx >= 0) & (idx < len(pts))]
        n = np.asarray(surface.normal, np.float64).reshape(3)
        c = np.asarray(ball.centre, np.float64).reshape(3)
        z = (float(surface.offset) - n[0] * c[0] - n[1] * c[1]) / float(n[2])
        return {"points": pts[idx], "plane": np.r_[n, float(surface.offset)],
                "surface_id": int(getattr(surface, "id", -1)), "z_at_centre_m": float(z)}

    @staticmethod
    def _support_surface_under(support_surfaces, point):
        """T44e A8 — the surface `_support_plane_z` would take its z from (same rule, same order), or `None`."""
        p = np.asarray(point, np.float64).reshape(3)
        best, best_z = None, None
        for surface in support_surfaces or ():
            n = np.asarray(getattr(surface, "normal", ()), np.float64).reshape(-1)
            if n.size != 3 or abs(float(n[2])) <= 0.9:
                continue
            nz = float(n[2])
            z = (float(getattr(surface, "offset", 0.0)) - float(n[0]) * p[0]
                 - float(n[1]) * p[1]) / nz
            if not np.isfinite(z) or z > p[2]:
                continue
            if best_z is None or z > best_z:
                best, best_z = surface, z
        return best

    @staticmethod
    def _support_plane_z(support_surfaces, point) -> Optional[float]:
        """`point` 의 x·y 에서 **그 점 아래** 가장 높은 수평 지원면의 z. 없으면 `None`.

        수평 판정은 법선의 z 성분으로 한다 (`|n_z| > 0.9`) — 벽이나 선반 옆면을 받침으로 쓰면
        절단면이 엉뚱한 곳에 생긴다. 여러 개면 **가장 높은 것**을 고른다: 테이블 위에 놓인
        물건의 받침은 바닥이 아니라 테이블이다.
        """
        p = np.asarray(point, np.float64).reshape(3)
        best = None
        for surface in support_surfaces or ():
            n = np.asarray(getattr(surface, "normal", ()), np.float64).reshape(-1)
            if n.size != 3 or abs(float(n[2])) <= 0.9:
                continue
            nz = float(n[2])
            # `n · p = d` 를 z 로 풀어 (x, y) 에서의 평면 높이를 얻는다.
            z = (float(getattr(surface, "offset", 0.0)) - float(n[0]) * p[0]
                 - float(n[1]) * p[1]) / nz
            if not np.isfinite(z) or z > p[2]:
                continue  # 점 위에 있는 면은 받침이 아니다
            best = z if best is None else max(best, z)
        return best

    @staticmethod
    def _with_camera_provenance(target, fusion, attention_cloud):
        """Record which cameras saw the target, and which one carried its attention peak.

        The peak is read off the pre-normalization signal for the reason `AttentionPointCloud`
        explains — percentile clipping ties hundreds of points at 1.0, and `argmax` over ties picks
        an arbitrary one, which here would credit an arbitrary camera.
        """
        fused = fusion.cloud
        indices = np.asarray(target.point_indices, np.int64)
        supporting: set = set()
        for i in indices:
            supporting |= fused.cameras_of(int(i))

        seed_camera = None
        if indices.size:
            peak_signal = attention_cloud.peak_signal[indices]
            peak_point = int(indices[int(np.argmax(peak_signal))])
            block = fused.observation_slice(peak_point)
            local = fused.obs_attention[block]
            if local.size:
                seed_camera = fused.cameras[int(fused.obs_camera[block][int(np.argmax(local))])]

        return dataclasses.replace(
            target,
            seed_camera=seed_camera,
            supporting_cameras=tuple(sorted(supporting, key=lambda c: c.value)),
        )

    @staticmethod
    def _fused_recon_stats(fusion) -> dict[str, Any]:
        """Present the fused front end in the shape the single-camera stats block already uses.

        Keeping one shape means the notes, the metrics and `_stat_notes` need no branch, and a reader
        comparing a fused frame against a single-camera one is comparing the same fields.
        """
        capped = any(r.stats.get("capped", False) for r in fusion.per_camera)
        return {
            "n_raw": sum(int(r.stats.get("n_raw", 0)) for r in fusion.per_camera),
            "n_voxel": fusion.metrics["n_points_before_fusion"],
            "n_final": fusion.metrics["n_points_fused"],
            "capped": capped,
            "covered": all(r.stats.get("covered", True) for r in fusion.per_camera),
            "final_voxel_size": max(
                (float(r.stats.get("final_voxel_size", 0.0)) for r in fusion.per_camera),
                default=0.0,
            ),
            "n_growth_steps": max(
                (int(r.stats.get("n_growth_steps", 0)) for r in fusion.per_camera), default=0
            ),
        }

    def _clearance_metrics(self, context, target_grounded: bool) -> dict[str, Any]:
        """What the contact policy authorized this frame, flattened for logs.

        Recorded per frame rather than derived on demand because "which links were relaxed, against
        what" is the question any incident review starts from, and the context that produced it is
        gone by then.
        """
        if self._builder is None:
            return {}
        record = self._builder.clearance_policy.describe(context, target_grounded=target_grounded)
        return {f"clearance_{k}": v for k, v in record.items()}

    @staticmethod
    def _stat_notes(recon_stats, filter_stats, candidate_stats) -> list[str]:
        notes = [
            f"points: {recon_stats['n_raw']} raw -> {recon_stats['n_voxel']} voxel -> "
            f"{filter_stats['n_out']} after self-filter"
            + ("" if filter_stats["enabled"] else " (self-filter off)"),
        ]
        # `candidate_stats` is empty when the primitive path did not run at all. Report nothing
        # rather than a row of zeros, which would read as "clustering found nothing" — a very
        # different and much more alarming statement than "clustering was not asked to run".
        if candidate_stats:
            notes.append(
                f"candidates: {candidate_stats['n_object']} object, "
                f"{candidate_stats['n_unknown']} unknown, "
                f"{candidate_stats['n_target']} target, {candidate_stats['n_support']} support"
            )
        return notes


# ------------------------------------------------------------------------------------ CLI


def main(argv: Optional[list[str]] = None) -> int:
    """Smoke-run the pipeline on the synthetic fixture and print the latency table.

    The fixture lives in `tests/ag3s/` because it is test data, so this entry point imports it
    lazily and only for the demo. Nothing in `AG3S/ag3s/` depends on it.
    """
    import argparse
    import json

    parser = argparse.ArgumentParser(description="AG3S end-to-end smoke run")
    parser.add_argument("--config", default="AG3S/ag3s/configs/default.yaml")
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--phase", default="approach")
    parser.add_argument("--profile", action="store_true", help="print the per-stage latency table")
    parser.add_argument("--json", default=None, help="write the constraint-set summary here")
    args = parser.parse_args(argv)

    try:
        from tests.ag3s.fixtures import DEFAULT_ARM_Q, PlanarTwoLinkArm, make_scene
    except ImportError as exc:  # pragma: no cover - demo path
        print(f"the demo scene lives in tests/ag3s/fixtures.py; run from the workspace root ({exc})")
        return 1

    from AG3S.ag3s.constraints.to_adapter import summary

    config = AG3SConfig.from_yaml(args.config)
    # One warm-up frame: the first pass pays for scipy's KD-tree import and CasADi's first symbolic
    # build, which is not steady-state latency.
    config = config.with_overrides({"profiling": {"enabled": True, "warmup_frames": 1}})

    arm = PlanarTwoLinkArm()
    ag3s = AG3S(config, robot_model=arm)
    scene = make_scene(robot_model=arm, robot_state=DEFAULT_ARM_Q)

    constraint_set = None
    for _ in range(max(args.frames, 2)):
        constraint_set = ag3s.process(
            attention_map=scene.attention_grid,
            depth=scene.depth,
            camera_intrinsics=scene.camera_intrinsics,
            T_base_cam=scene.T_base_cam,
            robot_state=DEFAULT_ARM_Q,
            phase=args.phase,
            image_hw=scene.hw,
        )

    digest = summary(constraint_set)
    print(json.dumps(digest, indent=2, default=str))
    for note in constraint_set.notes:
        print(f"  note: {note}")
    if args.profile:
        print()
        print(ag3s.profiler.to_table())
    if args.json:
        import pathlib

        pathlib.Path(args.json).write_text(json.dumps(digest, indent=2, default=str))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = ["AG3S", "main"]

# Hidden-state Methods (Method draft, 내부용)

> 자가 피드백과 다음 연구용 방법론 초안이다. 제출용이 아니다 (2026-11-13 개정 3).
> 개정 3: RB-Y1 · Panda 공통 서술, 상황에 맞춘 규칙과 고정 수치를 뺐다 (LATCHED/CLOSING 해제 규칙, destination margin, 손으로 정한 문턱 · 전이값 · 크기 조건).
> Grasp state의 상세는 본문에서 Supplementary 절로 옮겼다.
> 국문판: `HIDDEN_STATE_METHODS_DRAFT_20261112_KO.md`. 맨 끝 "자가 피드백 메모"에 구현과 다른 점을 모았다.

---

## 3.1 Whole-arm Constraint Model

**Constrained bodies.** The clearance constraint is imposed on every link that the decision variables move, not only on the hand. The same rule applies to the single-arm Panda and to the bimanual RB-Y1. Fixed links such as the base, wheels and torso are excluded, because no decision variable moves them. The query set has three parts:

- **Arm links** $\mathcal L_{\mathrm{arm}}$: all links of each actuated arm, approximated by collision spheres.
- **Contact links** $\mathcal L_{\mathrm c}$: the palm and fingers of each hand. Their spheres cover the collision mesh of the hand except the grasp face between the open fingers, so that no sphere occupies the space a grasped object will fill.
- **Attached object** $\mathcal A_t$: once an object is attached to a hand, spheres covering its observed surface move with that hand.

For each query sphere $i$ with centre $c_i(q)$, radius $r_i$ and margin $\mu_{i,t}$, the constraint at waypoint $k$ is

$$
h_{ik}(q_k)=\delta_{i,t}\big(c_i(q_k)\big)-r_i-\mu_{i,t}\ \ge\ 0 .
$$

**Rows that change with the grasp.** Arm-link rows are never relaxed: they always read the full scene field, including the target. Two general rules apply while a hand holds an object ($z_t=\mathrm{HELD}$, Sec. 3.2):

1. **The hand does not collide with what it holds.** Rows of that hand's contact links whose nearest surface is the held object are dropped.
2. **A held object may rest on what lies beneath it.** A row of an attached sphere is released when its nearest surface lies below the object and inside the object's footprint. Let $\hat g$ be the unit distance-field gradient at the sphere centre $p$ and $s=p-\delta(p)\,\hat g$ the nearest surface point. The rule is
   $$
   \hat g_z\ \ge\ \cos\alpha\quad\land\quad s_{xy}\in\mathcal F_t ,
   $$
   where $\alpha$ is the half-angle of a downward cone and $\mathcal F_t$ is the xy footprint of the attached spheres at the same waypoint. Surfaces beside or above the object keep their margin, and no robot row changes.

Contact between the hand and the not-yet-held target is handled by the target exemption of the main method, not by this model.

---

## 3.2 Stage Estimation: Internal Representations Checked Against the Grasp State

The policy's internal representations, checked against the gripper's grasp state, give the manipulation stage. The two sources are kept separate: a probe reads the stage from the policy, a state machine reads the grasp from the gripper, and a hidden Markov model combines them only at the level of probabilities.

**Stages.** The task is divided into five stages, defined by the state of the target object:

$$
\mathcal S=\{\text{approach},\ \text{grasp},\ \text{lift},\ \text{transport},\ \text{placement}\}.
$$

| Stage | Meaning |
|---|---|
| approach | the hand is not in contact with the target (before grasping, after a failed closure, after a drop) |
| grasp | the fingers are closing on the target, which still rests on its support |
| lift | the target is held and has left its support |
| transport | the target is held and moving toward the destination |
| placement | the target is over the destination, held or just released |

Training labels are computed from simulator contacts and object poses; the thresholds are given in the supplementary material.

**Policy read-out.** The probe reads the value projections that the frozen VLA's prefix pass already computes at an intermediate layer $\ell$. Let $h^{(\ell)}_{k,t}$ be the hidden state of prefix token $k$ entering layer $\ell$. Its value vector is

$$
v_{k,t}=W_V^{(\ell)\top}\operatorname{RMSNorm}\big(h^{(\ell)}_{k,t}\big),
$$

a fixed linear map of the normalized hidden state. When the model has several key–value heads, their values are concatenated. The feature concatenates the mean over the valid text tokens $\mathcal T_t$ and the mean over the image tokens $\mathcal I$:

$$
f_t=\Big[\tfrac{1}{|\mathcal T_t|}\textstyle\sum_{k\in\mathcal T_t}v_{k,t}\ ;\ \tfrac{1}{|\mathcal I|}\textstyle\sum_{k\in\mathcal I}v_{k,t}\Big].
$$

A standardized multinomial logistic regression gives the stage posterior

$$
p_t=\operatorname{softmax}\!\big(W(f_t-\mu_f)/\sigma_f+b\big).
$$

Because $f_t$ is linear in the normalized hidden states, $p_t$ is a rank-limited linear read-out of the hidden state, and no extra forward pass is needed. Only the normalization and the classifier are fitted, on development episodes; the VLA stays frozen.

**Grasp state.** Independently, a state machine
$z_t\in\{\mathrm{SEARCHING},\mathrm{LATCHED},\mathrm{CLOSING},\mathrm{HELD},\mathrm{PLACED}\}$
is advanced from gripper feedback alone (supplementary material). The probe never sees $z_t$, and $z_t$ never sees $p_t$.

**HMM filter.** The stage is filtered with a hidden Markov model whose observation at request $t$ is the pair $(f_t, z_t)$:

$$
b_t(s)\ \propto\ p_t(s)\;E\big(z_t\mid s\big)\sum_{s'\in\mathcal S}T_{s's}\,b_{t-1}(s'),\qquad
\hat s_t=\arg\max_{s}b_t(s),\qquad b_0=\mathbf e_{\text{approach}} .
$$

- **Emission.** $E(z\mid s)$ is estimated by counting on development episodes, with add-one smoothing. When the probe gives no output, $p_t$ is uniform.
- **Transitions.** $T$ is left-to-right: each stage either stays or advances to the next, and any later stage may return to approach (a failed or lost grasp). Every other transition has probability zero.

The self-transitions suppress single-request flips of the probe, which are costly when every request acts on the robot.

**Acting on disagreement.** The filtered stage does not attach or detach geometry. It acts only where the two sources disagree, and only in the cautious direction:

1. **Failed closure.** If the gripper is still closing ($z_t=\mathrm{CLOSING}$) while the filtered stage has returned to approach, the closing attempt is abandoned and no attachment can follow from it.
2. **Destination timing.** A destination is registered only while the object is held and the filtered stage is transport or placement.

---

## 3.3 Hidden-state Identity Memory over 3D Surface Regions

**3D candidate regions.** Each frame's robot-masked depth is lifted into the robot frame and voxelized. Edges connect neighboring voxels only where the depth is continuous, and support planes are removed. The candidates $\mathcal C_t$ are the connected components of this graph whose size is consistent with a graspable object. Two touching, visually similar objects therefore fall into different candidates whenever their surfaces are separated by a depth discontinuity. The base surface $\mathcal T_t^0$ comes from noun-attention seeds and graph membership on the same graph.

**Centered hidden-state region descriptor.** Let $h_{p,t}$ be the residual-stream feature of image patch $p$ at an intermediate layer. Transformer representations are anisotropic [1]: a few dominant dimensions and a large component common to all tokens [2, 3, 6] make every region of a scene nearly equally similar to every other under the cosine. Following the post-processing of [4] (see also [5]), we remove the common component by subtracting the mean over the frame's image tokens:

$$
\hat u_{p,t}=\frac{h_{p,t}}{\|h_{p,t}\|},\quad
\tilde u_{p,t}=\operatorname{norm}\!\Big(\hat u_{p,t}-\tfrac{1}{|\mathcal I|}\textstyle\sum_q\hat u_{q,t}\Big),\quad
g_t(R)=\operatorname{norm}\!\Big(\textstyle\sum_p N_{p}(R)\,\tilde u_{p,t}\Big),
$$

where $N_p(R)$ counts the pixels of region $R$ that fall in patch $p$. Centering changes the scale of the similarity more than its ranking: it opens a margin between the target and other objects that a fixed threshold can use (the consistency alert below), but it does not separate identical object instances. Those are told apart only by the 3D components, never by the descriptor (supplementary material).

**Spatiotemporal memory.** Two causal memories are kept per episode:

- The reference $g_\star=g_{t_0}(\mathcal T^0_{t_0})$, written at the first valid selection.
- A chain memory $g^{\mathrm{chain}}_{t}$, overwritten after every frame with that frame's final region.

**Identity reassociation.** Let $R^\star_t=\arg\max_{R\in\mathcal C_t}g_t(R)^\top g_\star$. The selection switches to $R^\star_t$ only if it lies in a different 3D component from the base region and wins by a margin $\delta$:

$$
\operatorname{comp}(R_t^\star)\neq\operatorname{comp}(\mathcal T_t^0)\ \land\ 
g_t(R_t^\star)^\top g_\star-g_t(\mathcal T_t^0)^\top g_\star\ge\delta .
$$

The switch chooses among observed 3D regions and never redraws a boundary.

**Consistency alert.** The chain score is $c_t=g_t(\mathcal T_t)^\top g^{\mathrm{chain}}_{t-1}$. If $c_t$ falls below a threshold fixed on development episodes, the region is still tracked but no new target exemption is granted on it. Missing memory counts as unavailable, not as agreement. The alert is not applied while the object is held. The memory stores identity only and never licenses removing unseen or stale geometry.

---

## Supplementary: Grasp State

The grasp state $z_t$ is a per-hand state machine driven by gripper feedback only:

| From | To | Evidence |
|---|---|---|
| $\mathrm{SEARCHING}$ | $\mathrm{LATCHED}$ | the same target is selected on consecutive requests |
| $\mathrm{LATCHED}$ | $\mathrm{CLOSING}$ | a close command has actually been executed |
| $\mathrm{CLOSING}$ | $\mathrm{HELD}$ | the measured opening has stopped above the commanded opening (the fingers are blocked by an object), and the grasp link is within reach of the target |
| $\mathrm{CLOSING}$ | $\mathrm{LATCHED}$ | the command or the measured opening reopens (the attempt is given up) |
| $\mathrm{HELD}$ | $\mathrm{PLACED}$ | the gripper reopens |

On $\mathrm{HELD}$ the target geometry is attached to the hand; on $\mathrm{PLACED}$ it is returned to the scene. The state also sets the coarse sub-task label used to gate the choice of a new target: $\mathrm{SEARCHING}$, $\mathrm{LATCHED}$ and $\mathrm{CLOSING}$ map to *pick*, $\mathrm{HELD}$ to *place*, and $\mathrm{PLACED}$ to *home*.

---

## Supplementary: Descriptor Centering (offline analysis)

**Setup.** Recorded LIBERO-spatial episodes of the Panda (9 tasks × 3 seeds; every scene contains two identical black bowls, one of which is the target). For every policy request, the agentview patch features of the frozen $\pi_{0.5}$ were extracted, and the simulator segmentation, re-rendered at the image instant, gave the region of each object. A descriptor of the target was stored at its first valid request; at every later request, the object whose descriptor was most similar to it was taken as the re-identified target. Statistics of the dataset-level variants were fitted on four tasks and evaluated on the other five. Six descriptors were compared: raw; frame-mean centering (ours); dataset-mean centering [4]; dataset-mean centering with the top principal components removed [4]; per-dimension standardization [2]; and frame-mean centering with the top principal components removed.

**Findings.** At the layer used in Sec. 3.3, no variant re-identified the target significantly better than frame-mean centering, and centering itself did not significantly change top-1 accuracy over raw features. Centering widened the median margin between the target and the best competing object from about 0.003 to about 0.1, and raised the separability of the target from other objects (pooled AUROC 0.78 → 0.90). It did not raise the separability of the target from its identical twin. Most errors occurred after the target was lifted into the gripper, and most of them were won by other objects rather than by the twin. Full numbers, figures and the pre-registered protocol: `outputs/2026-11-13_identity_centering_offline/README.md`; figures copied to `paper/figures/supp_identity_centering/`.

---

## References

[1] K. Ethayarajh. How Contextual are Contextualized Word Representations? Comparing the Geometry of BERT, ELMo, and GPT-2 Embeddings. EMNLP 2019. arXiv:1909.00512.

[2] W. Timkey and M. van Schijndel. All Bark and No Bite: Rogue Dimensions in Transformer Language Models Obscure Representational Quality. EMNLP 2021. arXiv:2109.04404.

[3] M. Sun, X. Chen, J. Z. Kolter, and Z. Liu. Massive Activations in Large Language Models. COLM 2024. arXiv:2402.17762.

[4] J. Mu and P. Viswanath. All-but-the-Top: Simple and Effective Postprocessing for Word Representations. ICLR 2018. arXiv:1702.01417.

[5] J. Su, J. Cao, W. Liu, and Y. Ou. Whitening Sentence Representations for Better Semantics and Faster Retrieval. arXiv:2103.15316, 2021.

[6] T. Darcet, M. Oquab, J. Mairal, and P. Bojanowski. Vision Transformers Need Registers. ICLR 2024. arXiv:2309.16588.

> 확인 상태: 6편 모두 2026-11-13 웹 검색으로 제목 · 저자 · 학회 · arXiv 번호를 확인했다. [1] · [2]는 ACL Anthology (D19-1006, 2021.emnlp-main.372)도 확인했다. [4]는 일부 목록에 공저자 S. Bhat이 추가되어 있으나 arXiv · ICLR 페이지 기준으로 두 저자만 적었다. DOI와 페이지는 아직 확인하지 않았다.

---

## 자가 피드백 메모 (이 문서와 실제 구현의 차이, 열린 결정)

| # | 항목 | 이 문서 | 실제 구현 | 검토할 점 |
|---|---|---|---|---|
| 1 | 팔 전체 제약 (RB-Y1) | RB-Y1도 양팔 전체 + 손 | RB-Y1 서버 기본과 최종 구성은 손만 제약한다 (T27, 2026-09-28 사용자 판정). 양팔 모드(`--links arms`)는 그 전의 기본이었다 | RB-Y1에서 팔 전체 제약으로 최근 구성을 잰 기록이 없다 |
| 2 | 뺀 규칙 | LATCHED/CLOSING 손 행 해제, 닫는 중 손 행 제외, destination margin 0 | Panda pe123458에 켜져 있다 (`--grasp-zone-release`, `--closing-hand-exempt`, `--destination-margin-mm 0`) | 이 문서의 방법과 평가한 Panda 판이 다르다. 뺀 상태로 재면 grasp 직전 TrajOpt 반응이 달라질 수 있다 |
| 3 | 쥔 물체–로봇 충돌 | 서술 안 함 | 검사하지 않는다 (`--no-self-collision`) | 한계로 적을지 결정 |
| 4 | HMM 구현 범위 | 서버에서 filter와 두 행동 | offline replay(40 episode)만. 두 행동은 경보와 gate로만 채점했다 | 서버 구현과 closed loop가 없다 |
| 5 | Probe 출처 | layer $\ell$ value projection | SL6-B asset (layer 4, C 0.01, 873 요청). replay docstring의 학습 데이터 표기가 다르다 | 확인 필요 |
| 6 | 전이 행렬 | 구조만 서술 (left-to-right + approach 복귀) | replay는 손으로 정한 값을 썼고, placement → transport 전이도 있었다 | 값을 학습할지, 구조만 두고 균등하게 둘지 결정. 뺀 placement → transport는 다시 놓기를 표현하지 못한다 |
| 7 | 닫기 포기 조건 | filtering한 단계가 approach | replay는 probe 원값 $p_t(\text{approach})\ge0.7$, 2요청 연속 | 서술을 HMM 구조에 맞게 바꿨다. offline 재측정이 필요하다 |
| 8 | Destination 시점 | HELD ∧ 단계 ∈ {transport, placement} | replay에서 첫 결과를 본 뒤 추가한 gate | 고정한 규칙으로 다시 잴 것 |
| 9 | 단계 label 문턱 | supplement로 미룸 | 2 cm 상승, 5 cm 이동, destination box | supplement 표에 넣을지, 범용 정의만 둘지 결정 |
| 10 | Feature 용어 | "value projection at layer $\ell$" | `kv_L4` V cache | HSR5 $h_4$, ST1 $h_{10}$, 3.3 layer 8과 layer index 기준 통일 |
| 11 | 3.3 수치 | 크기 조건 · margin · 문턱을 일반 서술로 | 5 mm voxel, 10 mm 불연속, 20 node, 0.4 m, δ 0.05, 10번째 백분위수 | 3.3은 RB-Y1 IFG(10월) 구현이며 pe123458과 함께 동작한 적이 없다 |
| 12 | 다음 후보 | — | — | HMM 구조에 ST1의 layer-10 residual probe를 넣는 변형 |
| 13 | centering의 근거 (2026-11-13 offline) | 3.3에 인용과 "척도는 바뀌지만 순위는 거의 그대로" 서술을 추가 | Panda LIBERO 27 episode, GT mask, head camera. 원래 3.3 조건 (RB-Y1, 3 camera, graph 영역)과 다르다 | layer 8에서 V1 − V0 +0.033 [−0.027, +0.094]로 확인하지 못했다. 다른 변형도 V1보다 낫다고 확인하지 못했다. layer 12에서는 centering이 유의하게 낫고 (+0.071), layer 4에서는 V5가 낫다 (+0.174). layer 선택을 다시 볼 것. 같은 모양 물체는 feature로 갈리지 않으므로, 3.3의 "different 3D component" 조건이 핵심이다 |

# Action-query head 선택 — 본문 문안 초안 (2026-11-13)

> 작성 2026-11-13 11:5x KST. 사용자가 직접 반영할 문안이다. LaTeX 파일은 건드리지 않았다.
> `\proj{}` 안의 값은 실험(`outputs/2026-11-13_action_head_intent_selection/`) 결과로 채운다. 실험 전에는 주장하지 않는다.

## 0. 배치안 — 본문 Method에 반드시 넣을 것과 Supplement로 보낼 것 (2026-11-13 추가)

> 아래 A–E는 재료다. 실제로 반영할 때는 이 §0을 따른다.

### 0-1. Method (반드시 넣을 것: 3문장 + 식 1개)

```latex
\paragraph{Which attention we read.}
We read the attention of the action queries of the frozen policy to the image tokens, at the first
denoising step, the only one whose queries do not yet contain a partially generated action
(Supp.~\proj{S-step}). The (layer, head) unit and the pooling over action queries are selected once per
policy, without pixel labels, on calibration rollouts disjoint from evaluation. With $p_c$ the
end-effector position at which the gripper closes on the object it then carries in a successful rollout,
and $\Pi_{t,v}(p_c)$ its patch in view $v$ at an earlier policy call $t$, computed from proprioception and
camera calibration, each unit $u$ is scored by
\begin{equation}
 S(u)=\frac{1}{|\mathcal T|}\sum_{(t,v)\in\mathcal T}
 \log\Big(\frac{P}{|\mathcal N|}\sum_{p\in\mathcal N(\Pi_{t,v}(p_c))}A^{u}_{t,v}[p]\Big),
 \label{eq:headscore}
\end{equation}
where $A^{u}_{t,v}$ is the map normalized over the $P$ patches of the view, $\mathcal N$ the $3\times3$
neighbourhood, and $\mathcal T$ the views in which $p_c$ is visible; the best unit is kept. The log score
is strictly proper~\cite{gneiting2007scoring}, so a unit gains only by concentrating on where the policy
acts, which also separates identical objects.
```

- 이어지는 기존 문장 교체: `The selected unit scores image patches $a_p$.` (§A 참고)
- **(2026-11-13 22:0x 추가) forward pass 읽기.** Tab. 1 AG3S arm은 `-fwd` 판으로 돈다 (sdm-f6, 사용자 승인). 이 판은 attention을 policy가 action을 만드는 sampling 안에서 읽는다. 그러면 method에 아래 1문장을 쓸 수 있다.
  - 근거: README §10.5 B2. 765/765 call에서 action이 비트 단위로 같았고, attention 추가 비용은 call당 4.0 ms였다 (공유 GPU 중앙값).
  - **Tab. 1이 -fwd 판으로 측정된 뒤에만** 이 문장을 쓴다.

```latex
The map is taken from the policy's own sampling pass, so reading it leaves the action chunk unchanged
and adds \proj{4\,ms} per policy call, without a second forward pass.
```
- **공간이 남을 때만 1문장 추가** (KNOWS · Kang와의 차이):

```latex
Unlike selection by attention mass on labeled objects~\cite{park2026knows} or by spatial
entropy~\cite{kang2025fewheads}, this needs no labels and rewards concentration on the referent,
not concentration alone.
```

### 0-2. Experiments (implementation details에 1문장)

```latex
For $\pi_{0.5}$ the selected unit is layer~12, head~3 with the last action token (Supp.~\proj{S-sel}).
```

### 0-3. Supplement로 보낼 것

| 절 | 내용 | 재료 |
|---|---|---|
| **S-sel. 선택 절차 상세** | 후보 288개(18 × 8 × {last, mean}), 카메라 블록별 정규화, 보정 set(LIBERO task 0–3의 12 ep, 205 view; SafeLIBERO init 19–23, 342 view), 가려짐 규칙(관측 depth가 p_c보다 30 mm 넘게 앞이면 제외), log floor 1e-8 | README §3–4 |
| **S-step. denoising step 선택** | RB-Y1 예비 스윕(1,296 조합, step 1·5 동률, step 10 하락), 구조적 이유, π0.5 LIBERO 재확인 `\proj{}` | §A-1, §A-3 |
| **S-cmp. 다른 선택 규칙과 비교** | KNOWS · Kang을 쓰지 않은 이유(§B 문단 전체). 수치: 62% [56–69] vs GT 55%, 이어받은 L8H2 25%, Kang식 2%. 순위 상관 ρ 0.56, 독립 40 ep ρ 0.76에서도 1위, SafeLIBERO에서 같은 unit | §B, §C-1, README §8 |
| **S-cam. 카메라 쏠림** (선택 사항) | L8H2는 head 카메라 몫 1.9%, L12H3는 57.5%. 카메라별 식별률 | README §9.6, `ahs-camera-share` |
| **한계** | eval 15 ep(5 task × 3 seed, 서로 독립 아님). SSR은 L12H3로 재지 않음 | README §8.5 |

- 그림 후보: `ahs-identity-bars`(S-cmp), `ahs-rank-scatter`(S-cmp), `ahs-layer-head`(S-sel), `ahs-camera-share`(S-cam).
  - 사본은 `paper/figures/supp_action_head/`에 있다.

## A. 본문 (Sec. 3, "Attention seeds with conserved patch mass" 앞에 새 paragraph)

```latex
\paragraph{Which attention we read.}
We read the attention of the action queries of the frozen policy to the image tokens, at one
(layer, head) unit $u^\ast$ \proj{at the first denoising step, from the last action token}. Which unit
to read is fixed once per policy, before evaluation and without pixel labels, from what the attention
is used for: anticipating the object the policy is about to act on. On calibration rollouts of the
unmodified policy, let $p_c$ be the grasp center at the step where the gripper first closes in a
successful episode, and let $\Pi_{t,v}(p_c)$ be its image patch in view $v$ at an earlier policy call
$t$, obtained from proprioception and camera calibration alone. Each unit $u$ is scored by the
log-likelihood its attention map $A^{u}_{t,v}$, normalized over the $P$ patches of the view, assigns to
the neighborhood $\mathcal N$ of that patch, relative to a uniform map,
\begin{equation}
 S(u)=\frac{1}{|\mathcal T|}\sum_{(t,v)\in\mathcal T}
 \log\Big(\frac{P}{|\mathcal N|}\sum_{p\in\mathcal N(\Pi_{t,v}(p_c))}A^{u}_{t,v}[p]\Big),
 \label{eq:headscore}
\end{equation}
over the calls $\mathcal T$ before closure in which the point projects into the view, and the
highest-scoring unit is kept. The log score is strictly proper~\cite{gneiting2007scoring}: it rewards a
map that is concentrated on the grasped location and penalizes both diffuse maps and maps that are
confidently elsewhere. Because the reference is the instance the policy actually grasps, the criterion
separates identical objects, and it needs only episode success, proprioception, and calibration, so it
can be run unchanged on a real robot.
```

이어지는 기존 문장은 query가 바뀌므로 이렇게 고친다.

```latex
% 기존: A fixed noun-to-image attention head of the frozen VLA scores image patches $a_p$.
The selected unit scores image patches $a_p$.
```

### A-1. denoising step을 step 0으로 고정한 이유 (2026-11-13 추가)

**측정이 아닌 설계 근거:**
1. ~~시간~~ **(2026-11-13 철회)** "step 0은 첫 pass에서 나오니 빠르다"는 근거로 쓸 수 없다.
   - 구현(`pi05_attention.py` `_sample`)은 원하는 step과 관계없이 10 step을 모두 돈다. 일찍 끝내는 `break`가 없다.
   - 그러니 지금 구현에서는 어느 step을 읽어도 시간이 같다.
2. **복제본과 실행된 action의 불일치.** attention은 별도 복제본에서 읽는다. 그 복제본은 `noise_seed=0`으로 고정해서 돈다.
   - ~~서버가 실제로 실행한 action의 noise는 다시 만들 수 없다~~ **(2026-11-13 15:4x 정정)** 다시 만들 수 있다.
     - client가 episode 첫 call에 `policy_seed`를 보내고, 서버는 `SeededPolicy`로 RNG를 다시 놓는다. 이후 call마다 `split`으로 이어진다.
     - `AttentionSampler` docstring이 말하는 "복구할 수 없다"는 seed를 보내지 않는 실행에만 맞다.
     - 지금 서버는 이 noise를 쓰지 않고 `noise_seed=0`을 쓴다. 불일치는 **구현을 그렇게 정했기 때문**에 생긴다. 원리상 피할 수 없는 것이 아니다.
   - 그래서 뒤 step일수록 query에 복제본이 만든 sample이 섞인다. 그 sample은 실행된 action과 다를 수 있다. 예를 들어 똑같은 bowl 둘 중 다른 쪽으로 향할 수 있다.
   - Step 0은 아직 어떤 sample에도 의존하지 않는 유일한 step이다. query에는 초기 noise와 시간 embedding만 들어 있다.
   - 이것은 구조에서 나온 **추론**이다. step에 따른 차이나 seed 민감도는 측정하지 않았다.

**측정 근거 (약함):** 2026-09-04 RB-Y1 14D 스윕이 유일하다.
- step 0과 4의 결과가 같았다 (C-1 참고).
- π0.5 LIBERO에서 step별로 비교한 적은 없다.

**쓸 수 있는 문장 (안):**

```latex
We read the first denoising step, the only one whose action queries do not yet contain a partially
generated action; later steps would condition the read-out on a sample of our attention pass that need
not be the one the policy executed.
```

### A-2. step과 unit을 한 문단으로 쓰는 안 (2026-11-13 추가)

- **step은 고르지 않는다.** 10 step 가운데 step 0 하나로 고정한다.
- **고르는 것은 unit 하나다.** 후보는 18 layer × 8 head × {last, mean} = 288개다.
- **구현 메모:** attention 복제본은 10 step을 끝까지 돈다. 하지만 읽는 것은 step 0뿐이다. 구현이 그렇게 되어 있을 뿐, 선택 절차가 아니다.

```latex
The action expert produces an action chunk by integrating a learned flow over $K{=}10$ steps from
Gaussian noise. We read its attention at the first step, where the action queries carry only the noise
sample and the time embedding, before any action has been integrated. This step is fixed in advance;
what is selected is the (layer, head) unit and the pooling over action queries, by
Eq.~\eqref{eq:headscore}.
```

Supplement 문장은 §9 실험(`outputs/2026-11-13_action_head_intent_selection/README.md`) 결과에 따라 둘 중 하나로 고른다.

- **K1 통과, K2 불지지일 때:**

```latex
Reading later steps (4 or 9 of 10) does not improve target identification (\proj{x}\% vs.\ \proj{y}\% at
the first step), and \proj{8} of 8 noise seeds select the same unit. Even with the sample of the attention
pass matched to the chunk the policy sent, later steps do not separate identical objects better
(\proj{...}).
```

- **K2 지지일 때:**

```latex
% 2026-11-13 15:4x 정정: 이전 문장의 "the attention pass cannot reproduce the policy's noise draw"는 사실이 아니다.
% 서버 noise는 policy_seed로 재현할 수 있다 (README §9.7). K2가 지지되면 문장을 바꾸는 대신 attention pass에
% 서빙 noise를 넘기는 쪽을 검토한다.
Later steps separate identical objects better when the attention pass replays the noise of the executed
sample (\proj{...}).
```

### A-3. 선택 경위 전체: step → unit (2026-11-13 15:2x 추가, supplement용)

**근거와 수치의 출처**

- **1단계 — step 선택.** 2026-09-04 스윕에서 정했다 (`AG3S/ag3s/docs/archive/step-verification-20260904/step-01-attention.{md,json}`).
  - 조건: RB-Y1 14D 모델, prompt 1개, head 카메라 1대, 28 frame.
  - 후보: Euler step {0, 4, 9} × pooling {mean, first, last} × 18 × 8 = 1,296개.
  - 기준: peak-on-target.
  - 결과:

    | (step, pooling) | peak-on-target | target mass | lift |
    |---|---|---|---|
    | (0, last) | 1.000 | 0.141 | 92 |
    | (4, last) | 1.000 | 0.123 | 80 |
    | (4, mean) | 1.000 | 0.101 | 65 |
    | (0, mean) | 0.857 | — | — |
    | (9, last) | 0.821 | — | — |

  - 위 값은 모두 L8H2의 것이다.
- **2단계 — unit 선택.** 오늘 실험이다 (`outputs/2026-11-13_action_head_intent_selection/README.md` §8).
  - step 0으로 고정한 뒤 π0.5 LIBERO에서 288 unit을 Eq. (headscore)로 골랐다. 결과는 last:L12H3이다.
- **3단계 — π0.5 LIBERO 확인.** step {0, 4, 9}를 다시 재는 실험이다 (README §9). **아직 결과가 없다.** 아래 `\proj{}` 자리는 비워 둔다.

**왜 step 0인가 (문안에 넣을 이유는 셋)**

1. **측정.** 스윕에서 step 0과 step 4는 주 기준에서 동률이었다. target에 실린 질량은 step 0이 더 컸다. step 9는 낮아졌다.
2. **구조.** step 0의 action query에는 noise와 시간 embedding만 들어 있다. attention 복제본은 정책의 noise를 다시 만들 수 없다. 그래서 뒤 step의 attention은 정책이 실제로 낸 것과 다른 sample에 기대게 된다. step 0만 이 영향이 없다.
3. **확인.** π0.5 LIBERO의 step 0 · 4 · 9 비교 결과다. 실험 후 채운다.

```latex
\paragraph{Choice of denoising step and attention unit.}
The action expert integrates a flow over $K{=}10$ steps, so the attention of the action queries exists at
every step. We fixed the step first and then selected the unit. In a preliminary study on RB-Y1, the
robot of our real-world experiments (Sec.~\proj{real}), with $\pi_{0.5}$ fine-tuned for it and run in
simulation (one task, 28 frames), we swept the denoising step
($\{1,5,10\}$ of 10), the pooling over action queries, and all $18\times8$ (layer, head) units, 1{,}296
combinations, and scored how often the most-attended patch fell on the prompted object. The first and
fifth steps tied at every frame for the best unit (100\%), with more attention mass on the object at the
first step (0.141 vs.\ 0.123); at the last step the same unit dropped to 82\%. We therefore read the first
step. It is also the only step whose action queries carry no partially generated action, so it does not
depend on which sample the attention pass integrates. Re-measured on $\pi_{0.5}$ LIBERO with the noise
of the executed sample replayed, the first and fifth steps identify the target equally often (63\% vs.\
63\%), while at the last step identification drops (59\%) and the selected unit changes with the noise
seed (3 of 8 seeds select the same unit, against 7 of 8 at the first step); later steps do not separate
identical objects better.
% 2026-11-13 19:0x 실측 (README §9.9). 사전 판정 K1은 불통과였다: seed 0에서 step 5가 step 1보다 +1.9%p [+0.4, +3.5].
% 그래서 "the first step is best"라고 쓰지 않는다. 위 문장은 replay(실행된 noise) 기준이며 차이는 +0.1%p다. With the step fixed, we selected the unit for
$\pi_{0.5}$ by Eq.~\eqref{eq:headscore} over $18\times8$ units and two poolings, on 12 calibration
rollouts (205 visible pre-grasp views), which gives layer~12, head~3 with the last action token. On
LIBERO, re-reading the steps for $\pi_{0.5}$ \proj{confirms / does not confirm} this choice:
\proj{result of README §9}.
```

**쓸 때 주의할 것**

- **step 번호.** 문안에는 1부터 센 번호 {1, 5, 10}로 적었다. 코드의 0-based {0, 4, 9}와 같은 step이다. 둘 중 하나로 통일한다.
- **RB-Y1 이름.** 문안에 그대로 쓴다 (사용자 판정 2026-11-13: 실물 로봇 실험에 RB-Y1을 쓰므로).
  - 스윕 조건은 원 문서 기준이다: `pi05_rby1_atomic_lora` checkpoint, MuJoCo, `zed_left` 카메라.
  - 따라서 "fine-tuned for it, run in simulation"이 사실과 맞다.
  - `Sec.~\proj{real}`은 실물 실험 절이 생기면 그 label로 바꾼다.
- **동률을 가른 기준.** 1·2위는 주 기준에서 동률이었다. 순서는 target mass 순서와 같다. 원 문서에도 "동점은 이 그림이 보여주지 않는 지표로 갈린다"고 적혀 있다. 그러므로 "질량으로 갈렸다"는 표현은 순위 표에서 읽은 것이다.
- **마지막 `\proj{}` 문장.** README §9 결과가 나오기 전에는 빼거나 placeholder로 둔다.

## B. KNOWS · localization head 방식을 쓰지 않은 이유 (A 바로 뒤, 또는 Related Work)

```latex
Two selection rules exist for related settings. KNOWS~\cite{park2026knows} profiles a few episodes of
the evaluated suite under a ground-truth safety filter and keeps the head with the largest attention
mass on the ground-truth object of each phase; this requires object labels for every profiled step.
Localization heads~\cite{kang2025fewheads} are found without labels, by image-attention sum and
spatial entropy, for the text query of a referring expression; the criterion rewards concentration,
not concentration on the referent, so a head that sharply attends to a distractor scores as well as
one on the target. For action queries there is no referring expression whose referent could be
checked: the referent is defined by what the policy does, and Eq.~\eqref{eq:headscore} takes it from
there.
```

한국어 요지:
- **KNOWS:** profiling할 때 단계마다 정답 물체 label이 필요하고, 평가하는 suite의 episode로 고른다.
  - 원문 §3.4: SPATIAL I의 4 episode, GT ellipsoid filter, 단계에 맞는 물체에 실린 attention 질량.
- **Kang et al.:** label은 없다. 하지만 "한 곳에 모이는가"만 보고 그곳이 지시 대상인지는 보지 않는다.
  - 이 방법은 referring expression의 text query를 위한 것이다. action query에는 확인할 referent 문장이 없다.
- **우리:** label 없이 고른다는 장점은 그대로 둔다. 기준점은 정책이 실제로 쥔 instance로 정한다.

## C. Experiments 문장 (04_experiments.tex:28 교체안)

```latex
\sys\ reads the attention of the action queries from \proj{layer~$\ell^\ast$, head~$h^\ast$} of
$\pi_{0.5}$, selected by Eq.~\eqref{eq:headscore} on \proj{calibration rollouts disjoint from every
reported episode}, and the identity features from \proj{prefix layer~8}; ...
```

### C-1. 실험 결과로 채운 값 (2026-11-13 12:20, `outputs/2026-11-13_action_head_intent_selection/README.md` §8)

- 고른 unit: **layer 12, head 3, 마지막 action token, denoise step 0** (`last:L12H3`).
  - LIBERO cal과 SafeLIBERO cal(라벨 없음, 정책 수정 없음)에서 같은 unit이 나왔다.
- 위 A의 `\proj{at the first denoising step, from the last action token}`은 사실과 맞다. 다만 두 부분의 성격이 다르다 (2026-11-13 정정).
  - **last action token:** 고른 값이다. last와 mean 두 집계가 후보에 있었다.
  - **first denoising step:** 고른 값이 아니라 고정한 값이다. 이번 추출은 step 0만 했다.
  - step 0은 V11AB `attention_policy._DENOISE_STEP = 0`에서 이어받았다.
  - 그 근거는 2026-09-04 RB-Y1 14D 스윕(`AG3S/ag3s/docs/archive/step-verification-20260904/step-01-attention.json`)이다.
    - 범위: prompt 1개, 채점 frame 28개, Euler step {0, 4, 9}.
    - 결과: L8H2의 peak-on-target이 step 0과 4에서 모두 1.000이었다. step 0은 target mass(0.141 대 0.123)로만 앞섰다.
  - 그러므로 본문에는 "선택했다"가 아니라 "읽는다(고정)"로 쓴다. 고정한 이유는 아래 A-1과 같다.
- C의 `\proj{layer~$\ell^\ast$, head~$h^\ast$}` → `layer~12, head~3`.

Supplement 민감도 문장 (04_experiments.tex:163의 `\proj` 부분 교체안). 처음 초안의 "다음 순위 unit들도 비슷하다"는 **사실이 아니어서** 뺐다.
- R4 2위가 지금 쓰는 L8H2(점수 2.37 대 2.53)다.
- 그런데 held-out 식별은 0.25로, 1위 L12H3의 0.62보다 크게 낮다.

```latex
On held-out LIBERO episodes the selected unit puts its peak on the target in 62\% of pre-grasp views
(95\% CI 56--69), against 55\% for the unit chosen with ground-truth masks and 25\% for the unit we had
inherited from earlier work; a label-free concentration criterion~\cite{kang2025fewheads} selects a unit
at 2\%. Over all 288 units the label-free score is rank-correlated with ground-truth identification
(Spearman $\rho=0.56$), and on 40 independent episodes with ground-truth target masses it ranks the same
unit first ($\rho=0.76$; supplement, Tab.~Sx). Selection on unlabeled SafeLIBERO rollouts returns the
same unit.
```

- 이 수치는 15 held-out episode(5 task × 3 seed, 서로 독립 아님)의 결과다. 본문에 쓴다면 supplement에 이 한계를 함께 적어야 한다.
- **아직 없는 것:** 지금 Tab. 1은 L8H2로 돌고 있다. "L12H3을 쓰면 SSR이 오른다"는 주장은 측정이 없다.
- **(참고, 추정)** KNOWS 원문 §3.4가 π0.5에서 고른 head도 "layer 12, head 3"이다. 번호 체계가 같다면 같은 unit이다.
  - 이것을 본문에 쓰려면 KNOWS 코드나 원문에서 0-based 여부와 action query 집계 방식을 먼저 확인해야 한다.

## D. references.bib에 더할 항목

`park2026knows` 와 `kang2025fewheads` 는 이미 있다. 새로 하나를 더한다.

```bibtex
@article{gneiting2007scoring,
  author  = {Tilmann Gneiting and Adrian E. Raftery},
  title   = {Strictly Proper Scoring Rules, Prediction, and Estimation},
  journal = {Journal of the American Statistical Association},
  volume  = {102},
  number  = {477},
  pages   = {359--378},
  year    = {2007},
  doi     = {10.1198/016214506000001437}
}
```

- 서지 확인 (2026-11-13, 웹 검색): 저자 · 제목 · JASA 102(477):359–378 (2007) · DOI 10.1198/016214506000001437 이 Scilit · MaRDI · Heidelberg 도서관 기록과 일치한다.
- KNOWS · Kang et al. 설명은 원문 PDF(`/mnt/dev/AG3S_VLA_amrc/papers/`) §3.3–3.4 · §4.1–4.2를 읽고 썼다.

## E. 반영 전에 맞출 것 (현재 원고의 불일치)

| 위치 | 지금 적힌 것 | 실제 |
|---|---|---|
| 초록 | attention of the action queries | — (고정) |
| `sections/03_method.tex:37` | noun-to-image attention head | 초록과 다름 |
| `sections/04_experiments.tex:12` | noun attention prefix layer 10, head 7 | 초록과 다름 |
| `exp_section/04_experiments.tex:28` | noun attention layer 8, head 6 | 초록과 다름 |
| `supplementary.tex:24` | prefix layer 10, head 7 | 초록과 다름 |
| 지금 Tab. 1 queue (`-gh156`, `-gh156a`) | `--attention-source` 없음 → 서버 기본 `action:last:L8H2` | 예전 RB-Y1 14D 모델에서 이어받은 cell. Eq. (headscore)로 고른 것이 아님 |

- **실험 결과 (12:20): 고른 unit은 L12H3이고, L8H2와 다르다.** 따라서 아래 (i) / (ii) 중 하나를 골라야 한다.
- 실험에서 고른 unit이 L8H2와 **같으면** A–C를 그대로 쓰면 된다. 지금 Tab. 1 결과도 그대로 쓸 수 있다.
- **다르면** 두 가지 중 하나를 골라야 한다.
  - (i) 고른 unit으로 Tab. 1의 AG3S 행을 다시 돈다.
  - (ii) L8H2를 쓰고, 논문에는 "고정한 unit이 Eq. (headscore) 기준 k위"라고 사실대로 적는다.
  - "선택했다"고 쓰려면 (i)이어야 한다.

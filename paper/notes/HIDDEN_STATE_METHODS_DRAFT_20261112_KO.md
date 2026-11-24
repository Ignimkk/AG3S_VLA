# Hidden-state Methods (방법론 초안, 국문판, 내부용)

> 영문판 `HIDDEN_STATE_METHODS_DRAFT_20261112.md` (개정 3)의 국문판이다. 내용은 같고, 기술 용어는 English로 둔다.
> 자가 피드백과 다음 연구용이며 제출용이 아니다 (2026-11-13).
> 개정 3: RB-Y1 · Panda 공통 서술, 상황에 맞춘 규칙과 고정 수치를 뺐다. Grasp state 상세는 Supplementary 절로 옮겼다.

---

## 3.1 팔 전체 제약 모델

**제약 대상.** Clearance 제약은 손만이 아니라 결정 변수가 움직이는 모든 link에 건다. 한 팔인 Panda와 두 팔인 RB-Y1에 같은 규칙을 쓴다. Base, 바퀴, 몸통처럼 어떤 결정 변수도 움직이지 않는 link는 뺀다. 질의 집합은 세 부분이다.

- **팔 link** $\mathcal L_{\mathrm{arm}}$: 구동되는 각 팔의 모든 link. Collision sphere로 근사한다.
- **Contact link** $\mathcal L_{\mathrm c}$: 각 손의 손바닥과 손가락. 손의 collision mesh를 덮되 열린 손가락 사이의 파지 면은 뺀다. 그래서 쥔 물체가 차지할 공간에는 sphere가 없다.
- **Attached object** $\mathcal A_t$: 물체가 손에 attach되면 관측 표면을 덮는 sphere들이 그 손과 함께 움직인다.

중심 $c_i(q)$, 반지름 $r_i$, margin $\mu_{i,t}$인 질의 sphere $i$에 대해 waypoint $k$의 제약은 다음과 같다.

$$
h_{ik}(q_k)=\delta_{i,t}\big(c_i(q_k)\big)-r_i-\mu_{i,t}\ \ge\ 0 .
$$

**쥠에 따라 바뀌는 행.** 팔 link 행은 완화하지 않는다. 팔 link는 target을 포함한 전체 scene field를 늘 그대로 읽는다. 손이 물체를 쥔 동안($z_t=\mathrm{HELD}$, 3.2절) 일반 규칙 두 개를 적용한다.

1. **손은 자신이 쥔 것과 충돌하지 않는다.** 그 손의 contact link 행 가운데 가장 가까운 표면이 쥔 물체인 행을 뺀다.
2. **쥔 물체는 자기 아래에 있는 것 위에 놓일 수 있다.** Attached sphere의 행은 가장 가까운 표면이 물체 아래, 물체의 footprint 안에 있을 때 해제한다. $\hat g$를 sphere 중심 $p$에서의 거리장 단위 gradient, $s=p-\delta(p)\,\hat g$를 가장 가까운 표면점이라 하면 조건은
   $$
   \hat g_z\ \ge\ \cos\alpha\quad\land\quad s_{xy}\in\mathcal F_t
   $$
   이다. $\alpha$는 아래 방향 원뿔의 반각이고, $\mathcal F_t$는 같은 waypoint에서 attached sphere들의 xy footprint다. 물체의 옆이나 위에 있는 표면은 margin을 그대로 받고, 로봇 행은 바뀌지 않는다.

손과 아직 쥐지 않은 target의 접촉은 이 모델이 아니라 본 방법의 target exemption이 다룬다.

---

## 3.2 단계 추정: 정책 내부 표현을 grasp state와 대조하기

정책의 내부 표현을 gripper의 grasp state와 대조하면 조작 단계가 나온다. 두 출처는 분리해 둔다. Probe는 정책에서 단계를 읽고, state machine은 gripper에서 쥠 여부를 읽는다. 둘은 hidden Markov model(HMM) 안에서 확률 수준으로만 합쳐진다.

**단계.** 작업을 target 물체의 상태로 정의한 다섯 단계로 나눈다.

$$
\mathcal S=\{\text{approach},\ \text{grasp},\ \text{lift},\ \text{transport},\ \text{placement}\}.
$$

| 단계 | 뜻 |
|---|---|
| approach | 손이 target에 닿아 있지 않다 (쥐기 전, 실패한 닫기 뒤, 떨어뜨린 뒤) |
| grasp | 손가락이 target에 닫히는 중이고, target은 아직 받침면 위에 있다 |
| lift | target을 쥐었고 받침면에서 떨어졌다 |
| transport | target을 쥔 채 destination 쪽으로 옮기는 중이다 |
| placement | target이 destination 위에 있다 (쥐고 있거나 막 놓음) |

학습 label은 simulator의 접촉과 물체 자세로 계산한다. 문턱값은 supplementary material에 둔다.

**정책 read-out.** Probe는 frozen VLA의 prefix pass가 중간 layer $\ell$에서 이미 계산하는 value projection을 읽는다. $h^{(\ell)}_{k,t}$를 prefix token $k$가 layer $\ell$로 들어가는 hidden state라 하면 value vector는

$$
v_{k,t}=W_V^{(\ell)\top}\operatorname{RMSNorm}\big(h^{(\ell)}_{k,t}\big)
$$

이고, 정규화된 hidden state의 고정 선형 사상이다. 모델에 key–value head가 여럿이면 그 value를 이어 붙인다. Feature는 유효한 text token $\mathcal T_t$의 평균과 image token $\mathcal I$의 평균을 이어 붙인 것이다.

$$
f_t=\Big[\tfrac{1}{|\mathcal T_t|}\textstyle\sum_{k\in\mathcal T_t}v_{k,t}\ ;\ \tfrac{1}{|\mathcal I|}\textstyle\sum_{k\in\mathcal I}v_{k,t}\Big].
$$

표준화한 multinomial logistic regression이 단계 posterior를 낸다.

$$
p_t=\operatorname{softmax}\!\big(W(f_t-\mu_f)/\sigma_f+b\big).
$$

$f_t$가 정규화된 hidden state에 대해 선형이므로, $p_t$는 hidden state에 대한 rank가 제한된 선형 read-out이며 추가 forward pass가 필요 없다. Development episode로 학습하는 것은 정규화와 분류기뿐이고, VLA는 고정된 채로 둔다.

**Grasp state.** 이와 별개로 state machine
$z_t\in\{\mathrm{SEARCHING},\mathrm{LATCHED},\mathrm{CLOSING},\mathrm{HELD},\mathrm{PLACED}\}$
를 gripper feedback만으로 진행시킨다 (supplementary material). Probe는 $z_t$를 보지 않고, $z_t$도 $p_t$를 보지 않는다.

**HMM filter.** 요청 $t$의 관측을 $(f_t, z_t)$ 쌍으로 두는 HMM으로 단계를 filtering한다.

$$
b_t(s)\ \propto\ p_t(s)\;E\big(z_t\mid s\big)\sum_{s'\in\mathcal S}T_{s's}\,b_{t-1}(s'),\qquad
\hat s_t=\arg\max_{s}b_t(s),\qquad b_0=\mathbf e_{\text{approach}} .
$$

- **Emission.** $E(z\mid s)$는 development episode에서 세어 추정하고, add-one smoothing을 쓴다. Probe 출력이 없으면 $p_t$를 균등 분포로 둔다.
- **전이.** $T$는 left-to-right 구조다. 각 단계는 유지되거나 다음 단계로 넘어가고, 이후 어느 단계에서든 approach로 돌아갈 수 있다(실패하거나 놓친 쥠). 그 밖의 전이는 확률이 0이다.

유지 전이는 probe가 한 요청만 튀는 것을 눌러 준다. 매 요청이 로봇을 움직이는 상황에서는 이 튐의 비용이 크다.

**불일치에 대한 행동.** Filtering한 단계는 형상을 attach하거나 detach하지 않는다. 두 출처가 어긋날 때만, 그리고 신중한 방향으로만 행동한다.

1. **실패한 닫기.** Gripper는 아직 닫는 중($z_t=\mathrm{CLOSING}$)인데 filtering한 단계가 approach로 돌아갔다면, 그 닫기 시도를 포기한다. 이 닫기에서는 attach가 일어날 수 없다.
2. **Destination 시점.** 물체를 쥐고 있고 filtering한 단계가 transport나 placement일 때만 destination을 등록한다.

---

## 3.3 3D 표면 영역 위의 hidden-state identity memory

**3D 후보 영역.** 프레임마다 robot을 지운 depth를 robot frame으로 올려 voxelize한다. Edge는 depth가 연속인 이웃 voxel 사이에만 잇고, 받침 평면은 뺀다. 후보 $\mathcal C_t$는 이 graph의 connected component 가운데 크기가 잡을 수 있는 물체와 맞는 것들이다. 맞닿아 있고 겉보기가 비슷한 두 물체도 표면 사이에 depth 불연속이 있으면 서로 다른 후보가 된다. 기준 표면 $\mathcal T_t^0$는 같은 graph 위에서 noun-attention seed와 graph membership으로 얻는다.

**Centering한 hidden-state 영역 descriptor.** $h_{p,t}$를 중간 layer에서 image patch $p$의 residual-stream feature라 하자. Transformer 표현은 anisotropic하다 [1]. 소수의 지배적인 차원과 모든 token이 공유하는 큰 공통 성분 [2, 3, 6] 때문에, cosine으로 재면 장면의 모든 영역이 서로 거의 똑같이 닮아 보인다. [4]의 후처리를 따라 (참고: [5]), 프레임의 image token 평균을 빼서 공통 성분을 제거한다.

$$
\hat u_{p,t}=\frac{h_{p,t}}{\|h_{p,t}\|},\quad
\tilde u_{p,t}=\operatorname{norm}\!\Big(\hat u_{p,t}-\tfrac{1}{|\mathcal I|}\textstyle\sum_q\hat u_{q,t}\Big),\quad
g_t(R)=\operatorname{norm}\!\Big(\textstyle\sum_p N_{p}(R)\,\tilde u_{p,t}\Big),
$$

여기서 $N_p(R)$는 영역 $R$의 pixel 가운데 patch $p$에 들어가는 수다. Centering은 유사도의 순위보다 척도를 바꾼다. Target과 다른 물체 사이에 고정 문턱이 쓸 수 있는 간격을 만들어 주지만(아래 일관성 경보), 똑같이 생긴 물체 instance는 가르지 못한다. 그런 물체는 descriptor가 아니라 3D component로만 구분한다 (supplementary material).

**시공간 memory.** Episode마다 인과적 memory 두 개를 둔다.

- 기준 $g_\star=g_{t_0}(\mathcal T^0_{t_0})$: 첫 유효 선택에서 쓴다.
- Chain memory $g^{\mathrm{chain}}_{t}$: 매 프레임 그 프레임의 최종 영역으로 덮어쓴다.

**Identity 재연결.** $R^\star_t=\arg\max_{R\in\mathcal C_t}g_t(R)^\top g_\star$라 하자. $R^\star_t$가 기준 영역과 다른 3D component에 있고 margin $\delta$만큼 이길 때만 선택을 바꾼다.

$$
\operatorname{comp}(R_t^\star)\neq\operatorname{comp}(\mathcal T_t^0)\ \land\ 
g_t(R_t^\star)^\top g_\star-g_t(\mathcal T_t^0)^\top g_\star\ge\delta .
$$

전환은 관측된 3D 영역 중에서 고르는 것이며, 경계를 다시 긋지는 않는다.

**일관성 경보.** Chain 점수는 $c_t=g_t(\mathcal T_t)^\top g^{\mathrm{chain}}_{t-1}$이다. $c_t$가 development episode에서 정한 문턱 아래로 떨어지면 영역은 계속 추적하지만, 그 영역에 새 target exemption을 주지 않는다. Memory가 없으면 일치가 아니라 판단 불가로 본다. 물체를 쥔 동안에는 경보를 적용하지 않는다. Memory는 identity만 저장하며, 보이지 않거나 오래된 형상을 지울 권한을 주지 않는다.

---

## Supplementary: Grasp State

Grasp state $z_t$는 손마다 하나씩 두는 state machine이며, gripper feedback만으로 진행한다.

| 출발 | 도착 | 증거 |
|---|---|---|
| $\mathrm{SEARCHING}$ | $\mathrm{LATCHED}$ | 연속 요청에서 같은 target이 선택됨 |
| $\mathrm{LATCHED}$ | $\mathrm{CLOSING}$ | close 명령이 실제로 실행됨 |
| $\mathrm{CLOSING}$ | $\mathrm{HELD}$ | 측정 개도가 명령 개도보다 위에서 멈춤 (손가락이 물체에 막힘), 그리고 grasp link가 target에 닿을 거리 안에 있음 |
| $\mathrm{CLOSING}$ | $\mathrm{LATCHED}$ | 명령이나 측정 개도가 다시 열림 (시도 포기) |
| $\mathrm{HELD}$ | $\mathrm{PLACED}$ | gripper가 다시 열림 |

$\mathrm{HELD}$가 되면 target 형상을 손에 attach하고, $\mathrm{PLACED}$가 되면 scene으로 돌려놓는다. 이 상태는 새 target 선택을 gate하는 큰 단위 sub-task label도 정한다: $\mathrm{SEARCHING}$, $\mathrm{LATCHED}$, $\mathrm{CLOSING}$ → *pick*, $\mathrm{HELD}$ → *place*, $\mathrm{PLACED}$ → *home*.

---

## Supplementary: Descriptor centering (offline 분석)

**설정.** Panda로 기록한 LIBERO-spatial episode(9 task × seed 3)를 썼다. 모든 장면에 똑같이 생긴 검은 그릇이 두 개 있고, 그중 하나가 target이다.
- 요청마다 frozen $\pi_{0.5}$의 agentview patch feature를 꺼냈다.
- 물체 영역은 image 시점으로 다시 렌더한 simulator segmentation으로 정했다.
- Target descriptor를 처음 유효한 요청에서 저장하고, 이후 요청마다 그것과 가장 닮은 물체를 재식별 결과로 삼았다.
- 데이터 수준 변형의 통계는 4개 task에서 맞추고, 나머지 5개 task에서 평가했다.

비교한 descriptor는 6개다: raw, 프레임 평균 centering(우리 방법), 데이터 평균 centering [4], 데이터 평균 centering + 상위 주성분 제거 [4], 차원별 표준화 [2], 프레임 평균 centering + 상위 주성분 제거.

**결과.**
- 3.3에서 쓰는 layer에서 프레임 평균 centering보다 유의하게 잘 재식별한 변형은 없었다. Centering 자체도 raw 대비 top-1 정확도를 유의하게 바꾸지 않았다.
- Centering은 target과 가장 가까운 경쟁 물체 사이 margin의 중앙값을 약 0.003에서 약 0.1로 넓혔다. Target과 다른 물체의 분리도도 올렸다 (풀링 AUROC 0.78 → 0.90).
- 그러나 target과 똑같이 생긴 그릇 사이의 분리도는 올리지 않았다.
- 오류는 대부분 target을 gripper로 들어 올린 뒤에 났고, 그중 대부분은 같은 모양 그릇이 아니라 다른 물체가 이긴 경우였다.

전체 수치, 그림, 사전 고정 프로토콜은 `outputs/2026-11-13_identity_centering_offline/README.md`에 있고, 그림은 `paper/figures/supp_identity_centering/`에 복사해 두었다.

---

## 참고문헌

[1] K. Ethayarajh. How Contextual are Contextualized Word Representations? Comparing the Geometry of BERT, ELMo, and GPT-2 Embeddings. EMNLP 2019. arXiv:1909.00512.

[2] W. Timkey and M. van Schijndel. All Bark and No Bite: Rogue Dimensions in Transformer Language Models Obscure Representational Quality. EMNLP 2021. arXiv:2109.04404.

[3] M. Sun, X. Chen, J. Z. Kolter, and Z. Liu. Massive Activations in Large Language Models. COLM 2024. arXiv:2402.17762.

[4] J. Mu and P. Viswanath. All-but-the-Top: Simple and Effective Postprocessing for Word Representations. ICLR 2018. arXiv:1702.01417.

[5] J. Su, J. Cao, W. Liu, and Y. Ou. Whitening Sentence Representations for Better Semantics and Faster Retrieval. arXiv:2103.15316, 2021.

[6] T. Darcet, M. Oquab, J. Mairal, and P. Bojanowski. Vision Transformers Need Registers. ICLR 2024. arXiv:2309.16588.

> 확인 상태: 6편 모두 2026-11-13 웹 검색으로 제목 · 저자 · 학회 · arXiv 번호를 확인했다. DOI와 페이지는 아직 확인하지 않았다.

---

## 자가 피드백 메모 (요점)

12개 항목의 상세는 영문판 끝에 있다.

| # | 항목 | 요점 |
|---|---|---|
| 1 | RB-Y1 팔 전체 제약 | RB-Y1 서버 기본과 최종 구성은 손만 제약한다. 팔 전체로 최근 구성을 잰 기록이 없다 |
| 2 | 뺀 규칙 | LATCHED/CLOSING 손 행 해제, 닫는 중 손 행 제외, destination margin 0은 Panda pe123458에 켜져 있다. 문서의 방법과 평가한 판이 다르다 |
| 3 | 쥔 물체–로봇 충돌 | 검사하지 않는다. 한계로 적을지 결정 |
| 4 | HMM 구현 범위 | offline replay만 있다. 서버 구현과 closed loop가 없다 |
| 5 | Probe 출처 | SL6-B asset과 replay docstring의 학습 데이터 표기가 다르다 |
| 6 | 전이 행렬 | 구조만 서술했다. 뺀 placement → transport 전이는 다시 놓기를 표현하지 못한다 |
| 7 | 닫기 포기 조건 | probe 원값 대신 filtering한 단계로 바꿨다. offline 재측정 필요 |
| 8 | Destination 시점 | 첫 replay 뒤 추가한 gate다. 고정 규칙으로 다시 잴 것 |
| 9 | 단계 label 문턱 | supplement로 미뤘다 (2 cm, 5 cm, destination box) |
| 10 | Feature 용어 | layer index 기준 통일 |
| 11 | 3.3 수치 | 일반 서술로 바꿨다. 3.3은 RB-Y1 IFG(10월) 구현이다 |
| 12 | 다음 후보 | HMM 구조 + ST1 layer-10 residual probe |
| 13 | centering 근거 (offline) | layer 8에서 centering 효과(+0.033 [−0.027, +0.094])도, 다른 변형의 우위도 확인하지 못했다. 바뀌는 것은 척도(margin, AUROC)다. 같은 모양 물체는 feature로 갈리지 않으므로 3D component 조건이 핵심이다. layer 12에서는 centering이 유의하게 낫고, layer 4에서는 V5가 낫다. layer 선택을 다시 볼 것 |

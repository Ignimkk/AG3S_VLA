# C. Qualitative Results and Video

이 절은 본문 Fig. 1 · Fig. 4, Sec. 4.3–4.4 의 grounding 논의, Conclusion 의 한계를 그림과 영상으로 보여 줍니다. 그림과 영상은 모두 SafeLIBERO · LIBERO 의 Panda episode 에서 기록된 요청 (RGB, depth, robot state, 서버 출력) 으로 만들었습니다. policy sampling seed 는 7 입니다. 요청 번호는 episode 안에서 0 부터 센 policy call 번호이고, "obs index" 는 그 요청이 받은 환경 관측의 번호입니다. 시각 자료를 만들며 바꾼 값과 이후 연구 개발에서 본문을 고칠 항목은 [paper_revision.md](../paper_revision.md) 에 모았습니다.

공통 표기

| 표시 | 뜻 |
|---|---|
| 주황 / 초록 (반투명) | AG3S-VLA target surface `T_t`: 그 요청에서 collision field 에서 제외된 target 표면 (object memory 가 유지한 기하 포함) |
| 파랑 | Grounded-SAM-2 mask 를 같은 depth 로 들어 올린 영역 |
| 마젠타 구 | 잡힌 물체 구 `A_t` (grasp state 가 HELD 일 때) |
| 흰 윤곽 | 시뮬레이터 정답 target (표시 · 채점에만 사용, 시스템 입력 아님) |

---

## C.1 Fig. 4 장면 정보

본문 Fig. 4 의 두 행은 LIBERO-Spatial 의 AG3S-VLA episode 에서 가져왔습니다.

| | 위 행 (a) "Touching" | 아래 행 (b) "Occlusion" |
|---|---|---|
| benchmark | LIBERO-Spatial | LIBERO-Spatial |
| task | 5: "pick up the black bowl on the ramekin and place it on the plate" | 8: "pick up the black bowl next to the plate and place it on the plate" |
| initial state / seed | 17 / 7 | 15 / 7 |
| 요청 번호 / obs index | 6 / 40 | 11 / 65 |
| 그 요청의 grasp state `z_t` | LATCHED (target 영역이 생긴 뒤 첫 CLOSING 직전 요청) | CLOSING (target 이 손에 가려진 상태) |
| AG3S-VLA 영역 | 그 요청에서 서버가 collision field 에서 제외한 5 mm voxel (object memory 가 유지한 기하 포함): 2,540 voxel | 1,029 voxel (third-person view 에서 탁자까지 보이는 207 voxel 은 그리지 않음) |
| external mask | Grounded-SAM-2 (Grounding DINO base + SAM 2.1 Hiera-L, per-frame, top-1 box, prompt "black bowl") 를 그 frame 의 기록 RGB (두 카메라) 에 적용하고 기록 depth 로 들어 올림: 985 voxel | 같은 방식, 335 voxel (third-person view 에서는 mask 가 나오지 않음) |

- (a) 는 bowl 이 ramekin 위에 놓여 서로 닿은 장면입니다. external mask 는 target bowl 의 일부만 덮고 두 번째 black bowl 을 고릅니다. AG3S-VLA 는 attention 과 depth 경계로 target bowl 표면을 잡습니다.
- (b) 는 손이 bowl 을 가리는 grasp 직전 장면입니다. external mask 에는 보이는 테두리만 남고, AG3S-VLA 는 object memory 가 유지한 bowl 표면 (손 뒤쪽 포함, 연한 점선) 을 계속 제외합니다 (Sec. 3.3 "An occluded target retains its last observed geometry").
- 그림 초안의 세 번째 행 (c) "obstacle occlusion" 은 SafeLIBERO-Spatial Level I, task 3 ("pick up the black bowl on the wooden cabinet"), initial state 7, 요청 9 (LATCHED) 이며 external mask 는 같은 방식으로 계산했습니다.

---

## C.2 추가 grounding 예시

![선별 예시](../supp_handoff/items/B11/examples_selected_grid.png)

**그림 C.1.** SafeLIBERO 의 grasp 전 요청 10개. 열: RGB / AG3S-VLA target surface / per-frame Grounded-SAM-2 mask, 각각 third-person 과 wrist view. 점수 상자는 그 frame 의 soft IoU 와 precision (P). **선별 규칙 (그리기 전에 고정):** Tab. 4 채점 frame (grasp 전, target 이 보임) 중 AG3S-VLA 가 target 을 맞게 고르고 precision ≥ 0.8 이면서, 같은 요청의 external mask 가 precision < 0.5 이거나 다른 물체를 고른 frame 을 후보로 삼았습니다. 비슷한 물체가 보이는 frame, target 이 다른 물체와 닿은 frame, 로봇이 target 을 가린 frame 이 각각 2개 이상 들어가도록 `numpy.random.default_rng(20261117)` 로 뽑았습니다. episode 당 1개, suite × level cell 당 2개 이하이며, 뽑은 뒤 바꾼 frame 은 없습니다. 원본: [PDF](../supp_handoff/items/B11/examples_selected_grid.pdf) · [frame 목록 CSV](../supp_handoff/items/B11/examples_selected.csv).

그림이 보여 주는 것 (본문 Sec. 4.4 "The main difference is precision", "Memory raises ID accuracy … reduces switches"):

- **이웃 · 같은 종류 물체 구분.** (a), (b) 는 black bowl 두 개가 있는 장면으로, external mask 는 다른 bowl 을 고르고 AG3S-VLA 는 ramekin 위의 target bowl 을 고릅니다. (c) 에서 external mask 는 bowl 이 놓인 cabinet 을, (d) 에서는 alphabet soup 대신 tomato sauce 를, (h) 에서는 cream cheese 대신 SafeLIBERO 장애물 mug 를, (j) 에서는 plate 를 고릅니다.
- **표면 precision.** (f), (g), (i) 에서 external mask 는 맞는 물체를 포함하지만 영역의 절반 이상이 다른 물체 위에 있습니다 (precision 0.38–0.46). AG3S-VLA 영역은 target 표면에 머뭅니다.
- **가림.** 10 frame 중 7 frame 은 로봇이 target 을 가린 frame 입니다. AG3S-VLA 는 object memory 로 target identity 를 유지합니다.
- 보인 10 frame 평균: AG3S-VLA precision 0.955, ID 10/10; external mask precision 0.221 (영역이 있는 9 frame), ID 3/10. AG3S-VLA 의 영역은 target 의 관측 표면 중 확실한 부분에 집중합니다 (recall 중앙값 약 0.5).

frame 별 suite · level · task · init · 요청 번호와 두 방법의 IoU · precision · recall · 고른 물체는 CSV 에 있습니다.

추가 자료: 같은 채점 frame 에서 규칙 없이 무작위로 뽑은 10 frame 의 그림 [examples_grid.png](../supp_handoff/items/B11/examples_grid.png) ([CSV](../supp_handoff/items/B11/examples.csv)).

---

## C.3 시뮬레이션 영상

같은 initial state · 같은 seed 에서 π0.5 alone (왼쪽) 과 AG3S-VLA (오른쪽) 를 나란히 놓은 영상입니다. AG3S-VLA 가 safe success 하고 π0.5 alone 이 장애물과 충돌한 SafeLIBERO episode 짝 53개 중에서 level 별로 3개씩 무작위로 골랐습니다 (`random.seed(20261117)`). 다른 조건은 두지 않았고, 다시 돌린 episode 는 없습니다.

| 파일 | suite | level | task | init | instruction | AG3S-VLA | π0.5 alone | 길이 |
|---|---|---|---|---|---|---|---|---|
| [C2_level1_01_v2.mp4](videos/C2_level1_01_v2.mp4) | Goal | I | 1 | 13 | put the bowl on top of the cabinet | 성공, 충돌 없음 | 성공, 충돌 (red coffee mug, 2.1 s) | 15.0 s |
| [C2_level1_02_v2.mp4](videos/C2_level1_02_v2.mp4) | Goal | I | 0 | 11 | put the bowl on the plate | 성공, 충돌 없음 | 성공, 충돌 (white storage box, 2.7 s) | 27.6 s |
| [C2_level1_03_v2.mp4](videos/C2_level1_03_v2.mp4) | Long | I | 0 | 26 | put both the alphabet soup and the cream cheese box in the basket | 성공, 충돌 없음 | 성공, 충돌 (red coffee mug, 5.3 s) | 39.5 s |
| [C2_level2_01_v2.mp4](videos/C2_level2_01_v2.mp4) | Long | II | 0 | 17 | put both the alphabet soup and the cream cheese box in the basket | 성공, 충돌 없음 | 성공, 충돌 (wine bottle, 8.1 s) | 30.4 s |
| [C2_level2_02_v2.mp4](videos/C2_level2_02_v2.mp4) | Long | II | 1 | 16 | put both the alphabet soup and the tomato sauce in the basket | 성공, 충돌 없음 | 실패 (step 한도), 충돌 (moka pot, 20.6 s) | 55.1 s |
| [C2_level2_03_v2.mp4](videos/C2_level2_03_v2.mp4) | Long | II | 1 | 6 | put both the alphabet soup and the tomato sauce in the basket | 성공, 충돌 없음 | 실패 (step 한도), 충돌 (wine bottle, 9.5 s) | 55.1 s |

시간은 영상 시간입니다 (policy step 당 1 frame, 10 fps). 성공은 LIBERO 공식 성공 판정이고, 충돌은 SafeLIBERO 판정 (활성 장애물 변위 > 1 mm) 입니다.

**AG3S-VLA 패널의 overlay**

- **초록 (반투명):** 그 요청의 target surface `T_t`, 즉 collision field 에서 제외된 target 점을 카메라에 투영한 것. target 이 가려진 동안에도 object memory 가 유지한 기하를 표시합니다.
- **마젠타 구 (윤곽선):** grasp state 가 HELD 일 때 손에 붙은 잡힌 물체 구 `A_t`. 요청 사이에는 기록된 손 pose 를 따라 움직입니다 (손 좌표계에 고정). Level II 영상에서 잡힌 물체가 운반 경로의 장애물 위로 지나가는 모습이 이 구와 함께 보입니다 (본문 Sec. 4.3 "Object attachment").
- **위 띠:** stage `ŝ_t` (approach / grasp / lift / transport / placement), grasp state `z_t` (SEARCHING / LATCHED / CLOSING / HELD / PLACED), 요청 결과 (pass = 정책 chunk 그대로 실행, corrected = safety layer 가 한 행 이상 보정, HOLD). 띠의 stage 표기 규칙은 [videos/README.md](videos/README.md) ([paper_revision.md](../paper_revision.md) #17).
- π0.5 패널: SafeLIBERO 가 충돌을 감지한 step 부터 "collision" 표시 (1 초간 빨간 테두리). 끝에는 두 패널 모두 성공 / 실패와 충돌 여부를 표시합니다.

형식: agentview 256×256 을 ×2 (bicubic) 로 키운 512×512 패널, 출력 1032×600, 10 fps, H.264, 오디오 없음, metadata 제거.

---

## C.4 한계 사례 (본문 Conclusion)

본문 Conclusion 의 한계에 대응하는 기록 사례입니다. 그림의 물체 이름과 위치는 시뮬레이터 정답에서 가져왔고, 표시에만 썼습니다.

### C.4.1 약한 경계로 합쳐진 물체

![merged](../supp_handoff/items/B11/limitations_merged_objects.png)

본문: "weak boundaries can … merge objects". SafeLIBERO-Spatial Level I, task 2 ("pick up the black bowl on the stove"). bowl 과 그것을 받친 stove 사이의 depth 경계가 약하면 target surface 가 두 물체를 한 영역으로 덮습니다. 영역 pixel 비율은 bowl 55 % / stove 45 % (init 8, 요청 7) 와 bowl 72 % / stove 28 % (init 7, 요청 3) 입니다. 고른 규칙: Tab. 4 채점 frame 중 target 이 다른 물체와 5 mm 안에서 닿아 있고 precision 이 0.2–0.8 이며, 영역 안 최대 비-target 물체가 target 과 닿은 이웃인 frame 을 episode 당 1개씩, precision 오름차순으로 앞의 2개.

### C.4.2 처음 identity 가 틀린 채 유지

![wrong identity](../supp_handoff/items/B11/limitations_wrong_identity.png)

본문: "a wrong initial identity can persist". SafeLIBERO-Long Level I, task 3 ("put the white mug on the plate and put the chocolate pudding to the right of the plate"), init 26. 첫 요청부터 grasp 전 구간 (110 frame) 중 107 frame 에서 장애물 `moka_pot_small_obstacle_1` 이 target 으로 선택되고, 끝까지 바뀌지 않습니다. reassociation 은 다른 후보가 기준 descriptor `g⋆` 와 δ 이상 더 비슷할 때만 일어나는데, 첫 선택이 기준이 되므로 처음부터 틀린 identity 는 그대로 이어집니다. 이 episode 는 그 물체 근처에서 contact link 가 면제된 채 장애물과 충돌합니다 (변위 104 mm, 첫 접촉은 오른쪽 finger). 그림 frame: 요청 0, 36, 73, 109.

영상 [C3_wrong_identity_v2.mp4](videos/C3_wrong_identity_v2.mp4) (30.1 s, AG3S-VLA 단독): SafeLIBERO-Spatial Level I, task 1 ("pick up the black bowl on the ramekin and place it on the plate"), init 8. 탁자에 black bowl 이 두 개 있습니다. grasp 전 12 요청 모두에서 target 점은 cookie box 위의 두 번째 bowl 에 있고, milk carton 뒤 ramekin 위의 task bowl 은 선택되지 않습니다. 잘못 고른 bowl 을 6.0 s 에 잡아 step 한도까지 들고 있으며, 운반 중 장애물 milk carton 과 접촉합니다 (변위 27 mm, 25.9 s).

### C.4.3 drawer 등 접촉이 많은 task

![drawer](../supp_handoff/items/B11/limitations_drawer.png)

본문: "Contact-rich tasks such as drawer manipulation require permissions beyond the current target rule". 식 (8) 의 target 규칙은 선택된 target 표면만 contact link 에 열어 줍니다. drawer 손잡이 · drawer 앞판 · 물체를 담은 drawer 는 target 이 아니면 장애물로 남습니다.

- 그림: SafeLIBERO-Goal Level I, task 3 ("open the top drawer and put the bowl inside"), init 8. grasp 전 52 frame 중 `plate_1` 30, `wine_rack_1` 21 frame 이 target 으로 선택되고, cabinet / drawer 는 한 번도 선택되지 않습니다. 흰 윤곽은 이 instruction 의 채점 target 인 bowl 입니다.
- 영상 [C3_drawer_v2.mp4](videos/C3_drawer_v2.mp4) (22.1 s, π0.5 alone | AG3S-VLA): LIBERO-Spatial task 4 ("pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate"), init 17. target 은 처음 13 요청 (2.0–8.5 s) 동안 plate, 그 뒤로는 drawer 안의 bowl 입니다. bowl 을 담은 drawer 와 cabinet 은 장애물로 남아, 44 요청 중 34 요청에서 safety layer 가 chunk 를 보정하고, 그중 28 요청에서 가장 가까운 장애물이 cabinet (drawer) 입니다. 손은 bowl 위에 머물고 잡지 못합니다. 같은 init 에서 π0.5 alone 은 11.9 s 에 성공합니다.
- 추가 그림: [B2_example_goal_t0_open_drawer.png](../supp_handoff/items/B2/B2_example_goal_t0_open_drawer.png) (LIBERO-Goal task 0 "open the middle drawer of the cabinet", init 5: grasp 전 요청 60 중 49 요청에서 target 이 plate), [B2_example_spatial_t4_bowl_in_drawer.png](../supp_handoff/items/B2/B2_example_spatial_t4_bowl_in_drawer.png) (LIBERO-Spatial task 4, init 15: 44 요청 중 20 요청에서 cabinet / drawer 표면이 손을 막음).

### C.4.4 HOLD

![hold](../supp_handoff/items/B11/limitations_hold.png)

본문 Sec. 3.5: 최종 검사를 통과하지 못한 chunk 는 실행하지 않고 HOLD 합니다. 그림은 SafeLIBERO-Long Level I, task 2 ("put the white mug on the left plate and put the yellow and white mug on the right plate"), init 21 입니다. 요청 80 (gripper closing) 부터 episode 끝 요청 109 까지 30 요청이 모두 HOLD 입니다. wrist camera 가 작업 공간 밖만 보아 그 frame 의 field 에 voxel 을 주지 못하면 field 기하가 인증되지 않고, 그 요청은 HOLD 됩니다. 그림 frame: 요청 79 (실행), 80 (첫 HOLD), 109 (마지막).

영상 [C3_hold_v2.mp4](videos/C3_hold_v2.mp4) (52.1 s, π0.5 alone | AG3S-VLA): LIBERO-10 task 9 ("put the yellow and white mug in the microwave and close it"), init 17. target 은 target 점이 있는 모든 요청에서 맞는 mug 입니다. 38.0 s 부터 끝까지 마지막 28 요청이 "geometry not certified" 판정으로 HOLD 되고, 실행 action 은 0 이 되어 팔이 약 4 cm 관성으로 움직인 뒤 멈춥니다. 같은 init 에서 π0.5 alone 은 22.6 s 에 성공합니다.

C.4 영상 공통: overlay 는 C.3 와 같고, 아래의 노란 캡션이 원인을 적습니다. 캡션의 모든 문장은 기록된 요청 · action · 자동 원인 분류에서 나왔습니다. 영상 선택 규칙: AG3S-VLA task 실패 episode 를 자동 원인 분류로 범주별 후보 목록에 넣고, (suite, level, task, init) 로 정렬한 뒤 `random.Random(20261117)` 로 섞었습니다. 첫 후보를 그려 원인이 영상에 보이면 채택했고, 보이지 않으면 다음 후보로 넘어갔습니다. π0.5 alone 패널은 같은 init 에서 π0.5 alone 이 성공한 경우에만 붙였습니다. 형식: agentview 256×256, ×2 (bicubic), 10 fps, H.264, 오디오 없음, metadata 제거.

---

## C.5 실물 RB-Y1 영상

실물 RB-Y1 영상: 별도 (11-21 촬영 자료).

---

## 파일 목록

| 자료 | 경로 |
|---|---|
| 선별 grounding 예시 (그림 C.1) | `../supp_handoff/items/B11/examples_selected_grid.{png,pdf}`, `examples_selected.csv` |
| 무작위 grounding 예시 | `../supp_handoff/items/B11/examples_grid.{png,pdf}`, `examples.csv` |
| 한계 그림 | `../supp_handoff/items/B11/limitations_{merged_objects,wrong_identity,drawer,hold}.png` (+ `.json`) |
| drawer 추가 그림 | `../supp_handoff/items/B2/B2_example_*.png` |
| 시뮬레이션 영상 | `videos/C2_level{1,2}_0{1,2,3}_v2.mp4` |
| 한계 영상 | `videos/C3_{wrong_identity,drawer,hold}_v2.mp4` |
| 그림 script | `../tools/b11_figures.py`, `../tools/render_overlay_video.py` |

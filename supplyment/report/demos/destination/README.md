# Sec. 3.4 destination 등록 예시 (CPU, 2026-11-20)

script: [tools/demo_destination.py](../../../tools/demo_destination.py) · 그림: [fig_destination.png](fig_destination.png) (PDF 함께) · 수치: [destination_example.json](destination_example.json)

## 입력
SafeLIBERO Spatial AG3S-VLA 기록 (Tab. 1 run) 의 요청별 server 기록: 후보 cluster 의 크기 · graspability, destination streak, 등록된 destination (centroid, AABB, extents, attention 점수, 점 수), raw cloud, head camera RGB · K · pose.

## 규칙
본문: 물체를 쥔 동안 `ŝ_t` 가 transport 또는 placement 이면, attention 점수가 가장 높고 잡기에 너무 크며 3 frame 연속 유지되는 후보를 destination 으로 등록하고, 기하는 갱신마다 교체한다.
이 run 에는 요청별 probe 출력이 없어 그림의 stage 는 C 영상과 같은 고정 규칙 (grasp state + 손 이동, [paper_revision.md](../../../paper_revision.md) #17) 으로 정했다 (#18).

예시 선택 규칙 (그리기 전에 고정): Spatial Level I 다음 Level II, episode 를 (task, init) 순으로 보고, 등록 요청과 그 앞 두 요청이 모두 HELD 이고 등록 요청의 stage 가 transport 또는 placement 인 첫 'registered' 사건.

## 결과
- SafeLIBERO Spatial Level I, task 1 ("pick up the black bowl on the ramekin and place it on the plate"), init 8, seed 7, 요청 25.
- 요청 23 · 24 · 25: 모두 HELD, stage transport. 잡기에 너무 큰 후보 (extents 112.3 × 132.6 × 206.3, 96.8 × 114.1 × 199.5, 97.1 × 132.8 × 212.6 mm; 최대 개도 78 mm) 가 streak 1 → 2 → 등록.
- 등록된 destination: extents 97.1 × 132.8 × 212.6 mm, attention 점수 0.231, 224 점.
- 그림의 파란 점: 그 요청 raw cloud 중 기록된 destination AABB 안의 점 226 개 (표시용; 등록 점 224 개와 같은 집합이 아님. AABB 왼쪽 위 모서리에 다른 물체 점이 일부 들어감).

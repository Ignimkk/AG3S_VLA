# B6 — grounding evaluation (Tab. 4)

Ledger: `../../ledgers/grounding_frames.csv` (L3). One row per recorded request and method (3 methods × 8,923 requests); `in_main_table = 1` marks the 5,907 frames of the main table.

## Data (development workspace)

| | value |
|---|---|
| episodes | the 160 SafeLIBERO episodes of AG3S-VLA in Tab. 1 (8 suite-level cells × 4 tasks × 5 initial states, seed 7) |
| frames in the main table | **5,907**: requests before the grasp with the target visible (all 8,923 recorded requests are in the ledger) |
| occlusion intervals | **146** before the grasp (295 including after the grasp) |
| ground truth | instance segmentation re-rendered from the recorded simulator state of every request; the recorded RGB and depth match the re-render bit for bit (8,923 / 8,923) |

The paper caption gives 59,070 frames; the development workspace has 5,907.

## Methods on the same frames

| row | how the per-frame prediction was obtained |
|---|---|
| AG3S-VLA | the closed-loop server output as recorded |
| AG3S-VLA without object memory | the same recorded requests (RGB, depth, robot state, execution feedback, attention) replayed open-loop to the same server with only the identity memory switched off; 8,923 requests, no error. Replay fidelity: replaying the full system reproduced the recorded target outputs bit for bit on 3 episodes / 236 requests |
| Grounded-SAM-2 | run on the recorded RGB of the same requests, every frame independently; mask lifted with the same depth |

## Metric definitions (as computed)

| | definition |
|---|---|
| observed surface E | valid depth pixels of the two cameras (head, wrist) of the request, lifted to the robot base frame; robot pixels removed (same robot self-filter for every method) |
| voxel weight | 5 mm voxels; for a voxel v of E, t(v) = fraction of its pixels that belong to the target instance |
| prediction P | AG3S: every observed pixel takes the label of the nearest point of the method's 3-D representation (scene points ∪ target points, within 12 mm); P = voxels holding target-labelled pixels. Grounded-SAM-2: voxels holding mask pixels |
| soft IoU | TP = Σ_{v∈P} t(v), FP = Σ_{v∈P} (1 − t(v)), FN = Σ_{v∉P} t(v); IoU = TP / (TP + FP + FN) |
| precision, recall | TP / (TP + FP), TP / (TP + FN). Precision is averaged over frames with an output |
| no output | IoU 0, recall 0, ID wrong (kept in the average) |
| ID | correct if the instance with the most pixels in P is the target. If P is empty but the object memory holds geometry, the majority instance of the current pixels nearest to that geometry (within 30 mm) is used |
| two-object tasks (Long) | both objects are targets; each frame is scored against the one with more pixels in P (or the more visible one if P is empty); same for every method |
| occlusion by the robot | occluded fraction = 1 − (target pixels with the robot rendered) / (target pixels with the robot hidden), summed over both cameras |
| occlusion interval | a run of consecutive requests with occluded fraction ≥ 0.3; the main table uses intervals whose requests are all before the grasp |
| Sw. | in the identity sequence of the request just before the interval and the requests inside it, the number of changes to a different object; averaged per interval |
| averaging | IoU, precision, recall, ID: frame → episode → task (32 tasks) → mean over tasks |

## Recorded values (main table frames)

| method | IoU | Prec. | Rec. | ID | Sw. |
|---|---|---|---|---|---|
| Grounded-SAM-2 | 0.444 | 0.545 | 0.567 | 0.610 | 0.562 |
| AG3S-VLA without object memory | 0.411 | 0.745 | 0.426 | 0.643 | 0.541 |
| AG3S-VLA | 0.352 | 0.737 | 0.361 | 0.613 | 0.281 |
| ground-truth mask through the same scoring (upper bound, 40 episodes) | 0.972 | 0.972 | 1.000 | 0.999 | 0.000 |

95 % episode-bootstrap intervals (2,000 resamples): AG3S vs. Grounded-SAM-2 precision +0.19 [+0.15, +0.23], Sw. −0.28 [−0.51, −0.04]; IoU −0.09 [−0.12, −0.06]. These recorded values differ from the paper's Tab. 4 (AG3S IoU 0.625, Prec. 0.855, Rec. 0.658, ID 0.840, Sw. 0.180).

## Grounded-SAM-2 configuration

| | value |
|---|---|
| detector | Grounding DINO base (`IDEA-Research/grounding-dino-base`, Hugging Face revision `12bdfa3`) |
| segmenter | SAM 2.1 Hiera-Large (`facebook/sam2.1-hiera-large`, revision `665f8e2`) |
| thresholds | box 0.4, text 0.3 (as in the official Grounded-SAM-2 Hugging Face demo) |
| box | top-1 box, `multimask_output = False` |
| mode | per frame (no tracking, no state between frames) |
| prompt | noun phrase of the instruction by a fixed rule (the same text the AEGIS and KNOWS\* ports give their detector) |

Prompt examples (rule output):

| instruction | prompt |
|---|---|
| pick up the black bowl between the plate and the ramekin and place it on the plate | black bowl |
| pick up the orange juice and place it in the basket | orange juice |
| put the bowl on top of the cabinet | bowl |
| open the top drawer and put the bowl inside | drawer |
| put both the alphabet soup and the cream cheese box in the basket | alphabet soup (first object only) |
| put the white mug on the left plate and put the yellow and white mug on the right plate | white mug (first object only) |

Canonical-name prompts: not run on these frames. An earlier development record on obstacle-free LIBERO-Spatial (40 episodes, 873 frames, different frames) gave IoU 0.519 with canonical names vs. 0.528 with instruction nouns.

## External-segmenter row of Tab. 3 (closed loop)

The external mask replaces only the source of the target surface. Per request, the server asks Grounded-SAM-2 (same model, prompt and per-frame mode as above) for a mask in each camera, writes it as a code image (1 = mask pixel with depth, 2 = other pixel with depth, 0 = no depth; robot pixels set to 0 by the server's own robot mask) and feeds it to the system's object memory exactly where the simulator segmentation would enter in the ground-truth configuration. When no mask is found in a request, the memory keeps its earlier target samples (as when the target is not visible). Contact rule, object attachment and optimizer are those of AG3S-VLA. In the 160 closed-loop episodes a mask was found in 8,397 of 9,179 requests (91.5 %); median sidecar latency 248 ms.

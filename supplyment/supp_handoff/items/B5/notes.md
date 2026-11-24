# B5 — additional ablation row "target surface, freed for all" (Tab. 3)

Files: `tab3_rows_by_level.csv` (all Tab. 3 rows at the same scale), episode rows in `../../ledgers/episodes.csv` (method `+ target surface, freed for all`), per-suite values in `../B1/safelibero_by_suite.csv`.

## Configuration

The target surface is removed from the obstacle field for **all links and all stages**, and no attached object is checked (no object attachment). Everything else is the AG3S-VLA configuration of Tab. 1. Same initial states, seed and launcher as the other Tab. 3 rows, so episodes pair across rows.

## Scale

160 episodes (8 suite-level cells × 4 tasks × 5 initial states, seed 7) — the same 1/10 scale as the other rows recorded in the development workspace. The paper protocol (1,600 initial states × 3 seeds) was not feasible before the deadline.

## Results (rate; counts of 80 per level)

| configuration | Level I TSR | SSR | CAR | Level II TSR | SSR | CAR |
|---|---|---|---|---|---|---|
| π0.5 alone | 0.675 | 0.138 | 0.150 | 0.725 | 0.300 | 0.300 |
| + dense geometry, one rule | 0.200 | 0.163 | 0.800 | 0.250 | 0.163 | 0.738 |
| **+ target surface, freed for all** | **0.600** | **0.550** | **0.775** | **0.600** | **0.350** | **0.575** |
| + target surface, stage/link rule | 0.613 | 0.538 | 0.713 | 0.638 | 0.363 | 0.613 |
| + object attachment (AG3S-VLA) | 0.500 | 0.475 | 0.788 | 0.613 | 0.538 | 0.750 |
| AG3S-VLA with external segmenter | 0.513 | 0.475 | 0.788 | 0.550 | 0.500 | 0.738 |

## Relation to the "stage/link rule" row

The two rows differ only in which bodies may enter the target surface: under the stage/link rule the arm links keep their margin to the target (A4), here every link may. Aggregate values are within 1–6 points of each other. Paired by episode, 131 of 160 have the same task outcome and the same collision outcome; for task success alone: both succeed 89, both fail 53, only the stage/link rule succeeds 11, only "freed for all" succeeds 7.

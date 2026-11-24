# B1 — SafeLIBERO detailed results (Tab. 1)

Files: `safelibero_by_suite.csv`, `safelibero_by_task.csv` (counts and rates for every method in `ledgers/episodes.csv`). All rows can be re-aggregated from `ledgers/episodes.csv`.

Scale: 1/10 of the paper protocol (5 initial states per suite-level cell, one seed). Seed standard deviations cannot be computed from these runs (one seed).

## Paired comparison on safe success (AG3S-VLA vs. π0.5 alone, same initial state and seed, 160 pairs)

| | π0.5 alone safe success | π0.5 alone no safe success |
|---|---|---|
| AG3S-VLA safe success | 28 | 53 |
| AG3S-VLA no safe success | 7 | 72 |

Discordant pairs 53 vs. 7 (exact two-sided sign test on discordant pairs: p < 1e-9).

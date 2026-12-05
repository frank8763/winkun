# T802 risk-gated conflict decomposition

The zero-physics preflight passed for four arms. The native run completed 36 records and 616,497 physics steps. Independent cold-load audit passed.

| seed | arm | old tasks safe | lost old tasks | new safe | held-out safe |
|---:|---|---:|---|---:|---:|
| 0 | U | 2/2 | none | 1/1 | 1/1 |
| 0 | G | 1/2 | `dev_task6_21` | 1/1 | 1/1 |
| 0 | R | 2/2 | none | 1/1 | 1/1 |
| 0 | D | 1/2 | `dev_task6_21` | 1/1 | 1/1 |
| 1 | U | 2/2 | none | 1/1 | 1/1 |
| 1 | G | 2/2 | none | 1/1 | 1/1 |
| 1 | R | 2/2 | none | 1/1 | 1/1 |
| 1 | D | 2/2 | none | 1/1 | 1/1 |

`R` risk-only replay was safe on both seeds. `D` risk-gated conflict did not introduce a new loss on seed 1, but it did not repair the seed-0 loss already produced by conflict replay. All new and held-out tasks remained safe.

The decomposition supports a narrower mechanism conclusion. The old-task failure is associated with the conflict-weighted update path in this stress sequence. Native risk-only weighting does not show the same loss. Gating the conflict term with native risk prevents amplification on seed 1 but is insufficient to recover the seed-0 failure. No arm has a demonstrated retention advantage over U in this two-seed panel.

The next step is to inspect the seed-0 `dev_task6_21` command margin and update direction under G and D. A further native run is not justified until a zero-physics repair produces a protected-margin pass for that source.

`dev_task6_00`, its derivatives, and `dev_task6_23` were not accessed.

# T800 multi-batch native retention stress test

The zero-physics preflight passed for two seeds and three arms. Six repeated updates changed executable source commands in every arm. In seed 0, the risk vector was `[0,0]`, so C_live correctly reduced to G. In seed 1, the implementation re-estimated its probe after the repeated-update candidate and obtained `[0,0]` as well. This makes the seed-1 C_live comparison a timing-invalid native-feedback control and it is excluded from any method ranking.

The native run completed 30 records and 509,128 physics steps. The independent cold-load audit passed all records.

| seed | arm | old tasks safe | lost old tasks | new safe | held-out safe |
|---:|---|---:|---|---:|---:|
| 0 | U | 2/2 | none | 1/1 | 1/1 |
| 0 | G | 1/2 | `dev_task6_21` | 1/1 | 1/1 |
| 0 | C_live | 1/2 | `dev_task6_21` | 1/1 | 1/1 |
| 1 | U | 2/2 | none | 1/1 | 1/1 |
| 1 | G | 2/2 | none | 1/1 | 1/1 |
| 1 | C_live | 2/2 | none | 1/1 | 1/1 |

The six-batch sequence generated a reproducible old-task stress signal for seed 0. It did not show a retention advantage for G or C_live. G and C_live lost the same old task while U retained both. The outcome is a negative stress result for this update scale, not evidence that uniform replay is generally superior.

The native consequence label timing is a protocol defect for C_live in this run. The next run must use a predeclared native probe label collected before the repeated updates, with the seed-1 `[0, 0.75]` label from the completed cross-task native evidence, or repeat that one-batch probe before any six-batch update. It must not infer the label from a post-update probe.

`dev_task6_00`, its derivatives, and `dev_task6_23` were not accessed.

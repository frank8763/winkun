# T804 retained-task command-margin projection

Seed 1 zero-physics preflight passed. The native runner applied M's retained-task command projection after every Actor update. The run completed 24 records and 409,045 physics steps. Independent cold-load audit and full Release member-SHA readback passed.

| seed | arm | old tasks safe | lost old tasks | new safe | held-out safe |
|---:|---|---:|---|---:|---:|
| 0 | U | 2/2 | none | 1/1 | 1/1 |
| 0 | G | 1/2 | `dev_task6_21` | 1/1 | 1/1 |
| 0 | M | 2/2 | none | 1/1 | 1/1 |
| 1 | U | 2/2 | none | 1/1 | 1/1 |
| 1 | G | 2/2 | none | 1/1 | 1/1 |
| 1 | M | 1/2 | `dev_task6_21` | 1/1 | 1/1 |

M recovered the seed-0 `dev_task6_21` failure produced by G. It did not recover the same old task on seed 1. All new and held-out tasks remained safe. The command-margin projection corrected one conflict-induced failure, but it did not establish seed-independent anti-forgetting.

`dev_task6_00`, its derivatives, and `dev_task6_23` were not accessed.

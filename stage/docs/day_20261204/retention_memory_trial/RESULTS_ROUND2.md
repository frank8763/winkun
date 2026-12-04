# Retention memory round2 result

Audit: **PASS_ROUND2_COLD_LOAD_AUDIT**; 18 complete records; 291621 physics steps.

U, G and C each use two training records per seed. Held-out records were only evaluated.

| seed | arm | old | recent | heldout |
|---:|:---:|:---:|:---:|:---:|
| 0 | U | 0/1 | 1/1 | 1/1 |
| 0 | G | 1/1 | 1/1 | 1/1 |
| 0 | C | 1/1 | 1/1 | 1/1 |
| 1 | U | 1/1 | 1/1 | 1/1 |
| 1 | G | 1/1 | 1/1 | 1/1 |
| 1 | C | 1/1 | 1/1 | 1/1 |

The selected batch shows one U seed0 old-task collision and no G/C loss; it is a mixed, low-power pilot and does not establish a retention advantage.

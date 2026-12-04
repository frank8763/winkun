# Retention-memory trial, 2026-12-04

## Status

This action is **partial and scientifically incomplete**. It does not compare U, G, and C.

The zero-physics preflight passed for all three arms and both seeds. The parent checkpoint and four archived training records were SHA verified. The preflight produced distinct U/G/C policy hashes and excluded the held-out tasks from training.

The fixed native action then produced four records for U on seed 0 before stopping on an input-contract failure for the held-out task. The missing field was `initial_contract` in the newly constructed held-out contract. No further native records were admitted after this failure.

| arm | seed | task | result | physics |
|---|---:|---|---|---:|
| U | 0 | `dev_task6_21` | collision | 14,279 |
| U | 0 | `hold_task6_06` | safe goal | 20,555 |
| U | 0 | `t502_field_sector2_offset1` | safe goal | 16,021 |
| U | 0 | `dev_task3_16` | safe goal | 11,909 |

Total recorded native physics was 62,764. Optimizer updates were completed in the coordinator during candidate construction, but no complete three-arm native panel exists. The four records are retained and independently cold-loaded. `dev_task6_00`, its derivatives, and `dev_task6_23` were not accessed.

## Interpretation

The single U/seed0 collision is an observed partial record. It cannot establish forgetting, an arm ranking, or an advantage for C. The action is closed as a partial engineering/scientific result. A future continuation needs a new registration with a corrected held-out contract and a recalculated native budget.

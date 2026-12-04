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

## Corrected continuation

A separately corrected continuation fixed the held-out contract and entered native execution. It produced one complete U/seed0 record for `dev_task6_21` with collision and one administratively censored partial record before the resource guard detected a Phase overlap. This continuation also remains incomplete and is not merged with the earlier partial action.

## Corrected continuation

A separate corrected action repaired the held-out `initial_contract` and entered native execution. It produced one complete U/seed0 record for `dev_task6_21` with collision and one partial record for `t502_field_sector2_offset1` before the physical resource guard detected a Phase overlap. This continuation is also incomplete and is kept separate from the earlier partial action.

## Round2 completion

The new `native_round2` panel and its controlled tail are complete and are audited separately in `AUDIT_ROUND2.json`. The panel contains two seeds, three arms, and one old, one recent, and one held-out evaluation per arm. The two archived training records per seed are `dev_task6_04` and `dev_task7_14`; held-out tasks were evaluation-only.

| seed | arm | old | recent | heldout |
|---:|:---:|:---:|:---:|:---:|
| 0 | U | collision | safe | safe |
| 0 | G | safe | safe | safe |
| 0 | C | safe | safe | safe |
| 1 | U | safe | safe | safe |
| 1 | G | safe | safe | safe |
| 1 | C | safe | safe | safe |

All 18 records are complete: 291,621 physics steps and 20 commands. The selected batch contains one U seed0 old-task collision and no G/C loss. This is a low-power mixed pilot: it gives a reproducible stress signal for U on one fixed old task, but it does not establish a statistically supported retention advantage for G or C. The correct claim is “no arm-level forgetting advantage was established in this batch.”

The cold-load audit passed, the Phase/Stage isolation witness recorded 30/30 checks with no overlap, and the round2 archive was uploaded and read back with member SHA verification under `stage-retention-memory-round2-2026-12-04`.

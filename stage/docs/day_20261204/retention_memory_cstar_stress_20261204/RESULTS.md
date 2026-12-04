# C* retention stress panel, 2026-12-04

The zero-physics preflight passed before native execution. It verified distinct U, G and C* updates for both seeds, nonzero executable command changes, held-out exclusion, and no access to `dev_task6_00` or `dev_task6_23`.

The first native attempt stopped after 10 records when the Stage resource gate detected a Phase overlap. Those records and the failure trace remain separate. The retry used a wait-on-isolation gate and completed the locked panel.

| arm | old-task safe | new-task safe | old losses |
|---|---:|---:|---|
| U | 4/4 | 3/4 | none |
| G | 4/4 | 4/4 | none |
| Cstar | 4/4 | 3/4 | none |

The only failures were timeouts on `t502_field_sector5_offset1` for U and C*. G reached that task safely. No old task was lost by any arm. The panel therefore does not establish an anti-forgetting advantage for C*. It records a positive control result for G on this recent task and a matched C* failure.

The independent audit passed for 24 records and 451,629 physical steps. The output contains the original partial resource-failure attempt, the successful retry, the preflight, audit, and backup receipts.

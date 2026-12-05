# T801 pre-update native consequence retention test

The zero-physics preflight passed and the native consequence labels were frozen before the six-batch update sequence. The run completed 30 records and 506,426 physics steps. Independent cold-load audit passed.

| seed | arm | old tasks safe | lost old tasks | new safe | held-out safe |
|---:|---|---:|---|---:|---:|
| 0 | U | 2/2 | none | 1/1 | 1/1 |
| 0 | G | 1/2 | `dev_task6_21` | 1/1 | 1/1 |
| 0 | C_live | 1/2 | `dev_task6_21` | 1/1 | 1/1 |
| 1 | U | 2/2 | none | 1/1 | 1/1 |
| 1 | G | 2/2 | none | 1/1 | 1/1 |
| 1 | C_live | 1/2 | `dev_task6_21` | 1/1 | 1/1 |

The old-task loss is now reproduced with the corrected label ordering. U retained both old tasks on both seeds. G lost one old task on seed 0. C_live lost one old task on both seeds. All new and held-out evaluations were safe.

This is a negative result for the current replay rule. Native consequence weighting did not protect the old task and was worse than uniform replay in this stress panel. The result does not establish that native feedback is generally harmful. It identifies a mechanism conflict that must be resolved before any broader claim. The likely issue is that the native risk label is applied as a positive replay weight to a source record whose gradient conflicts with the current PPO update. That can amplify a harmful source instead of constraining its update.

The next scientific action is a zero-physics decomposition of the C_live weight into risk-only, conflict-only, and risk-gated-conflict terms, followed by a post-Adam command and old-task margin check. No further native batch expansion is justified until that decomposition passes.

`dev_task6_00`, its derivatives, and `dev_task6_23` were not accessed.

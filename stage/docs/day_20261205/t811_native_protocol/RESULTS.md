# T811 native mechanism pilot result

T811 completed all 32 native records across four arms, two seeds, and four tasks per arm. The run consumed 562,794 physics steps, which exceeded the 560,000 cap by 2,794 steps during final closure. All 32 raw records were retained and independently audited. The cap overrun is recorded as a protocol failure and no record was rerun or removed.

| Arm | Seed 0 old | Seed 1 old | Recent | Held-out | Lost old tasks |
|---|---:|---:|---:|---:|---|
| G | 2/2 | 2/2 | 2/2 | 2/2 | none |
| M_cmd | 2/2 | 2/2 | 2/2 | 2/2 | none |
| M_state | 1/2 | 2/2 | 2/2 | 2/2 | seed 0 `dev_task6_21` |
| C_state | 2/2 | 1/2 | 1/2 | 2/2 | seed 1 `hold_task6_06` |

`C_state` also lost the seed-0 recent task `t502_field_sector2_offset1`. All other listed episodes reached their native goal without collision or timeout. The independent cold-load audit reproduced all 32 records and their terminal outcomes. The full 41-member evidence package was read back from Release with member SHA verification. No optimizer update or native learner update occurred during evaluation, and the forbidden tasks `dev_task6_00` and `dev_task6_23` were not accessed.

This pilot rejects the current Q1 mechanism claim for this stress panel. The unprojected and command-only arms were safer than the state-aware and consequence-state arms. The result does not prove that every state or consequence gate is harmful, but it does show that the current implementation cannot be promoted as an anti-forgetting method. Further native expansion under the same mechanism is not justified. The T810 preflight pass remains a semantic qualification, while T811 is the native outcome.


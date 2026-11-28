# T752: matched frozen recovery systems on the complete exposed18

Complete=True; full18 deployment gate=False.

| system | safe/18 | prior train12 | prior development6 | collisions | retained original14 |
|---|---:|---:|---:|---:|---:|
| original normal T743 | 14 | 9 | 5 | 0 | 14 |
| committed unlearned recovery | 11 | 8 | 3 | 0 | 11 |
| same committed system + T751 learned head | 5 | 2 | 3 | 1 | 3 |

Matched paired differences: {'candidate_gained_vs_matched_parent': ['T699_new_dev_task6_15_xminus', 'T699_new_t502_field_sector0_offset2_xminus', 'T699_new_t502_field_sector0_offset2_yplus'], 'candidate_lost_vs_matched_parent': ['T699_new_dev_task6_15_yminus', 'T699_new_t502_field_sector0_offset1_yawplus', 'T699_new_t502_field_sector1_offset1_xminus', 'T699_new_t502_field_sector2_offset1_yplus', 'T699_new_t502_field_sector5_offset1_yawminus', 'T711_t502_field_sector0_offset1_r04_a22.5', 'T711_t502_field_sector0_offset2_r04_a112.5', 'T711_t502_field_sector0_offset2_r04_a202.5', 'T711_t502_field_sector5_offset1_r04_a22.5'], 'candidate_net_vs_normal': -9, 'candidate_net_vs_matched_parent': -6}.

Both arms each evaluated exactly the previously unexecuted14. Each full18 uses its own SAME-policy four prior complete native/exact/audit cases; original normal14 was never added as candidate successes. The two genuine T751 target gains remain verified, but joint retention depends on this complete18 result. Frozen normal parameters do not protect hybrid behavior. No new learning, threshold/teacher/seed selection, best-checkpoint choice or extra task selection occurred here. All18 were already exposed historically; prior development6 is not an unseen-map test. Old403/new174/layout72/other24 remain NOT_EVALUATED. Models/raw/failures/T698 are retained; remote source/backup remain DEFERRED.

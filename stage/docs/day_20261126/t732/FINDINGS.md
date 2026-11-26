# T732 full-network TD3 learnability qualification

State COMPLETE; complete True; new-capability marker False.

| panel | verified | safe | total | collisions |
|---|---|---:|---:|---:|
| old403 | True | 0 | 403 | 268 |
| exposed174 | True | 0 | 174 | 90 |
| prospective24 | True | 0 | 24 | 15 |

From-scratch single-seed full MLP TD3. No old capability was initialized, so old403 is not a forgetting score. No frozen neural backbone; no recurrent memory trained. Controls differ in capacity, initialization and algorithm; no matched-factor superiority claim. Exposed same-map panels are not unknown-map generalization. A failed marker does not establish TD3 or full-network RL unlearnability. All originals/models/raw preserved; no automatic next candidate. T698 retained.

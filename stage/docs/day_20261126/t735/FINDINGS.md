# T735 fixed-capacity plastic acquisition reference

State FAILED; complete False; acquisition gate False; joint marker False.

| panel | verified | B0 safe | candidate safe | collisions | B0 lost |
|---|---|---:|---:|---:|---:|
| old403 | False | 392 | None | MISSING | MISSING |
| exposed174 | False | 92 | None | MISSING | MISSING |
| prospective24 | False | 8 | None | MISSING | MISSING |

{'train12': {'total': 12, 'safe': None, 'success_ids': None}, 'development6': {'total': 6, 'safe': None, 'success_ids': None}}

B0 initialization, unchanged full deployment tensor budget, trainable existing encoder/GRU/readouts. Fixed12 demonstrations then own on-policy feedback. No old loss or old-task acceptance censor. This is an engineering acquisition reference with multiple changes, not DAPG reproduction, causal single-factor proof, or novel forgetting algorithm. All174+24 are exposed same-map tasks. One training seed; exact repeats are audits. All originals and T698 retained. No automatic next study.

# T745 saved-history support coverage diagnosis

Frozen models and all246 paired complete saved histories only; no new Actor/Value/gradient/native. After-carry is reconstructed by shifting saved hidden_before and appending saved last_hidden_after, relying on original complete payload audits. Full actor/GRU is not rerun. Projection uses original184-element reductions and original kernel with row-wise matvec arithmetic.

| panel/group | tasks | identical saved trajectories | actual action changed | correction changed on compact history | no candidate support |
|---|---:|---:|---:|---:|---:|
| exposed174/all | 174 | 128 | 42 | 46 | 119 |
| exposed174/gained | 7 | 0 | 7 | 7 | 0 |
| exposed174/lost | 2 | 0 | 2 | 2 | 0 |
| exposed174/unchanged_failure | 90 | 70 | 20 | 20 | 67 |
| changed_layout72/all | 72 | 59 | 11 | 13 | 59 |
| changed_layout72/gained | 0 | 0 | 0 | 0 | 0 |
| changed_layout72/lost | 0 | 0 | 0 | 0 | 0 |
| changed_layout72/unchanged_failure | 44 | 40 | 4 | 4 | 40 |

These are descriptive diagnostics at observed histories. Zero support means the new local readout has no response at those saved queries, not that a planner-free policy cannot learn those tasks. Active support with changed commands and unchanged failures points to correction usefulness rather than support presence alone; neither finding validates a larger radius or supplies a recovery teacher. No radius/seed/source search is launched. All original raw/errors/model/results remain.

T558 already used saved-support diagnostics on an older nonrecurrent representation; this study applies that existing diagnosis to current frozen recurrent owncarry/8D support and the complete174+72 evidence, without claiming a new method.

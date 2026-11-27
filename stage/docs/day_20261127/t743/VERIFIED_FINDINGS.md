# T743 verified aggregate correction

This supersedes the aggregate old-task count and mechanism flag in original PAIRED_RESULTS.json/FINDINGS.md. Original files remain byte-identical. All scientific output, audits and hashes are unchanged.

The registered classifier t654_runtime.safe applies field_boundary only to jobs with fullfield_start_pose. Original finalizer applied it to all jobs, incorrectly subtracting 27 successful legacy 8m tasks. Recomputed counts agree exactly with every audited per-panel summary.

| model | old403 safe | source7 safe | new174 safe | new collisions | other24 safe |
|---|---:|---:|---:|---:|---:|
| compact | 403 | 7 | 77 | 53 | 9 |
| replay50 | 380 | 6 | 92 | 43 | 9 |
| candidate | 403 | 7 | 82 | 51 | 9 |

Registered primary finite-development marker: True. New-task gains 7, losses 2; net 5. Training12 and development6 remain 9/12 and 5/6 for compact and candidate.

This is a positive fixed-capacity mechanism ablation: same parent, projection, 1737 centers, 157684 added bytes, identical source targets; old403 and source7 retained while exposed new174 improves from77 to82 and collisions decrease53 to51. Replay50 reaches92 but loses23 old tasks and one source; it is not uniformly dominated by candidate. Other24 remains9/24 for all three. Old finite command equality does not prove a robust neighborhood; these exposed tasks do not establish unseen maps, training-seed reproducibility, an original algorithm, or journal readiness. T698 remains retained.

Next work must test frozen models on a predeclared unconsumed panel or identify the mechanism limits using existing evidence. No repeated learning/native was performed to correct the report. Remote evidence remains DEFERRED.

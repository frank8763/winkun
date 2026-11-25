# T729R fixed objective and sampling mechanism comparison

State FAILED; all arms independently complete: False. Same frozen body /20198 head. No automatic promotion.

| Arm | old403 safe | exposed174 safe | collisions174 | recovery18 safe | other24 safe | practical marker |
|---|---:|---:|---:|---:|---:|---|
| safe_terminal_target | 363 | None | MISSING | None | None | False |
| sigma_annealing | None | None | MISSING | None | None | False |

Original T729 remains FAILED; safe-target exposed174 is incomplete and no expired/consumed case was retried. This engineering continuation only executes original unstarted blocks. A changes the learner target to undiscounted terminal safe-GOAL only. B changes sampling sigma from .2 to .02 on the fixed schedule only. Each compares with the full T727 controls, not a newly selected checkpoint. Full per-ID gains/losses and collisions/timeouts/boundary overlaps are in PAIRED_RESULTS. Complete execution is not algorithmic success. Single training seed and exposed same-map panels do not establish novel algorithms, generalization or journal-level superiority. Conditional recovery is not original-start capability. All failures/models/raw remain local and preserved; remote source/backup is deferred.

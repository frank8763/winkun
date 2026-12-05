# T812 matched-candidate acceptance ablation

T811 showed that state and consequence gates can lose tasks, but its arms also had different candidate updates. T812 removes that confound in zero physics. Each arm receives the same unprojected `G` post-Adam candidate at every batch. Only the acceptance rule differs.

`U` accepts the candidate, `M_cmd` applies the command margin, `M_state` applies command and recurrent-state margins, and `C_accept` applies the state gate followed by a fixed consequence rollback margin. The protected records are the two old tasks. Recent and held-out records are excluded from update construction.

The preflight passes only with distinct final hashes, nonzero accepted updates, at least four active state-gated batches, and at least one consequence rollback on each seed. No native physics is run. A native experiment is not admitted by this document.


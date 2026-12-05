# T816 outcome-only acceptance preflight

T816 gives all arms the same unprojected `G` candidate after every Adam update. `U` accepts it unchanged. `M_cmd` applies only the local executable-command gate. `C_outcome_only` applies only the frozen T813 terminal-outcome score on the two source failure records, with fixed threshold `1e-3`.

This isolates whether the consequence label can change the accepted coefficient by itself. Recurrent-state constraints are measured for diagnosis and do not participate in `C_outcome_only`. No native physics is admitted.

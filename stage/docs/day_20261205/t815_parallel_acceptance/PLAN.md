# T815 parallel acceptance preflight

T814 showed that applying state projection before consequence scoring masks the consequence signal. T815 evaluates command, recurrent-state, and terminal-outcome constraints on the same interpolated candidate update. `M_state` uses command/state constraints. `C_parallel` uses the same constraints plus the frozen T813 collision/timeout severity score at threshold `1e-3`, all in one acceptance test.

The preflight requires distinct final hashes, nonzero updates, at least two active accepted batches for `C_parallel`, and at least one batch where the outcome constraint changes the accepted coefficient relative to the state-only rule. Native physics is not admitted.


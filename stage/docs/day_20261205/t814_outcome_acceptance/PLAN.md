# T814 outcome-conditioned acceptance ablation

T814 gives all four arms the same unprojected `G` candidate after each Adam update. `U` accepts it, `M_cmd` applies the executable-command gate, `M_state` applies command plus recurrent-state gates, and `C_outcome` applies the state gate plus the frozen T813 terminal-outcome descriptor on the two source failure records.

The outcome threshold is fixed at `1e-3` before this preflight. The consequence score is the maximum actual command deviation on a source record multiplied by its frozen collision/timeout severity. No held-out task is used for update construction. Native physics is not admitted by this preflight.


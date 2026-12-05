# T806 state-aware projection zero-physics validation

T805 showed that the existing command margin did not explain the seed-1 loss. T806 compares G, M_cmd, and M_state on seed 1 only.

M_cmd applies the T804 same-prefix command gate. M_state applies a per-batch local command gate plus a teacher-forced recurrent closed-loop gate. At each recorded state, the candidate action is written into the next state's previous-action slots before computing the next hidden state and command. Projection is relative to the previously accepted actor, not the original parent.

No native simulator is started. Native launch requires M_state to remain active in at least four of six batches, produce a distinct policy, and show a nonzero source command update.

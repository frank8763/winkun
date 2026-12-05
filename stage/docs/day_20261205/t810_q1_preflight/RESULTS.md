# T810 zero-physics preflight result

The corrected preflight passed with `native_physics_steps=0` and `native_started=false`.

For both seeds, the final policy hashes of `G`, `M_cmd`, `M_state`, and `C_state` were distinct. Every arm produced a nonzero parameter update in all six batches. The state gate remained active in all six batches for both `M_state` and `C_state`, so the gate did not collapse into a frozen policy. `C_state` produced nonconstant consequence weights and nonzero consequence-conflict interaction terms on both seeds. A synthetic unsafe head update exceeded the command margin and was rejected, while rollback reconstructed the baseline with zero parameter error. The forbidden tasks `dev_task6_00` and `dev_task6_23` were not accessed, and held-out records were excluded from update construction.

The first implementation attempt failed the active-state gate because it compared every update with the initial policy. That failure was retained in the working trace. The corrected implementation compares each post-Adam candidate with the immediately preceding policy, which is the protocol requirement for a non-freezing acceptance gate.

This result qualifies the four-arm semantics and update contract. It does not show native navigation, reduced forgetting, statistical superiority, or Q1 readiness. A native run requires a separately authorized budget and a frozen protocol receipt.


# T815 parallel acceptance result

T815 performed zero-physics acceptance replay on the same saved candidate traces. The saved trace audit found zero changed acceptance coefficients between `M_state` and `C_parallel` across 12 batches and two seeds. Their final policy hashes were identical. The maximum outcome score after the state gate was 0.0006994200 for seed 0 and 0.0006553065 for seed 1, both below the fixed 0.001 threshold.

The preflight's `outcome_active` counter was not a valid independent-effect test. It counted a pre-projection threshold crossing, while the accepted coefficient was determined by the combined constraints. The saved coefficients show that the outcome constraint never changed the accepted update. The audit added zero native and optimizer steps.

The first T815 implementation also reused the state-aware projection branch for `M_cmd`. That semantic defect is retained in the source and is not used to claim a command-only result. The saved-trace conclusion remains valid for the intended question because `M_state` and `C_parallel` had identical command/state coefficients and identical final hashes.

T815 therefore does not show that parallel acceptance works. The current scalar outcome screen remains redundant after the command/state projection. Native validation is not admitted, and Phase overlap currently blocks any native admission window.


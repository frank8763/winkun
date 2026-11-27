# T749 fixed causal two-policy tree pilot

State COMPLETE; complete True; local qualification False.

| system | safe/4 | train3 | development1 | collisions |
|---|---:|---:|---:|---:|
| frozen T743/T747 target baseline | 0 | 0 | 0 | 0 |
| tree T743 + fixed replay50 candidate | 0 | 0 | 0 | 0 |

Paired gained=[]; lost=[].

This pilot retains the T748 entry predicate and changes only option termination: after handoff the neural recovery policy remains active until the original native terminal event/horizon. No local-progress or duration handback is allowed. It evaluates the four previously failed tasks only. The original14 successful tasks are NOT_EVALUATED under this new tree and cannot be added to this score. Both policies include prior supervised readout changes; there is no new RL or optimizer update here. No old403, independent-map or fixed-capacity retention claim is supported. Frozen normal parameters can still suffer hybrid behavioral loss through wrong recovery activation. All originals, T716 counterevidence, T746 negative result and T698 remain. No next learner or threshold/teacher sweep is launched.

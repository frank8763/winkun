# T747 fixed causal two-policy tree pilot

State COMPLETE; complete True; local qualification False.

| system | safe/18 | train12 | development6 | collisions |
|---|---:|---:|---:|---:|
| frozen T743 reused baseline | 14 | 9 | 5 | 0 |
| tree T743 + fixed replay50 candidate | 14 | 9 | 5 | 0 |

Paired gained=[]; lost=[].

This pilot tests the fixed gate, existing candidate and handoff as one package. Both policies include prior supervised readout changes; there is no new RL or optimizer update here. No old403, independent-map or fixed-capacity retention claim is supported. Frozen normal parameters can still suffer hybrid behavioral loss through wrong recovery activation. All originals, T716 counterevidence, T746 negative result and T698 remain. No next learner or threshold/teacher sweep is launched.

# T814 outcome-conditioned acceptance result

T814 failed in zero physics. All four arms received the same unprojected `G` candidate. The outcome arm first applied the state gate and then evaluated the frozen collision/timeout severity score with threshold `1e-3`.

The state gate reduced the outcome scores below the threshold on every batch for both seeds. Consequently, `C_outcome` had zero rollback events and its final policy hash exactly matched `M_state` on both seeds. The outcome arm did not provide an independent decision. No threshold was changed after observing this result.

This is an ordering failure. The current state gate masks the outcome signal before the outcome gate sees it. The result does not show that terminal outcome labels are useless. It shows that the acceptance order must be specified before any native test. Native physics remains unadmitted.


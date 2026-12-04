# C* zero physics preflight

The first C* proxy used an absolute difference that was dominated by the
terminal distance constant. Its consequence changes were nonconstant but only
about `1e-6`, so the interaction term had no effective signal. The corrected
proxy uses relative consequence change against each retained prefix baseline.

The corrected preflight passed for two seeds.

- Dynamic consequence scores were nonconstant for both seeds.
- The consequence and conflict interaction term was nonzero for every seed.
- The learned candidate update stayed below the command deviation threshold.
- A synthetic output-head perturbation exceeded the threshold.
- The rollback restored the baseline parameters with zero maximum error.
- Native physics steps were zero.

The consequence proxy is derived from archived actions and terminal distance.
It verifies the C* mechanism and rollback path. A native action is required to
measure the real closed-loop consequence.

The minimum native budget after this preflight is 18 evaluation records across
G, O and C* with two seeds. It allows one old, one recent and one held-out
task per arm and seed.

| resource | cap |
|---|---:|
| physics steps | 330,000 |
| commands | 28 |
| science time | 480 s |
| independent audit | 90 s |
| backup readback | 120 s |
| new output | 12 MiB |
| admission margin | 16 MiB |

The native gate passes only when C* improves a predeclared pressure point over
both G and O, or reduces its terminal risk by at least 25 percent while
preserving old, recent and held-out success rates. If G and O already pass all
locked pressure points, the action ends without claiming a C* advantage.


## Native result and audit (2026-12-04)

The zero-physics runner preflight was rerun and passed (`native_physics_steps=0`, simulator not started, 12 prefix forks, distinct G/O/C* updates, nonzero C* interaction, exact Actor/Adam rollback, and held-out isolation). The native panel then completed under the locked Stage resource contract.

- Independent audit: `PASS_CSTAR_NATIVE_INDEPENDENT_AUDIT`.
- 33 complete records and 578,607 physics steps were verified; all state/action chains, terminal flags, and SHA checks passed.
- `dev_task6_00` and `dev_task6_23` were not accessed. Held-out tasks were not used for training.
- The first 22-record retry used `t502_field_sector2_offset1` for both seeds; this is retained as a protocol error and is not merged into the corrected two-pressure-point claim.
- The seed-1 correction used `t502_field_sector5_offset1`. G and O reached the goal, while C* timed out on that pressure point; the seed-0 C* pressure point reached the goal.
- Therefore the predeclared C* advantage gate was not met. These data establish runner/mechanism/rollback validity, not an anti-forgetting or native success-rate advantage.

A Release asset was uploaded, but GitHub download readback hit an SSL connection timeout before bytes were received. Both local originals remain intact; the backup receipts record `UPLOADED_READBACK_PENDING`, so the backup is not claimed as fully verified.

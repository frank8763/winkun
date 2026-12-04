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

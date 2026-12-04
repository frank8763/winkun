# C* versus G retrospective and next minimal validation

## Why G won this panel

The seed-1 conflict scores were approximately `0.510291` for `dev_task6_04`
and `0.319245` for `dev_task7_14`. G therefore used weights near `2.020583`
and `1.638490`. C* added its consequence and interaction terms, producing
weights near `2.020593` and `1.638530`. The consequence increments were only
`6.57e-6` and `3.09e-5`, so C* was effectively G plus a small perturbation.

The recurrent PPO/Adam update amplified that small perturbation. On
`t502_field_sector5_offset1`, the G and C* policies differed at 166 action
entries, with maximum absolute difference about `0.2066` and mean difference
about `0.01245`. G reached the goal. C* timed out with terminal distance
`2.5826 m`.

The current consequence score is computed from archived action error and an
archived terminal-distance constant. It is not a measurement of the current
policy's native closed-loop consequence. In seed 1 it assigns the larger
increment to the timeout training source. The update therefore has no causal
evidence that the extra replay weight protects the recent task. The post-Adam
command gate verifies executability, but it does not provide a native outcome
feedback loop.

The panel retained all four old tasks for U, G and C*. Its only failures were
the same recent task for U and C*. There was no old-task loss to support an
anti-forgetting ranking.

## Minimal causal validation, not yet launched

Use seed 1 only and keep the parent checkpoint, the two training source files,
PPO update count, Adam state construction and task contracts fixed. Compare
three policies.

1. G uses conflict-only weights.
2. C* uses the current consequence plus conflict rule.
3. C− uses the same implementation with the dynamic consequence and
   interaction terms set to zero.

The zero-physics gate requires C− to have the same policy hash as G, C* to be
different, all three policies to change executable commands, and the held-out
task to remain absent from the update inputs. The native panel then evaluates
each policy on `dev_task6_21`, `t502_field_sector5_offset1`, and
`dev_task4_22`, for nine records.

The diagnostic interpretation is predeclared. If C* repeats the timeout while
G and C− reach the goal, the current consequence proxy is the causal source
of the degradation. If C* and G both reach the goal, the previous difference
was not reproducible. Any arm that loses the old or held-out task fails the
retention gate. A C* result that merely matches G is not an advantage claim.

| resource | cap |
|---|---:|
| native records | 9 |
| physics steps | 240,000 |
| commands | 12 |
| main science | 360 s |
| independent audit | 60 s |
| backup readback | 120 s |
| new output | 8 MiB |
| admission margin | 12 MiB |

This plan is saved for user confirmation. No native run was started for it.

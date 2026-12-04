# C-minus causal ablation, 2026-12-04

The zero-physics preflight passed before native execution. G and C-minus had the same policy hash, C* had a different hash, all three changed executable commands, and the held-out task was excluded from training.

| arm | safe records | failures |
|---|---:|---|
| G | 3/3 | none |
| Cstar | 2/3 | t502_field_sector5_offset1 |
| Cminus | 3/3 | none |

C* repeated the timeout on `t502_field_sector5_offset1`. G and C-minus both reached the goal. Since C-minus is bitwise identical to G in the zero-physics update, this isolates the dynamic consequence and interaction terms as the source of the regression in the previous stress panel. The evidence supports removing the current offline consequence proxy from the update until it is replaced by a native closed-loop consequence signal.

The old task `dev_task6_21` and the held-out task `dev_task4_22` remained safe for all three arms. This is a causal diagnosis of the C* regression. It does not establish a retention improvement because no old task was lost in this panel.

Independent audit passed for 9 complete records and 169,712 physical steps.

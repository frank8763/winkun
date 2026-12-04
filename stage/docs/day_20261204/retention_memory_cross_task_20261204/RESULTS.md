# Cross-task native consequence feedback, 2026-12-04

The zero-physics preflight and 30-second Stage/Phase isolation witness passed. The sector5 pressure point was used as an independent probe. G reached the goal, while C_offline timed out with terminal distance 2.5826 m. The real candidate risk vector was therefore `[0.0, 0.75]` in training-source order.

C_live used this native risk vector in its replay update. The final evaluation used the different sector2 pressure point, `dev_task6_21`, and `dev_task4_22`.

| arm | safe evaluations | failures |
|---|---:|---|
| G | 3/3 | none |
| C_offline | 3/3 | none |
| C_live | 3/3 | none |

All three arms reached the final evaluation goals. The cross-task C_live update used a nonzero native consequence signal and retained safety on the old, different pressure, and held-out tasks. C_offline also passed the final evaluation because its failure was isolated to the probe task. This is evidence that native consequence feedback can correct the offline proxy failure under a cross-task test. It is not yet an anti-forgetting advantage result because no old task was lost.

Independent audit passed for 12 complete records and 218,707 physical steps.

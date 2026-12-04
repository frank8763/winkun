# Native consequence replay, 2026-12-04

The zero-physics preflight passed and the Stage/Phase isolation witness recorded 30 checks without physical overlap. The first native implementation was retained as an engineering failure because its live update did not recompute conflict weights after each Adam step. It produced C_live 2/3 and was excluded from the scientific result.

The corrected run used two native consequence probes from the parent policy. Both probes safely reached their goals, so the live risk labels were `[0.0, 0.0]`. The corrected C_live update then matched G exactly in policy hash and update weights.

| arm | safe evaluations | failure |
|---|---:|---|
| G | 3/3 | none |
| C_offline | 2/3 | t502_field_sector5_offset1 |
| C_live | 3/3 | none |

C_offline repeated the known timeout on `t502_field_sector5_offset1`. G and corrected C_live both reached the goal. The native consequence replacement therefore removed the regression caused by the offline proxy in this fixed seed-1 panel. It does not yet show a retention advantage because no old task was lost.

Independent audit passed for 11 complete records and 211,677 physical steps. The two probe records are reported separately from the nine evaluation records.

# T736 frozen deterministic checkpoint comparison

State COMPLETE; complete True. Zero training/gradients/optimizer; B0 same12 reused safe 0.

| checkpoint | verified | safe/12 | collision | timeout | BC gains | BC losses |
|---|---|---:|---:|---:|---:|---:|
| bc | True | 8 | 0 | 4 | - | - |
| first_rl | True | 0 | 0 | 12 | 0 | 8 |
| third_rl | True | 0 | 2 | 10 | 0 | 8 |

T735 original FAILED and independent training audit MISSING remain unchanged. This new audit certifies frozen checkpoint behavior only. Fixed same-start deterministic changes locate the total checkpoint update effect; they do not isolate Adam/GRU/Value/reward mechanisms or prove unseen-map generalization/old403 retention. Original12 are exposed training starts; exact repeats are not independent seeds. T698 and all original models/raw/errors retained; no promotion or automatic next science.

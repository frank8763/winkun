# T805 seed-1 coverage-window diagnosis

Zero-physics only. Reconstruct the T804 M arm from the same T786 checkpoint for six batches under two protection sets.

- Existing set: T800 seed-1 U trajectories for `dev_task6_21` and `hold_task6_06`.
- Expanded set: existing set plus the archived T804 seed-1 M `dev_task6_21` failure trajectory around its first persistent command deviation.

Report the first persistent deviation window and compare per-batch projection coefficients and command margins. No native simulator, optimizer state export, or policy promotion is allowed.

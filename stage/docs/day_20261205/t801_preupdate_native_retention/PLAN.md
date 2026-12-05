# T801 pre-update native consequence retention test

T800 produced a valid six-batch forgetting stress signal but estimated the C_live probe after the repeated-update candidate. T801 fixes that ordering. For each seed, parent, G, and C_offline are evaluated once before any six-batch update. The resulting native risk vector is frozen and is the only extra signal supplied to C_live.

The final panel compares U, G, and C_live after six repeated updates on the same two source records. Each arm is evaluated on two old tasks, one seed-specific new pressure task, and one held-out task. The held-out task is absent from all updates and probes.

A retention advantage requires fewer old-task losses than U on the same seed while all new and held-out tasks remain safe. If no arm improves over U, the result is a stress test without a retention claim. `dev_task6_00`, its derivatives, and `dev_task6_23` are excluded.

The seed-1 risk vector `[0, 0.75]` is frozen from the completed cross-task native probe in `stage/docs/day_20261204/retention_memory_cross_task_20261204/RESULTS.md`. T801 re-runs the parent and one-batch probe rows before the six-batch update as an ordering witness but does not overwrite the predeclared label when the repeated candidate behaves differently.

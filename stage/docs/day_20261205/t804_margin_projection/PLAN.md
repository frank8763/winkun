# T804 retained-task command-margin projection

T803 shows the native risk gate is inactive on seed 0. T804 is a zero-physics preflight for a post-Adam retained-task command-margin projection. It takes the G update, then interpolates toward the parent until executable commands on `dev_task6_21` and `hold_task6_06` remain within `1e-4` max absolute deviation. Native evaluation requires a new registration after this gate.

The native panel uses two seeds, three arms, two old tasks, one seed-specific new task, and one seed-specific held-out task. It contains 24 records and 409045 physical steps in the completed run.

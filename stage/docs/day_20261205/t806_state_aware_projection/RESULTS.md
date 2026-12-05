# T806 state-aware projection native validation

The seed-1 native validation completed 12 records and 211,754 physics steps. Stage/Phase isolation passed before launch. Independent cold-load audit passed and the complete native evidence archive received full member-SHA readback.

| arm | old tasks safe | new safe | held-out safe |
|---|---:|---:|---:|
| G | 2/2 | 1/1 | 1/1 |
| M_cmd | 2/2 | 1/1 | 1/1 |
| M_state | 2/2 | 1/1 | 1/1 |

M_state kept both old tasks, including `dev_task6_21`, while preserving the new and held-out tasks. On this seed, G and M_cmd also kept both old tasks, so the run does not establish an arm-level retention advantage. It establishes that the state-aware gate is executable in native evaluation without sacrificing the tested new or held-out tasks.

No forbidden task was accessed.

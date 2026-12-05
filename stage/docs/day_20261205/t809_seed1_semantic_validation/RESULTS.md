# T809 seed-1 semantic-aligned native validation

T809 repeated the corrected T808 arm semantics on seed 1. `G` used unprojected conflict replay, `M_cmd` used only the local executable-command gate, and `M_state` used the local command gate together with the recurrent-state gate. The panel was fixed before execution and contained two old tasks, one recent task, and one held-out task.

The run completed 12 native records and 211,754 physics steps with 14 commands. The three arms each retained both old tasks (`dev_task6_21` and `hold_task6_06`), the recent task (`t502_field_sector5_offset1`), and the held-out task (`dev_task4_22`). No collisions, timeouts, or boundary failures occurred. There were zero native, optimizer, or value updates during evaluation.

| Arm | Old tasks | Recent | Held-out | Lost old tasks |
|---|---:|---:|---:|---|
| G | 2/2 | 1/1 | 1/1 | none |
| M_cmd | 2/2 | 1/1 | 1/1 | none |
| M_state | 2/2 | 1/1 | 1/1 | none |

The independent cold-load audit passed, all 30 Stage/Phase isolation checks passed, and the complete 22-member evidence package was read back from Release with member SHA verification. The forbidden tasks `dev_task6_00` and `dev_task6_23` were not accessed.

T809 therefore shows that the corrected semantic definitions are executable and native-safe on the second seed. It does not show that `M_state` reduces forgetting because all three arms had the same outcome on this seed. Combined with T808, the strongest supported statement is that `M_state` avoided the command-only failure observed on seed 0 while remaining safe on seed 1. A cross-seed anti-forgetting advantage remains unestablished.


# Overnight retention pilot evidence

The bounded W/C/G pilot completed on 2026-12-02. It contains 22 records and 384,583 physics steps. W is uniform replay with weights (1,1), C is consequence weighted replay with weights (2,1), and G is gradient stratified replay with weights (1,2).

Each arm retained both selected old probes, both recent probes, and both held out probes at 2/2. The batch therefore contains no detectable forgetting signal. C and G do not show an advantage over W in this batch. Held out probes were excluded from training and replay. `dev_task6_00` and `dev_task6_23` remained sealed.

The independent audit is in [AUDIT.json](AUDIT.json), the result is in [main.json](../../../runs/overnight_retention_pilot_20261202/main.json), and the complete 71 member backup has a verified readback in [PILOT_REMOTE_RECEIPT.json](PILOT_REMOTE_RECEIPT.json) and [PILOT_RESTORE_INDEX.json](PILOT_RESTORE_INDEX.json).

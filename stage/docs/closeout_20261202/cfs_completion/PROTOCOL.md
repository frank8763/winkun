# Frozen F/S completion panel

This bounded action completes only the missing F administrative item and the four S evaluations from the C/F/S qualification review. It reloads the already audited F and S policy files. It performs no Actor, Value, Adam, or other optimizer update.

The fixed order is F on `t502_field_sector5_offset1`, then S on `dev_task6_21`, `hold_task6_06`, `t502_field_sector2_offset1`, and `t502_field_sector5_offset1`. The four task contracts, snapshots, scenes, goals, step caps, and noise contract are taken from `CONSTRAINED_PPO_NEXT_LOCK.json` and checked by hash before any native session.

The action has five native sessions, at most 150759 physics steps, eleven worker commands, 180 seconds of science work, fifteen seconds of independent audit, 120 seconds of backup readback, and three MiB of new output. A separate 30 second physical-core admission check precedes the main process. Stage runs on CPUs 8 and 14 after thread narrowing. Any overlap with another research line fails closed and preserves the triggering snapshot.

The audit reloads both frozen candidates in a separate process and rechecks every complete record's terminal flags, poses, commands, hidden state, noise, recurrent history, initial contract, and causal output. The backup step uploads the new evidence and reads the complete archive and restore index back by member SHA. Original files remain in place.

`dev_task6_00` and all derivatives remain sealed. `dev_task6_23` is excluded. A partial or failed session remains marked missing and is never rewritten as a success.

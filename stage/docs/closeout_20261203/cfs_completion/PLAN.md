# Overnight C/F/S completion preparation

This preparation is for one fixed closeout action. It completes the missing F item and the four unmeasured S items from the already audited C/F/S panel.

The parent checkpoint is the saved T786 actor. The candidates are the frozen C, F, and S actors from the prior qualification. The order is fixed:

1. F on `t502_field_sector5_offset1`.
2. S on `dev_task6_21`.
3. S on `hold_task6_06`.
4. S on `t502_field_sector2_offset1`.
5. S on `t502_field_sector5_offset1`.

The two sealed tasks remain excluded: `dev_task6_00` and `dev_task6_23`. No training, Actor update, Value update, seed change, task substitution, threshold change, or partial simulator resume is allowed.

The completion action uses one Stage worker on CPU 14 within the Stage range 8–15. Phase and other research lines must have no physical-core overlap for 30 seconds before the native action. Every native record stores commands, noise, recurrent state, pose, terminal flags, and hashes. A separate audit process cold-loads all five records. The evidence sync then uploads the records and reads every member back by SHA.

The first source-locked zero-physics revalidation passed after a wrapper path failure was preserved. The final revalidation used the current 2026-12-03 lock, loaded all three candidate hashes, verified all four task contracts, exercised exclusive output creation, and executed zero native physics steps. The 30-second physical-core admission check also passed with 30/30 overlap-free scans.

The native action remains prepared and unlaunched. A scientific result is recorded only after the five fixed records, independent audit, and complete readback finish.

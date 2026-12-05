# T800 multi-batch native retention stress test

## Question

Does native consequence-conditioned replay retain old navigation tasks after a repeated new-task update sequence, compared with uniform replay and conflict-only replay?

## Arms

- `U`: uniform replay weights `(1,1)`.
- `G`: continuous gradient-conflict weights `1 + 2c_i`.
- `C_live`: `1 + native_consequence_i + 2c_i`, where the consequence label is obtained from a closed-loop probe before the update and is never generated from the final evaluation tasks.

Each seed starts from the audited T786 checkpoint, uses the same two archived training records, the same Adam initialization, six update batches, four Actor steps and sixteen Value steps per batch. The held-out task is absent from all update inputs and consequence labels.

## Stress sequence

For each seed, the two archived training records are replayed for six batches. Seed 1 uses the already observed native probe pressure `t502_field_sector5_offset1` to generate a nonzero consequence label when the offline arm loses it. Seed 0 uses `t502_field_sector2_offset1` and is a null-feedback replication when all probe arms are safe.

## Native evaluation

For every arm and seed, evaluate `dev_task6_21` and `hold_task6_06` as old tasks, the seed-specific field sector as the new task, and the seed-specific held-out task. Probe records for parent, G and C_offline are kept separate from the final panel.

## Pass conditions

1. Zero-physics preflight passes with distinct policy hashes and distinct command matrices for all arms and seeds after six batches.
2. The held-out task is not present in update files, labels, or native probe inputs.
3. The final audit reconstructs all records and optimizer metadata from cold load.
4. A retention advantage is only reported if an arm has fewer old-task losses than U on the same seed while retaining all new and held-out tasks. If no arm loses an old task, the result is a stress replication without an anti-forgetting ranking.
5. A failure or timeout is retained and is not retried under another seed or update count.

## Budget

- Native records: 30 maximum, 6 probe records plus 24 final records.
- Physics cap: 650,000 steps.
- Commands cap: 38.
- Science wall time: 1,200 seconds.
- Independent audit: 300 seconds.
- Backup and readback: 300 seconds.
- New output cap: 24 MiB.
- Admission margin: 32 MiB.

`dev_task6_00`, its derivatives, and `dev_task6_23` are excluded.

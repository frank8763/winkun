# Bounded retention-memory mechanism trial, 2026-12-04

This round tests the training-side mechanism before any native launch. The parent is the audited T786 checkpoint. The three arms have equal actor capacity, PPO update count, Adam state, replay bytes, and archived training records.

- U uses uniform replay.
- G uses gradient-conflict stratified replay without outcome labels.
- C uses closed-loop consequence replay and the post-Adam executable-command check.

The two training-side histories are fixed from the previously audited T665/T671 pools. The held-out contracts are fixed before any candidate update and cannot produce labels. `dev_task6_00`, all derivatives, and `dev_task6_23` remain excluded.

The first stage is zero physics. It must verify parent and source SHA, archived record structure, distinct post-update policies, equal update count, held-out isolation, finite parameters, and bounded output. Native work is admitted only after this record is complete.

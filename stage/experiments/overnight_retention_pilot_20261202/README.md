# Overnight retention pilot — prepared, not launched

This directory is a bounded registration for the next Stage anti-forgetting
study. It contains no launcher and has not executed a model, optimizer, native
simulator, or forward pass. A future runner must write only to
`stage/runs/overnight_retention_pilot_20261202/` and must use the CPU 8–15
Stage allocation after a 30-second physical-core isolation check.

The pilot compares memory selection under one common PPO update. The three
arms are deliberately matched for model capacity, Adam initialization, PPO
updates, replay bytes, replay steps, new-task episodes, and the final executed-
action acceptance check:

* `W`: uniform sequence replay;
* `C`: replay selected by verified closed-loop consequences;
* `G`: replay stratified by gradient conflict, without outcome labels.

The only intended arm difference is which old histories enter the fixed-size
replay store. The post-Adam action check is shared by all arms so it cannot be
mistaken for evidence that consequence memory alone is superior.

Each seed has one old-task training probe, one recent-task training probe, and
one held-out acceptance probe. The task IDs and their SHA256 contracts must be frozen by preflight
before any PPO update; the held-out start can never generate a label or replay
entry. `dev_task6_00` and all derivatives remain sealed, and `dev_task6_23` is
excluded.

The two-seed pilot is exploratory. It is allowed to stop with “no detectable
signal” when all arms retain the old set or when the direction is inconsistent.
Only if `C` loses at least one fewer old task than `W` in both seeds, with no
new-task loss relative to `W`, may a separately registered five-seed study be
considered. No result from this pilot is sufficient for a top-journal claim.

See `PROTOCOL.json`, `AUTHORIZATION.json`, and `PRELAUNCH_CHECKLIST.md`.

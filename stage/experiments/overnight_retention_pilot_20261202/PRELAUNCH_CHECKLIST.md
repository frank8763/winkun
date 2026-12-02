# Prelaunch checklist

This checklist is the only next action registered by the overnight pilot. It
must be completed and reviewed before any native launch.

1. Read the current Stage status, repository rules, existing C/F/S results,
   and current disk usage. Do not infer quota from an old authorization.
2. Resolve a new task manifest from the pre-registered training pool. Freeze
   two training starts and one held-out start per seed before observing pilot
   outcomes. Record task IDs, initial-state hashes, input-contract hashes, and
   source commit.
3. Verify the parent model, Adam initialization, PPO recipe, replay byte cap,
   new-task episodes, and common final-action acceptance code. The three arms
   must differ only in history selection.
4. Verify `dev_task6_00`, its derivatives, and `dev_task6_23` are absent from
   the manifest. Treat any appearance as an immediate preflight failure.
5. Create the output directory under
   `stage/runs/overnight_retention_pilot_20261202/`; never route output to an
   older T792/CFS directory.
6. Bind Stage work to CPUs 8–15 and observe physical-core disjointness from
   Phase for 30 continuous seconds. Poll every 0.5 seconds while active.
7. Check the 10 GiB hard limit, admission margin, and RAM-bounded evidence
   capacity. If the budget does not fit, stop before native work; do not delete
   evidence or silently enlarge quotas.
8. Run zero-physics import, source-lock, action-contract, and cold-reload
   checks. Save the preflight receipt and exact hashes.
9. Only after an explicit user launch instruction may the bounded 18-run pilot
   start. After each arm, audit and package its evidence before continuing.
10. Stop on a real failure, a budget boundary, a sealed-task violation, or a
    failed audit. Preserve all partial evidence and report the missing items.

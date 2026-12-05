# T811 native protocol after T810 preflight

T810 qualified the four arm semantics without native physics. T811 is the bounded native mechanism check before the larger Q1 panel.

## Fixed panel

Use seeds 0 and 1, the same two old tasks, one recent task, and one held-out task already used by T808/T809. Run all four arms on both seeds in a fixed order:

1. `G` unprojected conflict replay
2. `M_cmd` command-only acceptance
3. `M_state` command plus recurrent-state acceptance
4. `C_state` consequence-conditioned weights plus recurrent-state acceptance

The held-out task is evaluation-only. The two old records are used for the frozen acceptance gate. No task selection is allowed after a result is observed. `dev_task6_00`, its derivatives, and `dev_task6_23` stay excluded.

## Native pilot budget

The pilot contains 32 records, 4 arms × 2 seeds × 4 tasks. Use a physics cap of 560,000 steps and a command cap of 40. Reserve 900 seconds for science execution, 180 seconds for independent cold-load audit, and 240 seconds for complete backup readback. Reserve 32 MiB for new output and 40 MiB admission margin. The pilot is a mechanism check and does not count as the five-seed Q1 result.

## Stop rules

Stop before the next arm if the fixed input contract, policy hash, or resource isolation check fails. Stop the pilot if any arm cannot produce a nonzero update, if `C_state` has a zero consequence interaction, if the state gate rejects every update, or if a forbidden task is accessed. Preserve all partial records and write a failure receipt. Do not change a threshold, seed, task, or update count after the first native record.

## Acceptance

The pilot passes only if all four arms complete their planned records, the old/recent/held-out panels are structurally valid, the independent audit reproduces every record, and the full raw package is read back by member SHA. The pilot does not establish anti-forgetting superiority. It only permits the pre-registered five-seed, three-family Q1 panel to be considered.

## Q1 panel remains separate

The Q1 panel requires five independent learning seeds, three task families, the same four arms, matched interaction/parameter/compute budgets, and per-seed confidence intervals. It is not included in this pilot's budget and is not automatically launched after T811.


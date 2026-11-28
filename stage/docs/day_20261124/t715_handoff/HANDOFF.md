# T715 evening handoff

Last checked 2026-11-24 17:12:06 Beijing.

Science: FAILED; finalizer: STOPPED.

| Block | Science | Audit | Safe | Total | Old403 lost | Collisions |
|---|---|---|---:|---:|---:|---:|
| known_interval | COMPLETE | PASS | 397 | 431 | 10 | 14 |
| new_interval | COMPLETE | PASS | 45 | 78 | None | 4 |
| acquisition_interval | COMPLETE | PASS | 5 | 18 | None | 0 |
| exposed_interval | COMPLETE | PASS | 25 | 72 | None | 29 |
| test_B0 | COMPLETE | PASS | 28 | 72 | None | 29 |
| test_raw | COMPLETE | PASS | 25 | 72 | None | 29 |
| test_interval | PENDING | PENDING | None | None | None | None |

Full paired conclusions: ../t715/PAIRED_RESULTS.json and ../t715/FINDINGS.md. Results without completed audits are provisional; missing is not zero.

T698 remains retained. No old run was restarted and no additional experiment was automatically selected. All model/raw/failure evidence is preserved. Today21:00 Beijing is the final stop.

Source receipt: {"state": "ACTUAL_EXIT0_EXACT_TREE_VERIFIED", "root_tree": "3d432e6856adea3eb81cdf00709277c4797af019", "remote_commit": "2105fe885ab776ece1f182814dc446147141b425"}
Backup receipt: {"state": "FULL_REMOTE_READBACK_AND_EVERY_MEMBER_SHA_VERIFIED", "members": 28, "source_bytes": 4550501, "compressed_bytes": 4177657, "deleted": 0}

Alerts: ["Science failed; preserve all evidence; do not restart."]

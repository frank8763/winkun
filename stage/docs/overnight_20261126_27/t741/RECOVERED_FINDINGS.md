# T741 verified results after metadata report recovery

Scientific work COMPLETE; both independent training audits and all six behavior panels PASS. All registered processes and units exited. Original finalizer FAILED with KeyError(success): old403 baseline_rows are file inventory records, not outcome records. Original locked code, error, ledger and scientific outputs are preserved. This independent report uses actual audited arm outcomes and computes only direct arm comparisons.

| Arm | old403 | new174 | new collisions | other24 | train12 | dev6 |
|---|---:|---:|---:|---:|---:|---:|
| nominal_control | 260 | 81 | 45 | 8 | 8 | 2 |
| qualified_augmentation | 271 | 85 | 42 | 8 | 7 | 2 |

Qualified recovery augmentation improves this matched control by 11 old and 4 new successes, with 3 fewer new collisions; other24 is unchanged. Training12 decreases from 8 to 7 and development6 stays 2. This is a small one-seed data-intervention benefit, not solved forgetting, new-map generalization, statistical superiority, or a promoted model. Starting BC policy lacks a complete old403/new174 baseline, so these numbers do not establish before/after forgetting from that policy. T698 remains retained.

All 15375 locked input SHA256 values verified. No repeated training/native, no new network requests, no original deletion. Original offline finalizer failure remains; remote backup and its unfinished restore index are not claimed complete.

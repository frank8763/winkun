Stage experiments remain stopped. Backup, verification and local cleanup are complete.

- Snapshot: 154,260 original paths / 10,636,204,837 logical bytes, excluding bytecode and locks.
- All 68 new data packs and the restore catalog passed complete download and SHA verification; every packed member was checked.
- 2,308 reused historical assets retain their prior full-readback receipts and passed current remote size/SHA checks. They were not all downloaded again this turn.
- All 37,502 paths in the historical partial-backup gap are covered by the new catalog with their exact original hashes.
- Local cleanup released 93,308 files / 8,517,887,390 bytes (7.93 GiB). Stage runs now occupy 1.99 GiB logically.
- The recovery kit contains the catalog, all referenced receipts, restore tools and cleanup ledgers; all 784 members passed full remote readback verification.

[Results and recovery instructions](https://github.com/frank8763/winkun/blob/main/stage/docs/closeout_20261202/README.md) · [Whole-line scientific review](https://github.com/frank8763/winkun/blob/main/stage/docs/closeout_20261202/WHOLE_LINE_RETROSPECTIVE.md) · [Final verification](https://github.com/frank8763/winkun/blob/main/stage/docs/closeout_20261202/CLOSURE.json)

# Completed Stage backup catch-up

The user requested that every completed experiment be organized and uploaded.

- Code/protocols/results: GitHub main verified by SOURCE_REMOTE_RECEIPT.json.
- Latest T763 original evidence: T763_REMOTE_RECEIPT.json, verified remote byte readback and member SHA256; 65 files / 8,002,170 source bytes.
- Historical backlog: PLAN.json, PROGRESS.json and batch_NNNN.json receipts. A batch is backed up only when its receipt says FULL_REMOTE_READBACK_AND_EVERY_MEMBER_SHA_VERIFIED.
- Release: https://github.com/frank8763/winkun/releases/tag/stage-completed-evidence-2026-11-28
- Full restore metadata will also be a Release asset, verified by REMOTE_INDEX_RECEIPT.json when present.

For a completed batch, download the listed parts in order, verify each part SHA256 and the combined SHA256, then decode the gzip tar (or use the original-file binary parts). Verify each member against its path, size and SHA256. Identical aliases are listed in PLAN.json and the final RESTORE_INDEX.json. Prior backups retain their original manifests/receipts in this repository.

No original model, raw record or failure evidence has been deleted. Packaging uses RAM and creates no local archive. Uploading alone does not free originals. The existing Stage disk admission and hard limits remain enforced.

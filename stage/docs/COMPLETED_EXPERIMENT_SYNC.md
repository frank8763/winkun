# Completed Stage experiment synchronization

The user required on 2026-11-28: “每一轮实验做完都要整理，上传以防止本地磁盘爆满”. This supersedes prior deferred-transport instructions for completed evidence. Scientific budgets and deadlines stay unchanged.

After each completed or failed bounded experiment:

1. Verify all owned scientific processes and units have exited. Preserve failures and missing results. Record outcomes, scope, actual costs, source identity and hashes.
2. Commit and push Stage code, protocols, results and documentation to the existing GitHub repository. Verify the remote main commit. Never put models or raw trajectories in ordinary Git history.
3. Upload original models, raw records and failure evidence as Release assets with a restore manifest. Use bounded RAM batches; create no large local archive. Download each remote asset, verify its bytes and SHA256, and verify every archived member before claiming backup complete.
4. Publish restore indexes and verification receipts, then commit and push those receipts. Report partial transfers honestly and retain uploaded partial assets for exact continuation.
5. Remove only disposable temporary packing files after verification. Retain original evidence and retained models under the existing preservation instruction. Uploading does not by itself free local originals. Check the 10 GiB Stage run hard limit and 40 GiB free-space floor before any new admission; refuse admission before disk exhaustion. Any proposed removal of original evidence requires a concrete verified restore inventory and explicit authorization.

Current catch-up: `weekend_20261127_29/github_sync_20261128/`. Source synchronization is verified; T763 original evidence is verified separately. The remaining backlog is a transport task, not a scientific experiment or navigation improvement.

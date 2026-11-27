# Inspecting the saved evidence without rerunning experiments

Canonical repository: `/home/linghu/Documents/Codex/2026-10-30/new-chat/winkun`. This guide permits only inspection of existing evidence. It supplies no new launch, fit, native replay, source mutation or restoration commands. T762's original preparation is expired and cannot be resumed using this guide. Stage and Phase remain isolated.

## Entry points and policy identities

| Item | Entry point | Interpretation |
|---|---|---|
| Claim values and source hashes |`paper_evidence/CLAIM_PROVENANCE.json`|37 numeric/state anchors,53 source files,125 directly declared member hashes verified; not a new full scientific audit|
| Original source/audit chain |per-study `PAIRED_RESULTS.json`, `audit.json`, `FINAL_CHECK.json`, `POST_FINALIZER_CHECK.json`|Read actual scope and incomplete/missing flags; a SEALED file alone does not prove every process exited|
| T743 normal checkpoint |`stage/runs/t743_coupled_support/fit/model.pt.gz`|SHA61ecc20141592c8a913d9ed559744c899f1574b927a3b0c3325c406873caa8ea|
| T751 final recovery checkpoint |`stage/runs/t751_committed_recovery_rl/learn/model_16.pt.gz`|SHA2112285fa9afff09913d169a4468f841247312c4d2fd19aff1939a6ffcf829d3|
| T753 gate geometry |`stage/runs/t753_unexecuted_helper_recovery/live_geometry.npz`|Immutable qualified geometry; original T753 helper failure remains preserved|
| T754 dual-policy manifest |`stage/experiments/t754_protected_option_validation/latched_model.json`|Own policy identity9711aa20…; manifest still depends on separate weights and geometry|
| T760 standalone shared pack |`stage/runs/t760_exact_shared_backbone/shared_model.pt.gz`|SHA674d3766694aa8dda2d579c746969920245313f198d6f87a5f99cced1078d8fd; policy205be4c2…|
| T761 real native validation |`stage/runs/t761_shared_native_transfer/{normal,latched}`|Two frozen policies, four prospective pairs, first task repeated exactly per arm|
| T762 unavailable diagnostic |`stage/docs/weekend_20261127_29/t762/NOT_ADMITTED.json`|No protocol/registration/launch/PREFLIGHT PASS; no native mask score|

Model sharing changes the executable identity. Exact finite observation-sequence equivalence to the original dual implementation is recorded separately. Do not replace T754 model hashes with the T760 hash, pool different models' successes, or label old403 as a newly executed shared-native panel. The unchanged T760 pack is the actual T761 shared deployment artifact. The unadmitted T762 mask manifest is not a deployed model result.

## Formats and dependency closure

A `.record` file is a ZIP_STORED typed-array archive, not a NumPy NPZ. It contains a manifest describing exact dtype, shape and byte hashes, plus literal or verified lossless transformed fields. Aliases, constants, shifted states and shifted carry preserve typed bytes, including signed zero. A reference-based record additionally requires its declared immutable canonical NPZ and SHA. Removing that NPZ destroys evidence even when the new `.record` remains intact.

The pure decoder is `stage/experiments/t754_protected_option_validation/t754_codec.py`. Its `decode(blob, expected_reference)` receives an explicit approved reference descriptor from the SHA-bound case metadata. It reconstructs arrays without importing a policy, normalizer, gate, MuJoCo or native simulator. Do not call `np.load` directly on `.record`, bypass the reference whitelist, or use a model forward to manufacture missing arrays.

Case metadata in `cases.jsonl.gz` may replace the request's job with a `_job_reference`. Resolve it against the frozen protocol job catalog and verify the canonical JSON hash before interpreting its initial state or scene. The original runtime functions `t761_runtime.rows` and `load_fresh` perform the study-specific resolution, but import the broader runtime dependency tree. The companion `inspect_t761_saved_case.py` demonstrates a narrower array-only path using the same approved job and codec contracts.

Exact requests execute real native physics, compare all arrays in memory with a fresh reference and retain compact NPZ actions/native_counts/end_flags plus an `exact_receipts.jsonl` entry. The receipt contains complete typed-array descriptors and original witnesses. It is not a second complete NPZ, an extra independent case, or a fresh policy seed. Full raw data are retained for the corresponding fresh request. Original source audits verify the exact execution; an array-only viewer does not recompute policy outputs or physics.

T761 reference-free records rely on no old canonical NPZ for their numerical arrays. Their interpretation still requires the frozen protocol, job catalog, case metadata, codec schema and original independent audit. Earlier T754 records can have canonical dependencies; this distinction must survive packaging. The entire historical Stage simulator source tree can include phase10-named files that are verified Stage dependencies, which is not permission to inspect Phase research.

## A verified array-only inspection example

From the repository root, the following command prints the existing shared-policy success record. It executes no native steps, optimizer or policy forward and writes no experiment output:

```bash
taskset -c 15 nice -n 19 ./run_stage.sh stage/docs/weekend_20261127_29/paper_evidence/inspect_t761_saved_case.py latched T761_layout0_sector0
```

The inspection performed during guide preparation verified the record SHA, canonical job hash, all codec field hashes and absence of `torch`/`mujoco` imports. It found42fields,415decisions,41441native steps,82.882native seconds and19.482recorded recovery seconds. This is a description of saved execution, not another successful episode. The full dtype/shape listing includes the203-element initial/final integration, float32 commands and observations, float64 carry and proposals, and actual native hold counts.

`build_provenance.py` similarly reads original JSON pointers and hashes declared artifacts using only the standard library. Its generated output is a derived manuscript aid; it does not change the original audits or restore removed history. All source scope, exposure and missing measurements remain explicit. A saved-file integrity check cannot establish generalization beyond the measured panels.

## Environment and preservation limits

The original native study uses the existing Stage conda Python under `run_stage.sh`, MuJoCo3.9.0 and the locked configuration/source tree. Some legacy guard imports require NumPy; system Python previously failed that prerequisite. No package installation, model execution or environment reconstruction was performed for this guide. The array-only inspector requires NumPy and the existing pure codec, not MuJoCo or PyTorch.

Use actual SHA256 and recorded contracts to identify artifacts, not filenames alone. Keep original checkpoints, failed sources, full raw prefixes, integration witnesses, geometry and canonical reference members. Remote source/backups for this weekend remain DEFERRED with0transport; a local Git commit or guide is not a remote backup. The exact source snapshot at launch was61add7aa for T761. Later manuscript commits do not retroactively change that scientific source identity.

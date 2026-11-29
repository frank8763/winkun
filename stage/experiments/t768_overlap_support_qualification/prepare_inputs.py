"""Read-only dependency SHA audit and preparation record; never authorizes science."""
from pathlib import Path
import json
import time
from run import ROOT, HERE, DOC, sha, read, save_new


def main():
    stop = time.monotonic() + 180
    prior = ROOT / 'stage/experiments/t703_projected_local/inputs.json'
    p = read(ROOT / 'stage/runs/t703_projected_local/protocol.json')
    assert sha(prior) == p['_input_manifest']['sha256']
    inputs, scientific_changes, missing, metadata_changes = {}, [], [], []
    entries = {r[0]: r[1] for r in read(prior)}
    # Freeze actual loader, cache, preserved baseline and all trajectory inputs.
    for f in sorted(HERE.glob('*.py')):
        entries[str(f)] = None
    extra = [ROOT / 'run_stage.sh',
             ROOT / 'stage/runs/t703_projected_local/protocol.json',
             ROOT / 'stage/runs/t703_projected_local/fit/summary.json',
             ROOT / 'stage/runs/t703_projected_local/fit/audit.json',
             ROOT / 'stage/runs/t699_matched_value/DATA_MANIFEST.json']
    entries.setdefault(str(ROOT / 'stage/experiments/t698_cross_representation_success/t698_resources.py'), None)
    for f in extra:
        entries.setdefault(str(f), None)
    model = read(extra[2])['finals']['proj8']['model']
    for record in [p['initial'], p['projection_reference'], model]:
        entries[record['path']] = record['sha256']
    data_path = str(ROOT / 'stage/runs/t699_matched_value/DATA.pt.gz')
    entries[data_path] = read(extra[-1])['data_sha256']
    for row in p['protected403_rows'] + p['novel_rows']:
        entries[row['path']] = row['sha256']
    for path, expected in sorted(entries.items()):
        assert time.monotonic() < stop, '180s fixed metadata input-audit bound'
        f = Path(path)
        assert f.is_relative_to(ROOT), 'Stage repository inputs only'
        if not f.is_file():
            missing.append(path)
            continue
        before = f.stat()
        actual = sha(f)
        after = f.stat()
        assert (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns)
        inputs[path] = dict(sha256=actual, stat=[after.st_size, after.st_mtime_ns])
        if expected is not None and actual != expected:
            record = dict(path=path, inherited_sha256=expected, actual_sha256=actual)
            # Changed mutable documentation is disclosed. Scientific source,
            # model, cache and raw trajectory changes reject readiness.
            if f.is_relative_to(ROOT / 'stage/docs') or f.name in ('AGENTS.md', 'README.md'):
                metadata_changes.append(record)
            else:
                scientific_changes.append(record)
    report = dict(state='INPUT_SHA_AUDIT_PASS' if not scientific_changes and not missing else 'NOT_READY_INPUT_MISMATCH',
                  epoch=time.time(), inherited_manifest_sha256=sha(prior), files=len(inputs),
                  missing=missing, scientific_changes=scientific_changes,
                  disclosed_metadata_changes=metadata_changes,
                  native=0, model_load=0, forward=0, backward=0, optimizer=0,
                  authorizes_science=False)
    save_new(DOC / 'INPUT_AUDIT.json', report)
    if not scientific_changes and not missing:
        save_new(DOC / 'INPUT_MANIFEST.json', inputs)
    print(json.dumps({k: v for k, v in report.items() if k not in ('missing', 'scientific_changes', 'disclosed_metadata_changes')}, indent=2))
    print('missing', len(missing), 'scientific_changes', len(scientific_changes), 'metadata_changes', len(metadata_changes))
    if missing or scientific_changes:
        raise SystemExit('No qualification readiness; preserve mismatch report without rerunning')


if __name__ == '__main__':
    main()

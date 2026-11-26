"""Read existing tensor/NPZ metadata only; never construct or train an Actor."""
from pathlib import Path
import fcntl, gzip, hashlib, io, json, os, subprocess, time, traceback

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'stage/runs/acquisition_preparation_20261126'
LEDGER = ROOT / 'stage/docs/weekend_20261120_23/LEDGER.json'
ID = 'ACQUISITION_CONTRACT_METADATA_20261126'
MODEL = ROOT / 'stage/runs/t717_onpolicy_recovery/initial_sigma.pt.gz'
MODEL_SHA = 'a1aade3ed7ea5530073fa324cecf84436ae821d26512d32d18e1a659e328c852'
INVENTORY = ROOT / 'stage/docs/day_20261126/NEXT_AFTER_T734_SOURCE_INVENTORY.json'

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def save(p, x):
    with p.open('x') as f:
        json.dump(x, f, ensure_ascii=False, indent=2)
        f.write('\n')

def main():
    started = time.monotonic()
    OUT.mkdir(exist_ok=False)
    save(OUT/'protocol.json', dict(scope='existing checkpoint tensor and 12 NPZ schema inspection only',
        seconds_upper=60, bytes_upper=4*2**20, native=0, forward=0, gradients=0, optimizer=0,
        training_registration=False, source_models_readonly=True, epoch=time.time()))
    lock = (ROOT/'stage/runs/.stage_writer.lock').open('a+b')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for name in ['t732', 't733', 't734']:
        for suffix in ['', '-offline-finalizer']:
            result = subprocess.check_output(['systemctl', '--user', 'show', 'stage-'+name+suffix+'.service',
                '-p', 'MainPID', '-p', 'ActiveState'], text=True)
            assert 'MainPID=0' in result and ('ActiveState=inactive' in result or 'ActiveState=failed' in result)
    ledger = json.loads(LEDGER.read_text())
    assert not any(row.get('id') == ID for row in ledger['new_thursday_experiments'])
    assert ledger['science_seconds'] + 60 <= 180000
    entry = dict(id=ID, state='PREPARATION_METADATA_RESERVED', science_seconds_charged_upper=60,
        new_native=0, new_forward=0, new_gradients=0, new_optimizer=0, no_repeat_charge=True)
    ledger['science_seconds'] += 60
    ledger['new_thursday_experiments'].append(entry)
    temp = LEDGER.with_suffix('.contract-metadata.tmp')
    with temp.open('x') as f:
        json.dump(ledger, f, ensure_ascii=False, indent=2)
        f.write('\n')
    os.replace(temp, LEDGER)
    # Imports of numerical libraries do not import the simulator or policy modules.
    import torch
    import numpy as np
    torch.set_num_threads(1)
    assert sha(MODEL) == MODEL_SHA
    saved = torch.load(io.BytesIO(gzip.decompress(MODEL.read_bytes())), map_location='cpu', weights_only=True)
    state = saved['joint_state']['actor']
    assert all(isinstance(v, torch.Tensor) for v in state.values())
    variable_prefixes = ('encoder.', 'core.', 'head.', 'drive_adapter.', 'steer_adapter.', 'replay_head.')
    trainable = {k:v for k,v in state.items() if k.startswith(variable_prefixes) or k == 'compat_weights'}
    fixed = {k:v for k,v in state.items() if k not in trainable}
    expected_fixed = {'mean', 'scale', 'compat_centers', 'compat_radii'}
    assert set(fixed) == expected_fixed, sorted(fixed)
    groups = {}
    for key, value in trainable.items():
        group = key.split('.')[0]
        groups[group] = groups.get(group, 0) + value.numel()
    tensor_bytes = sum(v.numel()*v.element_size() for v in state.values())
    assert tensor_bytes == 2783560
    assert groups == dict(encoder=15488, core=37248, head=130, drive_adapter=5953,
        steer_adapter=5953, compat_weights=2810, replay_head=20198), groups
    sources = {str(MODEL): MODEL_SHA, str(INVENTORY): sha(INVENTORY)}
    rows = json.loads(INVENTORY.read_text())['candidate_training_sources']
    assert len(rows) == len({r['id'] for r in rows}) == 12
    inspected = []
    for row in rows:
        assert time.monotonic()-started < 60
        path = Path(row['path'])
        assert sha(path) == row['sha256']
        sources[str(path)] = row['sha256']
        with np.load(path, allow_pickle=False) as a:
            schema = {k:dict(shape=list(a[k].shape), dtype=str(a[k].dtype)) for k in a.files}
            n = len(a['states'])
            assert a['states'].shape == (n,120) and a['actions'].shape == (n,2)
            assert a['rewards'].shape == (n,) and a['native_counts'].shape == (n,)
            assert np.isfinite(a['states']).all() and np.isfinite(a['actions']).all()
            assert (np.abs(a['actions']) <= 1).all() and (a['native_counts'] > 0).all()
            assert not a['end_flags'][:-1].any() and a['end_flags'][-1,1]
            inspected.append(dict(id=row['id'], source_teacher=row['source_teacher'], decisions=n,
                native_counts_total=int(a['native_counts'].sum()), schema=schema))
    for path, value in sources.items():
        assert sha(path) == value
    elapsed = time.monotonic()-started
    assert elapsed < 60
    save(OUT/'TENSOR_AND_SCHEMA.json', dict(state='METADATA_INSPECTION_COMPLETE_NOT_SCIENTIFIC_PREFLIGHT',
        model_sha256=MODEL_SHA, architecture=saved.get('architecture'), tensor_bytes=tensor_bytes,
        proposed_trainable_parameter_count=sum(groups.values()), proposed_trainable_groups=groups,
        proposed_trainable_tensor_schema={k:dict(shape=list(v.shape),dtype=str(v.dtype)) for k,v in trainable.items()},
        fixed_buffers={k:dict(shape=list(v.shape),dtype=str(v.dtype)) for k,v in fixed.items()},
        raw_sources=inspected, source_sha=sources, elapsed_seconds=elapsed,
        forward=0, gradients=0, optimizer=0, native=0,
        pending=['gradient connectivity and current own-carry sequence equivalence',
            'independent prefix/reward/clock/native/initial-state contract',
            'fixed BC and on-policy RL objective, schedule and new update authorization',
            'full live-shadow-independent audit and resource/storage worst case'],
        original_files_deleted=0))
    entry.update(state='COMPLETE_METADATA_ONLY', actual_seconds=elapsed)
    with temp.open('x') as f:
        json.dump(ledger, f, ensure_ascii=False, indent=2)
        f.write('\n')
    os.replace(temp, LEDGER)
    save(OUT/'DONE.json', dict(state='COMPLETE_METADATA_ONLY', elapsed_seconds=elapsed,
        sources=len(sources), native=0, forward=0, optimizer=0, gradients=0,
        new_training_registered=False, no_repeat_charge=True))
    print(json.dumps(dict(state='COMPLETE_METADATA_ONLY', groups=groups, tensor_bytes=tensor_bytes,
        sources=len(sources), seconds=elapsed)))

if __name__ == '__main__':
    try:
        main()
    except BaseException:
        if OUT.exists():
            save(OUT/'ERROR.json', dict(state='FAILED_METADATA_INSPECTION', error=traceback.format_exc(), epoch=time.time()))
        raise

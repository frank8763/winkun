"""One residual fit, offline admission, two conditional native runs, separate rebuild."""
import argparse
import fcntl
import importlib.util
import os
import time
import traceback

import t772_common as C
import t772_model as M
import t772_native as N

np, torch, digest = M.np, M.torch, M.digest
spec = importlib.util.spec_from_file_location('t772_pool', C.ROOT / 'stage/experiments/t769_overlap_support_native/run.py')
pool_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pool_module)
pool_module.C, pool_module.N = C, N


def pool(p, mode):
    p = dict(p, out=str(C.OUT), worker_group='workers_'+mode,
             native_stop_epoch=float(os.environ['T772_ACTION_STOP']))
    return pool_module.Pool(p, mode)


def preflight(p):
    largest = M.read_npz(C.ROOT/'stage/runs/t769_overlap_support_native/record_005_candidate.npz')
    largest.update(native_xy=np.empty((64112,2),np.float64), base_command=np.empty((642,2),np.float32),
                   gate=np.empty(642,np.float64), residual=np.empty((642,2),np.float64),
                   partial_witness=np.empty(16384,np.uint8))
    nbytes = len(N.Existing.encode(largest))
    assert nbytes <= p['record_bytes']
    active = pool(p, 'preflight')
    try:
        requests = [dict(job=p['job'], number=i, cancel_probe=True) for i in range(2)]
        assert active.request(requests) == [dict(state='CANCEL_PASS',physics=0)]*2
        assert sum(active.counts) == 0
    finally:
        active.close()
    assert all(worker.exitcode == 0 for worker in active.workers) and active.commands == 6
    C.save(C.OUT/'preflight.json', dict(state='PASS', physics=0, commands=active.commands, record_upper_bytes=nbytes))


def offline(p, mode, audit=False):
    guard = lambda: C.guard(mode)
    q = M.base_actor(p)
    teacher = M.read_npz(p['teacher']['path'])
    model, fit, features, base = M.construct(p, q, teacher, guard)
    if model is None:
        return dict(state='SUPPORT_CONFLICT', fit=fit), None
    blob = N.Existing.encode(model)
    assert len(blob) <= 65536
    path = C.OUT / 'candidate.npz'
    if audit:
        assert blob == path.read_bytes()
    else:
        with path.open('xb') as file:
            file.write(blob)
    restored = M.read_npz(path)
    assert restored['base_sha'].item() == p['candidate']['sha256']
    residual = M.Residual(q, restored)
    assert residual.gate(features[:1]).item() == 0
    report = M.holdout(residual, features, base, teacher['actions'])
    C.save(C.OUT / ('holdout_independent.json' if audit else 'holdout.json'), report)
    if audit:
        assert report == C.read(C.OUT/'holdout.json')
    gate = M.collision_gate(residual, M.read_npz(p['collision_record']['path']), guard)
    result = dict(fit=fit, holdout={k:v for k,v in report.items() if k!='rows'}, collision_history=gate,
                  candidate_sha=C.sha(path))
    if gate['changes'] == 0:
        return dict(result, state='IDENTICAL_COLLISION_COMMANDS'), residual
    retained = M.retention(p, residual, guard)
    return dict(result, retention=retained, state='ADMITTED' if retained['passed'] else 'RETENTION_FAILED'), residual


def main(p):
    assert C.read(C.OUT/'preflight.json')['state'] == 'PASS'
    C.guard('offline')
    report, _ = offline(p, 'offline')
    C.save(C.OUT/'offline.json', report)
    print(report, flush=True)
    if report['state'] != 'ADMITTED':
        C.save(C.OUT/'main.json',dict(state=report['state'], physics=0, commands=0, records=[]))
        return
    C.guard('offline')
    active = pool(p, 'main')
    records = []
    try:
        requests = [dict(job=p['job'], number=i, candidate_sha=report['candidate_sha']) for i in range(2)]
        records = active.request(requests)
        for row in records:
            C.save(C.OUT/f'attempt_{row["number"]:02d}.json', row)
    finally:
        active.close()
        C.save(C.OUT/'main.json',dict(state='COMPLETE' if len(records)==2 else 'INCOMPLETE',
              physics=sum(active.counts), commands=active.commands, records=records))
    assert sum(r['physics'] for r in records) == sum(active.counts) <= p['max_physics']
    assert all(worker.exitcode == 0 for worker in active.workers) and active.commands == 6


def audit_record(p, row, residual, offline_report):
    C.guard('audit')
    assert row['candidate_sha'] == offline_report['candidate_sha'] and C.sha(row['path']) == row['sha256']
    a = M.read_npz(row['path'])
    assert digest(a) == row['array_digest'] and row['complete']
    assert digest(a['states'][0]) == p['initial']['packet_hash']
    assert digest(a['initial_native_integration']) == p['initial']['native_hash']
    assert a['scene_sha256'].tobytes().hex() == p['initial']['scene']
    assert len(a['native_xy']) == int(a['native_counts'].sum()) == row['physics'] <= 64112
    xy = a['native_xy']
    assert np.isfinite(xy).all() and bool((np.abs(xy)>7).any()) == row['boundary']
    assert np.array_equal(xy[np.cumsum(a['native_counts'])-1], np.vstack([a['poses'][1:,:2], a['final_next_pose'][:2]]))
    assert not a['end_flags'][:-1].any()
    assert a['end_flags'][-1].tolist() == [row['collision'], row['success'], row['timeout']]
    features, base = M.trace(residual.q, a, a['base_command'], lambda: C.guard('audit'))
    for i, b in enumerate(base):
        actual, gate, _, delta = residual.command(b, features[i:i+1])
        assert M.same_command(actual, a['actions'][i])
        assert gate == a['gate'][i] and np.array_equal(delta, a['residual'][i])
    old = M.read_npz(p['collision_record']['path'])
    first = offline_report['collision_history']['first_change']['step'] - 1
    assert len(a['states']) > first
    assert np.array_equal(a['states'][:first+1], old['states'][:first+1])
    assert np.array_equal(a['hold_sha256'][:first], old['hold_sha256'][:first])
    assert M.same_command(a['actions'][first], np.asarray(
        offline_report['collision_history']['first_change']['candidate'], np.float32))
    return len(base)


def audit(p):
    original = C.read(C.OUT/'offline.json')
    readback, residual = offline(p, 'audit', audit=True)
    assert readback == original
    native = C.read(C.OUT/'main.json')
    result = original['state']
    forwarded = 0
    exact = None
    if original['state'] == 'ADMITTED':
        assert native['state'] == 'COMPLETE' and len(native['records']) == 2
        forwarded = sum(audit_record(p, row, residual, original) for row in native['records'])
        x,y = native['records']
        exact = all(x[key] == y[key] for key in ('array_digest','full_payload_digest','physics',
                     'collision','success','timeout','boundary','complete'))
        result = 'GOAL' if exact and x['success'] and not any(x[key] for key in ('collision','timeout','boundary')) else 'CLOSED_LOOP_FAILED'
    C.save(C.OUT/'audit.json', dict(state='COMPLETE', result=result, native_exact=exact,
             native_replay_decisions=forwarded, physics=0, offline_independent_equal=True))


def entry():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['preflight','main','audit'])
    mode = parser.parse_args().mode
    os.sched_setaffinity(0,{15})
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    assert not torch.cuda.is_initialized()
    try:
        C.guard(mode, full=True)
        with (C.ROOT/'stage/runs/.stage_writer.lock').open('a+b') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
            with torch.no_grad():
                dict(preflight=preflight, main=main, audit=audit)[mode](C.protocol())
            C.guard(mode, full=True)
    except BaseException:
        C.save(C.OUT/f'{mode}_failure.json', dict(error=traceback.format_exc(), epoch=time.time()))
        raise


if __name__ == '__main__':
    entry()

"""Eight locked rollouts and independent zero-physics reconstruction."""
import argparse
import fcntl
import importlib.util
import os
import time
import traceback

import t778_common as C
import t778_model as M
import t778_native as N

np, torch, digest = M.np, M.torch, M.digest
spec = importlib.util.spec_from_file_location('t778_pool', C.ROOT/'stage/experiments/t769_overlap_support_native/run.py')
pool_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pool_module)
pool_module.C, pool_module.N = C, N


def pool(p, mode):
    options = dict(p, out=str(C.OUT), worker_group='workers_'+mode,
                   native_stop_epoch=float(os.environ['T778_ACTION_STOP']))
    return pool_module.Pool(options, mode)


def preflight(p):
    largest = M.read_npz(C.ROOT/'stage/runs/t769_overlap_support_native/record_005_candidate.npz')
    largest.update(native_xy=np.empty((64112,2),np.float64), base_command=np.empty((642,2),np.float32),
                   gate=np.empty(642,np.float64), residual=np.empty((642,2),np.float64),
                   partial_witness=np.empty(16384,np.uint8))
    nbytes = len(N.Existing.encode(largest))
    assert nbytes <= p['record_bytes']
    assert p['own_bytes'] + 256*1024 < 13*2**20
    model = M.base_actor(p)
    delta = M.locked_delta(p)
    labels, _ = M.demonstration(p, model, delta, lambda: C.guard('preflight'))
    assert labels.shape == (372,2)
    active = pool(p, 'preflight')
    initial = {}
    try:
        for batch in (('anchor','A'), ('B',)):
            rows = active.request([dict(job=p['jobs'][key], case=key, number=-1, cancel_probe=True) for key in batch])
            for key, row in zip(batch, rows):
                assert row['state']=='CANCEL_PASS' and row['physics']==0
                initial[key] = row['initial']
        assert sum(active.counts) == 0
    finally:
        active.close()
    print('preflight_reset_witness',initial,flush=True)
    a, b, anchor = (initial[key] for key in ('A','B','anchor'))
    assert all(anchor[key] == p['initial'][key] for key in ('packet_hash','native_hash','scene'))
    assert a['scene'] == anchor['scene'] and a['obstacle_x'] == anchor['obstacle_x']
    assert a['native_hash'] != anchor['native_hash'] and a['packet_hash'] != anchor['packet_hash']
    assert b['scene'] != anchor['scene'] and b['pose'] == anchor['pose'] and b['native_hash']==anchor['native_hash']
    assert abs(b['obstacle_x']-anchor['obstacle_x']-.023) < 1e-12
    assert all(worker.exitcode == 0 for worker in active.workers) and active.commands == 7
    C.save(C.OUT/'preflight.json',dict(state='PASS', physics=0, commands=active.commands,
           initials=initial, record_upper_bytes=nbytes, safe_reset_cancellations=3))


def safe(row):
    return row['complete'] and row['success'] and not any(row[k] for k in ('collision','timeout','boundary'))


def main(p):
    initial = C.read(C.OUT/'preflight.json')['initials']
    q = M.base_actor(p)
    delta = M.locked_delta(p)
    labels, _ = M.demonstration(p, q, delta, lambda: C.guard('main'))
    blob = N.Existing.encode(dict(labels=labels))
    path = C.OUT/'lookup.npz'
    with path.open('xb') as file:
        file.write(blob)
    preserved = M.protected(p, q, delta, labels, lambda: C.guard('main'))
    C.save(C.OUT/'old_gate_main.json', preserved)
    active = pool(p, 'main')
    rows = []
    def batch(*pairs):
        requests = [dict(job=p['jobs'][case], initial=initial[case], case=case, arm=arm,
                         number=len(rows)+i) for i,(case,arm) in enumerate(pairs)]
        for row in active.request(requests):
            rows.append(row)
            C.save(C.OUT/f'attempt_{row["number"]:02d}.json', row)
            print(row['number'], row['case'], row['arm'], safe(row), row['physics'], flush=True)
    # Anchor and B baseline can share a wave. All jobs remain fixed.
    repeat = None
    try:
        batch(('anchor','lookup'),('B','base'))
        batch(('B','student'),('B','lookup'))
        b_gain = safe(rows[2]) and not safe(rows[1])
        batch(('A','base'),('A','lookup'))
        if b_gain:
            repeat = 'B'
            batch(('A','student'),('B','student'))
        else:
            batch(('A','student'))
            repeat = 'A' if safe(rows[6]) and not safe(rows[4]) else 'B'
            batch((repeat,'student'))
    finally:
        active.close()
        C.save(C.OUT/'main.json',dict(state='COMPLETE' if len(rows)==8 else 'INCOMPLETE',
               records=rows, repeat_case=repeat, physics=sum(active.counts), commands=active.commands,
               lookup_sha=C.sha(path), protected=preserved))
    assert len(rows)==8 and active.commands==12
    assert all(worker.exitcode == 0 for worker in active.workers)
    assert sum(row['physics'] for row in rows) == sum(active.counts) <= p['max_physics']


def inspect(p, row, q, delta, labels):
    C.guard('audit')
    assert C.sha(row['path']) == row['sha256'] and row['complete']
    data = M.read_npz(row['path'])
    assert digest(data) == row['array_digest']
    initial = row['initial']
    assert digest(data['states'][0]) == initial['packet_hash']
    assert digest(data['initial_native_integration']) == initial['native_hash']
    assert data['scene_sha256'].tobytes().hex() == initial['scene']
    assert np.array_equal(data['poses'][0], initial['pose'])
    assert np.array_equal(data['task_goal_xy'], p['jobs'][row['case']]['fullfield_goal_xy'])
    assert not data['end_flags'][:-1].any()
    flags = data['end_flags'][-1].tolist()
    assert flags == [row['collision'],row['success'],row['timeout']]
    counts = data['native_counts']
    assert (counts>0).all() and (counts<=100).all()
    xy = data['native_xy']
    assert len(xy) == int(counts.sum()) == row['physics'] <= 64112
    assert np.isfinite(xy).all() and bool((np.abs(xy)>7).any()) == row['boundary']
    assert np.array_equal(xy[np.cumsum(counts)-1],np.vstack([data['poses'][1:,:2],data['final_next_pose'][:2]]))
    features, bases = M.trace(q, data, data['base_command'], lambda: C.guard('audit'))
    control = M.Control(q, delta, labels, row['arm'])
    for i,b in enumerate(bases):
        actual, gate, adjustment = control.command(b, features[i:i+1])
        assert M.same_command(actual, data['actions'][i]), (row['number'], i, 'command')
        assert gate == data['gate'][i] and np.array_equal(adjustment, data['residual'][i])
    return data, features, bases


def diagnose(q, delta, labels, train, baseline, baseline_features, bases, record, features, arm):
    control = M.Control(q, delta, labels, arm)
    first = None
    open_count = changed_count = novel_count = 0
    parent = M.Control(q,delta,labels,'base')
    bases_record = np.stack([parent.command(b,f[None])[0] for b,f in zip(record['base_command'],features,strict=True)])
    changed = (bases_record != record['actions']).any(-1)
    for i in np.flatnonzero(changed):
        novel_count += int(not torch.eq(train,features[i]).all(-1).any())
    for i,raw in enumerate(bases):
        x = baseline_features[i:i+1]
        b,_,_=parent.command(raw,x)
        actual, gate, adjustment = control.command(raw,x)
        open_count += int(gate>0)
        changed_count += int(not M.same_command(actual,b))
        if first is None and not M.same_command(actual,b):
            proportional_distance = (((M.A.project(x,q.projection)-control.residual.centers)**2).sum(-1)
                                    .sqrt()/control.residual.radii).min()
            first = dict(decision=i+1, prefix_physics=int(baseline['native_counts'][:i].sum()),
                         gate=gate, nearest_scaled_distance=float(proportional_distance),
                         base=b.tolist(), candidate=actual.tolist(), pre_execution_adjustment=adjustment.tolist())
            assert np.array_equal(record['states'][:i+1],baseline['states'][:i+1])
            assert np.array_equal(record['hold_sha256'][:i],baseline['hold_sha256'][:i])
            assert M.same_command(record['actions'][i], actual)
    if first is None:
        assert np.array_equal(record['states'], baseline['states'])
        assert np.array_equal(record['hold_sha256'], baseline['hold_sha256'])
    return dict(baseline_gate_open=open_count, baseline_counterfactual_changes=changed_count,
                first=first, native_effective_changes=int(changed.sum()),
                native_nontraining_effective_changes=novel_count,
                native_gate_open=int((record['gate']>0).sum()))


def audit(p):
    m = C.read(C.OUT/'main.json')
    assert m['state']=='COMPLETE' and len(m['records'])==8
    q, delta = M.base_actor(p), M.locked_delta(p)
    labels, train = M.demonstration(p, q, delta, lambda: C.guard('audit'))
    assert C.sha(C.OUT/'lookup.npz') == m['lookup_sha']
    assert N.Existing.encode(dict(labels=labels)) == (C.OUT/'lookup.npz').read_bytes()
    retained = M.protected(p, q, delta, labels, lambda: C.guard('audit'))
    assert retained == m['protected']
    expected = [('anchor','lookup'),('B','base'),('B','student'),('B','lookup'),
                ('A','base'),('A','lookup'),('A','student')]
    inspected = {}
    native_decisions = 0
    initial = C.read(C.OUT/'preflight.json')['initials']
    for i,row in enumerate(m['records']):
        pair = (row['case'],row['arm'])
        assert row['number']==i and row['initial']==initial[row['case']]
        data, features, bases = inspect(p,row,q,delta,labels)
        native_decisions += len(bases)
        if i < 7:
            assert pair == expected[i]
            inspected[pair] = (row,data,features,bases)
        else:
            assert pair==(m['repeat_case'],'student')
            original = inspected[pair][0]
            for key in ('full_payload_digest','array_digest','sha256','physics','success','collision','boundary','timeout'):
                assert original[key]==row[key], ('exact repeat',key)
    b_gain = safe(inspected['B','student'][0]) and not safe(inspected['B','base'][0])
    a_gain = safe(inspected['A','student'][0]) and not safe(inspected['A','base'][0])
    assert m['repeat_case'] == ('B' if b_gain or not a_gain else 'A')
    diagnostics = {}
    for case in ('A','B'):
        baseline, base_features, bases = inspected[case,'base'][1:]
        diagnostics[case] = {}
        for arm in ('student','lookup'):
            _, record, features, _ = inspected[case,arm]
            diagnostics[case][arm] = diagnose(q,delta,labels,train,baseline,base_features,bases,record,features,arm)
    C.save(C.OUT/'audit.json',dict(state='PASS', independent_old_gate=retained, replay_decisions=native_decisions,
           records=len(m['records']), physics_added=0, exact_repeat_case=m['repeat_case'], diagnostics=diagnostics))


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
                dict(preflight=preflight,main=main,audit=audit)[mode](C.protocol())
            C.guard(mode, full=True)
    except BaseException:
        C.save(C.OUT/f'{mode}_failure.json',dict(error=traceback.format_exc(),epoch=time.time()))
        raise


if __name__ == '__main__':
    entry()

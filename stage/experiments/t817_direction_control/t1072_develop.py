"""Bounded longitudinal response supervision on three existing development cohorts."""
import fcntl
import hashlib
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import t1067_motion as mo
import t1071_reader as prev
import t1071_stats as stats
import t1072_residual as response
from t1069_align import align
from t1071_reader import (D, E, R, IdleGPU, _ledger, _receipt, _retired, _sha, base,
                          confirm, fixed, guard, read, s, t, workers, write)

HERE = Path(__file__).resolve()
C = R/'t1067_pose'
G = R/'t1069_align'
H = R/'t1071_cross'
AUTH = s.pilot.AUTH = D/'T1072_PAIR_AUTHORIZATION.json'
OUT = s.pilot.OUT = R/'t1072_pair'
ROLES = ['zero', 'verify', 'prefix', 'prefixqr', 'solve', 'solveqr', 'freeze', 'revisit', 'audit', 'close']
BATCHES = [1048, 1051, 1054]
FILES = [HERE, E/'t1072_chain.sh', D/'T1072_PAIR_PROTOCOL.md', D/'T1071_FACTOR_RESULTS.md',
         E/'t1072_residual.py', E/'t1071_reader.py', E/'t1071_stats.py', E/'t1069_align.py',
         E/'t1067_motion.py', E/'t1057_risk.py', E/'t1065_margin.py', E/'t1005_beams.py',
         E/'t1006_readback.py', E/'t990_confirm.py', E/'t988_workers.py', E/'t934_workers.py',
         E/'t917_learn.py', E/'t913_pilot.py', Path(s.leases.__file__),
         Path(fixed.base.resources.resource_isolation.__file__)]


def trace(i):
    block, slot = divmod(i % 64, 16)
    return R/f't{BATCHES[i//64]}_factor'/f'sequence/slot{(slot-block)%16}/{block}/trace.npz'


def prepare(dry):
    guard()
    assert not AUTH.exists() and not OUT.exists()
    assert workers._resources()[0] == workers.CORES and workers.available_gib() >= 10
    files = FILES.copy()
    for root, tag, expected in (
        (C, 'T1067_POSE', '373bbc01b549aacec413071b4ee98fea63ce47f697f60b9eab2d4123bde87dfe'),
        (G, 'T1069_ALIGNMENT', '0a1fd3f4b175220d0397ceb25af516a2eb5642d8e9843726436e274a7af82361'),
        (H, 'T1071_FACTOR', 'e7eadd417cff0c492ec4fccdca553151d209b7b576486c18fe3b6d67e4fcf1f4')):
        auth = D/f'{tag}_AUTHORIZATION.json'
        reg = read(auth)
        assert _retired(reg['service_pid'], reg['service_ticks'])
        assert _receipt(root, auth, guard)['sha256'] == expected
        for f in root.rglob('START.json'):
            who = read(f)
            assert _retired(who['pid'], who['ticks']) and read(f.parent/'END.json')['state'] == 'PASS'
        files += [auth, root/'LOCAL_READBACK.json', root/'audit/RESULT.json']
    for n in BATCHES:
        cardfile = D/f'T{n}_FACTOR_AUTHORIZATION.json'
        files.append(cardfile)
        cards = read(cardfile)['cards']
        for i in range(64):
            if i % 4 >= 2:
                continue
            a, b = [cards[f'L{j:02d}'] for j in (i, i + 2)]
            assert all(a[k] == b[k] for k in ('pose', 'org', 'goal', 'radii', 'policy_sha'))
            assert a['paths'][::2] == b['paths'][::2] and a['paths'][1][0] == b['paths'][1][0]
            assert abs(a['paths'][1][1][2]) < abs(b['paths'][1][1][2])
    files += [C/f'{k}/RESULT.json' for k in ('observations', 'labels', 'estimate')]
    files += [G/f'{k}/RESULT.json' for k in ('dev', 'devqr', 'calibrate')]
    files += [R/'t1057_split/vector.json', R/'t1057_split/scalar.json', R/'t1065_cal/estimate/RESULT.json']
    files += [H/'FORECAST.json', H/'cold_forecast/RESULT.json', H/'read/RESULT.json', H/'recount/RESULT.json']
    files += [trace(i) for i in range(192)] + [prev.loc(i, 3)/'trace.npz' for i in range(64)]
    pins = {base.pin(f): _sha(f) for f in files}
    prior_pins = read(D/'T1067_POSE_AUTHORIZATION.json')['inputs']
    for f in [trace(i) for i in range(192)] + [R/'t1057_split/vector.json', R/'t1057_split/scalar.json', R/'t1065_cal/estimate/RESULT.json']:
        assert pins[base.pin(f)] == prior_pins[base.pin(f)]
    assert response.synthetic()['passed']
    print('preflight passed', len(pins), flush=True)
    if dry:
        return
    pid = int(os.environ['STAGE_SERVICE_PID'])
    write(AUTH, dict(service_pid=pid, service_ticks=fixed.base.service.startticks(pid),
          start_ns=time.time_ns(), inputs=pins, roles=ROLES, cpus=workers.topology(),
          seconds=1800, bytes_max=96*2**20, batches=BATCHES, physics=0, actor_updates=0,
          optimizer_steps=0, solves_per_path=512, threshold_m=.05, pair_weight=1., ridge=.01))
    OUT.mkdir()


def prefix_worker(work, reg, role, slot):
    cold = role == 'prefixqr'
    data = read(C/('labels' if cold else 'observations')/'RESULT.json')
    aligned = read(G/('devqr' if cold else 'dev')/'RESULT.json')
    rows = []
    for i in range(slot, 192, 16):
        guard()
        f = trace(i)
        assert reg['inputs'][base.pin(f)] == _sha(f)
        with np.load(f, allow_pickle=False) as z:
            x = z['states'][:19]
        a = align(x, cold)
        confirm(a, aligned[i]['d'])
        assert data[i]['i'] == aligned[i]['i'] == i
        original = mo.describe(x, cold)['x']
        confirm(original, data[i]['d']['x'])
        rows.append(dict(i=i, x=response.design(x, a, original, cold)))
    return dict(cpu=workers.topology()[slot], rows=rows)


def solve(cold):
    data = read(C/('labels' if cold else 'observations')/'RESULT.json')
    alignment = read(G/('devqr' if cold else 'dev')/'RESULT.json')
    baseline = read(C/'audit/RESULT.json')['summary'] if cold else read(C/'estimate/RESULT.json')
    x = np.asarray([r['x'] for r in s.end('prefixqr' if cold else 'prefix')])
    labels = np.full((192, 2, 32), np.nan)
    for i, row in enumerate(data):
        for j, seq in enumerate(row['poses']):
            labels[i, j, :len(seq)] = np.array(seq)[:, 0]
    assert x.shape == (192, 29) and np.isfinite(labels[:, :, :12]).all()
    folds = []
    rows = []
    for b in range(4):
        guard()
        train = np.flatnonzero(np.arange(192)//64 != b)
        test = np.flatnonzero(np.arange(192)//64 == b)
        assert not set(train//8).intersection(test//8)
        model = response.fit(x, labels, train, cold)
        folds.append(dict(train=train.tolist(), model=model))
        for i in test:
            guard()
            entry = dict(i=int(i))
            for key, lon in response.estimate(model, x[i], cold).items():
                pose = response.change_pose(baseline['rows'][i]['pose'], lon)
                values = mo.gaps(alignment[i]['d'], mo.interp(pose, cold), cold)
                entry[key] = dict(lon=lon[:, :12].tolist(), values=values)
            rows.append(entry)
    q = {}
    for key in response.VARIANTS:
        if cold:
            q[key] = [max([0.] + [(r[key]['values'][j] - .05)/a['scale']
                      for r, a, y in zip(rows, alignment, data, strict=True) if y['future'][j] < .05])
                      for j in range(4)]
        else:
            actual = np.asarray([r['future'] for r in data])
            val = np.asarray([r[key]['values'] for r in rows])
            scale = np.asarray([r['scale'] for r in alignment])[:, None]
            q[key] = np.where(actual < .05, (val - .05)/scale, 0.).max(0).clip(0).tolist()
    fixed_q = read(G/'calibrate/RESULT.json')['qr' if cold else 'main']['motion']
    frozen = dict(model=folds[3]['model'], margins=q, fixed_a=fixed_q[2:])
    pose = np.array([r['pose'] for r in baseline['rows']])[:, :, :12, 0]
    scores = metrics(labels[:, :, :12], pose, rows, cold)
    old = read(R/'t1057_split'/('scalar.json' if cold else 'vector.json'))['output']['folds']
    history = read(R/'t1065_cal/estimate/RESULT.json')['folds']
    for i, (row, a) in enumerate(zip(rows, alignment, strict=True)):
        b, u = str(i//64), i % 64
        prior = dict(**old[b]['hold'][u], **history[b]['pred'][u])
        ref = mo.decide(a['motion'] | dict(scale=a['scale']), prior, fixed_q)
        row['old'] = ref['calibrated']
        row['truth'] = data[i]['truth']
        for key in response.VARIANTS:
            z = mo.decide(dict(value=row[key]['values'], scale=a['scale']), prior, q[key])
            row[key]['allow'] = [z['calibrated'][0], ref['calibrated'][1]]
            row[key]['both'] = z['calibrated']
    return dict(folds=folds, rows=rows, metrics=scores, frozen=frozen)


def metrics(target, old, rows, cold):
    results = {}
    for b, batch in enumerate([*BATCHES, 'all']):
        ids = np.arange(192) if b == 3 else np.arange(64*b, 64*(b+1))
        low = ids[ids % 4 < 2]
        def delta(y):
            if cold:
                return np.array([(y[i+2] - y[i])*1000 for i in low])
            return (y[low+2] - y[low])*1000
        obs = delta(target)
        pred = dict(zero=np.zeros_like(obs), old=delta(old))
        for key in response.VARIANTS:
            pred[key] = delta(np.array([r[key]['lon'] for r in rows]))
        def rms(z):
            return np.sqrt(np.mean(z*z, axis=(0, 2))).tolist()
        table = {}
        for key, val in pred.items():
            err = val - obs
            table[key] = dict(rmse=rms(err), amplitude=rms(val),
                absolute_median=np.median(abs(err), axis=(0, 2)).tolist(),
                absolute_p90=np.quantile(abs(err), .9, axis=(0, 2)).tolist(),
                sign_hits=((np.sign(val) == np.sign(obs)) & (abs(obs) > 1e-6)).sum((0, 2)).tolist())
        results[str(batch)] = dict(observed=rms(obs), table=table,
            directions=(abs(obs) > 1e-6).sum((0, 2)).tolist(), pairs=len(low),
            passed=all(table['paired']['rmse'][0] < table[k]['rmse'][0] for k in ('old', 'zero', 'direct')))
    return results


def gpu_verify(summary):
    with (R.parent/'.stage_gpu.lock').open('rb') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return dict(enabled=False, reason='busy')
        gpu = IdleGPU()
        if not gpu.meta['enabled']:
            return gpu.meta
        import torch
        def tensor(v):
            return torch.as_tensor(np.asarray(v), dtype=torch.float64, device='cuda')
        features = tensor([r['x'] for r in s.end('prefix')])
        for b in range(3):
            gpu.check()
            m = summary['folds'][b]['model']
            sel = slice(64*b, 64*b + 64)
            z = (features[sel] - tensor(m['center']))/tensor(m['scale'])
            z = torch.cat([torch.ones_like(z[:, :1]), z], 1)
            for key in response.VARIANTS:
                w = tensor(m['weights'][key])[:, :12]
                got = tensor(mo.BASE[:, :12, 0]) + torch.einsum('nc,akc->nak', z, w)
                np.testing.assert_allclose(got.cpu().numpy(), [r[key]['lon'] for r in summary['rows'][sel]],
                                           atol=1e-10, rtol=0)
        gpu.check()
        return dict(**gpu.meta, verified_knots=192*2*12*2)


def revisit(cold):
    frozen = read(OUT/'FROZEN.json')['qr' if cold else 'main']
    baseline = read(H/'cold_forecast/RESULT.json') if cold else read(H/'FORECAST.json')['rows']
    rows = []
    for i, r in enumerate(baseline):
        guard()
        with np.load(prev.loc(i, 3)/'trace.npz', allow_pickle=False) as z:
            x = z['states'][:19]
        assert hashlib.sha256(x.tobytes()).hexdigest() == r['obs19']
        new = response.forecast(frozen, r, x, cold)
        rows.append(new)
    raw = read(H/'read/RESULT.json')
    evaluate = stats.scalar if cold else stats.vector
    tables = {key: evaluate(raw, [row | out[key] for row, out in zip(baseline, rows, strict=True)])
              for key in ('direct', 'paired', 'shadow')}
    assert tables['paired']['truth'] == read(H/'recount/RESULT.json')['stats']['truth']
    return dict(rows=rows, tables=tables)


def execute(role, spec):
    if role in ('zero', 'verify'):
        return response.synthetic()
    if role in ('prefix', 'prefixqr'):
        parts = workers.supervise(OUT/role, spec, role, HERE)
        assert [p['cpu'] for p in parts] == workers.topology()
        rows = sorted([v for p in parts for v in p['rows']], key=lambda r: r['i'])
        assert [r['i'] for r in rows] == list(range(192))
        return rows
    if role in ('solve', 'solveqr'):
        return solve(role == 'solveqr')
    if role == 'freeze':
        a, b = s.end('solve'), s.end('solveqr')
        confirm(a, b)
        confirm(s.end('prefix'), s.end('prefixqr'))
        write(OUT/'FROZEN.json', dict(main=a['frozen'], qr=b['frozen']))
        return dict(sha=_sha(OUT/'FROZEN.json'), gpu=gpu_verify(a),
                    mechanism=all(a['metrics'][str(k)]['passed'] for k in BATCHES))
    assert s.end('freeze')['sha'] == _sha(OUT/'FROZEN.json')
    if role == 'revisit':
        return revisit(False)
    assert role == 'audit'
    independent = revisit(True)
    confirm(independent, s.end('revisit'))
    logs = {k: _ledger(OUT/k, read(OUT/k/'SAMPLING.json')) for k in ('prefix', 'prefixqr')}
    return dict(state='AUDIT_PASS', summary=s.end('freeze'), ledger=logs, tables=independent['tables'],
                physics=0, optimizer_steps=0, actor_updates=0, solves_per_path=512)


def main(role):
    guard()
    if role in ('dry', 'prepare'):
        return prepare(role == 'dry')
    spec = read(AUTH)
    assert spec['roles'] == ROLES and time.time_ns() - spec['start_ns'] < spec['seconds'] * 10**9
    assert int(os.environ['STAGE_SERVICE_PID']) == spec['service_pid']
    assert not _retired(spec['service_pid'], spec['service_ticks'])
    s.leases.verify_inputs(spec)
    if role != 'zero':
        s.end(ROLES[ROLES.index(role)-1])
    if role == 'close':
        assert s.end('audit')['state'] == 'AUDIT_PASS'
        files = [AUTH, *FILES, *sorted(p for p in OUT.rglob('*') if p.is_file())]
        assert sum(f.stat().st_size for f in files) < spec['bytes_max'] - 2**20
        t.receipt(files, OUT/'LOCAL_READBACK.json')
        return
    s.l.record(OUT/role, lambda: execute(role, spec))


if __name__ == '__main__':
    assert __debug__
    role = sys.argv[1]
    if role == 'worker':
        workers.worker(sys.argv[2], int(sys.argv[3]), prefix_worker)
    else:
        with (R/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            assert role in ['dry', 'prepare', *ROLES]
            assert not (OUT/role).exists() and not (OUT/'LOCAL_READBACK.json').exists()
            assert not list(OUT.rglob('FAIL*')) and not (OUT/'STOP').exists()
            try:
                main(role)
                print(role, 'PASS', flush=True)
            except BaseException:
                if OUT.exists():
                    write(OUT/('FAILURE_' + role + '.json'), dict(error=traceback.format_exc()))
                raise


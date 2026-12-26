"""T1038 frozen readout audit. No fitting, actor update, or simulator call."""
from __future__ import annotations
import fcntl, hashlib, json, math, os, subprocess, sys, time
from pathlib import Path
import numpy as np
import t1035_audit as old
import t1038_readout as readout
from t1026_early import s, workers, guard, write, read, R, D, E, base, fixed, t
from t990_confirm import _sha, _retired, _counts, _ledger

ROOT = Path('/home/linghu/Documents/Codex/2026-10-30/new-chat/winkun')
H = R/'t1037_factor'
PRE = R/'t1035_evidence'
OUT = R/'t1038_evidence'
REG = D/'T1037_FACTOR_AUTHORIZATION.json'
AUTH = D/'T1038_SEPARATE_AUTHORIZATION.json'
FROZEN = PRE/'FROZEN.json'
FROZEN_SHA = '139cb2c7294bd7df1b88fe1f575c0ea61b25b6f16f8af5fe1c25cc1fb6a9a6fe'
ARMS = ['center','base','advance','unbraked']
HERE = Path(__file__).resolve()
old.H, old.PRE, old.OUT, old.REG = H, PRE, OUT, REG
old.s.pilot.OUT = OUT
old.s.pilot.AUTH = AUTH
old.clone_read = lambda i, base: (None, None)

def prior():
    assert not OUT.exists() and not AUTH.exists()
    assert _sha(REG) == '8866aef633930e88bed30fdb68cd65fe9219cb4cf4f02c80c160550f52832a5a'
    assert _sha(H/'LOCAL_READBACK.json') == 'bd298dcc3b08f0370665ea74d7d869bf2ca9de91d3110bb2ccc5dc1fd498a203'
    assert _retired(read(REG)['service_pid'], read(REG)['service_ticks'])
    q = read(H/'audit/RESULT.json')
    assert q['state'] == 'AUDIT_PASS' and q['actor_updates'] == 0 and q['missing'] == 0
    assert _sha(FROZEN) == FROZEN_SHA
    t.check_receipt(H/'LOCAL_READBACK.json')
    t.check_receipt(PRE/'LOCAL_READBACK.json')
    files = [HERE, E/'t1038_readout.py', E/'t1035_audit.py',
             E/'t1035_risk.py', E/'t1038_audit.py',
             E/'t1007_features.py', D/'T1037_HANDOFF.md',
             D/'T1037_FACTOR_PROTOCOL.md', D/'T1037_FACTOR_SOURCES.md',
             REG, H/'LOCAL_READBACK.json', PRE/'FROZEN.json',
             PRE/'LOCAL_READBACK.json', D/'T1036_DIAGNOSTIC_RESULTS.md']
    inputs = {base.pin(p): _sha(p) for p in files}
    meta = dict(inputs=inputs, physical_receipt=_sha(H/'LOCAL_READBACK.json'),
                physical_processes=58, test='T1037-new-layouts', test_i=[0,63],
                frozen=FROZEN_SHA, fit_max=0, optimizer_steps=0, actor_updates=0,
                physics=0, start_ns=time.time_ns(), cpu=workers.topology(),
                bytes_max=64*2**20, seconds=3600, roles=['zero','verify','test_read','forecast','read','check'])
    write(AUTH, meta)
    OUT.mkdir()
    return meta

def synthetic():
    assert _sha(FROZEN) == FROZEN_SHA
    assert len(read(REG)['cards']) == 64
    assert not list(H.rglob('FAIL*')) and not (H/'STOP').exists()
    return dict(frozen=FROZEN_SHA,starts=64,trajectories=256,fit=0,actor_updates=0,physics=0)

def valid04(i, cold):
    # The 0.4 s observability check is read-only and never substitutes for the formal 0.2 s input.
    p = old.loc(i, 0)/'trace.npz'
    with np.load(p, allow_pickle=False) as z:
        x = z['states']
    from t1007_features import arc
    return [arc(x[[0,0,0,0,0,2]].astype(float), person, cold) is not None for person in (0,1)]

def unit(work, d, role, slot):
    if role == 'test_read':
        out = []
        for i in range(slot, 64, 16):
            guard()
            a = old.observation_only(i, False)
            b = old.observation_only(i, True)
            out.append(dict(primary=a, cold=b, valid04=valid04(i, False), valid04_cold=valid04(i, True)))
        return out
    if role == 'read':
        spec = read(REG)
        proof = read(H/'verify/RESULT.json')
        records = read(H/'score/RESULT.json')['rows']
        raw = {(r['key'], r['arm']): r for r in records}
        out = []
        for slot_i in range(slot, 64, 8):
            guard()
            for i in (slot_i, slot_i+1):
                rec, _ = old.read_one(i, spec, proof, raw)
                assert rec['clone'] is None
                out.append(rec)
        return out
    raise AssertionError(role)

def run_read(role, d):
    if role == 'test_read':
        work = OUT/role; rows = [v for arr in workers.supervise(work, d, role, HERE) for v in arr]
        rows = sorted(rows, key=lambda v: v['primary']['i'])
        assert [v['primary']['i'] for v in rows] == list(range(64))
        return rows
    work = OUT/role; rows = [v for arr in workers.supervise(work, d, role, HERE) for v in arr]
    rows = sorted(rows, key=lambda v: v['i'])
    assert [v['i'] for v in rows] == list(range(64))
    old.prefixes(rows)
    return rows

def score_forecast(data):
    frozen = read(FROZEN)
    left = readout.score([r['primary'] for r in data], frozen['model'], False)
    right = readout.score([r['cold'] for r in data], frozen['shadow'], True)
    readout.verify(left, right)
    for i in range(0,64,8):
        for side in (0,1):
            inds = list(range(i+side, i+8, 2))
            assert len({data[j]['primary']['early_hash'] for j in inds}) == 1
            assert all(left[j]['early'] == left[inds[0]]['early'] for j in inds)
    for x in left:
        if x['late'] is not None:
            v = x['late']
            assert np.array_equal((np.asarray(v['separate']) >= .05) & ~np.asarray(v['reject']),
                                  (np.asarray(v['joint']) >= .05) & (float(v['breach']) < .5))
    return left

def sign(x):
    return (x > 1e-9).astype(int) - (x < -1e-9).astype(int)

def bootstrap(delta, valid, layouts, seed=1037):
    rng = np.random.default_rng(seed)
    strata = sorted(set(layouts))
    groups = [np.flatnonzero(np.asarray(layouts)==k) for k in strata]
    ix = np.hstack([rng.choice(g, size=(10000, len(g)), replace=True) for g in groups])
    z = np.asarray(delta, float).reshape(8,8)
    v = np.asarray(valid, bool).reshape(8,8)
    a = np.sum(z[ix]*v[ix], axis=(1,2)); n = np.sum(v[ix], axis=(1,2))
    q = n > 0
    vals = a[q] / n[q]
    return dict(bounds=np.quantile(vals, [0.025,0.975]).tolist() if q.any() else [None,None], empty=int((~q).sum()))

def evaluate(rows, pred):
    assert len(rows) == len(pred) == 64
    gaps = np.array([[min(x['gap']) for x in r['arms']] for r in rows], float)
    valid = np.array([pred[i]['late'] is not None and all(r['arms'][j]['future'] is not None for j in (2,3)) for i,r in enumerate(rows)])
    truth = gaps[:,2] - gaps[:,3]
    temporal = np.array([min(*p['late']['history'], *p['late']['future'][0]) - min(*p['late']['history'], *p['late']['future'][1]) if valid[i] else 0. for i,p in enumerate(pred)])
    separate = np.array([p['late']['separate'][1]-p['late']['separate'][0] if valid[i] else 0. for i,p in enumerate(pred)])
    joint = np.array([p['late']['joint'][1]-p['late']['joint'][0] if valid[i] else 0. for i,p in enumerate(pred)])
    def metrics(x):
        e = 1000*(x-truth)
        ok = valid
        direction = sign(x)
        target = sign(truth)
        return dict(n=int(ok.sum()), mae=float(np.abs(e[ok]).mean()), rmse=float(np.sqrt(np.mean(e[ok]**2))),
                    correct=np.flatnonzero(ok & (direction==target) & (target!=0)).tolist(),
                    opposite=np.flatnonzero(ok & (direction*target<0)).tolist(),
                    missed=np.flatnonzero(ok & (direction==0) & (target!=0)).tolist(),
                    ties=np.flatnonzero(ok & (direction==0) & (target==0)).tolist(),
                    spurious=np.flatnonzero(ok & (direction!=0) & (target==0)).tolist())
    contact = np.array([[r['arms'][j]['contact'] is not None for j in (3,2)] for r in rows])
    hit = np.array([[p['late']['hit'][0]>=.5, p['late']['hit'][1]>=.5] if p['late'] else [False,False] for p in pred])
    reject = np.array([[p['late']['reject'][0], p['late']['reject'][1]] if p['late'] else [False,False] for p in pred])
    sep_release = np.array([[p['late']['separate'][0]>=.05, p['late']['separate'][1]>=.05] if p['late'] else [False,False] for p in pred]) & ~reject
    joint_release = np.array([[p['late']['joint'][0]>=.05, p['late']['joint'][1]>=.05] if p['late'] else [False,False] for p in pred]) & ~np.array([[p['late']['breach']>=.5,p['late']['breach']>=.5] if p['late'] else [False,False]])
    assert np.array_equal(sep_release, joint_release)
    diff = 1000*(temporal-separate)
    return dict(state='AUDIT_PASS',n=64,valid=int(valid.sum()),missing=np.flatnonzero(~valid).tolist(),
                temporal=metrics(temporal), separate=metrics(separate), joint=metrics(joint),
                rmse_gain_bootstrap=bootstrap(diff,valid,[r['layout'] for r in rows]),
                true_contact=[int(contact[:,j].sum()) for j in range(2)],
                predicted_contact=[int(hit[:,j].sum()) for j in range(2)],
                false_positive=[np.flatnonzero(hit[:,j] & ~contact[:,j]).tolist() for j in range(2)],
                release_equal=True, actor_updates=0, optimizer_steps=0,
                valid04=[i for i,p in enumerate(pred) if all(p is not None and p.get('early') is not None for _ in [0])])

def main(role):
    if role == 'prepare':
        prior(); return
    d = read(AUTH); s.leases.verify_inputs(d)
    assert role in d['roles'] and not (OUT/role).exists() and not list(OUT.rglob('FAIL*'))
    if role != 'zero':
        s.end(d['roles'][d['roles'].index(role)-1])
    if role in ('zero','verify'):
        result = synthetic()
    elif role in ('test_read','read'):
        work=OUT/role
        work.mkdir()
        write(work/'START.json', dict(pid=os.getpid(),ticks=fixed.base.service.startticks(os.getpid()),auth=fixed.sha(AUTH),cpu=14))
        try:
            result=run_read(role,d)
            write(work/'RESULT.json',result)
            write(work/'END.json',dict(state='PASS',seconds=0,wait=0))
        except BaseException:
            write(work/'FAILED.json',dict(error=''.join(__import__('traceback').format_exc())))
            raise
    elif role == 'forecast':
        data = s.end('test_read')
        left = score_forecast(data)
        write(OUT/'FORECAST.json', dict(predictions=left, frozen=FROZEN_SHA, test_sha=_sha(OUT/'test_read/RESULT.json')))
        result = dict(n=64, frozen=FROZEN_SHA, actor_updates=0, fit=0)
    elif role == 'check':
        rows = s.end('read')
        pred = read(OUT/'FORECAST.json')['predictions']
        result = evaluate(rows,pred)
        # Independent recount process reads the frozen JSON only.
        write(OUT/'RECOUNT_INPUT.json', dict(rows=rows, predictions=pred))
    else:
        raise AssertionError(role)
    result = s.l.record(OUT/role, lambda: result) if role in ('zero','verify','forecast','check') else result
    if role == 'check':
        write(OUT/'RESULT.json', result)
    print(role, 'PASS', flush=True)

if __name__ == '__main__':
    assert __debug__
    if sys.argv[1] == 'worker':
        workers.worker(sys.argv[2], int(sys.argv[3]), unit)
    else:
        with (R/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:
                main(sys.argv[1])
            except BaseException:
                if OUT.exists() and not (OUT/'LOCAL_READBACK.json').exists():
                    write(OUT/('FAILURE_'+sys.argv[1]+'.json'), dict(error=''.join(__import__('traceback').format_exc())))
                raise

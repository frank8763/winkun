"""Read-only scientific checks on sealed longitudinal forecasts and raw Stage records.

All geometric decompositions use future measurements only for retrospective attribution.
No interpolation or timing from the physical file enters a forecast.
"""
import fcntl
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
from paper_t1068 import assemble, factor
from t1071_reader import (D, R, ROOT, _ledger, _receipt, _retired, _sha, _unpack,
                         guard, read, s)
import t1071_stats as stats
import t1073_terms as terms
from t1035_risk import confirm
import t1073_ledger as recovery
from t1071_reader import t
from t1073_ledger import ALT

OLD, DEV, NEW = R/'t1071_cross', R/'t1072_pair', R/'t1073_cross'
PAPER = R/'t1073_paper'
KEYS = ('frozen', 'direct', 'paired', 'shadow')
SLOW = np.array([i for i in range(64) if i % 4 < 2])
FAST = SLOW + 2


def original_receipt(root):
    return ALT/'ORIGINALS.json' if root==NEW else root/'LOCAL_READBACK.json'


def independent_records(root):
    f=read(root/'FORECAST.json')['rows'];raw=read(ALT/'read/RESULT.json')
    assert root==NEW
    score={(z['key'],z['arm']):z for z in read(root/'score/RESULT.json')['rows']}
    records=[]
    for i,(p,r) in enumerate(zip(f,raw,strict=True)):
        guard();assert i==p['i']==r['i']
        arms=[];target=[]
        for h,z in enumerate(r['arms']):
            sr=score[f'L{i:02d}',z['arm']]
            assert sr['gap']==z['gap']+[z['third']] and sr['outcome']==z['outcome']
            arms.append(dict(gaps=sr['gap'],arrive=sr['goal'],end=sr['outcome'],contact=sr['contact'],steps=sr['steps'],future=z['future'],history=z['pre']))
        for h in [3,2]:
            folder=ROOT/score[f'L{i:02d}',r['arms'][h]['arm']]['source']
            assert folder.is_relative_to(root)
            done=read(folder/'DONE.json')
            assert _sha(folder/'trace.npz')==done['hashes']['trace.npz']
            with np.load(folder/'trace.npz',allow_pickle=False) as z:
                x=z['states'][:19];pose=z['poses'][:31]
            assert hashlib.sha256(x.tobytes()).hexdigest()==p['obs19']
            b=np.frombuffer(_unpack(folder,done,'physics.f64',136),'<f8').reshape(-1,17)
            tr=b[1799:3000:100,:3];assert tr.shape==(13,3) and np.array_equal(tr,pose[18:31])
            diff=tr[1:]-tr[0];angle=tr[0,2];c=math.cos(angle);sn=math.sin(angle)
            pt=diff@np.array([[c,-sn,0],[sn,c,0],[0,0,1.]])
            w=(pose[19:,0]-pose[18,0]+1j*(pose[19:,1]-pose[18,1]))*np.exp(-1j*pose[18,2])
            np.testing.assert_allclose(pt,np.c_[w.real,w.imag,pose[19:,2]-pose[18,2]],atol=1e-14,rtol=0)
            target.append(pt.tolist())
        pred=dict(old=p['reference'],main=p['original'],motion=p,straight=p['straight'])
        record=dict(i=i,arms=arms,target=target,theta=float(pose[18,2]-pose[0,2]),prefix=np.c_[x[:,:56],x[:,117:119]].tolist(),
               old_yaw=p['features'][0][10]*p['features'][0][2],sealed={k:z['joint'] for k,z in pred.items()},decisions={k:z['calibrated'] for k,z in pred.items()})
        records.append(record)
    return records


def records_from(root):
    return independent_records(root) if root==NEW else assemble.data(root)


def offline_verify(reg):
    from t1073_offline import original_check, REG, end
    fix=read(REG)
    assert _retired(fix['service_pid'],fix['service_ticks'])
    assert not list(ALT.glob('FAIL*'))
    s.leases.verify_inputs(reg)
    s.leases.verify_inputs(fix)
    for path in (ALT/'ORIGINALS.json',ALT/'LOCAL_READBACK.json'):
        t.check_receipt(path)
    log=original_check()
    for k in ('read','matrix','scalar','recount'):end(k)
    q=end('recount')
    assert q['state']=='OFFLINE_AUDIT_PASS' and q['original_state']=='FAILED_AUDIT_LEDGER'
    assert q['ledger']==log and not q['additional_steps'] and not q['actor_updates']
    receipt=read(ALT/'ORIGINALS.json')
    assert receipt['bytes']<reg['bytes_max']
    assert {ROOT/f['path'] for f in receipt['members']}=={recovery.AUTH,*[p for p in NEW.rglob('*') if p.is_file()]}
    return dict(items=len(receipt['members']),bytes=receipt['bytes'],sha256=_sha(ALT/'ORIGINALS.json'),
                starts=len(list(NEW.rglob('START.json'))), inputs=len(reg['inputs']),ledger=log,gpu=q['gpu'],
                original_state=q['original_state'],offline_state=q['state'],offline_sha=_sha(ALT/'LOCAL_READBACK.json'))


def verify(path, registration):
    guard()
    reg = read(registration)
    assert _retired(reg['service_pid'], reg['service_ticks'])
    if path==NEW:return offline_verify(reg)
    assert not list(path.rglob('FAIL*')) and not (path/'STOP').exists()
    starts = list(path.rglob('START.json'))
    for f in starts:
        rec = read(f)
        assert rec['auth'] == _sha(registration) and _retired(rec['pid'], rec['ticks'])
        assert read(f.parent/'END.json')['state'] == 'PASS'
    s.leases.verify_inputs(reg)
    checked = _receipt(path, registration, guard)
    assert checked['bytes'] < reg['bytes_max']
    outcome = read(path/('audit' if path == DEV else 'recount')/'RESULT.json')
    assert outcome['state'] == 'AUDIT_PASS' and outcome['actor_updates'] == 0
    assert reg['optimizer_steps'] == 0
    for k, z in outcome['ledger'].items():
        assert z == _ledger(path/k, read(path/k/'SAMPLING.json'))
    if path != DEV:
        assert outcome['fit'] == 0 and not outcome['missing']
        assert _sha(path/'FORECAST.json') == read(path/'seal/RESULT.json')['sha']
        assert (path/'FORECAST.json').stat().st_mtime_ns <= (path/'seal/END.json').stat().st_mtime_ns
        assert (path/'seal/END.json').stat().st_mtime_ns < (path/'score/START.json').stat().st_mtime_ns
        assert read(path/'audit/RESULT.json')['physics'] <= reg['maximum']
    return dict(**checked, starts=len(starts), inputs=len(reg['inputs']),
                ledger=outcome['ledger'], gpu=(outcome['summary'] if path == DEV else outcome)['gpu'])


def rms(x):
    return float(np.sqrt(np.mean(x*x)))


def motion_report(actual, pred):
    """Use per-knot direction and a separate dot product per trajectory pair."""
    ids = np.flatnonzero(np.arange(len(actual)) % 4 < 2)
    y = (actual[ids+2] - actual[ids]) * 1000.
    assert y.shape == (len(ids), 12)
    out = {}
    for name, z in pred.items():
        x = (z[ids+2] - z[ids]) * 1000.
        e = x - y
        hit = (abs(y) > 1e-6) & (np.sign(x) == np.sign(y))
        dot = (x*y).sum(axis=1)
        sq = (e**2).mean(axis=1)
        out[name] = dict(rmse=rms(e), amplitude=rms(x), median=float(np.median(abs(e))),
                         p90=float(np.quantile(abs(e), .9)), sign_hits=int(hit.sum()),
                         positive_dot=int((dot>0).sum()), negative_dot=int((dot<0).sum()),
                         pair_rmse=np.sqrt(sq).tolist(), mean_delta_mm=x.mean(1).tolist(),
                         closer_than_zero=int((sq < (y*y).mean(1)).sum()))
    return dict(pairs=len(ids), observed=rms(y), mean_delta_mm=y.mean(1).tolist(),
                directions=int((abs(y)>1.e-6).sum()), methods=out)


def dev_report():
    v = read(DEV/'solve/RESULT.json')
    c = read(DEV/'solveqr/RESULT.json')
    confirm(v, c)
    labels = read(R/'t1067_pose/labels/RESULT.json')
    older = read(R/'t1067_pose/audit/RESULT.json')['summary']['rows']
    assert [r['i'] for r in labels] == [r['i'] for r in v['rows']] == list(range(192))
    result = {}
    for a, name in enumerate(('U', 'A')):
        y = np.array([r['poses'][a][:12] for r in labels])[:, :, 0]
        methods = {key:np.array([r[key]['lon'][a] for r in c['rows']]) for key in ('direct','paired')}
        methods['old'] = np.array([r['pose'][a][:12] for r in older])[:, :, 0]
        table = motion_report(y, methods)
        for k, row in table['methods'].items():
            ref = v['metrics']['all']['table'][k]
            for metric in ('rmse', 'amplitude', 'sign_hits'):
                np.testing.assert_allclose(row[metric], ref[metric][a], atol=1e-8, rtol=0)
        result[name] = table
    truth = np.asarray([r['truth'] for r in v['rows']], bool)
    result['safety'] = {}
    for key in ('old', 'direct', 'paired', 'shadow'):
        dec = np.asarray([r['old'] if key == 'old' else r['paired']['both'] if key == 'shadow'
                         else r[key]['allow'] for r in v['rows']], bool)
        result['safety'][key] = dict(positive=truth.sum(0).tolist(), kept=(truth&dec).sum(0).tolist(),
                                    false=(~truth&dec).sum(0).tolist(), exact=int((truth==dec).all(1).sum()))
    result['folds'] = v['metrics']
    result['terms'] = terms.development(DEV,R/'t1067_pose')
    return result


def times_at_minimum(root, rows, variants):
    """Use the actual instant of closest front approach for U, after 3.6 s."""
    raw = read(root/'score/RESULT.json')['rows']
    loc = {v['key']: ROOT/v['source'] for v in raw if v['arm']=='unbraked'}
    cases = []
    for i,r in enumerate(rows):
        guard()
        ep = loc[f'L{i:02d}']
        assert ep.is_relative_to(root)
        d = read(ep/'DONE.json')
        g = np.load(io.BytesIO(_unpack(ep,d,'geometry.npy',240)),allow_pickle=False)
        b = np.frombuffer(_unpack(ep,d,'physics.f64',136),'<f8').reshape(-1,17)
        k = int(g[1801:,20].argmin()) + 1801
        assert r['arms'][3]['future'][0] == g[k,20]
        x,y,h = b[1799,:3]
        delta = (b[k-1,0]-x) + 1j*(b[k-1,1]-y)
        true_x = float((delta*np.exp(-1j*h)).real)
        rel = (k-1800)/500.
        assert 0 < rel <= 6.4
        truth = [r['arms'][j]['arrive'] and min(r['arms'][j]['gaps'])>=.05 for j in (3,2)]
        row = dict(i=i, truth=truth, t=k/500., x_mm=1000*true_x, front_mm=1000*g[k,20],
                   observed_mm=[1000*min(r['arms'][j]['gaps']) for j in (3,2)])
        for key in KEYS[:3]:
            f = variants[key][i]
            curve = f['longitudinal'][0] if key!='frozen' else np.asarray(f['motion']['pose'])[0,:,0]
            pred = np.interp(rel, np.arange(33)*.2, np.r_[0.,curve])
            z = f['components'][2]
            lb = np.subtract(f['components'][:4], f['buffer'][:4])
            assert min(lb) == f['adjusted'][0]
            row[key] = dict(allow=f['calibrated'], lower_mm=1000*min(lb), limiting=int(lb.argmin()),
                            point_front_mm=1000*z, front_buffer_mm=1000*f['buffer'][2],
                            x_error_mm=1000*(pred-true_x), gap_error_mm=1000*(z-g[k,20]))
        cases.append(row)
    return cases


def decompose(cases, key):
    err = np.array([r[key]['gap_error_mm'] for r in cases])
    xe = np.array([r[key]['x_error_mm'] for r in cases])
    values = np.array([r['front_mm'] for r in cases])
    midpoint = .5*(err[SLOW]+err[FAST])
    delta = err[FAST]-err[SLOW]
    np.testing.assert_allclose(rms(err)**2, rms(midpoint)**2 + .25*rms(delta)**2, atol=1e-12, rtol=0)
    pairs = [dict(i=int(i), j=int(i+2), offset_mm=float(bias), delta_error_mm=float(diff),
                  actual_change_mm=float(values[i+2]-values[i]), predicted_change_mm=float(values[i+2]-values[i]+diff))
             for i,bias,diff in zip(SLOW,midpoint,delta,strict=True)]
    return dict(point_rmse=rms(err), offset_rmse=rms(midpoint), difference_rmse=rms(delta),
                offset_mse_fraction=(rms(midpoint)/rms(err))**2, x_rmse=rms(xe),
                residual_sum_rmse=rms(xe+err), pairs=pairs)


def panel(root):
    prior = root == OLD
    p = read(root/'FORECAST.json')['rows']
    records = records_from(root)
    checked = root if prior else ALT
    raw = read(checked/'read/RESULT.json')
    audit = read(checked/'recount/RESULT.json')
    if prior:
        alt = read(DEV/'revisit/RESULT.json')['rows']
        variants = {key:[v | a[key] for v,a in zip(p,alt,strict=True)] for key in KEYS[1:]}
        variants['frozen'] = p
        refs = dict(read(DEV/'audit/RESULT.json')['tables'],frozen=audit['stats'])
    else:
        variants = {key:[v | v[key] for v in p] for key in ('frozen','direct','shadow')}
        variants['paired'] = p
        refs = dict(audit['extra'], paired=audit['stats'])
    for key in ('straight','original'):
        variants[key] = [v | v[key] for v in p]
        refs[key] = audit['extra'][key]
    y = np.asarray([r['target'] for r in records])
    original = np.array([v['motion']['pose'] for v in p])[:,:,:12,0]
    results = {}
    for j,arm in enumerate(('U','A')):
        pred = dict(frozen=original[:,j])
        for name in ('direct','paired'):
            pred[name] = np.array([v['longitudinal'][j][:12] for v in variants[name]])
        results[arm] = motion_report(y[:,j,:,0],pred)
    checks = {}
    for key, vals in variants.items():
        reference = refs[key]
        confirm(stats.scalar(raw,vals),reference)
        confirm(stats.vector(raw,vals),reference)
        for r,v in zip(records,vals,strict=True):
            r['sealed']['motion'] = v['joint']
            r['decisions']['motion'] = v['calibrated']
        aux = factor.summarize(records)
        z = aux['rear']['motion']
        q = reference['tables']['calibrated']
        assert z['caught']==[i for i,j in q['swap']]
        assert z['fake']==sorted(z['fake']) and len(z['fake'])==reference['events']['swap']['false']
        assert abs(z['rmse']-1000*reference['ranks']['joint']['rmse'])<1e-7
        assert z['preserved']==[i for i,j in q['stable']]
        checks[key] = dict(kept=q['kept'], false=q['false'], lost=q['lost'], unsafe=q['unsafe'],
                           exact=len(q['exact']),rank=reference['ranks']['joint'],events=reference['events'],
                           contrasts={k:m['motion'] for k,m in aux.items()})
    cases = times_at_minimum(root,records,variants)
    results['terms'] = terms.panel(root,p,records,variants,read(DEV/'FROZEN.json')['main']['model'])
    assert all(c['paired']['allow'][1]==c['frozen']['allow'][1] for c in cases)
    changes = [c['i'] for c in cases if c['paired']['allow']!=c['frozen']['allow']]
    d = {key:decompose(cases,key) for key in KEYS[:3]}
    return dict(**results, methods=checks, safe=audit['stats']['safe'], by_arm=audit['by_arm'],
                changes=changes, decomposition=d, cases=cases,
                after_six=sum(c['t']>6 for c in cases),truth=refs['paired']['truth'])


def main():
    specs = [(OLD, D/'T1071_FACTOR_AUTHORIZATION.json'), (DEV, D/'T1072_PAIR_AUTHORIZATION.json'),
             (NEW, D/'T1073_FACTOR_AUTHORIZATION.json')]
    s.pilot.OUT, s.pilot.AUTH = specs[-1]
    receipts = {h.name:verify(h,a) for h,a in specs}
    reg = read(specs[-1][1])
    assert reg['pair_sha']==_sha(DEV/'FROZEN.json')==read(NEW/'FORECAST.json')['pair_sha']
    assert reg['layout_seed']==2026121773
    dev=dev_report()
    old=panel(OLD)
    new=panel(NEW)
    assert sum(receipts[h.name]['bytes'] for h in (NEW,DEV)) + 32*2**20 < 2**30
    return dict(development=dev, retrospective=old, independent=new, receipts=receipts,
                preregistered_gates=read(ALT/'recount/RESULT.json')['gates'],
                actor_updates=0, extra_physics=0, extra_fits=0, remote_readback=False)


if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        result=main()
        PAPER.mkdir(exist_ok=True)
        target=PAPER/'NUMERICAL_CHECK.json'
        if target.exists():
            assert read(target)==result
        else:
            with target.open('x') as out:
                json.dump(result,out,ensure_ascii=False,indent=2,allow_nan=False)
                out.write('\n')
        print('PASS', _sha(target), result['preregistered_gates'])


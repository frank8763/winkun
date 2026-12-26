"""T949 read-only event recount and post hoc sensor checks. No simulation or fitting."""
import fcntl
import math
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import t949_transfer as run
from t949_transfer import (OUT, AUTH, FIT, guard, fixed, base, score, end, read, write, t, pred)

HERE = Path(__file__).resolve()
DEST = fixed.RUNS / 't949_report'


def local_centers(row, c, a, z):
    """Observed sensor geometry for analysis only, never passed to the predictor."""
    centers = np.vstack([np.asarray(c['org']).reshape(1, 6), a[99:-1:100, 7:13]]).reshape(-1, 3, 2)
    dx, dy = (centers - z['poses'][:, None, :2]).transpose(2, 0, 1)
    yaw = z['poses'][:, 2:3]
    return np.stack([dx*np.cos(yaw)+dy*np.sin(yaw), dy*np.cos(yaw)-dx*np.sin(yaw)], axis=-1)


def history(z, ref, targets, centers, ks):
    # Inspect identities only after reproducing the archived X exactly.
    snapshots = []
    original = pred.summarize
    def capture(candidates, k, ego, rot, x):
        snapshots.append((list(candidates), ego, rot))
        return original(candidates, k, ego, rot, x)
    with patch.object(pred, 'summarize', capture):
        np.testing.assert_array_equal(pred.features(z['states']), ref)
    assert len(snapshots) == 2*len(ref)
    def identity(track):
        j, pos, _, _ = track
        _, ego, rot = snapshots[2*j]
        fitted = (pos-ego) @ rot.T
        error = np.linalg.norm(centers[j]-fitted, axis=1)
        return int(error.argmin()) if min(error) < .02 else -1
    def which(k):
        return [identity(tr) for tr in snapshots[2*k][0]]
    idx = [k for k in range(max(ks)+1) if targets.intersection(which(k))]
    return dict(tracked_before=bool(idx), last_tracked_s=idx[-1]/5 if idx else None,
                memory_ids=[which(k) for k in ks],
                tracked_in_window=any(targets.intersection(which(k)) for k in ks))


def compute():
    t.check_receipt(OUT/'LOCAL_READBACK.json')
    audit = end('audit')
    assert audit['state'] == 'AUDIT_PASS' and fixed.sha(FIT) == audit['fit_sha']
    assert fixed.sha(OUT/'score/RESULT.json') == audit['score_sha']
    design = read(AUTH)
    result = end('score')
    rows, inputs, pairs = [], {}, []
    for j, r in enumerate(end('test')):
        guard()
        c = design['cards'][r['key']]
        orig = result['items'][j]
        assert (orig['key'], orig['arm']) == (r['key'], r['arm'])
        folder = OUT/'test'/f'slot{j%16}'/str(j//16)
        a = np.fromfile(folder/'physics.f64', '<f8').reshape(-1,17)
        with np.load(folder/'trace.npz', allow_pickle=False) as src:
            z = dict(src)
        with np.load(OUT/'score'/f'packet{j:02d}.npz', allow_pickle=False) as src:
            pack = dict(src)
        n = len(a)
        collision, reached = bool(a[-1,3]), bool(a[-1,4] and not a[-1,3] and not a[-1,6])
        assert not a[:-1,3:7].any() and n == r['steps']
        assert collision == (r['outcome']=='collision') and reached == (r['outcome']=='arrival')
        stop = collision and math.dist(a[-1,:2], a[-501,:2]) < .025
        assert stop == orig['stopped_hit'] == r['stopped_hit']
        minimal = float(np.load(folder/'geometry.npy', mmap_mode='r')[:,20:23].min())
        assert minimal == r['min_gap']
        steps = list(range(0, n, 100))
        assert steps == list(pack['steps'])
        ks = [k for k, step in enumerate(steps) if 200 <= n-step <= 400]
        item = dict(key=r['key'], arm=r['arm'], episode=j, variant=r['key'][1], family=c['family'],
                    outcome=r['outcome'], stop=stop, steps=n, closest_m=minimal,
                    initial_shadow=c['shadow'], third_seen=bool(2 in z['ids'][0]))
        for model in score.MODES:
            values = pack[model+'400']
            alarms = [step for step, prob in zip(steps, values, strict=True) if prob >= .5]
            valid = [n-step for step in alarms if collision and 200 <= n-step <= 400]
            late = collision and not valid and any(n-step < 200 for step in alarms)
            early = collision and any(n-step > 400 for step in alarms)
            missed = collision and not (valid or late)
            lead = max(valid, default=None)
            false = reached and bool(alarms)
            u = orig[model]
            assert (lead, late, early, missed, false) == tuple(u[k] for k in
                ('lead_steps','late_only','premature','miss','false_arrival'))
            item[model] = dict(lead_s=lead/500 if valid else None, late=late, early=early,
                               missed=missed, false=false, first_s=alarms[0]/500 if alarms else None,
                               max_p=float(max(values)), window_p=[float(values[k]) for k in ks] if collision else [])
        if collision:
            targets = {int(v.rsplit('_',1)[-1]) for v in r['contacts']}
            seen = [k for k, ids in enumerate(z['ids']) if targets.intersection(ids)]
            assert any(k in seen for k in ks) == orig['hit_in_window']
            assert any(n-100*k >= 200 for k in seen) == orig['hit_visible_early']
            center = local_centers(r,c,a,z)
            edges = []
            for k in ks:
                for target in targets:
                    x, y = center[k,target]
                    x -= .48
                    edge = abs(math.atan2(y,x))-math.asin(min(1.,c['radii'][target]/max(math.hypot(x,y),1.e-9)))
                    edges.append(math.degrees(edge))
            item.update(targets=sorted(targets), seen=orig['hit_in_window'], before=orig['hit_visible_early'],
                        last_seen_lead_s=(n-100*seen[-1])/500 if seen else None, outside=min(edges)>135,
                        min_angle_deg=min(edges))
            if stop:
                item.update(history(z,pack['X'],targets,center,ks))
        # Only inputs consumed by T948, with a separate exact test on its computed features.
        inputs[(r['arm'],r['key'])] = (z['states'][:,np.r_[0:48,51:57,117:119]], pack['X'], pack['memory400'])
        rows.append(item)
    assert len(rows)==len(inputs)==96
    for arm in score.ARMS:
        for family in range(8):
            base_key = arm, str(family)+'B'
            ref, xf, pp = inputs[base_key]
            idx = {r['variant']: r for r in rows if r['arm']==arm and r['family']==family}
            for mode in 'CD':
                inp, xx, p2 = inputs[arm, str(family)+mode]
                n = min(len(ref), len(inp))
                diff = np.flatnonzero(np.any(ref[:n]!=inp[:n], axis=1))
                identical = int(diff[0]) if len(diff) else n
                assert identical >= min(41,n)
                assert np.array_equal(xf[:identical],xx[:identical])
                np.testing.assert_allclose(pp[:identical],p2[:identical],rtol=0,atol=1e-12)
                last = (idx['B']['steps']-200)//100
                pairs.append(dict(arm=arm, family=family, compare=mode,
                    nominal_stop=idx['B']['stop'], alt_arrival=idx[mode]['outcome']=='arrival',
                    nominal_arrival=idx['B']['outcome']=='arrival', alt_stop=idx[mode]['stop'],
                    first_observation_difference_s=identical/5 if len(diff) else None,
                    identical_through_last_eligible=bool(identical>last),
                    nominal_lead=idx['B']['memory']['lead_s'], alt_false=idx[mode]['memory']['false']))
    def summary(rr):
        stopped = [r for r in rr if r['stop']]
        safe = [r for r in rr if r['outcome']=='arrival']
        return dict(n=len(rr), arrivals=len(safe), collisions=sum(r['outcome']=='collision' for r in rr),
                    stops=len(stopped), distinct=len(set(r['family'] for r in stopped)),
                    near12=sum(r['closest_m']<.12 for r in safe), near5=sum(r['closest_m']<.05 for r in safe),
                    seen=sum(r['seen'] for r in stopped), outside=sum(r['outside'] for r in stopped),
                    earlier=sum(r['before'] for r in stopped), tracked=sum(r['tracked_in_window'] for r in stopped),
                    **{m:dict(timely=sum(r[m]['lead_s'] is not None for r in stopped),
                       late=sum(r[m]['late'] for r in stopped), missed=sum(r[m]['missed'] for r in stopped),
                       false=sum(r[m]['false'] for r in safe), false_near=sum(r[m]['false'] and r['closest_m']<.12 for r in safe))
                       for m in score.MODES})
    groups = {}
    for v in ['ABCD',*'ABCD']:
        for name,arms in [('regular',score.ARMS[:2]),('all',score.ARMS)]+[(m,[m]) for m in score.ARMS]:
            s = summary([r for r in rows if r['variant'] in v and r['arm'] in arms])
            groups[v+'_'+name]=s
            for model in score.MODES:
                source = audit['summary'] if v=='ABCD' else audit['families'][v]
                q = source[model][name]
                assert (s['n'],s['arrivals'],s['collisions'],s['stops'],s['seen'],s['earlier'])==tuple(
                    q[k] for k in ['n','arrival','any_contact','events','visible_in_window','visible_before'])
                assert tuple(s[model][k] for k in ['timely','late','missed','false'])==tuple(
                    q[k] for k in ['timely','late_only','miss','false_arrival'])
    eligible = all(groups['ABCD_'+g]['stops'] >= 5 and
                   groups['ABCD_'+g]['memory']['timely']*5 >= groups['ABCD_'+g]['stops']*4 for g in ['regular','brake'])
    total = groups['ABCD_all']
    eligible = bool(eligible and total['arrivals'] and total['memory']['false']*5 <= total['arrivals'])
    assert eligible == audit['eligible']
    return dict(state='RECOUNT_PASS', eligible=eligible, groups=groups, rows=rows, pairs=pairs,
                audit_sha=fixed.sha(OUT/'audit/RESULT.json'), raw_sha=fixed.sha(OUT/'LOCAL_READBACK.json'))


if __name__=='__main__':
    with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        guard()
        if sys.argv[1]=='recount':
            assert not DEST.exists()
            result = compute()
            DEST.mkdir()
            write(DEST/'RECOUNT.json', result)
            print(result['state'],result['eligible'])
        elif sys.argv[1]=='seal':
            t.check_receipt(OUT/'LOCAL_READBACK.json')
            r = read(DEST/'RECOUNT.json')
            assert r['audit_sha']==fixed.sha(OUT/'audit/RESULT.json') and r['raw_sha']==fixed.sha(OUT/'LOCAL_READBACK.json')
            assert read(DEST/'DROPS.json')['source']==fixed.sha(DEST/'RECOUNT.json')
            files = [HERE, HERE.with_name('t949_figure.py'), HERE.with_name('t949_trace.py'),
                     DEST/'RECOUNT.json', DEST/'WARNING.png', DEST/'DROPS.json',
                     OUT/'LOCAL_READBACK.json', base.DOC/'T949_TRANSFER_RESULTS.md']
            t.receipt(files,DEST/'LOCAL_READBACK.json')

"""Post hoc inspection of missed events. Identity labels are attached after inference."""
from unittest.mock import patch
import fcntl
import numpy as np
from t949_recount import (DEST, OUT, AUTH, end, fixed, read, write, guard, t, pred, local_centers)


def inspect(r, c, other):
    j = r['episode']
    path = OUT / 'test' / f'slot{j%16}' / str(j//16)
    a = np.fromfile(path/'physics.f64','<f8').reshape(-1,17)
    with np.load(path/'trace.npz', allow_pickle=False) as src:
        z = dict(src)
    with np.load(OUT/'score'/f'packet{j:02d}.npz',allow_pickle=False) as src:
        ref = dict(src)
    snap = []
    old = pred.summarize
    def tap(tracks,k,ego,rot,x):
        snap.append((tracks,ego,rot))
        return old(tracks,k,ego,rot,x)
    with patch.object(pred,'summarize',tap):
        np.testing.assert_array_equal(pred.features(z['states']), ref['X'])
    centers = local_centers(r,c,a,z)
    def label(track):
        time, pos, _, _ = track
        _, ego, rot = snap[2*time]
        error = np.linalg.norm((pos-ego)@rot.T-centers[time],axis=1)
        return int(error.argmin()) if min(error)<.02 else -1
    step = round(r['last_tracked_s']*5)
    dropped = [tr for tr in snap[2*step][0] if label(tr) in r['targets']]
    fresh = snap[2*(step+1)+1][0]
    retained = snap[2*(step+1)][0]
    assert dropped and not any(label(q) in r['targets'] for q in retained)
    matching = [(q,f) for q in dropped for f in fresh if abs(f[3]-q[3])<=.008]
    entries = [dict(previous_id=label(q),incoming_id=label(f),previous_detection_s=q[0]/5,
                    age_s=(step+1-q[0])/5,delta_radius_mm=abs(q[3]-f[3])*1000,
                    incoming_radius_m=f[3],previous_radius_m=q[3]) for q,f in matching]
    until = (len(a)-200)//100
    assert all(not any(label(q) in r['targets'] for q in snap[2*k][0]) for k in range(step+1,until+1))
    counts = [int(np.isin(v,r['targets']).sum()) for v in z['ids']]
    idx = other['episode']
    with np.load(OUT/'test'/f'slot{idx%16}'/str(idx//16)/'trace.npz',allow_pickle=False) as o:
        cols = np.r_[0:48,51:57,117:119]
        n = min(until+1,len(o['states']))
        changed = np.flatnonzero((z['states'][:n,cols]!=o['states'][:n,cols]).any(axis=1))
        laser = np.flatnonzero((z['states'][:n,:48]!=o['states'][:n,:48]).any(axis=1))
    with np.load(OUT/'score'/f'packet{idx:02d}.npz',allow_pickle=False) as pkt:
        features = np.flatnonzero((pkt['X'][:n,0]!=ref['X'][:n,0]).any(axis=1))
    def when(ids):
        return int(ids[0])/5 if len(ids) else None
    return dict(arm=r['arm'], key=r['key'], event_s=len(a)/500, targets=r['targets'],
                drop_s=(step+1)/5, last_eligible_s=until/5, previous_and_new=entries,
                rays_at_drop=counts[step+1],last_ray_s=max(k for k,num in enumerate(counts) if num)/5,
                turn_away=other['key'],turn_outcome=other['outcome'],compared_through_s=(n-1)/5,
                first_input_change_s=when(changed),first_scan_change_s=when(laser),
                first_summary_change_s=when(features))


if __name__=='__main__':
    with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        guard()
        t.check_receipt(OUT/'LOCAL_READBACK.json')
        d = read(DEST/'RECOUNT.json')
        assert d['audit_sha']==fixed.sha(OUT/'audit/RESULT.json')
        cards = read(AUTH)['cards']
        allrows = {(r['arm'],r['key']):r for r in d['rows']}
        result = []
        for r in d['rows']:
            if r['stop'] and r['memory']['missed']:
                guard()
                result.append(inspect(r, cards[r['key']], allrows[r['arm'],r['key'][0]+'D']))
        write(DEST/'DROPS.json',dict(post_hoc=True, source=fixed.sha(DEST/'RECOUNT.json'), rows=result))
        print('read-only traces',len(result))

"""One pre-registration fixture set. In-memory labels only. No scoring of archived rows."""
import copy
from pathlib import Path
import io
import json
import os
import signal
import time
import traceback
import subprocess
import sys
import numpy as np
import t1212_risk_control as c


def make(name, stop, why, contact, gaps):
    # The artificial clock is a stream of explicit 2 ms samples. Values equal
    # to .05 must never fire the strict breach indicator.
    track = np.full((stop,2), .05)
    for step, side in gaps:
        track[step-1,side] = .049
    if contact:
        track[-1,int(contact=='rear')] = 0.
    rows = []
    for start in range(500,stop,100):
        hs = []
        for h in [100,200,300]:
            x = track[start:start+h]
            n = len(x)
            terminal = start+n==stop
            positive = terminal and why=='collision'
            full = n==h
            censor = not full and not positive
            y = None if censor else int(positive)
            prior = (track[:start]<.05).any(0).tolist()
            near = [int(col.argmax())+1 if col.any() else None for col in (x<.05).T]
            hs.append(dict(n=n,h=h,cause=contact if positive else None,full=full,y=y,
                censored=why if censor else None,hit_step=n if positive else None,
                prior_below=prior,first_below_steps=near,hazard=y if n>h-100 else None,
                warning=bool(start==500 and positive and contact=='rear' and not any(prior) and n>=100)))
        state = why if terminal else 'window_complete'
        mm = x.min(0).tolist()
        indices = np.flatnonzero((x<.05).any(1))
        r1 = dict(observed_steps=n, terminal_status=state, observed_until_s=(start+n)*.002,
                  observed_horizon_s=n*.002,window_complete=full,eligible_brier=full,
                  eligible_regression=full,y_collision=y,censoring_reason=why if censor else 'none',
                  event_time_s=(int(indices[0])+1)*.002 if indices.size else None,
                  clearance_scope='complete_window' if full else 'observed_prefix_only',
                  front_clearance_m=mm[0],rear_clearance_m=mm[1],c_f_mm=1000*mm[0],c_r_mm=1000*mm[1])
        for tag in ['collision','arrival','timeout','missing','offroad']:
            r1[tag] = state==tag
        rows.append(dict(step=start,k=start//100,time=start/500.,rtg=-1.3,
                         horizons=hs,r1=r1))
    base, idx = name.rsplit('-B',1)
    return dict(name=base,b=int(idx),steps=stop,status=why,rows=rows)


def reject(fn, *args):
    try:
        fn(*args)
    except AssertionError:
        return
    raise ValueError('malformed fixture accepted')


def suite():
    from t1212_risk_cold import check_shape
    from t1212_risk_main import rebuild
    # The old failed fixture had only 100 observable ticks on its 300-tick horizon.
    name = 'T1097-F0001-V1-B1106'
    one = make(name,600,'timeout',None,[])
    a = check_shape(one['rows'][0],600,'timeout')
    b = rebuild(one)[0][5]
    assert a==b and [z[1] for z in a[0]]==['none','censored','censored']
    bad = copy.deepcopy(one)
    bad['rows'][0]['horizons'][2].update(full=True,y=0,censored=None)
    reject(check_shape,bad['rows'][0],600,'timeout')
    reject(rebuild,bad)
    source = {'T1097-F0001':0,'T1097-F0006':1,'T1097-F0009':2}
    cases = [(601,'collision','front',[]),(699,'collision','rear',[(501,1)]),
             (700,'collision','rear',[]),(701,'collision','front',[(470,0)]),
             (799,'collision','front',[(556,1),(668,1)]),(800,'collision','rear',[(571,1)]),
             (801,'collision','rear',[(800,0)]),(900,'collision','rear',[(899,1)]),
             (900,'timeout',None,[]),(749,'arrival',None,[(548,1)]),
             (700,'offroad',None,[]),(900,'timeout',None,[(500,1),(600,1),(644,0)])]
    arms, meta, forecast, head = {}, {}, {}, {}
    for i,case in enumerate(cases):
        family = list(source)[i%3]
        part = 'fit' if i>=10 else 'grid'
        n = family+'-V1-B'+str(1106+i//3 if part=='grid' else i-9)
        dec = c.ORIGINS[part]/'slot1'/n/'decisions.jsonl'
        p = c.path_for(part,n,str(dec.relative_to(c.ROOT)),source)
        assert p==dec.parent/'DONE.json'
        reject(c.path_for,part,n,str(dec.with_name('ticks.jsonl.gz')),source)
        reject(c.path_for,'fit' if part=='grid' else 'grid',n,dec,source)
        arms[n] = make(n,*case)
        if part=='grid':
            forecast[n] = dict(first=[[150,301],[50,300],[100,0]])
        for row in arms[n]['rows']:
            k = row['k']
            key = n+':'+str(k)
            meta[key] = [part,k,source[family],[],[family,n,family,n],[]]
            if part=='grid':
                q = [.125,.125,.75] if k==7 or (k==5 and i==7) else [.5,.25,.25]
                head[key] = [None,None,None,q,None,2 if q[2]>.5 else 1]
    assert len(arms)==len(cases) and sum(n.endswith('-B1106') for n in arms)==3
    order = sorted(arms)
    f = [meta[n+':6'][2] for n in order]
    dist = np.ones((len(order),len(order)),dtype=float)
    np.fill_diagonal(dist,0)
    nearest = [next(n for n,g in zip(order,f) if g!=fold) for fold in f]
    view = dict(meta=meta,order=order,forecast=forecast,nearest=nearest)
    class FixturePath(type(Path())):
        def open(self,mode="r",*args,**kwargs):
            assert self.name=="DONE.json" and mode in ("rb","rt")
            text = json.dumps(arms[self.parent.name],allow_nan=False)
            return io.BytesIO(text.encode()) if mode=="rb" else io.StringIO(text)
    files = {n:FixturePath("fixture")/n/"DONE.json" for n in arms}
    ans = []
    for role in ['INDEPENDENT','MAIN']:
        data = c.route(role,view,dist,files,head)
        ans.append(json.loads(json.dumps(data,sort_keys=True,allow_nan=False)))
    stat = c.comparison(*ans)
    summary = c.summarize(ans[0])
    json.dumps(summary,sort_keys=True,allow_nan=False)
    assert summary['terminal']['grid']['late']==2
    assert summary['terminal']['grid']['late_H300_below']==1
    assert summary['projections']['R3_base']['front']['classes']['competing_fp']>0
    assert summary['projections']['R3_base']['rear']['classes']['exact']==1
    assert summary['projections']['R3_joint']['front']['classes']['negative_fp']==1
    assert summary['groups']['grid/5/300/0'][1]>0 and summary['groups']['grid/5/300/0'][5]>0
    assert summary['groups']['grid/5/300/1'][5]==0
    assert summary['calibration']['8/full'][0]==0
    assert ans[0]['first']['T1097-F0006-V1-B1108'][:3]==[6,5,7]
    assert ans[0]['windows']['T1097-F0009-V1-B1107:5'][0][-1][2]==300
    assert abs(
        ans[0]['windows']['T1097-F0009-V1-B1107:5'][4]-.142)<1e-9
    reject(c.comparison,{'x':0},{'x':1})
    reject(c.comparison,{'x':0.},{'x':2e-9})
    # Child traceback must reach its own evidence sink, and the parent must see failure.
    snippet = """import t1212_risk_control as c
def bad(role):
    raise ValueError('EXPECTED_SYNTHETIC_ERROR')
def save(p, record):
    assert p.name=='INDEPENDENT_TRACE.json' and 'ValueError: EXPECTED_SYNTHETIC_ERROR' in record['trace']
    print('CHILD_CAPTURED',flush=True)
c.guarded('INDEPENDENT',bad,save)"""
    try:
        subprocess.run([sys.executable,'-B','-c',snippet],capture_output=True,text=True,timeout=8,check=True)
    except subprocess.CalledProcessError as err:
        assert err.returncode==1 and 'CHILD_CAPTURED' in err.stdout and 'ValueError: EXPECTED_SYNTHETIC_ERROR' in err.stderr
    else:
        raise AssertionError('parent lost child error')
    return dict(comparison=stat,synthetic_arms=1+len(arms),both_rejected_false_negative=True,
                shared_suffix_arms=3,malformed_path_rejected=True,child_and_parent_checked=True,
                routes=['INDEPENDENT','MAIN'],cuda_float64=True,full_json_roundtrip=True)


if __name__=='__main__':
    with c.locked():
        t0 = time.monotonic()
        initial = c.admission()
        assert not list(c.R.glob('t1212*')) and c.sha(c.S)==c.PRE
        assert not c.TEST.exists() and not list(c.D.glob('T1212*FAIL*'))
        ids = c.prior_ids()
        c.retire(ids)
        sources = {c.rel(p):c.sha(p) for p in c.CODE}
        signal.signal(signal.SIGALRM,c.timeout)
        signal.alarm(44)
        try:
            proof = suite()
            final = c.admission()
            elapsed = time.monotonic()-t0
            assert elapsed<45 and proof['synthetic_arms']<=32
            c.put(c.TEST,dict(status='SYNTHETIC_ONLY',real_rows=0,sources=sources,
                              initial=initial,final=final,elapsed=elapsed,**c.who(),**proof))
            print('FIXTURES_ONLY',elapsed,c.sha(c.TEST),proof)
        except BaseException:
            c.put(c.D/'T1212_SYNTHETIC_FAILURE.json',dict(**c.who(),sources=sources,
                    real_rows=0,trace=traceback.format_exc()))
            raise
        finally:
            signal.alarm(0)

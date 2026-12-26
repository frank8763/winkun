"""Blind T1045 readout over T1044 layouts. Prediction is written before truth is read."""
from __future__ import annotations
import fcntl, hashlib, json, math, os, sys, time, traceback
from pathlib import Path
import numpy as np
import t1035_audit as old
import t1038_readout as readout
from t1026_early import s, workers, guard, write, read, R, D, E, base, fixed, t
from t990_confirm import _sha, _retired

ROOT=Path('/home/linghu/Documents/Codex/2026-10-30/new-chat/winkun')
H=R/'t1044_factor'; PRE=R/'t1035_evidence'; OUT=R/'t1045_evidence'
REG=D/'T1044_FACTOR_AUTHORIZATION.json'; AUTH=D/'T1045_BLIND_AUTHORIZATION.json'
FROZEN=PRE/'FROZEN.json'; FROZEN_SHA='139cb2c7294bd7df1b88fe1f575c0ea61b25b6f16f8af5fe1c25cc1fb6a9a6fe'
HERE=Path(__file__).resolve()
old.H=H; old.PRE=PRE; old.OUT=OUT; old.REG=REG
old.s.pilot.OUT=OUT; old.s.pilot.AUTH=AUTH
old.clone_read=lambda i,base:(None,None)

def prior():
    assert not OUT.exists() and not AUTH.exists()
    assert _sha(REG)=='fa7ae3a333c7df45b1231ea029b75050a26ce55cfc856a4c0396fc5967d5bb7f'
    assert _sha(H/'LOCAL_READBACK.json')=='164622f25ae8831ec130a6a2255857b0c57d27991f2ce9c1ab2b74c31211d630'
    assert _retired(read(REG)['service_pid'],read(REG)['service_ticks'])
    assert _sha(FROZEN)==FROZEN_SHA
    q=read(H/'audit/RESULT.json')
    assert q['state']=='AUDIT_PASS' and q['actor_updates']==0 and q['missing']==0
    assert not list(H.rglob('FAIL*')) and not (H/'STOP').exists()
    t.check_receipt(H/'LOCAL_READBACK.json')
    files=[HERE,E/'t1035_audit.py',E/'t1035_risk.py',E/'t1038_readout.py',E/'t1045_audit.py',
           E/'t1007_features.py',REG,H/'LOCAL_READBACK.json',H/'audit/RESULT.json',
           PRE/'LOCAL_READBACK.json',FROZEN,D/'T1044_THRESHOLD_PROTOCOL.md',D/'T1044_THRESHOLD_SOURCES.md']
    meta=dict(inputs={base.pin(f):_sha(f) for f in files},physical_receipt=_sha(H/'LOCAL_READBACK.json'),
              physical_processes=58,frozen=FROZEN_SHA,fit=0,optimizer_steps=0,actor_updates=0,
              physics=0,test_i=list(range(64)),blind=True,start_ns=time.time_ns(),
              cpu=workers.topology(),bytes_max=64*2**20,seconds=3600,
              roles=['zero','verify','test_read','forecast','read','check'])
    write(AUTH,meta); OUT.mkdir()

def synthetic():
    assert _sha(FROZEN)==FROZEN_SHA and len(read(REG)['cards'])==64
    return dict(starts=64,trajectories=256,frozen=FROZEN_SHA,fit=0,actor_updates=0,physics=0)

def valid04(i,cold):
    p=old.loc(i,0)/'trace.npz'
    with np.load(p,allow_pickle=False) as z: x=z['states']
    from t1007_features import arc
    return [arc(x[[0,0,0,0,0,2]].astype(float),person,cold) is not None for person in (0,1)]

def unit(work,d,role,slot):
    if role=='test_read':
        out=[]
        for i in range(slot,64,16):
            guard(); a=old.observation_only(i,False); b=old.observation_only(i,True)
            assert a is not None and b is not None
            out.append(dict(primary=a,cold=b,valid04=valid04(i,False),valid04_cold=valid04(i,True)))
        return out
    assert role=='read'
    spec=read(REG); proof=read(H/'verify/RESULT.json')
    raw={(r['key'],r['arm']):r for r in read(H/'score/RESULT.json')['rows']}
    out=[]
    for i in range(slot,64,16):
        guard(); rec,_=old.read_one(i,spec,proof,raw); assert rec['clone'] is None; out.append(rec)
    return out

def run_read(role,d):
    rows=[v for arr in workers.supervise(OUT/role,d,role,HERE) for v in arr]
    rows=sorted(rows,key=lambda v:v['primary']['i'] if role=='test_read' else v['i'])
    assert [v['primary']['i'] if role=='test_read' else v['i'] for v in rows]==list(range(64))
    if role=='read': old.prefixes(rows)
    return rows

def forecast(data):
    frozen=read(FROZEN)
    left=readout.score([r['primary'] for r in data],frozen['model'],False)
    right=readout.score([r['cold'] for r in data],frozen['shadow'],True)
    readout.verify(left,right)
    for i in range(0,64,8):
        for side in (0,1):
            inds=list(range(i+side,i+8,2))
            assert len({data[j]['primary']['early_hash'] for j in inds})==1
            assert all(left[j]['early']==left[inds[0]]['early'] for j in inds)
    return left

def main(role):
    if role=='prepare':
        prior(); return
    d=read(AUTH); s.leases.verify_inputs(d)
    assert role in d['roles'] and not list(OUT.rglob('FAIL*'))
    if role!='zero': s.end(d['roles'][d['roles'].index(role)-1])
    if role in ('zero','verify'):
        result=synthetic(); result=s.l.record(OUT/role,lambda:result)
    elif role in ('test_read','read'):
        result=s.l.record(OUT/role,lambda:run_read(role,d))
    elif role=='forecast':
        data=s.end('test_read'); p=forecast(data)
        write(OUT/'FORECAST.json',dict(predictions=p,frozen=FROZEN_SHA,test_sha=_sha(OUT/'test_read/RESULT.json')))
        result=s.l.record(OUT/role,lambda:dict(n=64,sha=_sha(OUT/'FORECAST.json'),frozen=FROZEN_SHA,fit=0,actor_updates=0))
    elif role=='check':
        assert _sha(OUT/'FORECAST.json')==s.end('forecast')['sha']
        # check is deliberately after read and therefore the first point that opens truth.
        rows=s.end('read'); pred=read(OUT/'FORECAST.json')['predictions']
        assert len(rows)==len(pred)==64
        result=s.l.record(OUT/role,lambda:dict(state='READOUT_READY',n=64,actor_updates=0,physics=0,fit=0))
        write(OUT/'TRUTH_UNLOCKED.json',dict(rows=rows,predictions=pred))
    else: raise AssertionError(role)
    print(role,'PASS',flush=True)

if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='worker': workers.worker(sys.argv[2],int(sys.argv[3]),unit)
    else:
        with (R/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            try: main(sys.argv[1])
            except BaseException:
                if OUT.exists() and not (OUT/'LOCAL_READBACK.json').exists():
                    write(OUT/('FAILURE_'+sys.argv[1]+'.json'),dict(error=traceback.format_exc()))
                raise

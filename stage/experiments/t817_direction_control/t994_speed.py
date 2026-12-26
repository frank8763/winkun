"""Report-only timing check, computed separately from the two raw streams."""
from pathlib import Path
import sys,math,os,fcntl,io,json
from statistics import mean
import numpy as np
import t990_confirm as cold
import t994_readback as src
from t994_evidence import DEST,D,E,FOLD,PINS,OUT,R,fixed,read,write,s,guard,verify_prediction,AUTH,t

EPS=1.e-10
REF=DEST/'SPEED_GEOMETRY.json'
CHECK=DEST/'SPEED_PHYSICS.json'
def vectors():
    scores=read(OUT/'score/RESULT.json')
    result={}
    for row in scores['rows']:
        guard()
        path=fixed.ROOT/row['source']
        assert path.is_relative_to(OUT)
        buf=src.plan.codec.raw(path,'geometry.npy',read(path/'DONE.json'))
        track=np.load(io.BytesIO(buf),allow_pickle=False)[:601,:2]
        key=row['key']+'/'+row['arm']
        assert key not in result
        result[key]=None
        if len(track)==601:
            velocity=np.linalg.norm(np.diff(track[400:601],axis=0),axis=1).reshape(2,100).sum(1)/.2
            result[key]=velocity.tolist()
    return result

def scalar():
    result={}
    for role in ['center','measure']:
        for file in sorted((OUT/role).rglob('DONE.json')):
            guard()
            d=cold._read(file)
            key=d['key']+'/'+d['arm']
            assert key not in result
            rows=np.frombuffer(cold._unpack(file.parent,d,'physics.f64',136),'<f8').reshape(-1,17)
            result[key]=None
            if len(rows)>=600:
                result[key]=[5.*math.fsum(math.dist(rows[i-1,:2],rows[i,:2]) for i in range(k,k+100)) for k in (400,500)]
    return result

def reconcile(x,y,d,p):
    assert len(x)==len(y)==len(list((OUT).rglob('DONE.json')))==576 and x.keys()==y.keys()
    worst=0.
    for key,r in x.items():
        assert (r is None)==(y[key] is None)
        if r is not None:worst=max(worst,max(abs(a-b) for a,b in zip(r,y[key],strict=True)))
    assert worst<=EPS
    v=p['prediction'][p['arms'].index('history')]
    items=[]
    for i,row in enumerate(d['samples']):
        entry=dict(i=i,key=row['key'],layout=row['family'],prediction=v[i],condition=row['condition'],
                   center_safe=row['center'],low_only=row['safe']==[True,False],high_only=row['safe']==[False,True])
        vals=[y[row['key']+'/'+arm] for arm in ['center','drive_a','drive_b']]
        entry['full']=all(r is not None for r in vals)
        if entry['full']:
            assert max(abs(vv[0]-vals[0][0]) for vv in vals)<=EPS
            before=vals[0][0];center,low,high=[r[1] for r in vals]
            entry.update(before=before,center=center,low=low,high=high,down=low<before-EPS,up=high>before+EPS,
                        ordered=low<center-EPS and center<high-EPS)
        items.append(entry)
    selected=[q for q in items if q['low_only']]
    miss=[q for q in selected if q['prediction']>1.e-12]
    full=[q for q in miss if q['full']]
    stats=dict(n=len(items),no_window=sum(not q['full'] for q in items),ordered=sum(q.get('ordered',False) for q in items),
               low_only=len(selected),prefer_high=len(miss),ties=sum(abs(q['prediction'])<=1.e-12 for q in selected),
               correct=sum(q['prediction']< -1.e-12 for q in selected),center_safe=sum(q['center_safe'] for q in miss),
               covered=len(full),slow=sum(q['down'] for q in full),fast=sum(q['up'] for q in full),
               both=sum(q['down'] and q['up'] for q in full),
               average={k:mean(q[k] for q in full) if full else None for k in ('before','center','low','high')})
    assert stats['low_only']==p['safety']['history']['flip_low']['n']
    assert stats['correct']==p['safety']['history']['flip_low']['correct']
    return dict(state='SPEED_RECOUNT_PASS',maximum=worst,stats=stats,items=items,physical=0,fit=0)

if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not s.cal.resource()['overlap'] and (DEST/'MECHANISM.json').exists()
        assert not (DEST/'LOCAL_READBACK.json').exists()
        role=sys.argv[1]
        assert role in ['geometry','physical'] and not CHECK.exists()
        if role=='geometry':
            assert not REF.exists()
            t.check_receipt(OUT/'LOCAL_READBACK.json')
            assert fixed.sha(AUTH)==src.EXPECTED
            files=[AUTH,PINS,D/'T994_SPEED_NOTE.md',Path(__file__).resolve(),E/'t990_confirm.py',DEST/'MECHANISM.json',OUT/'LOCAL_READBACK.json',FOLD/'LOCAL_READBACK.json']
            inputs={s.base.pin(f):fixed.sha(f) for f in files}
            write(REF,dict(inputs=inputs,pid=os.getpid(),ticks=fixed.base.service.startticks(os.getpid()),speed=vectors()))
        else:
            x=read(REF);s.leases.verify_inputs(x)
            assert fixed.base.service.startticks(x['pid'])!=x['ticks']
            p,_=verify_prediction()
            result=reconcile(x['speed'],scalar(),read(DEST/'MECHANISM.json'),p)
            write(CHECK,dict(**result,sha=fixed.sha(REF)))
            print(result['stats'],result['maximum'])

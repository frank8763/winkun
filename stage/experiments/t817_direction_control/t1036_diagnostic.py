"""Post-hoc measurement audit only. Predictions and all model parameters remain fixed."""
import os,fcntl,math,time,traceback,io,datetime
from collections import Counter
from pathlib import Path
import numpy as np
from t1035_audit import (s,base,read,write,t,D,E,H,OUT,R,ROOT,REG,AUTH,guard,loc,IdleGPU,workers,_sha,_unpack,_retired)
from t1005_beams import clusters,outside
from t1007_features import arc
HERE=Path(__file__).resolve()
TARGET=R/'t1036_diagnostic';CARD=D/'T1036_DIAGNOSTIC_AUTHORIZATION.json'
PRO=D/'T1036_DIAGNOSTIC_PROTOCOL.md';REPORT=D/'T1036_DIAGNOSTIC_RESULTS.md';INDEX=ROOT/'stage/docs/RESEARCH_STATUS.md'
def register():
    assert not CARD.exists() and not TARGET.exists() and not REPORT.exists()
    assert workers._resources()[0]==workers.CORES and os.sched_getaffinity(0)=={14}
    files=[HERE,PRO,REG,AUTH,E/'t1005_beams.py',E/'t1007_features.py',E/'t1035_audit.py',E/'t1035_stats.py',E/'t1006_readback.py',D/'T1035_THRESHOLD_RESULTS.md']
    for root,sha in [(H,'5365ee4e60d19e10eef9977e1165f3a0de727a802afab8e7df00bcf8a1d51351'),(OUT,'28ea7d68be8a04407a8a019eea7a54932328ce4c048885d5dcfe85c39aff03e9')]:
        p=root/'LOCAL_READBACK.json';guard();assert _sha(p)==sha;t.check_receipt(p);files.append(p)
        for f in root.rglob('START.json'):
            v=read(f);assert _retired(v['pid'],v['ticks'])
    files.extend([OUT/'FORECAST.json',OUT/'read/RESULT.json',OUT/'check/RESULT.json'])
    write(CARD,dict(inputs={base.pin(f):_sha(f) for f in files},n=64,cpu=14,start=time.time_ns(),seconds=600,bytes_max=4*2**20,actor=0,fit=0,steps=0))
    TARGET.mkdir()
def scan(i,c):
    ep=loc(i,0);d=read(ep/'DONE.json');assert d['key']==f'L{i:02d}' and d['arm']=='center'
    assert _sha(ep/'trace.npz')==d['hashes']['trace.npz']
    with np.load(ep/'trace.npz',allow_pickle=False) as z:
        x=z['states'][:5].astype(float);ids=z['ids'][:5];poses=z['poses'][:5]
    b=np.frombuffer(_unpack(ep,d,'physics.f64',136),'<f8').reshape(-1,17)
    found=[]
    for j in (0,1):
        hits=[];blind=[];chosen=[];valid=[];one=clusters(x,j,False);two=clusters(x,j,True)
        for k in range(5):
            xy=c['org'][j] if not k else b[k*100-1,7+2*j:9+2*j]
            a=outside(xy,poses[k],c['radii'][j],False);assert a==outside(xy,poses[k],c['radii'][j],True)
            ix=np.flatnonzero(ids[k]==j);assert len(ix)==sum(int(h)==j for h in ids[k])
            np.testing.assert_allclose(one[k],two[k],rtol=0,atol=1.e-10)
            assert not (a and len(ix))
            hits.append(len(ix));blind.append(a);chosen.append(len(one[k]))
        for k in (1,2):
            pack=x[[0,0,0,0,0,k]]
            u=arc(pack,j,False);v=arc(pack,j,True);assert (u is None)==(v is None)
            if u is not None:np.testing.assert_allclose(u[0],v[0],atol=1.e-6,rtol=1.e-6)
            valid.append(u is not None)
        found.append(dict(hits=hits,blind=blind,chosen=chosen,valid=valid,insufficient=max(hits[:2])<3 or min(hits[:2])<2))
    return found
def run():
    meta=read(CARD);s.leases.verify_inputs(meta)
    write(TARGET/'START.json',dict(pid=os.getpid(),ticks=workers.fixed.base.service.startticks(os.getpid()),cpu=14,auth=_sha(CARD)))
    q=s.end('check');obs=s.end('test_read');pred=read(OUT/'FORECAST.json')['predictions'];rows=s.end('read')
    cards=read(REG)['cards'];ans=[];late=q['risk']['late'];orig=late['metrics']['temporal'];joint=late['metrics']['joint']
    gpu=IdleGPU()
    for i,row in enumerate(rows):
        guard();people=scan(i,cards[f'L{i:02d}'])
        missing=not all(p['valid'][0] for p in people)
        assert missing==(i in q['risk']['early']['missing'])==(obs[i]['primary']['early'] is None)
        v=pred[i]['late'];assert v is not None
        h=min(v['history']);raw=[min(h,*f) for f in v['free']]
        fixed=[min(h,0.) if z>=.5 else x for x,z in zip(raw,v['hit'])]
        assert fixed==v['joint']
        truth=min(row['arms'][2]['gap'])-min(row['arms'][3]['gap'])
        error=1000*(fixed[1]-fixed[0]-truth);continuous=1000*(raw[1]-raw[0]-truth)
        fp=[j for j,a in enumerate([3,2]) if v['hit'][j]>=.5 and row['arms'][a]['contact'] is None]
        ans.append(dict(i=i,people=people,missing=missing,valid04=all(z['valid'][1] for z in people),
            fp=fp,changed=[j for j in range(2) if fixed[j]!=raw[j]],net_error_mm=error,raw_error_mm=continuous,
            contact_delta_mm=error-continuous,lost=i in orig['kept'] and i not in joint['kept']))
    bad=[v for v in ans if v['missing']];miss=[v['i'] for v in bad];assert miss==q['risk']['early']['missing']
    predv=np.asarray([v['late']['joint'] for v in pred]);truth=np.array([[min(r['arms'][a]['gap']) for a in (3,2)] for r in rows])
    err=(np.diff(predv,axis=1)-np.diff(truth,axis=1)).ravel()*1000
    np.testing.assert_allclose(err,[v['net_error_mm'] for v in ans],rtol=0,atol=1e-10)
    assert abs(float(np.mean(err**2)**.5)-joint['rmse'])<1.e-9
    mask=np.array([bool(v['fp']) for v in ans]);sq=float(err@err)
    assert set(np.flatnonzero(mask))==set(late['events']['U']['fp']+late['events']['A']['fp'])
    assert set(v['i'] for v in ans if v['lost'])==set(orig['kept'])-set(joint['kept'])
    sums=[math.fsum(v['net_error_mm']**2 for v in ans if (v['fp'] or not pos)) for pos in [False,True]]
    np.testing.assert_allclose(sums,[sq,err[mask]@err[mask]],atol=1e-8)
    gpu.check()
    if gpu.meta['enabled']:
        import torch
        z=torch.tensor(err,device='cuda',dtype=torch.float64)
        np.testing.assert_allclose([float(z@z),float((z**2)[torch.tensor(mask,device='cuda')].sum())],sums,atol=1e-8)
        gpu.check()
    report=dict(n=len(ans),missing=miss,raw_sparse=sum(any(p['insufficient'] for p in v['people']) for v in bad),
       outside=sum(any(any(p['blind'][:2]) for p in v['people']) for v in bad),
       pre04_recovered=sum(v['valid04'] for v in bad),valid04=sum(v['valid04'] for v in ans),
       reasons=[dict(invalid=sum(not v['people'][j]['valid'][0] for v in bad),sparse=sum(v['people'][j]['insufficient'] for v in bad),
            patterns=dict(Counter(str(v['people'][j]['hits']) for v in bad))) for j in (0,1)],
       fp=np.flatnonzero(mask).tolist(),loss=[v['i'] for v in ans if v['lost']],sse=sums,share=sums[1]/sq if sq else None,
       changes=sum(bool(v['changed']) for v in ans),gpu=gpu.meta,rows=ans)
    assert time.time_ns()-meta['start']<600e9
    write(TARGET/'RESULT.json',report);write(TARGET/'END.json',dict(state='PASS',sha=_sha(TARGET/'RESULT.json')))
    print({k:v for k,v in report.items() if k!='rows'})
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);guard()
        register()
        try:run()
        except BaseException:
            write(TARGET/'FAILURE.json',dict(error=traceback.format_exc()));raise

"""Cross-panel order constraints on rejection. Saved offline data only, no boundary search."""
import fcntl,math,time,os,sys,traceback,shutil
from pathlib import Path
import numpy as np
import t1053_uncertainty as dev
from t1055_audit import R,D,E,ROOT,guard,workers,base,t,confirm,read,write,IdleGPU,_sha,_retired
HERE=Path(__file__).resolve()
AUTH=D/'T1056_ORDER_AUTHORIZATION.json';OUT=R/'t1056_order';PROTO=D/'T1056_ORDER_PROTOCOL.md'
BATCH=['t1049_response','t1052_response','t1055_response']
PINS={**{k:dev.SOURCE[k] for k in BATCH[:2]},'t1055_response':'c6fb404a528de242f59e3559a67bbe71f63cd9f110f0649d1df2d51d004c0e86','t1053_calibration':'f39d859cc9870572a74741c12ef435b09459ee08932f84c2b08eaf0cfa9311ef','t1055_paper':'6a05c38f49dfed36144f2a17aafc1c2bc65ae06c63c006df787214a88c2ff8c3'}
def init():
    assert not AUTH.exists() and not OUT.exists() and shutil.disk_usage(R).free>40*2**30
    deps=[HERE,PROTO,E/'t1053_uncertainty.py',E/'t1055_audit.py',E/'t1006_readback.py',E/'t969_analysis.py',E/'t1031_risk.py',D/'T1055_UNCERTAINTY_RESULTS.md',D/'T1054_FACTOR_PROTOCOL.md']
    for k,x in PINS.items():
        guard();folder=R/k;p=folder/'LOCAL_READBACK.json';assert _sha(p)==x
        t.check_receipt(p);deps.append(p)
        for f in folder.rglob('START.json'):
            r=read(f);assert _retired(r['pid'],r['ticks'])
        if k in BATCH:
            deps.extend([folder/'FORECAST.json',folder/'read/RESULT.json',folder/'matrix/RESULT.json',folder/'scalar/RESULT.json'])
    r=read(R/'t1055_paper/EXIT_AND_HASH.json');assert _retired(r['pid'],r['ticks'])
    deps.extend([dev.DEST/'vector.json',dev.DEST/'scalar.json'])
    write(AUTH,dict(inputs={base.pin(p):_sha(p) for p in deps},n=192,arms=2,fit=0,physics=0,actor_updates=0,bytes_max=8*2**20,seconds=600,start_ns=time.time_ns()))
    OUT.mkdir()
def load(cold):
    cal=read(dev.DEST/('scalar.json' if cold else 'vector.json'))['output']
    results=[[],[]]
    for h,name in enumerate(BATCH):
        guard()
        d=R/name;pred=read(d/'FORECAST.json');rows=read(d/'read/RESULT.json')
        orig=read(d/('scalar' if cold else 'matrix')/'RESULT.json')
        assert not orig['meta']['missing'] and len(rows)==64 and len(orig['meta']['used'])==64
        for i,row in enumerate(rows):
            if not i%8:guard()
            v=pred['update'][i]['late'];assert v and i==row['i']
            if cold:
                arm={u['arm']:u for u in row['arms']}
                for j,key in enumerate(('unbraked','advance')):
                    x=arm[key];safe=x['outcome']=='arrival' and min(x['gap'])>=.05
                    fc=min(v['history']+([0.] if v['hit'][j]>=.5 else v['free'][j]))
                    raw=fc>=.05 and v['hit'][j]<.5 and v['breach']<.5
                    inp=v['history']+v['free'][j]+[v['breach']/20,v['hit'][j]/20]
                    bank=cal['banks'][j];nearest={}
                    for b,r in enumerate(bank):
                        w=(math.dist(r['x'],inp),b)
                        k=r['layout']
                        if k not in nearest or w<nearest[k]:nearest[k]=w
                    piv=[n for dist,n in sorted(nearest.values())[:5]]
                    s=max(.001,math.hypot(*(bank[z]['residual'] for z in piv))/math.sqrt(5))
                    assert len(piv)==5
                    results[j].append(dict(safe=safe,raw=raw,e=fc-.05-1.e-12,s=s,observed=min(x['gap']),nearest=piv))
            else:
                query=dev.inference(v,cal)
                if h==2:confirm(query,pred['controls'][i])
                for j,z in enumerate(query):
                    x=row['arms'][3-j]
                    results[j].append(dict(safe=x['clear'],raw=z['raw'],e=v['joint'][j]-.05-1.e-12,s=z['s'],observed=min(x['gap']),nearest=z['neighbors']))
            for j in [0,1]:
                val=results[j][-1];assert not val['raw'] or val['e']>0
                ok=orig['models']['update']
                assert val['raw']==(i in ok['kept'][j] or i in ok['unsafe'][j])
                assert (val['raw'] and val['safe'])==(i in ok['kept'][j])
    return results
ORDER=['absolute','scaled','partial']
def matrix(rows,gpu):
    def ids(x):return np.flatnonzero(x).tolist()
    safe,raw,e,s=[np.array([v[k] for v in rows]) for k in ('safe','raw','e','s')]
    ok=safe&raw;bad=raw&~safe
    weaker=lambda z:z[:,None]<=z[None,:]
    base=ok[:,None]&bad[None,:]
    conflicts=[base&weaker(e),base&weaker(e/s),base&weaker(e)&weaker(-s)]
    gpu.check()
    if gpu.meta['enabled']:
        import torch
        u,v,g,h=[torch.as_tensor(x,device='cuda') for x in (e,s,ok,bad)]
        valid=g[:,None]&h[None,:]
        A=u[:,None]<=u[None,:];B=(u[:,None]*v[None,:])<=(u[None,:]*v[:,None]);C=v[:,None]>=v[None,:]
        assert np.array_equal(torch.stack([A&valid,B&valid,A&C&valid]).cpu().numpy(),np.stack(conflicts))
        gpu.check()
    res=[]
    for k in range(3):
        sel=np.arange(len(rows))//64==k
        x=dict(safe=ids(sel&safe),veto=ids(sel&safe&~raw),false=ids(sel&bad))
        for name,m in zip(ORDER,conflicts):
            x[name]=dict(witnesses={str(i):ids(m[i]) for i in ids(sel&m.any(1))},
               ceiling=int((sel&ok&~m.any(1)).sum()),new_veto=ids(sel&m[:,128:].any(1)&~m[:,:128].any(1)))
        res.append(x)
    return res
def scalar(rows):
    bad=[n for n,r in enumerate(rows) if not r['safe'] and r['raw']]
    def no_better(x,y,k):
        if k=='scaled':return x['e']*y['s']<=y['e']*x['s']
        return x['e']<=y['e'] and (k=='absolute' or x['s']>=y['s'])
    res=[]
    for k in range(3):
        guard();a=range(64*k,64*(k+1))
        good=[i for i in a if rows[i]['safe']];veto=[i for i in good if not rows[i]['raw']]
        x=dict(safe=good,veto=veto,false=[i for i in a if i in bad])
        for method in ORDER:
            lost={};new=[]
            for i in good:
                if i in veto:continue
                witnesses=[j for j in bad if no_better(rows[i],rows[j],method)]
                if witnesses:
                    lost[str(i)]=witnesses
                    if min(witnesses)>=128:new.append(i)
            x[method]=dict(witnesses=lost,ceiling=len(good)-len(lost)-len(veto),new_veto=new)
        res.append(x)
    return res
def proc():
    return dict(pid=os.getpid(),ticks=workers.fixed.base.service.startticks(os.getpid()),cpus=sorted(os.sched_getaffinity(0)))
def role(name):
    guard();assert proc()['cpus']==[14]
    while workers._resources()[0]!=workers.CORES:
        guard();time.sleep(.5)
    if name=='prepare':return init()
    cfg=read(AUTH)
    assert time.time_ns()-cfg['start_ns']<cfg['seconds']*1e9 and not (OUT/'LOCAL_READBACK.json').exists()
    for p,h in cfg['inputs'].items():assert _sha(ROOT/p)==h
    assert not list(OUT.glob('FAIL*'))
    if name in ('matrix','scalar'):
        assert not (OUT/(name+'.json')).exists()
        cold=name=='scalar';data=load(cold)
        if cold:result=[scalar(z) for z in data];meta=None
        else:
            with (R.parent/'.stage_gpu.lock').open('rb') as g:
                try:fcntl.flock(g,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:os.environ['CUDA_VISIBLE_DEVICES']=''
                gpu=IdleGPU();result=[matrix(z,gpu) for z in data];meta=gpu.meta
        write(OUT/(name+'.json'),dict(proc=proc(),data=data,result=result,gpu=meta));return
    assert name=='check'
    a,b=[read(OUT/(k+'.json')) for k in ['matrix','scalar']]
    for z in (a,b):assert _retired(z['proc']['pid'],z['proc']['ticks'])
    confirm(a['data'],b['data']);assert a['result']==b['result']
    for x,y in zip(a['data'],b['data']):
        for m,n in zip(x,y):
            for k in ('e','s','observed'):assert abs(m[k]-n[k])<1e-12
    for j in range(2):
        for i,w in enumerate(a['result'][j]):
            print('UA'[j],BATCH[i],'safe',len(w['safe']),'veto',w['veto'],'false',w['false'],{k:w[k] for k in ORDER})
    write(OUT/'CHECK.json',dict(proc=proc(),state='AUDIT_PASS',gpu=a['gpu'],fit=0,physics=0,actor_updates=0,results=a['result']))
    fs=[AUTH,HERE,PROTO,*sorted(OUT.glob('*.json'))]
    assert sum(p.stat().st_size for p in fs)<7*2**20
    t.receipt(fs,OUT/'LOCAL_READBACK.json')
    print('SEALED',_sha(OUT/'LOCAL_READBACK.json'))
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as fp:
        fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:role(sys.argv[1])
        except BaseException:
            if OUT.exists() and not (OUT/'LOCAL_READBACK.json').exists() and not list(OUT.glob('FAIL*')):
                write(OUT/('FAIL_'+sys.argv[1]+'.json'),dict(error=traceback.format_exc()))
            raise

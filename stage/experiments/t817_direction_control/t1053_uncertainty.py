"""Layout-balanced empirical uncertainty for the two predeclared frozen actions."""
import sys,os,math,time,fcntl,traceback
from pathlib import Path
import numpy as np
from t1052_audit import R,E,D,ROOT,guard,workers,t,read,write,_sha,_retired,base,confirm
DEST=R/'t1053_calibration'
PIN=D/'T1053_CALIBRATION_AUTHORIZATION.json'
PROTO=D/'T1054_FACTOR_PROTOCOL.md'
SOURCES=D/'T1054_FACTOR_SOURCES.md'
HERE=Path(__file__).resolve()
SOURCE={
't1035_evidence':'28ea7d68be8a04407a8a019eea7a54932328ce4c048885d5dcfe85c39aff03e9',
't1041_evidence':'8061689c44dea25a6daa9b8f16647ad3477dc7e461cb6348c9fcf776cf27ae45',
't1045_evidence':'1de6d2a5b1ae3ff42c2f9c452193741f4166b1fd6c07d5325564a91c46da1b56',
't1049_response':'33373ebc8f144d1cb32d13b8a6720c726a2cb86ee519ffbbfe1cfc24bad4a74e',
't1052_response':'e8a67fd12fcbcd9eb2f760f36bf9efe034b9fecd49cab6b061722b852e64c3d9'}
def encode(v,j):
    return [*v['history'],*v['free'][j],.05*v['breach'],.05*v['hit'][j]]
def permits(v,j):
    return v is not None and v['joint'][j]>=.05 and v['breach']<.5 and v['hit'][j]<.5
def scale(bank,vec,cold=False):
    if cold:
        layouts={}
        for n,r in enumerate(bank):
            dist=math.fsum((a-b)**2 for a,b in zip(vec,r['x'],strict=True))
            k=r['layout']
            if k not in layouts or dist<layouts[k][0]:layouts[k]=(dist,n)
        idx=[i for d,i in sorted(layouts.values())[:5]]
        assert len(idx)==5
        s=math.sqrt(math.fsum(bank[i]['residual']**2 for i in idx)/5.)
    else:
        d=np.sum((np.array([b['x'] for b in bank])-vec)**2,axis=1)
        idx=[];seen=set()
        for i in np.argsort(d,kind='stable').tolist():
            k=bank[i]['layout']
            if k not in seen:idx.append(i);seen.add(k)
            if len(idx)==5:break
        assert len(idx)==5
        s=float(np.sqrt(np.mean(np.array([bank[i]['residual'] for i in idx])**2)))
    return max(.001,s),idx
def inference(v,cal,cold=False):
    a=[]
    for j,bank in enumerate(cal['banks']):
        if v is None:
            a.append(dict(s=None,margin=None,neighbors=[],raw=False,matched=False,adaptive=False));continue
        x=encode(v,j) if not cold else list(v['history'])+list(v['free'][j])+[v['breach']*.05,v['hit'][j]*.05]
        sig,near=scale(bank,x,cold)
        m=cal['coef'][j]*sig
        raw=permits(v,j)
        if cold:
            p=min([*v['history'],*([0.] if v['hit'][j]>=.5 else v['free'][j])])
            assert p==v['joint'][j]
            ok=lambda q: v['hit'][j]<.5 and v['breach']<.5 and p>.05+q+1.e-12
        else:
            ok=lambda q: raw and v['joint'][j]-.05-q>1.e-12
        a.append(dict(s=sig,margin=m,neighbors=near,raw=raw,matched=ok(cal['fixed'][j]),adaptive=ok(m)))
    return a
def prepare():
    assert not DEST.exists() and not PIN.exists()
    assert workers._resources()[0]==workers.CORES
    fs=[HERE,PROTO,SOURCES,E/'t1052_audit.py',E/'t1035_risk.py',D/'T1052_BALANCED_RESULTS.md',D/'T1049_RESPONSE_RESULTS.md',D/'T1050_ATTRIBUTION_RESULTS.md']
    for name,sha in SOURCE.items():
        guard();p=R/name;proof=p/'LOCAL_READBACK.json'
        assert _sha(proof)==sha;t.check_receipt(proof)
        for st in p.rglob('START.json'):
            u=read(st);assert _retired(u['pid'],u['ticks'])
        fs.extend([proof,p/'FORECAST.json',p/'read/RESULT.json'])
    for name in ['T1051_FACTOR','T1052_RESPONSE']:
        p=D/(name+'_AUTHORIZATION.json');cfg=read(p);assert _retired(cfg['service_pid'],cfg['service_ticks']);fs.append(p)
    write(PIN,dict(inputs={base.pin(p):_sha(p) for p in fs},start=time.time_ns(),seconds=600,bytes_max=16*2**20,
        k=5,reference_layouts=24,calibration_layouts=16,fit=0,actor_updates=0,physics=0,cpus=workers.topology()))
    DEST.mkdir()
def compute(cold):
    banks=[[],[]];dev=[]
    for src,name in enumerate(SOURCE):
        guard();f=R/name;z=read(f/'FORECAST.json')
        assert z.get('frozen',z.get('frozen_sha'))=='139cb2c7294bd7df1b88fe1f575c0ea61b25b6f16f8af5fe1c25cc1fb6a9a6fe'
        pred=z['predictions'] if src<3 else z['update'];rows=read(f/'read/RESULT.json')
        assert len(rows)==len(pred)==64
        for i,(r,b) in enumerate(zip(rows,pred,strict=True)):
            assert r['i']==b['i']==i and r['family']==i//8
            v=b['late'];assert v is not None
            for j in (0,1):
                if cold:
                    arm=next(u for u in r['arms'] if u['arm']==['unbraked','advance'][j])
                    good=arm['outcome']=='arrival' and all(g>=.05 for g in arm['gap'])
                    raw=min(v['history']+v['free'][j])>=.05 and max(v['hit'][j],v['breach'])<.5
                else:
                    arm=r['arms'][3-j];good=arm['clear'];raw=permits(v,j)
                if not raw:continue
                row=dict(layout=8*src+i//8,i=i,x=encode(v,j),residual=v['joint'][j]-min(arm['gap']))
                if src<3:banks[j].append(row)
                else:
                    sig,near=scale(banks[j],row['x'],cold)
                    dev.append(dict(src=name,i=i,j=j,layout=row['layout']-24,excess=v['joint'][j]-.05,s=sig,near=near,safe=good))
    bad=[v for v in dev if not v['safe']]
    def boundary(j,exclude=None):
        q=[v for v in bad if v['j']==j and v['layout']!=exclude]
        if not q:return None
        if cold:return [max(v['excess'] for v in q),max(v['excess']/v['s'] for v in q)]
        a=np.array([[v['excess'],v['s']] for v in q]);return [float(max(a[:,0])),float(max(a[:,0]/a[:,1]))]
    fixed,coef=map(list,zip(*(boundary(j) for j in [0,1])))
    omit=[[boundary(j,i) for j in [0,1]] for i in range(16)]
    for v in dev:
        j=v['j'];v['matched']=v['excess']>fixed[j]+1.e-12;v['adaptive']=v['excess']>coef[j]*v['s']+1.e-12
        assert v['safe'] or not (v['matched'] or v['adaptive'])
    return dict(banks=banks,coef=coef,fixed=fixed,development=dev,omissions=omit)
def run(role):
    guard()
    if role=='prepare':return prepare()
    q=read(PIN);assert time.time_ns()-q['start']<600e9
    assert not list(DEST.glob('FAIL*')) and not (DEST/'LOCAL_READBACK.json').exists()
    for f,sha in q['inputs'].items():assert _sha(ROOT/f)==sha
    if role in ('vector','scalar'):
        assert not (DEST/(role+'.json')).exists()
        entry=dict(pid=os.getpid(),ticks=workers.fixed.base.service.startticks(os.getpid()),cpu=list(os.sched_getaffinity(0)))
        write(DEST/(role+'.json'),dict(process=entry,output=compute(role=='scalar')));return
    assert role=='seal'
    a,b=[read(DEST/(k+'.json')) for k in ('vector','scalar')]
    for z in (a,b):
        p=z['process'];assert _retired(p['pid'],p['ticks']) and p['cpu']==[14]
    confirm(a['output'],b['output'])
    x=a['output']
    summary=dict(state='PASS',actor_updates=0,fit=0,physics=0,pid=os.getpid(),ticks=workers.fixed.base.service.startticks(os.getpid()),
        available=[len({u['layout'] for u in bank}) for bank in x['banks']],fixed=x['fixed'],coef=x['coef'],
        failures=[v for v in x['development'] if not v['safe']],unsupported_omit=[sum(z[j] is None for z in x['omissions']) for j in (0,1)])
    write(DEST/'CHECK.json',summary);print(summary)
    fs=[HERE,PIN,PROTO,SOURCES,*sorted(DEST.glob('*.json'))]
    assert sum(p.stat().st_size for p in fs)<15*2**20
    t.receipt(fs,DEST/'LOCAL_READBACK.json');print('receipt',_sha(DEST/'LOCAL_READBACK.json'))
if __name__=='__main__':
    with (R/'.stage_writer.lock').open('rb') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:run(sys.argv[1])
        except BaseException:
            if DEST.exists() and not (DEST/'LOCAL_READBACK.json').exists():write(DEST/('FAIL_'+sys.argv[1]+'.json'),dict(error=traceback.format_exc()))
            raise

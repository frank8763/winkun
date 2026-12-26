"""One-shot Stage service. Check retired original workers, pins and local receipts."""
from pathlib import Path
import fcntl,sys,time,traceback,shutil,os,math
import numpy as np
from t1082_paper import a,b,c,P,verify,scenes
from t1082_audit import R,E,D,read,write,s,t,ledger,confirm,workers,base,fixed,guard,_sha,_retired,_receipt,PANELS
from t1078_audit import MJB
HERE=Path(__file__).resolve()

import t1084_develop as prior
import t1087_observe as model
from t990_confirm import _unpack
OUT=s.pilot.OUT=R/'t1087_updates'
AUTH=s.pilot.AUTH=D/'T1087_UPDATES_AUTHORIZATION.json'
ROLES='zero verify prefix prefixqr solve solveqr freeze revisit revisitqr audit close'.split()
SRC=[HERE,E/'t1087_observe.py',E/'t1087_chain.sh',D/'T1087_UPDATES_PROTOCOL.md',prior.AUTH,
     prior.OUT/'LOCAL_READBACK.json',prior.OUT/'audit/RESULT.json',prior.OUT/'FROZEN.json',prior.HERE,
     E/'t1005_beams.py',E/'t1069_align.py',D/'T1069_ALIGNMENT_PROTOCOL.md',D/'T1081_REFRESH_PROTOCOL.md',
     *[p/k/'RESULT.json' for p,roles in [(prior.OUT,('solve','solveqr')),(b.OUT,('prefix','prefixqr','revisit','revisitqr'))] for k in roles]]
def prepare(dry):
    guard()
    assert not OUT.exists() and not AUTH.exists() and shutil.disk_usage(R).free>41*2**30
    assert workers._resources()[0]==workers.CORES and workers.available_gib()>=10
    assert _sha(prior.AUTH)=='dcfbad3eb5edf67f998c5e38d52a0be2e6d50fe82e788da74dd2d8eee8cc0945'
    assert _receipt(prior.OUT,prior.AUTH,guard)['sha256']=='6fb6037780d07ab89f8abda0d29bf02cec11da20dbaf8d8b46d55581a72d0986'
    d=read(prior.AUTH);assert _retired(d['service_pid'],d['service_ticks'])
    assert not read(prior.OUT/'audit/RESULT.json')['go_new_layout']
    for f in prior.OUT.rglob('START.json'):
        v=read(f);assert _retired(v['pid'],v['ticks']) and read(f.parent/'END.json')['state']=='PASS'
    pins=dict(d['inputs'])
    for f in SRC:assert pins.setdefault(base.pin(f),_sha(f))==_sha(f)
    s.leases.verify_inputs(dict(inputs=pins))
    assert model.test()['one_ray']
    print('READY',len(pins),workers.available_gib(),flush=True)
    if dry:return
    pid=int(os.environ['STAGE_SERVICE_PID'])
    write(AUTH,dict(service_pid=pid,service_ticks=fixed.base.service.startticks(pid),start_ns=time.time_ns(),
        inputs=pins,roles=ROLES,seconds=1800,bytes_max=112*2**20,cpus=workers.topology(),
        groups=['dev',*PANELS],variants=model.KEYS,fit_per_path=44,ridge=.01,diagnostic_only=True,
        cuts=list(model.CUTS),primary=9,physics=0,optimizer_steps=0,actor_updates=0))
    OUT.mkdir()
def past(tag,cold):
    if tag=='dev':return read(b.OUT/('prefixqr' if cold else 'prefix')/'RESULT.json')
    return read(b.OUT/('revisitqr' if cold else 'revisit')/'RESULT.json')[tag]['records']
def extract(tag,i,d,cold):
    path=a.source(tag,i);f=path/'trace.npz'
    with np.load(f,allow_pickle=False) as n:
        states=n['states'][:30].astype(float)
        assert states.shape==(30,120)
        obs=model.scan(states,d,cold)
        if not cold:p=n['poses'][18:31]
    if cold:
        p=np.frombuffer(_unpack(path,read(path/'DONE.json'),'physics.f64',136),'<f8').reshape(-1,17)[1799:3000:100,:3]
        z=(p[1:,0]-p[0,0]+1j*(p[1:,1]-p[0,1]))*np.exp(-1j*p[0,2])
        y=np.column_stack([z.real,z.imag,p[1:,2]-p[0,2]])
    else:y=a.mo.target(p,False)
    assert y.shape==(12,3)
    return dict(i=i,**obs,target=y.tolist())
def worker(work,d,role,slot):
    cold=role=='prefixqr'
    aligned,_,_=prior.initial.group('dev',cold);items=[]
    for i in range(slot,192,16):
        guard();items.append(extract('dev',i,aligned[i],cold))
    return dict(items=items,cpu=workers.topology()[slot])
def measure(z,cold):
    y=np.asarray([v['target'] for v in z])
    obs=np.asarray([v['pose'] for v in z])
    x=np.asarray([v['x'] for v in z])
    assert x.shape==(len(z),11,25)
    return x,y,obs
def evaluate(tag,z,folds,cold):
    x,y,obs=measure(z,cold);d,p,priorrows=prior.initial.group(tag,cold)
    rec=past(tag,cold);n=len(z);early=tag=='dev'
    assert n==(192 if early else 64)
    np.testing.assert_allclose(y[:,:,0]*1e3,a.labels(tag,cold)[:,:,0].cumsum(1),rtol=0,atol=1e-8)
    if early:truth=[v['truth'] for v in priorrows]
    else:
        ref=read(PANELS[tag][1]/'read/RESULT.json')
        truth=[[bool(r['clear']) for r in v['arms'][3:1:-1]] for v in ref]
    first=np.array([v['first'] for v in rec])
    ori=np.asarray(p).copy();ori[:,:,0]=[v['Multi']['lon'] for v in priorrows]
    assert [v['i'] for v in rec]==[v['i'] for v in z]==list(range(n))
    delta=lambda v:a.model.delta(v,cold)
    rms=lambda v:float(np.sqrt(np.mean(v*v))) if not cold else math.sqrt(math.fsum(float(k)**2 for k in v.ravel())/v.size)
    base=np.asarray(truth,bool);score_a=np.array([v['Multi']['adjusted'][1] for v in priorrows])
    assert np.array_equal(score_a>.05+1e-12,[v['Multi']['calibrated'][1] for v in priorrows])
    cuts={}
    for j in model.CUTS:
        guard()
        v=np.vstack([model.future(x[l:l+64],folds[l//64 if early else 0]['m'],j,cold) for l in range(0,n,64)])
        q=np.stack([y[:,j:,k]-y[:,j-1:j,k] for k in range(3)],axis=2)
        forecasts={k:[] for k in model.KEYS};scores={k:[] for k in model.KEYS}
        for i in range(n):
            if i%4==0:guard()
            item=priorrows[i]['Multi'];cal=folds[i//64 if early else 0]['cal']
            for k,path in model.paths(z[i],ori[i],j,v[i],cold).items():
                scores[k].append(model.score(path,d[i],item,cal,cold))
                forecasts[k].append(path[j:12]-path[j-1])
        below=(first>=0)&(first<=(18+j)*100)
        valid=np.array([r['valid'][j-1] for r in z])
        res={}
        for k in model.KEYS:
            future=np.asarray(forecasts[k]);tru=delta(q[:,:,0])*1e3;pred=delta(future[:,:,0])*1e3
            if k=='Predict':np.testing.assert_allclose(future,v,rtol=0,atol=1e-10)
            safety={}
            for col,method in enumerate(('Tilt','Bound')):
                u=np.array(scores[k])[:,col];allow=np.c_[u,score_a]>.05+1e-12
                if cold:allow=np.array([[min(lo-.05,1)>1.e-12,ac>.05+1.e-12] for lo,ac in zip(u,score_a)])
                good=(base==allow).all(1);lo=np.flatnonzero(np.arange(n)%4<2)
                def swap(h):
                    a=h[:,0].astype(int)-h[:,1]
                    return [int(i) for i in lo if a[i]*a[i+2]==-1]
                tr,pr=swap(base),swap(allow)
                safety[method]=dict(kept=(allow&base).sum(0).tolist(),false=(allow&~base).sum(0).tolist(),
                  lost=np.flatnonzero(~allow[:,0]&base[:,0]).tolist(),unsafe=np.flatnonzero(allow[:,0]&~base[:,0]).tolist(),
                  swap=[i for i in tr if good[i] and good[i+2]],fake=[i for i in pr if i not in tr],
                  prior_breach=int(below.sum()),already_and_allowed=int((below&allow[:,0]).sum()),
                  pending_unsafe=int((~below&~base[:,0]).sum()),pending_false=int((~below&~base[:,0]&allow[:,0]).sum()))
            res[k]=dict(scores=scores[k],safety=safety,remaining=rms(pred-tru),zero=rms(tru),point=rms((future[:,:,0]-q[:,:,0])*1e3),
              net=rms((pred-tru)[:,-1]),zero_net=rms(tru[:,-1]),hit=int(((abs(pred)>1e-6)&(abs(tru)>1e-6)&(pred*tru>0)).sum()),
              ties=int((abs(pred)<=1e-6).sum()),n=pred.size)
        cuts[str(j)]=dict(methods=res,valid=int(valid.sum()),range_rms=rms((np.array([w['ranges'][j-1] for w in z])-y[:,j-1,0])*1e3),
           pose_rms=[rms((obs[:,j-1,k]-y[:,j-1,k])*1e3) for k in range(3)])
    return dict(cuts=cuts,truth=truth,first=first.tolist(),score_a=score_a.tolist())
def develop(cold):
    z=s.end('prefixqr' if cold else 'prefix');x,y,_=measure(z)
    f=read(prior.OUT/('solveqr' if cold else 'solve')/'RESULT.json')['folds']
    folds=[]
    for l,(tr,te) in enumerate(a.splits()):
        guard();assert tr.tolist()==f[l]['train']
        folds.append(dict(m=model.learn(x[tr],y[tr],cold),cal=f[l]['cal'],train=tr.tolist()))
    return dict(folds=folds,data=evaluate('dev',z,folds,cold))
def check_gpu(main):
    with (R.parent/'.stage_gpu.lock').open('rb') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return dict(enabled=False,reason='busy')
        gpu=prior.IdleGPU()
        if not gpu.meta['enabled']:return gpu.meta
        import torch
        t=lambda z:torch.as_tensor(np.asarray(z),dtype=torch.float64,device='cuda')
        x,y,_=measure(s.end('prefix'));err=0.;n=0
        for b,f in enumerate(main['folds'][:3]):
            for j in model.CUTS:
                gpu.check();v=x[64*b:64*b+64];h=t(v[:,j-1])
                q=torch.stack([((h-t(m['mx']))/t(m['sx']))@t(m['coef'])+t(m['bias']) for m in f['m'][:12-j]],1)
                e=float((q-t(model.future(v,f['m'],j,False))).abs().max().item());n+=q.numel();err=max(err,e)
        gpu.check();assert err<1e-10 and n==192*66*3
        return dict(**gpu.meta,n=n,max_SI=err)
def execute(role,d):
    if role in ('zero','verify'):return model.test()
    if role in ('prefix','prefixqr'):
        parts=workers.supervise(OUT/role,d,role,HERE)
        assert [u['cpu'] for u in parts]==workers.topology()
        rows=sorted([v for w in parts for v in w['items']],key=lambda v:v['i'])
        assert len(rows)==192
        return rows
    if role in ('solve','solveqr'):return develop(role=='solveqr')
    if role=='freeze':
        z=s.end('solve');q=s.end('solveqr');confirm(s.end('prefix'),s.end('prefixqr'));confirm(z,q)
        write(OUT/'FROZEN.json',dict(main=z['folds'][3],qr=q['folds'][3]))
        return dict(sha=_sha(OUT/'FROZEN.json'),gpu=check_gpu(z))
    assert _sha(OUT/'FROZEN.json')==s.end('freeze')['sha']
    if role in ('revisit','revisitqr'):
        cold=role=='revisitqr';f=read(OUT/'FROZEN.json')['qr' if cold else 'main'];out={}
        for tag in PANELS:
            guard();align,_,_=prior.initial.group(tag,cold)
            z=[extract(tag,i,d,cold) for i,d in enumerate(align)]
            out[tag]=dict(records=z,data=evaluate(tag,z,[f],cold))
        return out
    assert role=='audit'
    r=s.end('revisitqr');confirm(s.end('revisit'),r)
    data={'dev':s.end('solveqr')['data']}|{tag:q['data'] for tag,q in r.items()}
    for tag,x in data.items():
        ref=read(prior.OUT/'audit/RESULT.json')
        if tag!='dev':assert x['truth']==ref['retrospective'][tag]['Roll']['truth']
        assert all(set(z['methods'])==set(model.KEYS) for z in x['cuts'].values())
    logs={k:ledger(OUT/k,read(OUT/k/'SAMPLING.json')) for k in ('prefix','prefixqr')}
    return dict(state='AUDIT_PASS',data=data,frozen=s.end('freeze'),ledger=logs,diagnostic_only=True,go_new_layout=False,
                actor_updates=0,optimizer_steps=0,physics=0,solves_per_path=44)
def main(role):
    guard()
    if role in ('dry','prepare'):return prepare(role=='dry')
    d=read(AUTH)
    assert d['roles']==ROLES and time.time_ns()-d['start_ns']<d['seconds']*10**9
    assert int(os.environ['STAGE_SERVICE_PID'])==d['service_pid'] and not _retired(d['service_pid'],d['service_ticks'])
    s.leases.verify_inputs(d)
    if role!='zero':s.end(ROLES[ROLES.index(role)-1])
    if role=='close':
        assert s.end('audit')['state']=='AUDIT_PASS'
        files=[AUTH,*SRC,*sorted(f for f in OUT.rglob('*') if f.is_file())]
        assert sum(f.stat().st_size for f in files)<d['bytes_max']-2**20
        t.receipt(files,OUT/'LOCAL_READBACK.json')
        return
    s.l.record(OUT/role,lambda:execute(role,d))


if __name__=='__main__':
    assert __debug__
    role=sys.argv[1]
    if role=='worker':
        workers.worker(sys.argv[2],int(sys.argv[3]),worker)
    else:
        with (R/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            assert role in ['dry','prepare',*ROLES]
            assert not (OUT/role).exists() and not (OUT/'LOCAL_READBACK.json').exists()
            assert not list(OUT.rglob('FAIL*')) and not (OUT/'STOP').exists()
            try:
                main(role)
                print(role,'PASS',flush=True)
            except BaseException:
                if OUT.exists() and not (OUT/'LOCAL_READBACK.json').exists():
                    write(OUT/('FAILURE_'+role+'.json'),dict(error=traceback.format_exc()))
                raise


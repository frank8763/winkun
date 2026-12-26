"""T1131. Offline component distances, pre-handoff prediction and measured reward attribution."""
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
from collections import Counter
import fcntl,gzip,json,math,sys,subprocess,time,traceback
import numpy as np
import t1091_r1_exporter as x
R=x.RUNS;E=x.HERE;D=x.DOC
O=R/'t1131_clearance';T=R/'t1130_turn';A=T/'analysis'
REG=O/'REGISTRATION.json'
def rel(p):return str(p.relative_to(x.ROOT))
def retired(z):
    p=Path('/proc',str(z['pid']),'stat')
    return not p.exists() or int(p.read_text().rsplit(')',1)[1].split()[19])!=int(z['ticks'])
def verify(reg,g):
    for k,h in reg['pins'].items():
        g.check()
        assert x.sha(x.ROOT/k)==h,k
    assert not (O/'STOP').exists()
def register(g):
    assert not O.exists() and not list(R.glob('t1131*'))
    assert not subprocess.check_output(['systemctl','--user','list-units','stage*.service','--state=running','--no-legend'],text=True).strip()
    for i in range(8,16):assert Path(f'/sys/devices/system/cpu/cpu{i}/topology/thread_siblings_list').read_text().strip()==f'{i},{i+16}'
    for name in ['RECEIPT.sha256','SHA256.txt']:subprocess.run(['sha256sum','--check','--quiet',str(T/name)],check=True,cwd=x.ROOT)
    last=x.read(T/'LOCAL_READBACK.json')
    assert last['files']==1140 and last['decision']=='NO-GO' and last['sha256_list']==x.sha(T/'SHA256.txt')
    assert retired(last) and all(retired(dict(pid=p,ticks=t)) for p,t in last['retired'])
    prior={l.split('  ',1)[1]:l[:64] for l in (T/'SHA256.txt').read_text().splitlines()}
    cold=x.read(T/'cold/RESULT.json')
    assert cold['steps']==268588 and cold['episodes']==192 and cold['status']=='PASS'
    audit=x.read(A/'INDEPENDENT.json')
    assert audit['status']=='PASS_CONTINUED_AGGREGATION' and audit['engineering']=='FAIL'
    old=x.read(R/'t1109_fork/REGISTRATION.json')['cards']
    cards=x.read(T/'REGISTRATION.json')['cards']
    assert len(old)==32 and len(cards)==64
    assert len({c['layout'] for c in cards.values()})==8 and all(x.partition(c['layout'])==c['split']=='TRAIN' for c in cards.values())
    inputs=[T/'REGISTRATION.json',T/'cold/RESULT.json',R/'t1109_fork/REGISTRATION.json',R/'t1111_early/REGISTRATION.json',
            T/'FIELD_UNIT_MAP.json',T/'zero/RESULT.json',T/'AUDIT_FAIL_1797597758312152399.json',D/'T1130_TURN_PROTOCOL.md',D/'T1130_TURN_REPORT.md',
            *[A/(j+'.json') for j in ['INDEPENDENT','RESULT','CASES','PAIRS']],x.ENV,x.V7/'phase10_stage1a_dense_env.py',
            R/'t1128_factory/patched.mjb',R/'t1128_factory/ASSEMBLY_CONTRACT.json',R.parent/'t444_paired_retention/geometry.mjb.gz']
    for s in ['t1091_r1_cold','t1096_cold','t1123_independent','t1093_gpu','t1098_data','t1098_fit','t1091_r1_exporter','t1096_geometry_audit','t1128_guard','t1129_independent',
              't946_geometry','t947_range','t1130_score','t1130_cold','t1130_turn']:
        inputs.append(E/(s+'.py'))
    paths={}
    for i,base in enumerate(sorted(old)):
        for side in ['O','M']:
            n=base+'_'+side
            assert (cards[n]==old[base])==(side=='O')
            for j,a in enumerate('NLR'):
                p=(R/('t1111_early' if not j else 't1109_fork')/'physical'/f'slot{i%16}'/(base+'-B0') if side=='O' and j<2
                   else T/'physical'/f'slot{i%16}'/(n+f'-B{j}'))/'ticks.jsonl.gz'
                paths[n+':'+a]=rel(p);inputs.append(p)
    assert len(set(paths.values()))==len(paths)==192 and set(paths.values())=={k for k in prior if k.endswith('/ticks.jsonl.gz')}
    for p in inputs:
        g.check();assert prior[rel(p)]==x.sha(p),p
    inputs.extend([T/'SHA256.txt',T/'LOCAL_READBACK.json',T/'RECEIPT.sha256',D/'T1131_CLEARANCE_PROTOCOL.md',E/'t1131_clearance.py',E/'t1131_independent.py'])
    assert x.sha(D/'T1131_CLEARANCE_PROTOCOL.md')=='d42c646036bd8fcb8cb359146bf05eabc73df5b3b63b49b52f63705364d0183'
    assert x.read(T/'REGISTRATION.json')['reward_terms'][6]=='proximity'
    assert np.__version__=='2.2.6'
    O.mkdir()
    x.write(REG,dict(paths=paths,pins={rel(p):x.sha(p) for p in inputs},split='seen TRAIN only',families=sorted({v['layout'] for v in cards.values()}),
      cap=dict(rows=268588,episodes=192,static_per_episode=5,rays=12892224,seconds=210,bytes=32*2**20),physics=0,policy_queries=0,
      previous_exits=1+len(last['retired']),resources=g.stats(),**x.identity(),**x.BASE))
    print('registered',x.sha(REG))
def ban(*args,**kwargs):raise RuntimeError('offline only')
def poses(tt):
    q=np.array([v['qpos'][:7] for v in tt]);w,x1,y,z=q[:,3:].T
    return np.column_stack([q[:,:2],np.arctan2(2*(w*z+x1*y),1-2*(y*y+z*z))])
def ray_source(dev,c,pose,reward):
    t=dev.t
    p=dev.tensor(pose);yaw=p[:,2];N=len(p)
    beam=yaw[:,None]+dev.tensor(np.linspace(-math.pi*.75,math.pi*.75,48,dtype='f4'))
    center=dev.tensor(c['origin'])+dev.tensor(c['velocity'])*dev.tensor(np.arange(1,N+1)*.002)[:,None,None]
    xy=p[:,:2]+.48*t.stack((yaw.cos(),yaw.sin()),dim=1)
    dx,dy=(center-xy[:,None,:]).unbind(2)
    u=beam.cos()[:,:,None];v=beam.sin()[:,:,None]
    along=dx[:,None,:]*u+dy[:,None,:]*v
    disc=dev.tensor(c['radius'])**2-(dx[:,None,:]*v-dy[:,None,:]*u)**2
    root=disc.clamp(min=0).sqrt()
    near=t.where(along>=root,along-root,along+root)
    best=t.where((disc>=0)&(near>=0)&(near<6),near,6.).amin(1)
    value,who=best.min(1)
    ambiguous=((best-value[:,None]).abs()<=1e-10).sum(1)>1
    meters=((value/6).float()*6).double()
    pred=-.25*((.28-meters)/.28).clamp(0,1)**2
    diff=(pred-dev.tensor(reward)).abs()
    src=t.where((diff>1.e-8)|ambiguous,3,who.clamp(max=2))
    src=t.where(dev.tensor(reward)<0,src,-1)
    return src.cpu().numpy(),diff.cpu().numpy(),value.cpu().numpy()
def project(dev,c,pose):
    t=dev.t
    begin=dev.tensor(pose[599])
    dp=begin-dev.tensor(pose[499])
    dp[2]=t.atan2(dp[2].sin(),dp[2].cos())
    elapsed=dev.tensor(np.arange(1,301))
    future=begin+elapsed[:,None]/100*dp
    people=dev.tensor(c['origin'][:2])+dev.tensor(c['velocity'][:2])*((elapsed+600)*.002)[:,None,None]
    dx,dy=(people-future[:,None,:2]).unbind(2)
    ang=future[:,2:3];co=ang.cos();si=ang.sin()
    a=(dx*co+dy*si).abs()-.43;b=(dy*co-dx*si).abs()-.27
    return (t.hypot(a.clamp(min=0),b.clamp(min=0))+t.maximum(a,b).clamp(max=0)-dev.tensor(c['radius'][:2])).cpu().numpy()
def forecast(first,m,proj):
    z=[]
    for j in [0,1,2]:
        past=first[j] if j<2 else min((p for p in first if p!=None),default=None)
        if m<=600 or past!=None and past<=600:
            z.append(dict(label='excluded'));continue
        arr=proj[:,j] if j<2 else np.min(proj,axis=1)
        true=past if past!=None and past<=900 else None
        idx=np.flatnonzero(arr<.05)
        hit=int(idx[0])+601 if len(idx) else None
        label=('TP' if hit else 'FN') if true else ('censored' if m<900 else 'FP' if hit else 'TN')
        z.append(dict(label=label,actual=true,alarm=hit,minimum=float(arr.min()),at_event=float(arr[true-601]) if true else None))
    return z
def group(v):
    if v==23:return 'base'
    if v in [25,27]:return 'front_wheel'
    if v in [29,31]:return 'rear_wheel'
    return 'other'
def locations(world,c,tt,first,src):
    from t1096_geometry_audit import refit_world
    from t947_range import measure
    m,d=world.m,world.d;out={};err=0.
    fixed={600} if len(tt)>=600 else set()
    live=sorted(fixed|{v-j for v in first if v for j in (0,1) if v>j})
    assert len(live)<=5
    for k in live:
        z=tt[k-1];d.qpos[:]=z['qpos']
        m.geom_pos[world.g,:2]=np.array(c['origin'])+(k*.002)*np.array(c['velocity'])
        refit_world(m,world.g);world.mj.mj_forward(m,d)
        assert d.time==0
        contacts={(i,j) for v in d.contact for i,j in [(int(v.geom1),int(v.geom2)),(int(v.geom2),int(v.geom1))]}
        out[str(k)]=[]
        for j,post in enumerate(world.g[:2]):
            vals={p:float(measure(world.mj,m,d,p,post,contacts,True)['gap']) for p in world.parts}
            low=min(vals.values());ids=[p for p in vals if vals[p]-low<=1e-10]
            zero=m.geom(post).name in z['contact']
            err=max(err,abs(low-z['surface'][j]),abs((0. if zero else low)-z['gap'][j]))
            assert err<2e-8
            out[str(k)].append(dict(distance=low,parts=ids,contact=zero,kind='contact' if zero else group(ids[0]) if len(ids)==1 else 'tie',
                 source=int(src[k-1]),proximity=z['terms'][6]))
    return out,err
def exposure(reward,src,gap,start,stop):
    v=reward[start:stop];s=src[start:stop];m=gap[start:stop]<.05
    codes=m[:,0].astype(int)+2*m[:,1]
    sums=lambda keys:[float(v[keys==i].sum()) for i in range(4)]
    return dict(steps=len(v),active=int(np.sum(v<0)),total=float(v.sum()),by_source=sums(s),by_breach=sums(codes))
def split_rows(data):
    sets={}
    for side in 'OM':
        for a in 'NLR':
            keys=[k for k in data if k.endswith('_'+side+':'+a)]
            natural=lambda k:data[k[:-1]+'N']['end']=='rear'
            hard=lambda k:all(data[k[:-1]+b]['end']=='front' for b in 'LR')
            for key,sub in [('all',keys),('narrow',[k for k in keys if natural(k) and '-W0-' in k]),
                            ('both_front',[k for k in keys if natural(k) and '-W0-' in k and hard(k)])]:
                v=[data[k] for k in sub]
                loc=[]
                for j in [0,1]:
                    r=[(z['first'][j],z['snap'][str(z['first'][j])][j]) for z in v if z['first'][j]]
                    loc.append(dict(breaches=len(r),by_600=sum(k<=600 for k,_ in r),active=sum(y['source']>=0 for k,y in r),
                        same=sum(y['source']==j for k,y in r),kind=dict(Counter(y['kind'] for k,y in r)),
                        times=[min(k for k,_ in r),max(k for k,_ in r)] if r else []))
                conf=[]
                for j in [0,1,2]:
                    test=[z['prediction'][j] for z in v]
                    conf.append(dict(count=dict(Counter(b['label'] for b in test)),lead100=sum(b['label']=='TP' and b['actual']>=700 for b in test)))
                sets[side+a+'_'+key]=dict(n=len(v),first=loc,prediction=conf)
    return sets
def contrasts(data):
    out={}
    for n in sorted({k.split(':')[0] for k in data}):
        for key in ['R-L','L-N','R-N']:
            v=[data[n+':'+a] for a in (key[0],key[2])]
            if not all(r['steps']==1800 and r['end']=='timeout' for r in v) or v[0]['full']==v[1]['full']:continue
            ok,bad=sorted(v,key=lambda z:not z['full'])
            d=ok['G']-bad['G'];p=ok['windows'][0]['total']-bad['windows'][0]['total']
            out[n+':'+key]=dict(safe=ok['arm'],G=d,prox=p,rest=d-p,wrong=d< -1e-10,
                segment=[u['total']-w['total'] for u,w in zip(ok['windows'][1:],bad['windows'][1:])],
                source=np.subtract(ok['windows'][0]['by_source'],bad['windows'][0]['by_source']).tolist(),
                breach=np.subtract(ok['windows'][0]['by_breach'],bad['windows'][0]['by_breach']).tolist())
    return out
def work(g,stack):
    reg=x.read(REG);verify(reg,g);assert retired(reg)
    x.write(O/'START.json',dict(reg=x.sha(REG),**x.identity(),**x.BASE))
    import mujoco as mj
    from t1129_independent import Assembled
    from t1098_fit import Device
    for method in ['mj_step','mj_step1','mj_step2']:stack.enter_context(patch.object(mj,method,ban))
    for p in [R.parent/'.stage_gpu.lock',R/'.stage_gpu.lock']:
        lock=stack.enter_context(p.open('rb'));fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    dev=Device(g);stack.enter_context(dev.t.inference_mode())
    world=Assembled(mj)
    assert world.fields(x.read(R/'t1128_factory/ASSEMBLY_CONTRACT.json'))==x.read(R/'t1128_factory/ASSEMBLY_CONTRACT.json')
    cards=x.read(T/'REGISTRATION.json')['cards'];cases=x.read(A/'CASES.json')
    results={};nsteps=miss=unknown=poses_n=0;emax=gmax=0.
    for key,path in reg['paths'].items():
        dev.check();assert not (O/'STOP').exists()
        n,a=key.split(':');c=cards[n];prior=cases[n][a];world.reset(c)
        with gzip.open(x.ROOT/path,'rb') as stream:tt=[json.loads(line) for line in stream]
        m=len(tt);nsteps+=m
        assert m==prior['steps'] and nsteps<=268588 and all(z['step']==k and abs(z['time']-.002*k)<=1e-10 for k,z in enumerate(tt,1))
        gaps=np.array([r['gap'] for r in tt]);pos=poses(tt)
        first=[int(np.argmax(v<.05))+1 if np.any(v<.05) else None for v in gaps.T]
        assert first==prior['first']
        p=np.array([r['terms'][6] for r in tt])
        src,diff,meters=ray_source(dev,c,pos,p)
        assert np.isfinite(diff).all()
        miss+=int(np.sum(diff>1e-8));unknown+=int(np.sum(src==3));emax=max(emax,float(max(diff)))
        snap,err=locations(world,c,tt,first,src);gmax=max(gmax,err);poses_n+=len(snap)
        pred=forecast(first,m,project(dev,c,pos) if m>600 else None)
        windows=[exposure(p,src,gaps,i,j) for i,j in [(100,m),(100,min(m,600)),(600,m)]]
        G=math.fsum(z['reward'] for z in tt[100:])
        assert abs(G-prior['G'])<1e-8 and abs(windows[0]['total']-prior['terms'][6])<1e-8
        assert abs(sum(windows[0]['by_source'])-windows[0]['total'])<1.e-8
        results[key]=dict(arm=a,steps=m,first=first,snap=snap,windows=windows,prediction=pred,end=prior['end'],full=prior['full'],G=G,
            mismatch=int((diff>1e-8).sum()),error=float(max(diff)),unknown=int((src==3).sum()),source_hash=x.digest(src.tolist()))
    pairs=contrasts(results);groups=split_rows(results)
    assert nsteps==268588 and len(results)==192 and len(pairs)==24 and sum(r['wrong'] for r in pairs.values())==9
    verify(reg,g)
    for name,v in [('CASES',results),('PAIRS',pairs),('GROUPS',groups)]:x.write(O/(name+'.json'),v)
    x.write(O/'RESULT.json',dict(status='COMPLETE',reg=x.sha(REG),sha={k:x.sha(O/(k+'.json')) for k in ['CASES','PAIRS','GROUPS']},
           steps=nsteps,rays=48*nsteps,static=poses_n,distances=52*poses_n,geometry_error=gmax,reward_error=emax,
           mismatch=miss,unknown=unknown,physics=0,policy_queries=0,actor_gate='NO-GO',resources=dev.summary(),**x.identity(),**x.BASE))
if __name__=='__main__':
    with x.locked(),(R.parent/'.stage_native_exclusive.lock').open('rb') as fd,ExitStack() as stack:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            if sys.argv[1]=='register':register(x.Guard())
            else:
                assert sys.argv[1]=='read' and not (O/'START.json').exists()
                work(x.Guard(),stack)
        except BaseException:
            x.write((O if O.exists() else D)/f'T1131_FAIL_{time.time_ns()}.json',dict(trace=traceback.format_exc(),**x.identity(),**x.BASE))
            raise

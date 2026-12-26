"""T903: change only the source of the far-field side coefficient."""
from pathlib import Path
from unittest.mock import patch
import hashlib,json,os,sys,time
import numpy as np
import t895_open_side as s

core,base,leases,fixed,read=s.core,s.base,s.leases,s.fixed,s.read
ENTRY=Path(__file__).resolve()
DESIGN=base.DOC/'T903_SIDE_DESIGN.json'
PROTOCOL=base.DOC/'T903_SIDE_PROTOCOL.md'
ARMS=('live','left','right')
SCENES=('static','dynamic')
NAMES=[f't903_side_panel_{i:02d}' for i in range(8)]
def task(i):return f't502_field_sector{i}_offset3'

def digest(identity):
    return hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()

def prepare():
    assert not DESIGN.exists() and all(not (base.BASE/n).exists() and not fixed.authorization(n).exists() for n in NAMES)
    assert os.sched_getaffinity(0)<=leases.resource_sample()[0]
    d=read(s.DESIGN)
    files=[ENTRY,PROTOCOL,s.DESIGN,s.ENTRY,s.parent.ENTRY,s.parent.DESIGN,s.PROTOCOL,s.recovery.ENTRY]
    pins=s.pins_for(d,s.OUT,files)
    for ref,source in ((s.REPORT,s.parent),(s.OUT,s)):
        data=read(ref/'CHECKED_RESULTS.json')
        base.window.small.checked_members(ref/'LOCAL_READBACK.json')
        assert data['policy']==read(source.DESIGN)['policy'] and data['measured']==48 and not data['missing']
        for rec in data['records']:
            idx=fixed.ROOT/rec['index']
            assert fixed.sha(idx)==rec['index_sha256']
            s.checked(idx.parent)
            pins[rec['index']]=rec['index_sha256']
    assert d['source_policy']==read(s.parent.DESIGN)['policy'] and d['identity']['calibration']==s.fit()
    table=read(s.OUT/'CHECKED_RESULTS.json')['table']
    for k,v in table.items():
        if v['offset']==3:continue
        for env in SCENES:
            u,w=[fixed.ROOT/v[env][f]['trace'] for f in ('parent','new')]
            with np.load(u) as a,np.load(w) as b:
                assert a['states'][0,96]*10<=10.5
                for key in ('states','actions','poses','flags'):assert np.array_equal(a[key],b[key])
            assert fixed.sha(u.with_name('physics.f64'))==fixed.sha(w.with_name('physics.f64'))
    bykey={(j['task'],j['environment']):j for jobs in d['blocks'].values() for j in jobs}
    blocks={n:[dict(bykey[task(i),env],arm=a) for a in ARMS for env in SCENES] for i,n in enumerate(NAMES)}
    assert sum(j['limit'] for jobs in blocks.values() for j in jobs)==4020768
    policies={a:digest(dict(parent=d['source_policy'],code=fixed.sha(ENTRY),arm=a)) for a in ARMS}
    leases.verify_inputs(dict(inputs=pins))
    base.dump(DESIGN,dict(inputs=pins,identity=d['identity'],policies=policies,blocks=blocks,
                           cards=d['cards'],roots={},order=NAMES,short_medium_verified=32))
    print('locked',len(pins),policies,leases.resource_sample(),flush=True)

def attach(q,torch,gain,arm,audit):
    parent,reset=q.location,q.reset_noise
    start=[]
    r=s.RADIUS
    def clear():
        reset()
        start.clear()
    def location(h,n):
        mu=parent(h,n)
        obs=n*q.scale+q.mean
        rays=6*obs[...,:48].clamp(0,1)
        dist=obs[...,96]*10
        if not start:start.append((core.smooth((dist-10.5)/1.5).detach(),float(dist[0])))
        gate,d0=start[0]
        if arm=='live':
            widths=(rays.unfold(-1,3,1).amin(-1)-r).relu()
            v=(widths[...,23:39].mean(-1)-widths[...,7:23].mean(-1))/r
            c=v.clamp(-1.,1.)*gate
        else:
            assert arm in ('left','right')
            c=gate if arm=='left' else -gate
        alpha=c.abs()*core.smooth((dist-9)/2)*core.smooth(rays[...,8:40].amin(-1)/r-1.)
        u=(1.35*(torch.pi*obs[...,97]+(torch.pi/3)*c).sin()/gain).tanh()
        out=torch.stack((mu[...,0],mu[...,1]+alpha*(u-mu[...,1])),-1)
        if audit:
            x=obs[0].numpy()
            a=np.clip(x[:48],0,1)*6.
            radius=np.hypot(.43,.395000001)
            def S(y):
                z=np.clip(y,0.,1.)
                return 3*z*z-2*z**3
            spans=[max(0.,min(a[i-1:i+2])-radius) for i in range(8,40)]
            signed=np.clip((np.mean(spans[16:])-np.mean(spans[:16]))/radius,-1,1)
            b={'left':1.,'right':-1.,'live':signed}[arm]*S((d0-10.5)/1.5)
            w=abs(b)*S((10*x[96]-9)/2)*S((min(a[8:40])-radius)/radius)
            ref=(1-w)*float(mu[0,1])+w*np.tanh(1.35*np.sin(np.pi*(x[97]+b/3))/gain)
            assert abs(float(c[0])-b)<1e-12 and abs(float(out[0,1])-ref)<1e-12
            assert torch.equal(out[...,0],mu[...,0])
        return out
    q.reset_noise,q.location=clear,location
    return q

def model(learner,arg,full=False):
    path,arm=arg
    d=read(DESIGN)
    with patch.object(core,'ENTRY',s.parent.ENTRY):
        q,=s.parent.model(learner,path,full)
    assert q.phash()==read(s.parent.DESIGN)['policy']
    identity=dict(parent=q.phash(),code=fixed.sha(ENTRY),arm=arm)
    policy=digest(identity)
    assert policy==d['policies'][arm]
    q.phash=lambda:policy
    return (attach(q,learner.torch,d['identity']['calibration']['gain'],arm,sys.argv[1]=='audit'),)

def paired(folder):
    d=read(DESIGN)
    jobs=d['blocks'][folder.name]
    baseline=read(s.OUT/'CHECKED_RESULTS.json')['table']
    for i,j in enumerate(jobs):
        k=j['task']
        reset=read(folder/f'READY_{i+8}.json')['resets'][str(i)]
        z=fixed.ROOT/baseline[k][j['environment']]['new']['trace']
        slot=int(z.parents[1].name.split('_')[-1])
        expected=read(z.parents[2]/f'READY_{8+slot}.json')['resets'][str(slot)]
        assert reset==expected and reset['native_steps']==0

def check(name):
    d=read(DESIGN)
    path=base.BASE/name
    cfg=read(fixed.authorization(name))
    leases.verify_inputs(cfg)
    audit,p=s.checked(path)
    paired(path)
    assert p['native_attempts']==p['completed']==len(audit['rows'])==6
    assert not audit['audit_physics'] and audit['update'] is None and audit['physics']<=cfg['max_physics']
    baseline=read(s.OUT/'CHECKED_RESULTS.json')['table']
    for i,(row,j) in enumerate(zip(audit['rows'],d['blocks'][name],strict=True)):
        spec=read(path/f'ATTEMPT_{i:02d}.json')
        assert spec['spec']==j and spec['id']==cfg['row_ids'][i]
        assert all(row[z]==j[z] for z in ('arm','task','environment','seed'))
        assert row['policy']==d['policies'][j['arm']]==spec['policy']
        ref=baseline[j['task']][j['environment']]['new']
        with np.load(fixed.ROOT/ref['trace']) as old,np.load(path/f'roll_{i}/ep_00/trace.npz') as new:
            assert np.array_equal(old['states'][0],new['states'][0])
            assert old['actions'][0,0]==new['actions'][0,0]
            if j['arm']=='live':assert np.array_equal(old['actions'][0],new['actions'][0])
    return audit

def main():
    mode=sys.argv[1]
    if mode=='prepare':return prepare()
    core.ENTRY,core.DESIGN,core.PROTOCOL,core.NAMES,core.model=ENTRY,DESIGN,PROTOCOL,NAMES,model
    core.configure()
    normal_write=fixed.base.write
    def checked_write(path,data):
        if path.name=='GO.json':paired(path.parent)
        normal_write(path,data)
    with patch.object(leases,'checked_mask',s.recovery.mask_snapshot),patch.object(fixed.base,'write',checked_write):
        if mode=='execute':
            for name in NAMES:
                if not (base.BASE/name).exists():
                    deadline=time.monotonic()+120
                    while len(leases.resource_sample()[0])<7:
                        assert time.monotonic()<deadline
                        time.sleep(1)
                    base.execute(name)
                a=check(name)
                print(name,a['physics'],[r['outcome'] for r in a['rows']],flush=True)
            return
        name=sys.argv[2]
        assert name in NAMES
        if mode=='supervise':sys.exit(leases.supervise(name))
        base.source_model=lambda n,j:(core.PARENT,j['arm'])
        if mode=='worker':
            j=read(DESIGN)['blocks'][name][int(sys.argv[3])-8]
            with patch.object(base,'DYNAMIC',[name] if j['environment']=='dynamic' else []):
                base.worker(name,int(sys.argv[3]),int(sys.argv[4]),float(sys.argv[5]))
        elif mode=='audit':
            paired(base.BASE/name)
            assert core.fit()==read(DESIGN)['identity']['calibration']
            with patch.object(base,'review_episode',core.trial.evaluation_review):
                base.audit(name,int(sys.argv[3]))
        else:raise ValueError(mode)
if __name__=='__main__':main()

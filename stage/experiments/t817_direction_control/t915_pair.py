"""Matched five-human replay. Never rerun DS-RNN's recorded author episodes."""
import fcntl,sys,os,math,time,traceback,shutil,hashlib,subprocess
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
import numpy as np
import t905_panel as t
import t914_author as ds
import t899_mit as sc
import t904_reverse_native_zero as zero
from t905_panel import base,core,leases,fixed,read,write,side
HERE=Path(__file__).resolve()
AUTH=base.DOC/'T915_PAIRED_AUTHORIZATION.json'
PROTO=base.DOC/'T915_DSRNN_PAIRED_PROTOCOL.md'
OUT=fixed.RUNS/'t915_pair'
ORDER=['prepare','motion','zero','verify','measure','audit','close']
NAMES=[f'real_circle_obs_{i}' for i in range(5)]
CAP=204167
start=time.monotonic()
last=wait=0.
cpu=14
def guard(*a,**kw):
    global wait,last
    assert time.monotonic()-start<2700 and not (OUT/'STOP').exists()
    if time.monotonic()-last<.05:return
    assert os.sched_getaffinity(0)=={cpu}
    while cpu not in leases.resource_sample()[0]:
        assert wait<2100 and time.monotonic()-start<2700 and not (OUT/'STOP').exists()
        time.sleep(.5);wait+=.5
    last=time.monotonic()
    assert shutil.disk_usage(fixed.ROOT).free>40*2**30

def register():
    assert not AUTH.exists() and not OUT.exists()
    files=[PROTO,HERE,sc.ENTRY,sc.OBS,ds.HERE,ds.src.HERE,ds.AUTH,side.ENTRY,side.DESIGN,core.PARENT,
           Path(base.ref.__file__),Path(base.__file__),Path(t.eq.__file__),Path(core.rr.__file__),Path(leases.__file__)]
    for folder in (ds.OUT,ds.BUILD,ds.src.ROOT,fixed.RUNS/'t913_dynamic'):
        t.check_receipt(folder/'LOCAL_READBACK.json')
        files.append(folder/'LOCAL_READBACK.json')
    assert ds.before('numeric_review')['state']=='AUDIT_PASS' and not read(fixed.RUNS/'t913_dynamic/audit/RESULT.json')['eligible']
    pins=dict(read(sc.DESIGN)['inputs'])
    for f in files:pins[base.pin(f)]=fixed.sha(f)
    d=dict(inputs=pins,cap=CAP,max_steps=8*CAP,cases=list(range(4)),methods=['T895','DS-RNN'],cal=read(side.DESIGN)['identity']['calibration'],optimizer=0)
    leases.verify_inputs(d)
    guard()
    write(AUTH,d);OUT.mkdir()

def motion(work):
    ds.guard=guard
    env,_,_=ds.setup()
    assert not env.robot.visible and env.random_goal_changing and env.end_goal_changing
    cards={}
    for i in range(4):
        guard()
        env.reset(phase='test',test_case=i)
        with np.load(ds.OUT/'collect'/str(i)/'trace.npz') as f:a=f['states']
        assert np.array_equal(ds.state(env),a[0])
        p=a[0,0]
        hist=[a[0,1:]]
        for j in range(491):
            guard()
            actions=env.get_human_actions()
            for h,u in zip(env.humans,actions,strict=True):h.step(u)
            env.global_time+=.1
            if env.global_time%5==0:env.update_human_goals_randomly()
            for h in env.humans:
                if np.linalg.norm((h.gx-h.px,h.gy-h.py))<h.radius:env.update_human_goal(h)
            hist.append(ds.state(env)[1:])
        h=np.array(hist)
        assert h.shape==(492,5,9) and np.isfinite(h).all() and (h[:,:,4]==h[0,:,4]).all()
        np.testing.assert_allclose(np.diff(h[:,:,:2],axis=0),h[1:,:,2:4]*.1,atol=1e-10,rtol=0)
        count=min(len(a),len(h))
        gap=np.linalg.norm(h[:count,:,:2]-a[:count,1:,:2],axis=2)
        name=work/f'{i}.npy'
        with name.open('xb') as f:np.save(f,h,allow_pickle=False)
        card=dict(pose=[float(p[0]),float(p[1]),float(math.remainder(p[8],math.tau))],goal=p[5:7].tolist(),limit=CAP,
                  motion=dict(origin_xy=h[0,0,:2].tolist(),radius_m=float(h[0,0,4]),moving_geom=NAMES[0]),
                  digest=fixed.sha(name),common_frames=count,max_diff=float(gap.max()))
        cards[str(i)]=card
    return dict(cards=cards)

def end(role):
    p=OUT/role
    a=read(p/'START.json')
    assert a['auth']==fixed.sha(AUTH) and fixed.base.service.startticks(a['pid'])!=a['ticks']
    assert read(p/'END.json')['state']=='PASS'
    return read(p/'RESULT.json')
def tracks(i):
    path=OUT/'motion'/f'{i}.npy'
    assert fixed.sha(path)==end('motion')['cards'][str(i)]['digest']
    a=np.load(path,allow_pickle=False)
    ticks=np.arange(CAP+1,dtype='i8')*3
    j,frac=np.divmod(ticks,1250)
    p=a[j,:,:2]+(a[j+1,:,:2]-a[j,:,:2])*frac[:,None,None]/1250
    return a,p

def layout(model,h):
    from t761_geometry import refit_world
    changed=[]
    for j,n in enumerate(sorted(read(sc.OBS)['obstacles'])):
        g=model.geom(n).id
        if n in NAMES:
            k=NAMES.index(n)
            model.geom_pos[g]=[*h[0,k,:2],.25]
            model.geom_size[g,:2]=[h[0,k,4],.25]
            changed.append(g)
        else:
            model.geom_pos[g]=[30+10*j,40.,.25]
            adr=int(model.body_bvhadr[0])
            for node in range(adr,adr+int(model.body_bvhnum[0])):
                if model.bvh_nodeid[node]==g and (model.bvh_child[node]==-1).all():model.bvh_aabb[node,:3]=model.geom_pos[g]
    assert len(changed)==5
    refit_world(model,changed)

def probe(s,h,p,mj):
    env=s.env;model=env.model;data=mj.MjData(model)
    data.qpos[:]=env.data.qpos
    from t761_geometry import refit_world
    geoms=[model.geom(n).id for n in NAMES]
    start=model.geom_pos[geoms].copy()
    for k,name in enumerate(NAMES):
        # Isolate each ray/contact probe on temporary data, then restore all five.
        for j,g in enumerate(geoms):model.geom_pos[g,:2]=[38+j*3,40]
        model.geom_pos[geoms[k],:2]=[0.,0.]
        refit_world(model,geoms)
        data.qpos[:2]=[-4.,0.]
        mj.mj_forward(model,data)
        idx=np.array([-1],dtype='i4')
        ray=mj.mj_ray(model,data,np.array([h[0,k,4]+.025,0.,.25]),np.array([-1.,0.,0.]),np.ones(6,dtype='u1'),1,-1,idx)
        assert idx[0]==geoms[k] and abs(ray-.025)<1e-10
        data.qpos[:2]=[0.,0.]
        mj.mj_forward(model,data)
        assert name in base.ref.contacts(env,mj,data)
    model.geom_pos[geoms]=start
    refit_world(model,geoms)
    mj.mj_forward(model,env.data)
    assert not s.steps and not env.data.time and np.array_equal(env.data.geom_xpos[geoms,:2],p[0])

class Actor:
    def __init__(self,L,arm,model,c,cal):
        self.L=L;self.arm=arm;self.c=c;self.cal=cal
        self.ctrl=ds.Controller(model,L.torch) if arm=='DS-RNN' else None
        if not self.ctrl:
            self.q=t.eq.restored_model(L,'initial')
            base.set_stream(self.q,None);self.hidden=None
        self.idx=-1;self.v=0.;self.sat=[0,0];self.spin=0
    def command(self,k,x,pose,centers):
        if not self.ctrl:
            with self.L.torch.no_grad():
                u,_,self.hidden,_=self.q.step(self.L.torch.from_numpy(x[None]),self.hidden)
            return u[0].numpy().copy()
        frame=k*6//25
        if self.idx!=frame:
            assert frame==self.idx+1
            vel=(pose[:2]-self.xy)/((k-self.k)*.024) if k else np.zeros(2)
            obs=dict(robot_node=[*pose[:2],side.RADIUS,*self.c['goal'],1.,pose[2]%math.tau],
                     temporal_edges=vel,spatial_edges=centers-pose[:2])
            dv,turn=np.clip(self.ctrl.act(obs),-.1,.1)
            self.v=float(np.clip(self.v+float(dv),-1.,1.))
            speed=self.v*.12
            interval=(math.ceil((frame+1)*25/6)-k)*.2
            raw=np.array([(speed-self.cal['intercept'])/self.cal['slope'],float(turn)/(speed*interval*self.cal['gain']) if speed else 0.])
            assert np.isfinite(raw).all()
            self.sat=[n+int(abs(v)>1) for n,v in zip(self.sat,raw)]
            self.spin+=int(speed==0 and turn!=0)
            self.xy=pose[:2].copy();self.k=k;self.idx=frame
            self.u=np.clip(raw,-1.,1.).astype('f4')
        return self.u.copy()

def expose(s,geoms,mj):
    e=s.env
    x,y,yaw=e._pose()[:3]
    origin=np.array([x+.48*math.cos(yaw),y+.48*math.sin(yaw),.36])
    groups=np.ones(6,dtype='u1');idx=np.array([-1],dtype='i4')
    ids=np.full(48,-1,dtype='i1');ranges=np.ones(48,dtype='f4')
    for j,az in enumerate(np.linspace(-.75*np.pi,.75*np.pi,48,dtype='f4')):
        ang=yaw+float(az)
        dist=mj.mj_ray(e.model,e.data,origin,np.array([math.cos(ang),math.sin(ang),0.]),groups,1,e.base_body_id,idx)
        if 0<=dist<6:
            ranges[j]=dist/6
            if idx[0] in geoms:ids[j]=geoms.index(idx[0])
    base.equal(s.packet()[:48],ranges)
    return ids

def fixture(model,gs,p):
    adr=int(model.body_bvhadr[0]);leaves=[];parents={}
    for n in range(adr,adr+int(model.body_bvhnum[0])):
        for child in model.bvh_child[n]:
            if child>=0:parents[adr+int(child)]=n
    for g in gs:
        n,=[j for j in parents if model.bvh_nodeid[j]==g and (model.bvh_child[j]==-1).all()]
        leaves.append(n)
    levels={}
    for leaf in leaves:
        j=leaf;depth=0
        while j in parents:
            j=parents[j];depth+=1;levels[j]=max(depth,levels.get(j,0))
    groups=[]
    for d in sorted(set(levels.values())):
        targets=np.array([n for n in levels if levels[n]==d])
        groups.append((targets,model.bvh_child[targets]+adr))
    box=model.bvh_aabb
    def place(k):
        model.geom_pos[gs,:2]=p[k]
        box[leaves,:2]=p[k]
        for target,children in groups:
            v=box[children]
            lo=np.minimum(v[:,0,:3]-v[:,0,3:],v[:,1,:3]-v[:,1,3:])
            hi=np.maximum(v[:,0,:3]+v[:,0,3:],v[:,1,:3]+v[:,1,3:])
            box[target,:3]=(lo+hi)*.5
            box[target,3:]=np.nextafter((hi-lo)*.5,np.inf)
    return place

def episode(folder,s,arm,L,model,cal,c,h,p,preview,mj):
    env=s.env;gs=[env.model.geom(n).id for n in NAMES]
    place=fixture(env.model,gs,p)
    if preview:
        from t761_geometry import refit_world
        probe(s,h,p,mj)
        for k in (600,19000,CAP,0):
            place(k);b=env.model.bvh_aabb.copy();refit_world(env.model,gs)
            np.testing.assert_allclose(b,env.model.bvh_aabb,rtol=1e-12,atol=1e-10)
        mj.mj_forward(env.model,env.data)
        assert not env._collision() and zero.body_bounds(env)['inside']
    actor=Actor(L,arm,model,c,cal)
    packets=[];poses=[];actions=[];hits=[]
    pose=np.asarray(env._pose()[:3])
    flags=[False]*4
    with ExitStack() as stack:
        if not preview:
            ledger=stack.enter_context((folder/'steps.u8').open('xb',buffering=0))
            phys=stack.enter_context((folder/'physics.f64').open('xb'))
        while not any(flags):
            guard()
            packet=s.packet().copy()
            ids=expose(s,gs,mj)
            k=len(packets)
            u=actor.command(k,packet,pose,p[s.steps])
            if preview:return dict(action=u.tolist(),seen=len(set(ids.tolist())-{-1}),packet=hashlib.sha256(packet.tobytes()).hexdigest())
            assert np.isfinite(u).all() and np.max(np.abs(u))<=1
            poses.append(pose);packets.append(packet);hits.append(ids);actions.append(u)
            n=0
            while n<100 and not any(flags):
                guard()
                assert s.steps<CAP
                place(s.steps+1)
                s.obs,_,s.term,s.trunc,s.info=s.native.step_checked(env,u)
                ledger.write(b'1');s.steps+=1;n+=1
                pose=np.asarray(env._pose()[:3])
                xy=env.data.geom_xpos[gs,:2]
                assert np.array_equal(xy,p[s.steps]) and s.steps==env.step_count
                flags=[bool(s.info['collision']),bool(s.info['reach_goal']),bool(s.trunc),bool(np.abs(pose[:2]).max()>7.5)]
                phys.write(np.asarray([*pose,*flags,*xy.ravel()],dtype='<f8').tobytes())
            s.previous=u;s.pn=n
    contacts=sorted(base.ref.contacts(env,mj))
    assert not flags[0] or contacts
    with (folder/'trace.npz').open('xb') as f:
        np.savez_compressed(f,states=packets,actions=actions,poses=poses,ids=hits,flags=flags,last=pose,initial=s.initial,goal=s.goal)
    return dict(arm=arm,steps=s.steps,seconds=s.steps*.002,decisions=len(packets),updates=actor.idx+1 if actor.ctrl else len(packets),
                outcome=verdict(flags),contacts=contacts,seen=len(set(np.asarray(hits).ravel().tolist())-{-1}),
                saturation=actor.sat,spin=actor.spin,hashes={n:fixed.sha(folder/n) for n in ('trace.npz','steps.u8','physics.f64','ATTEMPT.json')})

def verdict(flags):
    return next(v for v,k in [('collision',0),('boundary',3),('arrival',1),('timeout',2)] if flags[k])

def start_native(stack,folder,preview):
    write(folder/'INPUT_CONTRACT.json',dict(tasks={}))
    sys.path.insert(0,str(base.ref.GEOMETRY.parent))
    sys.argv[:]=[str(HERE),'worker',folder.name,str(cpu)]
    (folder/f'LEASE_{cpu}.u8').write_bytes(bytes([cpu]))
    core.rr.folder=lambda n:folder
    C,L,N,_=core.rr.live_bind(stack,cpu)
    C.OUT=C.DOC=folder
    ds.guard=guard
    _,network,T=ds.setup()
    assert T is L.torch
    guard()
    fixed.base.frozen_native_setup.install(None)
    import mujoco as mj
    if preview:
        for k in ['mj_step','mj_step1','mj_step2']:stack.enter_context(patch.object(mj,k,base.core.forbid))
    N.start(cpu-8,time.time()+2670);stack.callback(N.close)
    return L,N,network,mj

def native(folder,preview,d,slot=None):
    des=end('motion')
    result={}
    with ExitStack() as stack:
        L,N,model,mj=start_native(stack,folder,preview)
        for j in (range(8) if preview else [slot]):
            guard()
            i=j//2;arm=d['methods'][j%2];c=des['cards'][str(i)]
            h,p=tracks(i)
            path=folder/str(j);path.mkdir()
            with patch.object(sc,'layout',lambda m,card:layout(m,h)):
                s,v=sc.opened(des,str(i),N.worker,guard,path)
            try:
                if not preview:
                    assert v==end('verify')[str(j)]['reset']
                    write(path/'ATTEMPT.json',dict(case=i,arm=arm,reset=v,cap=CAP))
                info=episode(path,s,arm,L,model,d['cal'],c,h,p,preview,mj)
                if preview:
                    result[str(j)]=dict(reset=v,**info)
                    if j%2:assert v==result[str(j-1)]['reset']
                else:
                    write(path/'DONE.json',info)
                    result[str(j)]=info
            finally:s.close()
    return result

def worker(j):
    global cpu
    cpu=8+j
    guard()
    d=read(AUTH)
    assert end('verify')==end('zero')
    work=OUT/'measure'/f'slot{j}'
    work.mkdir()
    parent=read(OUT/'measure/START.json')
    assert os.getppid()==parent['pid'] and fixed.base.service.startticks(parent['pid'])==parent['ticks']
    write(work/'START.json',dict(pid=os.getpid(),ticks=fixed.base.service.startticks(os.getpid()),cpu=cpu,auth=fixed.sha(AUTH)))
    try:
        result=native(work,False,d,j)
        write(work/'RESULT.json',result)
        write(work/'END.json',dict(state='PASS',wait=wait,elapsed=time.monotonic()-start))
    except BaseException:
        write(work/'FAILED.json',dict(error=traceback.format_exc(),steps=sum(p.stat().st_size for p in work.rglob('steps.u8'))))
        raise

def supervise(work):
    assert end('verify')==end('zero')
    guard()
    procs=[];status=[]
    with ExitStack() as stack:
        for j in range(8):
            f=stack.enter_context((work/f'role{j}.log').open('xb'))
            proc=subprocess.Popen(['taskset','-c',str(8+j),sys.executable,'-B',str(HERE),'worker',str(j)],stdout=f,stderr=f)
            procs.append(proc)
        try:
            while any(p.poll() is None for p in procs):
                if time.monotonic()-start>2690 or any(p.poll() not in (None,0) for p in procs):
                    (OUT/'STOP').touch(exist_ok=True)
                time.sleep(.5)
        finally:
            for p in procs:status.append(p.wait())
    assert not any(status),status
    guard()
    rows={}
    for j in range(8):
        q=end(f'measure/slot{j}')[str(j)]
        assert read(work/f'slot{j}'/str(j)/'DONE.json')==q
        rows[str(j)]=q
    return rows

def audit(work,d):
    records=end('measure');proof=end('verify')
    des=end('motion')
    ds.guard=guard
    with ExitStack() as stack:
        sys.path.insert(0,str(base.ref.GEOMETRY.parent))
        (work/'LEASE_14.u8').write_bytes(bytes([cpu]))
        core.rr.folder=lambda n:work
        sys.argv[:]=[str(HERE),'worker',work.name,str(cpu)]
        C,L,N,_=core.rr.live_bind(stack,cpu)
        sys.argv[1]='audit'
        _,model,_=ds.setup()
        total=0
        for j in range(8):
            guard()
            i=j//2;arm=d['methods'][j%2];v=records[str(j)];c=des['cards'][str(i)]
            ep=OUT/'measure'/f'slot{j}'/str(j)
            for f,h in v['hashes'].items():assert fixed.sha(ep/f)==h
            reset=proof[str(j)]['reset']
            assert read(ep/'ATTEMPT.json')==dict(case=i,arm=arm,reset=reset,cap=CAP)
            a=np.fromfile(ep/'physics.f64','<f8').reshape(-1,17)
            n=len(a);total+=n
            assert v['arm']==arm and n==v['steps'] and 0<n<=CAP and (ep/'steps.u8').read_bytes()==b'1'*n
            assert np.isfinite(a).all() and not a[:-1,3:7].any() and a[-1,3:7].any()
            assert verdict(a[-1,3:7])==v['outcome'] and bool(v['contacts'])==bool(a[-1,3])
            assert bool(a[-1,5])==(n==CAP) and np.array_equal(np.abs(a[:,:2]).max(axis=1)>7.5,a[:,6])
            assert bool(a[-1,4])==(np.linalg.norm(a[-1,:2]-c['goal'])<=.2)
            assert set(v['contacts'])<=set(NAMES)
            h,p=tracks(i)
            if j%2==0:other=a[:,7:].copy()
            else:
                count=min(len(other),n)
                assert np.array_equal(a[:count,7:],other[:count])
            for k in range(0,n,10000):
                guard()
                ts=np.arange(k+1,min(k+10000,n)+1)*.002*.12/.1
                for m in range(10):
                    vals=np.interp(ts,np.arange(len(h)),h[:,m//2,m%2])
                    np.testing.assert_allclose(vals,a[k:k+10000,7+m],rtol=0,atol=1e-11)
            with np.load(ep/'trace.npz') as f:z=dict(f)
            assert np.array_equal(z['last'],a[-1,:3]) and np.array_equal(z['poses'][1:],a[99:-1:100,:3])
            assert np.allclose(z['poses'][0],c['pose']) and np.array_equal(z['goal'],c['goal'])
            assert len(z['states'])==len(z['actions'])==v['decisions']==math.ceil(n/100)
            assert np.array_equal(z['states'][1:,117:119],z['actions'][:-1])
            assert np.array_equal(z['actions'][0],proof[str(j)]['action'])
            for k,w in [('initial120_sha256',z['states'][0]),('integration_sha256',z['initial'])]:
                assert hashlib.sha256(w.tobytes()).hexdigest()==reset[k]
            q=Actor(L,arm,model,c,d['cal'])
            for k,(x,u,pos) in enumerate(zip(z['states'],z['actions'],z['poses'],strict=True)):
                guard()
                centers=a[k*100-1,7:].reshape(5,2) if k else h[0,:,:2]
                assert np.array_equal(q.command(k,x,pos,centers),u)
            assert q.sat==v['saturation'] and q.spin==v['spin']
    return dict(state='AUDIT_PASS',rows=records,measured=8,missing=0,steps=total,optimizer=0,remote=False)

def run(role):
    if role=='prepare':return register()
    d=read(AUTH);leases.verify_inputs(d)
    for folder in (ds.OUT,ds.BUILD,ds.src.ROOT):t.check_receipt(folder/'LOCAL_READBACK.json')
    if role!='motion':end(ORDER[ORDER.index(role)-1])
    guard()
    if role=='close':
        result=end('audit')
        t.receipt([HERE,AUTH,PROTO,*sorted(p for p in OUT.rglob('*') if p.is_file())],OUT/'LOCAL_READBACK.json')
        print('closed',result['steps']);return
    work=OUT/role;work.mkdir()
    write(work/'START.json',dict(pid=os.getpid(),ticks=fixed.base.service.startticks(os.getpid()),auth=fixed.sha(AUTH)))
    try:
        if role=='motion':result=motion(work)
        elif role in ('zero','verify'):
            result=native(work,True,d)
            if role=='verify':assert result==end('zero')
        elif role=='measure':result=supervise(work)
        elif role=='audit':result=audit(work,d)
        guard()
        assert sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())<511*2**20
        write(work/'RESULT.json',result)
        write(work/'END.json',dict(state='PASS',wait=wait,seconds=time.monotonic()-start))
        print(role,'PASS',flush=True)
    except BaseException:
        write(work/'FAILED.json',dict(error=traceback.format_exc(),steps=sum(p.stat().st_size for p in work.rglob('steps.u8'))))
        raise

if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='worker':worker(int(sys.argv[2]))
    else:
        guard()
        with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(sys.argv[1])

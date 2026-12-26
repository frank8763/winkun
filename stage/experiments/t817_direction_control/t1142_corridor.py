"""T1142. Conservative corridor test, sealed TRAIN trajectories only."""
from t1142_io import x,O,R,H,W,REG,BASE,check,run
from t1093_gpu import smi,UUID
from collections import Counter,defaultdict
from unittest.mock import patch
import numpy as np
import fcntl,os,math,gzip,json,hashlib

ARMS=('LB','LH','RB','RH')
def bound(q,p):
    q,p=[t.as_tensor(a,dtype=t.float64,device='cuda') for a in (q,p)]
    assert (q[:,:,2]>=0).all() and (q[:,:,2]<=.5).all()
    quat=q[:,:,3:7]
    w,i,j,k=(quat/t.linalg.vector_norm(quat,dim=2,keepdim=True)).unbind(2)
    X=t.stack([1-2*(j*j+k*k),2*(i*j-w*k),2*(i*k+w*j)],2)
    Y=t.stack([2*(i*j+w*k),1-2*(i*i+k*k),2*(j*k-w*i)],2)
    yaw=t.atan2(Y[:,:,0],X[:,:,0])
    th=yaw.abs().amax(1);assert (th<math.pi/2).all()
    c,s=yaw.cos().unsqueeze(2),yaw.sin().unsqueeze(2)
    span=.43*(c*X+s*Y).abs()+.27*(c*Y-s*X).abs()
    h=t.tensor([.43,.27,.10],dtype=t.float64,device='cuda')
    scale=(h/span).amin((1,2)).clamp(max=1.)
    dx,dy=(p[:,0]-p[:,1]).abs().unbind(1)
    L=t.minimum(t.hypot(dx,dy),dx+dy*th.sin())
    u=(.5*L-.43*scale).clamp(min=0.)
    need=.27*scale+(.27**2-u*u).clamp(min=0.).sqrt()
    mx,my=(p[:,:,None,:]-q[:,None,:,:2]).abs().amax(2).unbind(2)
    lat=(my+th.sin()[:,None]*mx).amax(1)
    raw=need-lat
    gap=t.where((.27-u>1e-8)&(raw>1e-8),raw,0.)
    arr=t.stack([th,scale,L,u,need,lat,raw,gap],1)
    assert t.isfinite(arr).all()
    return arr.cpu().numpy(),yaw.cpu().numpy()

def synthetic():
    q=np.zeros((6,4,7));q[:,:,2]=.25;q[:,:,3]=1.
    p=np.zeros((6,2,2));p[:,:,0]=np.array([1.38,1.40,1.48,1.38,1.38,1.38])[:,None]*np.array([.5,-.5])
    p[3,:,1]=.5;p[4,:,1]=.27+math.sqrt(.27**2-.26**2)
    q[5,:,3]=math.cos(.1);q[5,:,6]=math.sin(.1)
    a,y=bound(q,p)
    assert abs(a[0,-1]-p[4,0,1])<1e-12 and not a[1:5,-1].any()
    assert abs(a[5,-1]-a[0,-1]+.69*math.sin(.2))<1e-12 and abs(y[5,0]-.2)<1e-12
    return 6

def decode(path,m,actor):
    p=x.ROOT/path;meta=x.read(p.with_name('DONE.json'))
    assert meta['actor_sha']==actor and m<=meta['steps']<=1800
    with gzip.open(p,'rb') as f:
        raw=[next(f) for _ in range(600)]
        seq=[json.loads(raw[-1])]+[json.loads(next(f)) for _ in range(m-600)]
    assert all(r['step']==k for k,r in enumerate(seq,600))
    err=max(abs(r['time']-.002*k) for k,r in enumerate(seq,600))
    assert err<=1e-10 and min(seq[0]['gap'])>=.05
    return seq,hashlib.sha256(b''.join(raw)).digest(),err

def capture(world,c,v,yaw):
    from t1096_geometry_audit import refit_world
    from t947_range import measure
    m,d=world.m,world.d;d.qpos[:]=v['qpos']
    m.geom_pos[world.g,:2]=np.array(c['origin'])+(.002*v['step'])*np.array(c['velocity'])
    refit_world(m,world.g);world.mj.mj_forward(m,d)
    assert d.time==0 and np.max(abs(d.geom_xpos[23]-d.qpos[:3]))<1e-12
    contacts={(int(i),int(j)) for z in d.contact for i,j in [(z.geom1,z.geom2),(z.geom2,z.geom1)]}
    err=0.;ids=[];surface=[]
    for j,post in enumerate(world.g[:2]):
        vals={i:float(measure(world.mj,m,d,i,post,contacts,True)['gap']) for i in world.parts}
        low=min(vals.values());ids.append(sorted(i for i,val in vals.items() if val-low<=1e-10));surface.append(low)
        gap=0. if m.geom(post).name in v['contact'] else low
        err=max(err,abs(low-v['surface'][j]),abs(gap-v['gap'][j]))
    assert err<=2e-8
    return dict(xy=v['qpos'][:2],yaw=float(yaw),steer=d.qpos[[7,9]].tolist(),ctrl=v['ctrl'],
                contact=v['contact'],gap=v['gap'],ids=ids,surface=surface),err

def difference(b,h):
    out={k:(np.asarray(h[k])-b[k]).tolist() for k in ['xy','steer','ctrl','gap']}
    out['yaw']=h['yaw']-b['yaw']
    out['trade']=out['gap'][0]<-1e-10 and out['gap'][1]>1e-10
    return out

def summarize(records):
    groups=defaultdict(Counter)
    def kind(ids):
        if len(ids)>1:return 'tie'
        return {23:'base',25:'front_wheel',27:'front_wheel',29:'rear_wheel',31:'rear_wheel'}.get(ids[0],'other')
    for n,r in records.items():
        w=r['width'];sub=w+('_rear' if r['N']=='rear' else '_other')
        a=Counter(cards=1,arms=4,pairs=2)
        j=r['first'];f=r['F']
        if f:a['F']=1
        if j:
            a['witness']=1;a['ticks']=r['count']
            for key,v in [('by700',700),('by900',900),('by_first',r['earliest']),('by_F',f)]:
                if v and j<=v:a[key]+=1
        for d in 'LR':
            b=r['delta']['700'][d]['trade']
            a['trade700']+=int(b)
            if f:
                z=r['delta']['F'][d]['trade']
                a['pairs_F']+=1;a['tradeF']+=int(z);a['both']+=int(z and b);a['trade700_with_F']+=int(b)
        for arm,k in r['own'].items():
            if k:
                q=r['snap'][arm][str(k)]
                for i,role in enumerate('FR'):
                    if q['gap'][i]<.05:a['first_'+role+'_'+kind(q['ids'][i])]+=1
            else:a['no_first']+=1
            if f:
                for i,role in enumerate('FR'):a['atF_'+role+'_'+kind(r['snap'][arm][str(f)]['ids'][i])]+=1
        for key in ['all',n[-1],n.split('-')[1],w,sub,'V'+str(r['speed']),sub+'_'+n[-1],sub+'_V'+str(r['speed'])]:
            groups[key].update(a)
    out={k:dict(+v) for k,v in groups.items()}
    assert [out[k]['cards'] for k in ['narrow_rear','wide_rear','narrow_other','wide_other']]==[15,13,17,19]
    v=groups['all']
    return dict(groups=out,gates=dict(narrow_all=groups['narrow_rear']['witness']==15,
        wide_none=groups['wide_rear']['witness']==0,both_every_F=v['both']==v['pairs_F']>0,all700=v['trade700']==128))

def primary(g,stack):
    global t
    assert set(O.iterdir())=={REG}
    for path in [R.parent/'.stage_gpu.lock',R/'.stage_gpu.lock']:
        f=stack.enter_context(path.open('rb'));fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not smi('compute-apps=pid') and int(smi('gpu=temperature.gpu'))<80 and int(smi('gpu=memory.free'))>=3072
    os.environ['CUDA_VISIBLE_DEVICES']=UUID
    import torch as t,mujoco as mj
    t.set_num_threads(1);t.use_deterministic_algorithms(True);stack.enter_context(t.inference_mode())
    assert t.cuda.is_available()
    for attr in ['mj_step','mj_step1','mj_step2']:stack.enter_context(patch.object(mj,attr,side_effect=AssertionError('integration forbidden')))
    from t1129_independent import Assembled
    world=Assembled(mj);m=world.m
    contract=x.read(R/'t1128_factory/ASSEMBLY_CONTRACT.json')
    assert world.fields(contract)==contract and m.geom_size[23].tolist()==[.43,.27,.1]
    assert not m.geom_pos[23].any() and m.geom_type[23]==6 and m.geom_quat[23,0]==1
    assert all(m.geom_quat[i,0]==1 for i in world.g) and m.jnt_qposadr[m.actuator_trnid[:2,0]].tolist()==[7,9]
    x.write(O/'START.json',dict(reg=x.sha(REG),gpu=UUID,**x.identity(),**BASE))
    tests=synthetic();reg=x.read(REG);cards=x.read(H/'REGISTRATION.json')['cards'];ref=x.read(W/'CASES.json')
    data={};arrays={};lines=steps=poses=0;err=clk=0.
    for n,c in sorted(cards.items()):
        check(g);assert not set(smi('compute-apps=pid').split())-{str(os.getpid())} and int(smi('gpu=temperature.gpu'))<80
        world.reset(c);assert c['radius'][:2]==[.22,.22]
        r=ref[n];m=r['four']['end'];F=r['four']['F']['first'];assert 700<=m<=1800
        seq={};own={}
        for d in 'LR':
            check(g)
            (a,s,e),(b,z,f)=[decode(k,m,reg['actor']) for k in reg['pairs'][n+':'+d]]
            assert s==z and a[1]['entered'][0]<b[1]['entered'][0] and a[1]['entered'][1]==b[1]['entered'][1]
            clk=max(clk,e,f);seq[d+'B']=a;seq[d+'H']=b
        for arm in ARMS:
            own[arm]=min((k for k in r['arms'][arm]['first'] if k and k<=m),default=None)
        earliest=min(filter(None,own.values()),default=None)
        q=np.stack([[v['qpos'][:7] for v in seq[arm]] for arm in ARMS],axis=1)
        p=np.array(c['origin'][:2])+(.002*np.arange(600,m+1))[:,None,None]*np.array(c['velocity'][:2])
        arr,yaw=bound(q,p);arrays[n]=arr;col=arr[:,-1];idx=np.flatnonzero(col>0)
        first=int(idx[0])+600 if len(idx) else None;peak=float(col.max())
        at=int(np.flatnonzero(col>=peak-1e-10)[0])+600 if peak>0 else None
        snap={};delta={}
        for i,arm in enumerate(ARMS):
            check(g);snap[arm]={}
            for k in sorted(set(filter(None,[600,700,earliest,F,at,own[arm]]))):
                snap[arm][str(k)],e=capture(world,c,seq[arm][k-600],yaw[k-600,i]);err=max(err,e);poses+=1
        for key,k in [('700',700),('F',F)]:
            if k:delta[key]={d:difference(snap[d+'B'][str(k)],snap[d+'H'][str(k)]) for d in 'LR'}
        steps+=m-599;lines+=4*m
        data[n]=dict(m=m,width=c['group'],speed=c['speed'],N=r['N'],F=F,earliest=earliest,own=own,
            first=first,peak=at,max_d=peak,count=len(idx),snap=snap,delta=delta)
    assert len(data)==64 and steps==48471<=76864 and lines==347228<=460800 and poses<=1536
    summary=summarize(data);check(g)
    with (O/'BOUNDS.npz').open('xb') as f:np.savez_compressed(f,**arrays)
    x.write(O/'CASES.json',data)
    assert sum(p.stat().st_size for p in O.iterdir())<23*2**20
    x.write(O/'RESULT.json',dict(status='COMPLETE',reg=x.sha(REG),cases=x.sha(O/'CASES.json'),bounds=x.sha(O/'BOUNDS.npz'),
        columns=['theta','s','L','u','T','Y','T-Y (inactive if r-u<=1e-8)','certified_m'],first_step=600,
        lines=lines,card_steps=steps,static=poses,distances=poses*52,summary=summary,tests=tests,clock_error=clk,
        static_error=err,gpu_uuid=UUID,peak_device_bytes=t.cuda.max_memory_allocated(),gpu_cards=64,resources=g.stats(),**x.identity(),**BASE))
    print('primary',steps,poses,summary['gates'],summary['groups']['narrow_rear'])
if __name__=='__main__':run(primary)

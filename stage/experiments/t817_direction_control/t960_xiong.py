"""Transfer test of the published cisDRL SAC deployment actor on the T953 panel."""
import sys, math, fcntl, hashlib, subprocess
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import numpy as np
import t925_panel as panel
import t935_team as smt
from t925_panel import pilot,base,guard,end,fixed,leases,read,write,l,t,policy

HERE=Path(__file__).resolve()
CHAIN=HERE.with_name('t960_chain.sh')
DOC=base.DOC
BASE=fixed.RUNS/'t953_panel'
PRIOR=fixed.RUNS/'t959_paired'
PANEL=DOC/'T953_PANEL_AUTHORIZATION.json'
CAL=DOC/'T915_PAIRED_AUTHORIZATION.json'
OUT=panel.OUT=pilot.OUT=fixed.RUNS/'t960_xiong'
AUTH=panel.AUTH=pilot.AUTH=DOC/'T960_XIONG_AUTHORIZATION.json'
PROTO=DOC/'T960_XIONG_PROTOCOL.md'
SOURCE=fixed.RUNS/'t960_source'
WEIGHT=SOURCE/'SAC_actor.pth'
PIN='c537c2a8225653190ac9f0ac07c934fd0c930436'
BLOB='121756e674b19cbea426ab9188a03d554c3b798f'
SHA='9ddda22c2d76ae780d2b84c9e76312f3f9d223e4300b979747fee83f43da905c'
PHASES=['zero','verify','measure','audit','close']

def check_prior():
    for root in (PRIOR,BASE):
        guard()
        t.check_receipt(root/'LOCAL_READBACK.json')
        assert read(root/'audit/RESULT.json')['state']=='AUDIT_PASS'
        for f in root.rglob('START.json'):
            j=read(f)
            assert fixed.base.service.startticks(j['pid'])!=j['ticks']

def source():
    check_prior()
    assert not SOURCE.exists() and not OUT.exists() and not AUTH.exists()
    paths=['src/drl_navigation_ros2/'+f for f in ['models/SAC/SAC_actor.pth','SAC/SAC_actor.py','SAC/SAC_utils.py','deploy_utils.py','deploy.py']]
    paths+=['src/robot_gazebo/urdf/lidar.gazebo.xacro','LICENSE']
    data={};manifest=[]
    for path in paths:
        guard()
        url=f'https://raw.githubusercontent.com/gitagitty/cisDRL-RobotNav/{PIN}/{path}'
        b=subprocess.check_output(['curl','-fsSL','--max-time','30','--retry','1','--max-filesize','5000000',url])
        sha=hashlib.sha256(b).hexdigest()
        blob=hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
        if path.endswith('.pth'):assert len(b)==4405980 and blob==BLOB and sha==SHA
        name=Path(path).name+('.txt' if path.endswith('.py') else '')
        assert name not in data
        data[name]=b
        manifest.append(dict(url=url,file=name,sha256=sha,bytes=len(b),git_blob=blob))
    assert b'utils.mlp' in data['SAC_actor.py.txt'] and b'nn.ReLU' in data['SAC_utils.py.txt']
    assert b'SAC_actor.pth' in data['deploy.py.txt'] and b'min_values + max_values' in data['deploy_utils.py.txt']
    SOURCE.mkdir()
    for name,b in data.items():
        with (SOURCE/name).open('xb') as f:f.write(b)
    write(SOURCE/'SOURCE.json',dict(commit=PIN,files=manifest))
    t.receipt(sorted(SOURCE.iterdir()),SOURCE/'LOCAL_READBACK.json')
    print('SOURCE_PASS',SHA,flush=True)

ANGLES=np.linspace(0.,6.28318,360)
ANGLES=np.where(ANGLES>math.pi,ANGLES-2*math.pi,ANGLES)
VISIBLE=np.abs(ANGLES)<=3*math.pi/4
NEAREST=np.abs(ANGLES[:,None]-policy.ANG[None,:]).argmin(axis=1)

def encode(x,previous):
    scan=np.where(VISIBLE,np.minimum(4.,x[:48].astype(float)[NEAREST]*6),4.).reshape(20,18)
    local=x[51:53].astype(float)*10.
    dist=math.hypot(*local)
    assert dist>.19 and np.isfinite(scan).all()
    return np.asarray([*scan.min(axis=1),*scan.max(axis=1),dist,*(local/dist),*previous],dtype='f4')

def load(torch):
    assert fixed.sha(WEIGHT)==SHA
    obj=torch.load(WEIGHT,map_location='cpu',weights_only=True)
    assert set(obj)=={f'trunk.{i}.{s}' for i in (0,2,4) for s in ('weight','bias')}
    assert all(torch.isfinite(v).all() and v.dtype==torch.float32 for v in obj.values())
    return obj

def net(torch,obj):
    nn=torch.nn
    layer=nn.Sequential(nn.Linear(45,1024),nn.ReLU(),nn.Linear(1024,1024),nn.ReLU(),nn.Linear(1024,4))
    layer.load_state_dict({k[6:]:v for k,v in obj.items()},strict=True)
    return layer.eval()

def projected(u,cal):
    v,steer=map(float,u)
    kappa=math.tan(.645*steer)/.21
    raw=np.array([(.12*v-cal['intercept'])/cal['slope'],kappa/cal['gain'] if v else 0.])
    assert np.isfinite(raw).all()
    return raw.clip(-1.,1.).astype('f4'),(v,kappa*v),raw

class Adapter:
    def __init__(self,L,cal):
        self.T=L.torch
        self.network=net(self.T,load(self.T))
        self.cal=cal
    def reset_noise(self):
        self.previous=(0.,0.)
        self.tape=[];self.risk=[]
    def step(self,x,h):
        assert h is None and not self.sample
        inp=encode(x[0].numpy(),self.previous)
        u=self.network(self.T.from_numpy(inp[None]))[0,:2].tanh().numpy()
        action,self.previous,raw=projected(u,self.cal)
        self.tape.append(dict(locations=u.copy(),raw_actions=raw.copy()))
        self.risk.append(0.)
        return self.T.from_numpy(action[None]),None,None,None

def make(L,theta):return Adapter(L,theta)
panel.joint=sys.modules[__name__]

def reference(torch,obj,obs):
    x=torch.from_numpy(obs[None])
    for i in (0,2,4):
        x=torch.nn.functional.linear(x,obj[f'trunk.{i}.weight'],obj[f'trunk.{i}.bias'])
        if i!=4:x=torch.relu(x)
    return torch.tanh(x.chunk(2,dim=-1)[0])[0].numpy()

def preflight():
    import torch
    torch.set_num_threads(1)
    o=load(torch);network=net(torch,o)
    with torch.no_grad():
        for a in [np.zeros(45,'f4'),np.linspace(-1,4,45,dtype='f4'),np.ones(45,'f4')]:
            np.testing.assert_array_equal(reference(torch,o,a),network(torch.from_numpy(a[None]))[0,:2].tanh().numpy())
    print('STRICT_LOAD',sum(v.numel() for v in o.values()),'BLIND_BEAMS',int((~VISIBLE).sum()),flush=True)

def prepare():
    assert not OUT.exists() and not AUTH.exists()
    check_prior()
    t.check_receipt(SOURCE/'LOCAL_READBACK.json')
    preflight()
    d=read(PANEL);leases.verify_inputs(d)
    assert len(d['slots'])==16 and all(len(s)==3 for s in d['slots'])
    assert sum(j['limit'] for slot in d['slots'] for j in slot)==d['maximum']==2921200
    assert len({(j['task'],j['environment']) for slot in d['slots'] for j in slot})==48
    # The lease monitor also uses CPU 14. Reorder only by preregistered caps.
    slots=d['slots']
    assert smt.CPUS[6]==14
    for donor in (0,1):
        heavy=max(range(3),key=lambda i:slots[6][i]['limit'])
        short=min(range(3),key=lambda i:slots[donor][i]['limit'])
        slots[6][heavy],slots[donor][short]=slots[donor][short],slots[6][heavy]
    assert sum(j['limit'] for j in slots[6])==3*34697
    assert sorted(map(str,sum(slots,[])))==sorted(map(str,sum(read(PANEL)['slots'],[])))
    files=[HERE,PROTO,CHAIN,PANEL,CAL,Path(panel.__file__),Path(smt.__file__),Path(smt.team.__file__),
        DOC/'COMPARISON_CONSTRAINED_SOURCES_20261215.md',BASE/'audit/RESULT.json',BASE/'verify/RESULT.json',
        BASE/'LOCAL_READBACK.json',PRIOR/'LOCAL_READBACK.json',*sorted(SOURCE.iterdir())]
    for f in files:assert d['inputs'].setdefault(base.pin(f),fixed.sha(f))==fixed.sha(f)
    cal=read(CAL)['cal']
    d={k:d[k] for k in ['inputs','slots','motion','maximum']}
    d.update(theta={k:cal[k] for k in ('slope','intercept','gain')},actor='cisDRL_SAC_Stage_port',roles=PHASES,
        max_bytes=512*2**20,cpus=smt.topology(),actor_updates=0,commit=PIN,weight_sha256=SHA,
        source_time_scale=.12,blind_samples=int((~VISIBLE).sum()),promotion=False)
    leases.verify_inputs(d);guard()
    assert leases.resource_sample()[0]==set(range(8,16))
    write(AUTH,d);OUT.mkdir()
    print('REGISTERED',len(d['inputs']),fixed.sha(AUTH),flush=True)

def audit(work,d):
    proof=end('verify');assert proof==end('zero')
    anchor=read(BASE/'verify/RESULT.json')
    assert set(anchor)==set(proof) and len(proof)==48
    for label,info in proof.items():
        assert info['reset']==anchor[label]['reset'] and info['leaf_delta']==anchor[label]['leaf_delta']
    raw=end('measure'); old=read(BASE/'audit/RESULT.json')['rows']
    stats={};rows={};total=0
    # Independent sector lookup, not encode(). Recompute the deterministic mean from the six tensors.
    radians=np.angle(np.exp(1j*np.linspace(0.,6.28318,360)))
    mapping=[min(range(48),key=lambda j:abs(policy.ANG[j]-a)) if abs(a)<=math.radians(135) else 48 for a in radians]
    c=d['theta']
    with ExitStack() as stack:
        L,_=l.bind(stack,work,14);sys.argv[1]='audit'
        T=L.torch;stack.enter_context(T.no_grad())
        obj=load(T)
        for i,slot in enumerate(d['slots']):
            assert end(f'measure/slot{i}')==raw[i]
            assert read(OUT/'measure'/f'slot{i}'/'START.json')['cpu']==smt.CPUS[i]
            for job in slot:
                guard();k=job['task'];env=job['environment'];label=k+'_'+env
                ep=OUT/'measure'/f'slot{i}'/label;rec=raw[i][label]
                assert rec==read(ep/'DONE.json') and read(ep/'ATTEMPT.json')==dict(job=job,theta=c,probe=False)
                for f,h in rec['hashes'].items():assert fixed.sha(ep/f)==h
                with np.load(ep/'trace.npz',allow_pickle=False) as f:z=dict(f)
                a=np.fromfile(ep/'physics.f64','<f8').reshape(-1,9);n=len(a);total+=n
                assert rec['job']==job and n==rec['steps']==z['counts'].sum() and n<=job['limit'] and abs(rec['clock']-.002*n)<1e-8
                assert (ep/'steps.u8').read_bytes()==bytes([1])*n and np.isfinite(a).all()
                assert not a[:-1,3:7].any() and np.array_equal(a[-1,3:7],z['flags'])
                assert np.array_equal(np.abs(a[:,:2]).max(axis=1)>7.5,a[:,6])
                assert np.array_equal(np.linalg.norm(a[:,:2]-z['goal'],axis=1)<=.20,a[:,4])
                assert bool(a[-1,5])==(n==job['limit']) and bool(a[-1,3])==bool(z['contacts'].size)
                assert rec['contacts']==z['contacts'].tolist() and np.array_equal(z['last_pose'],a[-1,:3])
                assert np.array_equal(z['poses'][1:],a[99:-1:100,:3]) and len(z['actions'])==(n+99)//100
                v=proof[label]['reset']
                assert fixed.reset_values(z['states'][0],z['initial'],str(z['scene']),z['goal'])=={k:v[k] for k in ('scene_sha256','integration_sha256','initial120_sha256','goal_xy')}
                assert np.array_equal(z['poses'][0],v['actual_execution_pose']) and np.array_equal(z['actions'][0],proof[label]['first'])
                assert np.array_equal(z['states'][1:,117:119],z['actions'][:-1])
                hits=0
                if env=='dynamic':
                    m=d['motion'][k]
                    np.testing.assert_allclose(a[:,7:],base.window.positions(m,np.arange(1,n+1)),rtol=0,atol=1e-12)
                    j,beam=np.nonzero(z['hits']);pos=z['poses'][j]
                    ang=pos[:,2]+policy.ANG[beam]
                    ray=pos[:,:2]+.48*np.c_[np.cos(pos[:,2]),np.sin(pos[:,2])]+6*z['states'][j,beam,None]*np.c_[np.cos(ang),np.sin(ang)]
                    centers=np.vstack([m['origin_xy'],a[:,7:]])[j*100]
                    np.testing.assert_allclose(np.linalg.norm(ray-centers,axis=1),m['radius_m'],atol=5e-6,rtol=0)
                    hits=int(z['hits'].any(axis=1).sum())
                else:assert not a[:,7:].any()
                verdict=next(v for v,j in [('collision',3),('boundary',6),('arrival',4),('timeout',5)] if a[-1,j])
                assert rec['outcome']==verdict and not rec['active'] and not z['risk'].any()
                assert len(z['actions'])==len(z['states'])==len(z['location'])==len(z['raw'])
                vprev=wprev=0.
                for x,u,unbounded,action in zip(z['states'],z['location'],z['raw'],z['actions'],strict=True):
                    guard()
                    circle=np.append(np.minimum(4.,x[:48].astype(float)*6.),4.)[mapping].reshape(20,18)
                    dx,dy=map(float,x[51:53]);distance=math.hypot(10*dx,10*dy)
                    obs=np.array([*map(min,circle),*map(max,circle),distance,10*dx/distance,10*dy/distance,vprev,wprev],dtype='f4')
                    prediction=reference(T,obj,obs)
                    np.testing.assert_array_equal(prediction,u)
                    vprev,delta=map(float,prediction)
                    curvature=math.tan(.645*delta)/.21
                    wprev=curvature*vprev
                    want=[(.12*vprev-c['intercept'])/c['slope'],curvature/c['gain'] if vprev else 0.]
                    np.testing.assert_array_equal(want,unbounded)
                    np.testing.assert_array_equal(np.clip(want,-1.,1.).astype('f4'),action)
                oldrow=old[label]
                assert oldrow['task']==k and oldrow['environment']==env
                rows[label]=dict(task=k,environment=env,stage=oldrow['new'],stage_steps=oldrow['steps'],
                    port=verdict,steps=n,contacts=rec['contacts'],hits=hits,decisions=len(z['actions']),
                    reverse=int((z['location'][:,0]<0).sum()),clip_drive=int((np.abs(z['raw'][:,0])>1).sum()),
                    clip_steer=int((np.abs(z['raw'][:,1])>1).sum()))
    assert total<=d['maximum'] and len(rows)==48
    for env in ['static','dynamic']:
        part=[r for r in rows.values() if r['environment']==env]
        assert len(part)==24 and sum(r['stage']=='arrival' for r in part)==23
        stats[env]=dict(n=24,**{k:sum(v['port']==k for v in part) for k in ['collision','arrival','boundary','timeout']},
            **{k:sum(v[k] for v in part) for k in ['decisions','clip_drive','clip_steer','reverse','steps']},
            exposed=sum(v['hits']>0 for v in part),both=sum(v['stage']==v['port']=='arrival' for v in part),
            only_stage=sum(v['stage']=='arrival'!=v['port'] for v in part),only_port=sum(v['stage']!='arrival'==v['port'] for v in part))
    return dict(state='AUDIT_PASS',physics=total,stats=stats,rows=rows,missing=0,cold_steps=0,actor_updates=0,promotion=False)

def run(role):
    guard()
    if role=='source':return source()
    if role=='prepare':return prepare()
    d=read(AUTH);leases.verify_inputs(d);guard()
    if role!='zero':end(PHASES[PHASES.index(role)-1])
    if role=='close':
        assert end('audit')['state']=='AUDIT_PASS'
        files=[HERE,CHAIN,AUTH,PROTO,SOURCE/'LOCAL_READBACK.json',*sorted(f for f in OUT.rglob('*') if f.is_file())]
        assert sum(f.stat().st_size for f in files)<d['max_bytes']-2**20
        t.receipt(files,OUT/'LOCAL_READBACK.json')
        print('READBACK',len(files));return
    work=OUT/role
    def execute():
        if role in ('zero','verify'):
            proof=panel.native(work,d,role)
            for k,v in read(BASE/'verify/RESULT.json').items():
                assert proof[k]['reset']==v['reset'] and proof[k]['leaf_delta']==v['leaf_delta']
            return proof
        if role=='audit':return audit(work,d)
        assert role=='measure'
        return smt.supervise(work,d,role,HERE)
    result=l.record(work,execute)
    print(role,'PASS',result['stats'] if role=='audit' else len(result),flush=True)

if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='worker':
        smt.worker(sys.argv[2],int(sys.argv[3]),panel.native)
    else:
        with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(sys.argv[1])

"""Admission, fixed mechanical plant, authoritative control rounding and input firewall."""
from t1178_control import *
import mujoco as mj, math,numpy as np
from t1128_guard import load_baseline,require_assembly
import t1091_r1_exporter as x
import t1091_r1_cold as audit
import t965_policy as net

def weights():
    state=load(R/'t979_policy/fit/RESULT.json')['models']['ordinary_remaining']['state']
    assert net.digest(state)=='851888b5d0ea558f09f7575a4ce032de5c8906a3a9170e8e45e8725a0826dbd9'
    return state

def vehicle():
    model=load_baseline()
    ref=load(R/'t1128_factory/ASSEMBLY_CONTRACT.json')
    assert len(ref)==54 and require_assembly(model,ref)
    assert model.nq==20 and list(np.flatnonzero(model.geom_bodyid==0))==list(range(22))
    for j in range(1,22):
        model.geom_contype[j]=model.geom_conaffinity[j]=0
        model.geom_pos[j]=[50+10*j,40,.25]
    limits=dict(wheel=5.,steer=math.radians(25.),ctrl=model.actuator_ctrlrange[:4].tolist())
    return model,limits

def fresh(model):
    d=mj.MjData(model)
    mj.mj_resetData(model,d)
    d.qpos[:]=0;d.qpos[2:4]=[.24,1.]
    d.qvel[:]=0;d.ctrl[:]=0
    mj.mj_forward(model,d)
    return d

def apply(d,u,lim,independent):
    a=np.array(u,dtype='f4').tolist()
    assert len(a)==2 and max(map(abs,a))<=1.
    v=x.transform(x.physical(a,lim),lim)[1]
    if independent:audit.same(v,audit.action(a,lim)[2])
    d.ctrl[:4]=v

def packets(f,k):
    if k==6:next(f)
    hist=[]
    for i in range(k-5,k+1):
        record=json.loads(next(f))
        assert record['k']==i
        hist.append(record['frame']['packet'])
    act=record['command']['a']
    obs=record['observation_hash'];cmdkey=record['action_hash']
    assert audit.hash_obj(hist)==obs and audit.hash_obj(act)==cmdkey
    a=np.array(hist)
    assert a.shape==(6,120) and np.isfinite(a).all() and decision(a)==k
    return a,np.array(act),[obs,cmdkey]

def decision(a):
    k=round((1-a[-1,112])*9)
    assert k in (5,6) and np.max(abs(a[:,112]-(1-np.arange(k-5,k+1)/9)))<=3e-7
    return k

def batch(prefix,predict):
    role=os.environ['STAGE_ROLE'];k=int(role[-1])
    assert role==prefix+str(k)
    out=start(role)
    if k==6:assert load(out/'CHECK5.json')['status']=='LOCKED'
    if prefix=='COLD':assert not (out/f'MAIN{k}_START.json').exists()
    state=weights();model,lim=vehicle()
    paths=sorted((C/'physical').glob('slot*/T1097*-B*/decisions.jsonl'),key=lambda p:p.parent.name)
    assert len(paths)==len({p.parent.name for p in paths})==572
    data=np.empty((572,901-100*k,13));summary={}
    for idx,p in enumerate(paths):
        if idx%16==0:
            assert not (out/'STOP').exists()
            health()
        name=p.parent.name
        assert x.partition(name.split('-V')[0])=='TRAIN'
        with p.open('rb') as fp:seq,a,sig=packets(fp,k)
        q,info=predict(seq,a,state,model,lim)
        assert np.shape(q)==data.shape[1:] and len(info['actions'])==9-k
        assert info['calls']==9 and info['steps']==900
        data[idx]=q
        summary[name]=dict(input=sig,previous=seq[-1,117:119].tolist(),goal=(10*seq[-1,51:53]).tolist(),**info)
    assert np.isfinite(data).all()
    target=out/(role+'.npy')
    with target.open('xb') as f:np.save(f,data,allow_pickle=False)
    assert np.array_equal(np.load(target,allow_pickle=False),data)
    finish(out,role,'PREDICTED',read_other=False,arrays={rel(target):sha(target)},physics=572*900,
           policy_queries=572*9,init_forward=572,frames=3432,findings=summary,shape=list(data.shape))

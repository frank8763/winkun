"""Independent node histories and frozen-command continuation. No score files."""
from t1215_predict import *
import t1184_cold as scalar
import t1184_main as matrix
from t1184_wheel import wheel_contract
STATE=mj.mjtState.mjSTATE_FULLPHYSICS
def bootstrap(seq,k,lim,ind):
    m,d=tls.model,tls.d
    assert os.sched_getaffinity(0)=={tls.core}
    stride=mj.mj_stateSize(m,STATE)
    bank=np.empty((9,stride+m.nv));count=0
    assert stride==m.nq+m.nv+1 and m.na==0
    def initial(x,y):
        mj.mj_resetData(m,d)
        d.qpos[:]=0;d.qpos[:4]=[x,y,.24,1.]
        d.qvel[:]=0;d.ctrl[:]=0
        mj.mj_forward(m,d)
    if ind:
        for i,(x,y) in enumerate(itertools.product((-3.5,-2.5,-1.5),(-1.,0.,1.))):
            initial(x,y)
            for j in range(6):
                if j+k>5:
                    apply(d,seq[j,117:119],lim,True)
                    mj.mj_step(m,d,nstep=100);count+=100
                q=d.qpos.copy();v=d.qvel.copy()
                scalar.update(d,seq[j]);scalar.wheel(d,q,v)
            assert not d.warning.number.any()
            bank[i]=np.r_[d.time,d.qpos,d.qvel,d.qacc_warmstart]
    else:
        for i in range(9):
            initial(i//3-3.5,i%3-1.)
            for step,row in enumerate(seq,start=k-5):
                if step:
                    apply(d,row[[117,118]],lim,False)
                    mj.mj_step(m,d,nstep=100);count+=100
                q0,v0=d.qpos.copy(),d.qvel.copy()
                matrix.update(d,row);matrix.wheel(d,q0,v0)
            assert not d.warning.number.any()
            mj.mj_getState(m,d,bank[i,:stride],STATE)
            bank[i,stride:]=d.qacc_warmstart
    assert np.isfinite(bank).all() and count==9*k*100 and max(abs(bank[:,0]-k*.2))<1e-10
    return bank,tls.core,count
def continue_nodes(bank,actions,lim,ind):
    m,d=tls.model,tls.d
    mj.mj_resetData(m,d)
    assert os.sched_getaffinity(0)=={tls.core}
    L=100*len(actions);stride=mj.mj_stateSize(m,STATE)
    ctrl=[]
    for a in actions:
        apply(d,a,lim,ind);ctrl.append(d.ctrl.copy())
    u=np.repeat(np.array(ctrl),100,axis=0)
    seq=np.empty((9,L+1,13));seq[:,0]=bank[:,1:14]
    if ind:
        for i,row in enumerate(bank):
            y,_=rollout.rollout(m,d,row[:stride].copy(),u,initial_warmstart=row[stride:].copy())
            assert not d.warning.number.any() and abs(y[0,-1,0]-1.8)<1e-10
            seq[i,1:]=y[0,:,1:14]
    else:
        y,_=rollout.rollout(m,d,bank[:,:stride].copy(),u[None],initial_warmstart=bank[:,stride:].copy())
        assert not d.warning.number.any() and max(abs(y[:,-1,0]-1.8))<1e-10
        seq[:,1:]=y[:,:,1:14]
    assert np.isfinite(seq).all() and seq[:,:,3].min()>.9
    return seq,tls.core,9*L
def local(raw,ind):
    v=raw.copy()
    if ind:
        for q in v:
            ang=cold.ang(q[0])
            u=np.exp(-1j*ang/2)
            z=q[:,0]+1j*q[:,1];z=(z-z[0])*u*u
            w=(q[:,3]+1j*q[:,6])*u;b=(q[:,4]+1j*q[:,5])*u
            q[:,0],q[:,1],q[:,3],q[:,6],q[:,4],q[:,5]=z.real,z.imag,w.real,w.imag,b.real,b.imag
    else:
        theta=-hot.yaw(raw[:,0])[:,None]
        v[:,:,:2]=hot.rotate(raw[:,:,:2]-raw[:,0:1,:2],theta)
        for i,j in [(3,6),(4,5)]:
            v[:,:,[i,j]]=hot.rotate(raw[:,:,[i,j]],theta*.5)
    assert np.max(abs(hot.yaw(v[:,0])))<1e-12 and np.max(abs(v[:,0,:2]))==0
    return v
def window(src,n,k,ind):
    with (ROOT/src['files'][n]).open('rb') as f:
        return extract(f,k,ind)
def history(role,out):
    k=int(role[-1]);ind=role.startswith('COLD')
    assert not (out/'CHECK_START.json').exists() and not (out/'INDEPENDENT_START.json').exists()
    if k==6:assert load(out/'CHECK5.json')['status']=='K5_LOCKED'
    if ind:assert not (out/f'MAINH{k}_START.json').exists()
    else:assert (out/f'COLD{k}.json').is_file()
    src=load(out/'REGISTRATION.json')['source']
    model,lim=vehicle();wheel_contract(model)
    seqs={};index={};folds={}
    for n in sorted(src['files']):
        v,a,s=window(src,n,k,ind);index[n]=s
        assert seqs.setdefault(s[0],v)==v and folds.setdefault(s[0],src['fold'][n])==src['fold'][n]
    assert (k==6 and len(seqs)<=572) or (k==5 and len(seqs)==72)
    keys=sorted(seqs);rows=[];cores=set();steps=0
    with ThreadPoolExecutor(7,initializer=init,initargs=(iter(WORK),model)) as pool:
        for i in range(0,len(keys),14):
            health();assert not (out/'STOP').exists()
            todo=[pool.submit(bootstrap,np.array(seqs[h]),k,lim,ind) for h in keys[i:i+14]]
            for f in todo:
                z,c,count=f.result();rows.append(z);cores.add(c);steps+=count
            if not i%140:print(role,len(rows),steps,flush=True)
    assert steps==len(keys)*9*100*k
    bank=np.stack(rows);p=out/(role+'.npy')
    with p.open('xb') as f:np.save(f,bank,allow_pickle=False)
    assert np.array_equal(np.load(p,allow_pickle=False),bank)
    finish(out,role,'HISTORY_LOCKED',arrays={rel(p):sha(p)},index=index,keys=keys,cores=sorted(cores),
           internal_steps=steps,labels_read=False,read_other=False)
def forecast(role,out):
    k=int(role[-1]);ind=role.startswith('COLD');pre=role[:-1]+'H'+str(k)
    assert not (out/'INDEPENDENT_START.json').exists() and not (out/'CHECK_START.json').exists()
    if k==6:assert load(out/'CHECK5.json')['status']=='K5_LOCKED'
    if ind:assert not (out/f'MAINH{k}_START.json').exists()
    else:assert (out/f'COLD{k}.json').is_file()
    hist=load(out/(pre+'.json'));verify(hist['arrays'])
    banks=dict(zip(hist['keys'],np.load(out/(pre+'.npy'),allow_pickle=False),strict=True))
    src=load(out/'REGISTRATION.json')['source']
    model,lim=vehicle();assembly=load(R/'t1128_factory/ASSEMBLY_CONTRACT.json')
    dev=None if ind else hot.Device()
    old=load(OLD/(role+'.json'))['findings'];names=sorted(src['files'])
    assert sorted(old)==names and len(names)==572
    h=hashlib.sha256();used=0;arms={};cores=set()
    with ThreadPoolExecutor(7,initializer=init,initargs=(iter(WORK),model)) as pool:
        for i in range(0,len(names),14):
            health();assert not (out/'STOP').exists()
            batch=[];jobs=[];ns=names[i:i+14]
            for n in ns:
                v,a,s=window(src,n,k,ind)
                r={f:old[n][f] for f in ('input','actions','previous','goal','people')}
                assert r['input']==s==hist['index'][n] and r['actions'][0]==np.asarray(a,'f4').tolist()
                assert r['previous']==v[-1][117:119] and r['goal']==[10*x for x in v[-1][51:53]]
                assert len(r['actions'])==9-k and len(r['people'])==2
                batch.append(r);jobs.append(pool.submit(continue_nodes,banks[s[0]],r['actions'],lim,ind))
            tracks=[]
            for f in jobs:
                z,c,count=f.result();used+=count;cores.add(c);h.update(z.tobytes());tracks.append(local(z,ind))
            q=np.stack(tracks);d=project(q,batch,assembly,dev)
            assert np.isfinite(d).all()
            for n,x,g,r in zip(ns,q,d,batch,strict=True):arms[n]=describe(x,g,r,ind)
            if i%140==0:print(role,len(arms),used,flush=True)
    assert used==572*9*(900-100*k)
    extra=contrasts(arms,src['blocks'],ind) if k==5 else {}
    finish(out,role,'HISTORY_FORECAST',internal_steps=used,labels_read=False,read_other=False,
           engine_sha=h.hexdigest(),pred=dict(arms=arms,**extra),cores=sorted(cores))

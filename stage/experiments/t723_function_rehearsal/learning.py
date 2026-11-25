"""One ordinary full-head function replay, equal trajectories and fixed weights."""
from pathlib import Path
import sys,copy,io,gzip
sys.path.insert(0,str(Path(__file__).resolve().parent));import t723_base as B
A,torch,np,digest=B.A,B.torch,B.np,B.digest

def make(p):
    q=A.frozen(p,p['initial_model']['path']);q.requires_grad_(False);q.replay_head.requires_grad_(True)
    assert sum(x.numel() for x in q.parameters() if x.requires_grad)==20198
    return q,torch.optim.Adam(q.replay_head.parameters(),lr=.0003,foreach=False,fused=False)

def state(obj):return copy.deepcopy(dict(actor=obj[0].state_dict(),optimizer=obj[1].state_dict()))
def load(obj,s):obj[0].load_state_dict(copy.deepcopy(s['actor']));obj[1].load_state_dict(copy.deepcopy(s['optimizer']))

def fit(obj,data,guard,emit,steps=16):
    q,opt=obj;fixed=B.fixed(q);curve=[]
    for k in range(steps):
        guard();opt.zero_grad(set_to_none=True);losses=[0.,0.]
        for off in range(0,len(data['x']),1024):
            guard();xx=data['x'][off:off+1024];yy=data['y'][off:off+1024];ww=data['weight'][off:off+1024];ss=data['side'][off:off+1024]
            err=(q.replay_head(xx)-yy).square().sum(1)*ww;loss=err.sum();loss.backward()
            for side in [0,1]:losses[side]+=float(err[ss==side].sum().detach())
        norm=float(torch.nn.utils.clip_grad_norm_(q.replay_head.parameters(),.5,error_if_nonfinite=True));emit('BEFORE',k);opt.step();emit('AFTER',k);assert B.fixed(q)==fixed and all(torch.isfinite(x).all() for x in q.parameters());curve.append(dict(step=k,old_weighted_loss=losses[0],MC_weighted_loss=losses[1],gradient_norm=norm))
    return dict(curve=curve,Actor_Adam=len(curve),old_weight=.8,MC_weight=.2,head_parameters=20198,frozen_body=fixed,no_RL=True)

def export(q,path):
    joint=dict(actor=copy.deepcopy(q.state_dict()));b=io.BytesIO();torch.save(dict(joint_state=joint,architecture=B.B.ARCH,policy_hash=q.phash(),joint_hash=digest(joint),new_RL=False,function_replay=True,optimizer_separate=True,runtime_teacher=False),b);blob=gzip.compress(b.getvalue(),mtime=0);assert len(blob)<3*2**20
    with Path(path).open('xb') as f:f.write(blob)
    return dict(path=str(path),sha256=B.B.sha(path),bytes=len(blob),policy_hash=q.phash(),joint_hash=digest(joint))

def verify_data(p,data,guard):
    import acquisition_native as RN
    oldref=p['raw_old_feature_data'];assert B.B.sha(oldref['path'])==oldref['sha256'];old=torch.load(io.BytesIO(gzip.decompress(Path(oldref['path']).read_bytes())),map_location='cpu',weights_only=False);xx=old['x'][old['groups']<403];assert torch.equal(xx,data['x'][:len(xx)])
    q0=A.frozen(p,p['learner_initial']['path']);qm=A.frozen(p,p['MC_model']['path']);lengths=torch.tensor([r['length'] for r in old['records'][:403]],dtype=torch.float64);weights=.8/(2*403*lengths[old['groups'][old['groups']<403]])
    assert torch.equal(weights,data['weight'][:len(xx)]) and not data['side'][:len(xx)].any()
    with torch.no_grad():
        for off in range(0,len(xx),1024):guard();assert torch.equal(q0.replay_head(xx[off:off+1024]),data['y'][off:off+1024])
    cursor=len(xx)
    for row in p['replay_manifest']:
        guard();assert B.B.sha(row['path'])==row['sha256'];arr=RN.Base.C.E.N.S.arrays(row['path']);f=B.features(qm,arr)['f'][row['first']:].detach();n=len(f);assert n==row['decisions'] and torch.equal(f,data['x'][cursor:cursor+n]);assert data['side'][cursor:cursor+n].all();assert torch.equal(data['weight'][cursor:cursor+n],torch.full((n,),.2/(2*288*n),dtype=torch.float64))
        with torch.no_grad():
            for off in range(0,n,1024):assert torch.equal(qm.replay_head(f[off:off+1024]),data['y'][cursor+off:cursor+min(off+1024,n)])
        cursor+=n
    assert cursor==len(data['x'])

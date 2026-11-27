"""Standalone equal-tensor sharing with one exact common recurrent forward.

This copies no new behavior and performs no learning. Unique normal/recovery
readouts and their proposal tapes remain separate; immutable common tensors
are tied by identity. A complete pack contains every deployment tensor.
"""
from pathlib import Path
import copy,gzip,io,json,sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'stage/experiments/t754_protected_option_validation'))
import t754_actor as Parent
Base,Old=Parent.Base,Parent.Base.Previous.Old
torch,np,digest=Parent.torch,Parent.np,Parent.digest
ARCH='T760_exact_shared_T754_backbone_two_frozen_readouts'
CONFIG=['input_mean','input_scale','actor_seed','adapter_seed','steer_seed','raw_sigma']
EDGE=(1.+float(np.nextafter(np.float32(1),np.float32(0))))/2

def same(a,b):
    return a.dtype==b.dtype and a.shape==b.shape and a.detach().cpu().numpy().tobytes()==b.detach().cpu().numpy().tobytes()

def common_state(normal,recovery):
    left,right=normal.state_dict(),recovery.state_dict();common=sorted(set(left)&set(right));assert len(common)==21
    assert all(same(left[k],right[k]) for k in common)
    return dict(common={k:left[k].detach().cpu().clone() for k in common},
        normal={k:v.detach().cpu().clone() for k,v in left.items() if k not in common},
        recovery={k:v.detach().cpu().clone() for k,v in right.items() if k not in common})

def pack(p,normal,recovery,centers,radii):
    states=common_state(normal,recovery)
    value=dict(architecture=ARCH,states=states,configuration={k:copy.deepcopy(p[k]) for k in CONFIG},
        normal_policy_hash=normal.phash(),recovery_policy_hash=recovery.phash(),
        centers=torch.tensor(centers.copy()),radii=torch.tensor(radii.copy()),
        integration='latched',common_keys=sorted(states['common']),new_learning=0)
    value['content_hash']=content_hash(value)
    return value

def content_hash(value):
    return digest({k:v for k,v in value.items() if k!='content_hash'})

def blob(value):
    b=io.BytesIO();torch.save(value,b);return gzip.compress(b.getvalue(),mtime=0)

def unpack(data):
    value=torch.load(io.BytesIO(gzip.decompress(data)),map_location='cpu',weights_only=False)
    assert value['architecture']==ARCH and value['content_hash']==content_hash(value)
    assert value['integration']=='latched' and value['new_learning']==0
    return value

def tensor_bytes(value):
    return sum(v.numel()*v.element_size() for group in value['states'].values() for v in group.values())+value['centers'].numel()*value['centers'].element_size()+value['radii'].numel()*value['radii'].element_size()

def parent_module(q,name):
    parts=name.split('.');m=q
    for key in parts[:-1]:m=getattr(m,key)
    return m,parts[-1]

class Actor(Parent.Actor):
    def __init__(self,value):
        assert value['architecture']==ARCH and value['content_hash']==content_hash(value)
        self.p=copy.deepcopy(value['configuration']);assert self.p['raw_sigma']==[.05,.05]
        self.manifest=dict(architecture=ARCH,integration='latched')
        state=value['states'];normal={**state['common'],**state['normal']};recovery={**state['common'],**state['recovery']}
        assert sorted(set(normal)&set(recovery))==value['common_keys'] and len(value['common_keys'])==21
        self.normal=Base.Actor(self.p,len(normal['compat_radii']),len(normal['projected_centers']))
        self.recovery=Old.Actor(self.p,len(recovery['compat_radii']),recovery['replay_head.0.weight'].shape[0])
        self.normal.load_state_dict(normal);self.recovery.load_state_dict(recovery)
        for key in value['common_keys']:
            n,nkey=parent_module(self.normal,key);r,rkey=parent_module(self.recovery,key);assert nkey==rkey
            if nkey in n._parameters:assert rkey in r._parameters;r._parameters[rkey]=n._parameters[nkey]
            else:assert nkey in n._buffers and rkey in r._buffers;r._buffers[rkey]=n._buffers[nkey]
        self.normal.eval().requires_grad_(False);self.recovery.eval().requires_grad_(False)
        assert self.normal.phash()==value['normal_policy_hash'] and self.recovery.phash()==value['recovery_policy_hash']
        self.centers=value['centers'].numpy().copy();self.radii=value['radii'].numpy().copy()
        self.common_keys=value['common_keys'];self.content=value['content_hash'];self.sample=False;self.rng=None
        self.body_calls=self.normal_head_calls=self.recovery_head_calls=0
        self.reset_noise();assert self.actual_unique_tensor_bytes()==tensor_bytes(value)==2945672
        for key in self.common_keys:
            n=self.normal.state_dict()[key];r=self.recovery.state_dict()[key];assert n.data_ptr()==r.data_ptr()

    def actual_unique_tensor_bytes(self):
        unique={}
        for q in [self.normal,self.recovery]:
            for t in q.state_dict().values():
                ptr=t.untyped_storage().data_ptr();size=t.untyped_storage().nbytes()
                assert ptr not in unique or unique[ptr]==size;unique[ptr]=size
        return sum(unique.values())+self.centers.nbytes+self.radii.nbytes

    def phash(self):
        return digest(dict(architecture=ARCH,normal=self.normal.phash(),recovery=self.recovery.phash(),
            centers_hash=Parent.G.typed_hash(self.centers),radii_hash=Parent.G.typed_hash(self.radii),
            integration='latched',content=self.content,one_common_recurrent_forward=True))

    def equivalent_parent_hash(self):return Parent.Actor.phash(self)

    def reset_noise(self):
        Parent.Actor.reset_noise(self)

    def branch(self,q,h,n):
        # Exact deterministic speed_actor.step proposal arithmetic, with the
        # common encoder/GRU result supplied by this actor's one own forward.
        assert not q.sample
        loc=q.location(h,n);z=np.zeros((1,2));raw=loc.detach()+loc.new_tensor(z)*loc.new_tensor(q.p['raw_sigma'])
        atom=torch.where(raw>=EDGE,1,torch.where(raw<=-EDGE,-1,0)).to(torch.int8)
        command=raw.clamp(-1,1).float();assert torch.equal(atom.abs()==1,command.abs()==1)
        lp=torch.zeros(1,dtype=torch.float64)
        q.tape.append(dict(innovations=z[0].copy(),raw_actions=raw[0].cpu().numpy().copy(),atom=atom[0].cpu().numpy().copy(),
            locations=loc[0].detach().cpu().numpy().copy(),logp=lp[0].detach().cpu().numpy().copy(),stochastic=np.asarray(False,np.uint8)))
        q.previous_raw=raw;q.previous_location=loc.detach()
        return command,loc,loc

    def step(self,x,hidden=None):
        assert not self.sample and x.dtype==torch.float32 and x.shape==(1,120)
        before=np.zeros(64,np.float64) if hidden is None else hidden[0,0].detach().numpy().copy()
        prior=np.zeros(64,np.float64) if self.recovery_hidden is None else self.recovery_hidden[0,0].detach().numpy().copy()
        assert before.tobytes()==prior.tobytes()
        n=self.normal.normalized(x);feature=np.concatenate([before,n[0].detach().numpy()]);gate=self.gate.update(x[0].numpy(),feature)
        if hidden is None:hidden=x.new_zeros((1,1,64),dtype=torch.float64)
        h,new=self.normal.core(self.normal.encoder(n)[None],hidden);self.body_calls+=1
        nc,nl,ne=self.branch(self.normal,h[0],n);self.normal_head_calls+=1
        rc,rl,re=self.branch(self.recovery,h[0],n);self.recovery_head_calls+=1
        self.recovery_hidden=new;selected=self.recovery if gate['mode'] else self.normal
        self.tape.append(copy.deepcopy(selected.tape[-1]))
        self.tree_tape.append(dict(gate_mode=np.asarray(gate['mode'],np.uint8),gate_support=np.asarray(gate['support'],np.uint8),
            gate_signal=np.asarray(gate['signal'],np.uint8),gate_entries=np.asarray(gate['entries'],np.uint16),
            gate_tick=np.asarray(gate['tick'],np.int64),gate_last_progress=np.asarray(gate['last_progress'],np.int64),
            gate_reference=np.asarray(gate['reference'],np.float64),normal_hidden_after=new[0,0].detach().numpy().copy(),
            recovery_hidden_before=prior,recovery_hidden_after=new[0,0].detach().numpy().copy(),
            normal_command=nc[0].numpy().copy(),recovery_command=rc[0].numpy().copy(),
            normal_raw=self.normal.tape[-1]['raw_actions'].copy(),recovery_raw=self.recovery.tape[-1]['raw_actions'].copy(),
            normal_location=nl[0].detach().numpy().copy(),recovery_location=rl[0].detach().numpy().copy()))
        self.previous_raw,self.previous_location=selected.previous_raw,selected.previous_location
        return (rc if gate['mode'] else nc),(rl if gate['mode'] else nl),new,(re if gate['mode'] else ne)

def frozen(p,path):
    # Intentionally no fallback to old checkpoints or geometry files.
    value=unpack(Path(path).read_bytes())
    for key in CONFIG:assert p[key]==value['configuration'][key],('Frozen configuration mismatch',key)
    return Actor(value)

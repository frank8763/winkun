"""Fixed protected initiation of the frozen T751 skill, no task-ID inputs.

Two own recurrent states are updated from reset. Equality is checked, never
achieved by transplanting a normal hidden state into the recovery policy.
No sharing/capacity reduction is implemented or claimed.
"""
from pathlib import Path
import copy, importlib.util, json, sys
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'stage/experiments/t703_projected_local'))
import t703_actor as Base
spec=importlib.util.spec_from_file_location('t754_fixed_qualified_geometry',ROOT/'stage/experiments/t753_protected_option_initiation/t753_geometry.py')
G=importlib.util.module_from_spec(spec);spec.loader.exec_module(G)
torch,np,digest=Base.torch,Base.np,Base.digest
_SINGLE_FROZEN=Base.frozen
ARCH='T754_frozen_T743_T751_protected_initiation'


class Actor:
    def __init__(self,p,manifest):
        assert manifest['architecture']==ARCH and manifest['integration'] in ['latched','instantaneous']
        self.p=p;self.manifest=copy.deepcopy(manifest)
        geometry=manifest['geometry'];assert G.sha(geometry['path'])==geometry['sha256']
        with np.load(geometry['path'],allow_pickle=False) as z:
            self.centers=z['centers'].copy();self.radii=z['radii'].copy()
        assert G.typed_hash(self.centers)==geometry['centers_hash']
        assert G.typed_hash(self.radii)==geometry['radii_hash']
        self.normal,self.recovery=[_SINGLE_FROZEN(dict(p,raw_sigma=[.05,.05]),manifest[k]['path']) for k in ['normal','recovery']]
        for k,q in [('normal',self.normal),('recovery',self.recovery)]:
            assert G.sha(manifest[k]['path'])==manifest[k]['sha256'] and q.phash()==manifest[k]['policy_hash']
            q.requires_grad_(False)
        common=set(self.normal.state_dict())&set(self.recovery.state_dict())
        assert len(common)==21
        for k in common:
            a,b=self.normal.state_dict()[k],self.recovery.state_dict()[k]
            assert a.dtype==b.dtype and a.shape==b.shape and a.numpy().tobytes()==b.numpy().tobytes()
        self.sample=False;self.rng=None;self.reset_noise()

    def reset_noise(self):
        for q in [self.normal,self.recovery]:q.sample=False;q.rng=None;q.reset_noise()
        self.recovery_hidden=None
        self.gate=G.Gate(self.centers,self.radii,self.manifest['integration']=='latched')
        self.tape=[];self.tree_tape=[];self.previous_raw=self.previous_location=None

    def phash(self):
        return digest(dict(architecture=ARCH,normal=self.normal.phash(),recovery=self.recovery.phash(),
            centers_hash=G.typed_hash(self.centers),radii_hash=G.typed_hash(self.radii),
            integration=self.manifest['integration'],feature='normal_pre64carry_then_normalized120',
            predicate='distance>.3 AND (distance<=2 OR 2000native_without_.05m_progress)'))

    def step(self,x,hidden=None):
        assert not self.sample and x.dtype==torch.float32 and x.shape==(1,120)
        before=np.zeros(64,np.float64) if hidden is None else hidden[0,0].detach().numpy().copy()
        recovery_before=np.zeros(64,np.float64) if self.recovery_hidden is None else self.recovery_hidden[0,0].detach().numpy().copy()
        assert before.tobytes()==recovery_before.tobytes(),'Own carry equality failed before decision'
        feature=np.concatenate([before,self.normal.normalized(x)[0].detach().numpy()])
        gate=self.gate.update(x[0].numpy(),feature)
        nc,nl,nh,ne=self.normal.step(x,hidden)
        rc,rl,rh,re=self.recovery.step(x,self.recovery_hidden)
        self.recovery_hidden=rh
        assert nh.dtype==rh.dtype and nh.shape==rh.shape and nh.detach().numpy().tobytes()==rh.detach().numpy().tobytes()
        chosen=self.recovery if gate['mode'] else self.normal
        self.tape.append(copy.deepcopy(chosen.tape[-1]))
        self.tree_tape.append(dict(
            gate_mode=np.asarray(gate['mode'],np.uint8),gate_support=np.asarray(gate['support'],np.uint8),
            gate_signal=np.asarray(gate['signal'],np.uint8),gate_entries=np.asarray(gate['entries'],np.uint16),
            gate_tick=np.asarray(gate['tick'],np.int64),gate_last_progress=np.asarray(gate['last_progress'],np.int64),
            gate_reference=np.asarray(gate['reference'],np.float64),
            normal_hidden_after=nh[0,0].detach().numpy().copy(),recovery_hidden_before=recovery_before,
            recovery_hidden_after=rh[0,0].detach().numpy().copy(),
            normal_command=nc[0].numpy().copy(),recovery_command=rc[0].numpy().copy(),
            normal_raw=self.normal.tape[-1]['raw_actions'].copy(),recovery_raw=self.recovery.tape[-1]['raw_actions'].copy(),
            normal_location=nl[0].detach().numpy().copy(),recovery_location=rl[0].detach().numpy().copy()))
        self.previous_raw,self.previous_location=chosen.previous_raw,chosen.previous_location
        return (rc if gate['mode'] else nc),(rl if gate['mode'] else nl),nh,(re if gate['mode'] else ne)


def frozen(p,path):
    if not str(path).endswith('.json'):return _SINGLE_FROZEN(p,path)
    return Actor(p,json.loads(Path(path).read_text()))

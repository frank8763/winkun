"""One fixed local gate and a single executed intervention on a frozen policy."""
import gzip
import io

import t775_common as C
import t773_model as Parent

np,torch,digest = Parent.np,Parent.torch,Parent.digest
read_npz,trace,base_actor = Parent.read_npz,Parent.trace,Parent.base_actor
same_command,input_feature = Parent.same_command,Parent.input_feature
A = Parent.A


def t772(q, delta):
    return Parent.Control(q, delta, None, 't772')


def effect(base, gate, a, arm):
    if gate == 0 or arm == 'base':
        return base, np.zeros(2,np.float64)
    assert arm in ('drive','turn')
    residue = -a*gate*np.array([1, int(arm=='turn')],np.float64)
    return np.clip(base.astype(np.float64)+residue,-1,1).astype(np.float32), residue


class Intervention:
    def __init__(self, q, delta, spec, arm):
        self.parent=t772(q,delta)
        self.q=q
        self.center=torch.tensor(spec['center'],dtype=torch.float64)[None]
        self.radius=torch.tensor([spec['radius']],dtype=torch.float64)
        self.a=spec['amplitude']
        self.arm=arm
        self.applied=False

    def gates(self, projected):
        return A.P.basis(projected,self.center,self.radius)[:,0]

    def command(self, base, feature):
        base,_,_=self.parent.command(base,feature)
        gate=0. if self.applied else self.gates(A.project(feature,self.q.projection)).item()
        out,delta=effect(base,gate,self.a,self.arm)
        self.applied |= not same_command(base,out)
        return out,gate,delta


def qualify(p):
    q=base_actor(p)
    delta=Parent.locked_delta(p)
    archive=read_npz(p['baseline_A']['path'])
    fa, ba=trace(q,archive,archive['base_command'],C.guard)
    assert len(fa)==214 and archive['end_flags'][-1,0]
    parent=t772(q,delta)
    for i in range(2):
        out,_,_=parent.command(ba[i],fa[i:i+1])
        assert same_command(out,archive['actions'][i])
    successes=[read_npz(row['path']) for row in p['protected_successes']]
    assert all(np.array_equal(successes[0][k],successes[1][k]) for k in ('states','actions','base_command'))
    fs, bs=trace(q,successes[0],successes[0]['base_command'],C.guard)
    for i, feature in enumerate(fs):
        actual,_,_=parent.command(bs[i],feature[None])
        assert same_command(actual,successes[0]['actions'][i])
    assert len(fs)==376
    center=A.project(fa[1:2],q.projection)
    with gzip.open(C.CACHE,'rb') as fh:
        cache=torch.load(io.BytesIO(fh.read()),map_location='cpu',weights_only=False)
    assert cache['x'].shape==(83693,184) and cache['commands'].shape==(83693,2)
    protect=torch.cat([cache['x'],fs,fa[:1]])
    executed=np.vstack([cache['commands'].numpy().astype(np.float32),successes[0]['actions'],archive['actions'][:1]])
    assert len(executed)==len(protect)==84070
    z=[]
    nearest=float('inf')
    witness=-1
    for start in range(0,len(protect),256):
        C.guard()
        projected=A.project(protect[start:start+256],q.projection)
        z.append(projected)
        value,j=((projected-center)**2).sum(-1).min(dim=0)
        if value.item() < nearest:
            nearest=value.item()
            witness=start+int(j)
    d=nearest**.5
    radius=.49*d
    assert np.isfinite(d) and 0.<radius<d
    near=float(archive['states'][1,20:28].min())
    a=.15*(1.-near)
    assert 0.<a<=.15
    spec=dict(center=center[0].tolist(),radius=radius,nearest_protected_distance=d,
              nearest_protected_row=witness+1,amplitude=a,front_min=near,
              protected_rows=len(protect),zero_gate_and_float32_exact=True,
              source_history_rows=83693,recent_unique_rows=376,A_first_rows=1)
    tool=Intervention(q,delta,spec,'turn')
    gates=torch.cat([tool.gates(block) for block in z]).numpy()
    assert not gates.any()
    for arm in ('base','drive','turn'):
        assert all(same_command(effect(b,g,a,arm)[0],b) for g,b in zip(gates,executed,strict=True))
    expected={}
    for arm in ('base','drive','turn'):
        policy=Intervention(q,delta,spec,arm)
        first,zero,_=policy.command(ba[0],fa[:1])
        assert zero==0. and same_command(first,archive['actions'][0])
        second,gate,adj=policy.command(ba[1],fa[1:2])
        assert gate==1.
        expected[arm]=second.tolist()
        assert not policy.applied or arm!='base'
    base,drive,turn=(expected[k] for k in ('base','drive','turn'))
    assert drive[0]==turn[0]!=base[0] and drive[1]==base[1] and turn[1]!=drive[1]
    spec['expected_step_two']=expected
    spec['center_sha']=digest(center.numpy())
    return spec

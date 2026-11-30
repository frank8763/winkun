"""Fixed, state-triggered feedback qualification on the archived A-prime failure."""
import gzip
import io

import t779_common as C
import t778_model as Parent
import t775_model as First

np,torch,digest=Parent.np,Parent.torch,Parent.digest
A=Parent.A
base_actor,read_npz,trace=Parent.base_actor,Parent.read_npz,Parent.trace
same_command,input_feature=Parent.same_command,Parent.input_feature


class Continuation:
    def __init__(self,q,delta,spec,arm):
        assert arm in ('base','drive','turn')
        self.q=q
        self.parent=Parent.Control(q,delta,None,'student')
        self.center=torch.tensor(spec['center'],dtype=torch.float64)[None]
        self.radius=torch.tensor([spec['radius']],dtype=torch.float64)
        self.amplitude=spec['amplitude']
        self.arm=arm
        self.active=False

    def gates(self,projected):
        return A.P.basis(projected,self.center,self.radius)[:,0]

    def step_on_reference(self,reference,gate):
        scale=1. if self.active else gate
        actual,adjustment=First.effect(reference,scale,self.amplitude,self.arm)
        self.active |= not same_command(actual,reference)
        return actual,scale,adjustment

    def command(self,base,feature,observation):
        reference,_,_=self.parent.command(base,feature)
        gate=1. if self.active else self.gates(A.project(feature,self.q.projection)).item()
        return self.step_on_reference(reference,gate)


def replay(q,controller,row):
    a=read_npz(row['path'])
    assert digest(a)==row['array_digest']
    features,bases=trace(q,a,a['base_command'],C.guard)
    recomputed=[controller.command(b,f[None]) for b,f in zip(bases,features,strict=True)]
    assert all(same_command(u,a['actions'][i]) for i,(u,_,_) in enumerate(recomputed))
    return a,features,bases,np.array([gate for _,gate,_ in recomputed])


def nearest(centers,old):
    best=torch.full((len(centers),),float('inf'),dtype=torch.float64)
    row=torch.full((len(centers),),-1,dtype=torch.int64)
    for start in range(0,len(old),256):
        C.guard()
        distance=((centers[:,None]-old[None,start:start+256])**2).sum(-1)
        value,idx=distance.min(-1)
        better=value<best
        best[better]=value[better]
        row[better]=idx[better]+start
    return best.sqrt(),row


def qualify(p):
    q,delta=base_actor(p),Parent.locked_delta(p)
    frozen=Parent.Control(q,delta,None,'student')
    a,fa,ba,old_gates=replay(q,frozen,p['a_prime_reference'])
    assert len(fa)==226 and not old_gates.any() and a['end_flags'][-1].tolist()==[1,0,0]
    original,anchored,_,_=replay(q,frozen,p['prior_A_success'])
    duplicate=read_npz(p['prior_B_success']['path'])
    assert all(np.array_equal(original[k],duplicate[k]) for k in ('states','actions','base_command','residual'))
    assert len(anchored)==380
    older1,older2=(read_npz(r['path']) for r in p['protected_successes'])
    assert all(np.array_equal(older1[k],older2[k]) for k in ('states','actions','base_command'))
    recent,rb=trace(q,older1,older1['base_command'],C.guard)
    assert len(recent)==376 and all(
        same_command(frozen.command(b,f[None])[0],v)
        for b,f,v in zip(rb,recent,older1['actions'],strict=True))
    # The prior A first decision is a row of the original T777 guard set.
    assert same_command(original['actions'][0],read_npz(p['fixed_reference']['path'])['actions'][0])
    with gzip.open(C.CACHE,'rb') as f:
        cache=torch.load(io.BytesIO(f.read()),map_location='cpu',weights_only=False)
    old=cache['x']
    assert old.shape==(83693,184)
    protection=torch.cat([old,recent,anchored[:1],anchored,fa[:1]])
    target=np.vstack([cache['commands'].numpy().astype(np.float32),older1['actions'],
                      original['actions'][:1],original['actions'],a['actions'][:1]])
    assert len(protection)==len(target)==84451
    blocks=[]
    for start in range(0,len(protection),256):
        C.guard()
        blocks.append(A.project(protection[start:start+256],q.projection))
    projected=torch.cat(blocks)
    old_centers=torch.from_numpy(delta['centers'])
    old_r=torch.from_numpy(delta['radii'])
    boundary,_=nearest(old_centers,projected[:84070])
    assert torch.equal(.49*boundary,old_r)
    history=A.project(fa,q.projection)
    distances=((history[:13,None]-old_centers[None])**2).sum(-1).sqrt()
    labels,_=Parent.demonstration(p,q,delta,C.guard)
    active=(labels!=0).any(-1)
    assert active.all()
    gaps=((old_centers[:,None]-old_centers[None])**2).sum(-1).sqrt()
    gaps[gaps==0]=float('inf')
    spacing=gaps.amin(-1)
    assert torch.isfinite(spacing).all()
    diagnosis=[]
    for i,d in enumerate(distances):
        j=int(torch.argmin(d))
        local=d<=spacing
        feasible=d<boundary
        diagnosis.append(dict(decision=i+1,nearest_center=j+2,d=float(d[j]),r=float(old_r[j]),
            R=float(boundary[j]),s=float(spacing[j]),min_d_over_R=float((d/boundary).min()),
            near_label=int(local.sum()),near_and_feasible=int((local&feasible).sum()),
            any_feasible=int(feasible.sum())))
    center=history[1:2]
    radius_max,witness=nearest(center,projected)
    d=radius_max.item()
    assert np.isfinite(d) and d>0, ('zero or invalid protection distance',int(witness[0])+1)
    spec=dict(center=center[0].tolist(),radius=.49*d,nearest_protected_distance=d,
              nearest_protected_row=int(witness[0])+1,protected_rows=len(protection),
              previous_gate_zero_decisions=len(fa),old_gate_early_diagnosis=diagnosis,
              amplitude=.15*(1.-float(a['states'][1,20:28].min())),
              cache_rows=len(old),old_T777_reference_cached=True)
    assert 0.<spec['amplitude']<=.15
    gate=Continuation(q,delta,spec,'turn').gates(projected).numpy()
    assert not gate.any()
    expected={}
    for arm in ('base','drive','turn'):
        c=Continuation(q,delta,spec,arm)
        for u,g in zip(target,gate,strict=True):
            got,_,_=c.step_on_reference(u,g)
            assert not c.active and same_command(got,u)
        first,g,_=c.command(ba[0],fa[:1],a['states'][0])
        assert g==0. and same_command(first,a['actions'][0]) and not c.active
        second,g,_=c.command(ba[1],fa[1:2],a['states'][1])
        assert g==1. and c.active==(arm!='base')
        expected[arm]=second.tolist()
    b,x,y=(expected[k] for k in ('base','drive','turn'))
    assert x[0]==y[0]!=b[0] and x[1]==b[1]!=y[1]
    spec.update(zero_gate_and_command_bits_exact=True,expected_step_two=expected,
                center_sha256=digest(center.numpy()))
    return spec

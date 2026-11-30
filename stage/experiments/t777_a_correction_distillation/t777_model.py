"""Fit one state-local affine residual on the saved successful fixed traversal."""
import gzip
import io

import t777_common as C
import t776_model as Fixed
import t772_model as Geometry

np, torch, digest = Fixed.np, Fixed.torch, Fixed.digest
read_npz, trace, base_actor = Fixed.read_npz, Fixed.trace, Fixed.base_actor
same_command, input_feature = Fixed.same_command, Fixed.input_feature
A = Fixed.A
locked_delta = Fixed.Parent.locked_delta


class Student:
    def __init__(self, q, delta, learned):
        self.parent = Fixed.P.t772(q, delta)
        self.residual = Geometry.Residual(q, learned)
        self.q = q

    def command(self, base, feature):
        parent, _, _ = self.parent.command(base, feature)
        actual, gate, _, correction = self.residual.command(parent, feature)
        return actual, gate, correction


def replay(q, record):
    return trace(q, record, record['base_command'], C.guard)


def parent_commands(q, delta, features, bases):
    parent = Fixed.P.t772(q, delta)
    return np.stack([parent.command(b, f[None])[0] for f,b in zip(features,bases,strict=True)])


def construct(p, q, delta):
    archive = read_npz(p['fixed_reference']['path'])
    features, bases = replay(q, archive)
    assert features.shape == (373,184) and archive['end_flags'][-1].tolist() == [0,1,0]
    spec = C.read(p['parent_gate']['path'])
    teacher = Fixed.Continuation(q, delta, spec, 'fixed')
    parent = parent_commands(q, delta, features, bases)
    target = archive['actions'].astype(np.float64) - parent.astype(np.float64)
    assert not target[0].any() and np.count_nonzero(target.any(-1))==372
    for i,(x,f,b) in enumerate(zip(archive['states'],features,bases,strict=True)):
        actual,gate,correction = teacher.command(b,f[None],x)
        assert same_command(actual,archive['actions'][i])
        assert gate==archive['gate'][i] and np.array_equal(correction,archive['residual'][i])
    first, second = (read_npz(row['path']) for row in p['protected_successes'])
    assert all(np.array_equal(first[k],second[k]) for k in ('states','actions','base_command'))
    kept, old_base = replay(q,first)
    assert len(kept)==376 and same_command(parent_commands(q,delta,kept,old_base),first['actions'])
    with gzip.open(C.CACHE,'rb') as file:
        old=torch.load(io.BytesIO(file.read()),map_location='cpu',weights_only=False)['x']
    assert old.shape==(83693,184)
    protected=torch.cat([old,kept,features[:1]])
    assert len(protected)==84070
    design_features=features[1:]
    centers=A.project(design_features,q.projection)
    nearest=torch.full((len(centers),),float('inf'),dtype=torch.float64)
    for start in range(0,len(protected),256):
        C.guard()
        z=A.project(protected[start:start+256],q.projection)
        nearest=torch.minimum(nearest,((centers[:,None]-z[None])**2).sum(-1).amin(-1))
    assert torch.isfinite(nearest).all()
    collisions=torch.nonzero(nearest==0)[:,0].numpy()
    if len(collisions):
        return None,dict(conflicting_teacher_steps=(collisions+2).tolist()),kept,old_base,first
    radii=.49*nearest.sqrt()
    assert torch.gt(radii,0).all()
    weights=A.P.basis(centers,centers,radii).amax(-1)
    assert torch.equal(weights,torch.ones_like(weights))
    design=torch.cat([design_features,torch.ones_like(design_features[:,:1])],dim=-1)*weights[:,None]
    rank_cutoff=max(design.shape)*torch.finfo(torch.float64).eps
    fit=torch.linalg.lstsq(design,torch.from_numpy(target[1:]),rcond=rank_cutoff,driver='gelsd')
    assert torch.isfinite(fit.solution).all()
    learned=dict(centers=centers.numpy(),radii=radii.numpy(),weights=fit.solution.numpy(),
                 t772_sha=np.array(p['delta']['sha256']),t768_sha=np.array(p['candidate']['sha256']))
    student=Student(q,delta,learned)
    fitted_commands=np.stack([student.command(b,f[None])[0] for f,b in zip(features,bases,strict=True)])
    assert same_command(fitted_commands[0],archive['actions'][0])
    report=dict(centers=len(centers),fit_decisions=372,rank=int(fit.rank),rank_cutoff=rank_cutoff,
                min_protected_distance=float(nearest.min().sqrt()),
                max_command_error=float(np.max(np.abs(fitted_commands.astype(np.float64)-archive['actions']))),
                teacher_command_rows_exact=int((fitted_commands.view(np.uint32)==archive['actions'].view(np.uint32)).all(-1).sum()))
    return learned,report,kept,old_base,first


def retained(p,q,student,kept,bases,saved,first):
    load=A.Old.Existing.L.T.R.E.N.S.arrays
    counts=[]
    for entries in (p['protected403_rows'],p['novel_rows']):
        n=0
        for row in entries:
            C.guard()
            a=load(row['path'])
            q.reset_noise()
            h=None
            for i,x in enumerate(a['states']):
                if i:
                    assert same_command(x[117:119],a['actions'][i-1])
                before=np.zeros(64) if h is None else h[0,0].numpy()
                assert np.array_equal(before,a['hidden_before'][i]),(row['id'],i,'carry')
                x=torch.from_numpy(x[None])
                cmd,_,h,_=q.step(x,h)
                actual,gate,_=student.command(cmd[0].numpy().astype(np.float32),input_feature(q,x,h))
                if gate!=0 or not same_command(actual,a['actions'][i]):
                    return dict(passed=False,history=row['id'],decision=i+1,gate=gate)
            assert np.array_equal(h[0,0].numpy(),a['last_hidden_after'])
            n+=len(a['states'])
        counts.append(n)
    assert counts==[81956,1737]
    for i,(f,b) in enumerate(zip(kept,bases,strict=True)):
        actual,gate,_=student.command(b,f[None])
        if gate!=0 or not same_command(actual,saved['actions'][i]):
            return dict(passed=False,history='T772_and_T773B',decision=i+1,gate=gate)
    feature,base,expected=first
    actual,gate,_=student.command(base,feature)
    assert gate==0 and same_command(actual,expected)
    return dict(passed=True,old_histories=410,old_history_decisions=sum(counts),
                shared_recent_history_decisions=len(kept),A_first_decisions=1,protected_rows=84070,
                carry_exact=True,execution_bits_exact=True,gate_exact_zero=True)


def collision_report(p,q,student,kept,bases,saved):
    a=read_npz(p['baseline_A']['path'])
    features,base=replay(q,a)
    assert len(features)==214 and a['end_flags'][-1].tolist()==[1,0,0]
    rows=[]
    for i,(f,b) in enumerate(zip(features,base,strict=True)):
        reference,_,_=student.parent.command(b,f[None])
        assert same_command(reference,a['actions'][i])
        actual,gate,_=student.command(b,f[None])
        if (actual!=reference).any():
            rows.append(dict(decision=i+1,gate=gate,parent=reference.tolist(),student=actual.tolist()))
    assert not rows or rows[0]['decision']>1
    protected=retained(p,q,student,kept,bases,saved,(features[:1],base[0],a['actions'][0]))
    return protected,dict(decisions=len(features),effective_changes=len(rows),first_change=rows[0] if rows else None)

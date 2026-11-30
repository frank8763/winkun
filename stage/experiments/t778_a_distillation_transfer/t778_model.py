"""Frozen T777, its T772 parent, and same-support demonstration lookup."""
import gzip
import io

import t778_common as C
import t777_model as Learned
import t773_model as Previous

np,torch,digest=Learned.np,Learned.torch,Learned.digest
A=Learned.A
read_npz,trace,base_actor=Learned.read_npz,Learned.trace,Learned.base_actor
same_command,input_feature=Learned.same_command,Learned.input_feature


def locked_delta(p):
    path=p['student_delta']['path']
    assert C.sha(path)==p['student_delta']['sha256']
    rows=read_npz(path)
    assert rows['t772_sha'].item()==p['delta']['sha256']
    assert rows['t768_sha'].item()==p['candidate']['sha256']
    assert rows['centers'].shape==(372,8) and rows['weights'].shape==(185,2)
    rows['parent']=Learned.locked_delta(p)
    return rows


def demonstration(p,q,delta,guard):
    demo=read_npz(p['fixed_reference']['path'])
    features,bases=trace(q,demo,demo['base_command'],guard)
    assert len(features)==373
    assert np.array_equal(A.project(features[1:],q.projection).numpy(),delta['centers'])
    parent=Learned.parent_commands(q,delta['parent'],features,bases)
    labels=demo['actions'].astype(np.float64)-parent
    assert not labels[0].any() and np.count_nonzero(labels.any(-1))==372
    return labels[1:],features[1:]


class Control:
    def __init__(self,q,delta,labels,arm):
        self.q,self.arm,self.labels=q,arm,labels
        self.parent=Learned.Fixed.P.t772(q,delta['parent'])
        self.residual=Learned.Geometry.Residual(q,delta)

    def command(self,base,feature):
        base,_,_=self.parent.command(base,feature)
        if self.arm=='base':
            return base,0.,np.zeros(2,np.float64)
        if self.arm=='student':
            actual,gate,_,correction=self.residual.command(base,feature)
            return actual,gate,correction
        assert self.arm=='lookup'
        z=A.project(feature,self.q.projection)
        support=A.P.basis(z,self.residual.centers,self.residual.radii)[0]
        i=int(torch.argmax(support))
        gate=float(support[i])
        if gate==0.:
            return base,0.,np.zeros(2,np.float64)
        correction=np.clip(gate*self.labels[i],-.15,.15)
        actual=np.clip(base.astype(np.float64)+correction,-1.,1.).astype(np.float32) if correction.any() else base
        return actual,gate,correction


def protected(p,q,delta,labels,guard):
    with gzip.open(C.CACHE,'rb') as file:
        saved=torch.load(io.BytesIO(file.read()),map_location='cpu',weights_only=False)
    old=saved['x']
    assert old.shape==(83693,184) and int((saved['groups']<403).sum())==81956
    recent_a,recent_b=(read_npz(r['path']) for r in p['protected_successes'])
    assert all(np.array_equal(recent_a[k],recent_b[k]) for k in ('states','actions','base_command'))
    recent,base=trace(q,recent_a,recent_a['base_command'],guard)
    assert len(recent)==376
    assert same_command(Learned.parent_commands(q,delta['parent'],recent,base),recent_a['actions'])
    demo=read_npz(p['fixed_reference']['path'])
    anchor,base=trace(q,{k:demo[k][:1] for k in ('states','actions','base_command')},demo['base_command'][:1],guard)
    assert same_command(Learned.parent_commands(q,delta['parent'],anchor,base),demo['actions'][:1])
    rows=torch.cat([old,recent,anchor])
    assert len(rows)==84070
    residual=Learned.Geometry.Residual(q,delta)
    for i in range(0,len(rows),256):
        guard()
        assert not torch.count_nonzero(residual.gate(rows[i:i+256])),('protected gate',i)
    example=np.array([-0.,.125],np.float32)
    for arm in ('student','lookup'):
        control=Control(q,delta,labels,arm)
        actual,gate,adjustment=control.command(example,anchor)
        base,_,_=control.parent.command(example,anchor)
        assert gate==0. and not adjustment.any() and same_command(actual,base)
    return dict(rows=len(rows),old_causal_cache_rows=len(old),recent_shared_rows=376,anchor_rows=1,exact_zero=True)

"""Frozen coverage diagnosis or one independently reconstructed affine student."""
import argparse
import os
from pathlib import Path
import time
import traceback
import numpy as np
import torch
import stage1130_support as C
import stage1130_model as M


def coverage(p, mode):
    q = M.base_actor(p)
    _, protected, _ = M.protection(q, p)
    arrays = M.read_npz(p['locked_candidate']['path'])
    centers = torch.from_numpy(arrays['centers'])
    radii = torch.from_numpy(arrays['radii'])
    spacing = torch.from_numpy(arrays['spacing'])
    reports, details = {}, {}
    block = 256 if mode == 'main' else 193
    for name, descriptor in p['coverage_records'].items():
        C.guard()
        data = M.read_npz(descriptor['path'])
        features, bases = M.trace(q, data)
        z = M.projection(features, q)
        distance, witness = M.nearest(z, protected, block)
        d2 = (z[:,None]-centers[None]).square().sum(-1)
        local = d2 < spacing[None].square()
        feasible = d2 < distance[:,None].square()
        intersection = local & feasible
        radial = M.kernel(d2, radii[None]).amax(-1)
        extra = (M.kernel(d2, spacing[None])*M.kernel(d2, distance[:,None])).amax(-1)
        a = local.any(-1)
        b = feasible.any(-1)
        joint = intersection.any(-1)
        min_ratio = (d2.sqrt()/spacing[None]).amin(-1)
        report = dict(decisions=len(features),no_local_demonstration=int((~a).sum()),
            no_protection_space=int((~b).sum()),both_absent=int((~a & ~b).sum()),
            local_but_protection_blocked=int((a & ~joint).sum()),
            protection_space_but_no_local=int((b & ~joint & ~a).sum()),
            different_centers_no_intersection=int((a & b & ~joint).sum()),
            joint_support=int(joint.sum()),radial_open=int((radial>0).sum()),
            extra_open=int((extra>0).sum()),min_demo_scale_ratio=float(min_ratio.min()),
            geometry_digest=M.digest(dict(distance=distance.numpy(),witness=witness.numpy(),
                local=a.numpy(),feasible=b.numpy(),joint=joint.numpy(),radial=radial.numpy(),extra=extra.numpy())))
        reports[name] = report
        details[name] = np.stack([distance.numpy(),witness.numpy(),min_ratio.numpy(),
                                a.numpy(),b.numpy(),joint.numpy(),radial.numpy(),extra.numpy()],axis=1)
    branch = C.OUT/mode
    branch.mkdir(exist_ok=True)
    with (branch/'coverage.npz').open('xb') as file:
        np.savez_compressed(file, **details)
    return dict(state='COMPLETE',reports=reports,fit_calls=0,physics=0,optimizer=0,
                protected_rows=84451,frozen_candidate_sha256=p['locked_candidate']['sha256'])


def fit(p, mode):
    q = M.base_actor(p)
    rows, protected, cache = M.protection(q, p)
    demo = M.read_npz(p['teacher']['path'])
    features, bases = M.trace(q, demo)
    parent = M.frozen(q, p)
    references = np.stack([parent.command(base,f[None])[0] for base,f in zip(bases,features,strict=True)])
    labels = demo['actions'].astype(np.float64)-references
    active = np.any(labels != 0,axis=-1)
    assert not active[0] and active.any()
    protected = torch.cat([protected,M.projection(features[:1],q)])
    centers = M.projection(features[active],q)
    distance, witness = M.nearest(centers,protected,256 if mode=='main' else 193)
    assert (distance>0).all(), 'Nonzero correction overlaps a protected projection'
    gaps=(centers[:,None]-centers[None]).square().sum(-1)
    gaps[gaps==0]=float('inf')
    spacing=gaps.amin(-1).sqrt()
    assert torch.isfinite(spacing).all()
    design=torch.cat([features[active],torch.ones((int(active.sum()),1),dtype=torch.float64)],dim=-1)
    cutoff=max(design.shape)*torch.finfo(torch.float64).eps
    fitted=torch.linalg.lstsq(design,torch.from_numpy(labels[active]),rcond=cutoff,driver='gelsd')
    assert torch.isfinite(fitted.solution).all()
    arrays=dict(centers=centers.numpy(),radii=(.49*distance).numpy(),spacing=spacing.numpy(),
                weights=fitted.solution.numpy(),labels=labels[active])
    student=M.Learned(q,p,arrays,protected,'query')
    keep=M.retained(q,p,student,rows,cache)
    old=M.read_npz(p['reference']['path'])
    f,b=M.trace(q,old)
    changes=[]
    for i,(feature,base) in enumerate(zip(f,b,strict=True)):
        reference=student.parent.command(base,feature[None])[0]
        assert M.same_command(reference,old['actions'][i])
        actual,gate,_=student.command(base,feature[None])
        if np.any(actual!=reference):
            changes.append(dict(decision=i+1,gate=gate,base=reference.tolist(),student=actual.tolist()))
    branch=C.OUT/mode
    branch.mkdir(exist_ok=True)
    with (branch/'candidate.npz').open('xb') as file:
        np.savez_compressed(file,**arrays)
    return dict(state='COMPLETE',fit=dict(centers=len(centers),rank=int(fitted.rank),rank_cutoff=cutoff,
                min_protection_distance=float(distance.min()),arrays_digest=M.digest(arrays)),
                retention=keep,collision_changes=len(changes),first_change=changes[0] if changes else None,
                physical_admission=bool(keep['passed'] and changes and changes[0]['decision']>1),
                fit_calls=1,physics=0,optimizer=0)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('main','audit'))
    mode=parser.parse_args().mode
    os.sched_setaffinity(0,{12 if mode=='main' else 13})
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    assert not torch.cuda.is_initialized()
    started=time.monotonic()
    try:
        C.guard();C.verify_inputs();C.resources_and_space()
        p=C.protocol()
        with torch.no_grad():
            result=coverage(p,mode) if p['stage']=='coverage' else fit(p,mode)
        C.save(C.OUT/mode/f'{mode}.json',dict(result=result,elapsed_s=time.monotonic()-started))
        C.guard();C.verify_inputs();C.resources_and_space()
    except BaseException:
        C.save(C.OUT/f'{mode}_failure.json',dict(epoch=time.time(),error=traceback.format_exc()))
        raise


if __name__=='__main__':
    main()

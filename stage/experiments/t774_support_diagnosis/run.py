"""Reconstruct archived A and B histories and separate the three gate distances."""
import argparse
import fcntl
import gzip
import io
import json
import os
import traceback

import t774_common as C
import t773_model as M

np, torch, digest = M.np, M.torch, M.digest
A = M.A


def distances(x, y):
    return ((x[:,None]-y[None])**2).sum(-1)


def protection(cache, first, centers, q, chunk):
    old = torch.cat([cache, first])
    projected = []
    best = torch.full((len(centers),), float('inf'), dtype=torch.float64)
    index = torch.full((len(centers),), -1, dtype=torch.int64)
    for start in range(0,len(old),chunk):
        C.guard()
        z = A.project(old[start:start+chunk],q.projection)
        projected.append(z)
        value, local = distances(centers,z).min(-1)
        smaller = value<best
        best[smaller] = value[smaller]
        index[smaller] = start+local[smaller]
    return old, torch.cat(projected).numpy(), best.sqrt(), index.numpy()


def witness_rows():
    records = C.read(C.CACHE.with_name('DATA_MANIFEST.json'))['records']
    assert len(records)==410 and sum(v['length'] for v in records)==83693
    return [(row['id'],i+1,'old403' if row['old'] else 'source7')
            for row in records for i in range(row['length'])]+[('T771_teacher',1,'anchor')]


def workload(chunk):
    p = C.Parent.protocol()
    inputs = C.read(C.DOC/'AUTHORIZATION.json')['records']
    q = M.base_actor(p)
    delta = M.locked_delta(p)
    demo = M.read_npz(p['teacher']['path'])
    ft, bt = M.trace(q,demo,demo['base_command'],C.guard)
    chosen = np.r_[1:171, 209:380]
    centers = torch.from_numpy(delta['centers'])
    radii = torch.from_numpy(delta['radii'])
    assert torch.equal(A.project(ft[chosen],q.projection),centers)
    labels = demo['actions'][chosen].astype(np.float64)-bt[chosen]
    positive = (labels!=0).any(axis=-1)
    assert positive.sum()>1
    spacing = distances(centers,centers)
    spacing[(spacing==0)|torch.from_numpy(~positive)[None,:]] = float('inf')
    spacing = spacing.min(-1).values.sqrt()
    assert torch.isfinite(spacing).all() and torch.gt(spacing,0).all()
    spacing_np = spacing.numpy()
    with gzip.open(C.CACHE,'rb') as fh:
        cache = torch.load(io.BytesIO(fh.read()),map_location='cpu',weights_only=False)
    assert cache['x'].shape==(83693,184)
    old, old_projected, radius_max, nearest = protection(cache['x'],ft[:1],centers,q,chunk)
    assert torch.equal(radii,.49*radius_max)
    witnesses = witness_rows()
    old_index = {}
    for i,point in enumerate(old_projected):
        old_index.setdefault(tuple(point),[]).append(i)
    weights = torch.from_numpy(delta['weights'])
    radii_np, max_np = radii.numpy(), radius_max.numpy()
    rows = {}
    for case in ('A','B'):
        record = inputs[case]
        base_record = M.read_npz(record['path'])
        assert digest(base_record)==record['array_digest'] and base_record['end_flags'][-1,0]
        features, base = M.trace(q,base_record,base_record['actions'],C.guard)
        projected = A.project(features,q.projection)
        dist = distances(projected,centers)
        normalized = dist.sqrt().numpy()
        locked_gate = A.P.basis(projected,centers,radii).amax(-1).numpy()
        ceiling_gates = A.P.basis(projected,centers,radius_max)
        ceiling = ceiling_gates.amax(-1).numpy()
        report = []
        for i,fd in enumerate(normalized):
            C.guard()
            near = positive & (fd<=spacing_np)
            can_enter = fd<max_np
            near_feasible = near & can_enter
            near_blocked = near & ~can_enter
            ratio = fd/max_np
            match = old_index.get(tuple(projected[i].numpy()),[])
            exact_features = [j for j in match if torch.equal(old[j],features[i])]
            raw = (features[i:i+1]@weights[:-1]+weights[-1])[0].numpy()
            adjustment = np.clip(float(ceiling[i])*raw,-.15,.15)
            command = np.clip(base[i].astype(np.float64)+adjustment,-1,1).astype(np.float32) if adjustment.any() else base[i]
            def center(j):
                return dict(center=int(j+1),teacher_step=int(chosen[j]+1),
                    nearest_protected=witnesses[nearest[j]], d=float(fd[j]),r=float(radii_np[j]),
                    R=float(max_np[j]),s=float(spacing_np[j]),label=labels[j].tolist())
            active_indices = np.flatnonzero(positive)
            close = active_indices[np.argmin(fd[positive])]
            reachable = int(np.argmin(ratio))
            local = np.flatnonzero(near)
            joint = np.flatnonzero(near_feasible)
            blocked = np.flatnonzero(near_blocked)
            report.append(dict(decision=i+1,gate=float(locked_gate[i]),supremum_gate=float(ceiling[i]),
                min_d_over_R=float(ratio[reachable]), min_d_over_s_corrective=float((fd[positive]/spacing_np[positive]).min()),
                feasible_all=int(can_enter.sum()),feasible_corrective=int((can_enter&positive).sum()),
                local_corrective=len(local),local_feasible=len(joint),local_blocked=len(blocked),
                margin_local=int((near_feasible & (fd>=radii_np)).sum()),
                projected_protected_alias_count=len(match),full_protected_alias_count=len(exact_features),
                nearest_corrective=center(close), easiest_geometric_entry=center(reachable),
                closest_local=center(local[np.argmin(fd[local])]) if len(local) else None,
                closest_local_feasible=center(joint[np.argmin(fd[joint])]) if len(joint) else None,
                closest_local_blocked=center(blocked[np.argmin(fd[blocked])]) if len(blocked) else None,
                base=base[i].tolist(),command_at_gate_supremum=command.tolist(),
                command_supremum_diff=not M.same_command(command,base[i])))
        rows[case] = report
    assert len(rows['A'])==214 and len(rows['B'])==232
    assert not any(row['gate'] for row in rows['A'])
    b_active = [row['decision'] for row in rows['B'] if row['gate']]
    assert b_active==[2,13] and rows['B'][1]['gate']==1
    def counts(rr):
        return dict(decisions=len(rr), actual_gate=sum(r['gate']>0 for r in rr),
            any_geometric_entry=sum(r['feasible_all']>0 for r in rr),
            corrective_geometric_entry=sum(r['feasible_corrective']>0 for r in rr),
            local_corrective=sum(r['local_corrective']>0 for r in rr),
            local_feasible=sum(r['local_feasible']>0 for r in rr),
            local_all_blocked=sum(r['local_corrective']>0 and r['local_feasible']==0 for r in rr),
            margin_local=sum(r['margin_local']>0 for r in rr),
            geometric_entry_without_local_demo=sum(r['feasible_all']>0 and r['local_corrective']==0 for r in rr),
            command_supremum_diff=sum(r['command_supremum_diff'] for r in rr),
            projected_alias=sum(r['projected_protected_alias_count']>0 for r in rr),
            full_alias=sum(r['full_protected_alias_count']>0 for r in rr))
    return dict(cases=rows,corrective_centers=int(positive.sum()),all_centers=len(centers),
        protected=len(old),radii_exact=True, B_active=b_active,
        A_first_13=counts(rows['A'][:13]), A_all=counts(rows['A']),
        B_first_13=counts(rows['B'][:13]), B_all=counts(rows['B']))


def forbid(*args,**kwargs):
    raise AssertionError('T774 forbids physics, gradients and fitting')


def entry():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('main','audit'))
    mode=parser.parse_args().mode
    os.sched_setaffinity(0,{15})
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    assert not torch.cuda.is_initialized()
    import mujoco
    mujoco.mj_step=mujoco.mj_step1=mujoco.mj_step2=forbid
    torch.Tensor.backward=torch.autograd.grad=torch.linalg.lstsq=forbid
    torch.optim.Adam.step=torch.optim.SGD.step=torch.optim.LBFGS.step=forbid
    try:
        C.guard()
        C.resources_and_space()
        C.verify_inputs()
        with (C.ROOT/'stage/runs/.stage_writer.lock').open('a+b') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with torch.no_grad():
                result=workload(256 if mode=='main' else 192)
            # Canonical JSON makes independent agreement cover every witness.
            data=json.dumps(result,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
            assert len(data)<C.read(C.DOC/'AUTHORIZATION.json')['own_bytes']-32768
            report=C.OUT/'diagnostic.json'
            if mode=='main':
                C.OUT.mkdir(exist_ok=True)
                with report.open('xb') as file:
                    file.write(data)
            else:
                assert data==report.read_bytes()
                C.save(C.OUT/'audit.json',dict(state='PASS',batch_sizes=[256,192],byte_exact=True,
                       diagnostic_sha256=C.sha(report),physics=0,optimizer=0,fit=0))
            print({k:v for k,v in result.items() if k!='cases'},flush=True)
            C.guard()
            C.resources_and_space()
    except BaseException:
        C.save(C.OUT/f'{mode}_failure.json',dict(error=traceback.format_exc()))
        raise


if __name__=='__main__':
    entry()

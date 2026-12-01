"""One outcome-selected steering fit and a separate diagnostic on archived timeouts."""
from pathlib import Path
import time

import far_fork as fork
import panel as field


def group(logic, actor, record, key, bounds):
    L = logic.L
    g = L.M.features(actor,record,key,None)
    return {k:g[k][bounds] for k in ('f','logits','target')}


def fit(logic, actor, rows, sign, end):
    L, np = logic.L, logic.np
    torch = L.torch
    teacher = fork.restore(logic,fork.branch_path(sign))
    train_records = [teacher] + [fork.restore(logic, field.ROOT/rows[k]['record']) for k in fork.SAFE]
    slices = [slice(fork.FIRST,fork.LAST)] + [slice(None)]*7
    groups = [group(logic,actor,rec,key,span) for rec,key,span in
              zip(train_records,[fork.TASK,*fork.SAFE],slices,strict=True)]
    lengths = [len(g['f']) for g in groups]
    assert sum(lengths[1:]) == 1601 and 0 < lengths[0] <= 20
    pack = {k:torch.cat([g[k] for g in groups]) for k in groups[0]}
    fixed = L.M.L.fixed_hash(actor)
    drive = L.M.digest(actor.drive_adapter.state_dict())
    actor.steer_adapter.requires_grad_(True)
    opt = torch.optim.Adam(actor.steer_adapter.parameters(),lr=.001,foreach=False,fused=False)
    steps = []
    def losses():
        pred = L.M.location(actor,pack)[:,1].clamp(-1,1)
        terms = (pred-pack['target'][:,1]).square().split(lengths)
        return terms[0].mean(), torch.stack([x.mean() for x in terms[1:]]).mean()
    for i in range(32):
        field.check_cpu(14)
        assert time.time()<end
        opt.zero_grad(set_to_none=True)
        new, old = losses()
        loss = .5*(new+old)
        assert torch.isfinite(loss)
        loss.backward()
        grads = {k:p.grad for k,p in actor.steer_adapter.named_parameters()}
        assert all(torch.isfinite(g).all() for g in grads.values())
        opt.step()
        steps.append(dict(step=i+1,target=float(new.detach()),retain=float(old.detach()),
                          grads=L.M.digest(grads),adam=L.M.digest(opt.state_dict())))
    actor.requires_grad_(False)
    assert L.M.L.fixed_hash(actor)==fixed and drive==L.M.digest(actor.drive_adapter.state_dict())
    directed = []
    for j,(rec,sel) in enumerate(zip(train_records,slices,strict=True)):
        # Verify deployment precision one decision at a time on actual histories.
        h = None
        actor.sample, actor.rng = False,None
        actor.reset_noise()
        actual = []
        with torch.no_grad():
            for x in rec['states']:
                u,_,h,_ = actor.step(torch.from_numpy(x[None]),h)
                actual.append(u[0].numpy().copy())
        actual = np.stack(actual)
        assert logic.same(actual[:,0], rec['actions'][:,0])
        if j==0:
            old = rec['raw_actions'][sel,1].clip(-1,1).astype('f4')
            directed = (sign*(actual[sel,1]-old)).tolist()
    with torch.no_grad():
        new,old = losses()
    report = dict(steps=steps,final_target=float(new),final_retain=float(old),directed_delta=directed,
                  pass_gate=bool(max(directed)>0 and sum(directed)>0),drive_exact_rows=sum(map(lambda a:len(a['states']),train_records)),
                  policy=actor.phash(),sign=sign,optimizer_digest=L.M.digest(opt.state_dict()))
    assert all(np.isfinite([report['final_target'],report['final_retain']]))
    return report,dict(adapters=L.adapters(actor),policy=actor.phash(),adam=opt.state_dict())


def timeout_profile():
    import numpy as np
    rows = field.read(fork.PRIOR/'RESULTS.json')['result']['rows']
    result = []
    for r in rows:
        if r['offset']!=3 or r['sector'] not in (2,4):
            continue
        assert r['timeout']
        path = field.P.checked(dict(path=r['record'],sha256=r['raw_sha256']))
        with np.load(path,allow_pickle=False) as a:
            dt = a['native_counts'].astype('f8')*.002
            start,end = a['poses'][:,:2],a['next_poses'][:,:2]
            path_m = np.linalg.norm(end-start,axis=1)
            progress = np.linalg.norm(start-a['goal'],axis=1)-np.linalg.norm(end-a['goal'],axis=1)
            times = np.r_[0.,np.cumsum(dt)]
            parts = []
            for lo,hi in zip([0,1,2,3],[1,2,3,4]):
                weight = np.maximum(0,np.minimum(times[1:],times[-1]*hi/4)-np.maximum(times[:-1],times[-1]*lo/4))
                mask = weight/dt
                parts.append(dict(mean_drive=float(np.average(a['actions'][:,0],weights=weight)),
                                  mean_abs_steer=float(np.average(abs(a['actions'][:,1]),weights=weight)),
                                  net_progress_m=float(progress@mask),travel_m=float(path_m@mask)))
            result.append(dict(arm=r['arm'],sector=r['sector'],sha256=r['raw_sha256'],quarters=parts,
                               full_drive_saturation_fraction=float(dt[abs(a['actions'][:,0])==1].sum()/dt.sum()),
                               path_efficiency=float(progress.sum()/path_m.sum())))
    assert len(result)==4
    return result

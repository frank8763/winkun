"""CPU-only synthetic tests for T998. No filesystem input, checkpoint or simulator."""
import json
import numpy as np
import t998_memory as m


def _isolate():
    import os
    import t988_workers as workers
    assert os.sched_getaffinity(0)<={*range(8,16),*range(24,32)}
    assert not os.environ.get("CUDA_VISIBLE_DEVICES")
    assert workers._resources()[0]==workers.CORES


def check():
    _isolate()
    import torch as T
    T.set_num_threads(1)
    rng=np.random.default_rng(993)
    fake={k:rng.normal(size=shape)*.07 for k,shape in zip(m.old.KEYS,m.old.SHAPES,strict=True)}
    before, initial=m._sha(fake),m.old._initial(fake)
    rows=[]
    for i in range(192):
        x=rng.uniform(-.3,.3,(6,120))
        x[:,:48]=rng.random((6,48))
        x[:,57:117]=np.nan  # must be masked before any model sees these columns
        x[:,119]=np.nan
        if i%4:
            x[0]=rows[-1]["x"][0]
        a=np.tile(rng.uniform(-.5,.5,2),(2,1))
        a[:,0]+=[-.3,.3]
        c=[.15,.45] if i%4<2 else [.45,.15]
        rows.append(dict(key=f"L{i:02d}",family=i//4,time="early",axis="drive",
                         side=m.SIDES[i%4],x=x,a=a,cost=c,prefix_min=.05,safe=[i%4<2,i%4>=2]))
    d,ref=m._prepare(rows,False),m._prepare(rows,True)
    for v,w in zip(d["x"],ref["x"],strict=True):
        for name in m.MODELS:
            assert np.array_equal(v[name],w[name]) and np.array_equal(v[name][-1],v["history"][-1])
            if name!="current":
                assert np.array_equal(v[name][:,48:],v["history"][:,48:])
        assert np.array_equal(v["history"],v["absolute"]) and len(v["current"])==1
        assert np.all(v["repeat"][:,:48]==v["history"][-1,:48])
        assert not np.array_equal(v["history"],v["shuffle"])
        assert sorted(map(tuple,v["history"][:-1,:48]))==sorted(map(tuple,v["shuffle"][:-1,:48]))
    held=[]
    for f in range(6):
        tr,te=m._fold(d["ix"],f)
        assert not set(tr//4)&set(te//4)
        assert set(te//4)==set(range(f,48,6))
        held.extend(te)
    assert sorted(held)==list(range(192))
    for field,bad in [("family",1), ("side","FF"), ("time","late"), ("axis","steer"),
                      ("a",[[.1,.2],[.3,.25]]), ("x",rows[0]["x"][:-1])]:
        invalid=[dict(rows[0],**{field:bad}),*rows[1:]]
        try:
            m._prepare(invalid,False)
        except AssertionError:
            pass
        else:
            raise AssertionError(field)
    tr,te=m._fold(d["ix"],0)
    _isolate()
    # Each basis has squared RMS 1. Verify all four eigenvalues and their gradients.
    for values,loss in (([1.,1.,1.,1.],.25),([-1.,-1.,1.,1.],.375),
                        ([-1.,1.,-1.,1.],.375),([1.,-1.,-1.,1.],.5)):
        for target in (m._edge_loss,m._audit_loss):
            v=T.tensor(values,dtype=T.float64,requires_grad=True)
            actual=target(T,v)
            assert actual.item()==loss
            actual.backward()
            T.testing.assert_close(v.grad,v.detach()*loss/2,atol=1.e-14,rtol=0)
    # Unlike the hard max, a pure signed change must increase the objective.
    v=T.tensor([1.,1.,-1.,-1.],dtype=T.float64)
    assert m._edge_loss(T,v)>.25*v.square().mean()
    # Verify the unmodified interaction against the sealed T995/T986 operator.
    data=(None,None,None,d["a"],d["c"],d["x"])
    batch=m.old._pack(T,data,[(name,tr[:8]) for name in m.MODELS],"cpu")
    weights=[T.tensor(np.stack([v]*len(m.MODELS)),requires_grad=True) for v in initial]
    fresh=m._forward(T,weights,batch)
    old=m.old._forward(T,weights,batch)
    si=m.MODELS.index("state")
    T.testing.assert_close(fresh[si],old[si],rtol=0.,atol=0.)
    assert (fresh[0]-old[0]).abs().max().item()>1.e-8
    assert T.equal(fresh[0],fresh[-1])
    # With one packet the direct drive interaction must vanish for both commands.
    current=m.MODELS.index("current")
    grad=T.autograd.grad(fresh[current].sum(),weights[6])[0][current]
    assert grad[:,26:50].count_nonzero()==0 and grad[:,50:74].abs().max()>0.
    primary=m._parallel(T,initial,d,0,tr[:8],te[:4],"cpu",2,lambda:None)
    secondary=m._independent(T,initial,ref,0,tr[:8],te[:4],2,lambda:None)
    worst=0.
    for values,expected in zip(primary,secondary,strict=True):
        for u,v in zip(values,expected,strict=True):
            worst=max(worst,float(np.max(abs(u-v))))
        delta=values[2]-np.concatenate([x.ravel() for x in initial])
        assert all(np.linalg.norm(part)>0 for part in np.split(delta,[1920,6096]))
    assert worst<=1.e-10 and m._sha(fake)==before

    _isolate()
    pred=np.zeros((8,192))
    pred[2]=d["c"][:,0]-d["c"][:,1]
    stats=m._stats(d,pred,False)
    cold=m._stats(ref,pred,True)
    assert stats["gate"]==cold["gate"] and stats["passed"] and cold["passed"]
    assert stats["coverage"]==cold["coverage"]
    assert stats["coverage"]["reverse_families"]==list(range(48))
    assert stats["coverage"]["reverse_edges"]==[i for i in range(192) if i%4<2]
    assert stats["coverage"]["same_edges"]==[i for i in range(192) if i%4>=2]
    for kind in ("reverse","same"):
        assert stats["metrics"]["history"][kind]["correct"]==96
        assert stats["metrics"]["history"][kind]==cold["metrics"]["history"][kind]
    for name in m.ARMS:
        for key in ("mse_change_vs_zero","mse_change_vs_history","history_minus_model"):
            np.testing.assert_allclose(stats["metrics"][name][key],cold["metrics"][name][key],atol=1e-12,rtol=0)
    changes=np.tile([1.,2.,-1.,-2.],48)
    for reference in (False,True):
        assert m._resamples(reference)(changes)==[0.,0.]
    from t998_safety import classify
    primary,gate=classify(rows,pred,stats['coverage'],False)
    audit,cold_gate=classify(rows,pred,stats['coverage'],True)
    assert gate==cold_gate and all(gate.values()) and primary==audit
    trap=pred.copy();trap[2]=abs(trap[2])
    for cold_path in [True,False]:
        metrics,failed=classify(rows,trap,stats['coverage'],cold_path)
        assert not failed['flip_low'] and not failed['valid_low'] and not failed['response']
        assert failed['flip_high'] and failed['valid_high']
        assert metrics['history']['flip_low']['correct']==0
        assert metrics['history']['flip_high']['correct']==96
        weak=pred.copy();weak[2]*=.49
        assert not classify(rows,weak,stats['coverage'],cold_path)[1]['response']
    pred[3]=pred[6]=pred[2]
    tied=m._stats(d,pred,False)
    assert not tied["passed"] and not any(tied["gate"][k] for k in
        ("beats_current","mse_ci_current","reverse_vs_current","beats_state","mse_ci_state","reverse_vs_state"))
    d["prefix"][0]=.049
    d["c"][1]=[0.,.01]
    d["c"][2]=[.01,0.]
    d["c"][4]=[0.,.0099]
    pred[2,1:3]=[-1.e-12,1.e-12]
    partial=m._stats(d,pred,False)
    verify=m._stats(d,pred,True)
    assert partial["coverage"]==verify["coverage"]
    assert partial["gate"]==verify["gate"]
    assert partial["coverage"]["reverse_families"]==list(range(48))
    assert partial["metrics"]["history"]["direction"]==dict(n=190,correct=188,tied=2)
    assert partial["metrics"]["history"]["reverse"]["correct"]==93
    assert partial["metrics"]["history"]["same"]["correct"]==93
    assert not partial["gate"]["same_vs_state"]
    assert partial["metrics"]["history"]["n"]==192
    d["prefix"][28:]=0.
    assert not m._stats(d,pred,False)["gate"]["reverse_support"]
    json.dumps(stats,allow_nan=False)
    _isolate()
    return dict(synthetic_only=True,actor_updates=0,physical=0,auxiliary_steps=12,discarded_steps=12,
                max_abs=worst,family_crossfit=True,paired_bootstrap=True,history_controls=True,
                exact_thresholds=True,strict_tie_rejection=True,paired_direction=True,
                rate_seconds=.4,baseline_identity=True,no_history_zero_rate=True,explicit_half_change_gradient=True,single_factor_edges=True,same_direction_guard=True)


if __name__=="__main__":
    assert __debug__
    from pathlib import Path
    import fcntl
    import t998_trial as q
    import t998_actor_bridge as link
    with (q.R/'.stage_writer.lock').open('rb') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        target=q.D/'T998_PREFLIGHT.json'
        assert not target.exists() and not q.AUTH.exists() and not q.OUT.exists()
        _isolate()
        files=[f for f in q.FILES if f!=target]
        inputs={q.base.pin(f):q.fixed.sha(f) for f in files}
        result=dict(inputs=inputs,predict=check(),bridge=link.synthetic())
        q.s.leases.verify_inputs(result)
        _isolate()
        q.write(target,result)
        assert q.read(target)==result
        print(result['predict'],result['bridge'],q.fixed.sha(target))

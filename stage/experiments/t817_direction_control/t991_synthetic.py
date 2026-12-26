"""CPU-only synthetic tests for T991. No filesystem input, checkpoint or simulator."""
import json
import numpy as np
import t991_memory as m


def check():
    import torch as T
    T.set_num_threads(1)
    rng=np.random.default_rng(991)
    fake={k:rng.normal(size=shape)*.07 for k,shape in zip(m.old.KEYS,m.old.SHAPES,strict=True)}
    before, initial=m._sha(fake),m.old._initial(fake)
    rows=[]
    for i in range(96):
        x=rng.uniform(-.3,.3,(6,120))
        x[:,:48]=rng.random((6,48))
        x[:,57:117]=np.nan  # must be masked before any model sees these columns
        x[:,119]=np.nan
        if i%2:
            x[0]=rows[-1]["x"][0]
        a=np.tile(rng.uniform(-.5,.5,2),(2,1))
        a[:,0]+=[-.3,.3]
        c=[.15,.45] if i%2==0 else [.45,.15]
        rows.append(dict(key=f"L{i:02d}",family=i//2,time="early",axis="drive",
                         side=m.SIDES[i%2],x=x,a=a,cost=c,prefix_min=.05))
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
        assert not set(tr//2)&set(te//2)
        assert set(te//2)==set(range(f,48,6))
        held.extend(te)
    assert sorted(held)==list(range(96))
    for field,bad in [("family",1), ("side","rear"), ("time","late"), ("axis","steer"),
                      ("a",[[.1,.2],[.3,.25]]), ("x",rows[0]["x"][:-1])]:
        invalid=[dict(rows[0],**{field:bad}),*rows[1:]]
        try:
            m._prepare(invalid,False)
        except AssertionError:
            pass
        else:
            raise AssertionError(field)
    tr,te=m._fold(d["ix"],0)
    primary=m._parallel(T,initial,d,0,tr[:8],te[:4],"cpu",2,lambda:None)
    secondary=m._independent(T,initial,ref,0,tr[:8],te[:4],2,lambda:None)
    worst=0.
    for values,expected in zip(primary,secondary,strict=True):
        for u,v in zip(values,expected,strict=True):
            worst=max(worst,float(np.max(abs(u-v))))
        delta=values[2]-np.concatenate([x.ravel() for x in initial])
        assert all(np.linalg.norm(part)>0 for part in np.split(delta,[1920,6096]))
    assert worst<=1.e-10 and m._sha(fake)==before
    pred=np.zeros((7,96))
    pred[2]=d["c"][:,0]-d["c"][:,1]
    stats=m._stats(d,pred,False)
    cold=m._stats(ref,pred,True)
    assert stats["gate"]==cold["gate"] and stats["passed"] and cold["passed"]
    assert stats["coverage"]==cold["coverage"]
    assert stats["coverage"]["reverse_families"]==list(range(48))
    assert stats["metrics"]["history"]["reverse"]["correct"]==48
    for name in m.ARMS:
        for key in ("mse_change_vs_zero","mse_change_vs_history","history_minus_model"):
            np.testing.assert_allclose(stats["metrics"][name][key],cold["metrics"][name][key],atol=1e-12,rtol=0)
    # Opposite changes within each family must cancel in every bootstrap sample.
    changes=np.tile([1.,-1.],48)
    for reference in (False,True):
        assert m._resamples(reference)(changes)==[0.,0.]
    pred[3]=pred[2]
    tied=m._stats(d,pred,False)
    assert not tied["passed"] and not any(tied["gate"][k] for k in
                                           ("beats_current","mse_ci_current","reverse_vs_current"))
    d["prefix"][0]=.049
    d["c"][2]=[.01,0.]
    d["c"][3]=[0.,.01]
    d["c"][4]=[0.,.0099]
    pred[2,2:4]=[1.e-12,-1.e-12]
    partial=m._stats(d,pred,False)
    assert partial["coverage"]["reverse_families"]==[1,*range(3,48)]
    assert partial["metrics"]["history"]["direction"]==dict(n=94,correct=92,tied=2)
    assert partial["metrics"]["history"]["reverse"]["correct"]==45
    assert partial["metrics"]["history"]["n"]==96
    d["prefix"][14:]=0.
    assert not m._stats(d,pred,False)["gate"]["reverse_support"]
    json.dumps(stats,allow_nan=False)
    return dict(synthetic_only=True,actor_updates=0,physical=0,auxiliary_steps=10,discarded_steps=10,
                max_abs=worst,family_crossfit=True,paired_bootstrap=True,history_controls=True,
                exact_thresholds=True,strict_tie_rejection=True,paired_direction=True)


if __name__=="__main__":
    assert __debug__
    print(json.dumps(check(),allow_nan=False))

"""T989. Fold-held-out axis-specific risk contrasts, no deployed policy updates.

T986 supplies the unchanged recurrent model, initialization, input controls,
batched Adam and independent CPU implementation. All arms are scored in the
same risk units; the three clearance heads alone receive metre-valued targets.
The caller must check the T988 support, enforce the lease and save the results.
"""
import math
import os
import re

import numpy as np
import t986_memory as old

MODELS = ("history", "absolute", "clearance", "current", "shuffle")
ARMS = ("zero", "pooled", *MODELS)
AXES = ("drive", "steer")
GAP_MODELS = frozenset(("clearance", "current", "shuffle"))
SIDES, TIMES = old.SIDES, old.TIMES
STEPS, FOLDS, LR, TOL, TIE = old.STEPS, old.FOLDS, old.LR, old.TOL, old.TIE
STATE, _sha = old.STATE, old._sha
SEED = 989  # Resampling only. All heads and permutations retain T986 initialization.


def _risk(gap, cold):
    if cold:
        return np.asarray([[min(1., max(0., 1.-float(v)/.1)) for v in pair] for pair in gap])
    return np.clip(1.-np.asarray(gap)/.10, 0., 1.)


def _prepare(rows, cold):
    keys, when, sides, axes, actions, costs, gaps, inputs = ([] for _ in range(8))
    pairs, families, first = {}, {}, {}
    for row in rows:
        key, side, time, axis = (str(row[k]) for k in ("key", "side", "time", "axis"))
        match = re.fullmatch(r"[A-Za-z_-]*(\d+)", key)
        assert match and axis in AXES
        i = int(match[1])
        assert 0 <= i < 96 and side == SIDES[i%4//2] and time == TIMES[i%8//4]
        assert families.setdefault(row.get("family", key), i//16) == i//16
        assert axis not in pairs.setdefault(i, set())
        pairs[i].add(axis)
        a, c, g = (np.asarray(row[k], dtype=np.float64) for k in ("a", "cost", "gap"))
        assert a.shape == (2, 2) and c.shape == g.shape == (2,)
        assert (abs(a) <= 1).all() and (c >= 0).all() and (c <= 1).all()
        assert (g >= 0).all() and (g <= 1).all()
        assert a[0, 1-AXES.index(axis)] == a[1, 1-AXES.index(axis)]
        x = old._packet(row["x"])
        assert (time=="early" and len(x)==6) or (time=="late" and len(x)>6)
        k0, x0 = first.setdefault(i, (key, x))
        assert key == k0 and np.array_equal(x, x0)
        keys.append(i)
        when.append(time)
        sides.append(side)
        axes.append(axis)
        actions.append(a)
        costs.append(c)
        gaps.append(g)
        controls = old._variants(x, i, time, cold)
        inputs.append(dict(history=x, absolute=x, clearance=x,
                           current=controls["current"], shuffle=controls["shuffle"]))
    assert pairs and all(axis_set == set(AXES) for axis_set in pairs.values())
    np.testing.assert_allclose(_risk(gaps, cold), costs, atol=1.e-12, rtol=0.)
    return dict(ix=np.array(keys), time=np.array(when), side=np.array(sides), axis=np.array(axes),
                a=np.stack(actions), c=np.stack(costs), gap=np.stack(gaps), x=inputs)


def _parallel(T, initial, d, fold, tr, te, device, steps, guard):
    # Reuse exactly the T986 solver. The expanded indexing creates five disjoint
    # views, one per network. Its loss switches on the name "absolute".
    n = len(d["ix"])
    slots, features, targets = [], [], []
    for j, model in enumerate(MODELS):
        objective = "history" if model=="history" else "absolute"
        features.extend({objective:x[model]} for x in d["x"])
        targets.append(d["gap"] if model in GAP_MODELS else d["c"])
        slots.append((fold, objective, tr+j*n, te+j*n))
    batch = (None, None, None, np.tile(d["a"], (len(MODELS), 1, 1)),
             np.concatenate(targets, axis=0), features)
    yield from old._parallel(T, initial, batch, slots, device, steps, guard)


def _independent(T, initial, d, fold, tr, te, steps, guard):
    # The cold path constructs each model from the unexpanded measured rows.
    for model in MODELS:
        label = d["c"] if model in ("history", "absolute") else d["gap"]
        obj = "history" if model=="history" else "absolute"
        inputs = [{obj: v[model]} for v in d["x"]]
        dataset = (None, None, None, d["a"], label, inputs)
        yield old._independent(T, initial, dataset, (fold, obj, tr, te), steps, guard)


def _slope(x, y, cold):
    if cold:
        gram = np.array([[math.fsum(x[:,i]*x[:,j]) for j in range(2)] for i in range(2)])
        rhs = np.array([math.fsum(x[:,i]*y) for i in range(2)])
        fac = np.linalg.cholesky(gram+.1*np.eye(2))
        return np.linalg.solve(fac.T, np.linalg.solve(fac,rhs))
    return np.linalg.solve(x.T@x+.1*np.eye(2), x.T@y)


def _fit(T, initial, d, device, steps, guard, cold):
    ix = d["ix"]
    x = d["a"][:,0]-d["a"][:,1]
    y = d["c"][:,0]-d["c"][:,1]
    pred = np.full((len(ARMS), len(ix)), np.nan)
    pred[0] = 0.
    raw = np.full((len(MODELS), len(ix), 2), np.nan)
    mapped = np.full_like(raw, np.nan)
    folds, logs, states = [], [], []
    for f in range(FOLDS):
        tr, te = np.flatnonzero(ix//16 != f), np.flatnonzero(ix//16 == f)
        assert len(tr) and len(te) and not set(ix[tr]) & set(ix[te])
        slope = _slope(x[tr],y[tr],cold)
        pred[1,te] = x[te]@slope
        folds.append(dict(fold=f,train=tr.tolist(),test=te.tolist(),slope=slope.tolist()))
        models = (_independent(T,initial,d,f,tr,te,steps,guard) if cold else
                  _parallel(T,initial,d,f,tr,te,device,steps,guard))
        for j,(model,(p,curve,weights)) in enumerate(zip(MODELS,models,strict=True)):
            raw[j,te] = p
            risk = _risk(p,cold) if model in GAP_MODELS else p
            mapped[j,te] = risk
            pred[j+2,te] = risk[:,0]-risk[:,1]
            assert np.isfinite(weights).all() and np.isfinite(curve).all()
            logs.append(curve.tolist())
            states.append(weights.tolist())
    assert np.isfinite(pred).all() and np.isfinite(mapped).all() and np.isfinite(raw).all()
    return dict(prediction=pred.tolist(), endpoints=mapped.tolist(), raw_endpoints=raw.tolist(),
                folds=folds, loss=logs, final=states)


def _selectors(ix, axes):
    side = np.asarray(SIDES)[ix%4//2]
    time = np.asarray(TIMES)[ix%8//4]
    masks = {"all": np.ones(len(ix),bool)}
    for values, labels in ((side,SIDES),(time,TIMES),(axes,AXES)):
        masks.update({k:values==k for k in labels})
    for a,b in ((SIDES,AXES),(TIMES,AXES),(TIMES,SIDES)):
        masks.update({j+"_"+k:masks[j]&masks[k] for j in a for k in b})
    for t in TIMES:
        for s in SIDES:
            for a in AXES:
                masks[t+"_"+s+"_"+a] = masks[t]&masks[s]&masks[a]
    return masks


def _resamples(ix, cold):
    # Keep all 96 planned starts in the sample frame. Unobserved opportunities
    # contribute no numerator and no measured pair, including on resampling.
    rng = np.random.default_rng(SEED)
    strata = [np.array([i for i in range(96) if i%8//2==k]) for k in range(4)]
    bs = np.hstack([rng.choice(x,(10000,24)) for x in strata])
    n = np.bincount(ix,minlength=96)
    if cold:
        sizes = n[bs].sum(1)
        def sample(change):
            sums = np.array([math.fsum(change[ix==i]) for i in range(96)])
            return sums[bs].sum(1)
    else:
        weights = np.zeros((len(bs),96), dtype=np.int32)
        np.add.at(weights,(np.arange(len(bs))[:,None],bs),1)
        sizes = weights@n
        def sample(change):
            return weights@np.bincount(ix,weights=change,minlength=96)
    assert (sizes>0).all()
    def band(change):
        return np.percentile(sample(change)/sizes,[2.5,97.5]).tolist()
    return band


def _stats(d, prediction, cold):
    ix = d["ix"]
    all_ix = np.repeat(np.arange(96), 2)
    original = _selectors(all_ix, np.tile(AXES,96))
    observed = _selectors(ix,d["axis"])
    missing = sorted(set(range(96))-set(ix.tolist()))
    coverage = dict(roots=96, observed_roots=96-len(missing), missing_opportunity_ids=missing,
                    possible_pairs=192, observed_pairs=len(ix), by={})
    for k, mask in observed.items():
        coverage["by"][k] = dict(planned_roots=len(np.unique(all_ix[original[k]])),
                                 observed_roots=len(np.unique(ix[mask])),
                                 planned_pairs=int(original[k].sum()), observed_pairs=int(mask.sum()))
    delta = d["c"][:,0]-d["c"][:,1]
    eligible = np.abs(delta)>=.01
    band = _resamples(ix,cold)
    p = np.asarray(prediction)
    metrics = {}
    history_error = (p[ARMS.index("history")]-delta)**2
    for name, pred in zip(ARMS,p,strict=True):
        error = (pred-delta)**2
        def group(mask):
            n = int(mask.sum())
            valid = eligible&mask
            if cold:
                square = math.fsum((float(pred[k])-float(delta[k]))**2 for k in np.flatnonzero(mask))
                right = sum(int(abs(pred[k])>TIE and pred[k]*delta[k]>0.) for k in np.flatnonzero(valid))
            else:
                square = float(error[mask].sum())
                right = int((valid & (np.sign(pred)==np.sign(delta)) & (np.abs(pred)>TIE)).sum())
            return dict(n=n, rmse=math.sqrt(square/n) if n else None,
                        direction=dict(n=int(valid.sum()),correct=right,
                                       tied=int((valid & (np.abs(pred)<=TIE)).sum())))
        metrics[name] = dict(**group(observed["all"]),
                            by={k:group(v) for k,v in observed.items() if k!="all"},
                            mse_change_vs_zero=band(error-delta**2),
                            mse_change_vs_history=band(error-history_error))
    h = metrics["clearance"]
    gate = dict(error=h["rmse"] < .9*metrics["zero"]["rmse"],
                mse_ci_zero=h["mse_change_vs_zero"][1]<0,
                mse_ci_history=h["mse_change_vs_history"][1]<0)
    for name in ("pooled","history","absolute","current","shuffle"):
        gate["beats_"+name] = h["rmse"]<metrics[name]["rmse"]
    for k in (*SIDES,*AXES):
        row = h["by"][k]
        dr = row["direction"]
        gate[k+"_direction"] = dr["n"]>=8 and 4*dr["correct"]>=3*dr["n"]
        gate[k+"_stable"] = row["n"]>0 and row["rmse"]<=metrics["zero"]["by"][k]["rmse"]
    return dict(metrics=metrics,gate=gate,passed=all(gate.values()),coverage=coverage)


def analyze(rows,state,guard=lambda:None,device="cpu",cold=False):
    """Analyze preauthorized T988 pairs. No drop, tuning or model selection."""
    import torch as T
    guard()
    assert device in ("cpu","cuda","cuda:0") and (not cold or device=="cpu")
    assert not device.startswith("cuda") or os.getenv("CUBLAS_WORKSPACE_CONFIG")==":4096:8"
    assert _sha(state)==STATE
    T.set_num_threads(1)
    T.use_deterministic_algorithms(True)
    data = _prepare(rows,cold)
    result = _fit(T,old._initial(state),data,device,STEPS,guard,cold)
    guard()
    assert _sha(state)==STATE
    return dict(**_stats(data,result["prediction"],cold),**result,
                arms=list(ARMS),models=list(MODELS),actor_sha=STATE,
                order=[[str(r["key"]),r["time"],r["side"],r["axis"]] for r in rows],
                predictors=len(MODELS)*FOLDS,updates=STEPS*len(MODELS)*FOLDS,
                linear_solves=FOLDS,discarded=bool(cold),actor_updates=0,physical=0,device=device)


def compare(a,b):
    """Assert full CPU reconstruction of the source and mapped predictions."""
    assert not a["discarded"] and b["discarded"] and b["device"]=="cpu"
    for k in ("arms","models","order","coverage","actor_sha","predictors","updates",
              "linear_solves","actor_updates","physical","gate","passed"):
        assert a[k]==b[k],k
    assert a["arms"]==list(ARMS) and a["models"]==list(MODELS)
    assert a["updates"]==1920 and a["predictors"]==30 and a["linear_solves"]==6
    assert a["actor_updates"]==a["physical"]==0
    errors = {}
    def check(k,x,y):
        x,y = np.asarray(x),np.asarray(y)
        assert x.shape==y.shape and np.isfinite(x).all() and np.isfinite(y).all()
        worst = float(np.abs(x-y).max())
        assert worst<=TOL,(k,worst)
        errors[k] = max(worst,errors.get(k,0.))
    assert len(a["folds"])==len(b["folds"])==6
    for u,v in zip(a["folds"],b["folds"],strict=True):
        for k in ("fold","train","test"):
            assert u[k]==v[k]
        check("slope",u["slope"],v["slope"])
    n = len(a["order"])
    for k,shape in (("prediction",(7,n)),("endpoints",(5,n,2)),("raw_endpoints",(5,n,2)),
                    ("loss",(30,64)),("final",(30,7361))):
        assert np.shape(a[k])==shape
        check(k,a[k],b[k])
    for m in ARMS:
        u,v = a["metrics"][m],b["metrics"][m]
        for k in ("mse_change_vs_zero","mse_change_vs_history"):
            check(k,u[k],v[k])
        assert u["by"].keys()==v["by"].keys()
        for x,y in [(u,v),*((u["by"][k],v["by"][k]) for k in u["by"])]:
            assert x["n"]==y["n"] and x["direction"]==y["direction"]
            if x["n"]:
                check("rmse",x["rmse"],y["rmse"])
            else:
                assert x["rmse"] is y["rmse"] is None
    def directions(v):
        z = np.asarray(v)
        return np.where(abs(z)<=TIE,0,np.sign(z))
    assert np.array_equal(directions(a["prediction"]),directions(b["prediction"]))
    return dict(max_abs=errors,maximum=max(errors.values()),tolerance=TOL,
                decisions_identical=True,predictions=7*n,updates=1920,
                parameter_values=30*7361,discarded=1920,actor_updates=0)


def synthetic():
    """Only generated pairs. Test both implementations with five two-step copies."""
    import torch as T
    T.set_num_threads(1)
    rng = np.random.default_rng(SEED)
    fake = {k:rng.normal(size=shape)*.07 for k,shape in zip(old.KEYS,old.SHAPES,strict=True)}
    before, initial = _sha(fake), old._initial(fake)
    rows = []
    for i in range(96):
        if i in (14,37,94):
            continue
        time = TIMES[i%8//4]
        x = rng.uniform(-.5,.5,(6 if time=="early" else 8+i%4,120))
        x[:,:48] = rng.random((len(x),48))
        center = rng.uniform(-.5,.5,2)
        for j,axis in enumerate(AXES):
            a = np.stack([center,center])
            a[:,j] = rng.uniform(-1.,1.,2)
            gap = rng.uniform(0.,.18,2)
            if i%5==0:
                gap[0] = 0.
            if i%7==0:
                gap[1] = 1.
            rows.append(dict(key=f"L{i:02d}",side=SIDES[i%4//2],time=time,axis=axis,x=x,
                             a=a,gap=gap,cost=np.clip(1.-gap/.10,0.,1.)))
    d,ref = _prepare(rows,False),_prepare(rows,True)
    for v,w in zip(d["x"],ref["x"],strict=True):
        for name in MODELS:
            assert np.array_equal(v[name],w[name]) and np.array_equal(v[name][-1],v["history"][-1])
        assert np.array_equal(v["history"],v["clearance"]) and len(v["current"])==1
        assert np.array_equal(v["history"][:,48:],v["shuffle"][:,48:])
        assert np.array_equal(np.sort(v["shuffle"][:-1,:48],axis=0),
                              np.sort(v["history"][:-1,:48],axis=0))
    tr,te = np.flatnonzero(d["ix"]<8),np.flatnonzero((d["ix"]>=16)&(d["ix"]<24))
    assert not set(d["ix"][tr]) & set(d["ix"][te])
    main = _parallel(T,initial,d,1,tr,te,"cpu",2,lambda:None)
    audit = _independent(T,initial,ref,1,tr,te,2,lambda:None)
    worst = 0.
    for values,expected in zip(main,audit,strict=True):
        for u,v in zip(values,expected,strict=True):
            worst=max(worst,float(np.max(abs(u-v))))
        delta=values[2]-np.concatenate([v.ravel() for v in initial])
        assert all(np.linalg.norm(part)>0 for part in np.split(delta,[1920,6096]))
    assert worst<1.e-10 and _sha(fake)==before
    assert np.array_equal(_risk([[0.,.05],[.1,1.]],False),[[1.,.5],[0.,0.]])
    pred = np.zeros((len(ARMS),len(rows)))
    pred[ARMS.index("clearance")] = d["c"][:,0]-d["c"][:,1]
    a,b = _stats(d,pred,False),_stats(ref,pred,True)
    assert a["coverage"]==b["coverage"] and a["coverage"]["missing_opportunity_ids"]==[14,37,94]
    assert a["gate"]==b["gate"] and a["passed"] and b["passed"]
    for arm in ARMS:
        for k in ("mse_change_vs_zero","mse_change_vs_history"):
            np.testing.assert_allclose(a["metrics"][arm][k],b["metrics"][arm][k],atol=1.e-12,rtol=0.)
    pred[ARMS.index("history")]=pred[ARMS.index("clearance")]
    tied=_stats(d,pred,False)
    assert not tied["passed"] and not tied["gate"]["beats_history"] and not tied["gate"]["mse_ci_history"]
    return dict(synthetic_only=True,actor_updates=0,physical=0,auxiliary_steps=10,discarded_steps=10,
                max_abs=worst,matched_initialization=True,axis_pairs=True,history_controls=True,
                clearance_mapping=True,missing_opportunities_preserved=True,strict_tie_rejection=True)

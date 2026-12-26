"""Family-held-out T990 drive contrasts. No rollout, checkpoint or policy update.

The caller verifies the T990 receipts and support gate before invoking analyze.
Both arms in each family remain together in every fold and bootstrap draw.
"""
import math
import os
import numpy as np
import t986_memory as old

MODELS = ("history", "current", "shuffle", "repeat", "absolute")
ARMS = ("zero", "pooled", *MODELS)
AXES = ("drive",)
TEMPORAL = ("current", "shuffle", "repeat")
SIDES, TIMES = old.SIDES, ("early",)
STEPS, FOLDS, LR, TOL, TIE = old.STEPS, old.FOLDS, old.LR, old.TOL, old.TIE
STATE, _sha = old.STATE, old._sha
SEED = 991  # Bootstrap. Model initialization and scan permutations retain T986.


def _prepare(rows, cold):
    assert len(rows)==96
    actions, costs, prefixes, inputs = [], [], [], []
    for i, r in enumerate(rows):
        assert r["key"]==f"L{i:02d}" and r.get("family", i//2)==i//2
        assert r["axis"]=="drive" and r["time"]=="early" and r["side"]==SIDES[i%2]
        a, c = (np.asarray(r[k],dtype=np.float64) for k in ("a","cost"))
        assert a.shape==(2,2) and c.shape==(2,)
        assert (abs(a)<=1).all() and (c>=0).all() and (c<=1).all()
        assert a[0,0]<a[1,0] and a[0,1]==a[1,1]
        assert math.isfinite(r["prefix_min"])
        x = old._packet(r["x"])
        assert x.shape==(6,59)
        controls = old._variants(x,i,"early",cold)
        repeat = x.copy()
        if cold:
            for frame in range(5):
                repeat[frame,:48] = x[5,:48]
        else:
            repeat[:-1,:48] = repeat[-1:,:48]
        inputs.append(dict(history=x, current=controls["current"], shuffle=controls["shuffle"],
                           repeat=repeat, absolute=x))
        actions.append(a)
        costs.append(c)
        prefixes.append(r["prefix_min"])
    return dict(ix=np.arange(96), a=np.stack(actions), c=np.stack(costs),
                prefix=np.asarray(prefixes), x=inputs)


def _parallel(T, initial, d, fold, tr, te, device, steps, guard):
    data = (None, None, None, d["a"], d["c"], d["x"])
    slots = [(fold,model,tr,te) for model in MODELS]
    yield from old._parallel(T, initial, data, slots, device, steps, guard)


def _independent(T, initial, d, fold, tr, te, steps, guard):
    data = (None, None, None, d["a"], d["c"], d["x"])
    for model in MODELS:
        yield old._independent(T, initial, data, (fold,model,tr,te), steps, guard)


def _fold(ix, f):
    held = (ix//2)%FOLDS == f
    tr, te = np.flatnonzero(~held), np.flatnonzero(held)
    assert (len(tr),len(te))==(80,16) and not set(ix[tr]//2) & set(ix[te]//2)
    return tr, te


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
        tr, te = _fold(ix, f)
        slope = _slope(x[tr],y[tr],cold)
        pred[1,te] = x[te]@slope
        folds.append(dict(fold=f,train=tr.tolist(),test=te.tolist(),slope=slope.tolist()))
        models = (_independent(T,initial,d,f,tr,te,steps,guard) if cold else
                  _parallel(T,initial,d,f,tr,te,device,steps,guard))
        for j,(model,(p,curve,weights)) in enumerate(zip(MODELS,models,strict=True)):
            raw[j,te] = p
            risk = p
            mapped[j,te] = risk
            pred[j+2,te] = risk[:,0]-risk[:,1]
            assert np.isfinite(weights).all() and np.isfinite(curve).all()
            logs.append(curve.tolist())
            states.append(weights.tolist())
    assert np.isfinite(pred).all() and np.isfinite(mapped).all() and np.isfinite(raw).all()
    return dict(prediction=pred.tolist(), endpoints=mapped.tolist(), raw_endpoints=raw.tolist(),
                folds=folds, loss=logs, final=states)


def _resamples(cold):
    draws = np.random.default_rng(SEED).choice(48,(10000,48))
    if cold:
        def means(change):
            totals = np.array([math.fsum(change[2*i:2*i+2]) for i in range(48)])
            return totals[draws].sum(1)/96
    else:
        weights = np.zeros((len(draws),48),dtype=np.int32)
        np.add.at(weights,(np.arange(len(draws))[:,None],draws),1)
        def means(change):
            return weights@change.reshape(48,2).sum(1)/96
    def band(change):
        return np.percentile(means(change),[2.5,97.5]).tolist()
    return band


def _stats(d, prediction, cold):
    ix = d["ix"]
    delta = d["c"][:,0]-d["c"][:,1]
    valid = (d["prefix"]>=.05) & (np.abs(delta)>=.01)
    masks = {"all":np.ones(96,bool), "front":ix%2==0, "rear":ix%2==1}
    if cold:
        reverse = [i for i in range(48) if valid[2*i] and valid[2*i+1]
                   and delta[2*i]*delta[2*i+1]<0]
    else:
        reverse = np.flatnonzero(valid.reshape(48,2).all(1) &
                                 (np.sign(delta[::2])!=np.sign(delta[1::2]))).tolist()
    coverage = dict(roots=96, observed_roots=96, missing_opportunity_ids=[],
                    possible_pairs=96, observed_pairs=96, families=48,
                    valid_prefixes=int((d["prefix"]>=.05).sum()), active=int(valid.sum()),
                    reverse_families=reverse)
    band = _resamples(cold)
    p = np.asarray(prediction)
    assert p.shape==(7,96) and np.isfinite(p).all() and (p[0]==0).all()
    metrics = {}
    history_error = (p[ARMS.index("history")]-delta)**2
    for name, pred in zip(ARMS,p,strict=True):
        error = (pred-delta)**2
        correct = (np.abs(pred)>TIE) & (np.sign(pred)==np.sign(delta))
        def group(mask):
            n = int(mask.sum())
            eligible = valid&mask
            if cold:
                square = math.fsum((float(pred[k])-float(delta[k]))**2 for k in np.flatnonzero(mask))
                right = sum(int(abs(pred[k])>TIE and pred[k]*delta[k]>0.) for k in np.flatnonzero(eligible))
            else:
                square = float(error[mask].sum())
                right = int((eligible & correct).sum())
            return dict(n=n, rmse=math.sqrt(square/n),
                        direction=dict(n=int(eligible.sum()),correct=right,
                                       tied=int((eligible & (np.abs(pred)<=TIE)).sum())))
        if cold:
            both = [i for i in reverse if all(abs(pred[j])>TIE and pred[j]*delta[j]>0.
                                               for j in (2*i,2*i+1))]
        else:
            both = [i for i in reverse if correct.reshape(48,2)[i].all()]
        metrics[name] = dict(**group(masks["all"]),
                             by={k:group(masks[k]) for k in SIDES},
                             reverse=dict(n=len(reverse),correct=len(both),families=both),
                             mse_change_vs_zero=band(error-delta**2),
                             mse_change_vs_history=band(error-history_error),
                             history_minus_model=band(history_error-error))
    h = metrics["history"]
    gate = dict(error=h["rmse"] < .9*metrics["zero"]["rmse"],
                reverse_support=len(reverse)>=8,
                reverse_accuracy=3*h["reverse"]["correct"]>=2*len(reverse))
    for name in ("pooled",*TEMPORAL,"absolute"):
        gate["beats_"+name] = h["rmse"]<metrics[name]["rmse"]
    for name in ("zero",*TEMPORAL):
        gate["mse_ci_"+name] = metrics[name]["history_minus_model"][1]<0
    for name in TEMPORAL:
        gate["reverse_vs_"+name] = h["reverse"]["correct"]>metrics[name]["reverse"]["correct"]
    for k in SIDES:
        row = h["by"][k]
        dr = row["direction"]
        gate[k+"_direction"] = dr["n"]>=8 and 4*dr["correct"]>=3*dr["n"]
        gate[k+"_stable"] = row["rmse"]<=metrics["zero"]["by"][k]["rmse"]
    return dict(metrics=metrics,gate=gate,passed=all(gate.values()),coverage=coverage)


def analyze(rows,state,guard=lambda:None,device="cpu",cold=False):
    """Analyze preauthorized T990 pairs. No drop, tuning or model selection."""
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
        assert u["reverse"]==v["reverse"]
        for k in ("mse_change_vs_zero","mse_change_vs_history","history_minus_model"):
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
    from t991_synthetic import check
    return check()

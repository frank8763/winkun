"""Family-held-out T997 drive contrasts. No rollout, checkpoint or policy update.

The caller verifies the T997 receipts and support gate before invoking analyze.
All four variants in each family remain together in every fold and bootstrap draw.
"""
import math
import os
import numpy as np
import t986_memory as old

MODELS = ("history", "current", "shuffle", "repeat", "state", "absolute")
ARMS = ("zero", "pooled", *MODELS)
AXES = ("drive",)
TEMPORAL = ("current", "shuffle", "repeat")
SIDES, TIMES = ("SS","SF","FS","FF"), ("early",)
STEPS, FOLDS, LR, TOL, TIE = old.STEPS, old.FOLDS, old.LR, old.TOL, old.TIE
STATE, _sha = old.STATE, old._sha
SEED = 998  # Bootstrap. Model initialization and scan permutations retain T986.


def _prepare(rows, cold):
    assert len(rows)==192
    actions, costs, prefixes, inputs = [], [], [], []
    for i, r in enumerate(rows):
        assert r["key"]==f"L{i:02d}" and r.get("family", i//4)==i//4
        assert r["axis"]=="drive" and r["time"]=="early" and r["side"]==SIDES[i%4]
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
                           repeat=repeat, state=x, absolute=x))
        actions.append(a)
        costs.append(c)
        prefixes.append(r["prefix_min"])
    return dict(ix=np.arange(192), a=np.stack(actions), c=np.stack(costs),
                prefix=np.asarray(prefixes), x=inputs)



EDGES = ((0,2),(1,3),(0,1),(2,3))


def _edge_loss(T, residual):
    """Mean squared level error plus mean squared within-edge half-change error."""
    a,b,c,d=residual.reshape(*residual.shape[:-1],-1,4).unbind(-1)
    changes=T.stack((c-a,d-b,b-a,d-c),dim=-1)*.5
    return .25*(residual.square().mean(-1)+changes.square().mean((-2,-1)))


def _audit_loss(T, residual):
    """Independent orthogonal decomposition over complete quartets."""
    x=residual.reshape(-1,4)
    basis=x.new_tensor([[1,1,1,1],[-1,-1,1,1],[-1,1,-1,1],[1,-1,-1,1]])
    moments=x@basis.T/4
    return (moments.square()@x.new_tensor([1.,1.5,1.5,2.])).mean()/4


def _whole(indices):
    families = indices.reshape(-1,4)
    assert np.array_equal(families,4*(families[:,:1]//4)+np.arange(4))
    return set(families[:,0]//4)


def _forward(T, params, batch):
    w, b, wi, wh, bi, bh, f, g, u, v = params
    x, alive, a, _ = batch
    groups, n, length, _ = x.shape
    def linear(values, weight, bias):
        return T.bmm(values, weight.transpose(1, 2))+bias[:, None]
    encoded = T.tanh(linear(x.flatten(1, 2), w, b))
    ih = linear(encoded, wi, bi).reshape(groups, n, length, 72)
    h = x.new_zeros((groups, n, 24))
    history = []
    for k in range(length):
        ir, iz, inn = ih[:, :, k].chunk(3, -1)
        hr, hz, hn = linear(h, wh, bh).chunk(3, -1)
        reset, update = (ir+hr).sigmoid(), (iz+hz).sigmoid()
        proposal = T.tanh(inn+reset*hn)
        h = T.where(alive[:, :, k, None], proposal+update*(h-proposal), h)
        history.append(h)
    # All arms except current have six packets. The current-only path is right padded.
    assert groups==len(MODELS) and length==6
    # With only one packet the two masked states are identical.
    rate=(h-history[3])/.4
    state_mask=T.tensor([name=="state" for name in MODELS],device=h.device)
    interaction=T.where(state_mask[:,None,None],h,rate)[:,:,None,:]
    hs = h[:, :, None].expand(-1, -1, 2, -1)
    drive, steer = a.chunk(2, -1)
    features = T.cat((hs, a, interaction*drive, hs*steer, drive**2, drive*steer, steer**2), -1)
    hidden = T.tanh(linear(features.flatten(1, 2), f, g))
    return linear(hidden, u, v).sigmoid().view(groups, n, 2)


def _parallel(T, initial, d, fold, tr, te, device, steps, guard):
    assert not _whole(tr)&_whole(te)
    data = (None, None, None, d["a"], d["c"], d["x"])
    train = old._pack(T,data,[(name,tr) for name in MODELS],device)
    test = old._pack(T,data,[(name,te) for name in MODELS],device)
    weights = [T.tensor(np.stack([x]*len(MODELS)),device=device,requires_grad=True) for x in initial]
    opt = T.optim.Adam(weights,lr=LR,foreach=False,fused=False)
    curves = []
    for _ in range(steps):
        guard()
        opt.zero_grad(set_to_none=True)
        err = _forward(T,weights,train)-train[-1]
        residual = err[:,:,0]-err[:,:,1]
        assert MODELS[-2:]==("state","absolute")
        loss = T.cat((_edge_loss(T,residual[:-1]),err[-1].square().mean().reshape(1)))
        curves.append(loss.detach())
        loss.sum().backward()
        opt.step()
    with T.no_grad():
        endpoints = _forward(T,weights,test).cpu().numpy()
        curves = T.stack(curves,dim=1).cpu().numpy()
        final = T.cat([w.flatten(1) for w in weights],dim=1).cpu().numpy()
    for j in range(len(MODELS)):
        yield endpoints[j],curves[j],final[j]


def _independent(T, initial, d, fold, tr, te, steps, guard):
    assert not _whole(tr)&_whole(te)
    data = (None, None, None, d["a"], d["c"], d["x"])
    for model in MODELS:
        yield _single_cpu(T, initial, data, (fold,model,tr,te), steps, guard)


def _single_cpu(T, initial, data, slot, steps, guard):
    """One CPU model; GRUCell and explicit bias-corrected Adam recurrence."""
    _, _, _, actions, costs, inputs = data
    _, m, tr, te = slot
    with T.random.fork_rng(devices=[]):
        modules = (T.nn.Linear(59,32), T.nn.GRUCell(32,24),
                   T.nn.Linear(77,16), T.nn.Linear(16,1))
    weights = [p for mod in modules for p in mod.double().parameters()]
    with T.no_grad():
        for p, value in zip(weights, initial, strict=True):
            p.copy_(T.from_numpy(value))
    enc, cell, hidden, out = modules
    def select(ix):
        seq = [T.from_numpy(inputs[i][m]) for i in ix]
        lens = T.tensor([len(v) for v in seq])
        return T.nn.utils.rnn.pad_sequence(seq), lens, T.from_numpy(actions[ix])
    def run(batch):
        x, lens, act = batch
        h, history = None, []
        for packet in x:
            h = cell(enc(packet).tanh(), h)
            history.append(h)
        h = T.stack(history)[lens-1, T.arange(len(lens))]
        # Independent CPU path uses one model at a time, without group masks.
        assert len(history)==(1 if m=="current" else 6)
        if m=="state":
            feature=h
        elif m=="current":
            feature=T.zeros_like(h)
        else:
            feature=2.5*(history[5]-history[3])
        def branch(a):
            x1, x2 = a.T
            products = T.stack((x1*x1, x1*x2, x2*x2), 1)
            z = T.column_stack([h, a, feature*x1[:,None], h*x2[:,None], products])
            return out(hidden(z).tanh()).sigmoid().flatten()
        return T.stack([branch(a) for a in act.unbind(1)], 1)
    train, test = select(tr), select(te)
    y = T.from_numpy(costs[tr])
    first, second = ([T.zeros_like(p) for p in weights] for _ in range(2))
    curve = []
    for step in range(1, steps+1):
        guard()
        pred = run(train)
        if m == "absolute":
            loss = T.nn.functional.mse_loss(pred, y)
        else:
            residual = (pred[:,0]-pred[:,1])-(y[:,0]-y[:,1])
            loss = _audit_loss(T,residual)
        curve.append(loss.item())
        gradients = T.autograd.grad(loss, weights)
        with T.no_grad():
            for p, a, b, g in zip(weights, first, second, gradients, strict=True):
                a.mul_(.9).add_(g, alpha=.1)
                b.mul_(.999).addcmul_(g, g, value=.001)
                p.sub_(LR*(a/(1-.9**step))/((b/(1-.999**step)).sqrt()+1.e-8))
    with T.no_grad():
        return run(test).numpy(), np.asarray(curve), T.cat([p.flatten() for p in weights]).numpy()


def _fold(ix, f):
    held = (ix//4)%FOLDS == f
    tr, te = np.flatnonzero(~held), np.flatnonzero(held)
    assert (len(tr),len(te))==(160,32) and not set(ix[tr]//4) & set(ix[te]//4)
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
            totals = np.array([math.fsum(change[4*i:4*i+4]) for i in range(48)])
            return totals[draws].sum(1)/192
    else:
        weights = np.zeros((len(draws),48),dtype=np.int32)
        np.add.at(weights,(np.arange(len(draws))[:,None],draws),1)
        def means(change):
            return weights@change.reshape(48,4).sum(1)/192
    def band(change):
        return np.percentile(means(change),[2.5,97.5]).tolist()
    return band



def _edges(delta, valid, cold):
    if cold:
        groups = ([],[])
        for f in range(48):
            for edge,(a,b) in enumerate(EDGES):
                j,k=4*f+a,4*f+b
                if valid[j] and valid[k]:
                    groups[int(delta[j]*delta[k]>0)].append(4*f+edge)
        return groups
    rel = np.asarray(EDGES)
    values = delta.reshape(48,4)[:,rel]
    ok = valid.reshape(48,4)[:,rel].all(2)
    return tuple(np.flatnonzero(ok & (np.sign(values[:,:,0])*np.sign(values[:,:,1])==s)).tolist()
                 for s in (-1,1))


def _stats(d, prediction, cold):
    ix = d["ix"]
    delta = d["c"][:,0]-d["c"][:,1]
    valid = (d["prefix"]>=.05) & (np.abs(delta)>=.01)
    masks = {s:ix%4==i for i,s in enumerate(SIDES)}
    reverse,same = _edges(delta,valid,cold)
    families = sorted({e//4 for e in reverse})
    coverage = dict(roots=192, observed_roots=192, missing_opportunity_ids=[],
                    possible_pairs=192, observed_pairs=192, families=48,
                    valid_prefixes=int((d["prefix"]>=.05).sum()), active=int(valid.sum()),
                    reverse_edges=reverse, same_edges=same, reverse_families=families)
    band = _resamples(cold)
    p = np.asarray(prediction)
    assert p.shape==(8,192) and np.isfinite(p).all() and (p[0]==0).all()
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
        def paired(edges):
            if cold:
                hits = []
                for i in edges:
                    f,e = divmod(i,4)
                    ends = [4*f+j for j in EDGES[e]]
                    if all(abs(pred[j])>TIE and pred[j]*delta[j]>0. for j in ends):
                        hits.append(i)
            else:
                both = correct.reshape(48,4)[:,np.asarray(EDGES)].all(-1).ravel()
                hits = [i for i in edges if both[i]]
            return dict(n=len(edges),correct=len(hits),edges=hits)
        metrics[name] = dict(**group(np.ones(192,bool)),by={k:group(masks[k]) for k in SIDES},
                             reverse=paired(reverse), same=paired(same),
                             mse_change_vs_zero=band(error-delta**2),
                             mse_change_vs_history=band(error-history_error),
                             history_minus_model=band(history_error-error))
    h = metrics["history"]
    gate = dict(error=h["rmse"] < .9*metrics["zero"]["rmse"],
                reverse_support=len(families)>=8,
                reverse_accuracy=3*h["reverse"]["correct"]>=2*len(reverse),
                same_vs_state=h["same"]["correct"]>=metrics["state"]["same"]["correct"])
    for name in ("pooled",*TEMPORAL,"state","absolute"):
        gate["beats_"+name] = h["rmse"]<metrics[name]["rmse"]
    for name in ("zero",*TEMPORAL,"state"):
        gate["mse_ci_"+name] = metrics[name]["history_minus_model"][1]<0
    for name in (*TEMPORAL,"state"):
        gate["reverse_vs_"+name] = h["reverse"]["correct"]>metrics[name]["reverse"]["correct"]
    for k in SIDES:
        row = h["by"][k]
        dr = row["direction"]
        gate[k+"_direction"] = dr["n"]>=8 and 4*dr["correct"]>=3*dr["n"]
        gate[k+"_stable"] = row["rmse"]<=metrics["zero"]["by"][k]["rmse"]
    return dict(metrics=metrics,gate=gate,passed=all(gate.values()),coverage=coverage)


def analyze(rows,state,guard=lambda:None,device="cpu",cold=False):
    """Analyze preauthorized T997 pairs. No drop, tuning or model selection."""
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
    stats = _stats(data,result["prediction"],cold)
    from t998_safety import classify
    extra,criteria = classify(rows,result["prediction"],stats["coverage"],cold)
    stats["gate"].update(criteria)
    stats["passed"] = all(stats["gate"].values())
    return dict(**stats,**result,safety=extra,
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
    assert a["updates"]==2304 and a["predictors"]==36 and a["linear_solves"]==6
    assert a["actor_updates"]==a["physical"]==0
    for model in ARMS:
        left,right=a['safety'][model],b['safety'][model]
        for k in left:
            if k=='rms_ratio': assert abs(left[k]-right[k])<1.e-12
            else: assert left[k]==right[k]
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
    for k,shape in (("prediction",(8,n)),("endpoints",(6,n,2)),("raw_endpoints",(6,n,2)),
                    ("loss",(36,64)),("final",(36,7361))):
        assert np.shape(a[k])==shape
        check(k,a[k],b[k])
    for m in ARMS:
        u,v = a["metrics"][m],b["metrics"][m]
        assert u["reverse"]==v["reverse"] and u["same"]==v["same"]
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
                decisions_identical=True,predictions=8*n,updates=2304,
                parameter_values=36*7361,discarded=2304,actor_updates=0)


def synthetic():
    from t998_synthetic import check
    return check()

"""T986. Cross-fitted training-only memory heads. Never update or export a policy.

Input x is the causal prefix, including the decision packet. Use either raw
120-vectors or packed [1 - normalized range, vehicle, goal, previous command].
Each row represents one measured pair. Missing opportunities are never imputed.
The caller owns the resource lease, registration, report and process boundaries.
"""
import hashlib
import math
import os
import re
from pathlib import Path

import numpy as np

MODELS = ("current", "history", "shuffle", "extrema", "absolute")
ARMS = ("zero", "pooled", *MODELS)
SIDES = ("front", "rear")
TIMES = ("early", "late")
STEPS, FOLDS, LR, SEED = 64, 6, .002, 986
TOL, TIE = 1.e-7, 1.e-12
KEYS = ("encoder.0.weight", "encoder.0.bias", "memory.weight_ih",
        "memory.weight_hh", "memory.bias_ih", "memory.bias_hh")
SHAPES = ((32, 59), (32,), (72, 32), (72, 24), (72,), (72,))
STATE = "851888b5d0ea558f09f7575a4ce032de5c8906a3a9170e8e45e8725a0826dbd9"


def _sha(state):
    h = hashlib.sha256()
    for k, x in sorted(state.items()):
        h.update(k.encode())
        h.update(np.asarray(x, dtype="<f8").tobytes())
    return h.hexdigest()


def _initial(state):
    arrays = [np.asarray(state[k], dtype=np.float64) for k in KEYS]
    assert tuple(x.shape for x in arrays) == SHAPES
    rng = np.random.default_rng(SEED)
    for size, shape in [(77, (16, 77)), (77, (16,)), (16, (1, 16)), (16, (1,))]:
        arrays.append(rng.uniform(-size**-.5, size**-.5, shape))
    assert sum(v.size for v in arrays) == 7361
    return arrays


def _packet(x):
    x = np.asarray(x, dtype=np.float64)
    assert x.ndim == 2 and 1 <= len(x) <= 84 and x.shape[1] in (59, 120)
    if x.shape[1] == 120:
        x = np.concatenate((1.-x[:, :48], x[:, 48:57], x[:, 117:119]), axis=1)
    assert np.isfinite(x).all()
    return x.copy()


def _variants(x, i, time, cold):
    # Counterfactual changes only to earlier laser packets. The permutation is
    # drawn independently of all labels and identical in every training fold.
    y, z = x.copy(), x.copy()
    p = np.random.default_rng(SEED*1000+2*i+int(time == "late")).permutation(len(x)-1)
    if len(p) > 1 and np.array_equal(p, np.arange(len(p))):
        p = np.roll(p, 1)
    if len(p):
        if cold:
            for j, k in enumerate(p):
                y[j, :48] = x[k, :48]
            for b in range(48):
                z[:-1, b] = max(x[:-1, b])
        else:
            y[:-1, :48] = x[p, :48]
            z[:-1, :48] = x[:-1, :48].max(axis=0)
    return dict(current=x[-1:], history=x, shuffle=y, extrema=z, absolute=x)


def _prepare(rows, cold):
    keys, when, sides, actions, costs, inputs = [], [], [], [], [], []
    groups, families = {}, {}
    for r in rows:
        key, t, side = str(r["key"]), r["time"], r["side"]
        match = re.fullmatch(r"[A-Za-z_-]*(\d+)", key)
        assert match and t in TIMES and side in SIDES
        i = int(match[1])
        assert 0 <= i < 96 and groups.setdefault(i, (key, side)) == (key, side)
        assert families.setdefault(r.get("family", key), i//16) == i//16
        a, c = (np.asarray(r[n], dtype=np.float64) for n in ("a", "cost"))
        assert a.shape == (2, 2) and c.shape == (2,)
        assert (abs(a) <= 1).all() and (c >= 0).all() and (c <= 1).all()
        x = _packet(r["x"])
        assert (t == "early" and len(x) == 6) or (t == "late" and len(x) > 6)
        keys.append(i)
        when.append(t)
        sides.append(side)
        actions.append(a)
        costs.append(c)
        inputs.append(_variants(x, i, t, cold))
    assert len(set(zip(keys, when))) == len(rows)
    assert sorted(i for i,t in zip(keys,when) if t == "early") == list(range(96))
    assert sum(group[1] == "front" for group in groups.values()) == 48
    return (np.array(keys), np.array(when), np.array(sides),
            np.stack(actions), np.stack(costs), inputs)


def _pack(T, data, specs, device):
    _, _, _, actions, costs, inputs = data
    n = max(len(idx) for _, idx in specs)
    length = max(len(inputs[i][m]) for m, idx in specs for i in idx)
    x = np.zeros((len(specs), n, length, 59))
    mask = np.zeros((len(specs), n, length), bool)
    a = np.zeros((len(specs), n, 2, 2))
    c = np.zeros((len(specs), n, 2))
    for b, (name, idx) in enumerate(specs):
        for k, i in enumerate(idx):
            h = inputs[i][name]
            x[b, k, :len(h)], mask[b, k, :len(h)] = h, True
        a[b, :len(idx)], c[b, :len(idx)] = actions[idx], costs[idx]
    return tuple(T.as_tensor(v, device=device) for v in (x, mask, a, c))


def _forward(T, params, batch):
    w, b, wi, wh, bi, bh, f, g, u, v = params
    x, alive, a, _ = batch
    groups, n, length, _ = x.shape
    def linear(values, weight, bias):
        return T.bmm(values, weight.transpose(1, 2))+bias[:, None]
    encoded = T.tanh(linear(x.flatten(1, 2), w, b))
    ih = linear(encoded, wi, bi).reshape(groups, n, length, 72)
    h = x.new_zeros((groups, n, 24))
    for k in range(length):
        ir, iz, inn = ih[:, :, k].chunk(3, -1)
        hr, hz, hn = linear(h, wh, bh).chunk(3, -1)
        reset, update = (ir+hr).sigmoid(), (iz+hz).sigmoid()
        proposal = T.tanh(inn+reset*hn)
        h = T.where(alive[:, :, k, None], proposal+update*(h-proposal), h)
    hs = h[:, :, None].expand(-1, -1, 2, -1)
    drive, steer = a.chunk(2, -1)
    features = T.cat((hs, a, hs*drive, hs*steer, drive**2, drive*steer, steer**2), -1)
    hidden = T.tanh(linear(features.flatten(1, 2), f, g))
    return linear(hidden, u, v).sigmoid().view(groups, n, 2)


def _parallel(T, initial, data, slots, device, steps, guard):
    """Independent batched networks. Padding has no effect on lengths or loss."""
    train = _pack(T, data, [(m, tr) for _,m,tr,_ in slots], device)
    test = _pack(T, data, [(m, te) for _,m,_,te in slots], device)
    weights = [T.tensor(np.stack([x]*len(slots)), device=device, requires_grad=True)
               for x in initial]
    absolute = T.tensor([m == "absolute" for _,m,_,_ in slots], device=device)[:, None]
    real = train[1].any(dim=-1)
    opt = T.optim.Adam(weights, lr=LR, foreach=False, fused=False)
    curve = []
    for step in range(steps):
        guard()
        opt.zero_grad(set_to_none=True)
        e = _forward(T, weights, train)-train[-1]
        loss = T.where(absolute, e.square().mean(-1), .25*(e[:,:,0]-e[:,:,1])**2)
        value = (loss*real).sum(1)/real.sum(1)
        curve.append(value.detach())
        value.sum().backward()
        opt.step()
    with T.no_grad():
        predicted = _forward(T, weights, test).cpu().numpy()
        curves = T.stack(curve, dim=1).cpu().numpy()
        final = T.cat([w.flatten(1) for w in weights], dim=1).cpu().numpy()
    for i, (_, _, _, te) in enumerate(slots):
        yield predicted[i,:len(te)], curves[i], final[i]


def _independent(T, initial, data, slot, steps, guard):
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
        def branch(a):
            x1, x2 = a.T
            products = T.stack((x1*x1, x1*x2, x2*x2), 1)
            z = T.column_stack([h, a, h*x1[:,None], h*x2[:,None], products])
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
            loss = .25*T.nn.functional.mse_loss(pred[:,0]-pred[:,1], y[:,0]-y[:,1])
        curve.append(loss.item())
        gradients = T.autograd.grad(loss, weights)
        with T.no_grad():
            for p, a, b, g in zip(weights, first, second, gradients, strict=True):
                a.mul_(.9).add_(g, alpha=.1)
                b.mul_(.999).addcmul_(g, g, value=.001)
                p.sub_(LR*(a/(1-.9**step))/((b/(1-.999**step)).sqrt()+1.e-8))
    with T.no_grad():
        return run(test).numpy(), np.asarray(curve), T.cat([p.flatten() for p in weights]).numpy()


def _fit(T, initial, data, device, steps, guard, cold):
    ix, _, _, actions, costs, _ = data
    contrast = actions[:,0]-actions[:,1]
    truth = costs[:,0]-costs[:,1]
    predictions = np.full((len(ARMS),len(ix)), np.nan)
    predictions[0] = 0.
    endpoints = np.full((len(MODELS),len(ix),2), np.nan)
    slots, folds, logs, states = [], [], [], []
    for f in range(FOLDS):
        tr, te = np.flatnonzero(ix//16 != f), np.flatnonzero(ix//16 == f)
        assert not set(ix[tr]) & set(ix[te])
        if cold:
            p = np.array([[math.fsum(contrast[k,i]*contrast[k,j] for k in tr)
                           for j in range(2)] for i in range(2)])
            q = np.array([math.fsum(contrast[k,i]*truth[k] for k in tr) for i in range(2)])
            lo = np.linalg.cholesky(p+.1*np.eye(2))
            slope = np.linalg.solve(lo.T,np.linalg.solve(lo,q))
        else:
            x = contrast[tr]
            slope = np.linalg.solve(x.T@x+.1*np.eye(2), x.T@truth[tr])
        predictions[1,te] = contrast[te]@slope
        folds.append(dict(fold=f,train=tr.tolist(),test=te.tolist(),slope=slope.tolist()))
        slots.extend((f,m,tr,te) for m in MODELS)
    # Limit activation memory, including at the longest permitted prefix.
    chunk = 1 if cold else 5
    for offset in range(0,len(slots),chunk):
        group = slots[offset:offset+chunk]
        values = ([_independent(T, initial, data, group[0], steps, guard)] if cold
                  else _parallel(T, initial, data, group, device, steps, guard))
        for (f, m, _, te), (pair, curve, final) in zip(group, values, strict=True):
            j = MODELS.index(m)
            endpoints[j,te], predictions[j+2,te] = pair, pair[:,0]-pair[:,1]
            assert np.isfinite(final).all() and np.isfinite(curve).all()
            logs.append(curve.tolist())
            states.append(final.tolist())
    assert np.isfinite(predictions).all() and np.isfinite(endpoints).all()
    return dict(prediction=predictions.tolist(), endpoints=endpoints.tolist(), folds=folds,
                loss=logs, final=states)


def _stats(data, prediction, cold):
    ix, when, sides, _, costs, _ = data
    delta = costs[:,0]-costs[:,1]
    masks = {s: sides == s for s in SIDES}
    masks.update({t: when == t for t in TIMES})
    masks.update({t+"_"+s: (when == t) & (sides == s) for t in TIMES for s in SIDES})
    eligible = abs(delta) >= .01
    rng = np.random.default_rng(SEED)
    strata = [ix[masks[s] & masks["early"]] for s in SIDES]
    bs = np.hstack([rng.choice(np.sort(x), (10000, len(x))) for x in strata])
    # Resample complete starts in strata; all rows of the chosen start travel
    # together. Each observed pair carries one vote in the mean squared error.
    draws = np.zeros((len(bs),96), dtype=np.int32)
    if cold:
        for b,row in enumerate(bs):
            draws[b] = np.bincount(row, minlength=96)
    else:
        np.add.at(draws, (np.arange(len(bs))[:,None], bs), 1)
    sizes = draws @ np.bincount(ix,minlength=96)
    assert (sizes >= 96).all()
    metrics = {}
    for name, pred in zip(ARMS, np.asarray(prediction), strict=True):
        error = (pred-delta)**2
        correct = (np.sign(pred)==np.sign(delta)) & (abs(pred)>TIE)
        def group(select):
            n = int(select.sum())
            val = select & eligible
            if cold:
                square = math.fsum((float(pred[k])-float(delta[k]))**2 for k in np.flatnonzero(select))
                right = sum(int(abs(pred[k])>TIE and pred[k]*delta[k]>0) for k in np.flatnonzero(val))
            else:
                square = float(error[select].sum())
                right = int((val & correct).sum())
            return dict(n=n,rmse=math.sqrt(square/n) if n else None,
                        direction=dict(n=int(val.sum()), correct=right,
                                       tied=int((val & (abs(pred)<=TIE)).sum())))
        row = group(np.ones(len(ix),bool))
        change = error-delta**2
        if cold:
            sums = np.asarray([math.fsum(change[ix==k]) for k in range(96)])
            values = sums[bs].sum(1)/sizes
        else:
            sums = np.bincount(ix, weights=change, minlength=96)
            values = (draws @ sums)/sizes
        row.update(by={key:group(mask) for key,mask in masks.items()},
                   mse_change_vs_zero=np.percentile(values,[2.5,97.5]).tolist())
        metrics[name]=row
    h = metrics['history']
    gate = dict(error=h['rmse'] < .9*metrics['zero']['rmse'],
                mse_ci=h['mse_change_vs_zero'][1] < 0)
    for name in ('pooled','current','shuffle','extrema'):
        gate['beats_'+name] = h['rmse'] < metrics[name]['rmse']
    for group in ('front','rear','late_rear'):
        v = h['by'][group]
        d = v['direction']
        gate[group+'_direction'] = d['n']>=8 and 4*d['correct']>=3*d['n']
        gate[group+'_stable'] = v['n']>0 and v['rmse']<=metrics['zero']['by'][group]['rmse']
    return dict(metrics=metrics,gate=gate,passed=all(gate.values()))


def analyze(rows,state,guard=lambda:None,device='cpu',cold=False):
    """Return validation data and a decision; registration remains external.

    Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before importing torch on the GPU.
    Authorize this call only after the separately audited support gate passes.
    """
    import torch as T
    guard()
    assert device in ('cpu','cuda','cuda:0') and (not cold or device=='cpu')
    assert not device.startswith('cuda') or os.getenv("CUBLAS_WORKSPACE_CONFIG")==":4096:8"
    assert _sha(state)==STATE
    T.set_num_threads(1)
    T.use_deterministic_algorithms(True)
    initial = _initial(state)
    data = _prepare(rows,cold)
    result = _fit(T, initial, data, device, STEPS, guard, cold)
    guard()
    assert _sha(state)==STATE
    return dict(**_stats(data,result['prediction'],cold),**result,
                arms=list(ARMS), models=list(MODELS),
                order=[[str(r['key']),r['time'],r['side']] for r in rows],
                actor_sha=STATE, predictors=len(MODELS)*FOLDS,
                updates=STEPS*len(MODELS)*FOLDS, linear_solves=FOLDS,
                discarded=bool(cold), actor_updates=0, physical=0, device=device)


def compare(a,b):
    """Check a separate CPU reconstruction without fitting anything here."""
    assert not a['discarded'] and b['discarded'] and b['device']=='cpu'
    for k in ('order','arms','models','actor_sha','predictors','updates','linear_solves',
              'actor_updates','physical','gate','passed'):
        assert a[k]==b[k],k
    assert a['updates']==1920 and a['predictors']==30 and a['linear_solves']==6
    assert a['actor_updates']==a['physical']==0
    assert len(a['folds'])==len(b['folds'])==6
    errors = {}
    def check(name,x,y):
        x,y = np.asarray(x),np.asarray(y)
        assert x.shape==y.shape and np.isfinite(x).all() and np.isfinite(y).all(),name
        worst = float(np.abs(x-y).max())
        assert worst<=TOL,(name,worst)
        errors[name]=max(errors.get(name,0.),worst)
    for first,second in zip(a['folds'],b['folds'],strict=True):
        for k in ('fold','train','test'):
            assert first[k]==second[k]
        check('slope',first['slope'],second['slope'])
    for name,shape in [('prediction',(7,len(a['order']))),('endpoints',(5,len(a['order']),2)),
                       ('loss',(30,64)),('final',(30,7361))]:
        assert np.shape(a[name])==shape
        check(name,a[name],b[name])
    for name in ARMS:
        x,y = a['metrics'][name], b['metrics'][name]
        check('ci',x['mse_change_vs_zero'],y['mse_change_vs_zero'])
        assert x['by'].keys()==y['by'].keys()
        for v,w in [(x,y),*((x['by'][k],y['by'][k]) for k in x['by'])]:
            assert v['n']==w['n'] and v['direction']==w['direction']
            if v['n']:
                check('rmse',v['rmse'],w['rmse'])
            else:
                assert v['rmse'] is w['rmse'] is None
    classify=lambda z: np.where(abs(z)<=TIE,0,np.sign(z))
    assert np.array_equal(classify(np.asarray(a['prediction'])), classify(np.asarray(b['prediction'])))
    return dict(max_abs=errors, maximum=max(errors.values()), tolerance=TOL,
                decisions_identical=True,predictions=7*len(a['order']),updates=1920,
                parameter_values=30*7361,discarded=1920,actor_updates=0)


def synthetic():
    """Pure in-memory mock data. Five two-step heads per solver, never a policy update."""
    import torch as T
    T.set_num_threads(1)
    r=np.random.default_rng(986)
    fake={k:r.normal(size=shape)*.07 for k,shape in zip(KEYS,SHAPES,strict=True)}
    before=_sha(fake)
    initial=_initial(fake)
    rows=[]
    for i in range(96):
        for when in (TIMES if i%3 else ('early',)):
            x=r.uniform(-.5,.5,(6 if when=='early' else 8+i%4,120))
            x[:,:48]=r.uniform(size=(len(x),48))
            rows.append(dict(key=f'L{i:02d}',side=SIDES[i%4//2],time=when,x=x,
                             a=r.uniform(-1,1,(2,2)),cost=r.random(2)))
    data=_prepare(rows,False)
    ref=_prepare(rows,True)
    for v,w in zip(data[-1],ref[-1],strict=True):
        for name in MODELS:
            assert np.array_equal(v[name],w[name])
            assert np.array_equal(v[name][-1],v['history'][-1])
            if name!='current':
                assert np.array_equal(v[name][:,48:],v['history'][:,48:])
        assert np.array_equal(np.sort(v['shuffle'][:-1,:48],axis=0),
                              np.sort(v['history'][:-1,:48],axis=0))
        assert np.all(v['extrema'][:-1,:48]==v['history'][:-1,:48].max(axis=0))
    # Restrict the short synthetic training to a tiny subset; hold out roots,
    # never one row of a root. Check padding, paired direction and exact reset.
    tr,te=np.flatnonzero(data[0]<8),np.flatnonzero((data[0]>=8)&(data[0]<12))
    specs=[(0,m,tr,te) for m in MODELS]
    worst=0.
    for slot,values in zip(specs,_parallel(T,initial,data,specs,'cpu',2,lambda:None),strict=True):
        expected=_independent(T,initial,ref,slot,2,lambda:None)
        for u,v in zip(values,expected,strict=True):
            worst=max(worst,float(np.max(abs(u-v))))
        assert np.all((values[0]>0)&(values[0]<1))
        delta=values[2]-np.concatenate([v.ravel() for v in initial])
        assert all(np.linalg.norm(d)>0 for d in np.split(delta,[1920,6096]))
    assert worst<1.e-10 and _sha(fake)==before
    prediction=np.tile(data[4][:,0]-data[4][:,1],(7,1))
    prediction[0]=0.
    a,b=_stats(data,prediction,False),_stats(ref,prediction,True)
    assert not a['passed'] and a['gate']==b['gate']
    assert a['metrics']['history']['rmse']==0 and not a['gate']['beats_current']
    return dict(synthetic_only=True,actor_updates=0,physical=0,
                auxiliary_steps=10,discarded_steps=10,max_abs=worst,
                packing=True,history_controls=True,matched_initialization=True,
                prediction_gradients=True,strict_tie_rejection=True)

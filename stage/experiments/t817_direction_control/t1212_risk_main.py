"""T1212 main: rebuild from terminal clock and per-beat observations, CUDA f64 scoring."""
import itertools
import json
import math
from pathlib import Path
import torch as t


def rebuild(doc):
    end, reason = doc['steps'], doc['status']
    assert 500 < end <= 900 and reason in {'collision','offroad','arrival','timeout'}
    rows = doc['rows']
    clock = list(range(500, end, 100))
    assert [r['step'] for r in rows] == clock
    last = rows[-1]['horizons'][0]['cause']
    assert last in (['front','rear'] if reason == 'collision' else [None])
    person = last or 'none'
    seen = rows[0]['horizons'][0]['prior_below']
    assert len(seen) == 2 and set(map(type,seen)) == {bool}
    crossing = [[], []]
    for a, r in zip(clock, rows):
        ff = r['horizons'][0]['first_below_steps']
        for side, value in enumerate(ff):
            if value is not None:
                assert type(value) is int and 1 <= value <= min(100, end-a)
                crossing[side].append(a+value)
    rows_out = {}
    for a, r in zip(clock, rows):
        k = a//100
        assert r['k'] == k and abs(r['time']-k/5) <= 1e-9 and math.isfinite(r['rtg'])
        prior = [flag or any(j <= a for j in seq) for flag,seq in zip(seen,crossing)]
        assert len(r['horizons']) == 3
        horizons = []
        for h in (100,200,300):
            stop = min(a+h, end)
            full = stop == a+h
            event = stop == end and last is not None
            y = 1 if event else (0 if full else None)
            target = person if event else ('none' if full else 'censored')
            step = end-a if event else None
            censor = reason if not full and not event else None
            near = [min((j-a for j in seq if a < j <= stop), default=None) for seq in crossing]
            hazard = y if stop > a+h-100 else None
            warn = k == 5 and target == 'rear' and step >= 100 and not any(prior)
            expected = dict(h=h, n=stop-a, full=full, y=y, cause=last if event else None,
                            hit_step=step, censored=censor, first_below_steps=near,
                            prior_below=prior, hazard=hazard, warning=warn)
            assert expected == r['horizons'][h//100-1], (k,h,expected,r['horizons'][h//100-1])
            horizons.append([stop-a, target, step, full, near, censor, hazard, warn])
        z = r['r1']
        state = 'window_complete' if a+300 < end else reason
        fields = dict(terminal_status=state, observed_steps=stop-a, window_complete=full,
                      eligible_brier=full, eligible_regression=full, y_collision=y,
                      clearance_scope='complete_window' if full else 'observed_prefix_only',
                      censoring_reason=censor or 'none')
        for f in ('collision','offroad','arrival','timeout','missing'):
            fields[f] = state == f
        assert fields == {key:z[key] for key in fields}
        assert abs(z['observed_until_s']-stop/500) <= 1e-9
        assert abs(z['observed_horizon_s']-(stop-a)/500) <= 1e-9
        mm = [z['front_clearance_m']*1000., z['rear_clearance_m']*1000.]
        for g, key, j in zip(mm, ('c_f_mm','c_r_mm'), near):
            assert abs(g-z[key]) <= 1e-9 and (g < 50.) == (j is not None)
        time = min((u for u in [*near,step] if u is not None),default=None)
        sec = None if time is None else time/500
        assert (z['event_time_s'] is None if sec is None else abs(sec-z['event_time_s']) <= 1e-9)
        rows_out[k] = [horizons, prior, state, mm, sec, float(r['rtg'])]
    terminal = [reason, end, person, [f or bool(seq) for f,seq in zip(seen,crossing)],
                bool(last and end-500>300), [any(s<=800 for s in seq) for seq in crossing],
                float(rows[0]['rtg']),float(rows[1]['rtg']) if len(rows)>1 else None]
    return rows_out, terminal


def grouped(meta, windows, terminal):
    result = {}
    for part in ('all','fit','grid'):
        for k in range(5,9):
            ids = [a for a,r in meta.items() if r[1]==k and part in (r[0],'all')]
            if not ids:
                continue
            for h in (['100','200','300','end'] if k==5 else ['100','200','300']):
                records = {}
                for key in ids:
                    if h == 'end':
                        arm = terminal[key.rsplit(':',1)[0]]
                        tag, when = arm[2], arm[1]-500 if arm[0]=='collision' else None
                    else:
                        tag, when = windows[key][0][int(h)//100-1][1:3]
                    if tag != 'censored':
                        records[key] = [tag, int(tag=='rear'), (tag,when)]
                for i in range(4):
                    code = lambda a: meta[a][4][i]
                    stats = [0,0,len(ids),len(records),0,0,0,0,0,0]
                    for _, chunk in itertools.groupby(sorted(ids,key=code),code):
                        group = list(chunk)
                        stats[0] += 1
                        stats[1] += int(len(group)>1)
                        if len(group)==1:
                            continue
                        for col in range(3):
                            votes = sorted(records[a][col] for a in group if a in records)
                            sizes = [len(list(g)) for _,g in itertools.groupby(votes)]
                            stats[4+col*2] += int(len(sizes)>1)
                            stats[5+col*2] += len(votes)-max(sizes,default=0)
                    result['/'.join([part,str(k),h,str(i)])] = stats
    return result


def forecast(pair, seconds_left, role, cap):
    limit = min(seconds_left,cap)
    obs = [p if p<=limit else 0 for p in pair]
    truth = [0,0]
    if role != 'none' and seconds_left<=cap:
        truth[int(role=='rear')] = seconds_left
    output = []
    for i, val in enumerate(pair):
        if truth[i]:
            code = {0:'miss',truth[i]:'exact'}.get(obs[i],'early')
        else:
            kind = 'competing' if any(truth) else 'censored' if limit<cap else 'negative'
            code = kind + ('_quiet' if not obs[i] else '_alarm' if kind=='censored' else '_fp')
        output.append([val,obs[i],truth[i],code,val>seconds_left,val>cap,limit])
    return output


def gpu(values):
    return t.as_tensor(values,dtype=t.float64,device='cuda')


@t.inference_mode()
def score(v, d, paths, head):
    assert t.cuda.is_available()
    W,T,P,F,G,N,A = ({} for _ in range(7))
    order = v['order']
    for arm in order:
        path = paths[arm]
        if isinstance(path,Path):
            with path.open('rt') as stream:
                doc = json.load(stream)
        else:
            doc = path
        assert [doc['name'],str(doc['b'])] == arm.rsplit('-B',1)
        rows, T[arm] = rebuild(doc)
        W.update({f'{arm}:{k}':z for k,z in rows.items()})
    assert W.keys()==v['meta'].keys()
    H = grouped(v['meta'],W,T)
    ids = sorted(a for a,meta in v['meta'].items() if meta[0]=='grid')
    assert sorted(head)==ids
    probs = gpu([head[key][3] for key in ids])
    assert probs.shape==(len(ids),3) and (probs>=0).all() and (probs<=1).all()
    assert (probs.sum(1)-1).abs().max().item()<=1e-9
    pc = 1.-probs[:,0]
    cls = t.where(pc>=.5,probs[:,1:].argmax(1)+1,0)
    tags = ['none','front','rear','censored']
    truth = gpu([tags.index(W[a][0][2][1]) for a in ids]).long()
    full = gpu([W[a][0][2][3] for a in ids]).bool()
    beat = gpu([v['meta'][a][1] for a in ids])
    for a,pr,c,z,f,q in zip(ids,probs.tolist(),cls.tolist(),truth.tolist(),full.tolist(),pc.tolist()):
        assert head[a][5]==c
        P[a] = [pr,c,tags[z],f,q]
    for k in ['all', '5', '6', '7', '8']:
        for subset, mask in [('known',truth<3),('full',full),('early',~full & (truth<3))]:
            idx = mask if k=='all' else mask & (beat==int(k))
            err = pc[idx] - (truth[idx]!=0).double()
            n = err.numel()
            hist = t.bincount(3*truth[idx]+cls[idx], minlength=9).reshape(3,3).tolist()
            bins = (pc[idx]*10).long().clamp_max(9)
            counts = t.bincount(bins,minlength=10).tolist()
            ece = sum(abs(err[bins==j].sum().item()) for j in range(10))/n if n else None
            A[k+'/'+subset] = [n,hist,err.square().mean().item() if n else None,ece,counts]
    for arm, info in v['forecast'].items():
        term, end, role = T[arm][:3]
        klist = range(5, (end+99)//100)
        eligible = [k for k in klist if role=='rear' and end<=k*100+300]
        reports = [k for k in klist if P[f'{arm}:{k}'][1]==2]
        valid = sorted(set(eligible).intersection(reports))
        ks = [q[0] if q else None for q in (eligible,reports,valid)]
        code = 'no_rear'
        if eligible:
            if valid:
                code = 'late' if valid[0]>eligible[0] else 'on_time'
            else:
                code = 'outside_only' if reports else 'never'
        F[arm] = ks + [end-100*x if x is not None else None for x in ks] + [code,reports,eligible]
        G[arm] = [forecast(info['first'][i],end-start,role,cap) for i,start,cap in
                  [(0,500,300),(0,500,400),(1,600,300),(2,600,300)]]
    rows = [a+':6' for a in order]
    folds = [v['meta'][a][2] for a in rows]
    ix = gpu(folds)
    y = gpu([tags.index(W[a][0][2][1]) for a in rows])
    dist = gpu(d)
    permitted = ix[:,None] != ix[None,:]
    nearest = dist.masked_fill(~permitted,t.inf).argmin(1).tolist()
    known = y<3
    mismatch = (y[:,None]==2) != (y[None,:]==2)
    allow = permitted & mismatch & known[:,None] & known[None,:]
    values,indices = dist.masked_fill(~allow,t.inf).min(1)
    for i,(j,a,u) in enumerate(zip(nearest,indices.tolist(),values.tolist())):
        assert order[j]==v['nearest'][i] and folds[i]!=folds[j]
        N[order[i]] = [order[j],float(d[i,j]),order[a] if math.isfinite(u) else None,
                       u if math.isfinite(u) else None,v['meta'][rows[i]][0],folds[i]]
    t.cuda.synchronize()
    return dict(windows=W, terminal=T, probability=P, first=F, geometry=G, neighbor=N,
                calibration=A, groups=H)

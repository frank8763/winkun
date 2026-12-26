"""T1212 independent audit. Walk archived windows forward and accumulate evidence."""
from collections import Counter, defaultdict
import math
import json
from pathlib import Path


def check_shape(row, end, status):
    start = row['step']
    assert start == 100 * row['k'] < end and abs(row['time'] - start * .002) <= 1e-9
    assert math.isfinite(row['rtg']) and len(row['horizons']) == 3
    rec = []
    for h, w in zip((100, 200, 300), row['horizons']):
        n = w['n']
        assert w['h'] == h and n == min(h, end - start)
        full = n == h
        hit = status == 'collision' and start + n == end
        y = 1 if hit else 0 if full else None
        assert w['y'] == y and w['full'] is full
        assert w['hit_step'] == (n if hit else None)
        assert w['cause'] in (('front', 'rear') if hit else (None,))
        assert w['censored'] == (status if y is None else None)
        assert w['hazard'] == (y if n > h - 100 else None)
        assert w['warning'] == (start == 500 and w['cause'] == 'rear' and
                                not any(w['prior_below']) and 100 <= n <= 300)
        near = w['first_below_steps']
        assert len(near) == 2 and all(x is None or (type(x) is int and 1 <= x <= n) for x in near)
        assert w['prior_below'] == row['horizons'][0]['prior_below']
        role = w['cause'] or ('none' if full else 'censored')
        rec.append([n, role, w['hit_step'], full, near, w['censored'], w['hazard'], w['warning']])
    for short in rec[:2]:
        assert short[4] == [x if x and x <= short[0] else None for x in rec[2][4]]
        if short[2]:
            assert short[1:3] == rec[2][1:3]
    r = row['r1']
    term = status if start + n == end else 'window_complete'
    assert r['terminal_status'] == term and r['observed_steps'] == n
    assert all(r[f] == (term == f) for f in ('arrival','collision','offroad','missing','timeout'))
    assert r['censoring_reason'] == (w['censored'] or 'none') and r['y_collision'] == y
    assert all(r[f] is full for f in ('window_complete','eligible_brier','eligible_regression'))
    assert r['clearance_scope'] == ('complete_window' if full else 'observed_prefix_only')
    assert abs(r['observed_until_s'] - (start + n) * .002) <= 1e-9
    assert abs(r['observed_horizon_s'] - n * .002) <= 1e-9
    times = [x for x in near + [w['hit_step']] if x]
    if times:
        assert abs(r['event_time_s'] - min(times) * .002) <= 1e-9
    else:
        assert r['event_time_s'] is None
    mm = []
    for i, person in enumerate(('front', 'rear')):
        g = r[person + '_clearance_m']
        val = r['c_' + person[0] + '_mm']
        assert (g < .05) == (near[i] is not None) and abs(val - g * 1000) <= 1e-9
        mm.append(float(val))
    return [rec, w['prior_below'], term, mm, r['event_time_s'], float(row['rtg'])]


def classify(pair, limit, left, actual):
    res = []
    for person, p in zip(('front','rear'), pair):
        obs = min(limit, left)
        alarm = p if 0 < p <= obs else 0
        truth = left if left <= limit and actual == person else 0
        if truth:
            label = 'miss' if not alarm else 'exact' if alarm == truth else 'early'
        elif left <= limit and actual != 'none':
            label = 'competing_fp' if alarm else 'competing_quiet'
        elif obs == limit:
            label = 'negative_fp' if alarm else 'negative_quiet'
        else:
            label = 'censored_alarm' if alarm else 'censored_quiet'
        res.append([p, alarm, truth, label, p > left, p > limit, obs])
    return res


def score(v, d, paths, head):
    names = v['order']
    W, T, P, F, G, N, A, H = ({} for _ in range(8))
    for name in names:
        src = paths[name]
        doc = json.loads(src.read_bytes()) if isinstance(src, Path) else src
        assert name == doc['name'] + '-B' + str(doc['b'])
        end, status = doc['steps'], doc['status']
        assert status in ('arrival','collision','timeout','offroad') and 600 < end <= 900
        assert len(doc['rows']) == (end - 501) // 100 + 1
        past = doc['rows'][0]['horizons'][0]['prior_below'][:]
        assert len(past) == 2 and all(type(x) is bool for x in past)
        hits, reports, entered, inside = set(), [], [], []
        for k, row in enumerate(doc['rows'], 5):
            key = name + ':' + str(k)
            assert row['k'] == k and v['meta'][key][1] == k
            W[key] = check_shape(row, end, status)
            rec, prior = W[key][:2]
            assert prior == past
            for i in (0, 1):
                if rec[0][4][i] is not None:
                    past[i] = True
                if k > 5:
                    old = W[name + ':' + str(k-1)][0]
                    for j in (1, 2):
                        a = old[j][4][i]
                        if not a or a > 100:
                            assert rec[j-1][4][i] == (a-100 if a else None)
            role = rec[2][1]
            if rec[2][2]:
                hits.add(role)
            if name in v['forecast']:
                q = head[key]
                p = list(map(float, q[3]))
                assert len(p) == 3 and min(p) >= 0 and max(p) <= 1 and abs(sum(p)-1) <= 1e-9
                pc = 1. - p[0]
                pred = 0 if pc < .5 else 2 if p[2] > p[1] else 1
                assert pred == q[5]
                P[key] = [p, pred, role, rec[2][3], pc]
                if role == 'rear':
                    entered.append(k)
                if pred == 2:
                    reports.append(k)
                    if role == 'rear':
                        inside.append(k)
        assert len(hits) == int(status == 'collision')
        actual = next(iter(hits), 'none')
        a, b = W[name+':5'], W[name+':6']
        T[name] = [status, end, actual, past, end > 800 and status == 'collision',
                   [x is not None for x in a[0][2][4]], a[5], b[5]]
        if name in v['forecast']:
            ks = [min(q, default=None) for q in (entered, reports, inside)]
            code = ('no_rear' if not entered else 'never' if not reports else 'outside_only' if not inside
                    else 'on_time' if ks[0] == ks[2] else 'late')
            F[name] = ks + [end-100*k if k else None for k in ks] + [code, reports, entered]
            a5, base, joint = v['forecast'][name]['first']
            G[name] = [classify(a5, 300, end-500, actual), classify(a5, 400, end-500, actual),
                       classify(base, 300, end-600, actual), classify(joint, 300, end-600, actual)]
    assert set(W) == set(v['meta']) and P.keys() == head.keys()
    buckets = defaultdict(lambda: defaultdict(list))
    for key, (src, k, fold, hashes, codes, act) in v['meta'].items():
        targets = [(str(h), r[1], r[2]) for h, r in zip((100, 200, 300), W[key][0])]
        if k == 5:
            t = T[key.split(':')[0]]
            targets.append(('end', t[2], t[1]-500 if t[2] != 'none' else None))
        for h, label, when in targets:
            vote = None if label == 'censored' else (label, label == 'rear', (label, when))
            for part in (src, 'all'):
                for ix, digest in enumerate(codes):
                    buckets[f'{part}/{k}/{h}/{ix}'][digest].append(vote)
    for key, groups in buckets.items():
        stats = [len(groups), 0, 0, 0, 0, 0, 0, 0, 0, 0]
        for group in groups.values():
            stats[1] += int(len(group) > 1)
            stats[2] += len(group)
            valid = [q for q in group if q is not None]
            stats[3] += len(valid)
            if len(valid) >= 2:
                for i in range(3):
                    counts = Counter(q[i] for q in valid)
                    stats[4+2*i] += int(len(counts) > 1)
                    stats[5+2*i] += len(valid) - max(counts.values())
        H[key] = stats
    folds = [v['meta'][x+':6'][2] for x in names]
    labels = [W[x+':6'][0][2][1] for x in names]
    for i, name in enumerate(names):
        eligible = [j for j in range(len(names)) if folds[i] != folds[j]]
        sel = min(eligible, key=lambda j: (d[i,j], names[j]))
        assert names[sel] == v['nearest'][i]
        diff = [j for j in eligible if 'censored' not in (labels[i],labels[j]) and
                (labels[i] == 'rear') != (labels[j] == 'rear')]
        opp = min(diff, key=lambda j: (d[i,j], names[j]), default=None)
        N[name] = [names[sel], float(d[i,sel]), names[opp] if opp is not None else None,
                   float(d[i,opp]) if opp is not None else None, v['meta'][name+':6'][0], folds[i]]
    for k in ['all', '5', '6', '7', '8']:
        for subset in ('full','known','early'):
            matrix = [[0]*3 for _ in range(3)]
            bins, errors = [[] for _ in range(10)], []
            for key, (_, pred, label, full, pc) in P.items():
                if k != 'all' and not key.endswith(':'+k):
                    continue
                if label == 'censored' or (subset == 'full' and not full) or (subset == 'early' and full):
                    continue
                cls = ('none','front','rear').index(label)
                matrix[cls][pred] += 1
                err = pc - int(cls != 0)
                bins[min(9, int(pc*10))].append(err)
                errors.append(err*err)
            n = len(errors)
            A[k+'/'+subset] = [n, matrix, math.fsum(errors)/n if n else None,
                math.fsum(abs(math.fsum(g)) for g in bins)/n if n else None, list(map(len,bins))]
    return dict(windows=W, terminal=T, probability=P, first=F, geometry=G, neighbor=N,
                calibration=A, groups=H)

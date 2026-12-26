"""Read-only reconstruction of the T990 paired timing intervention.

No imports from the trial, simulator or scoring code. All decisions are recomputed
from the original byte streams. The caller owns the Stage lock and any output.
"""
import hashlib
import io
import json
import math
from pathlib import Path
import zlib

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
CPUS = [*range(8, 16), *range(24, 32)]
ARMS = ('center', 'drive_a', 'drive_b')


def _read(path):
    return json.loads(path.read_bytes())


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _retired(pid, ticks):
    try:
        stat = Path(f'/proc/{int(pid)}/stat').read_text()
    except (FileNotFoundError, ProcessLookupError):
        return True
    return stat.rsplit(')', 1)[1].split()[19] != str(ticks)


def _receipt(out, auth, guard):
    receipt = out/'LOCAL_READBACK.json'
    data = _read(receipt)
    assert data['state'] == 'LOCAL_SHA256_READBACK_PASS'
    files = set()
    for i, r in enumerate(data['members']):
        if i % 32 == 0:
            guard()
        f = (ROOT/r['path']).resolve()
        assert f.is_relative_to(ROOT)
        assert f.stat().st_size == r['bytes'] and _sha(f) == r['sha256'], f
        files.add(f)
    assert auth in files and (out/'audit/RESULT.json') in files
    assert all(p.resolve() in files for p in out.rglob('*') if p.is_file() and p != receipt)
    assert sum(r['bytes'] for r in data['members']) == data['bytes']
    return dict(items=len(data['members']), bytes=data['bytes'], sha256=_sha(receipt))


def _ledger(work, stats):
    assert _read(work/'SAMPLING.json') == stats
    source = work/'ISOLATION.jsonl'
    assert _sha(source) == stats['ledger_sha256'] and stats['cpus'] == CPUS
    rows = list(map(json.loads, source.read_text().splitlines()))
    assert rows[0]['event'] == 'monitor' and rows[-1]['event'] == 'complete'
    assert [r['ns'] for r in rows] == sorted(r['ns'] for r in rows)
    children, exits, stopped, pauses, overlap = {}, set(), {}, [], []
    manager = 14
    busy = set()
    for r in rows:
        kind = r['event']
        if kind == 'monitor':
            v = _read(work/'START.json')
            assert all(r[k] == v[k] for k in ('pid', 'ticks', 'cpu'))
        elif kind == 'monitor_move':
            assert manager == r['previous']
            manager = r['cpu']
            assert manager in CPUS and manager % 16 not in busy
        elif kind == 'overlap':
            busy = set(r['affected_cores'])
            assert busy and busy <= set(range(8, 16))
            assert {j % 16 for owner in r['owners'] for j in owner['cpus']} == busy
            overlap.append(dict(cores=sorted(busy), ns=r['ns'],
                                groups=sorted({x['group'] for x in r['owners']})))
        elif kind == 'clear':
            busy.clear()
        elif kind in ('spawn', 'exit', 'stop_sent', 'stop_observed', 'continue_sent'):
            slot = r['slot']
            ident = (r['pid'], r['ticks'], r['cpu'])
            assert CPUS[slot] == r['cpu'] and r['core'] == r['cpu'] % 16
            if kind == 'spawn':
                v = _read(work/f'slot{slot}'/'START.json')
                assert ident == (v['pid'], v['ticks'], v['cpu']) and slot not in children
                children[slot] = ident
                continue
            assert children[slot] == ident and slot not in exits
            if kind == 'exit':
                assert r['code'] == 0 and slot not in stopped
                exits.add(slot)
            elif kind == 'stop_sent':
                assert slot not in stopped
                stopped[slot] = [r['stop_ns']]
            elif kind == 'stop_observed':
                assert stopped[slot] == [r['stop_ns']]
                stopped[slot].append(r['ns'])
            else:
                start, observed = stopped.pop(slot)
                assert start == r['stop_ns'] <= observed <= r['continue_ns']
                assert r['core'] not in busy and r['elapsed_ns'] == r['continue_ns'] - start
                pauses.append(dict(cpu=r['cpu'], seconds=r['elapsed_ns']/1e9))
        else:
            assert kind in ('batch', 'complete'), kind
    assert not busy and not stopped and manager == 14
    assert set(children) == exits == set(range(16))
    assert len(pauses) == stats['pauses'] == stats['resumes']
    assert rows[-1]['samples'] == stats['samples'] and rows[-1]['overlap_samples'] == stats['overlap_samples']
    return dict(workers=len(exits), samples=stats['samples'], overlap_samples=stats['overlap_samples'],
                waves=stats['waves'], pauses=pauses, overlap=overlap, ledger_sha256=_sha(source))


def _unpack(ep, done, name, width):
    # Independent inverse of byte-plane compression. Include the .npy header in the hash.
    packed = (ep/(name+'.z')).read_bytes()
    assert hashlib.sha256(packed).hexdigest() == done['packed'][name+'.z']
    split = 1 + packed[0]
    assert split in (1, 129)
    planes = np.frombuffer(zlib.decompress(packed[split:]), dtype=np.uint8)
    raw = packed[1:split] + planes.reshape(width, -1).tobytes(order='F')
    assert hashlib.sha256(raw).hexdigest() == done['hashes'][name]
    return raw


def _unroll(card, b):
    ts = np.arange(1, len(b)+1)/500.0
    for j, (start, path) in enumerate(zip(card['org'], card['paths'], strict=True)):
        bounds = np.array([0., *[p[0] for p in path]])
        assert (np.diff(bounds) > 0).all()
        for col in (0, 1):
            speeds = np.array([p[1+col] for p in path])
            coords = start[col] + np.r_[0., np.cumsum(np.diff(bounds) * speeds)]
            np.testing.assert_allclose(np.interp(ts, bounds, coords), b[:, 7+2*j+col],
                                       rtol=0., atol=1e-11)


def _episode(out, row, card, proof, ref):
    ep = (ROOT/row['source']).resolve()
    assert ep.is_relative_to(out)
    d = _read(ep/'DONE.json')
    assert (row['key'], row['arm']) == (d['key'], d['arm'])
    for name in ('trace.npz', 'steps.u8', 'ATTEMPT.json'):
        assert _sha(ep/name) == d['hashes'][name]
    with np.load(ep/'trace.npz', allow_pickle=False) as archive:
        z = dict(archive)
    b = np.frombuffer(_unpack(ep, d, 'physics.f64', 136), '<f8').reshape(-1, 17)
    g = np.load(io.BytesIO(_unpack(ep, d, 'geometry.npy', 240)), allow_pickle=False)
    n = len(b)
    assert n == d['steps'] == row['steps'] and 0 < n <= card['limit']
    assert (ep/'steps.u8').read_bytes() == b'1'*n
    assert n//100 + int(n % 100 != 0) == len(z['actions']) == row['decisions']
    assert g.shape == (n+1, 30) and np.isfinite(b).all() and np.isfinite(g).all()
    assert np.array_equal(g[1:, :2], b[:, :2]) and np.array_equal(g[0, :2], card['pose'][:2])
    assert np.array_equal(z['goal'], card['goal'])
    assert hashlib.sha256(z['states'][0].tobytes()).hexdigest() == proof['packet']
    assert np.array_equal(z['actions'][0], proof['action'])
    _unroll(card, b)
    assert not b[:-1, 3:7].any() and np.array_equal(z['flags'], b[-1, 3:7])
    goals = np.linalg.norm(b[:, :2]-z['goal'], axis=1) <= .2
    assert np.array_equal(goals, b[:, 4]) and np.array_equal(abs(b[:, :2]).max(axis=1) > 7.5, b[:, 6])
    assert bool(b[-1, 5]) == (n == card['limit']) and bool(b[-1, 3]) == bool(d['contacts'])
    collision = bool(b[-1, 3])
    result = next(k for k, col in [('collision', 3), ('boundary', 6), ('arrival', 4), ('timeout', 5)]
                  if b[-1, col])
    assert result == row['outcome'] == d['outcome'] and row['goal'] == (result == 'arrival')
    contact = None
    if collision:
        [name] = d['contacts']
        contact = ['real_circle_obs_0', 'real_circle_obs_1'].index(name)
    assert contact == row['contact']
    gap = [float(np.min(g[:, j])) for j in (20, 21, 22)]
    if collision:
        gap[contact] = 0.
    assert gap == row['gap']
    clear = result == 'arrival' and min(gap) >= .05
    stopped = collision and n > 500 and math.dist(b[-1, :2], b[-501, :2]) < .025
    assert clear == row['clear'] and stopped == row['stopped']
    outrow = dict(outcome=result, clear=clear, contact=contact, stopped=stopped, steps=n,
                  decisions=len(z['actions']))
    k, stop = 5, 500
    mark = hashlib.sha256()
    for x in [z['initial'], z['goal'], z['states'][:k+1], z['poses'][:k+1], z['ids'][:k+1],
              z['actions'][:k], b[:stop], g[:stop+1]]:
        mark.update(x.tobytes())
    if ref is None:
        assert row['arm'] == 'center'
        return outrow, dict(mark=mark.hexdigest(), actions=z['actions'][:k+1], obs=z['states'][:k+1],
                            pedestrians=b[stop-1, 7:13].copy() if n >= stop else None)
    assert row['k'] == k and mark.hexdigest() == ref['mark']
    assert np.array_equal(ref['actions'][k], row['reference'])
    assert np.array_equal(z['actions'][k], row['action'])
    assert z['actions'][k, 1] == ref['actions'][k, 1]
    sign = {'drive_a': -1, 'drive_b': 1}[row['arm']]
    mu = np.asarray(row['mu'], dtype=np.float64)
    assert np.array_equal(np.tanh(mu).astype('f4'), ref['actions'][k])
    mu[0] += .4*sign
    assert np.array_equal(np.tanh(mu).astype('f4'), z['actions'][k])
    prefix = float(np.min(g[:stop+1, 20:23]))
    future = 0. if collision else float(np.min(g[stop:, 20:23]))
    cost = max(0., min(1., 1.-future/.10))
    assert prefix == row['prefix_min'] and future == row['future_min'] and cost == row['cost']
    return dict(**outrow, cost=cost, prefix=prefix), None


def _counts(entries):
    return dict(n=len(entries), **{k:sum(q['outcome'] == k for q in entries)
                                  for k in ('arrival', 'collision', 'boundary', 'timeout')},
                front=sum(q['contact'] == 0 for q in entries), rear=sum(q['contact'] == 1 for q in entries),
                **{k:sum(int(q[k]) for q in entries) for k in ('clear', 'stopped', 'steps', 'decisions')})


def verify(out, auth, guard, service=None):
    """Reconstruct the completed trial without file writes or simulator access."""
    assert __debug__
    guard()
    out, auth = Path(out).resolve(), Path(auth).resolve()
    assert out.is_relative_to(ROOT) and auth.is_relative_to(ROOT)
    assert not (out/'STOP').exists() and not list(out.rglob('FAIL*'))
    if service is not None:
        assert _retired(*service)
    manifest = _receipt(out, auth, guard)
    pin = _sha(auth)
    spec = _read(auth)
    cards = spec['cards']
    assert set(cards) == {f'L{j:02d}' for j in range(96)}
    starts = sorted(out.rglob('START.json'))
    for p in starts:
        v = _read(p)
        assert _retired(v['pid'], v['ticks']) and v['auth'] == pin and v['cpu'] in CPUS
        assert _read(p.parent/'END.json')['state'] == 'PASS'
    assert len(starts) == 40
    a = _read(out/'audit/RESULT.json')
    score = _read(out/'score/RESULT.json')
    assert a['state'] == 'AUDIT_PASS' and not a['actor_updates'] and not a['missing']
    assert _sha(out/'score/RESULT.json') == a['score_sha'] and a['analysis'] == score['analysis']
    resources = {role:_ledger(out/role, a['resources'][role]) for role in ('center', 'measure')}
    proof = _read(out/'verify/RESULT.json')
    assert proof == _read(out/'zero/RESULT.json')
    raw = {(r['key'], r['arm']):r for r in score['rows']}
    assert len(raw) == len(score['rows']) == len(list(out.rglob('steps.u8')))
    entries, refs, signs = {}, {}, {}
    for i in range(96):
        key = f'L{i:02d}'
        card = cards[key]
        guard()
        entries[key, 'center'], refs[key] = _episode(out, raw[key, 'center'], card, proof[key], None)
        if len(refs[key]['actions']) < 6:
            assert not any((key, arm) in raw for arm in ARMS[1:])
            signs[key] = None
            continue
        for arm in ARMS[1:]:
            guard()
            entries[key, arm], _ = _episode(out, raw[key, arm], card, proof[key], refs[key])
        lo, hi = entries[key, 'drive_a'], entries[key, 'drive_b']
        assert lo['prefix'] == hi['prefix']
        delta = lo['cost'] - hi['cost']
        signs[key] = (int(delta >= .01)-int(delta <= -.01)) if lo['prefix'] >= .05 else 0
    assert set(raw) == set(entries)
    by_arm = {arm:_counts([v for (_, name), v in entries.items() if name == arm]) for arm in ARMS}
    totals = _counts(list(entries.values()))
    assert totals == a['totals'] and totals['steps'] == a['physics'] <= spec['maximum']
    assert totals['decisions'] == a['decisions']
    details = []
    for j in range(48):
        left, right = (f'L{u:02d}' for u in (2*j, 2*j+1))
        c, d = cards[left], cards[right]
        assert all(c[k] == d[k] for k in ('pose', 'goal', 'org', 'radii'))
        assert all(c['paths'][i] != d['paths'][i] for i in (0, 1))
        assert c['paths'][2] == d['paths'][2]
        assert proof[left]['packet'] == proof[right]['packet']
        p, q = signs[left], signs[right]
        active = bool(p and q)
        rev = active and p != q
        v = dict(family=j, keys=[left, right], signs=[p, q], both_active=active, reverse=rev,
                 near=False, history_different=False)
        if p is not None and q is not None:
            x, y = (refs[k]['obs'].astype(np.float64) for k in (left, right))
            np.testing.assert_allclose(refs[left]['pedestrians'], refs[right]['pedestrians'],
                                       rtol=0., atol=1.e-12)
            assert np.array_equal(x[0], y[0])
            laser = abs(x[:, :48] - y[:, :48])
            now = float(laser[5].mean())
            past = float(laser[1:5].max())
            v.update(near=now <= .01, history_different=past >= .001, current_mae=now, history_max=past,
                     current_scan_mean_m=6*now, current_scan_max_m=6*float(laser[5].max()),
                     history_max_m=6*past, current_body_max=float(abs(x[5, 48:57]-y[5, 48:57]).max()))
        details.append(v)
    reverse_ids = [r['family'] for r in details if r['reverse']]
    guard()
    return dict(state='COLD_RECOUNT_PASS', auth=pin, receipt=manifest, resources=resources, totals=totals,
                by_arm=by_arm, processes=len(starts), service_exited=True if service is not None else None,
                families=details, both_active=sum(r['both_active'] for r in details), reverse=len(reverse_ids),
                reverse_ids=reverse_ids, near=sum(v['near'] for v in details),
                history_different=sum(v['history_different'] for v in details),
                reverse_near_history=sum(v['near'] and v['history_different'] and v['reverse'] for v in details),
                front_then_rear=sum(r['signs']==[-1, 1] for r in details),
                observed=sum(v is not None for v in signs.values()), active=sum(bool(v) for v in signs.values()),
                safety_flips=sum(entries[k, 'drive_a']['clear'] != entries[k, 'drive_b']['clear']
                                 for k in signs if signs[k] is not None),
                actor_updates=0, physics_added=0, remote_readback=False)

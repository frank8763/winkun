"""T949. New paired trajectories, sealed T948 heads, no fitting or control feedback."""
import fcntl
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import t948_lead as prev
from t948_lead import (base, cal, end, fixed, guard, l, leases, legacy, old, oldrun,
                       p, pilot, pred, read, score, sensor, smt, t, tracks, w, write)

HERE = Path(__file__).resolve()
AUTH = base.DOC / 'T949_TRANSFER_AUTHORIZATION.json'
PROTO = base.DOC / 'T949_TRANSFER_PROTOCOL.md'
OUT = fixed.RUNS / 't949_transfer'
FIT = prev.OUT / 'fit/RESULT.json'
DIGEST = '8a9d3280fe8acf1de66b1cd338a7a85a788f22edd4912cbc8a90e64ffec0d6cf'
ORDER = ['zero', 'verify', 'test', 'score', 'audit', 'close']
for mod in [pilot, w, oldrun, legacy]:
    mod.OUT, mod.AUTH = OUT, AUTH


def cards():
    # Origins and paths are independent of simulator outcomes. The switch is at 8 s.
    # x, y, side, front crossing x and time, rear crossing x and time, lateral drift
    layouts = [
        (-3.147,  1.231,  1, 1.845, 10.12, .240, 12.38,  .000),
        (-2.812, -1.687, -1, 1.905, 10.31, .265, 12.17,  .000),
        (-3.563, -1.216,  1, 1.885, 10.04, .325, 12.64,  .019),
        (-2.374,  1.658, -1, 1.832, 10.46, .295, 12.46,  .023),
        (-2.685,  2.241,  1, 1.918, 10.24, .215, 12.57, -.016),
        (-3.224, -2.367, -1, 1.853, 10.07, .195, 12.31, -.020),
        (-3.455,  0.457,  1, 1.961, 10.53, .382, 12.85,  .028),
        (-2.423, -0.521, -1, 1.942, 10.27, .351, 12.74,  .024),
    ]
    result = {}
    for i, (x, y, side, xf, tf, xb, tb, drift) in enumerate(layouts):
        vf = (0., -.023, .014, -.031)[i//2]
        yf, yb = 1.978 + .014 * (i % 3), 2.047 + .018 * (i % 4)
        fx, bx = xf - tf * vf, xb - tb * drift
        shadow = i in (0, 3, 4, 7)
        third = ([x + .48 + 1.68 * (fx - .48), y + side * 1.68 * yf]
                 if shadow else [x + 3.257, y - side * 1.482])
        org = [[x + fx, y + side * yf], [x + bx, y - side * yb], third]
        v = side * yb / tb
        for mode in 'ABCD':
            if mode == 'C':
                after = [drift, v * (1.55 if i % 2 == 0 else .53)]
            elif mode == 'D':
                after = [-.041, -.13 * side]
            else:
                after = [drift, v]
            paths = [[[tf + 8., vf, -side * yf / tf]],
                     [[8., drift, v], [21., *after]],
                     [[14., .045, side * (-.104 if shadow else -.115)]]]
            result[f'{i}{mode}'] = dict(pose=[x, y, 0.], goal=[x + 2.782 + .013*i, y],
                limit=p.CAP, org=org, paths=paths, radii=[.260 if mode == 'A' else .238, .238, .219],
                shadow=shadow, variant=mode, family=i)
    return result


def jobs(d, role):
    assert role == 'test'
    return [(key, arm, dict(theta=d['theta'], offset=[-1., 0.] if arm == 'brake' else None))
            for arm in score.ARMS for key in sorted(d['cards'])]


legacy.jobs = jobs


def check_design(items):
    assert len(items) == 32 and len({tuple(c['pose']) for c in items.values()}) == 8
    for i in range(8):
        h0, centers = tracks(items[f'{i}B'])
        for mode in 'ACD':
            h, other = tracks(items[f'{i}{mode}'])
            if mode == 'A':
                assert np.array_equal(other, centers) and h[0, 0, 4] != h0[0, 0, 4]
            else:
                assert np.array_equal(h0, h)
                assert np.array_equal(centers[:4001], other[:4001])
                assert not np.array_equal(centers[4001], other[4001])
    return True


def register():
    assert not AUTH.exists() and not OUT.exists()
    starts = []
    for folder in [cal.OUT, prev.OUT, fixed.RUNS / 't948_report']:
        guard()
        t.check_receipt(folder / 'LOCAL_READBACK.json')
        starts.extend(read(f) for f in sorted(folder.rglob('START.json')))
    assert all(fixed.base.service.startticks(s['pid']) != s['ticks'] for s in starts)
    oldaudit = read(prev.OUT / 'audit/RESULT.json')
    assert oldaudit['state'] == 'AUDIT_PASS' and not oldaudit['eligible']
    assert oldaudit['fit_sha'] == fixed.sha(FIT) == DIGEST
    prior = read(prev.AUTH)
    leases.verify_inputs(prior)
    new = cards()
    check_design(new)
    extra = [base.DOC / ('T' + n + '_AUTHORIZATION.json') for n in
             ['916_YIELD', '917_RISK', '920_PAIR', '921_DELAY', '923_WINDOW', '924_JOINT',
              '927_TRIO', '928_TRIAL', '931_REFRESH', '934_TRIAL', '938_SPEEDCHECK',
              '939_ESCAPE', '942_DUAL', '945_CLEAR', '948_LEAD']]
    d = l.y.provenance(new, extra)
    d['inputs'].update(prior['inputs'])
    for path in [HERE, PROTO, prev.HERE, prev.AUTH, prev.PROTO, prev.OUT / 'audit/RESULT.json',
                 prev.OUT / 'LOCAL_READBACK.json', fixed.RUNS / 't948_report/LOCAL_READBACK.json',
                 FIT, Path(pred.__file__), Path(score.__file__), Path(sensor.__file__)]:
        d['inputs'][base.pin(path)] = fixed.sha(path)
    d.update(roles=ORDER, cpus=smt.topology(), resource=cal.resource(), previous_exited=starts,
             maximum=96*p.CAP, arms=score.ARMS, theta=prior['theta'], forecast_sha=DIGEST,
             threshold=.5, lead_steps=[200, 400], actor_updates=0, forecast_updates=0,
             panel=False, dsrnn=False, max_bytes=2**30, role_seconds=1800)
    leases.verify_inputs(d)
    guard()
    write(AUTH, d)
    OUT.mkdir()
    print('REGISTERED', len(d['inputs']), d['min_gap'], fixed.sha(AUTH), flush=True)


def counts(rows):
    assert len(rows) == 32
    return dict(n=len(rows), **{k: sum(r['outcome'] == k for r in rows)
                for k in ('arrival', 'collision', 'boundary', 'timeout')},
                stopped=sum(r['stopped_hit'] for r in rows),
                physics=sum(r['steps'] for r in rows), missing=0)


def collect(L, d, geo):
    rows, frames = [], 0
    for j, (r, _, z, raw, c) in enumerate(legacy.verify(L, d, 'test')):
        folder = OUT / 'test' / f'slot{j%16}' / str(j//16)
        if geo is not None:
            # Rebuild collision radii for every scenario, including the A/B transition.
            m = geo[1]
            h, _ = tracks(c)
            p.layout(m, h)
            assert [float(m.geom(n).size[0]) for n in p.NAMES[:3]] == c['radii']
        frames += sensor.validate(folder, r, raw, geo, c, tracks, p, guard)
        x = pred.features(z['states'])
        assert x.shape == (r['decisions'], 2, len(pred.NAMES)) and np.isfinite(x).all()
        if geo is not None:
            cut = min(41, len(x))
            np.testing.assert_array_equal(x[:cut], pred.features(z['states'][:cut]))
        rows.append((r, z, raw, x))
    assert len(rows) == 96
    return rows, frames


def check_pairs(rows):
    family = {}
    for r, z, raw, x in rows:
        family.setdefault((r['arm'], r['key'][0]), {})[r['key'][1]] = (z, raw, x)
    assert len(family) == 24
    complete = 0
    for group in family.values():
        z0, a0, x0 = group['B']
        for mode in 'CD':
            z, a, x = group[mode]
            n = min(len(a), len(a0), 4000)
            assert np.array_equal(a[:n], a0[:n])
            if n < 4000:
                assert len(a) == len(a0)
            m = min(len(x), len(x0), 41)
            for name in ('states', 'poses', 'actions', 'ids'):
                assert np.array_equal(z[name][:m], z0[name][:m])
            assert np.array_equal(x[:m], x0[:m])
            complete += int(len(a) > 4000 and len(a0) > 4000)
    return dict(comparisons=48, observed_after_switch=complete)


def offline(work, d, cold):
    assert read(OUT / 'test/FIT_SEAL.json') == dict(sha256=DIGEST)
    assert fixed.sha(FIT) == DIGEST
    with ExitStack() as stack:
        L, N = l.bind(stack, work, 14)
        sys.argv[1] = 'audit'
        fixed.base.frozen_native_setup.install(None)
        import mujoco as mj
        for name in ['mj_step', 'mj_step1', 'mj_step2']:
            stack.enter_context(patch.object(mj, name, base.core.forbid))
        stack.enter_context(patch.object(pred, 'fit', base.core.forbid))
        geo = None
        if cold:
            guard()
            N.start(6, time.time()+1790)
            stack.callback(N.close)
            key = sorted(d['cards'])[0]
            h, _ = tracks(d['cards'][key])
            with patch.object(p.sc, 'layout', lambda model, card: p.layout(model, h)):
                session, _ = p.sc.opened(d, key, N.worker, guard, work)
            stack.callback(session.close)
            m = session.env.model
            geo = mj, m, mj.MjData(m), old.surface.geometry_pairs(session.env)
        rows, frames = collect(L, d, geo)
        pairs = check_pairs(rows)
        with patch.object(score, 'counts', counts):
            res = score.evaluate(rows, d, read(FIT), OUT / 'score', cold, guard)
        res['matched'] = pairs
        res['families'] = {mode: {v: score.totals([r for r in res['items'] if r['key'][1] == mode], v)
                                  for v in score.MODES} for mode in 'ABCD'}
        if not cold:
            return res
        assert end('score') == res
        assert res['physics'] <= d['maximum'] and check_design(d['cards'])
        for i, cpu in enumerate(smt.CPUS):
            assert read(OUT / 'test' / f'slot{i}' / 'START.json')['cpu'] == cpu
        return dict(state='AUDIT_PASS', physics=res['physics'], missing=0, decision_replays=sum(len(x) for _,_,_,x in rows),
                    geometry_rechecked=frames, actor_updates=0, forecast_updates=0, panel=False, dsrnn=False,
                    fit_sha=fixed.sha(FIT), score_sha=fixed.sha(OUT / 'score/RESULT.json'),
                    **{k:res[k] for k in ['summary', 'matched', 'eligible', 'totals', 'packet_scores', 'families']})


def run(role):
    cal.resource()
    if role == 'prepare':
        return register()
    d = read(AUTH)
    leases.verify_inputs(d)
    guard()
    assert d['cards'] == cards() and fixed.sha(FIT) == d['forecast_sha'] == DIGEST
    if role != 'zero':
        end(ORDER[ORDER.index(role)-1])
    if role == 'close':
        a = end('audit')
        assert a['state'] == 'AUDIT_PASS' and a['score_sha'] == fixed.sha(OUT / 'score/RESULT.json')
        files = [HERE, PROTO, AUTH, FIT, Path(pred.__file__), Path(score.__file__), Path(sensor.__file__),
                 *sorted(f for f in OUT.rglob('*') if f.is_file())]
        assert sum(f.stat().st_size for f in files) < d['max_bytes'] - 2**20
        t.receipt(files, OUT / 'LOCAL_READBACK.json')
        print('READBACK', len(files), a['eligible'])
        return
    work = OUT / role
    def execute():
        if role in ('zero', 'verify'):
            return prev.native(work, d, role)
        if role in ('score', 'audit'):
            return offline(work, d, role == 'audit')
        assert role == 'test'
        write(work / 'FIT_SEAL.json', dict(sha256=fixed.sha(FIT)))
        slots = smt.supervise(work, d, role, HERE)
        return [slots[j%16][str(j//16)] for j in range(96)]
    result = l.record(work, execute)
    print(role, 'PASS', result.get('eligible', len(result)) if isinstance(result, dict) else len(result), flush=True)


if __name__ == '__main__':
    assert __debug__
    if sys.argv[1] == 'worker':
        smt.worker(sys.argv[2], int(sys.argv[3]), prev.native)
    else:
        with (fixed.RUNS / '.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(sys.argv[1])

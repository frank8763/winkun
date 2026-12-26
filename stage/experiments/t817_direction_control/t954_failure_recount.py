"""Read-only independent recount for T952–954. No simulator steps or policy fitting."""
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

import t917_learn as stage
import t952_policy as policy

ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / 'stage/runs/t817_direction_control'
DOC = ROOT / 'stage/docs/day_20261206/global_static_fixed_panel'


def read(path):
    return json.loads(path.read_bytes())


def guard():
    assert os.sched_getaffinity(0) == {14}
    assert 14 in stage.leases.resource_sample()[0], 'Stage CPU 14 unavailable'


def check_files(folder):
    receipt = read(folder / 'LOCAL_READBACK.json')
    assert receipt['state'] == 'LOCAL_SHA256_READBACK_PASS'
    for i, item in enumerate(receipt['members']):
        if i % 64 == 0:
            guard()
        f = ROOT / item['path']
        assert f.stat().st_size == item['bytes']
        assert hashlib.sha256(f.read_bytes()).hexdigest() == item['sha256'], f
    for f in folder.rglob('START.json'):
        j = read(f)
        assert stage.fixed.base.service.startticks(j['pid']) != j['ticks']
    return len(receipt['members'])


def load(path, width):
    r = read(path / 'DONE.json')
    a = np.fromfile(path / 'physics.f64', dtype='<f8').reshape(-1, width)
    with np.load(path / 'trace.npz', allow_pickle=False) as f:
        z = dict(f)
    assert len(a) == r['steps'] == (path / 'steps.u8').stat().st_size
    assert not a[:-1, 3:7].any() and np.array_equal(z['flags'], a[-1, 3:7])
    assert r['outcome'] == ('collision' if a[-1, 3] else 'arrival')
    return a, z, r


def first(x, y):
    return next((i for i, (a, b) in enumerate(zip(x, y)) if not np.array_equal(a, b)), None)


def into_body(xy, pose):
    return complex(*(xy - pose[:2])) / complex(math.cos(pose[2]), math.sin(pose[2]))


def wall():
    scene = read(RUN / 'memory_weighted_fork/training_geometry_inventory/main_result.json')
    g = scene['obstacles']['real_rect_obs_7']
    assert g['quaternion'] == [1., 0., 0., 0.]
    corner = np.array(g['position'][:2]) + np.array(g['size'][:2]) * [1, -1]
    history = []
    for n in [950, 953]:
        folder = RUN / f't{n}_panel/measure'
        stem = 't502_field_sector7_offset3_'
        a, z, r = load(folder / 'slot7' / (stem + 'static'), 9)
        b, w, u = load(folder / 'slot15' / (stem + 'dynamic'), 9)
        assert np.array_equal(a[:, :7], b[:, :7]) and not w['hits'].any()
        assert all(np.array_equal(z[k], w[k]) for k in ('states', 'actions', 'risk'))
        assert r['contacts'] == u['contacts'] == ['real_rect_obs_7']
        assert not z['risk'].any()
        p0 = z['poses'][0]
        body = [into_body(v[:2], p0) for v in a]
        j = next(i for i, v in enumerate(body) if v.real >= .20)
        v, t = body[j-1], body[j]
        lateral = (v + (.20 - v.real) / (t.real - v.real) * (t-v)).imag
        x = into_body(corner, a[-1])
        print('wall', n, 'steps', len(a), 'lateral_mm_at_20cm', round(1000*lateral, 3),
              'corner_body_mm', round(x.real*1000, 3), round(x.imag*1000, 3),
              'steering_limit', int(sum(z['actions'][:, 1] == -1)), '/', len(z['actions']))
        history.append((a, z))
    (a, z), (b, y) = history
    assert len(b)-len(a) == 262
    assert first(z['actions'], y['actions']) == 0 and first(a[:, :3], b[:, :3]) == 0
    assert first(z['states'][:, :48], y['states'][:, :48]) == 1
    print('wall_end_separation_mm', round(math.dist(a[-1, :2], b[-1, :2])*1000, 3))


def recount():
    folder = RUN / 't952_trial'
    audit = read(folder / 'audit/RESULT.json')
    for name in ('original', 'repaired'):
        regular, probe, false = [0, 0], [0, 0], [0, 0]
        errors = []
        for j in reversed(range(72)):
            ep = folder / 'test' / f'slot{j%16}' / str(j//16)
            a, z, r = load(ep, 17)
            assert r['arm'] == ['T934', 'T945', 'brake'][j//24]
            with np.load(folder / 'score' / f'packet{j:02}.npz') as prob:
                alarm = [100*k for k, p in enumerate(prob[name+'400']) if p >= .5]
            if a[-1, 4] and not a[-1, 3]:
                false[1] += 1
                if alarm:
                    false[0] += 1
                    errors.append(r['key'])
            elif a[-1, 3] and math.dist(a[-1, :2], a[-501, :2]) < .025:
                group = probe if j >= 48 else regular
                group[1] += 1
                group[0] += int(any(200 <= len(a)-k <= 400 for k in alarm))
        for key, pair in [('regular', regular), ('brake', probe), ('all', false)]:
            obs = audit['new'][name][key]
            names = ('false_arrival', 'arrival') if key == 'all' else ('timely', 'events')
            assert pair == [obs[k] for k in names]
        print(name, 'regular', regular, 'probe', probe, 'false', false, sorted(errors))
    assert regular == [5, 5] and probe == [16, 16] and false == [8, 26]
    assert not audit['forecast_gate'] and audit['action_gate']


def crowd():
    a, z, _ = load(RUN / 't936_crowd/measure/slot2/2', 17)
    folder = RUN / 't954_crowd'
    b, y, r = load(folder / 'measure/slot2/2', 17)
    assert r['contacts'] == ['real_circle_obs_3']
    assert first(z['actions'], y['actions']) == 235
    assert first(a[:, :3], b[:, :3]) + 1 == 23501
    assert first(z['states'][:, :48], y['states'][:, :48]) == 236
    last = max(k for k, ids in enumerate(y['ids']) if 3 in ids)
    onset = 1 + max(k for k, action in enumerate(y['actions']) if action[0] != -1.)
    f = np.load(folder / 'audit/features2.npy')
    assert max(k for k, v in enumerate(f) if v[0] > 0) == 260
    assert last == 236 and onset == 253 and len(b) == 30746
    assert np.all(np.load(folder / 'audit/risk2.npy')[onset:] == 1.)
    rad = np.load(RUN / 't915_pair/motion/2.npy')[0, 3, 4]
    for k in [last, last+1]:
        p = y['poses'][k]
        rel = into_body(b[k*100-1, 13:15], p) - .48
        edge = math.degrees(math.atan2(rel.imag, rel.real)+math.asin(rad/abs(rel)))
        assert (edge >= -135) == (k == last)
        print('fov', k/5, round(edge, 3))
    mem = policy.tr.Memory()
    rear, front = [], []
    for k, x in enumerate(y['states']):
        if k % 64 == 0:
            guard()
        ego, rot = mem.read(x)
        assert policy.pair(mem, x)[0] == 0.
        for obj in mem.tracks:
            if obj.hits < 4 or k - obj.k > 20:
                continue
            v = complex(*obj.vel) * complex(*rot[0]).conjugate()
            pos = complex(*(obj.at(k)-ego)) * complex(*rot[0]).conjugate()
            if abs(v.real) > .11 or not .065 < abs(v.imag) < .34:
                continue
            if not 0 < -pos.imag/v.imag <= 15:
                continue
            radius = obj.r + policy.padding(obj, k)
            t = max(0., (abs(pos.imag) - radius - .305)/abs(v.imag))
            if -.90 < pos.real < .62 and abs(pos.imag) < 2.4 and pos.real+t*v.real+.43+radius > -.04:
                rear.append(k)
            if .60 < pos.real < 3.1:
                front.append(k)
    assert not set(rear).intersection(front) and max(rear) == 225 and min(front) == 227
    print('crowd', 'last_rear', max(rear)/5, 'first_front', min(front)/5, 'brake', onset/5,
          'end', len(b)/500, 'vehicle_mm', round(math.dist(b[onset*100-1,:2], b[-1,:2])*1000, 3),
          'person_m', round(math.dist(b[onset*100-1,13:15], b[-1,13:15]), 3))


if __name__ == '__main__':
    assert __debug__
    guard()
    for name in ('t950_panel', 't936_crowd', 't952_trial', 't953_panel', 't954_crowd', 't954_report'):
        print(name, check_files(RUN / name))
    for name in ('T952_TRIAL', 'T953_PANEL', 'T954_CROWD'):
        guard()
        stage.leases.verify_inputs(read(DOC / (name + '_AUTHORIZATION.json')))
    recount()
    crowd()
    wall()
    print('ARCHIVE_RECOUNT_PASS')

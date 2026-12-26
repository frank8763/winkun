"""T988 independent recount. Only accepts a preassembled table, no file or simulator access."""
import math
import numpy as np


def independent(table):
    """Keep all allocated roots, including absent and already compromised forks."""
    assert len(table) == 96
    axes = ('drive', 'steer')
    strata = ('front_early', 'front_late', 'rear_early', 'rear_late')
    groups = {k: [] for k in ('all', 'front', 'rear', *strata)}
    sets = {axis: {key: set() for key in (
        'observed', 'valid', 'active', 'lower', 'higher', 'rescue', 'harm',
        'switches', 'safe_center', 'unsafe_center', 'saturated_zero', 'saturated_one'
    )} for axis in axes}
    for i, row in enumerate(table):
        assert row['key'] == f'L{i:02d}'
        side = 'front' if i % 4 < 2 else 'rear'
        time = 'early' if i % 8 < 4 else 'late'
        assert (row['side'], row['time']) == (side, time)
        for group in ('all', side, side+'_'+time):
            groups[group].append(i)
        assert (row['drive'] is None) == (row['steer'] is None)
        if row['drive'] is not None:
            assert row['drive']['k'] == row['steer']['k']
            assert row['drive']['prefix_min'] == row['steer']['prefix_min']
        for axis in axes:
            bins = sets[axis]
            bins['safe_center' if row['center'] else 'unsafe_center'].add(i)
            pair = row[axis]
            if pair is None:
                continue
            bins['observed'].add(i)
            assert pair['k'] == 5 if time == 'early' else pair['k'] > 5
            assert math.isfinite(pair['prefix_min'])
            a, b = map(float, pair['cost'])
            assert 0 <= a <= 1 and 0 <= b <= 1
            if a == b == 0:
                bins['saturated_zero'].add(i)
            if a == b == 1:
                bins['saturated_one'].add(i)
            u, v = pair['clear']
            if u != v:
                bins['switches'].add(i)
            if row['center'] and not (u and v):
                bins['harm'].add(i)
            if not row['center'] and (u or v):
                bins['rescue'].add(i)
            if pair['prefix_min'] >= .05:
                bins['valid'].add(i)
                if abs(a-b) >= .01:
                    bins['active'].add(i)
                    bins['lower' if b < a else 'higher'].add(i)
    counts = {axis: {name: dict(roots=len(indices), **{
        key: len(ids.intersection(indices)) for key, ids in sets[axis].items()
    }) for name, indices in groups.items()} for axis in axes}

    # Signed contributions on the original 96 rows. No rescaling by observed or active counts.
    signed = np.zeros(96, dtype=np.int64)
    for category, sign in [('lower', 1), ('higher', -1)]:
        signed[list(sets['drive'][category])] = sign
    signed[groups['front']] *= -1
    numerator = int(signed.sum())
    rng = np.random.default_rng(988)
    sampled = np.zeros(10000, dtype=np.int64)
    for name in strata:
        assert len(groups[name]) == 24
        ix = rng.choice(groups[name], (10000, 24))
        sampled += signed[ix].sum(axis=1)
    interval = np.percentile(sampled / 48, [2.5, 97.5]).tolist()
    drive = counts['drive']
    f, r = drive['front'], drive['rear']
    assert numerator == r['lower'] - r['higher'] - f['lower'] + f['higher']
    passed = (
        min(f['active'], r['active']) >= 12
        and 5*f['higher'] >= 3*f['active']
        and 5*r['lower'] >= 3*r['active']
        and all(drive['front_'+t]['higher'] > drive['front_'+t]['lower']
                and drive['rear_'+t]['lower'] > drive['rear_'+t]['higher']
                for t in ('early', 'late'))
        and numerator >= 12 and interval[0] > 0
        and all(counts[axis]['all']['observed'] >= 88 for axis in axes)
    )
    return dict(arms=counts, ci=interval, difference=numerator/48, passed=passed)


def synthetic():
    """Extreme signs, missing rows at the coverage gate, saturation, and prior breach."""
    table = []
    for i in range(96):
        front = i % 4 < 2
        early = i % 8 < 4
        p = dict(k=5 if early else 8, prefix_min=.05,
                 cost=[0., .01] if front else [.01, 0.], clear=[front, not front])
        table.append(dict(key=f'L{i:02d}', side='front' if front else 'rear',
                          time='early' if early else 'late', center=front,
                          drive=p, steer=dict(p, cost=[0., 0.] if front else [1., 1.])))
    full = independent(table)
    assert full['passed'] and full['difference'] == 2 and full['ci'] == [2., 2.]
    a = full['arms']['drive']['all']
    assert a['rescue'] == a['harm'] == 48 and a['switches'] == 96
    assert full['arms']['steer']['all']['saturated_one'] == 48
    for i in range(8):
        table[i].update(drive=None, steer=None)
    assert independent(table)['passed']
    for axis in ('drive', 'steer'):
        table[9][axis]['prefix_min'] = .049
    table[10]['drive']['cost'] = [0., .009]
    partial = independent(table)
    a = partial['arms']['drive']['all']
    assert (a['observed'], a['valid'], a['active']) == (88, 87, 86)
    assert partial['difference'] == 86/48 and partial['passed']
    table[8].update(drive=None, steer=None)
    assert not independent(table)['passed']
    for row in table:
        row.update(drive=None, steer=None)
    empty = independent(table)
    assert not empty['passed'] and empty['ci'] == [0., 0.]
    return True

"""Paired longitudinal regression. The partner is used exclusively in the loss."""
import math
import numpy as np
import t1067_motion as motion

VARIANTS = ('direct', 'paired')
WINDOW = 12


def design(states, aligned, original, cold):
    assert states.shape == (19, 120) and len(original) == 26
    angles = np.asarray(aligned['angles'][-4:])
    goal = states[-4:, 51:53].astype(float) * 10
    # The fixed goal cancels in the difference. Project into the frame at 3.6 s.
    if cold:
        ray = (goal[:, 0] + 1j * goal[:, 1]) * np.exp(1j * angles)
        forward = (-np.diff(ray) * np.exp(-1j * angles[-1])).real
    else:
        heading = angles - angles[-1]
        forward = -np.diff(goal[:, 0] * np.cos(heading) - goal[:, 1] * np.sin(heading))
    result = np.r_[original, forward]
    assert result.shape == (29,) and np.isfinite(result).all()
    return result.tolist()


def fit(features, labels, ids, cold):
    x = features[ids]
    center, scale = x.mean(0), x.std(0)
    scale[scale < 1e-6] = 1.
    z = np.c_[np.ones(len(ids)), (x - center) / scale]
    count, width = z.shape
    assert count in (128, 192) and np.array_equal(ids ^ 2, ids.reshape(-1, 4)[:, [2, 3, 0, 1]].ravel())
    penalty = np.eye(width)
    penalty[0, 0] = 0.
    weights = {key: np.empty((2, 32, width)) for key in VARIANTS}
    support = []
    for arm in range(2):
        for k in range(32):
            y = labels[ids, arm, k] - motion.BASE[arm, k, 0]
            valid = np.isfinite(y)
            n = int(valid.sum())
            assert n > 0 and (k >= WINDOW or n == count)
            if cold:
                lookup = {int(i): idx for idx, i in enumerate(ids) if valid[idx]}
                pairs = [(idx, lookup[i + 2]) for i, idx in lookup.items() if i % 4 < 2 and i + 2 in lookup]
                dx = np.array([z[j] - z[i] for i, j in pairs]).reshape(-1, width)
                dy = np.array([y[j] - y[i] for i, j in pairs])
            else:
                lo = np.flatnonzero(valid & valid[np.arange(count) ^ 2] & (ids % 4 < 2))
                dx, dy = z[lo + 2] - z[lo], y[lo + 2] - y[lo]
            m = len(dy)
            assert k >= WINDOW or m == count // 2
            support.append([n, m])
            for key, w in weights.items():
                add = key == 'paired' and m > 0
                if cold:
                    left = [z[valid] / math.sqrt(n), .1 * penalty]
                    right = [y[valid] / math.sqrt(n), np.zeros(width)]
                    if add:
                        left.append(dx / math.sqrt(m))
                        right.append(dy / math.sqrt(m))
                    w[arm, k] = np.linalg.lstsq(np.vstack(left), np.concatenate(right), rcond=None)[0]
                else:
                    gram = z[valid].T @ z[valid] + (.01 * n) * penalty
                    rhs = z[valid].T @ y[valid]
                    if add:
                        gram += (n / m) * (dx.T @ dx)
                        rhs += (n / m) * (dx.T @ dy)
                    w[arm, k] = np.linalg.solve(gram, rhs)
    return dict(center=center.tolist(), scale=scale.tolist(), support=support,
                weights={key: val.tolist() for key, val in weights.items()})


def estimate(model, features, cold):
    z = np.r_[1., (np.asarray(features) - model['center']) / model['scale']]
    out = {}
    for key, weight in model['weights'].items():
        if cold:
            extra = [[math.fsum(a * b for a, b in zip(row, z, strict=True))
                      for row in horizon] for horizon in weight]
        else:
            extra = np.asarray(weight) @ z
        out[key] = motion.BASE[:, :, 0] + extra
    return out


def change_pose(reference, longitudinal):
    result = np.array(reference, dtype=float, copy=True)
    result[:, :, 0] = longitudinal
    return result


def forecast(model, base, states, cold):
    if base['components'] is None:
        return {name: {} for name in ('direct', 'paired', 'shadow')}
    features = design(states, base['alignment'], base['design'], cold)
    old = base['motion']
    result = {}
    for key, longitudinal in estimate(model['model'], features, cold).items():
        pose = change_pose(old['pose'], longitudinal)
        values = motion.gaps(base['alignment'], motion.interp(pose, cold), cold)
        q = model['margins'][key]
        if key == 'paired':
            result['shadow'] = motion.decide(dict(value=values, scale=old['scale']), base['reference'], q)
        # The active A arm and common history use the sealed forecast, down to its margin.
        active = values[:2] + base['components'][4:]
        mixed = motion.decide(dict(value=active, scale=old['scale']), base['reference'],
                              q[:2] + model['fixed_a'])
        for field in ('joint', 'adjusted', 'calibrated', 'point'):
            assert mixed[field][1] == base[field][1]
        result[key] = dict(**mixed, longitudinal=longitudinal.tolist())
    return result


def synthetic():
    rng = np.random.default_rng(1072)
    x = rng.normal(size=(128, 29))
    labels = motion.BASE[None, :, :, 0] + rng.normal(size=(128, 2, 32)) * .001
    labels[2::4, :, -1] = np.nan
    labels[3::4, :, -1] = np.nan
    primary, cold = [fit(x, labels, np.arange(128), check) for check in (False, True)]
    for key in VARIANTS:
        np.testing.assert_allclose(primary['weights'][key], cold['weights'][key], atol=1e-11, rtol=0)
    assert primary['support'][-1] == [64, 0]
    pred = estimate(primary, x[0], False)
    assert not np.allclose(pred['paired'], pred['direct'])
    np.testing.assert_allclose(pred['paired'][:, -1], pred['direct'][:, -1])
    return dict(passed=True, no_pair_fallback=True, training_rows=128, solves=256)


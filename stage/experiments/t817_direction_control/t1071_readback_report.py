"""Read sealed T1071 data and quantify longitudinal response on original development folds."""
import fcntl
import io
import json
import math

import numpy as np
from t1071_reader import AUTH, D, OUT, R, ROOT, _sha, _receipt, _retired, guard, read, s
from t1067_motion import BASE
from paper_t1068 import assemble
from paper_t1068.factor import summarize


def development(predictions, observations):
    """Compute errors over all twelve registered short-horizon knots in mm."""
    actual = np.array([[np.asarray(p)[:12, 0] for p in r['poses']] for r in observations]) * 1000
    fitted = np.asarray([r['pose'] for r in predictions])[:, :, :12, 0] * 1000
    nominal = np.broadcast_to(BASE[:, :12, 0] * 1000, actual.shape)
    assert actual.shape == fitted.shape == (192, 2, 12)
    assert [r['i'] for r in predictions] == [r['i'] for r in observations] == list(range(192))

    output = {}
    for batch, ids in [(1048, np.arange(64)), (1051, np.arange(64, 128)),
                       (1054, np.arange(128, 192)), ('all', np.arange(192))]:
        slow = ids[ids % 4 < 2]
        fast = slow + 2
        observed = actual[fast] - actual[slow]
        estimated = fitted[fast] - fitted[slow]
        rms = lambda a: np.sqrt((a ** 2).mean(axis=(0, 2))).tolist()
        between_arms = lambda a: a[ids, 0] - a[ids, 1]
        output[str(batch)] = {
            'pairs': len(slow),
            'rear_speed_pair_observed_rms_mm': rms(observed),
            'rear_speed_pair_predicted_rms_mm': rms(estimated),
            'rear_speed_pair_error_rmse_mm': rms(estimated - observed),
            'nominal_action_difference_mae_mm': float(abs(between_arms(nominal - actual)).mean()),
            'predicted_action_difference_mae_mm': float(abs(between_arms(fitted - actual)).mean()),
        }
    return output


def verify_pairs_and_layouts():
    for batch in (1048, 1051, 1054):
        cards = read(D / f'T{batch}_FACTOR_AUTHORIZATION.json')['cards']
        for i in range(64):
            if i % 4 >= 2:
                continue
            a, b = (cards[f'L{k:02d}'] for k in (i, i + 2))
            assert all(a[k] == b[k] for k in ('pose', 'goal', 'org', 'radii', 'policy_sha'))
            assert a['paths'][::2] == b['paths'][::2] and a['paths'][1][0] == b['paths'][1][0]
            assert abs(a['paths'][1][1][2]) < abs(b['paths'][1][1][2])
    previous = []
    for batch in (1048, 1051, 1054, 1058, 1062, 1063, 1066, 1068, 1070):
        path, = D.glob(f'T{batch}_*_AUTHORIZATION.json')
        for c in read(path)['cards'].values():
            previous.extend((c['pose'][:2], c['goal']))
    new = read(AUTH)
    distance = min(math.dist(p, q) for c in new['cards'].values()
                   for p in (c['pose'][:2], c['goal']) for q in previous)
    assert distance > 1e-6
    return distance


def plot_permissions(records, forecasts):
    """Display all arm decisions, including failures near the clearance threshold."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.2), sharex=True, sharey=True)
    extent = max(54., 1.12*max(abs(1000*(v-.05)) for row, pred in zip(records,forecasts)
                                  for v in [min(row['arms'][2]['gaps']), min(row['arms'][3]['gaps']), *pred['adjusted']]))
    colors = ['#257477', '#be4938', '#c78920']
    for j, (axis, name) in enumerate(zip(axes, ['U   Restore drive', 'A   Reduce drive'])):
        measured = np.array([min(r['arms'][3-j]['gaps']) for r in records])
        qualified = np.array([r['arms'][3-j]['arrive'] for r in records]) & (measured >= .05)
        lower = np.array([r['adjusted'][j] for r in forecasts])
        allowed = np.array([r['calibrated'][j] for r in forecasts])
        assert np.array_equal(allowed, lower > .05 + 1e-12)
        masks = (allowed == qualified, allowed & ~qualified, ~allowed & qualified)
        labels = ('Correct', 'False permission', 'Missed safe action')
        for mask, color, label, marker in zip(masks, colors, labels, ('o', 'X', '^')):
            axis.scatter(1000*(measured[mask]-.05), 1000*(lower[mask]-.05), s=33,
                         color=color, marker=marker, alpha=.8, label=label)
        for i in np.flatnonzero(masks[1]):
            axis.annotate(f'L{i:02}', (1000*(measured[i]-.05), 1000*(lower[i]-.05)),
                          xytext=(5,4), textcoords='offset points', fontsize=7)
        axis.axhline(0, color='0.4', lw=.8)
        axis.axvline(0, color='0.4', lw=.8)
        axis.set(xscale='symlog', yscale='symlog', xlim=(-extent,extent), ylim=(-extent,extent),
                 title=name, xlabel='Measured clearance minus 50 mm')
        ticks = [-30,-3,0,3,30]
        axis.set_xticks(ticks, labels=list(map(str,ticks)))
        axis.set_yticks(ticks, labels=list(map(str,ticks)))
        axis.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Predicted lower clearance minus 50 mm')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=3, frameon=False)
    fig.subplots_adjust(bottom=.23, left=.11, right=.97, top=.88)
    image = D/'T1071_PERMISSIONS.png'
    buffer = io.BytesIO()
    fig.savefig(buffer, format='png', dpi=180)
    plt.close(fig)
    if image.exists():
        assert image.read_bytes() == buffer.getvalue()
    else:
        with image.open('xb') as stream:
            stream.write(buffer.getvalue())
    return _sha(image)


def main():
    s.pilot.OUT, s.pilot.AUTH = OUT, AUTH
    guard()
    reg = read(AUTH)
    assert _retired(reg['service_pid'], reg['service_ticks'])
    assert not list(OUT.glob('FAIL*'))
    starts = list(OUT.rglob('START.json'))
    for path in starts:
        who = read(path)
        assert _retired(who['pid'], who['ticks'])
        assert who['auth'] == _sha(AUTH) and read(path.parent/'END.json')['state'] == 'PASS'
    receipt = _receipt(OUT, AUTH, guard)
    s.leases.verify_inputs(reg)
    dev = R/'t1067_pose'
    development_receipt = _receipt(dev, D/'T1067_POSE_AUTHORIZATION.json', guard)
    results = development(read(dev/'estimate/RESULT.json')['rows'], read(dev/'observations/RESULT.json'))
    cold = development(read(dev/'audit/RESULT.json')['summary']['rows'], read(dev/'labels/RESULT.json'))
    for batch in results:
        for key in results[batch]:
            np.testing.assert_allclose(results[batch][key], cold[batch][key], atol=1e-8, rtol=0)
    nearest = verify_pairs_and_layouts()

    audit = read(OUT/'recount/RESULT.json')
    assert audit['state'] == 'AUDIT_PASS' and audit['actor_updates'] == audit['fit'] == 0
    assert read(OUT/'seal/RESULT.json')['sha'] == _sha(OUT/'FORECAST.json')
    assert (OUT/'seal/END.json').stat().st_mtime_ns < (OUT/'score/START.json').stat().st_mtime_ns
    records = assemble.data(OUT)
    contrasts = summarize(records)
    p = read(OUT/'FORECAST.json')['rows']
    truth = np.array([r['target'] for r in records])
    predicted = np.array([v['motion']['pose'] for v in p])[:, :, :12]
    actual_gaps = np.array([r['arms'][3]['future'] + r['arms'][2]['future'] for r in records])
    forecasts = {'motion': np.asarray([v['components'][2:] for v in p]),
                 'straight': np.asarray([v['straight']['components'][2:] for v in p])}
    pose = {name: np.linalg.norm((value - truth)[:, :, :, :2], axis=-1).mean(axis=(0, 2)).tolist()
            for name, value in [('motion', predicted), ('straight', BASE[None, :, :12])]}
    for name, group in [('motion', audit['stats']), ('straight', audit['extra']['straight'])]:
        v = contrasts['rear'][name]
        assert v['caught'] == [a for a, b in group['tables']['calibrated']['swap']]
        assert len(v['fake']) == group['events']['swap']['false']
        assert abs(v['rmse'] - 1000 * group['ranks']['joint']['rmse']) < 1e-7
    counts = {k: {m: {key: v[key] if key == 'rmse' else len(v[key]) for key in
                       ['swap', 'caught', 'fake', 'four', 'reverse', 'rev_hit', 'stable', 'preserved', 'same', 'same_hit', 'tied', 'rmse']}
                  for m, v in table.items()} for k, table in contrasts.items()}
    plot_sha = plot_permissions(records, p)
    return dict(figure_sha=plot_sha, development=results, position_ade_mm={k: [1000*x for x in v] for k,v in pose.items()},
                future_clearance_mae_mm={k: (1000*abs(v-actual_gaps)).mean(axis=0).tolist() for k,v in forecasts.items()},
                contrasts=counts, rear_swap_pairs=audit['stats']['swap'],
                rear_false_swap_starts=contrasts['rear']['motion']['fake'],
                source_receipt=receipt, development_receipt=development_receipt, stage_identities=len(starts), nearest_prior_point_m=nearest,
                development_inputs={str(f.relative_to(ROOT)): _sha(f) for f in (
                    dev/'estimate/RESULT.json', dev/'observations/RESULT.json', dev/'labels/RESULT.json', dev/'audit/RESULT.json')},
                recount_sha=_sha(OUT/'recount/RESULT.json'), forecast_sha=_sha(OUT/'FORECAST.json'),
                actor_updates=0, fits=0, remote_readback=False)


if __name__ == '__main__':
    with (R/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        result = main()
        folder = R/'t1071_paper'
        folder.mkdir(exist_ok=True)
        output = folder/'NUMERICAL_CHECK.json'
        if output.exists():
            assert read(output) == result
        else:
            with output.open('x') as stream:
                json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write('\n')

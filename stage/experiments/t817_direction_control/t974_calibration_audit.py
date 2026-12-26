"""Read-only attribution of frozen T974 scores. No new decisions or model fitting."""
import fcntl
import numpy as np

from t974_report import raw, out, names, R, cal, fixed, read, write


def explain():
    cal.guard()
    review = raw / 'review/RESULT.json'
    assert fixed.sha(review) == fixed.sha(raw / 'predict/RESULT.json')
    p = read(review)
    assert p['keys'] == [f'P{k:03d}{suffix}' for k in range(128) for suffix in 'ab']
    y = np.asarray(p['truth'])[128:192]
    info = dict(review_sha=fixed.sha(review), partition='P064-P095', rank=30,
                calibration_unsafe=int((y < .05).sum()), models={})
    for name in ('whole', 'split'):
        m = np.asarray(p['models'][name]['predicted_segments'])[128:192]
        assert m.shape == (64, 4, 2) and y.shape == (64, 4)
        score = m.min(2)
        d = score - y
        maxima = np.maximum(0., d.reshape(32, 8).max(1))
        q = float(sorted(maxima)[29])
        assert maxima.tolist() == p['calibration'][name]['pair_scores']
        assert q == p['calibration'][name]['q']
        def rows(mask):
            return [dict(key=p['keys'][128+i], arm=names[j], outputs_cm=(m[i,j]*100).tolist(),
                         actual_cm=float(100*y[i,j]), score_cm=float(100*score[i,j]),
                         overestimate_cm=float(100*d[i,j]), safe=bool(y[i,j] >= .05))
                    for i,j in np.argwhere(mask)]
        at_rank = (d == q) & (maxima.repeat(2)[:,None] == q)
        info['models'][name] = dict(q_cm=q*100, controlling_examples=rows(at_rank),
                                    raw_unsafe_releases=rows((y < .05) & (score >= .05)))
    # Compare actual margins of the same feasible starts, without testing
    # any new subtraction or imputing counterfactual acceptance decisions.
    test_truth = np.asarray(p['truth'])[192:]
    safe = test_truth >= .05
    assert safe.shape == (64, 4)
    best = {}
    for name in ('whole', 'split'):
        pred = np.asarray(p['details'][name+'_raw']['pred'])
        best[name] = np.where(safe, pred, -np.inf).max(axis=1)
    idx = [p['keys'][192:].index(k) for k in p['lost']]
    delta = (best['split'][idx] - best['whole'][idx])*100
    shift = info['models']['split']['q_cm'] - info['models']['whole']['q_cm']
    info['lost_starts'] = dict(keys=p['lost'], count=len(idx),
        increased_subtraction_cm=shift,
        best_true_safe_raw_difference_cm=delta.tolist(),
        best_true_safe_raw_not_lower=int((delta >= 0).sum()),
        absolute_raw_change_less_than_subtraction_increase=int((abs(delta) < shift).sum()))
    return info


if __name__ == '__main__':
    with (R / '.stage_writer.lock').open('rb') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write(out / 'CALIBRATION.json', explain())

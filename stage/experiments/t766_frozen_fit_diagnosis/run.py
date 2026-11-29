"""One frozen, saved-history diagnosis; no backward, optimizer or simulator."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
DOC = ROOT / 'stage/docs/weekend_20261127_29/t766'
OUT = ROOT / 'stage/runs/t766_frozen_fit_diagnosis'


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as file:
        for block in iter(lambda: file.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    blob = json.dumps(value, indent=2, allow_nan=False).encode() + b'\n'
    assert len(blob) < 100000
    assert sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()) + len(blob) < 262144
    with Path(path).open('xb') as file:
        file.write(blob)


def integrity():
    for name, digest, size, stamp in read(HERE / 'inputs.json'):
        s = Path(name).stat()
        assert (s.st_size, s.st_mtime_ns) == (size, stamp), name
        assert sha(name) == digest, name


def guard(stop):
    assert time.time() < stop
    assert not (DOC.parent / 'extension_until_monday/USER_STOP.json').exists()
    assert sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()) < 262144


def controls_and_resources():
    expected = {'stage-monday-extension-deadline.service': ('114984', '3996772'),
                'stage-monday-extension-awake.service': ('114986', '3996774')}
    status = subprocess.check_output(['systemctl', '--user', 'show', *expected,
                                     '-pId', '-pMainPID', '-pActiveState'], text=True)
    for block in status.strip().split('\n\n'):
        row = dict(line.split('=', 1) for line in block.splitlines())
        pid = row['MainPID']
        ticks = Path('/proc/'+pid+'/stat').read_text().rsplit(')', 1)[1].split()[19]
        assert (pid, ticks) == expected[row['Id']] and row['ActiveState'] == 'active'
        assert Path('/proc/'+pid+'/cgroup').read_text().strip().endswith('/'+row['Id'])
    sys.path.insert(0, str(ROOT / 'stage/experiments/t698_cross_representation_success'))
    import t698_resources
    t698_resources.resources()  # Phase process-resource metadata only.


def main(mode):
    started = time.time()
    p = read(HERE / 'protocol.json')
    stop = read(DOC / 'AUTHORIZATION.json')['preparation_stop'] if mode == 'preflight' else p['stops']['audit_stop' if mode == 'audit' else 'main_stop']
    guard(stop)
    integrity()
    controls_and_resources()
    os.sched_setaffinity(0, {15})
    sys.path.insert(0, str(ROOT / 'stage/experiments/t765_success_consolidation'))
    import t765_actor as A
    import numpy as np
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    # Fail closed if a future edit accidentally enables any optimization path.
    def forbidden(*args, **kwargs):
        raise RuntimeError('T766 forbids backward and optimizer steps')
    torch.Tensor.backward = forbidden
    torch.autograd.backward = forbidden
    torch.optim.Adam.step = forbidden
    torch.optim.SGD.step = forbidden
    # The saved study protocol is a delta over the immutable runtime template.
    # Assemble configuration only; this does not call the old study's guard/run.
    protocol = A.C.runtime(read(p['candidate_protocol']))
    q = A.frozen(protocol, p['candidate_checkpoint'])
    before = A.digest(q.state_dict())
    assert not any(t.requires_grad for t in q.parameters())
    nforward = 0

    def reconstruct(policy, arrays):
        nonlocal nforward
        hidden = torch.zeros((1, 1, 64), dtype=torch.float64)
        fs, bs, ls = [], [], []
        with torch.inference_mode():
            for i, state in enumerate(arrays['states']):
                if i % 32 == 0:
                    guard(stop)
                normal = policy.normalized(torch.tensor(state[None]))
                current, hidden = policy.core(policy.encoder(normal)[None], hidden)
                fs.append(torch.cat([current[0], normal], -1).numpy().copy()[0])
                bs.append(policy._base_location(current[0], normal).numpy().copy()[0])
                ls.append(policy.location(current[0], normal).numpy().copy()[0])
                nforward += 1
                assert nforward <= p['max_forward_decisions']
        return np.array(fs), np.array(bs), np.array(ls)

    if mode == 'preflight':
        row = next(r for r in p['records'] if r['key'] == 't765_0')
        with np.load(row['path'], allow_pickle=False) as d:
            arrays = {'states': d['states'][:2].copy()}
            expected = d['locations'][:2].copy()
        _, _, actual = reconstruct(q, arrays)
        assert np.array_equal(actual, expected)
        assert A.digest(q.state_dict()) == before
        save(DOC / 'PREFLIGHT.json', dict(state='PASS', seconds=time.time()-started,
             frozen_forward_decisions=nforward, native=0, backward=0, optimizer=0,
             exact_saved_locations=True, input_count=len(read(HERE / 'inputs.json'))))
        return

    def distribution(x):
        x = np.asarray(x, dtype=np.float64)
        if not x.size:
            return None
        return dict(mean=float(x.mean()), p50=float(np.quantile(x, .5)),
                    p90=float(np.quantile(x, .9)), p99=float(np.quantile(x, .99)), maximum=float(x.max()))

    def error_summary(target, prediction, base, mask):
        if not mask.any():
            return dict(decisions=0)
        raw_error = prediction[mask] - target[mask]
        executed_error = np.clip(prediction[mask], -1, 1) - np.clip(target[mask], -1, 1)
        required = target[mask] - base[mask]
        excess = required - np.clip(required, -.3, .3)
        return dict(decisions=int(mask.sum()), raw_MSE=float((raw_error**2).mean()),
                    executed_MSE=float((executed_error**2).mean()),
                    raw_abs_error_each=[distribution(abs(raw_error[:, c])) for c in range(2)],
                    bound_exceed_coordinate_fraction=float((abs(required) > .3).mean()),
                    relaxed_bound_MSE=float((excess**2).mean()),
                    candidate_near_bound_coordinate_fraction=float((abs(prediction[mask]-base[mask]) > .285).mean()))

    def arr_digest(*arrays):
        h = hashlib.sha256()
        for a in arrays:
            h.update(str((a.shape, str(a.dtype))).encode())
            h.update(a.tobytes())
        return h.hexdigest()

    packs = {}
    metrics = []
    for r in p['records']:
        guard(stop)
        with np.load(r['path'], allow_pickle=False) as saved:
            a = {key: saved[key].copy() for key in saved.files}
        feature, base, prediction = reconstruct(q, a)
        n = len(prediction)
        times = np.r_[0, np.cumsum(a['native_counts'][:-1])] * p['native_dt']
        near = a['states'][:, 17:117].min(axis=1) < p['near_lidar_threshold_m']
        own = r['key'] in p['own_record_keys']
        if own:
            assert np.array_equal(prediction, a['locations']), r['key']
            assert np.array_equal(np.clip(prediction, -1, 1).astype(np.float32), a['actions'])
        point_error = ((prediction-a['raw_actions'])**2).mean(axis=1)
        worst = np.argsort(point_error, kind='stable')[-5:][::-1]
        entry = dict(key=r['key'], sector=r['row_ref']['task']['start_sector'],
                     native_success=r['row_ref']['success'], own_history=own, decisions=n,
                     feature_prediction_SHA=arr_digest(feature, base, prediction),
                     all=error_summary(a['raw_actions'], prediction, base, np.ones(n, bool)),
                     lidar_under_point3=error_summary(a['raw_actions'], prediction, base, near),
                     lidar_other=error_summary(a['raw_actions'], prediction, base, ~near),
                     first10seconds=error_summary(a['raw_actions'], prediction, base, times < 10),
                     worst5=[dict(index=int(i), seconds=float(times[i]), raw_MSE=float(point_error[i]),
                         lidar_min=float(a['states'][i, 17:117].min()), required_residual=(a['raw_actions'][i]-base[i]).tolist(),
                         prediction=prediction[i].tolist(), target=a['raw_actions'][i].tolist()) for i in worst])
        metrics.append(entry)
        packs[r['key']] = dict(row=r, a=a, feature=feature, base=base, prediction=prediction, times=times, metric=entry)

    # Validate the original retained model on its own deterministic success.
    sys.path.insert(0, str(ROOT / 'stage/experiments/t763_native_ppo_acquisition'))
    import t763_actor as Old
    old = Old.frozen(A.C.runtime(read(p['t763_protocol'])), p['t763_checkpoint'])
    ref = packs[p['preserved_success_key']]
    _, _, old_prediction = reconstruct(old, ref['a'])
    assert np.array_equal(old_prediction, ref['a']['locations'])
    assert not any(t.requires_grad for t in old.parameters())

    def nearest(left, right):
        # Fixed RMS metric on actual causal head inputs; block to bound RAM.
        distances, indices = [], []
        for start in range(0, len(left), 16):
            guard(stop)
            square = ((left[start:start+16, None, :] - right[None, :, :])**2).mean(axis=2)
            index = square.argmin(axis=1)
            distances.extend(np.sqrt(square[np.arange(len(index)), index]).tolist())
            indices.extend(index.tolist())
        return np.array(distances), np.array(indices)

    conflicts = []
    keys = p['source_demonstration_keys']
    for i, first in enumerate(keys):
        for second in keys[i+1:]:
            x, y = packs[first], packs[second]
            distance, match = nearest(x['feature'], y['feature'])
            raw = abs(x['a']['raw_actions'] - y['a']['raw_actions'][match]).max(axis=1)
            executed = abs(x['a']['actions'] - y['a']['actions'][match]).max(axis=1)
            noise = abs((x['a']['raw_actions']-x['a']['locations']) -
                        (y['a']['raw_actions']-y['a']['locations'])[match]).max(axis=1)
            conflicts.append(dict(first=first, second=second, directional_nearest=True,
                same_sector=x['metric']['sector']==y['metric']['sector'], distance=distribution(distance),
                thresholds=[dict(RMS=t, close_count=int((distance<t).sum()),
                    raw_action_gap_gt_point1=int(((distance<t)&(raw>.1)).sum()),
                    executed_action_gap_gt_point1=int(((distance<t)&(executed>.1)).sum()),
                    noise_residual_gap=distribution(noise[distance<t])) for t in p['condition_conflict_thresholds_RMS']]))

    drifts = []
    for own_key, demo_keys in [('t765_0',['t764_4','t764_8','t764_12']),
                               ('t765_1',['t764_9','t764_13']), ('t765_2',['t763_25'])]:
        x = packs[own_key]
        for demo_key in demo_keys:
            y = packs[demo_key]
            for field in ['initial_native_integration','scene_sha256','task_goal_xy']:
                assert np.array_equal(x['a'][field], y['a'][field]), (own_key,demo_key,field)
            n = min(len(x['times']), len(y['times']))
            assert np.array_equal(x['times'][:n], y['times'][:n])
            xy = np.linalg.norm(x['a']['poses'][:n,:2]-y['a']['poses'][:n,:2], axis=1)
            gap = abs(x['a']['actions'][:n]-y['a']['actions'][:n]).max(axis=1)
            firsts = []
            for threshold in p['trajectory_XY_thresholds_m']:
                index = np.flatnonzero(xy > threshold)
                firsts.append(dict(threshold_m=threshold, first_seconds=None if not len(index) else float(x['times'][index[0]])))
            distance, index = nearest(x['feature'], y['feature'])
            action_difference = np.flatnonzero(gap > 1e-6)
            drifts.append(dict(candidate=own_key, reference=demo_key, same_reset_exact=True,
                common_duration_seconds=float(x['times'][n-1]), common_decisions=n,
                aligned_XY_gap=distribution(xy), first_XY_exceed=firsts,
                first_executed_action_gap_gt_1e_minus6_seconds=None if not len(action_difference) else float(x['times'][action_difference[0]]),
                nearest_feature_RMS=distribution(distance),
                nearest_reference_time_offset_seconds=distribution(abs(x['times']-y['times'][index])),
                candidate_final_remaining_m=x['row']['row_ref']['remaining_m'],
                reference_final_remaining_m=y['row']['row_ref']['remaining_m']))

    balanced = {}
    for sector in [0, 2]:
        rows = [packs[key]['metric']['all'] for key in keys if packs[key]['metric']['sector']==sector]
        balanced[str(sector)] = dict(raw_MSE=sum(r['raw_MSE'] for r in rows)/len(rows),
            relaxed_bound_MSE=sum(r['relaxed_bound_MSE'] for r in rows)/len(rows))
    result = dict(state='COMPLETE_FROZEN_DIAGNOSIS', records=metrics,
        original_T763_success_locations_exact=True, cross_episode_nearest_descriptions=conflicts,
        same_reset_drift_descriptions=drifts, sector_equal_episode_loss=balanced,
        equal_sector_loss=sum(x['raw_MSE'] for x in balanced.values())/2,
        frozen_forward_decisions=nforward, native=0, backward=0, optimizer=0,
        original_model_unchanged=A.digest(q.state_dict())==before,
        caveats=['Nearest histories are not identical states or counterfactual correct actions',
                 'No causal attribution of closed-loop error from descriptive temporal alignment',
                 'Cross-episode raw-action differences include recorded exploration',
                 'No new native success or trained candidate'])
    assert result['original_model_unchanged']
    assert abs(result['equal_sector_loss']-read(ROOT/'stage/runs/t765_success_consolidation/fit.json')['final_loss']) < 1e-14
    integrity()
    controls_and_resources()
    guard(stop)
    if mode == 'audit':
        assert result == read(OUT / 'diagnosis.json'), 'independent recomputation mismatch'
        save(DOC / 'AUDIT.json', dict(state='PASS', seconds=time.time()-started,
             exact_all_metrics=True, frozen_forward_decisions=nforward, input_count=len(read(HERE/'inputs.json')),
             native=0, backward=0, optimizer=0))
    else:
        save(OUT / 'diagnosis.json', result)
        save(OUT / 'COST.json', dict(seconds=time.time()-started, frozen_forward_decisions=nforward,
             native=0, backward=0, optimizer=0))


if __name__ == '__main__':
    mode = sys.argv[1]
    try:
        main(mode)
    except BaseException:
        save(DOC / ('FAILURE_'+mode+'.json'), dict(state='FAILED', error=traceback.format_exc(),
             epoch=time.time(), no_automatic_retry=True, native=0, backward=0, optimizer=0))
        raise

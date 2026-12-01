"""Check the proposed replay weights using archived data and disposable tensors."""
import io
import json
from pathlib import Path
import time

import seed3_branch as branch

P = branch.P
BASELINE = P.RUNS / 't786_ppo_retention_baseline'
DOC = branch.BASE
TRAIN_IDS = ('t502_field_sector0_offset1', 't502_field_sector7_offset2')
OLD_IDS = ('dev_task6_21', 'hold_task6_06')
NEW_IDS = ('t502_field_sector2_offset1', 't502_field_sector5_offset1')
FIXTURE_SEEDS = (2026113026, 2026113027, 2026113028, 2026113029)


def verified(path, inventory):
    (row,) = [row for row in inventory if P.ROOT / row['path'] == path]
    return P.checked(row)


def load_label(logic, seed, cut, candidate, doc, run):
    result = P.read(doc / 'RESULTS.json')
    receipt = P.read(doc / 'EVIDENCE_REMOTE_RECEIPT.json')
    assert result['independent_audit'] and result['result']['branch']['safe']
    assert receipt['state'] == 'FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED'
    assert result['result']['state'] == ('SINGLE_HOLD_RECOVERY' if seed == 3 else 'CONTROL_LABEL_QUALIFIED')
    inventory = P.read(doc / 'evidence_sync/INVENTORY.json')['files']
    path = verified(run / 'branch_0.npz', inventory)
    a = logic.load(path)
    assert a['seed'].tolist() == [66920261120, seed]
    assert a['task'].item() == P.TASK
    assert int(a['intervention_index']) == cut and int(a['intervention_physics']) == 100
    logic.record_audit.structure(a, intervention=cut)
    logic.record_audit.causal(a, candidate, logic.L.torch, intervention=cut)
    if seed == 3:
        assert path.read_bytes() == verified(run / 'branch_1.npz', inventory).read_bytes()
    return a, P.sha(path.read_bytes())


def one_adam_step(torch, parameters, gradients, checkpoint):
    from torch.optim import _functional

    group, = checkpoint['param_groups']
    assert len(group['params']) == len(parameters)
    assert group['lr'] == 3e-5 and not any(group[k] for k in ('amsgrad', 'weight_decay', 'maximize',
                                                              'foreach', 'fused', 'capturable', 'differentiable'))
    states = [checkpoint['state'][i] for i in group['params']]
    before = [p.detach().clone() for p in parameters]
    after = [p.clone() for p in before]
    steps = [s['step'].clone() for s in states]
    exp_avg = [s['exp_avg'].clone() for s in states]
    exp_avg_sq = [s['exp_avg_sq'].clone() for s in states]
    beta1, beta2 = group['betas']
    _functional.adam(after, gradients, exp_avg, exp_avg_sq, [], steps,
                     amsgrad=False, beta1=beta1, beta2=beta2, lr=group['lr'],
                     weight_decay=0, eps=group['eps'], maximize=False,
                     foreach=False, fused=False)
    for p, updated, grad, state in zip(before, after, gradients, states, strict=True):
        n = int(state['step']) + 1
        m = beta1 * state['exp_avg'] + (1-beta1) * grad
        v = beta2 * state['exp_avg_sq'] + (1-beta2) * grad.square()
        expected = p - group['lr'] * (m / (1-beta1**n)) / ((v / (1-beta2**n)).sqrt() + group['eps'])
        torch.testing.assert_close(updated, expected, rtol=0, atol=5e-16)
    return torch.cat([p.flatten() for p in after]), torch.cat([(p-q).flatten() for p, q in zip(after, before)])


def replay_features(logic, q):
    L, np = logic.L, logic.np
    torch = L.torch
    labels = [(3, 20, DOC / 'seed3_single_hold/reset_path_repair', P.RUNS / 't792_seed3_single_hold_repaired'),
              (1, 22, DOC / 'seed1_control_label', P.RUNS / 't792_seed1_control_label')]
    records, label_hashes = [], {}
    for seed, cut, doc, run in labels:
        a, label_hashes[seed] = load_label(logic, seed, cut, q, doc, run)
        features = L.M.features(q, {key: a[key][:cut+1] for key in ('states', 'actions')}, P.TASK, None)
        location = L.M.location(q, features)[-1]
        prediction = (location + .05 * torch.from_numpy(a['innovation'])).clamp(-1, 1)
        assert logic.same(prediction.detach().float().numpy(), a['candidate_command'])
        records.append((features, torch.from_numpy(a['innovation']), torch.from_numpy(a['reference_command'])))

    nominal = P.checked(dict(
        path='stage/runs/t666_failure_full_history/episodes/0000_dev_task6_20_reference.npz',
        sha256='c3fbb73cfcc084a7d602ad777b1a6358b5ae7c12d1930d653ea39daef5e84602'))
    nominal_record = logic.load(nominal)
    assert nominal_record['end_flags'][-1].tolist() == [0, 1, 0]
    nominal_features = L.M.features(q, nominal_record, P.TASK, P.sha(nominal.read_bytes()))
    return nominal_features, records, label_hashes


def replay_penalty(L, q, replay, weights):
    nominal_features, records, _ = replay
    nominal_term = (L.M.location(q, nominal_features).clamp(-1, 1)
                    - nominal_features['target']).square().mean() / .2**2
    terms = [((L.M.location(q, features)[-1] + .05*noise).clamp(-1, 1)
              - target).square().mean() / .2**2 for features, noise, target in records]
    label_loss = (weights[0]*terms[0] + weights[1]*terms[1]) / sum(weights)
    return 10*(.5*nominal_term + .5*label_loss)


def main():
    start = time.monotonic()
    logic = branch.R.load_logic()
    L, np = logic.L, logic.np
    torch = L.torch
    contract_doc = P.ROOT / 'stage/docs/day_20261130/t786'
    report = P.read(contract_doc / 'RESULTS.json')
    manifest = P.read(P.MANIFEST)
    assert P.sha(P.MANIFEST.read_bytes()) == P.MANIFEST_SHA
    checkpoint_path = P.checked(manifest['candidate'])
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    assert report['independent_audit'] and checkpoint['base'] == L.C.LOCK
    assert L.M.digest(checkpoint) == report['baseline']['batch_state_hashes'][-1]
    q = L.make_actor()
    L.set_adapters(q, checkpoint['adapters'])
    assert q.phash() == checkpoint['policy_hash']
    q.drive_adapter.requires_grad_(True)
    q.steer_adapter.requires_grad_(True)
    parameters = L.M.L.variables(q)
    assert sum(p.numel() for p in parameters) == 11906
    assert all(int(s['step']) == 16 for s in checkpoint['actor_opt']['state'].values())
    fixed = L.M.L.fixed_hash(q)
    replay = replay_features(logic, q)

    contract_path = contract_doc / 'INPUT_CONTRACT.json'
    assert P.sha(contract_path.read_bytes()) == P.read(contract_doc / 'AUTHORIZATION.json')['input_contract_sha256']
    tasks = P.read(contract_path)['tasks']
    assert all(report['baseline']['ordered_outcomes'][i]['safe'] for i in (16, 17, 20, 21))
    caps = {}
    for name in TRAIN_IDS + OLD_IDS + NEW_IDS:
        entry = tasks[name]
        job = entry['job']
        assert job['id'] == name
        reset = Path(job['exact_snapshot'])
        assert reset.is_absolute() and P.sha(reset.read_bytes()) == entry['reset_snapshot_sha256']
        caps[name] = job['case']['step_cap']
    assert 2 * sum(caps.values()) == 429742
    value = L.M.Value(L.C.read(L.C.BASE)['baseline_seed']).requires_grad_(False)
    value.load_state_dict(checkpoint['value'])
    common_terms, sizes = [], []
    for i, (task, seed) in enumerate(zip((TRAIN_IDS[0], TRAIN_IDS[0], TRAIN_IDS[1], TRAIN_IDS[1]),
                                          FIXTURE_SEEDS, strict=True), start=12):
        path = P.checked(dict(path=str((BASELINE / f'episode_{i:02d}.npz').relative_to(P.ROOT)),
                              sha256=report['baseline']['raw_hashes'][i]))
        a = logic.load(path)
        assert a['task'].item() == task
        g = L.M.features(q, a, task, P.sha(path.read_bytes()))
        mean = L.M.location(q, g)
        with torch.no_grad():
            z = torch.from_numpy(np.random.default_rng(seed).normal(size=mean.shape))
            raw = mean + .05 * z
            old = L.density(mean, raw)
            outcome = report['baseline']['ordered_outcomes'][i]
            advantage = float(outcome['safe']) - float(outcome['collision']) - value(g['f'])
        ratio = (L.density(mean, raw) - old).exp()
        assert torch.equal(ratio, torch.ones_like(ratio))
        common_terms.append(torch.minimum(ratio*advantage, ratio.clamp(.8, 1.2)*advantage).sum()/512)
        n = len(a['states'])
        fixture = {key: np.resize(val, (642, *val.shape[1:])) if val.ndim and val.shape[0] == n else val
                   for key, val in a.items()}
        buf = io.BytesIO()
        np.savez(buf, **fixture)
        sizes.append(buf.tell())
    assert max(sizes) <= L.C.SLOT
    common = -torch.stack(common_terms).mean()

    def trial(weights, common_scale=1):
        objective = common_scale*common + replay_penalty(L, q, replay, weights)
        gradients = torch.autograd.grad(objective, parameters, retain_graph=True)
        clones = [p.detach().clone().requires_grad_(True) for p in parameters]
        for p, g in zip(clones, gradients, strict=True):
            p.grad = g.detach().clone()
        norm = torch.nn.utils.clip_grad_norm_(clones, 1., error_if_nonfinite=True)
        clipped = [p.grad for p in clones]
        after, delta = one_adam_step(torch, clones, clipped, checkpoint['actor_opt'])
        return after, delta, torch.cat([g.flatten() for g in clipped]), float(norm)

    uniform, uniform_delta, uniform_grad, uniform_norm = trial((1,1))
    duplicate, _, duplicate_grad, _ = trial((2,2))
    weighted, weighted_delta, weighted_grad, weighted_norm = trial((2,1))
    assert torch.equal(uniform, duplicate) and torch.equal(uniform_grad, duplicate_grad)
    delta = weighted_delta - uniform_delta
    assert not torch.equal(weighted, uniform) and delta.norm().item() > 0
    # Exercise actual scaling in the clip with a common test-only multiplier.
    stress_u, _, stress_grad_u, stress_norm_u = trial((1,1), common_scale=16)
    stress_w, _, stress_grad_w, stress_norm_w = trial((2,1), common_scale=16)
    assert min(stress_norm_u, stress_norm_w) > 1
    assert max(stress_grad_u.norm().item(), stress_grad_w.norm().item()) <= 1
    assert not torch.equal(stress_u, stress_w)
    assert fixed == L.M.L.fixed_hash(q) and q.phash() == checkpoint['policy_hash']
    assert P.sha(checkpoint_path.read_bytes()) == manifest['candidate']['sha256']
    result = dict(
        state='ZERO_PHYSICS_FIXTURE_PASS', fixture='Archived observations and outcomes with new synthetic draws',
        native=0, physics=0, optimizer_steps=0, functional_adam_evaluations=5,
        archived_reset_checks=len(caps),
        labels_sha256=replay[2], checkpoint_sha256=manifest['candidate']['sha256'],
        same_weights_bitwise=True, checked_actor_parameters=uniform.numel(),
        uniform_raw_grad_l2=uniform_norm, weighted_raw_grad_l2=weighted_norm,
        clipped_gradient_difference_l2=(weighted_grad-uniform_grad).norm().item(),
        differing_updated_parameters=int((uniform != weighted).sum().item()),
        parameter_update_difference_l2=delta.norm().item(),
        parameter_update_difference_max_abs=delta.abs().max().item(),
        uniform_parameter_update_l2=uniform_delta.norm().item(),
        weighted_parameter_update_l2=weighted_delta.norm().item(),
        active_clipping_stress=dict(
            common_gradient_scale=16, uniform_raw_grad_l2=stress_norm_u,
            weighted_raw_grad_l2=stress_norm_w, uniform_clipped_grad_l2=stress_grad_u.norm().item(),
            weighted_clipped_grad_l2=stress_grad_w.norm().item(),
            parameter_update_difference_l2=(stress_u-stress_w).norm().item()),
        max_fixture_record_bytes=max(sizes), compact_slot_bytes=L.C.SLOT,
        seconds=time.monotonic()-start, fresh_batch_verified=False)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

"""Explain the saved T792 comparison with fixed histories and in-memory Adam arithmetic."""
import copy
import json
import time

import two_arm_replay as exp


def main():
    start = time.monotonic()
    P = exp.P
    logic = exp.R.load_logic()
    L, np = logic.L, logic.np
    torch = L.torch
    import torch.optim._functional as functional

    docs = exp.INITIAL_DOC / 'isolated_resume'
    run = P.RUNS / 't792_two_arm_replay_resumed'
    report = P.read(docs / 'AUDIT_RECONCILIATION.json')['result']
    inventory = P.read(docs / 'evidence_sync/INVENTORY.json')['files']
    for entry in inventory:
        P.checked(entry)
    assert report['verdict']['old_lost'] == {'U': ['dev_task6_21'], 'W': ['dev_task6_21']}
    base, actor, value, _, _ = exp.load_start(logic)
    replay = exp.check.replay_features(logic, actor)
    records = [logic.load(run / f'episode_{i:02d}.npz') for i in range(4)]
    groups = exp.common_batch(L, actor, value, records, report['shared'])
    base_doc = exp.T786_DOC / 'RESULTS.json'
    baseline = P.read(base_doc)['baseline']
    parent = logic.load(P.checked(dict(
        path=str((exp.check.BASELINE / 'episode_16.npz').relative_to(P.ROOT)),
        sha256=baseline['raw_hashes'][16])))
    assert parent['task'].item() == 'dev_task6_21'
    assert parent['flags'][-1].tolist() == [0,1,0] and parent['policy'].item() == actor.phash()
    features = lambda a: L.M.features(actor, a, a['task'].item(), None)
    nominal, forks, _ = replay
    known = torch.cat([nominal['f'], *(f['f'][-1:] for f, _, _ in forks)])
    parameters = L.M.L.variables(actor)
    trial = L.make_actor()
    contract = exp.verified_contract()
    L.verify(actor, parent, 'dev_task6_21', None, contract)
    trace = P.read(run / 'UPDATE_TRACE.json')
    result = dict(native=0, physics=0, optimizer_steps=0, arms={}, new={})

    def fixed_errors(g, target, current, cut):
        with torch.no_grad():
            error = (L.M.location(current, g).clamp(-1,1) - target).square()
            return dict(at_cut=float(error[cut].mean()), prefix=float(error[:cut+1].mean()),
                        full_history=float(error.mean()))

    for arm, episode in (('U', 4), ('W', 8)):
        end = torch.load(run / f'after_{arm}.pt', map_location='cpu', weights_only=False)
        assert L.M.digest(end) == report['checkpoints'][arm]['state_sha256']
        failure = logic.load(run / f'episode_{episode:02d}.npz')
        assert failure['task'].item() == parent['task'].item()
        n = min(len(parent['poses']), len(failure['poses']))
        assert logic.same(parent['counts'][:n-1], failure['counts'][:n-1])
        gap = np.linalg.norm(parent['poses'][:n,:2]-failure['poses'][:n,:2], axis=1)
        cut = int(np.flatnonzero(gap >= .01)[0])
        probe = features(failure)
        query = probe['f'][cut]
        distance = (known-query).square().mean(1).sqrt()
        local_scale = (probe['f'][cut-1]-query).square().mean().sqrt()
        L.set_adapters(actor, base['adapters'])
        with torch.no_grad():
            target = L.M.location(actor, probe).clamp(-1,1).detach()
            target32 = target[cut].float().numpy()
        L.set_adapters(actor, end['adapters'])
        action_errors = fixed_errors(probe, target, actor, cut)
        archived = failure['actions'][cut]
        assert logic.same(L.M.location(actor, probe)[cut].detach().clamp(-1,1).float().numpy(), archived)
        assert L.verify(actor, failure, 'dev_task6_21', None, contract)['collision']
        L.set_adapters(actor, base['adapters'])
        optimizer = copy.deepcopy(base['actor_opt'])
        group, = optimizer['param_groups']
        states = [optimizer['state'][i] for i in group['params']]
        comparisons = []
        for i in range(4):
            penalty = exp.check.replay_penalty(L, actor, replay, exp.ARMS[arm])
            objective = exp.actor_objective(L, actor, groups, replay, exp.ARMS[arm], initial_step=i == 0)
            # Subtract an equivalent auxiliary term to recover the PPO gradient.
            ppo = objective - penalty
            gp = torch.autograd.grad(ppo, parameters, retain_graph=True)
            gr = torch.autograd.grad(penalty, parameters)
            gt = torch.autograd.grad(objective, parameters)
            rows = []
            for gradients in (gt, gp, gr, [torch.zeros_like(g) for g in gt]):
                detached = [p.detach().clone().requires_grad_(True) for p in parameters]
                for p, g in zip(detached, gradients, strict=True):
                    p.grad = g.detach().clone()
                norm = torch.nn.utils.clip_grad_norm_(detached, 1., error_if_nonfinite=True)
                clipped = [p.grad for p in detached]
                step, _ = exp.check.one_adam_step(torch, detached, clipped, optimizer)
                with torch.no_grad():
                    for p, src in zip(L.M.L.variables(trial), step.split([p.numel() for p in parameters]),
                                      strict=True):
                        p.copy_(src.reshape(p.shape))
                    local = fixed_errors(probe, target, trial, cut)
                rows.append((float(norm), local, clipped))
            pre = fixed_errors(probe, target, actor, cut)
            total, ppo_only, replay_only, momentum_only = rows
            assert L.M.digest(total[2]) == trace[arm][i]['gradient_sha256']
            beta1, beta2 = group['betas']
            with torch.no_grad():
                functional.adam(parameters, total[2], [s['exp_avg'] for s in states],
                    [s['exp_avg_sq'] for s in states], [], [s['step'] for s in states],
                    amsgrad=False, beta1=beta1, beta2=beta2, lr=group['lr'],
                    weight_decay=0, eps=group['eps'], maximize=False, foreach=False, fused=False)
            assert L.M.digest(L.adapters(actor)) == trace[arm][i]['parameters_sha256']
            assert L.M.digest(optimizer) == trace[arm][i]['optimizer_sha256']
            comparisons.append(dict(
                step=i+1, mse=dict(before=pre, actual=total[1], ppo_only=ppo_only[1],
                                  replay_only=replay_only[1], momentum_only=momentum_only[1]),
                total_norm=total[0], ppo_norm=ppo_only[0], replay_norm=replay_only[0]))
        assert L.M.digest(L.adapters(actor)) == L.M.digest(end['adapters'])
        result['arms'][arm] = dict(
            cut_index=cut, cut_physics=int(failure['counts'][:cut].sum()), xy_gap_m=float(gap[cut]),
            xy_gap_prior_m=float(gap[cut-1]), t786_same_history=target32.tolist(),
            final_executed_command=archived.tolist(), final_mse=action_errors,
            nearest_nominal_feature_rms=float(distance[:-2].min()),
            two_label_feature_rms=distance[-2:].tolist(),
            nearest_nominal_index=int(distance[:-2].argmin()),
            one_decision_local_feature_rms=float(local_scale),
            steps=comparisons)
        readout = {}
        for j, task in enumerate(exp.check.NEW_IDS):
            archived_path = exp.check.BASELINE / f'episode_{20+j:02d}.npz'
            a = logic.load(P.checked(dict(path=str(archived_path.relative_to(P.ROOT)),
                                          sha256=baseline['raw_hashes'][20+j])))
            assert a['task'].item() == task and a['flags'][-1].tolist() == [0,1,0]
            g = features(a)
            final = (L.M.location(actor, g).detach().clamp(-1,1) - g['target'])
            readout[task] = dict(command_rms_on_t786_success=float(final.square().mean().sqrt()),
                                 command_max_abs_on_t786_success=float(final.abs().max()))
        result['new'][arm] = readout
    result['elapsed_s'] = time.monotonic() - start
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

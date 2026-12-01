"""Time a read-only independent audit on the sealed second PPO batch."""

import copy
import json
import os
import subprocess
import sys
import time


def check_sources(stage):
    project = stage.P
    source_commit = project.read(stage.DOC / 'SOURCE_REMOTE_RECEIPT.json')['commit']
    snapshot_only = 'stage/experiments/t792_paired_noise/independent_retention.py'
    for path, expected in project.read(stage.DOC / 'SOURCE_LOCK.json').items():
        if project.sha((project.ROOT / path).read_bytes()) == expected:
            continue
        # The later independent-pair runner is outside the audit import path.
        assert path == snapshot_only and 'independent_retention' not in sys.modules
        archived = subprocess.check_output(['git', 'show', f'{source_commit}:{path}'], cwd=project.ROOT)
        assert project.sha(archived) == expected


def check_panel(stage, logic, jobs, behavior, report):
    learner = logic.L
    saved_models = {}
    actors = {'shared': behavior}
    for arm, name in (('W', 'after_W_prime.pt'), ('D', 'D_prime.pt')):
        path = stage.OUT / name
        meta = report[f'{arm.lower()}_checkpoint']
        assert stage.P.sha(path.read_bytes()) == meta['file_sha256']
        saved = learner.torch.load(path, weights_only=arm == 'D', map_location='cpu')
        assert learner.M.digest(saved) == meta['state_sha256']
        actor = learner.make_actor().requires_grad_(False)
        learner.set_adapters(actor, saved['adapters'])
        assert actor.phash() == saved['policy' if arm == 'D' else 'policy_hash']
        saved_models[arm], actors[arm] = saved, actor

    rebuilt, rule = stage.make_d(logic, behavior, actors['W'])
    assert rebuilt is not None and rebuilt.phash() == actors['D'].phash() and rule == report['d_rule']
    records = []
    for index, row in enumerate(report['rows']):
        task, phase, seed = (row[key] for key in ('task', 'stage', 'seed'))
        assert task != 'dev_task6_00' and row['record'] == f'episode_{index:02d}.npz'
        actor = actors['shared' if phase == 'shared' else phase[0]]
        job = jobs['tasks'][task]['job']
        observed = stage.panel.read_episode(logic, actor, stage.OUT / row['record'], task, job,
                                            policy_seed=seed, record_slot=stage.SLOTS[job['case']['step_cap']])
        assert dict(observed, stage=phase, seed=seed, record=row['record']) == row
        records.append(observed)
    assert len(records) == 13 and sum(row['physics'] for row in records) == report['physics']
    assert records[4]['raw_sha256'] == records[6]['raw_sha256'] and report['w_first_loss_exact']
    return saved_models['W']


def check_update(stage, logic, chain, replay, behavior, report, saved_w):
    learner, torch = logic.L, logic.L.torch
    parent, actor, value, adam, value_adam = chain
    trace = stage.P.read(stage.OUT / 'UPDATE_TRACE.json')
    rows = report['rows'][:4]
    assert [(row['task'], row['seed']) for row in rows] == list(stage.TRAIN)
    data = [stage.panel.restore_record(logic, logic.load(stage.OUT / row['record'])) for row in rows]
    groups = stage.E.common_batch(learner, actor, value, data, rows)
    assert learner.M.digest([group[-1] for group in groups]) == trace['advantages_sha256']
    parameters = learner.M.L.variables(actor)
    adam_clone_actor, adam_clone = copy.deepcopy((actor, adam))
    loss = stage.E.actor_objective(learner, actor, groups, replay, stage.E.ARMS['W'], initial_step=True)
    gradient = torch.autograd.grad(loss, parameters)
    assert float(loss.detach()) == trace['actor'][0]['loss']
    first = stage.first_adam_step(learner, actor, groups, replay, parent)
    preclip = [[] for _ in parameters]
    hooks = [parameter.register_hook(lambda grad, capture=capture: capture.append(grad.detach().clone()))
             for parameter, capture in zip(parameters, preclip, strict=True)]
    try:
        replayed = stage.E.update_actor(learner, actor, adam, groups, replay, 'W', first,
                                        stage.Clock(time.time() + 12))
    finally:
        for hook in hooks:
            hook.remove()
    assert all(len(capture) == 4 for capture in preclip)
    check_recorded_gradients(learner, adam_clone_actor, adam_clone, preclip, replayed)
    assert learner.M.digest(list(gradient)) == replayed[0]['gradient_sha256'] != trace['actor'][0]['gradient_sha256']
    assert replayed[0]['norm'] < 1 and trace['actor'][0]['norm'] < 1
    assert [(row['norm'] > 1) for row in replayed] == [(row['norm'] > 1) for row in trace['actor']]
    assert stage.E.update_value(learner, value, value_adam, groups, stage.Clock(time.time() + 12)) == trace['value']
    replayed_checkpoint = learner.checkpoint(chain[1:])
    for part in ('actor_opt', 'value_opt'):
        assert saved_w[part]['param_groups'] == replayed_checkpoint[part]['param_groups']
    saved_moments = saved_w['actor_opt']['state']
    replayed_moments = replayed_checkpoint['actor_opt']['state']
    assert all(torch.equal(saved_moments[key]['step'], replayed_moments[key]['step']) for key in saved_moments)
    maximum_moment_diff = max(float((part['exp_avg'] - replayed_moments[key]['exp_avg']).abs().max())
                              for key, part in saved_moments.items())
    maximum_param_diff = max(float((tensor - replayed_checkpoint['adapters'][key]).abs().max())
                             for key, tensor in saved_w['adapters'].items())

    replayed_d, rule = stage.make_d(logic, behavior, actor)
    assert replayed_d is not None and rule['state'] == report['d_rule']['state']
    compared_actors = {'W': actor, 'D': replayed_d}
    commands = 0
    for row in report['rows'][4:]:
        record = logic.load(stage.OUT / row['record'])
        states = record['states']
        noise = torch.zeros((len(states), 2), dtype=torch.float64)
        reproduced = stage.panel.margin.projection.single_row_commands(
            logic, compared_actors[row['stage'][0]], states, noise)
        assert logic.same(reproduced.numpy(), record['actions'])
        commands += len(states)
    return dict(actor_bitwise=replayed == trace['actor'], value_trace_exact=True,
                archived_adam_preclip_gradients_available=False, transient_preclip_adam_trace_exact=True,
                first_gradient_norm_delta=replayed[0]['norm'] - trace['actor'][0]['norm'],
                maximum_actor_parameter_difference=maximum_param_diff,
                maximum_adam_first_moment_difference=maximum_moment_diff, exact_decision_rows=commands,
                actor_parameter_count=sum(parameter.numel() for parameter in parameters))


def check_recorded_gradients(learner, actor, adam, preclip, trace):
    parameters = learner.M.L.variables(actor)
    for gradients, expected in zip(zip(*preclip, strict=True), trace, strict=True):
        adam.zero_grad(set_to_none=True)
        for parameter, gradient in zip(parameters, gradients, strict=True):
            parameter.grad = gradient.clone()
        norm = learner.torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        assert float(norm) == expected['norm']
        assert learner.M.digest([parameter.grad for parameter in parameters]) == expected['gradient_sha256']
        adam.step()
        assert learner.M.digest(learner.adapters(actor)) == expected['parameters_sha256']
        assert learner.M.digest(adam.state_dict()) == expected['optimizer_sha256']


def main():
    started = time.monotonic()
    assert os.sched_getaffinity(0) == {14}
    import fixed_batch_gate as stage

    stage.runner.confirm_threads()
    check_sources(stage)
    members = stage.P.read(stage.DOC / 'evidence_sync/INVENTORY.json')['files']
    assert len(members) == 20 and all('dev_task6_00' not in member['path'] for member in members)
    for member in members:
        stage.P.checked(member)
    logic = stage.R.load_logic()
    jobs, chain, replay, evidence = stage.inputs(logic)
    assert evidence == stage.P.read(stage.DOC / 'OFFLINE_PREFLIGHT.json')['verification']
    assert logic.L.M.digest(logic.L.checkpoint(chain[1:])) == logic.L.M.digest(chain[0])
    behavior = logic.L.make_actor().requires_grad_(False)
    logic.L.set_adapters(behavior, chain[0]['adapters'])
    report = stage.P.read(stage.OUT / 'main.json')
    assert report == stage.P.read(stage.DOC / 'RESULTS.json')['result']
    saved_w = check_panel(stage, logic, jobs, behavior, report)
    panel_done = time.monotonic()
    update = check_update(stage, logic, chain, replay, behavior, report, saved_w)
    assert 'independent_retention' not in sys.modules and os.sched_getaffinity(0) == {14}
    resource = stage.runner.confirm_threads()
    print(json.dumps(dict(update, archive_members=len(members), records=len(report['rows']),
                          checked_archived_physics=report['physics'], d_rebuilt_exact=True, first_loss_exact=True,
                          full_panel_including_import_s=panel_done - started, combined_python_s=time.monotonic() - started,
                          phase_processes_observed=resource['phase_processes'], phase_overlap=False,
                          new_native=0, new_physics=0, persisted_optimizer_updates=0), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()

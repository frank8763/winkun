"""Inspect the first differing Actor update with frozen archived inputs."""
import argparse
import itertools
import json
import os
import time

_SET_AFFINITY = os.sched_setaffinity
_REQUESTED_AFFINITY = os.sched_getaffinity(0)

import fixed_batch_gate as stage


def loss_components(L, actor, groups, replay):
    torch = L.torch
    terms = []
    for data, raw, old_density, _, advantage in groups:
        ratio = (L.density(L.M.location(actor, data), raw) - old_density).exp()
        assert float((ratio.detach()-1).abs().max()) < 1e-10
        terms.append(-torch.minimum(ratio*advantage, ratio.clamp(.8, 1.2)*advantage).sum()/(512*4))
    return terms + [stage.E.check.replay_penalty(L, actor, replay, stage.E.ARMS['W'])]


def compare_tensors(torch, a, b):
    return dict(max_abs=float((a-b).abs().max()), differing=int(torch.count_nonzero(a != b)))


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--single-thread-autograd', action='store_true')
    args.add_argument('--terminal-check', action='store_true')
    flags = args.parse_args()
    started = time.monotonic()
    assert _REQUESTED_AFFINITY in ({8}, {14})
    stage.runner.confirm_threads()
    P = stage.P
    source = P.read(stage.DOC/'SOURCE_LOCK.json')
    for relative, digest in source.items():
        assert P.sha((P.ROOT / relative).read_bytes()) == digest
    inventory = P.read(stage.DOC/'evidence_sync/INVENTORY.json')['files']
    assert len(inventory) == 20
    for row in inventory:
        P.checked(row)
    logic = stage.R.load_logic()
    L, torch = logic.L, logic.L.torch
    jobs, chain, replay, evidence = stage.inputs(logic)
    # Historical imports pin the coordinator to 14. Set the comparison core
    # after those imports, without opening a simulator.
    _SET_AFFINITY(0, _REQUESTED_AFFINITY)
    assert os.sched_getaffinity(0) == _REQUESTED_AFFINITY
    parent, actor, value, adam, value_adam = chain
    saved = P.read(stage.OUT/'UPDATE_TRACE.json')
    outcome = P.read(stage.OUT/'main.json')
    rows = outcome['rows'][:4]
    assert [(row['task'], row['seed']) for row in rows] == list(stage.TRAIN)
    records = []
    for row in rows:
        task, seed = row['task'], row['seed']
        path = stage.OUT / row['record']
        job = jobs['tasks'][task]['job']
        checked = stage.panel.read_episode(logic, actor, path, task, job, policy_seed=seed)
        assert dict(checked, stage='shared', seed=seed, record=path.name) == row
        records.append(stage.panel.restore_record(logic, logic.load(path)))
    groups = stage.E.common_batch(L, actor, value, records, rows)
    advantages = L.M.digest([group[-1] for group in groups])
    assert advantages == saved['advantages_sha256']
    parameters = L.M.L.variables(actor)
    initial_state = L.M.digest(L.checkpoint((actor, value, adam, value_adam)))
    assert initial_state == L.M.digest(parent)
    cpu = tuple(sorted(os.sched_getaffinity(0)))
    orig = saved['actor'][0]
    vector = torch.nn.utils.parameters_to_vector
    with torch.autograd.set_multithreading_enabled(not flags.single_thread_autograd):
        objective = stage.E.actor_objective(L, actor, groups, replay, stage.E.ARMS['W'], initial_step=True)
        independent = torch.autograd.grad(objective, parameters)
        terms = loss_components(L, actor, groups, replay)
        components = [vector(torch.autograd.grad(term, parameters)).detach() for term in terms]
        permutations = [
            sum((components[i] for i in order), torch.zeros_like(components[0]))
            for order in itertools.permutations(range(len(components)))
        ]
        canonical = vector(independent).detach()
        order_differences = [float((candidate-canonical).abs().max()) for candidate in permutations]
        first = stage.first_adam_step(L, actor, groups, replay, parent)
        trace = stage.E.update_actor(L, actor, adam, groups, replay, 'W', first,
                                     stage.Clock(time.time()+10))
        value_trace = stage.E.update_value(L, value, value_adam, groups, stage.Clock(time.time()+10))
    replayed = L.checkpoint((actor, value, adam, value_adam))
    final_path = stage.OUT/'after_W_prime.pt'
    final_saved = torch.load(final_path, weights_only=False, map_location='cpu')
    assert final_saved['base'] == replayed['base']
    assert L.M.digest(final_saved) == outcome['w_checkpoint']['state_sha256']
    assert L.M.digest(final_saved['value']) == L.M.digest(replayed['value'])
    assert L.M.digest(final_saved['value_opt']) == L.M.digest(replayed['value_opt'])
    for part in ('actor_opt', 'value_opt'):
        assert final_saved[part]['param_groups'] == replayed[part]['param_groups']
    adapters = {key: compare_tensors(torch, final_saved['adapters'][key], replayed['adapters'][key])
                for key in final_saved['adapters']}
    actor_moments = {}
    for key, expected in final_saved['actor_opt']['state'].items():
        restored = replayed['actor_opt']['state'][key]
        assert torch.equal(expected['step'], restored['step'])
        actor_moments[str(key)] = {field: compare_tensors(torch, expected[field], restored[field])
                                   for field in ('exp_avg', 'exp_avg_sq')}
    actual_actions = []
    d_from_replayed_w = None
    if flags.terminal_check:
        stored_w = L.make_actor()
        L.set_adapters(stored_w, final_saved['adapters'])
        original_d_path = stage.OUT/'D_prime.pt'
        assert P.sha(original_d_path.read_bytes()) == outcome['d_checkpoint']['file_sha256']
        saved_d = torch.load(original_d_path, weights_only=True, map_location='cpu')
        stored_d = L.make_actor()
        L.set_adapters(stored_d, saved_d['adapters'])
        assert stored_d.phash() == saved_d['policy']
        baseline = L.make_actor()
        L.set_adapters(baseline, parent['adapters'])
        replay_d, rule = stage.make_d(logic, baseline, actor)
        assert replay_d is not None
        d_from_replayed_w = dict(rule=rule, policy_match=replay_d.phash() == stored_d.phash(),
                                 max_abs_parameter_difference=max(
                                     float((p-q).abs().max()) for p, q in
                                     zip(stored_d.parameters(), replay_d.parameters(), strict=True)))
        pairs = {'W': (stored_w, actor), 'D': (stored_d, replay_d)}
        for row in outcome['rows']:
            arm = row['stage'][0]
            if arm not in pairs:
                continue
            record = logic.load(stage.OUT / row['record'])
            states = record['states']
            noise = torch.zeros((len(states), 2), dtype=torch.float64)
            commands = [stage.panel.margin.projection.single_row_commands(logic, q, states, noise)
                        for q in pairs[arm]]
            assert logic.same(commands[0].numpy(), record['actions'])
            actual_actions.append(dict(task=row['task'], stage=row['stage'], rows=len(states),
                                       bitwise_equal=logic.same(*(command.numpy() for command in commands)),
                                       **compare_tensors(torch, *commands)))
    stage.runner.confirm_threads()
    print(json.dumps(dict(
        cpu=cpu, torch_version=torch.__version__, intra_op_threads=torch.get_num_threads(),
        mkl_cbwr=os.environ.get('MKL_CBWR'),
        autograd_multithreading=not flags.single_thread_autograd,
        fixed_inputs_sha256_verified=True, initial_checkpoint_state_sha256=initial_state,
        advantages_sha256=advantages, first_actor_loss=float(objective.detach()),
        original_first=orig, replayed_first=trace[0],
        first_norm_delta=trace[0]['norm']-orig['norm'],
        original_clipping_engaged=orig['norm'] > 1, replayed_clipping_engaged=trace[0]['norm'] > 1,
        before_adam_gradient_sha256=L.M.digest(list(independent)),
        component_orderings=len(permutations),
        component_order_unique_sha256=len({L.M.digest(g) for g in permutations}),
        max_component_order_effect=max(order_differences),
        max_pairwise_component_order_difference=max(
            float((a-b).abs().max()) for a, b in itertools.combinations(permutations, 2)),
        first_compare_differences=[key for key in orig if orig[key] != trace[0][key]],
        actor_steps_with_mismatch=[i+1 for i, (a, b) in enumerate(zip(saved['actor'], trace, strict=True)) if a != b],
        value_trace_exact=value_trace == saved['value'], replayed_actor=trace, adapters=adapters,
        actor_moments=actor_moments, d_from_replayed_w=d_from_replayed_w,
        archived_executed_command_differences=actual_actions,
        native=0, physics=0, optimizer_updates_to_persisted_model=0, transient_actor_steps=4,
        transient_value_steps=16, elapsed_s=time.monotonic()-started), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()

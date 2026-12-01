"""Replay one audited PPO displacement with a training-only drive constraint."""
import argparse
import json
import os
import time

import two_arm_replay as experiment


P = experiment.P
HORIZON = 25
RCOND = 1e-8
CONSTRAINT_PATH = 'stage/runs/t792_paired_noise_remaining_seeds_final'
PPO_PATH = 'stage/runs/t792_two_arm_replay_resumed'
REFERENCE = ('stage/runs/t666_failure_full_history/episodes/'
             '0000_dev_task6_20_reference.npz',
             'c3fbb73cfcc084a7d602ad777b1a6358b5ae7c12d1930d653ea39daef5e84602')
HISTORIES = {
    'nominal': REFERENCE,
    'seed1': (f'{CONSTRAINT_PATH}/episode_01.npz',
              '53b06f2abb8d4fec1a18ca12cb4037af3bf7246069aa046305069b17073990e1'),
    'seed3': (f'{CONSTRAINT_PATH}/episode_03.npz',
              '15498ca4241f32cb1c96d10b8f6d83f59e3db7e9bf738c6531bb0b1ab41e5104'),
    'seed0': ('stage/runs/t792_paired_noise_completion_003/episode_00.npz',
              '9128395abe090f82cfddc009c227d4e3501893446984f638d791d6f0ab91451e'),
}
TRAIN = ('nominal', 'seed1', 'seed3')
PPO_HASHES = (
    '965b6e0a9b8d7c6841e344842ff45613dd35ac292254103bc759cfadc2d980b6',
    'b236754066c7ea8bf9c5c131aa1bdff7947be77ba9fbf771e5c07cfce76ca1ad',
    'd2214a1809e9a3f60b4c6cd18ec6360d7e3ad30de10ebf04054368bed8f34bab',
    'cfd11dbd848888457a717b8d0b27fb09bcbf4211be7987672e4968df9d3b40c2',
)
WEIGHTED = (f'{PPO_PATH}/after_W.pt',
            '2b5c7886fdab57ddab6a384ca32d808e061250eed95d0deb3f5752a649c4f1ea')


def read_history(logic, actor, name):
    L, np = logic.L, logic.np
    torch = L.torch
    path, sha = HISTORIES[name]
    record = logic.load(P.checked(dict(path=path, sha256=sha)))
    assert np.all(record['native_counts'][:HORIZON] == 100)
    assert logic.same(record['states'][1:HORIZON, 117:119],
                      record['actions'][:HORIZON-1])
    prefix = {key: record[key][:HORIZON] for key in ('states', 'actions')}
    features = L.M.features(actor, prefix, P.TASK, sha)
    noise = torch.zeros((HORIZON, 2), dtype=torch.float64)
    if name != 'nominal':
        assert record['task'].item() == P.TASK
        assert record['seed'].tolist() == [66920261120, int(name[-1])]
        assert record['policy'].item() == actor.phash()
        logic.record_audit.structure(record)
        noise = torch.from_numpy(record['innovations'][:HORIZON])
        executed = single_row_commands(logic, actor, prefix['states'], noise)
        assert logic.same(executed.numpy(), prefix['actions'])
    else:
        assert record['end_flags'][-1].tolist() == [0, 1, 0]
    return features, prefix['states'], noise


def single_row_commands(logic, actor, states, noise):
    torch = logic.L.torch
    hidden, means = None, []
    with torch.no_grad():
        for state in torch.from_numpy(states):
            normalized = actor.normalized(state[None])
            encoded, hidden = actor.core(actor.encoder(normalized)[None], hidden)
            means.append(actor.location(encoded[0], normalized)[0])
        return (torch.stack(means) + .05 * noise).clamp(-1, 1).float()


def drive_jacobian(L, actor, histories):
    torch = L.torch
    actor.drive_adapter.requires_grad_(True)
    parameters = tuple(actor.drive_adapter.parameters())
    rows = []
    for features, _, _ in histories:
        mean = L.M.location(actor, features)[:, 0]
        for i, scalar in enumerate(mean):
            grads = torch.autograd.grad(scalar, parameters, retain_graph=i+1 < len(mean))
            rows.append(torch.cat([g.reshape(-1) for g in grads]))
    actor.drive_adapter.requires_grad_(False)
    jacobian = torch.stack(rows)
    assert jacobian.shape == (len(TRAIN)*HORIZON, 5953)
    return jacobian


def set_drive(torch, actor, flat):
    with torch.no_grad():
        torch.nn.utils.vector_to_parameters(flat.clone(), actor.drive_adapter.parameters())


def drive_vector(torch, actor):
    return torch.nn.utils.parameters_to_vector(actor.drive_adapter.parameters()).detach()


def ppo_groups(logic, actor, value):
    L = logic.L
    docs = experiment.INITIAL_DOC / 'isolated_resume'
    receipt = P.read(docs / 'EVIDENCE_REMOTE_RECEIPT.json')
    reconciliation = P.read(docs / 'AUDIT_RECONCILIATION.json')
    assert receipt['state'] == 'FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED'
    assert reconciliation['state'] == 'PASS_AFTER_SERIALIZATION_RECONCILIATION'
    outcomes = reconciliation['result']['shared']
    contract = P.read(docs / 'INPUT_CONTRACT.json')
    train_ids = {task for task, _ in experiment.TRAIN}
    train_contract = dict(tasks={task: contract['tasks'][task] for task in train_ids})
    records = []
    for i, (outcome, sha) in enumerate(zip(outcomes, PPO_HASHES, strict=True)):
        assert outcome['task'] == experiment.TRAIN[i][0]
        assert outcome['seed'] == experiment.TRAIN[i][1]
        assert outcome['raw_sha256'] == sha
        path = P.checked(dict(path=f'{PPO_PATH}/episode_{i:02d}.npz', sha256=sha))
        record = logic.load(path)
        verified = L.verify(actor, record, outcome['task'], outcome['seed'], train_contract)
        assert all(verified[key] == outcome[key] for key in verified)
        records.append(record)
    return experiment.common_batch(L, actor, value, records, outcomes)


def ppo_objective(L, actor, groups):
    torch = L.torch
    with torch.no_grad():
        terms = []
        for features, raw, density, _, advantage in groups:
            ratio = (L.density(L.M.location(actor, features), raw) - density).exp()
            terms.append(torch.minimum(ratio*advantage, ratio.clamp(.8, 1.2)*advantage)
                         .sum()/512)
        return float(torch.stack(terms).mean())


def compare(logic, base, arms, histories):
    torch = logic.L.torch
    result = {}
    for name, (_, states, noise) in histories.items():
        reference = single_row_commands(logic, base, states, noise)
        commands = {label: single_row_commands(logic, actor, states, noise)
                    for label, actor in arms.items()}
        weighted = commands['weighted']
        result[name] = {}
        for label, data in commands.items():
            assert logic.same(data[:, 1].numpy(), weighted[:, 1].numpy())
            diff = data[:, 0].double() - reference[:, 0].double()
            result[name][label] = dict(rms=float(diff.square().mean().sqrt()),
                                       max_abs=float(diff.abs().max()),
                                       changed_vs_w=int((data[:, 0] != weighted[:, 0]).sum()),
                                       sha256=P.sha(data.numpy().tobytes()))
    return result


def main(audit):
    start = time.monotonic()
    resources = experiment.Parent.Resources
    resources.require_available()
    assert os.sched_getaffinity(0) == {14}
    logic = experiment.R.load_logic()
    L, np = logic.L, logic.np
    torch = L.torch
    checkpoint, actor, value, _, _ = experiment.load_start(logic)
    histories = {name: read_history(logic, actor, name) for name in TRAIN}
    jacobian = drive_jacobian(L, actor, histories.values())
    weighted_state = torch.load(P.checked(dict(path=WEIGHTED[0], sha256=WEIGHTED[1])),
                                map_location='cpu', weights_only=False)
    weighted, projected, shortened = (L.make_actor() for _ in range(3))
    for arm in (weighted, projected, shortened):
        L.set_adapters(arm, weighted_state['adapters'])
        assert arm.phash() == weighted_state['policy_hash']
        assert L.M.L.fixed_hash(arm) == L.M.L.fixed_hash(actor)
    base_drive = drive_vector(torch, actor)
    delta = drive_vector(torch, weighted) - base_drive
    _, singular_values, vectors = torch.linalg.svd(jacobian, full_matrices=False)
    rank = int((singular_values > RCOND * singular_values[0]).sum())
    assert rank > 0 and float(delta.norm()) > 0
    space = vectors[:rank]
    constrained = delta - space.T @ (space @ delta)
    scale = float(constrained.norm() / delta.norm())
    assert 0 < scale < 1
    set_drive(torch, projected, base_drive + constrained)
    set_drive(torch, shortened, base_drive + scale * delta)
    checked_displacement = drive_vector(torch, projected) - base_drive
    residual = float(torch.linalg.vector_norm(jacobian @ checked_displacement))
    bound = float(singular_values[0] * delta.norm()) * RCOND + 1e-13
    assert residual <= bound
    if audit:
        _, alternate_singular, alternate_vectors = np.linalg.svd(jacobian.numpy(), full_matrices=False)
        assert int((alternate_singular > RCOND*alternate_singular[0]).sum()) == rank
        alternate_space = alternate_vectors[:rank]
        alternate_delta = delta.numpy() - alternate_space.T @ (alternate_space @ delta.numpy())
        np.testing.assert_allclose(alternate_delta, constrained.numpy(), rtol=0, atol=1e-10)

    resources.require_available()
    histories['seed0'] = read_history(logic, actor, 'seed0')
    arms = {'weighted': weighted, 'projected': projected, 'matched_shrink': shortened}
    commands = compare(logic, actor, arms, histories)
    groups = ppo_groups(logic, actor, value)
    objectives = {label: ppo_objective(L, arm, groups)
                  for label, arm in dict(base=actor, **arms).items()}
    probe = commands['seed0']
    command_gate = probe['projected']['changed_vs_w'] > 0 and all(
        probe['projected'][metric] < min(probe['weighted'][metric], probe['matched_shrink'][metric])
        for metric in ('rms', 'max_abs'))
    ppo_gate = objectives['projected'] > objectives['base'] and (
        objectives['projected'] >= objectives['matched_shrink'])
    resources.require_available()
    assert os.sched_getaffinity(0) == {14}
    print(json.dumps(dict(
        inputs=dict(base=P.read(P.MANIFEST)['candidate']['sha256'], weighted=WEIGHTED[1],
                    histories={key: item[1] for key, item in HISTORIES.items()}, ppo=PPO_HASHES),
        physics=0, native=0, optimizer_steps=0, jacobian_backward_calls=len(jacobian),
        rank=rank, rows=len(jacobian), drive_delta_retained=scale,
        original_linear_drift_l2=float(torch.linalg.vector_norm(jacobian @ delta)),
        projected_linear_drift_l2=residual, projected_linear_drift_bound=bound,
        ppo_objective=objectives, commands=commands, steering_bitwise_equal=True,
        candidate_policy_sha256=projected.phash(), base_policy_sha256=checkpoint['policy_hash'],
        command_gate=command_gate, ppo_gate=ppo_gate, gate_pass=command_gate and ppo_gate,
        alternate_svd_checked=audit, elapsed_s=time.monotonic() - start), indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', action='store_true')
    main(parser.parse_args().audit)

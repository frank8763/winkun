"""Check a branch-derived command constraint on a saved PPO update."""
import argparse
import json
import os
import time

import project_drive_update as projection


experiment = projection.experiment
P = projection.P
LABELS = {
    'seed3': (3, 20, 'seed3_single_hold/reset_path_repair', 't792_seed3_single_hold_repaired'),
    'seed1': (1, 22, 'seed1_control_label', 't792_seed1_control_label'),
}


def branch_label(logic, base, name):
    torch = logic.L.torch
    seed, cut, doc, run = LABELS[name]
    branch, sha = experiment.check.load_label(
        logic, seed, cut, base, experiment.check.DOC / doc, P.RUNS / run)
    features, states, noise = projection.read_history(logic, base, name)
    assert logic.same(states[:cut+1], branch['states'][:cut+1])
    assert logic.same(noise[cut].numpy(), branch['innovation'])
    archived = projection.single_row_commands(logic, base, states, noise)[cut]
    assert logic.same(archived.numpy(), branch['candidate_command'])
    target = torch.from_numpy(branch['reference_command']).double()
    difference = target - archived.double()
    width = float(difference.norm())
    assert width > 0
    return features, states, noise, cut, archived.double(), target, difference / width, width, sha


def ppo_gradient(L, actor, groups, parameters):
    torch = L.torch
    terms = []
    for features, raw, density, _, advantage in groups:
        ratio = (L.density(L.M.location(actor, features), raw) - density).exp()
        terms.append(torch.minimum(ratio * advantage, ratio.clamp(.8, 1.2) * advantage).sum() / 512)
    score = torch.stack(terms).mean()
    assert float(score.detach()) == projection.ppo_objective(L, actor, groups)
    return torch.nn.utils.parameters_to_vector(torch.autograd.grad(score, parameters)).detach()


def commands(logic, actor, label):
    _, states, noise, cut, fail, target, direction, width, _ = label
    action = projection.single_row_commands(logic, actor, states, noise)[cut].double()
    return dict(executed=action.tolist(), signed_progress=float((action-fail) @ direction),
                target_distance=float((action-target).norm()), endpoint_reached=bool(
                    (action-target) @ direction >= 0), target_progress=width)


def copy_vector(torch, candidate, flat):
    with torch.no_grad():
        offset = 0
        for parameter in candidate:
            parameter.copy_(flat[offset:offset+parameter.numel()].view_as(parameter))
            offset += parameter.numel()
        assert offset == flat.numel()


def solve(logic, candidate, parameters, origin, direction, radius, label, origin_result):
    torch = logic.L.torch
    if origin_result['endpoint_reached']:
        return dict(state='W_ALREADY_REACHES_ENDPOINT')
    norm = float(direction.norm())
    if norm == 0:
        return dict(state='NO_ASCENT_DIRECTION')
    unit = direction / norm

    def evaluate(distance):
        copy_vector(torch, parameters, origin + distance * unit)
        return commands(logic, candidate, label)

    lo, hi = 0., radius
    result = evaluate(hi)
    if not result['endpoint_reached']:
        return dict(state='NO_BRACKET_WITHIN_ORIGINAL_UPDATE_NORM', radius_result=result)
    for _ in range(32):
        middle = (lo + hi) / 2
        if evaluate(middle)['endpoint_reached']:
            hi = middle
        else:
            lo = middle
    result = evaluate(hi)
    displacement = torch.nn.utils.parameters_to_vector(parameters).detach() - origin
    assert result['endpoint_reached'] and float(displacement.norm()) <= radius + 1e-12
    return dict(state='ENDPOINT_REACHED', distance=float(displacement.norm()),
                direction_sha256=P.sha(unit.numpy().tobytes()), label=result)


def action_gradient(L, weighted, label, parameters):
    torch = L.torch
    features, _, noise, cut, _, _, direction, _, _ = label
    selected = {key: features[key][cut:cut+1] for key in ('f', 'logits')}
    raw = L.M.location(weighted, selected)[0] + .05 * noise[cut]
    assert torch.all(raw.abs() < 1.)
    return torch.nn.utils.parameters_to_vector(
        torch.autograd.grad(raw @ direction, parameters)).detach()


def main(audit):
    start = time.monotonic()
    resources = experiment.Parent.Resources
    resources.require_available()
    assert os.sched_getaffinity(0) == {14}
    logic = experiment.R.load_logic()
    L, np = logic.L, logic.np
    torch = L.torch
    base_state, base, value, _, _ = experiment.load_start(logic)
    groups = projection.ppo_groups(logic, base, value)
    label = branch_label(logic, base, 'seed3')
    control = branch_label(logic, base, 'seed1')
    state = torch.load(P.checked(dict(path=projection.WEIGHTED[0], sha256=projection.WEIGHTED[1])),
                       map_location='cpu', weights_only=False)

    weighted = L.make_actor()
    L.set_adapters(weighted, state['adapters'])
    assert weighted.phash() == state['policy_hash']
    weighted.drive_adapter.requires_grad_(True)
    weighted.steer_adapter.requires_grad_(True)
    parameters = L.M.L.variables(weighted)
    assert sum(p.numel() for p in parameters) == 11906
    origin = torch.nn.utils.parameters_to_vector(parameters).detach()
    base_vector = torch.nn.utils.parameters_to_vector(L.M.L.variables(base)).detach()
    radius = float((origin - base_vector).norm())
    assert radius > 0

    action_grad = action_gradient(L, weighted, label, parameters)
    pg = ppo_gradient(L, weighted, groups, parameters)
    assert float(pg.norm()) > 0
    ppo_unit = pg / pg.norm()
    tangent = action_grad - (action_grad @ ppo_unit) * ppo_unit
    assert abs(float(tangent @ ppo_unit)) < 1e-12
    if audit:
        p = pg.numpy()
        a = action_grad.numpy()
        alternate = a - p * (np.dot(p, a) / np.dot(p, p))
        np.testing.assert_allclose(alternate, tangent.numpy(), atol=1e-12, rtol=0)

    origin_result = commands(logic, weighted, label)
    results = {}
    objectives = {name: projection.ppo_objective(L, q, groups)
                  for name, q in (('t786', base), ('weighted', weighted))}
    readout = {name: commands(logic, q, control) for name, q in (('t786', base), ('weighted', weighted))}
    seed0 = projection.read_history(logic, base, 'seed0')
    _, states, noise = seed0
    reference = projection.single_row_commands(logic, base, states, noise)
    weighted_commands = projection.single_row_commands(logic, weighted, states, noise)
    seed0_rms = {'weighted': float((weighted_commands.double()-reference.double()).square().mean().sqrt())}
    for name, ascent in (('command_only', action_grad), ('ppo_tangent', tangent)):
        candidate = L.make_actor()
        L.set_adapters(candidate, state['adapters'])
        candidate.drive_adapter.requires_grad_(True)
        candidate.steer_adapter.requires_grad_(True)
        candidate_params = L.M.L.variables(candidate)
        result = solve(logic, candidate, candidate_params, origin, ascent, radius, label, origin_result)
        results[name] = result
        if result['state'] == 'ENDPOINT_REACHED':
            objectives[name] = projection.ppo_objective(L, candidate, groups)
            readout[name] = commands(logic, candidate, control)
            data = projection.single_row_commands(logic, candidate, states, noise)
            seed0_rms[name] = float((data.double()-reference.double()).square().mean().sqrt())
            assert L.M.L.fixed_hash(candidate) == L.M.L.fixed_hash(weighted)
            result['policy_sha256'] = candidate.phash()

    candidate_result = results['ppo_tangent']
    command_pass = candidate_result['state'] == 'ENDPOINT_REACHED' and (
        candidate_result['label']['executed'] != origin_result['executed'] and
        candidate_result['label']['target_distance'] < origin_result['target_distance'])
    ppo_pass = 'ppo_tangent' in objectives and 'command_only' in objectives and (
        objectives['ppo_tangent'] > objectives['t786'] and
        objectives['ppo_tangent'] >= objectives['command_only'])
    resources.require_available()
    assert os.sched_getaffinity(0) == {14}
    print(json.dumps(dict(
        input_sha256=dict(t786=P.read(P.MANIFEST)['candidate']['sha256'], weighted=projection.WEIGHTED[1],
                          seed3_fork=label[-1], seed1_fork=control[-1], ppo=projection.PPO_HASHES),
        t786_policy_sha256=base_state['policy_hash'], radius=radius,
        command_gradient_norm=float(action_grad.norm()), ppo_gradient_norm=float(pg.norm()),
        action_ppo_cosine=float((action_grad @ ppo_unit) / action_grad.norm()),
        seed3=dict(original=commands(logic, base, label), weighted=origin_result,
                   verified_safe_command=label[5].tolist(), **results),
        seed1_control=readout, seed0_command_rms=seed0_rms, ppo_objective=objectives,
        command_gate=command_pass, ppo_gate=ppo_pass, gate_pass=command_pass and ppo_pass,
        alternate_direction_checked=audit, native=0, physics=0, optimizer_steps=0,
        elapsed_s=time.monotonic()-start), indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', action='store_true')
    main(parser.parse_args().audit)

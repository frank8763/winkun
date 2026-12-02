"""Qualify a final-steering-head command constraint using archived batches."""
import argparse
import json
import os
from pathlib import Path
import time

import multibatch_retention as engine


P = engine.P
BASE = engine.panel.BASE
CASES = (
    ('original', 'two_arm_replay/isolated_resume', 't792_two_arm_replay_resumed', 'after_W.pt'),
    ('fixed', 'fixed_batch_gate', 't792_fixed_batch_gate', 'after_W_prime.pt'),
    ('fresh', 'fresh_retention_batch/batch_3', 't792_fresh_retention_batch/batch_3', 'after_W.pt'),
)


def checked_inventory(document, folder):
    receipt = P.read(document / 'EVIDENCE_REMOTE_RECEIPT.json')
    assert receipt['state'] == 'FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED'
    inventory = P.read(document / 'evidence_sync/INVENTORY.json')['files']
    return {Path(row['path']).name: row for row in inventory
            if (P.ROOT / row['path']).parent == folder}


def solve_steering(logic, weighted, behavior, label, audit):
    L, torch = logic.L, logic.L.torch
    margin = engine.panel.margin
    candidate = engine.as_actor(L, L.adapters(weighted))
    candidate.steer_adapter.requires_grad_(True)
    parameters = tuple(candidate.steer_adapter.parameters())
    origin = torch.nn.utils.parameters_to_vector(parameters).detach().clone()
    full_origin = torch.nn.utils.parameters_to_vector(L.M.L.variables(weighted)).detach()
    full_base = torch.nn.utils.parameters_to_vector(L.M.L.variables(behavior)).detach()
    radius = float((full_origin - full_base).norm())
    gradient = margin.action_gradient(L, candidate, label, parameters)
    before = margin.commands(logic, candidate, label)
    if audit:
        # Differentiate the linear command readout independently using the
        # saved features, instead of the shared action_gradient helper.
        features, _, noise, cut, _, _, direction, _, _ = label
        selected = {key: features[key][cut:cut+1] for key in ('f', 'logits')}
        raw = L.M.location(candidate, selected)[0] + .05 * noise[cut]
        rows = [torch.autograd.grad(raw[i], parameters, retain_graph=i == 0)
                for i in range(2)]
        alternate = sum(direction[i] * torch.cat([g.flatten() for g in row])
                        for i, row in enumerate(rows))
        torch.testing.assert_close(alternate, gradient, rtol=0, atol=1e-12)
    rule = margin.solve(logic, candidate, parameters, origin, gradient, radius, label, before)
    candidate.requires_grad_(False)
    final = engine.as_actor(L, L.adapters(candidate))
    final_readout = margin.commands(logic, final, label)
    displacement = torch.nn.utils.parameters_to_vector(final.steer_adapter.parameters()).detach() - origin
    assert all(logic.same(L.adapters(final)[key].numpy(), value.numpy())
               for key, value in L.adapters(weighted).items() if key.startswith('drive_adapter.'))
    assert L.M.L.fixed_hash(final) == L.M.L.fixed_hash(weighted)
    assert float(displacement.norm()) <= radius + 1e-12
    if rule['state'] == 'ENDPOINT_REACHED':
        assert final_readout['endpoint_reached']
    return final, dict(rule=rule, final_readout=final_readout,
                      radius=radius, steering_delta_l2=float(displacement.norm()),
                      policy_sha256=final.phash(), drive_parameters_bitwise=True,
                      backbone_bitwise=True)


def load_batch(logic, case, behavior, value):
    name, doc_name, run_name, checkpoint_name = case
    document, folder = BASE / doc_name, P.RUNS / run_name
    inventory = checked_inventory(document, folder)
    checkpoint_row = inventory[checkpoint_name]
    checkpoint = logic.L.torch.load(P.checked(checkpoint_row), map_location='cpu', weights_only=False)
    weighted = engine.as_actor(logic.L, checkpoint['adapters'])
    assert weighted.phash() == checkpoint['policy_hash']
    if name == 'original':
        evidence = P.read(document / 'AUDIT_RECONCILIATION.json')
        assert evidence['state'] == 'PASS_AFTER_SERIALIZATION_RECONCILIATION'
        rows = evidence['result']['shared']
    else:
        result = P.read(folder / 'main.json')
        rows = result['rows'][:4]
        if name == 'fixed':
            assert P.read(document / 'INDEPENDENT_RECORD_CHECK.json')['state'] == (
                'INDEPENDENT_FULL_RECORD_AND_SAVED_MODEL_CHECK_PASS')
        else:
            assert P.read(document / 'RESULTS.json')['audit_pass']
    records = []
    for index, row in enumerate(rows):
        record_row = inventory[f'episode_{index:02d}.npz']
        assert row['raw_sha256'] == record_row['sha256']
        raw = logic.load(P.checked(record_row))
        records.append(raw if name == 'original' else engine.panel.restore_record(logic, raw))
    groups = engine.E.common_batch(logic.L, behavior, value, records, rows)
    return weighted, groups, checkpoint_row, rows


def batch(logic, case, behavior, value, audit):
    name = case[0]
    weighted, groups, checkpoint_row, rows = load_batch(logic, case, behavior, value)
    label = engine.panel.margin.branch_label(logic, behavior, 'seed3')
    old, old_rule = engine.original.make_d(logic, behavior, weighted)
    new, new_rule = solve_steering(logic, weighted, behavior, label, audit)
    margin = engine.panel.margin
    before = margin.commands(logic, weighted, label)
    old_final = None if old is None else margin.commands(logic, old, label)
    policies = {'W': weighted, 'C': new}
    if old is not None:
        policies['D_existing'] = old
    scores = {key: margin.projection.ppo_objective(logic.L, actor, groups)
              for key, actor in policies.items()}
    _, states, noise, cut, *_ = label
    executed = {key: margin.projection.single_row_commands(logic, actor, states, noise)
                for key, actor in policies.items()}
    assert all(logic.same(cmd[:, 0].numpy(), executed['W'][:, 0].numpy())
               for cmd in executed.values())
    changed = {key: int((cmd[:, 1] != executed['W'][:, 1]).sum()) for key, cmd in executed.items()}
    changed_at_label = bool(executed['C'][cut, 1] != executed['W'][cut, 1])
    feasible = new_rule['rule']['state'] == 'ENDPOINT_REACHED'
    qualified = feasible and changed_at_label and scores['C'] >= scores['W'] - 1e-12
    return dict(case=name, checkpoint=checkpoint_row, shared_record_sha256=[r['raw_sha256'] for r in rows],
                before=before, existing_rule=old_rule, existing_final=old_final,
                final_head=new_rule, ppo_scores=scores, changed_steer=changed,
                changed_at_label=changed_at_label, numerical_gate=qualified,
                failure_reasons=[] if qualified else [
                    reason for condition, reason in (
                        (not feasible, 'NO_FINAL_ENDPOINT_WITHIN_ORIGINAL_RADIUS'),
                        (not changed_at_label, 'NO_FLOAT32_COMMAND_CHANGE'),
                        (scores['C'] < scores['W'] - 1e-12, 'PPO_PROXY_BELOW_W')) if condition])


def main(audit):
    start = time.monotonic()
    stop = float(os.environ['STAGE_PRECHECK_STOP'])
    engine.parent.Resources.require_available()
    logic = engine.original.R.load_logic()
    engine.affinity(14)
    _, behavior, value, _, _ = engine.E.load_start(logic)
    # This qualification constructs disposable parameter tensors only.
    def forbidden(*args, **kwargs):
        raise AssertionError('Qualification cannot use native or optimizer steps')
    logic.Native.start = forbidden
    logic.L.torch.optim.Adam.step = forbidden
    rows = []
    for case in CASES:
        assert time.time() < stop
        engine.runner.confirm_threads()
        rows.append(batch(logic, case, behavior, value, audit))
    assert time.time() < stop
    print(json.dumps(dict(state='FINAL_HEAD_CONSTRAINT_PREFLIGHT', cases=rows,
                         audit=audit, native=0, physics=0, optimizer_steps=0,
                         persisted_candidates=0, elapsed_s=time.monotonic()-start),
                     indent=2, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', action='store_true')
    main(parser.parse_args().audit)

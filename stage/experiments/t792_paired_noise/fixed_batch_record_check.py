"""Check the full saved panel after a non-bitwise optimizer replay."""
import json
import time

import fixed_batch_gate as stage


def main():
    started = time.monotonic()
    stage.runner.confirm_threads()
    P = stage.P
    auth = P.read(stage.DOC / 'AUTHORIZATION.json')
    assert time.time() < auth['outer_stop']
    original_audit = P.read(stage.DOC / 'ACTUAL_AUDIT_EXIT.json')
    assert original_audit['Result'] == 'exit-code'
    assert not P.read(stage.DOC / 'RESULTS.json')['independent_audit']
    receipt = P.read(stage.DOC / 'EVIDENCE_REMOTE_RECEIPT.json')
    members = P.read(stage.DOC / 'evidence_sync/INVENTORY.json')['files']
    assert len(members) == receipt['paths'] == 20
    for member in members:
        P.checked(member)
    logic = stage.R.load_logic()
    L = logic.L
    jobs, chain, _, evidence = stage.inputs(logic)
    assert evidence == P.read(stage.DOC / 'OFFLINE_PREFLIGHT.json')['verification']
    _, behavior, _, _, _ = chain
    report = P.read(stage.OUT / 'main.json')
    trace = P.read(stage.OUT / 'UPDATE_TRACE.json')

    actors = {'shared': behavior.requires_grad_(False)}
    for label, filename in (('W', 'after_W_prime.pt'), ('D', 'D_prime.pt')):
        path = stage.OUT / filename
        expected = report[f'{label.lower()}_checkpoint']
        assert P.sha(path.read_bytes()) == expected['file_sha256']
        stored = L.torch.load(path, weights_only=label == 'D', map_location='cpu')
        assert L.M.digest(stored) == expected['state_sha256']
        q = actors[label] = L.make_actor()
        L.set_adapters(q, stored['adapters'])
        assert q.phash() == stored['policy' if label == 'D' else 'policy_hash']
        if label == 'W':
            for field, part, key in (('actor_opt', 'actor', 'optimizer_sha256'),
                                     ('adapters', 'actor', 'parameters_sha256'),
                                     ('value_opt', 'value', 'optimizer_sha256'),
                                     ('value', 'value', 'parameters_sha256')):
                assert L.M.digest(stored[field]) == trace[part][-1][key]

    rebuilt, rule = stage.make_d(logic, actors['shared'], actors['W'])
    assert rebuilt is not None
    diagnostic = dict(rule_equal=rule == report['d_rule'],
                      d_rebuilt_policy_sha256=rebuilt.phash(),
                      d_saved_policy_sha256=actors['D'].phash())
    records = []
    for index, expected in enumerate(report['rows']):
        assert expected['record'] == f'episode_{index:02d}.npz'
        task, phase, seed = (expected[key] for key in ('task', 'stage', 'seed'))
        assert task in jobs['tasks']
        actor = actors['shared' if phase == 'shared' else phase[0]]
        job = jobs['tasks'][task]['job']
        path = stage.OUT / expected['record']
        observed = stage.panel.read_episode(logic, actor, path, task, job, policy_seed=seed,
                                            record_slot=stage.SLOTS[job['case']['step_cap']])
        assert dict(observed, stage=phase, seed=seed, record=path.name) == expected
        records.append(observed['raw_sha256'])
    assert tuple((row['task'], row['seed']) for row in report['rows'][:4]) == stage.TRAIN
    assert sum(row['physics'] for row in report['rows']) == report['physics']
    assert records[4] == records[6] and report['w_first_loss_exact']
    stage.runner.confirm_threads()
    assert time.time() < auth['outer_stop']
    print(json.dumps(dict(state='INDEPENDENT_FULL_RECORD_AND_SAVED_MODEL_CHECK_PASS',
                          optimizer_trace_bitwise=False, evidence_paths=len(members),
                          records=len(records), d_reconstruction=diagnostic,
                          native=0, physics=0, optimizer_steps=0,
                          elapsed_s=time.monotonic()-started), indent=2))


if __name__ == '__main__':
    main()

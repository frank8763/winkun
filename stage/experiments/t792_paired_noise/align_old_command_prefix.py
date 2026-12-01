"""Align executed commands on one archived old-task failure history."""
import json

import two_arm_replay as exp


PREFIX_STEPS = 3900
PERSISTENCE = 3
COMMAND_THRESHOLD = 1e-4
TASK = 'dev_task6_21'


def first_run(np, values, steps):
    for start in range(len(values) - PERSISTENCE + 1):
        window = values[start:start+PERSISTENCE]
        if (np.abs(window) >= COMMAND_THRESHOLD).all() and (np.sign(window) == np.sign(window[0])).all():
            finish = start + PERSISTENCE
            return dict(start_decision=start, stop_decision_exclusive=finish,
                        start_physics=int(steps[start]), stop_physics=int(steps[finish]),
                        signed_deltas=window.tolist(), rms=float(np.sqrt(np.mean(window**2))))
    return None


def main():
    P, logic = exp.P, exp.R.load_logic()
    L, np = logic.L, logic.np
    docs = exp.INITIAL_DOC / 'isolated_resume'
    run = P.RUNS / 't792_two_arm_replay_resumed'
    comparison = P.read(docs / 'AUDIT_RECONCILIATION.json')
    assert comparison['state'] == 'PASS_AFTER_SERIALIZATION_RECONCILIATION'
    report = comparison['result']
    contract = exp.verified_contract()

    def checked(path, digest):
        return P.checked(dict(path=str(path.relative_to(P.ROOT)), sha256=digest))

    initial, reference, _, _, _ = exp.load_start(logic)
    weighted = L.make_actor()
    checkpoint_path = checked(run / 'after_W.pt', report['checkpoints']['W']['file_sha256'])
    checkpoint = L.torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    assert L.M.digest(checkpoint) == report['checkpoints']['W']['state_sha256']
    assert L.M.L.fixed_hash(reference) == L.M.L.fixed_hash(weighted)
    L.set_adapters(weighted, checkpoint['adapters'])
    manifest = P.read(P.MANIFEST)
    assert initial['policy_hash'] == reference.phash() and checkpoint['policy_hash'] == weighted.phash()

    outcome = report['panels']['W'][0]
    assert outcome['task'] == TASK and not outcome['safe'] and outcome['collision']
    path = checked(run / 'episode_08.npz', outcome['raw_sha256'])
    failure = logic.load(path)
    assert L.verify(weighted, failure, TASK, None, contract)['collision']
    parent_sha = P.read(exp.T786_DOC / 'RESULTS.json')['baseline']['raw_hashes'][16]
    parent = logic.load(checked(exp.check.BASELINE / 'episode_16.npz', parent_sha))
    assert L.verify(reference, parent, TASK, None, contract)['safe']

    steps = np.r_[0, np.cumsum(failure['counts'], dtype=np.int64)]
    cut = int(np.searchsorted(steps, PREFIX_STEPS))
    assert steps[cut] == PREFIX_STEPS and cut == 39
    assert logic.same(failure['counts'][:cut], parent['counts'][:cut])
    gap = np.linalg.norm(failure['poses'][:cut+1,:2] - parent['poses'][:cut+1,:2], axis=1)
    assert int(np.flatnonzero(gap >= .01)[0]) == cut

    def commands(actor):
        actor.reset_noise()
        actor.sample = False
        hidden, rows = None, []
        with L.torch.no_grad():
            for state in failure['states'][:cut+1]:
                action, _, hidden, _ = actor.step(L.torch.from_numpy(state[None]), hidden)
                rows.append(action[0].numpy().copy())
        return np.stack(rows)

    ref_commands, w_commands = commands(reference), commands(weighted)
    assert logic.same(w_commands, failure['actions'][:cut+1])
    differences = w_commands.astype('f8') - ref_commands.astype('f8')
    channels = {}
    for index, channel in enumerate(('drive', 'steer')):
        before = differences[:cut,index]
        nonzero = np.flatnonzero(before)
        channels[channel] = dict(
            first_changed_decision=int(nonzero[0]) if nonzero.size else None,
            first_changed_physics=int(steps[nonzero[0]]) if nonzero.size else None,
            changed_decisions=int(nonzero.size), rms=float(np.sqrt(np.mean(before**2))),
            max_abs=float(np.abs(before).max()), max_abs_physics=int(steps[np.abs(before).argmax()]),
            first_persistent=first_run(np, before, steps),
            both_saturated_same_limit=int(((np.abs(w_commands[:cut,index]) == 1) & (before == 0)).sum()))

    options = [(channel, info['first_persistent']) for channel, info in channels.items() if info['first_persistent']]
    chosen = min(options, key=lambda pair: (pair[1]['start_decision'], -pair[1]['rms'])) if options else None
    rows = [dict(decision=i, physics=int(steps[i]), archived_xy_gap_m=float(gap[i]),
                 t786_on_w_history=ref_commands[i].tolist(), w_executed=w_commands[i].tolist(),
                 w_minus_t786=differences[i].tolist()) for i in range(cut+1)]
    out = dict(task=TASK, prefix_physics=PREFIX_STEPS, native=0, physics=0, optimizer_steps=0,
               t786_checkpoint_sha256=manifest['candidate']['sha256'],
               w_checkpoint_sha256=report['checkpoints']['W']['file_sha256'],
               failure_sha256=outcome['raw_sha256'], reference_success_sha256=parent_sha,
               persistent_rule=dict(min_command_abs=COMMAND_THRESHOLD, consecutive_holds=PERSISTENCE,
                                    same_sign=True, tie_break='Higher RMS within the first three holds'),
               channels=channels, selected=dict(channel=chosen[0], **chosen[1]) if chosen else None,
               rows=rows)
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()

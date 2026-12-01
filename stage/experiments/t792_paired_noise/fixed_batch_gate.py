"""A single shared PPO batch with a reproducible W loss gate before D."""
from datetime import datetime
import fcntl
import io
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
from zoneinfo import ZoneInfo

import hold06_panel as runner


P, R, Parent, panel, E = runner.P, runner.R, runner.Parent, runner.panel, runner.E
DOC = panel.BASE / 'fixed_batch_gate'
OUT = P.RUNS / 't792_fixed_batch_gate'
PROTOCOL = panel.BASE / 'FIXED_BATCH_FORGETTING_GATE.md'
ENTRY = Path(__file__).resolve()
PREFIX = 'stage-day-t792-fixed-batch'
UNITS = {mode: f'{PREFIX}-{mode}.service' for mode in ('main', 'audit', 'sync')}
SUPERVISOR = f'{PREFIX}-supervisor.service'
LIMITS = dict(main=380, audit=45, sync=60)
STOP = datetime(2026, 12, 1, 20, tzinfo=ZoneInfo('Asia/Shanghai')).timestamp()
TRAIN = tuple(zip((E.check.TRAIN_IDS[0],)*2 + (E.check.TRAIN_IDS[1],)*2,
                  (2026120101, 2026120102, 2026120103, 2026120104), strict=True))
OLD, NEW = E.check.OLD_IDS, E.check.NEW_IDS
SLOTS = {23334: 448*1024, 34697: 576*1024, 64112: 2**20}
ANCHOR = '2ce98eb607d9806ba9aa497e1d98b3b69ed869ccd7196051aad2d34d656fb45c'
runner.DOC = panel.DOC = Parent.DOC = P.DOC = DOC
runner.OUT = panel.OUT = Parent.OUT = OUT
runner.UNITS, runner.SUPERVISOR, runner.ENTRY = UNITS, SUPERVISOR, ENTRY
runner.LIMITS = LIMITS
runner.POST_LIMITS_BY_NATIVE = {6: dict(audit=30, sync=45), 7: dict(audit=40, sync=50),
                                9: dict(audit=40, sync=50)}
panel.OWN, panel.ADMISSION = 8768 * 1024, 10721479884 + 28*2**20
runner.PATHS = [path.relative_to(P.ROOT) for path in
                (ENTRY, Path(runner.__file__), Path(panel.__file__), P.HERE/'record_audit.py', DOC)]


def capacity(logic):
    np = logic.np
    path = 'stage/runs/t792_hold06_head_swap/episode_00.npz'
    meta = P.read(panel.BASE / 'hold06_head_swap/evidence_sync/INVENTORY.json')['files']
    fixture = logic.load(P.checked(next(row for row in meta if row['path'] == path)))
    rows = len(fixture['states'])
    result = {}
    for cap, slot in SLOTS.items():
        count = (cap+99)//100
        record = {key: np.zeros((value.shape[0]+count-rows, *value.shape[1:]), dtype=value.dtype)
                  if value.ndim and value.shape[0] in (rows, rows+1) else value
                  for key, value in fixture.items()}
        record['task'] = np.asarray(max(E.TASKS, key=len))
        record['terminal_json'] = np.zeros(64*1024, dtype=np.uint8)
        record['seed'] = np.array([TRAIN[0][1], -1], dtype=np.int64)
        size = len(logic.recording.encode(record))
        assert size <= slot
        result[str(cap)] = dict(decisions=count, worst_bytes=size, slot=slot)
    return result


def inputs(logic):
    manifest = P.read(P.MANIFEST)
    assert manifest['candidate']['sha256'] == ANCHOR
    jobs = E.verified_contract()
    assert OLD == ('dev_task6_21', 'hold_task6_06')
    assert NEW == ('t502_field_sector2_offset1', 't502_field_sector5_offset1')
    assert set(jobs['tasks']) == set(OLD + NEW + tuple(task for task, _ in TRAIN))
    caps = {name: item['job']['case']['step_cap'] for name, item in jobs['tasks'].items()}
    assert sum(caps[task] for task, _ in TRAIN) == 197618
    assert sum(caps[task] for task in OLD) == 46668
    assert sum(caps[task] for task in NEW) == 69394
    parent, actor, value, adam, value_adam = E.load_start(logic)
    replay = E.check.replay_features(logic, actor)
    evidence = dict(initial_policy_sha256=actor.phash(), initial_checkpoint_sha256=ANCHOR,
                    replay_label_hashes={str(k): v for k, v in replay[2].items()}, capacity=capacity(logic))
    return jobs, (parent, actor, value, adam, value_adam), replay, evidence


class Clock:
    def __init__(self, end):
        self.end = end

    def time(self):
        now = time.time()
        assert now < self.end, 'Fixed science deadline'
        runner.confirm_threads()
        return now


def model_checkpoint(logic, name, state, limit, main):
    path = OUT / name
    L = logic.L
    digest = L.M.digest(state)
    if main:
        buffer = io.BytesIO()
        L.torch.save(state, buffer)
        assert buffer.tell() <= limit
        with path.open('xb') as file:
            file.write(buffer.getbuffer())
    assert path.stat().st_size <= limit
    assert L.M.digest(L.torch.load(path, map_location='cpu', weights_only=name.startswith('D'))) == digest
    return dict(state_sha256=digest, file_sha256=P.sha(path.read_bytes()))


def first_adam_step(L, actor, groups, replay, parent):
    torch = L.torch
    parameters = L.M.L.variables(actor)
    loss = E.actor_objective(L, actor, groups, replay, E.ARMS['W'], initial_step=True)
    gradients = torch.autograd.grad(loss, parameters)
    copies = [p.detach().clone().requires_grad_(True) for p in parameters]
    for p, gradient in zip(copies, gradients, strict=True):
        p.grad = gradient.detach().clone()
    torch.nn.utils.clip_grad_norm_(copies, 1., error_if_nonfinite=True)
    return E.check.one_adam_step(torch, copies, [p.grad for p in copies], parent['actor_opt'])[0]


def make_d(logic, behavior, weighted):
    L, torch = logic.L, logic.L.torch
    margin = panel.margin
    label = margin.branch_label(logic, behavior, 'seed3')
    original = L.adapters(weighted)
    candidate = L.make_actor()
    L.set_adapters(candidate, original)
    candidate.drive_adapter.requires_grad_(True)
    candidate.steer_adapter.requires_grad_(True)
    parameters = L.M.L.variables(candidate)
    origin = torch.nn.utils.parameters_to_vector(parameters).detach()
    baseline = torch.nn.utils.parameters_to_vector(
        [p for module in (behavior.drive_adapter, behavior.steer_adapter) for p in module.parameters()]).detach()
    radius = float((origin - baseline).norm())
    original_command = margin.commands(logic, candidate, label)
    ascent = margin.action_gradient(L, candidate, label, parameters)
    rule = margin.solve(logic, candidate, parameters, origin, ascent, radius, label, original_command)
    if rule['state'] != 'ENDPOINT_REACHED':
        return None, rule
    restore = {key: original[key] if key.startswith('drive_adapter.') else value
               for key, value in L.adapters(candidate).items()}
    L.set_adapters(candidate, restore)
    candidate.requires_grad_(False)
    _, states, noise, cut, *_ = label
    before = margin.projection.single_row_commands(logic, weighted, states, noise)
    after = margin.projection.single_row_commands(logic, candidate, states, noise)
    assert logic.same(before[:, 0].numpy(), after[:, 0].numpy())
    changed = int((before[:, 1] != after[:, 1]).sum())
    rule.update(steer_changed_holds=changed, steering_command_changed_at_label=bool(before[cut, 1] != after[cut, 1]),
                policy_sha256=candidate.phash())
    if not rule['steering_command_changed_at_label']:
        rule['state'] = 'NO_EXECUTED_STEER_CHANGE_AT_LABEL'
        return None, rule
    assert changed and candidate.phash() != weighted.phash()
    return candidate, rule


def run_batch(logic, jobs, chain, replay, end, main):
    L = logic.L
    parent, weighted, value, adam, value_adam = chain
    behavior = L.make_actor()
    L.set_adapters(behavior, parent['adapters'])
    assert behavior.phash() == weighted.phash() == parent['policy_hash']
    rows = []
    checked = []
    started = end - LIMITS['main']
    clock = Clock(min(end, started+210) if main else end)

    def ensure_reset(task, actor, seed):
        if task in checked:
            return
        job = jobs['tasks'][task]['job']
        if main:
            assert panel.collect(logic, actor, task, job, 0, clock.end, cancel=True,
                                 check_resources=runner.confirm_threads, policy_seed=seed) == 'ZERO_STEP_PASS'
        checked.append(task)

    def run_episode(task, actor, stage, seed=None):
        clock.time()
        job = jobs['tasks'][task]['job']
        slot = SLOTS[job['case']['step_cap']]
        i = len(rows)
        if main:
            with L.torch.no_grad():
                panel.collect(logic, actor, task, job, i, clock.end, check_resources=runner.confirm_threads,
                              record_slot=slot, policy_seed=seed)
        path = OUT / f'episode_{i:02d}.npz'
        outcome = panel.read_episode(logic, actor, path, task, job, policy_seed=seed, record_slot=slot)
        row = dict(outcome, stage=stage, seed=seed, record=path.name)
        rows.append(row)
        return row

    for task, seed in dict(TRAIN).items():
        ensure_reset(task, behavior, seed)
    for task in OLD:
        ensure_reset(task, behavior, None)
    shared = [run_episode(task, behavior, 'shared', seed) for task, seed in TRAIN]
    saved = [panel.restore_record(logic, logic.load(OUT / row['record'])) for row in shared]
    groups = E.common_batch(L, weighted, value, saved, shared)
    first = first_adam_step(L, weighted, groups, replay, parent)
    trace = dict(actor=E.update_actor(L, weighted, adam, groups, replay, 'W', first, clock),
                 value=E.update_value(L, value, value_adam, groups, clock),
                 advantages_sha256=L.M.digest([group[-1] for group in groups]))
    if main:
        P.save(OUT / 'UPDATE_TRACE.json', trace)
    assert P.read(OUT / 'UPDATE_TRACE.json') == trace
    weighted_hashes = model_checkpoint(logic, 'after_W_prime.pt', L.checkpoint((weighted, value, adam, value_adam)),
                                       640*1024, main)
    weighted.requires_grad_(False)
    w_old = [run_episode(task, weighted, 'W_old') for task in OLD]
    w_lost = [row['task'] for row in w_old if not row['safe']]
    w_new, d_panel, exact, d_hashes, rule = [], [], None, None, None
    status = 'W_NO_FORGETTING_SIGNAL'
    if w_lost:
        if main:
            clock.end = min(started+300, end)
        original = next(row for row in w_old if row['task'] == w_lost[0])
        repeated = run_episode(w_lost[0], weighted, 'W_first_loss_exact')
        a, b = [logic.load(OUT / row['record']) for row in (original, repeated)]
        exact = a.keys() == b.keys() and all(logic.same(a[key], b[key]) for key in a)
        status = 'W_FIRST_LOSS_NOT_EXACT'
        if exact:
            for task in NEW:
                ensure_reset(task, weighted, None)
            w_new = [run_episode(task, weighted, 'W_new') for task in NEW]
            status = 'W_NEW_TASK_GATE_FAILED'
            if all(row['safe'] for row in w_new):
                candidate, rule = make_d(logic, behavior, weighted)
                status = 'D_NO_EFFECTIVE_TREATMENT'
                if candidate is not None:
                    if main:
                        clock.end = end
                    state = dict(policy=candidate.phash(), adapters=L.adapters(candidate))
                    d_hashes = model_checkpoint(logic, 'D_prime.pt', state, 128*1024, main)
                    d_panel = [run_episode(task, candidate, 'D_panel') for task in OLD + NEW]
                    status = 'D_PANEL_COMPLETE'
    if main:
        P.save(OUT/'RESET_PREFLIGHT.json', checked)
    assert P.read(OUT/'RESET_PREFLIGHT.json') == checked
    assert len(list(OUT.glob('episode_*.npz'))) == len(rows) <= 13
    total_physics = sum(row['physics'] for row in rows)
    assert total_physics <= 453076
    d_lost = [row['task'] for row in d_panel[:2] if not row['safe']] if d_panel else None
    d_new = sum(row['safe'] for row in d_panel[2:]) if d_panel else None
    return dict(state=status, rows=rows, w_lost=w_lost, w_first_loss_exact=exact,
                w_new_safe=sum(row['safe'] for row in w_new) if w_new else None,
                d_lost=d_lost, d_new_safe=d_new, fewer_lost=len(w_lost)-len(d_lost) if d_panel else None,
                pass_gate=d_lost == [] and d_new == 2, d_rule=rule, native=len(rows),
                commands=len(rows)+len(checked)+2, physics=total_physics,
                optimizer=dict(actor=4, value=16), heldout_used=False,
                w_checkpoint=weighted_hashes, d_checkpoint=d_hashes)


def scientific(mode):
    assert UNITS[mode] in Path('/proc/self/cgroup').read_text().splitlines()[-1].split('/')
    assert P.read(DOC / 'SOURCE_LOCK.json') == panel.source_lock()
    signal.signal(signal.SIGTERM, runner.fail_on_signal)
    end = float(os.environ['STAGE_NIGHT_ACTION_STOP'])
    logic = R.load_logic()
    jobs, chain, replay, evidence = inputs(logic)
    assert jobs == P.read(DOC/'INPUT_CONTRACT.json')
    assert evidence == P.read(DOC/'OFFLINE_PREFLIGHT.json')['verification']
    with (P.RUNS/'.stage_writer.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if mode == 'main':
            panel.storage()
            OUT.mkdir()
            logic.C.OUT, logic.C.DOC = OUT, DOC
            torch = logic.L.torch
            try:
                original_backward, original_step = torch.Tensor.backward, torch.optim.Adam.step
                try:
                    logic.Native.start(0, end)
                finally:
                    # This caller alternates authorized learning with no-grad collections.
                    torch.Tensor.backward, torch.optim.Adam.step = original_backward, original_step
                try:
                    P.save(OUT/'NATIVE_AFFINITY.json', runner.confirm_threads(narrow=True))
                    result = run_batch(logic, jobs, chain, replay, end, True)
                finally:
                    assert logic.Native.close() == os.getpid()
                P.save(OUT/'main.json', result)
                panel.storage()
            except BaseException:
                (OUT/'main_failure.txt').write_text(traceback.format_exc())
                raise
        else:
            result = run_batch(logic, jobs, chain, replay, end, False)
            assert result == P.read(OUT/'main.json')
            P.save(OUT/'audit.json', result)


def preflight():
    runner.confirm_threads()
    logic = R.load_logic()
    _, _, _, evidence = inputs(logic)
    runner.confirm_threads()
    P.save(DOC/'OFFLINE_PREFLIGHT.json', dict(verification=evidence, storage=panel.storage(),
                                            physics=0, optimizer=0))


def launch():
    with (DOC/'launch.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not (DOC/'AUTHORIZATION.json').exists() and not OUT.exists()
        assert not subprocess.check_output(['systemctl', '--user', 'list-units', 'stage-*',
                                            '--state=running', '--no-legend', '--plain'], text=True).strip()
        Parent.exited([SUPERVISOR, *UNITS.values()])
        evidence = P.read(DOC/'OFFLINE_PREFLIGHT.json')['verification']
        assert evidence['initial_checkpoint_sha256'] == ANCHOR
        jobs = E.verified_contract()
        start = time.monotonic()
        while True:
            snapshot = Parent.Resources.require_available()
            if time.monotonic()-start >= 30:
                break
            time.sleep(.5)
        P.save(DOC/'PRE_WINDOW_ISOLATION.json', dict(seconds=time.monotonic()-start, **snapshot))
        stop = min(STOP, time.time()+570)
        auth = dict(outer_stop=stop, campaign_hard_stop=STOP, own_bytes=panel.OWN,
                    native=13, physics=453076, commands=21, units=UNITS, supervisor=SUPERVISOR,
                    holds=LIMITS, train=TRAIN, old=OLD, new=NEW, optimizer=dict(actor=4, value=16),
                    user_increase_mib=28, initial=ANCHOR, hard_bytes=panel.HARD,
                    admission_bytes=panel.ADMISSION, protocol_sha256=P.sha(PROTOCOL.read_bytes()),
                    storage=panel.storage(), heldout_excluded=True)
        P.save(DOC/'AUTHORIZATION.json', auth)
        P.save(DOC/'INPUT_CONTRACT.json', jobs)
        P.save(DOC/'SOURCE_LOCK.json', panel.source_lock())
        P.save(DOC/'REGISTERED_UNITS.json', dict(units=UNITS, supervisor=SUPERVISOR))
        head = Parent.publish('Register one shared T792 PPO batch and conditional D gate', runner.PATHS)
        P.save(DOC/'SOURCE_REMOTE_RECEIPT.json', dict(commit=head, lsremote_verified=True))
        assert time.time()+sum(LIMITS.values())+30 < stop
        Parent.Resources.require_available()
        Parent.start(SUPERVISOR, stop-time.time(), '15', '15', '384M',
                     ['/usr/bin/python3', str(ENTRY), 'supervise'], 'supervisor')


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode in ('main', 'audit'):
        scientific(mode)
    else:
        {'launch': launch, 'preflight': preflight, 'supervise': runner.supervise,
         'transport': runner.transport}[mode]()

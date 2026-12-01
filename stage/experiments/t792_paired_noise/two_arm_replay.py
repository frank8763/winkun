"""One shared PPO batch and one locked comparison of old-task replay weights."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
import copy
import fcntl
import io
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

# Spawn copies the coordinator's historical import search path. Put the
# experiment's own contract first again before importing controller support.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_replay_adam as check

R = check.branch.R
P, Parent = R.P, R.Parent
MODE = sys.argv[1] if len(sys.argv) > 1 else ''
MODE_PREFIX = next((prefix for prefix in ('repair-', 'resume-') if MODE.startswith(prefix)), '')
RECOVERY = bool(MODE_PREFIX)
RESUME = MODE_PREFIX == 'resume-'
INITIAL_DOC = check.DOC / 'two_arm_replay'
INITIAL_OUT = P.RUNS / 't792_two_arm_replay'
DOC = INITIAL_DOC / 'isolated_resume' if RESUME else INITIAL_DOC / 'startup_repair' if RECOVERY else INITIAL_DOC
OUT = P.RUNS / 't792_two_arm_replay_resumed' if RESUME else P.RUNS / 't792_two_arm_replay_repaired' if RECOVERY else INITIAL_OUT
T786_DOC = P.ROOT / 'stage/docs/day_20261130/t786'
TASKS = check.TRAIN_IDS + check.OLD_IDS + check.NEW_IDS
EVAL_IDS = check.OLD_IDS + check.NEW_IDS
TRAIN = list(zip((TASKS[0], TASKS[0], TASKS[1], TASKS[1]), check.FIXTURE_SEEDS, strict=True))
EVAL = [(name, None) for name in EVAL_IDS]
REQUESTS = TRAIN + EVAL + EVAL + [(name, None) for name in TASKS]
ARMS = {'U': (1, 1), 'W': (2, 1)}
RESERVATION = 8781824
UNIT_PREFIX = 'stage-day-t792-two-arm' + ('-resumed' if RESUME else '-repaired' if RECOVERY else '')
UNITS = {key: f'{UNIT_PREFIX}-{key}.service' for key in ('main', 'audit', 'sync')}
SUPERVISOR = f'{UNIT_PREFIX}-supervisor.service'
PATHS = [path.relative_to(P.ROOT) for path in (
    Path(__file__), Path(check.__file__), DOC, check.DOC / 'TWO_ARM_PREFLIGHT_AND_REMAINING_BUDGET.md')]
P.DOC = Parent.DOC = DOC
P.OUT = Parent.OUT = OUT
P.UNITS, P.SUPERVISOR = UNITS, SUPERVISOR
R.ENTRY = Path(__file__).resolve()
R.LIMITS = dict(main=358. if RECOVERY else 360., audit=45., sync=50. if RECOVERY else 60.)


def source_lock():
    sources = R.locked_sources()
    for path in (P.ROOT / 'run_stage.sh', Path(Parent.Resources.__file__),
                 Parent.Night.HERE / 'transport.py', Parent.Night.HERE / 'stage1130_support.py',
                 P.ROOT / 'stage/experiments/completed_run_sync/sync.py',
                 P.ROOT / PATHS[3]):
        sources[str(path.relative_to(P.ROOT))] = P.sha(path.read_bytes())
    return sources


def verified_contract():
    assert P.sha(P.MANIFEST.read_bytes()) == P.MANIFEST_SHA
    manifest = P.read(P.MANIFEST)
    assert manifest['id'] == P.TASK and not set(TASKS) & {P.TASK, 'dev_task6_00', 'dev_task6_23'}
    P.checked(manifest['candidate'])
    path = T786_DOC / 'INPUT_CONTRACT.json'
    assert P.sha(path.read_bytes()) == P.read(T786_DOC / 'AUTHORIZATION.json')['input_contract_sha256']
    archived = P.read(path)['tasks']
    tasks = {key: archived[key] for key in TASKS}
    for name, entry in tasks.items():
        job = entry['job']
        assert job['id'] == name and entry['job']['initial_contract']
        reset = Path(job['exact_snapshot'])
        assert reset.is_absolute() and P.sha(reset.read_bytes()) == entry['reset_snapshot_sha256']
    caps = {name: item['job']['case']['step_cap'] for name, item in tasks.items()}
    assert 2 * sum(caps.values()) == 429742
    assert 2 * sum(caps[name] for name in check.TRAIN_IDS) == 197618
    result = P.read(T786_DOC / 'RESULTS.json')
    assert result['independent_audit']
    assert all(result['baseline']['ordered_outcomes'][i]['safe'] for i in (16, 17, 20, 21))
    return dict(tasks=tasks)


def check_space(auth):
    own = Parent.Night.used(OUT)
    startup = Parent.Night.used(INITIAL_OUT) if RECOVERY else 0
    projected = Parent.Night.used(P.RUNS) - own - startup + auth['own_bytes']
    margin = auth['admission_bytes'] - projected - 128*2**20
    assert own + startup <= auth['own_bytes'] and margin > 0
    assert projected < auth['hard_bytes'] and shutil.disk_usage(P.ROOT).free > 40*2**30
    return dict(new_bytes=own, projected_bytes=projected, admission_margin_after_reservation=margin,
                hard_free_after_reservation=auth['hard_bytes']-projected,
                filesystem_free=shutil.disk_usage(P.ROOT).free)


def launch():
    DOC.mkdir(parents=True, exist_ok=True)
    with (DOC / 'launch.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not (DOC / 'AUTHORIZATION.json').exists() and not OUT.exists()
        units = subprocess.check_output(['systemctl', '--user', 'list-units', 'stage-day-t792-*',
                                         '--all', '--no-legend', '--plain'], text=True)
        Parent.exited(line.split()[0] for line in units.splitlines() if line.split())
        Parent.exited([SUPERVISOR, *UNITS.values()])
        contract = verified_contract()
        probe = probe_worker_import()
        now = time.time()
        auth = dict(epoch=now, latest_admission=now+900, outer_stop=now+1560,
                    scope='One four-episode shared batch and two locked four-episode final panels',
                    science_s=390, audit_s=45, transport_s=60, main_active_s=360,
                    native=12, physics=429742, commands=20, actor_per_role=8, value_per_role=16,
                    own_bytes=RESERVATION, hard_bytes=10*2**30,
                    admission_bytes=10721479884+19*2**20, authorized_admission_increase_bytes=19*2**20,
                    heldout_excluded='dev_task6_00', other_task_excluded='dev_task6_23',
                    user_source='按方案开始，同意本轮准入+19 MiB。先复测磁盘和Phase物理核隔离，再采4条共享回合，用真实优势确认裁剪和Adam后更新不同才开两臂。',
                    units=UNITS, supervisor=SUPERVISOR, next_root_automatic=False)
        if RECOVERY:
            prior = P.read(INITIAL_DOC / 'POST_FINALIZER_CHECK.json')
            assert prior['backup_complete'] and not prior['independent_audit']
            assert {file.name for file in INITIAL_OUT.iterdir()} == {'main_failure.txt'}
            log = INITIAL_DOC / 'main.log'
            assert "module 'contract' has no attribute 'DOC'" in log.read_text()
            cutoff = P.read(INITIAL_DOC / 'ACTUAL_ADMISSION.json')['outer_stop']
            prior_main = P.read(INITIAL_DOC / 'main_work_cost.json')['active_seconds']
            prior_sync = P.read(INITIAL_DOC / 'ACTUAL_SYNC_EXIT.json')['observed_s']
            assert prior_main + R.LIMITS['main'] <= 360
            assert prior_sync + R.LIMITS['sync'] <= 60
            auth.update(main_active_s=R.LIMITS['main'], prior_native=0, prior_physics=0, prior_commands=0,
                        prior_main_active_s=prior_main, prior_sync_upper_s=prior_sync,
                        sync_window_s=R.LIMITS['sync'], original_deadline_preserved=True)
            if RESUME:
                previous = INITIAL_DOC / 'startup_repair'
                assert not (previous / 'ACTUAL_MAIN_LAUNCH.json').exists()
                assert not (P.RUNS / 't792_two_arm_replay_repaired').exists()
                assert 'No stable physically separate CPU admission' in P.read(previous / 'RESULTS.json')['error']
                auth.update(prior_action_stop=cutoff, prior_admission_closed=True,
                            user_resume='先确认子进程导入修复通过，等 Phase 物理核稳定隔离后重新锁定窗口，沿用原额度继续。')
            else:
                assert cutoff - now > 400
                auth.update(latest_admission=cutoff-370, outer_stop=cutoff)
                relative_log = log.relative_to(P.ROOT)
                subprocess.run(['git', 'add', '-f', '--', relative_log], cwd=P.ROOT, check=True)
                PATHS.append(relative_log)
        P.save(DOC / 'AUTHORIZATION.json', dict(auth, storage=check_space(auth)))
        P.save(DOC / 'REGISTERED_UNITS.json', dict(units=UNITS, supervisor=SUPERVISOR))
        P.save(DOC / 'INPUT_CONTRACT.json', contract)
        P.save(DOC / 'SCHEDULE.json', dict(train=TRAIN, evaluate=EVAL, arms=ARMS, zero_step_tasks=TASKS))
        P.save(DOC / 'SPAWN_IMPORT_CHECK.json', probe)
        P.save(DOC / 'SOURCE_LOCK.json', source_lock())
        source = Parent.publish('Register T792 uniform and outcome-weighted single-batch comparison', PATHS)
        P.save(DOC / 'SOURCE_REMOTE_RECEIPT.json', dict(commit=source, lsremote_verified=True))
        Parent.start(SUPERVISOR, auth['outer_stop'] - time.time(), '15', '15', '384M',
                     ['/usr/bin/python3', str(R.ENTRY), MODE_PREFIX + 'supervise'],
                     'supervisor')


def worker_import_receipt():
    import contract
    path = Path(contract.__file__).resolve()
    assert path == P.HERE / 'contract.py' and contract is P
    return dict(state='PASS', child_pid=os.getpid(), contract=str(path.relative_to(P.ROOT)),
                contract_sha256=P.sha(path.read_bytes()), task=P.TASK, native=0, physics=0, optimizer=0)


def probe_worker_import():
    # Give the child the same kind of conflicting first search path that the
    # real coordinator's historical runtime imports left behind.
    collision = P.ROOT / 'stage/experiments/t437_joint_closed_loop_rl'
    assert (collision / 'contract.py').is_file()
    sys.path.insert(0, str(collision))
    try:
        with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context('spawn')) as pool:
            receipt = pool.submit(worker_import_receipt).result(timeout=10)
        assert receipt['child_pid'] != os.getpid()
        return receipt
    finally:
        sys.path.pop(0)


def worker_start(end):
    worker_import_receipt()
    logic = R.load_logic()
    assert Path(logic.Native.__file__).resolve() == P.HERE.parent / 't786_ppo_retention_baseline/t786_native.py'
    logic.C.OUT = OUT
    logic.C.DOC = DOC
    logic.C.requests = lambda: REQUESTS
    logic.Native.time = R.B.WorkClock(DOC / 'main_clock.json', end)

    def preserve(signum, frame):
        raise TimeoutError(f'Native worker stopped by signal {signum}')

    signal.signal(signal.SIGTERM, preserve)
    return logic.Native.start(0, R.LIMITS['main'])


def worker_request(index, weights, cancel):
    import t786_native
    return t786_native.collect(index, weights, cancel)


def worker_close():
    import t786_native
    return t786_native.close()


@contextmanager
def native_worker(end):
    context = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=1, mp_context=context) as pool:
        pid = pool.submit(worker_start, end).result()
        P.save(OUT / 'WORKER.json', dict(
            pid=pid, cpus=sorted(os.sched_getaffinity(pid)),
            startticks=Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19]))
        try:
            yield pool
        finally:
            assert pool.submit(worker_close).result() == pid


def load_start(logic):
    L = logic.L
    manifest = P.read(P.MANIFEST)
    candidate = P.checked(manifest['candidate'])
    checkpoint = L.torch.load(candidate, map_location='cpu', weights_only=False)
    assert checkpoint['base'] == L.C.LOCK
    assert L.M.digest(checkpoint) == P.read(T786_DOC / 'RESULTS.json')['baseline']['batch_state_hashes'][-1]
    assert all(int(state['step']) == 16 for state in checkpoint['actor_opt']['state'].values())
    assert all(int(state['step']) == 64 for state in checkpoint['value_opt']['state'].values())
    actor, value, adam, value_adam = L.make()
    L.set_adapters(actor, checkpoint['adapters'])
    value.load_state_dict(checkpoint['value'])
    adam.load_state_dict(copy.deepcopy(checkpoint['actor_opt']))
    value_adam.load_state_dict(copy.deepcopy(checkpoint['value_opt']))
    assert L.M.digest(L.checkpoint((actor, value, adam, value_adam))) == L.M.digest(checkpoint)
    return checkpoint, actor, value, adam, value_adam


def read_episode(logic, index, actor, contract, pool=None):
    name, seed = REQUESTS[index]
    charged = None
    if pool is not None:
        charged = pool.submit(worker_request, index, logic.L.adapters(actor), False).result()
    path = OUT / f'episode_{index:02d}.npz'
    assert path.stat().st_size <= logic.C.SLOT
    record = logic.load(path)
    outcome = logic.L.verify(actor, record, name, seed, contract)
    assert not outcome['safe'] or not outcome['timeout']
    if charged is not None:
        assert charged == outcome['physics']
    assert record['max_abs_xy'].shape == record['counts'].shape
    assert (record['max_abs_xy'] >= logic.np.abs(record['poses'][:, :2]).max(axis=1)).all()
    assert record['max_abs_xy'][-1] >= logic.np.abs(record['last_pose'][:2]).max()
    assert abs(record['final'][0] - record['initial'][0] - .002*outcome['physics']) < 1e-8
    return record, dict(outcome, task=name, seed=seed, raw_sha256=P.sha(path.read_bytes()))


def common_batch(L, actor, value, records, outcomes):
    torch = L.torch
    groups = []
    for a, result in zip(records, outcomes, strict=True):
        features = L.M.features(actor, a, result['task'], result['raw_sha256'])
        with torch.no_grad():
            raw = torch.from_numpy(a['raw'])
            old_density = L.density(torch.from_numpy(a['location']), raw)
            target = torch.full_like(old_density, float(result['safe']) - float(result['collision']))
            advantage = target - value(features['f'])
        groups.append((features, raw, old_density, target, advantage))
    assert len(groups) == 4
    return groups


def actor_objective(L, actor, groups, replay, weights, initial_step):
    terms = []
    for features, raw, old_density, _, advantage in groups:
        ratio = (L.density(L.M.location(actor, features), raw) - old_density).exp()
        if initial_step:
            assert float((ratio.detach()-1).abs().max()) < 1e-10
        terms.append(L.torch.minimum(ratio*advantage, ratio.clamp(.8, 1.2)*advantage).sum()/512)
    return -L.torch.stack(terms).mean() + check.replay_penalty(L, actor, replay, weights)


def on_policy_gate(L, actor, groups, replay, checkpoint):
    torch = L.torch
    parameters = L.M.L.variables(actor)
    trials = []
    for weights in (ARMS['U'], ARMS['W'], (2, 2)):
        loss = actor_objective(L, actor, groups, replay, weights, initial_step=True)
        gradients = torch.autograd.grad(loss, parameters)
        clones = [p.detach().clone().requires_grad_(True) for p in parameters]
        for p, g in zip(clones, gradients, strict=True):
            p.grad = g.detach().clone()
        norm = torch.nn.utils.clip_grad_norm_(clones, 1., error_if_nonfinite=True)
        clipped = [p.grad for p in clones]
        updated, delta = check.one_adam_step(torch, clones, clipped, checkpoint['actor_opt'])
        trials.append((updated, delta, float(norm), L.M.digest(clipped)))
    (u, du, norm_u, gu), (w, dw, norm_w, gw), (same_u, _, _, same_gu) = trials
    assert gu == same_gu and torch.equal(u, same_u)
    difference = dw - du
    different = bool(not torch.equal(u, w) and float(difference.norm()) > 0)
    result = dict(pass_gate=different, same_weight_bitwise=True, raw_grad_l2_U=norm_u, raw_grad_l2_W=norm_w,
                  parameter_update_difference_l2=float(difference.norm()),
                  parameter_update_difference_max_abs=float(difference.abs().max()),
                  differing_parameters=int((u != w).sum()),
                  actual_advantage_sha256=L.M.digest([row[-1] for row in groups]),
                  clipped_gradient_sha256={'U': gu, 'W': gw})
    return result, dict(U=u, W=w)


def update_actor(L, actor, adam, groups, replay, arm, first_step, clock):
    parameters = L.M.L.variables(actor)
    fixed = L.M.L.fixed_hash(actor)
    trace = []
    for index in range(4):
        clock.time()
        adam.zero_grad(set_to_none=True)
        loss = actor_objective(L, actor, groups, replay, ARMS[arm], initial_step=index == 0)
        loss.backward()
        norm = L.torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        gradient_sha = L.M.digest([p.grad for p in parameters])
        adam.step()
        if index == 0:
            assert L.torch.equal(L.torch.cat([p.detach().flatten() for p in parameters]), first_step)
        trace.append(dict(loss=float(loss.detach()), norm=float(norm), gradient_sha256=gradient_sha,
                          parameters_sha256=L.M.digest(L.adapters(actor)),
                          optimizer_sha256=L.M.digest(adam.state_dict())))
    assert fixed == L.M.L.fixed_hash(actor)
    assert all(int(state['step']) == 20 for state in adam.state.values())
    return trace


def update_value(L, value, adam, groups, clock):
    trace = []
    for _ in range(16):
        clock.time()
        adam.zero_grad(set_to_none=True)
        loss = L.torch.stack([(value(features['f'])-target).square().mean()
                              for features, _, _, target, _ in groups]).mean()
        loss.backward()
        norm = L.torch.nn.utils.clip_grad_norm_(value.parameters(), 1., error_if_nonfinite=True)
        gradient_sha = L.M.digest([p.grad for p in value.parameters()])
        adam.step()
        trace.append(dict(loss=float(loss.detach()), norm=float(norm), gradient_sha256=gradient_sha,
                          parameters_sha256=L.M.digest(value.state_dict()),
                          optimizer_sha256=L.M.digest(adam.state_dict())))
    assert all(int(state['step']) == 80 for state in adam.state.values())
    return trace


def checkpoint_arm(L, arm, actor, value, adam, value_adam, main):
    checkpoint = L.checkpoint((actor, value, adam, value_adam))
    path = OUT / f'after_{arm}.pt'
    digest = L.M.digest(checkpoint)
    if main:
        buf = io.BytesIO()
        L.torch.save(checkpoint, buf)
        assert buf.tell() <= 2**20
        with path.open('xb') as file:
            file.write(buf.getbuffer())
    else:
        assert L.M.digest(L.torch.load(path, map_location='cpu', weights_only=False)) == digest
    return dict(state_sha256=digest, file_sha256=P.sha(path.read_bytes()))


def verdict(panels):
    old_loss = {arm: {r['task'] for r in panel[:2] if not r['safe']} for arm, panel in panels.items()}
    new_safe = {arm: [r['task'] for r in panel[2:] if r['safe']] for arm, panel in panels.items()}
    incidents = {arm: {part: {key: sum(r[key] for r in group) for key in ('collision', 'boundary')}
                       for part, group in (('old', panel[:2]), ('new', panel[2:]))}
                 for arm, panel in panels.items()}
    safety = all(incidents['W'][part][key] <= incidents['U'][part][key]
                 for part in ('old', 'new') for key in ('collision', 'boundary'))
    less = old_loss['W'] < old_loss['U']
    return dict(state=('PASS' if less and len(new_safe['W']) == 2 and safety else
                       'NO_ROOM_TO_REDUCE_LOSS' if not old_loss['U'] else 'PASS_CRITERIA_NOT_MET'),
                old_lost={key: sorted(val) for key, val in old_loss.items()}, new_safe=new_safe,
                old_loss_reduction=len(old_loss['U'])-len(old_loss['W']),
                strict_old_subset=less, safety_gate=safety, incidents=incidents)


def run_batch(logic, pool, mode, clock):
    L = logic.L
    main = mode == 'main'
    contract = verified_contract()
    assert contract == P.read(DOC / 'INPUT_CONTRACT.json')
    checkpoint, uniform, value, adam_u, value_adam = load_start(logic)
    _, weighted, _, adam_w, _ = load_start(logic)
    assert uniform.phash() == weighted.phash() == checkpoint['policy_hash']
    replay = check.replay_features(logic, uniform)
    if main:
        weights = L.adapters(uniform)
        checks = [pool.submit(worker_request, index, weights, True).result() for index in range(12, 18)]
        assert checks == ['ZERO_STEP_PASS']*6
        assert clock.time() < 45. - P.read(DOC / 'AUTHORIZATION.json').get('prior_main_active_s', 0.)
        P.save(OUT / 'RESET_PREFLIGHT.json', dict(task_ids=list(TASKS), native=0, physics=0))
    else:
        assert P.read(OUT / 'RESET_PREFLIGHT.json')['task_ids'] == list(TASKS)
    batch = [read_episode(logic, index, uniform, contract, pool) for index in range(4)]
    records, shared = zip(*batch, strict=True)
    groups = common_batch(L, uniform, value, records, shared)
    gate, first_steps = on_policy_gate(L, uniform, groups, replay, checkpoint)
    if main:
        P.save(OUT / 'REAL_ADVANTAGE_GATE.json', gate)
    else:
        assert gate == P.read(OUT / 'REAL_ADVANTAGE_GATE.json')
    result = dict(gate=gate, shared=list(shared), label_sha256={str(seed): sha for seed, sha in replay[2].items()})
    if gate['pass_gate']:
        actors = {'U': (uniform, adam_u), 'W': (weighted, adam_w)}
        trace = {arm: update_actor(L, actor, adam, groups, replay, arm, first_steps[arm], clock)
                 for arm, (actor, adam) in actors.items()}
        trace['shared_value'] = update_value(L, value, value_adam, groups, clock)
        paths = {arm: checkpoint_arm(L, arm, actor, value, adam, value_adam, main)
                 for arm, (actor, adam) in actors.items()}
        if main:
            P.save(OUT / 'UPDATE_TRACE.json', trace)
        else:
            assert trace == P.read(OUT / 'UPDATE_TRACE.json')
        panels = {arm: [read_episode(logic, index, actor, contract, pool)[1]
                        for index in range(start, start+4)]
                  for (arm, (actor, _)), start in zip(actors.items(), (4, 8), strict=True)}
        result.update(panels=panels, checkpoints=paths, verdict=verdict(panels),
                      actors=8, value=16, native=12, commands=20,
                      physics=sum(r['physics'] for r in (*shared, *panels['U'], *panels['W'])))
    else:
        result.update(verdict=dict(state='IDENTICAL_FIRST_UPDATE'), actors=0, value=0,
                      native=4, commands=12, physics=sum(r['physics'] for r in shared))
        assert not (OUT / 'after_U.pt').exists() and not (OUT / 'episode_04.npz').exists()
    auth = P.read(DOC / 'AUTHORIZATION.json')
    assert result['physics'] <= auth['physics'] and result['native'] <= auth['native']
    assert result['commands'] <= auth['commands']
    assert len(list(OUT.glob('episode_*.npz'))) == result['native']
    if not main:
        assert result == P.read(OUT / 'main.json')
    P.save(OUT / f'{mode}.json', result)


def scientific(mode):
    logic = R.load_logic()
    assert UNITS[mode] in Path('/proc/self/cgroup').read_text().splitlines()[-1].split('/')
    end = float(os.environ['STAGE_NIGHT_ACTION_STOP'])
    P.save(DOC / f'{mode}_import_ready.json', dict(pid=os.getpid(), physics=0, models_loaded=False))
    clock_path = DOC / f'{mode}_clock.json'
    while P.read(clock_path)['started'] is None:
        assert time.time() < end
        time.sleep(.05)
    clock = R.B.WorkClock(clock_path, end)
    with (P.RUNS / '.stage_writer.lock').open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if mode == 'main':
                OUT.mkdir()
                with native_worker(end) as pool:
                    run_batch(logic, pool, mode, clock)
            else:
                run_batch(logic, None, mode, clock)
        except BaseException:
            if OUT.exists():
                (OUT / f'{mode}_failure.txt').write_text(traceback.format_exc())
            raise


def reconcile_audit():
    """Finish only the serialization check after the original independent replay."""
    assert RESUME
    actual = P.read(DOC / 'ACTUAL_ADMISSION.json')
    assert time.time() < actual['outer_stop']
    Parent.exited([SUPERVISOR, *UNITS.values()])
    assert not (DOC / 'AUDIT_RECONCILIATION.json').exists()
    prior = P.read(DOC / 'RESULTS.json')
    receipt = P.read(DOC / 'EVIDENCE_REMOTE_RECEIPT.json')
    assert not prior['independent_audit'] and prior['result'] == P.read(OUT / 'main.json')
    assert receipt['state'] == 'FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED'
    source = P.read(DOC / 'SOURCE_REMOTE_RECEIPT.json')['commit']
    original = subprocess.check_output(['git', 'show', f'{source}:{Path(__file__).relative_to(P.ROOT)}'],
                                       cwd=P.ROOT, text=True)
    assert "label_sha256=replay[2]" in original
    error = (OUT / 'audit_failure.txt').read_text()
    assert 'line 433, in run_batch' in error
    assert original.splitlines()[432].strip() == "assert result == P.read(OUT / 'main.json')"
    assert not (OUT / 'audit.json').exists()
    inventory = P.read(DOC / 'evidence_sync/INVENTORY.json')['files']
    assert len(inventory) == receipt['paths']
    for row in inventory:
        P.checked(row)
    result = prior['result']
    assert result['gate'] == P.read(OUT / 'REAL_ADVANTAGE_GATE.json')
    assert result['gate']['pass_gate']
    start = time.monotonic()
    logic = R.load_logic()
    L = logic.L

    def forbidden(*args, **kwargs):
        raise RuntimeError('Audit reconciliation forbids new optimization')

    L.torch.Tensor.backward = L.torch.autograd.grad = L.torch.optim.Adam.step = forbidden
    contract = verified_contract()
    assert contract == P.read(DOC / 'INPUT_CONTRACT.json')
    checkpoint, actor, _, _, _ = load_start(logic)
    label_hashes = check.replay_features(logic, actor)[2]
    assert label_hashes != result['label_sha256']
    assert {str(key): value for key, value in label_hashes.items()} == result['label_sha256']
    dispatch = [read_episode(logic, i, actor, contract)[1] for i in range(4)]
    assert dispatch == result['shared']
    trace = P.read(OUT / 'UPDATE_TRACE.json')
    assert [len(trace[key]) for key in ('U', 'W', 'shared_value')] == [4, 4, 16]
    panels = {}
    for arm, first in (('U', 4), ('W', 8)):
        path = OUT / f'after_{arm}.pt'
        end_state = L.torch.load(path, map_location='cpu', weights_only=False)
        assert dict(state_sha256=L.M.digest(end_state), file_sha256=P.sha(path.read_bytes())) == result['checkpoints'][arm]
        assert end_state['base'] == checkpoint['base']
        assert L.M.digest(end_state['actor_opt']) == trace[arm][-1]['optimizer_sha256']
        assert L.M.digest(end_state['adapters']) == trace[arm][-1]['parameters_sha256']
        assert L.M.digest(end_state['value_opt']) == trace['shared_value'][-1]['optimizer_sha256']
        assert L.M.digest(end_state['value']) == trace['shared_value'][-1]['parameters_sha256']
        L.set_adapters(actor, end_state['adapters'])
        panels[arm] = [read_episode(logic, i, actor, contract)[1] for i in range(first, first+4)]
    assert panels == result['panels']
    assert verdict(panels) == result['verdict']
    assert result['physics'] == sum(r['physics'] for r in (*dispatch, *panels['U'], *panels['W']))
    assert (result['native'], result['commands'], result['actors'], result['value']) == (12, 20, 8, 16)
    seconds = time.monotonic() - start
    used = P.read(DOC / 'audit_work_cost.json')['active_seconds']
    assert used + seconds < P.read(DOC / 'AUTHORIZATION.json')['audit_s']
    P.save(DOC / 'AUDIT_RECONCILIATION.json', dict(
        state='PASS_AFTER_SERIALIZATION_RECONCILIATION', original_audit_exit_preserved=True,
        reason='JSON converts the two integer seed keys in label_sha256 to strings',
        original_audit_checked_gate_update_trace_checkpoints_and_panel_before_compare=True,
        summary_rechecked_pristine_inputs_and_twelve_record_hashes=True,
        scientific_source=source, backup_readback_verified=True, backup_asset_paths=len(inventory),
        additional_native=0, additional_physics=0, additional_optimizer=0,
        original_active_s=used, reconciliation_s=seconds, result=result))
    print(json.dumps(result['verdict'], indent=2))


def transport():
    import transport as adapter
    adapter.C.DOC, adapter.C.OUT = DOC, OUT
    adapter.C.IDENTIFIER = 't792-two-arm-replay' + ('-resumed' if RESUME else '-repaired' if RECOVERY else '')
    adapter.C.exited = Parent.exited
    adapter.main()


def supervise():
    auth = P.read(DOC / 'AUTHORIZATION.json')
    assert SUPERVISOR in Path('/proc/self/cgroup').read_text().splitlines()[-1].split('/')
    assert P.read(DOC / 'SOURCE_LOCK.json') == source_lock()
    R.space = check_space
    error, backup_error, result, audited, backed = None, None, None, False, False
    try:
        R.await_stable(auth)
        auth = dict(auth, outer_stop=min(auth['outer_stop'], time.time()+660))
        P.save(DOC / 'ACTUAL_ADMISSION.json', dict(stable_s=R.STABLE, outer_stop=auth['outer_stop'],
               resources=Parent.Resources.require_available(), storage=check_space(auth)))
        R.phase('main', dict(auth, outer_stop=auth['outer_stop']-(120 if RECOVERY else 140)), MODE_PREFIX)
        result = P.read(OUT / 'main.json')
        R.phase('audit', dict(auth, outer_stop=auth['outer_stop']-(60 if RECOVERY else 72)), MODE_PREFIX)
        audited = result == P.read(OUT / 'audit.json')
        assert audited
    except Exception:
        error = traceback.format_exc()
    Parent.exited(UNITS.values())
    P.save(DOC / 'RESULTS.json', dict(result=result, independent_audit=audited, error=error))
    try:
        if OUT.exists():
            Parent.publish('Record T792 two-arm replay results before evidence sync', PATHS)
            check_space(auth)
            while Parent.Resources.snapshot()['overlap'] and time.time()+R.LIMITS['sync'] < auth['outer_stop']:
                time.sleep(.5)
            R.phase('sync', auth, MODE_PREFIX)
            P.save(DOC / 'EVIDENCE_REMOTE_RECEIPT.json', Parent.validate_backup())
            backed = True
    except Exception:
        backup_error = traceback.format_exc()
    Parent.exited(UNITS.values())
    P.save(DOC / 'POST_FINALIZER_CHECK.json', dict(independent_audit=audited, backup_complete=backed,
           backup_error=backup_error, actual_units={unit: Parent.show(unit) for unit in UNITS.values()},
           originals_deleted=0, heldout_used=False, next_root_automatic=False))
    Parent.publish('Publish T792 two-arm replay final evidence receipts', PATHS)


if __name__ == '__main__':
    mode = MODE.removeprefix(MODE_PREFIX)
    if mode == 'static':
        verified_contract()
        print(probe_worker_import())
        print(check_space(dict(own_bytes=RESERVATION, hard_bytes=10*2**30,
                               admission_bytes=10721479884+19*2**20)))
    elif mode in ('main', 'audit'):
        scientific(mode)
    elif mode == 'reconcile-audit':
        reconcile_audit()
    else:
        {'launch': launch, 'supervise': supervise, 'transport': transport}[mode]()

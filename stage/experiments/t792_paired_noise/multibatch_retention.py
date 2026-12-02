"""Run the locked two-batch PPO retention comparison with independent replay."""
from contextlib import contextmanager
from datetime import datetime
import copy
import fcntl
import io
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from zoneinfo import ZoneInfo

import fixed_batch_gate as original
from third_batch_archive_audit import check_recorded_gradients

P, E, panel, runner, parent = original.P, original.E, original.panel, original.runner, original.Parent
ENTRY = Path(__file__).resolve()
ENGINE = ENTRY
EXTRA_SOURCE = ()
PLAN = panel.BASE / 'MULTIBATCH_RETENTION_PROTOCOL.md'
LOCK = panel.BASE / 'MULTIBATCH_RETENTION_LOCK.json'
DOC = panel.BASE / 'multibatch_retention'
OUT = P.RUNS / 't792_multibatch_retention'
SPEC = P.read(LOCK)
BATCHES = SPEC['batches']
COST = SPEC['budget']['per_batch']
OWN = SPEC['budget']['one_batch']['own_bytes']
ADMISSION = SPEC['budget']['admission_base_bytes'] + 83 * 2**20
PREFIX = 'stage-t792-multibatch'
EVIDENCE_PREFIX = 't792-multibatch-retention'
SUPERVISOR = PREFIX + '-supervisor.service'
OLD, NEW = tuple(SPEC['old_eval_order']), tuple(SPEC['new_eval_order'])
NAMES = OLD + NEW
SLOTS = original.SLOTS
LIMITS = {'main': COST['science_s'], 'audit': COST['audit_s'], 'sync': COST['full_backup_s']}
TZ = ZoneInfo('Asia/Shanghai')
LEARN_STOP = datetime(2026, 12, 2, 7, 30, tzinfo=TZ).timestamp()
ALL_STOP = datetime(2026, 12, 2, 9, tzinfo=TZ).timestamp()
PATHS = [p.relative_to(P.ROOT) for p in (ENTRY, PLAN, LOCK, DOC)]
read, save, sha = parent.read, parent.save, parent.Night.sha


def unit(batch, mode):
    return f'{PREFIX}-{batch["id"].replace("_", "-")}-{mode}.service'


def units(batch):
    return {mode: unit(batch, mode) for mode in LIMITS}


def configure(batch):
    parent.DOC = DOC / batch['id']
    parent.OUT = panel.OUT = OUT / batch['id']


def bind_scientific_output(batch):
    # systemd starts a fresh interpreter that does not inherit these globals.
    configure(batch)
    folder = OUT / batch['id']
    assert panel.collect.__globals__['OUT'] == parent.OUT == folder, 'Wrong batch output route'
    assert folder != original.OUT and folder.parent == OUT
    return folder


def locked_inputs():
    assert sha(LOCK) == '8f06c12488fd7019f343f55efb27d6a868e9c5aba3fc18187cd1002ea7ae31cc'
    assert sha(PLAN) == 'd14dc2ee6afb7ff221b37947fed18545125d213c0ecc6a2cc0d2df98a7b18161'
    train = ('t502_field_sector0_offset1', 't502_field_sector7_offset2')
    schedule = []
    for index, batch in enumerate(SPEC['batches']):
        assert batch['id'] == f'batch_{index+1}'
        assert batch['arm_eval_order'] == (['W', 'U', 'S', 'D'] if index == 0 else ['W', 'U', 'D', 'S'])
        rows = [(task, 2026120201 + 4*index + i) for i, task in
                enumerate((train[0], train[0], train[1], train[1]))]
        assert batch['rollouts'] == [list(row) for row in rows]
        schedule.extend(rows)
    assert len(SPEC['batches']) == 2 and len({seed for _, seed in schedule}) == 8
    assert OLD == original.OLD and NEW == original.NEW
    assert set(SPEC['task_inputs']) == set(train + NAMES)
    assert not set(SPEC['task_inputs']).intersection(SPEC['excluded'])
    assert SPEC['weights'] == {k:list(v) for k,v in E.ARMS.items()} and SPEC['noise_sigma'] == .05
    reference = SPEC['common_checkpoint']
    records = [reference, SPEC['task_contract_source'], SPEC['nominal_replay'], *SPEC['software_refs'],
               *reference['archived_deterministic_evaluation'].values()]
    for item in SPEC['retention_labels'].values():
        records.extend((item, item['verified_receipt']))
    for item in SPEC['task_inputs'].values():
        records.append(item['snapshot'])
    for row in records:
        assert not any(held in row['path'] for held in SPEC['excluded'])
        assert sha(P.ROOT / row['path']) == row['sha256']
    jobs = E.verified_contract()
    for name, entry in jobs['tasks'].items():
        locked = SPEC['task_inputs'][name]
        job = entry['job']
        assert job['case']['step_cap'] == locked['step_cap']
        assert job['initial_contract'] == locked['initial']
        assert job['exact_snapshot'] == locked['snapshot']['path']
    return jobs


def source_lock():
    files = (ENTRY, ENGINE, PLAN, LOCK, Path(parent.__file__), Path(parent.Night.__file__), *EXTRA_SOURCE)
    return {**panel.source_lock(), **{str(p.relative_to(P.ROOT)): sha(p) for p in files}}


def storage():
    used = parent.Night.used(P.RUNS)
    own = parent.Night.used(OUT)
    capacity = len(BATCHES)*OWN
    projected = used - own + capacity
    free = shutil.disk_usage(P.RUNS).free
    margin = ADMISSION - projected - SPEC['budget']['margin_bytes']
    assert own <= capacity and all(parent.Night.used(OUT / b['id']) <= OWN for b in BATCHES)
    assert margin > 0 and projected < panel.HARD and free > 40*2**30
    return dict(runs_bytes=used, own_bytes=own, projected_bytes=projected,
                admission_remaining_after_margin=margin, filesystem_free=free)


def data_inputs(logic):
    jobs, chain, replay, evidence = original.inputs(logic)
    parent_state = chain[0]
    assert logic.L.M.digest(parent_state) == SPEC['common_checkpoint']['internal_state_sha256']
    assert evidence['replay_label_hashes'] == {k:v['sha256'] for k,v in SPEC['retention_labels'].items()}
    return jobs, chain, replay, evidence


def checkpoint(logic, path, state, limit, main, weights_only):
    torch = logic.L.torch
    if main:
        blob = io.BytesIO()
        torch.save(state, blob)
        assert blob.tell() <= limit
        with path.open('xb') as out:
            out.write(blob.getbuffer())
    assert path.stat().st_size <= limit
    loaded = torch.load(path, weights_only=weights_only, map_location='cpu')
    assert logic.L.M.digest(loaded) == logic.L.M.digest(state)
    return dict(file_sha256=sha(path), state_sha256=logic.L.M.digest(loaded))


def as_actor(L, weights):
    policy = L.make_actor().requires_grad_(False)
    L.set_adapters(policy, weights)
    return policy


def train_actor(logic, chain, replay, groups, arm, first, clock, folder, main):
    L, np, torch = logic.L, logic.np, logic.L.torch
    _, actor, _, adam, _ = chain
    parameters = L.M.L.variables(actor)
    names = {id(v):name for name,v in actor.named_parameters()}
    order = [names[id(v)] for v in parameters]
    captured = [[] for _ in parameters]
    masks = []

    class ActorClock:
        def time(self):
            now = clock.time()
            with torch.no_grad():
                flags = []
                for features, raw, source_density, _, advantage in groups:
                    ratio = (L.density(L.M.location(actor, features), raw) - source_density).exp()
                    scaled, clipped = ratio*advantage, ratio.clamp(.8,1.2)*advantage
                    flags.extend((ratio < .8, ratio > 1.2, scaled < clipped, scaled == clipped))
                masks.append(L.M.digest(flags))
            return now

    replay_state = copy.deepcopy((actor, adam)) if not main else None
    hooks = [v.register_hook(lambda g, store=store: store.append(g.detach().clone()))
             for v, store in zip(parameters, captured, strict=True)]
    try:
        trace = E.update_actor(L, actor, adam, groups, replay, arm, first, ActorClock())
    finally:
        for hook in hooks:
            hook.remove()
    grads = np.stack([np.concatenate([g.numpy().ravel() for g in row])
                      for row in zip(*captured, strict=True)])
    assert grads.dtype == np.float64 and grads.shape == (4, 11906) and np.isfinite(grads).all()
    npy, json_path = folder / f'{arm}_preclip.npy', folder / f'{arm}_trace.json'
    if main:
        with npy.open('xb') as out:
            np.save(out, grads, allow_pickle=False)
        save(json_path, dict(actor=trace, masks=masks, parameters=order, preclip_sha256=sha(npy)))
    saved = read(json_path)
    assert sha(npy) == saved['preclip_sha256']
    assert saved['masks'] == masks and saved['parameters'] == order
    assert npy.stat().st_size + json_path.stat().st_size < 512*1024
    if main:
        return actor, adam, None
    recorded = np.load(npy, allow_pickle=False)
    assert recorded.shape == grads.shape and recorded.dtype == grads.dtype and np.isfinite(recorded).all()
    errors = np.abs(recorded - grads).max(axis=1)
    assert np.all(errors <= 1e-12*np.maximum(1, np.abs(recorded).max(axis=1)))
    assert [step['norm'] > 1 for step in trace] == [step['norm'] > 1 for step in saved['actor']]
    slices = np.split(recorded, np.cumsum([v.numel() for v in parameters])[:-1], axis=1)
    preclip = [[torch.from_numpy(g.reshape(v.shape).copy()) for g in col]
               for col, v in zip(slices, parameters, strict=True)]
    check_recorded_gradients(L, *replay_state, preclip, saved['actor'])
    return *replay_state, dict(actor_bitwise=trace == saved['actor'], gradient_max_abs=errors.tolist(),
                              ppo_masks_exact=True, recorded_gradient_adam_exact=True)


def corrections(logic, behavior, weighted, replay):
    L, torch = logic.L, logic.L.torch
    margin = panel.margin
    directed, rule = original.make_d(logic, behavior, weighted)
    if directed is None:
        return dict(D=weighted, S=weighted), dict(D=rule, S='NO_D_DISPLACEMENT')
    nominal = replay[0]
    model = as_actor(L, L.adapters(weighted))
    steer = list(model.steer_adapter.parameters())
    model.steer_adapter.requires_grad_(True)
    loss = (L.M.location(model, nominal).clamp(-1,1) - nominal['target']).square().mean() / .2**2
    g = -torch.cat([x.detach().flatten() for x in torch.autograd.grad(loss, steer)])
    initial = torch.cat([x.detach().flatten() for x in weighted.steer_adapter.parameters()])
    terminal = torch.cat([x.detach().flatten() for x in directed.steer_adapter.parameters()])
    size = float((terminal - initial).norm())
    norm = float(g.norm())
    assert size > 0 and torch.isfinite(g).all()
    label = margin.branch_label(logic, behavior, 'seed3')
    details = dict(D=rule, D_after_drive_restore=margin.commands(logic, directed, label), D_delta_l2=size)
    if norm == 0:
        return dict(D=directed, S=None), dict(details, S='ZERO_NOMINAL_GRADIENT')
    margin.copy_vector(torch, steer, initial + size*g/norm)
    model.requires_grad_(False)
    # Reconstruct the deployable actor before checking the actual displacement.
    model = as_actor(L, L.adapters(model))
    actual = torch.cat([x.detach().flatten() for x in model.steer_adapter.parameters()])
    relative = abs(float((actual - initial).norm()) - size) / size
    assert all(logic.same(L.adapters(q)[key].numpy(), value.numpy())
               for q in (directed, model) for key, value in L.adapters(weighted).items()
               if key.startswith('drive_adapter.'))
    assert all(L.M.L.fixed_hash(q) == L.M.L.fixed_hash(weighted) for q in (directed,model))
    data = logic.load(P.ROOT / SPEC['nominal_replay']['path'])
    states = data['states']
    noise = torch.zeros((len(states),2),dtype=torch.float64)
    commands = [margin.projection.single_row_commands(logic,q,states,noise).numpy()
                for q in (weighted, model)]
    assert logic.same(commands[0][:,0], commands[1][:,0])
    delta = commands[1][:,1] - commands[0][:,1]
    status = 'MATCHED'
    if relative > SPEC['correction_arms']['relative_l2_tolerance']:
        status = 'NORM_MISMATCH'
    elif model.phash() == directed.phash():
        status = 'SAME_CANDIDATE'
    elif not (delta != 0).any():
        status = 'NO_EXECUTED_STEER_CHANGE'
    details.update(S=status,S_delta_l2=float((actual-initial).norm()),relative_l2_error=relative,
                   S_changed_steer=int((delta != 0).sum()),S_max_nominal_steer_delta=float(abs(delta).max()))
    return dict(D=directed,S=model if status in ('MATCHED','SAME_CANDIDATE','NO_EXECUTED_STEER_CHANGE') else None), details


def learn(logic, chain, replay, behavior, records, rows, clock, folder, main):
    L = logic.L
    groups = E.common_batch(L, chain[1], chain[2], records, rows)
    ppo_gate, first = E.on_policy_gate(L,chain[1],groups,replay,chain[0])
    assert ppo_gate['pass_gate']
    arm_chains = {'W':chain,'U':E.load_start(logic)}
    replays, recomputed, checks = {}, {}, {}
    for arm, arm_chain in arm_chains.items():
        recomputed[arm] = arm_chain[1]
        actor, adam, checked = train_actor(logic,arm_chain,replay,groups,arm,first[arm],clock,folder,main)
        replays[arm] = actor,adam
        if checked is not None:
            checks[arm] = checked
    _,_,value,_,value_adam = chain
    value_trace = E.update_value(L,value,value_adam,groups,clock)
    if main:
        save(folder / 'SHARED_UPDATE.json',dict(ppo_gate=ppo_gate,value=value_trace))
    expected = read(folder / 'SHARED_UPDATE.json')
    # Recomputed gradients may round differently. Advantage and the independently repeated control must agree.
    assert expected['ppo_gate']['actual_advantage_sha256'] == ppo_gate['actual_advantage_sha256']
    assert expected['ppo_gate']['pass_gate'] and expected['value'] == value_trace
    actors, receipts = {}, {}
    for arm, (actor,adam) in replays.items():
        state = L.checkpoint((actor,value,adam,value_adam))
        receipts[arm] = checkpoint(logic,folder/f'after_{arm}.pt',state,640*1024,main,False)
        actors[arm] = as_actor(L,state['adapters'])
        assert actors[arm].phash() == state['policy_hash']
    fitted, rule = corrections(logic,behavior,actors['W'],replay)
    if not main:
        recalc_corrections, recalc_rule = corrections(logic,behavior,recomputed['W'],replay)
        assert recalc_rule['D']['state'] == rule['D']['state'] and recalc_rule['S'] == rule['S']
        recomputed.update(recalc_corrections)
    for arm, policy in fitted.items():
        if policy is not None and policy.phash() != actors['W'].phash():
            state = dict(policy=policy.phash(),adapters=L.adapters(policy))
            receipts[arm] = checkpoint(logic,folder/f'{arm}.pt',state,128*1024,main,True)
    actors.update(fitted)
    return actors, receipts, rule, (checks,recomputed) if not main else None


def qualification(panels, rule, repeat):
    old_loss = {arm: None if rows is None else [r['task'] for r in rows[:2] if not r['safe']]
                for arm, rows in panels.items()}
    new_safe = {arm: None if rows is None else sum(r['safe'] for r in rows[2:])
                for arm, rows in panels.items()}
    comparisons = {arm: None if old_loss[arm] is None else len(old_loss[arm])-len(old_loss['D'])
                   for arm in ('W','S','U')}
    w_informative = bool(old_loss['W'] and repeat and repeat['exact'] and new_safe['W']==2)
    d_set = set(old_loss['D'])
    def extra_incident(arm):
        return any(r[key] and not ref[key]
                   for r,ref in zip(panels['D'],panels[arm],strict=True)
                   for key in ('collision','boundary'))
    passed = (w_informative and rule['S']=='MATCHED' and new_safe['D']==2
              and all(d_set < set(old_loss[arm]) and not extra_incident(arm) for arm in ('W','S'))
              and len(d_set)<=len(old_loss['U']))
    return dict(old_losses=old_loss,new_safe=new_safe,D_fewer_losses=comparisons,
                W_informative=w_informative,batch_pass=passed,
                D_strict_subset_of_U=d_set < set(old_loss['U']))


def evaluate(logic, batch, jobs, chain, replay, end, folder, main):
    L = logic.L
    clock = original.Clock(end)
    behavior = as_actor(L,chain[0]['adapters'])
    rows, checked = [], []
    if not main:
        reset = read(folder/'RESET_PREFLIGHT.json')
    def episode(task, policy, phase, seed=None, recalc=None):
        clock.time()
        job = jobs['tasks'][task]['job']
        slot = SLOTS[job['case']['step_cap']]
        if main:
            assert panel.collect.__globals__['OUT'] == logic.C.OUT == folder
        if task not in checked:
            if main:
                with L.torch.no_grad():
                    assert panel.collect(logic,policy,task,job,0,clock.end,cancel=True,
                            check_resources=runner.confirm_threads,policy_seed=seed)=='ZERO_STEP_PASS'
            checked.append(task)
        index = len(rows)
        path = folder/f'episode_{index:02d}.npz'
        if main:
            save(DOC/batch['id']/'PROGRESS.json',dict(phase=phase,task=task,seed=seed,index=index,epoch=time.time()))
            with L.torch.no_grad():
                panel.collect(logic,policy,task,job,index,clock.end,
                              check_resources=runner.confirm_threads,record_slot=slot,policy_seed=seed)
        row = panel.read_episode(logic,policy,path,task,job,policy_seed=seed,record_slot=slot)
        if recalc is not None:
            raw = logic.load(path)
            z = L.torch.from_numpy(raw['innovations'])
            recomputed = panel.margin.projection.single_row_commands(logic,recalc,raw['states'],z).numpy()
            assert logic.same(recomputed,raw['actions']), (phase,task,'rounded_actor_executed_commands')
        rows.append(dict(row,stage=phase,seed=seed,record=path.name))
        return rows[-1]

    shared = [episode(task,behavior,'shared',seed) for task,seed in batch['rollouts']]
    records = [panel.restore_record(logic,logic.load(folder/r['record'])) for r in shared]
    if main:
        save(folder/'SAMPLE_LOCK.json',dict(batch=batch['id'],rows=shared))
    assert read(folder/'SAMPLE_LOCK.json')==dict(batch=batch['id'],rows=shared)
    policies, receipts, rule, audit = learn(logic,chain,replay,behavior,records,shared,clock,folder,main)
    if main:
        save(folder/'FROZEN.json',dict(checkpoints=receipts,policy_hashes={
            k:q.phash() if q is not None else None for k,q in policies.items()},correction=rule))
    frozen = read(folder/'FROZEN.json')
    assert frozen==dict(checkpoints=receipts,policy_hashes={
        k:q.phash() if q is not None else None for k,q in policies.items()},correction=rule)
    panels, first_loss_repeat = {}, None
    policy_owners = {}
    for arm in batch['arm_eval_order']:
        policy = policies[arm]
        if policy is None:
            panels[arm] = None
            continue
        existing = policy_owners.get(policy.phash())
        recalc = None if main else audit[1][arm]
        if existing is None:
            panels[arm] = [episode(t,policy,arm,recalc=recalc) for t in NAMES]
            policy_owners[policy.phash()] = arm
        else:
            panels[arm] = [dict(r,reused_from=existing) for r in panels[existing]]
            if recalc is not None:
                for row in panels[arm]:
                    raw = logic.load(folder/row['record'])
                    cmd = panel.margin.projection.single_row_commands(logic,recalc,raw['states'],
                                                                      L.torch.from_numpy(raw['innovations']))
                    assert logic.same(cmd.numpy(),raw['actions'])
        if arm == 'W':
            lost = next((r for r in panels[arm][:2] if not r['safe']),None)
            if lost is not None:
                repeated = episode(lost['task'],policy,'W_first_old_loss_repeat',recalc=recalc)
                first_loss_repeat = dict(task=lost['task'],original=lost['record'],repeat=repeated['record'],
                                         exact=lost['raw_sha256']==repeated['raw_sha256'])
    if main:
        save(folder/'RESET_PREFLIGHT.json',checked)
    else:
        assert checked==reset
    total = sum(r['physics'] for r in rows)
    commands = len(rows)+len(checked)+2
    assert len(list(folder.glob('episode_*.npz')))==len(rows)
    assert total<=COST['physics'] and len(rows)<=COST['native'] and commands<=COST['commands']
    assert set(checked)==set(jobs['tasks'])
    result = dict(batch=batch['id'],rows=rows,panels=panels,checkpoints=frozen,repeat=first_loss_repeat,
                  verdict=qualification(panels,rule,first_loss_repeat),native=len(rows),
                  physics=total,commands=commands,optimizer=dict(actor=8,value=16),heldout_used=False)
    if not main:
        assert result==read(folder/'main.json')
        save(folder/'AUDIT_DETAIL.json',audit[0])
    clock.time()
    save(folder/('main.json' if main else 'audit.json'),result)


def affinity(cpu):
    # Imports of old runtimes can set affinity. Keep every live worker thread in Stage.
    for tid in Path('/proc/self/task').iterdir():
        try:
            os.sched_setaffinity(int(tid.name),{cpu})
        except ProcessLookupError:
            continue
    runner.confirm_threads()


@contextmanager
def native(logic, folder, document, end):
    logic.C.OUT, logic.C.DOC = folder, document
    torch = logic.L.torch
    backward, step = torch.Tensor.backward, torch.optim.Adam.step
    try:
        pid = logic.Native.start(0,end)
    finally:
        torch.Tensor.backward, torch.optim.Adam.step = backward,step
    try:
        assert pid==os.getpid()
        affinity(8)
        save(folder/'WORKER_IDENTITY.json',dict(pid=pid,affinity=runner.confirm_threads(),
                  startticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],
                  cgroup=Path('/proc/self/cgroup').read_text().strip()))
        yield
    finally:
        assert logic.Native.close()==os.getpid()


def write_probe(record_path, recording, np):
    fixture = {'kind': np.asarray('zero_physics_write_probe'), 'physics': np.asarray(0)}
    receipt = recording.persist(record_path, fixture, limit=4096)
    assert receipt['sha256'] == sha(record_path)
    with np.load(record_path, allow_pickle=False) as restored:
        assert all(np.array_equal(restored[key], value) for key, value in fixture.items())
    try:
        recording.persist(record_path, fixture, limit=4096)
    except FileExistsError:
        assert receipt['sha256'] == sha(record_path)
    else:
        raise AssertionError('Record writer allowed an overwrite')
    return receipt


def scientific(batch, mode, *, verify_route=False):
    folder = bind_scientific_output(batch)
    if verify_route:
        return dict(batch=batch['id'],mode=mode,collector_output=str(panel.collect.__globals__['OUT']),
                    expected_episode_zero=str(folder/'episode_00.npz'),native=0,physics=0)
    document = DOC/batch['id']
    assert unit(batch,mode) in Path('/proc/self/cgroup').read_text().strip().split('/')[-1]
    assert source_lock()==read(DOC/'SOURCE_LOCK.json')
    signal.signal(signal.SIGTERM,runner.fail_on_signal)
    end = float(os.environ['STAGE_NIGHT_ACTION_STOP'])
    with (P.RUNS/'.stage_writer.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        logic = original.R.load_logic()
        affinity(14)
        jobs,chain,replay,evidence = data_inputs(logic)
        assert jobs==read(DOC/'INPUT_CONTRACT.json')
        assert evidence==read(DOC/'PREFLIGHT.json')['evidence']
        if mode=='main':
            storage()
            folder.mkdir(parents=True,exist_ok=False)
            try:
                write_probe(folder/'ZERO_PHYSICS_WRITE_PROBE.npz', logic.recording, logic.np)
                with native(logic,folder,DOC,end):
                    evaluate(logic,batch,jobs,chain,replay,end,folder,True)
                storage()
            except BaseException:
                (folder/'main_failure.txt').write_text(traceback.format_exc())
                raise
        else:
            evaluate(logic,batch,jobs,chain,replay,end,folder,False)


def archived_cold(mode, folder):
    logic = original.R.load_logic()
    affinity(14)
    _,chain,replay,evidence = data_inputs(logic)
    archived = original.OUT
    existing = read(archived/'main.json')['rows'][:4]
    assert [r['seed'] for r in existing]==[2026120101,2026120102,2026120103,2026120104]
    records = []
    for r in existing:
        p = archived/r['record']
        assert sha(p)==r['raw_sha256']
        records.append(panel.restore_record(logic,logic.load(p)))
    behavior = as_actor(logic.L,chain[0]['adapters'])
    actors, weights, rule, audit = learn(logic,chain,replay,behavior,records,existing,
                                        original.Clock(time.time()+36),folder,mode=='cold-produce')
    if audit is not None:
        save(folder/'audit.json',dict(evidence=evidence,rule=rule,actor_audit=audit[0],
                  checkpoint_receipts=weights,policies={k:q.phash() if q is not None else None for k,q in actors.items()}))


def preflight():
    jobs = locked_inputs()
    parent.Resources.require_available()
    DOC.mkdir(exist_ok=True)
    assert not (DOC/'AUTHORIZATION.json').exists() and not OUT.exists()
    with tempfile.TemporaryDirectory(prefix='stage-retention-preflight-',dir='/dev/shm') as temporary:
        folder = Path(temporary)
        logs = {}
        clocks = {}
        for mode in ('cold-produce','cold-audit'):
            started = time.monotonic()
            r = subprocess.run([sys.executable,str(ENTRY),mode,str(folder)],check=False,
                               capture_output=True,text=True,timeout=45)
            clocks[mode] = time.monotonic()-started
            if r.returncode:
                save(DOC/f'{mode}_failure.json',dict(code=r.returncode,stdout=r.stdout,stderr=r.stderr))
                r.check_returncode()
            logs[mode] = dict(stdout=r.stdout,stderr=r.stderr)
        precheck = read(folder/'audit.json')
    assert all(secs<45 for secs in clocks.values())
    assert precheck['rule']['S']=='MATCHED'
    routes = []
    for batch in BATCHES:
        for mode in ('main','audit'):
            result = subprocess.run(
                [sys.executable,str(ENTRY),'check-route',batch['id'],mode],
                check=True,capture_output=True,text=True,timeout=10)
            routes.append(json.loads(result.stdout))
    save(DOC/'INPUT_CONTRACT.json',jobs)
    save(DOC/'PREFLIGHT.json',dict(precheck,storage=storage(),cold_wall_s=clocks,
         isolated_process_output=logs,locked_seeds=[b['rollouts'] for b in BATCHES],
         scientific_output_routes=routes,source_lock=source_lock(),native=0,physics=0,formal_updates=0))


def isolated(deadline):
    began = time.monotonic()
    checks = 0
    while time.time() < deadline:
        try:
            state = parent.Resources.require_available()
        except RuntimeError:
            began = time.monotonic()
            checks = 0
        else:
            checks += 1
            duration = time.monotonic() - began
            if duration >= 30:
                return dict(state,seconds=duration,observations=checks,epoch=time.time())
        time.sleep(.4)
    raise TimeoutError('No continuous physically isolated window')


def seal_unit(batch, mode, end, recovery=False):
    configure(batch)
    parent.Resources.require_available()
    registered = units(batch)
    recovery_unit = unit(batch,'sync-recovery')
    parent.exited([*registered.values(),recovery_unit])
    name = recovery_unit if recovery else registered[mode]
    tool_mode = 'sync' if mode=='sync' else mode
    binary = '/usr/bin/python3' if mode=='sync' else str(P.ROOT/'run_stage.sh')
    tag = 'sync_recovery' if recovery else mode
    cpu, allowed, ram = {'main':('14','8 14 15','5G'),'audit':('14','14 15','3G'),
                         'sync':('15','15','512M')}[mode]
    env = dict(STAGE_NIGHT_ACTION_STOP=end,MESA_SHADER_CACHE_DISABLE='true',OPENBLAS_NUM_THREADS=1,
               MKL_NUM_THREADS=1,OMP_NUM_THREADS=1)
    if mode=='sync':
        if not recovery:
            save(parent.DOC/'evidence_sync/AUTHORIZATION.json',dict(transport_stop=end,unit=name))
        env.update(NO_PROXY='*',no_proxy='*')
    assert time.time()+2<end
    state = parent.start(name,end-time.time(),cpu,allowed,ram,
                        [binary,str(ENTRY),tool_mode,batch['id']],tag,env)
    parent.wait(name,state,end,tag)


def bulk_backup(batch, stop):
    configure(batch)
    end = min(stop-4,time.time()+LIMITS['sync'])
    try:
        seal_unit(batch,'sync',end)
    except Exception:
        folder = parent.DOC/'evidence_sync'
        failure = folder/'FAILURE.json'
        if failure.is_file():
            shutil.copyfile(failure,parent.DOC/'INITIAL_TRANSPORT_FAILURE.json')
        if end-time.time()<15 or (folder/'REMOTE_INDEX_RECEIPT.json').is_file():
            raise
        save(parent.DOC/'TRANSPORT_RECOVERY.json',dict(unit=unit(batch,'sync-recovery'),
             epoch=time.time(),same_transport_stop=end,reason=traceback.format_exc()))
        seal_unit(batch,'sync',end,recovery=True)
    save(parent.DOC/'EVIDENCE_REMOTE_RECEIPT.json',parent.validate_backup())


def supervise():
    assert SUPERVISOR in Path('/proc/self/cgroup').read_text()
    assert source_lock()==read(DOC/'SOURCE_LOCK.json')
    stop = float(os.environ['STAGE_MULTIBATCH_STOP'])
    outcomes = []
    for index,batch in enumerate(BATCHES):
        configure(batch)
        error = transport_error = None
        try:
            reserve = (len(BATCHES)-index)*sum(LIMITS.values()) + 45*(len(BATCHES)-index)
            snapshot = isolated(min(LEARN_STOP-LIMITS['main'],stop-reserve))
            save(parent.DOC/'PRE_WINDOW_ISOLATION.json',snapshot)
            storage()
            assert time.time()+LIMITS['main']<LEARN_STOP
            seal_unit(batch,'main',time.time()+LIMITS['main'])
            seal_unit(batch,'audit',time.time()+LIMITS['audit'])
        except Exception:
            error = traceback.format_exc()
        audit = parent.OUT/'audit.json'
        result = read(audit) if audit.exists() and error is None else None
        save(parent.DOC/'RESULTS.json',dict(audit_pass=result is not None,result=result,error=error))
        if parent.OUT.is_dir():
            try:
                storage()
                parent.publish(f'Record audited retention comparison for {batch["id"]}',PATHS)
                bulk_backup(batch,stop)
            except Exception:
                transport_error=traceback.format_exc()
        outcome = dict(batch=batch['id'],audit_pass=result is not None,
                       backup_complete=(parent.DOC/'EVIDENCE_REMOTE_RECEIPT.json').exists(),
                       scientific_error=error,backup_error=transport_error,
                       verdict=result['verdict'] if result else None, originals_deleted=0)
        save(parent.DOC/'CLOSURE.json',outcome)
        outcomes.append(outcome)
        parent.publish(f'Publish retention evidence receipts for {batch["id"]}',PATHS)
    save(DOC/'CLOSURE.json',dict(batches=outcomes,
         experiment_pass=all(row['verdict'] and row['verdict']['batch_pass'] for row in outcomes),
         independent_audit_all=all(row['audit_pass'] for row in outcomes),
         backup_all=all(row['backup_complete'] for row in outcomes)))
    parent.publish(f'Publish retention experiment closure for {PREFIX}',PATHS)


def register():
    assert not OUT.exists() and not (DOC/'AUTHORIZATION.json').exists()
    with (DOC/'launch.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        all_units = [name for b in BATCHES for name in (*units(b).values(),unit(b,'sync-recovery'))]
        parent.exited([SUPERVISOR,*all_units])
        assert not subprocess.check_output(['systemctl','--user','list-units','--state=active,activating',
                       '--no-legend','--plain','stage-*.service'],text=True).strip()
        pre = read(DOC/'PREFLIGHT.json')
        assert pre['source_lock']==source_lock() and pre['physics']==pre['native']==0
        assert locked_inputs()==read(DOC/'INPUT_CONTRACT.json')
        assert time.time()+1600<LEARN_STOP
        measured = storage()
        parent.DOC = DOC
        save(DOC/'SOURCE_LOCK.json',source_lock())
        save(DOC/'AUTHORIZATION.json',dict(approval='按方案开始，同意本轮准入+83 MiB',
             budget=SPEC['budget']['program'], own_bytes=2*OWN, hard_bytes=panel.HARD,
             admission_bytes=ADMISSION,admission_delta_mib=83,storage=measured, learning_stop=LEARN_STOP,
             all_stop=ALL_STOP,supervisor=SUPERVISOR,units=all_units))
        for b in BATCHES:
            configure(b)
            save(parent.DOC/'AUTHORIZATION.json',dict(units=units(b),own_bytes=OWN,budget=COST,
                 transport_recovery_unit=unit(b,'sync-recovery'), batch=b))
        head = parent.publish('Register locked two-batch four-arm retention comparison',PATHS)
        save(DOC/'SOURCE_REMOTE_RECEIPT.json',dict(commit=head,lsremote_verified=True))
        parent.DOC = DOC
        stop = min(ALL_STOP,time.time()+1800)
        parent.start(SUPERVISOR,stop-time.time(),'15','15','384M',
                     ['/usr/bin/python3',str(ENTRY),'supervise'],'supervisor',{'STAGE_MULTIBATCH_STOP':stop})


def sync(batch):
    import transport
    configure(batch)
    group = Path('/proc/self/cgroup').read_text()
    assert any(unit(batch,s) in group for s in ('sync','sync-recovery'))
    assert source_lock()==read(DOC/'SOURCE_LOCK.json')
    transport.C.DOC,transport.C.OUT = parent.DOC,parent.OUT
    transport.C.IDENTIFIER = f'{EVIDENCE_PREFIX}-{batch["id"].replace("_","-")}'
    def guard(units):
        parent.Resources.require_available()
        parent.exited(units)
    transport.C.exited = guard
    transport.main()


def dispatch():
    mode = sys.argv[1]
    if mode in ('preflight','register','supervise'):
        {'preflight':preflight,'register':register,'supervise':supervise}[mode]()
    elif mode in ('cold-produce','cold-audit'):
        archived_cold(mode,Path(sys.argv[2]))
    else:
        batch = next(b for b in BATCHES if b['id']==sys.argv[2])
        if mode=='check-route':
            wanted = sys.argv[3]
            assert wanted in ('main','audit')
            print(json.dumps(scientific(batch,wanted,verify_route=True)))
        elif mode=='sync':
            sync(batch)
        else:
            scientific(batch,mode)


if __name__=='__main__':
    dispatch()

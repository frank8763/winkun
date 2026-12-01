"""Run the prelocked T502 field panel with the saved W-prime and D-prime policies."""
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import fcntl
import os
import signal
import subprocess
import sys
import time
import traceback

ENTRY = Path(__file__).resolve()
ROOT = ENTRY.parents[3]
sys.path.insert(0, str(ROOT / 'stage/experiments/t792_paired_noise'))
real_pin = os.sched_setaffinity
import fixed_batch_gate as base

P, panel, parent = base.P, base.panel, base.Parent
NIGHT = ROOT / 'stage/docs/night_20261201_1202'
ZERO = NIGHT / 'zero_reset'
DOC = NIGHT / 'paired_panel'
OUT = P.RUNS / 't792_fullfield24_prime_pair'
PANEL = NIGHT / 'FULLFIELD24_INPUTS.json'
FROZEN = P.RUNS / 't792_fixed_batch_gate'
MODELS = {'W': FROZEN / 'after_W_prime.pt', 'D': FROZEN / 'D_prime.pt'}
UNITS = {m: f'stage-fullfield24-prime-{m}.service' for m in ('main', 'audit', 'sync')}
SUP = 'stage-fullfield24-prime-supervisor.service'
LIMITS = dict(main=3000, audit=600, sync=900)
TZ = ZoneInfo('Asia/Shanghai')
NATIVE_STOP = datetime(2026, 12, 2, 8, 15, tzinfo=TZ).timestamp()
ALL_STOP = datetime(2026, 12, 2, 9, tzinfo=TZ).timestamp()
parent.OUT = panel.OUT = OUT
parent.DOC = DOC
panel.OWN = 44 * 2**20
panel.ADMISSION = 10721479884 + 72 * 2**20
PATHS = [ENTRY.relative_to(ROOT), DOC.relative_to(ROOT)]
read, save = parent.read, parent.save
TRAIN = {'t502_field_sector0_offset1', 't502_field_sector7_offset2'}
PRIOR_NEW = {'t502_field_sector2_offset1', 't502_field_sector5_offset1'}


def contract():
    assert P.sha(PANEL.read_bytes()) == '84927273ce184ca6def7e24ed16764226dcf3caf6ccd0fe8f3654951fadf69ef'
    spec = read(PANEL)
    assert spec['field_limit_m'] == 7.5
    assert parent.Night.sha(P.RUNS/'t502_fullfield_probe/probe/cases.jsonl') == spec['t502_case_manifest_sha256']
    seen = read(ZERO/'VERIFIED.json')['seen']
    initial = read(ZERO/'INPUT_CONTRACT.json')['tasks']
    zero_manifest = read(ZERO/'BACKUP_MANIFEST.json')
    for row in zero_manifest['files']:
        P.checked(row)
    assert read(ZERO/'EVIDENCE_REMOTE_RECEIPT.json')['state'] == 'FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED'
    assert read(base.DOC/'EVIDENCE_REMOTE_RECEIPT.json')['state'] == 'FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED'
    for arm, path in MODELS.items():
        assert parent.Night.sha(path) == spec['actor_checkpoints'][arm]['file_sha256']
    assert [r['task'] for r in spec['jobs']] == [f't502_field_sector{s}_offset{o}' for s in range(8) for o in (1,2,3)]
    for j in spec['jobs']:
        assert j['new_worker_cpu'] == seen[j['task']] == 8 + 2*(j['sector']%2)
        assert initial[j['task']]['job'] == dict(j['source_job'], initial_contract=j['initial'])
        assert parent.Night.sha(Path(j['t501_record'])) == j['t501_record_sha256']
        assert j['step_cap'] == j['source_job']['case']['step_cap']
        assert [row['arm'] for row in j['reuse']] == (['W','D'] if j['task'] in PRIOR_NEW else [])
        for row in j['reuse']:
            P.checked(row)
            assert row['policy_sha256'] == spec['actor_checkpoints'][row['arm']]['policy_sha256']
    fresh = [j for j in spec['jobs'] if not j['reuse']]
    assert 2*len(fresh) == spec['future_native'] == 44
    assert 2*sum(j['step_cap'] for j in fresh) == spec['future_physics'] == 2782412
    assert 2*sum(slot(spec,j) for j in fresh) == spec['future_record_slot_bytes'] == 44826624
    return spec


def slot(spec, j):
    return spec['synthetic_record_capacity'][str(j['step_cap'])]['record_slot_bytes']


def pairs(spec):
    for j in spec['jobs']:
        arms = ('D','W') if j['sector'] % 2 else ('W','D')
        for arm in arms:
            index = 2*(j['sector']*3+j['offset']-1) + int(arm=='D')
            reuse = next((r for r in j['reuse'] if r['arm']==arm), None)
            path = ROOT/reuse['path'] if reuse else OUT/f'episode_{index:02}.npz'
            yield j, arm, index, path, reuse


def pin_all(cpu):
    for thread in Path('/proc/self/task').iterdir():
        real_pin(int(thread.name), {cpu})
    check_cpu(cpu)


def check_cpu(cpu):
    parent.Resources.require_available()
    assert all(os.sched_getaffinity(int(t.name)) == {cpu} for t in Path('/proc/self/task').iterdir())


def actors(logic, spec):
    L = logic.L
    q = {}
    for arm, path in MODELS.items():
        lock = spec['actor_checkpoints'][arm]
        state = L.torch.load(path, map_location='cpu', weights_only=(arm=='D'))
        assert L.M.digest(state) == lock['state_sha256']
        q[arm] = L.make_actor()
        L.set_adapters(q[arm], state['adapters'])
        q[arm].requires_grad_(False)
        assert q[arm].phash() == lock['policy_sha256'] == state['policy' if arm=='D' else 'policy_hash']
    assert L.M.L.fixed_hash(q['D']) == L.M.L.fixed_hash(q['W'])
    return q


def job(j):
    return dict(j['source_job'], initial_contract=j['initial'])


def read_row(logic, spec, q, j, arm, path, reused):
    row = panel.read_episode(logic, q, path, j['task'], job(j), record_slot=slot(spec,j),
                             boundary_limit=spec['field_limit_m'])
    if reused:
        assert (row['raw_sha256'], row['physics']) == (reused['sha256'], reused['physics'])
    raw = logic.load(path)
    np = logic.np
    poses = np.vstack([raw['poses'][:,:2], raw['next_poses'][-1:,:2]])
    distance = np.linalg.norm(poses - raw['goal'], axis=1)
    return dict(row, arm=arm, sector=j['sector'], offset=j['offset'], reused=bool(reused),
                record=str(path.relative_to(ROOT)), min_decision_distance_m=float(distance.min()),
                peak_abs_coordinate_m=float(raw['max_abs_xy'].max()),
                mean_speed_m_s=float(np.linalg.norm(np.diff(poses,axis=0),axis=1).sum()/(row['physics']*.002)))


def worker(cpu, end):
    spec = contract()
    logic = base.R.load_logic()
    logic.C.OUT, logic.C.DOC = OUT, ZERO
    models = actors(logic,spec)
    logic.Native.start(cpu-8,end)
    try:
        pin_all(cpu)
        save(OUT/f'affinity_{cpu}.json', dict(pid=os.getpid(),cpu=cpu,policy=spec['actor_checkpoints']))
        for j, arm, i, path, reuse in pairs(spec):
            if j['new_worker_cpu'] != cpu or reuse:
                continue
            check_cpu(cpu)
            assert time.time()<end and not path.exists()
            with logic.L.torch.no_grad():
                panel.collect(logic,models[arm],j['task'],job(j),i,end,
                              check_resources=lambda:check_cpu(cpu),record_slot=slot(spec,j))
            report = read_row(logic,spec,models[arm],j,arm,path,None)
            save(OUT/f'row_{i:02}.json',report)
            print(cpu,j['task'],arm,report['physics'],flush=True)
    finally:
        assert logic.Native.close()==os.getpid()


def main(end):
    panel.storage()
    OUT.mkdir()
    children=[]
    try:
        for cpu in (8,10):
            children.append(subprocess.Popen([sys.executable,str(ENTRY),'worker',str(cpu)]))
        while any(child.poll() is None for child in children):
            assert time.time()<end
            parent.Resources.require_available()
            assert all(child.poll() in (None,0) for child in children), 'worker failure'
            time.sleep(.5)
        assert all(child.returncode==0 for child in children)
        assert len(list(OUT.glob('episode_*.npz')))==len(list(OUT.glob('row_*.json')))==44
        panel.storage()
        save(OUT/'main.json',dict(fresh_complete=44,commands=48,optimizer=0))
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
        for child in children:
            child.wait(timeout=3)


def audit(end):
    spec=contract()
    logic=base.R.load_logic()
    pin_all(14)
    models=actors(logic,spec)
    rows=[]
    for j,arm,i,path,reuse in pairs(spec):
        check_cpu(14)
        assert time.time()<end
        row=read_row(logic,spec,models[arm],j,arm,path,reuse)
        if not reuse:
            assert row==read(OUT/f'row_{i:02}.json')
        rows.append(row)
    assert read(OUT/'main.json')['fresh_complete']==sum(not r['reused'] for r in rows)==44
    assert len(list(OUT.glob('episode_*.npz')))==44 and len(rows)==48
    physics=sum(r['physics'] for r in rows if not r['reused'])
    assert physics<=spec['future_physics']
    scores={}
    safe={}
    for arm in MODELS:
        group=[r for r in rows if r['arm']==arm]
        safe[arm]={r['task'] for r in group if r['safe']}
        scores[arm]={k:sum(r[k] for r in group) for k in ('safe','collision','boundary','timeout')}
        for o in (1,2,3):
            scores[arm][f'offset{o}_safe']=sum(r['safe'] for r in group if r['offset']==o)
        for key,tasks in [('training_starts',TRAIN),('prior_new',PRIOR_NEW),
                          ('other20',{r['task'] for r in group}-TRAIN-PRIOR_NEW)]:
            scores[arm][key]=sum(r['safe'] for r in group if r['task'] in tasks)
    gain=sorted(safe['D']-safe['W'])
    lost=sorted(safe['W']-safe['D'])
    save(OUT/'audit.json',dict(scores=scores, rescued=gain, lost=lost, physics=physics,rows=rows,
        panel_improvement=bool(gain) and not lost and scores['D']['collision']<=scores['W']['collision'],
        new_runs=44,archived_runs=4,paired_starts=24,optimizer_updates=0))


def source():
    files=[ENTRY,PANEL,ZERO/'INPUT_CONTRACT.json',P.ROOT/'run_stage.sh',Path(panel.__file__),
           Path(base.R.__file__),Path(parent.__file__),Path(parent.Resources.__file__),
           parent.Night.HERE/'transport.py',ROOT/'stage/experiments/completed_run_sync/sync.py']
    files.extend(P.HERE/n for n in ('run.py','record_audit.py','recording.py','contract.py','fixed_batch_gate.py'))
    files.extend(P.HERE.parent/'t786_ppo_retention_baseline'/n for n in ('t786_native.py','t786_learner.py','t786_contract.py'))
    return {str(p.relative_to(ROOT)):parent.Night.sha(p) for p in files}


def stable():
    start=time.monotonic()
    observations=0
    while True:
        state=parent.Resources.require_available()
        observations+=1
        if time.monotonic()-start>=30:
            return dict(**state,seconds=time.monotonic()-start,observations=observations,epoch=time.time())
        time.sleep(.4)


def register():
    DOC.mkdir(exist_ok=True)
    with (DOC/'launch.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not (DOC/'AUTHORIZATION.json').exists() and not OUT.exists()
        parent.exited([SUP,*UNITS.values()])
        space=panel.storage()
        contract()
        save(DOC/'PRE_WINDOW_ISOLATION.json',stable())
        save(DOC/'SOURCE_LOCK.json',source())
        save(DOC/'AUTHORIZATION.json',dict(units=UNITS,supervisor=SUP, limits_seconds=LIMITS,
             native_stop=NATIVE_STOP,all_stop=ALL_STOP,worker_cpus=[8,10],audit_cpu=14,sync_cpu=15,
             admission_extra_mib=72,admission_bytes=panel.ADMISSION,hard_bytes=panel.HARD,
             own_bytes=panel.OWN,storage=space,fresh=44,physics=2782412,commands=48,
             prior_zero_reset_commands=28,cumulative_commands=76,training_updates=0,
             prior_zero_reset_reserved_within_science_s=600,science_total_limit_s=3600,
             user_approval='仅本轮 +72 MiB，08:15 停原生，09:00 前收尾，按锁定的 44 次闭环执行。'))
        head=parent.publish('Register frozen W-prime and D-prime 24-start field panel',PATHS)
        save(DOC/'SOURCE_REMOTE_RECEIPT.json',dict(commit=head,lsremote_verified=True))
        root_stop=min(ALL_STOP,time.time()+sum(LIMITS.values())+360)
        assert time.time()+LIMITS['main']+45<NATIVE_STOP and time.time()+sum(LIMITS.values())+180<root_stop
        parent.start(SUP,root_stop-time.time(),'15','15','384M',
                     ['/usr/bin/python3',str(ENTRY),'supervise'],'supervisor',
                     {'FIELD_ROOT_STOP':root_stop})


def action(mode):
    parent.exited(UNITS.values())
    parent.Resources.require_available()
    stop=min(float(os.environ['FIELD_ROOT_STOP']),ALL_STOP,NATIVE_STOP if mode=='main' else ALL_STOP)
    end=time.time()+LIMITS[mode]
    assert end+2<stop
    cpu,allowed,mem={'main':('14','8 10 14 15','6G'),'audit':('14','14 15','3G'),
                     'sync':('15','15','512M')}[mode]
    if mode=='sync':
        save(DOC/'evidence_sync/AUTHORIZATION.json',dict(unit=UNITS[mode],transport_stop=end))
    cmd=[str(ROOT/'run_stage.sh') if mode=='audit' or mode=='main' else '/usr/bin/python3',str(ENTRY),mode]
    env={'STAGE_NIGHT_ACTION_STOP':end,'MESA_SHADER_CACHE_DISABLE':'true',
         'OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
    launch=parent.start(UNITS[mode],end-time.time(),cpu,allowed,mem,cmd,mode,env)
    parent.wait(UNITS[mode],launch,end,mode)


def sync():
    import transport
    transport.C.DOC,transport.C.OUT=DOC,OUT
    transport.C.IDENTIFIER='t792-fullfield24-prime-dec01'
    def guard(units):
        parent.Resources.require_available()
        parent.exited(units)
    transport.C.exited=guard
    transport.main()


def supervise():
    assert SUP in Path('/proc/self/cgroup').read_text()
    error=backup_error=None
    try:
        assert source()==read(DOC/'SOURCE_LOCK.json')
        action('main')
        action('audit')
    except Exception:
        error=traceback.format_exc()
    parent.exited(UNITS.values())
    result=read(OUT/'audit.json') if (OUT/'audit.json').exists() and not error else None
    save(DOC/'RESULTS.json',dict(audit_pass=result is not None,result=result,error=error))
    if OUT.is_dir():
        try:
            parent.publish('Record full-field paired outcomes before evidence backup',PATHS)
            panel.storage()
            action('sync')
            save(DOC/'EVIDENCE_REMOTE_RECEIPT.json',parent.validate_backup())
        except Exception:
            backup_error=traceback.format_exc()
    parent.exited(UNITS.values())
    save(DOC/'CLOSURE.json',dict(audit_pass=result is not None,error=error,
         backup_complete=(DOC/'EVIDENCE_REMOTE_RECEIPT.json').exists(),backup_error=backup_error,
         originals_deleted=0,units={u:parent.show(u) for u in UNITS.values()}))
    parent.publish('Publish full-field paired audit and remote restore receipts',PATHS)


if __name__=='__main__':
    mode=sys.argv[1]
    if mode in ('main','worker','audit','sync'):
        assert UNITS['main' if mode=='worker' else mode] in Path('/proc/self/cgroup').read_text()
        assert source()==read(DOC/'SOURCE_LOCK.json')
        parent.Resources.require_available()
        end=float(os.environ['STAGE_NIGHT_ACTION_STOP'])
        if mode=='worker':
            signal.signal(signal.SIGTERM,base.runner.fail_on_signal)
            worker(int(sys.argv[2]),end)
        elif mode=='sync':
            sync()
        else:
            with (P.RUNS/'.stage_writer.lock').open('a+b') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                (main if mode=='main' else audit)(end)
    else:
        {'register':register,'supervise':supervise}[mode]()

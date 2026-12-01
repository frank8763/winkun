"""One frozen D-prime sector2 far suffix, changing drive only."""
from pathlib import Path
import fcntl
import os
import signal
import subprocess
import sys
import time
import traceback

import panel as field
from far_fork import BRANCH_SLOT, capacity, restore

P, parent = field.P, field.parent
ENTRY = Path(__file__).resolve()
PLAN = field.NIGHT/'LOW_SPEED_DRIVE_FORK_PROPOSAL.md'
DOC = field.NIGHT/'sector2_drive_fork'
OUT = P.RUNS/'t502_sector2_drive_fork'
TASK = 't502_field_sector2_offset3'
FIRST, CAP = 419, 83766
ORIGINAL = field.OUT/'episode_17.npz'
RECORD = OUT/'drive_plus_one.npz'
RAW_SHA = '5c013dd0695c5dded4b66dcee413776a74d1b17df4d9795a958ba26911ca7f49'
PREFIX_SHA = 'ac642678c5039a7e3ab3316744aebe58299e601a4021e9bd67c53c65c559a1b4'
POLICY = 'aaacdfbe8f401f588ba4f6677772e6eec368269b17c8e5f2c5ad60dc3e46b12a'
WEIGHTS = 'bcd6252ae0d140b024a198dadc190629f93c5d00abda065b58480450c9e919ce'
parent.OUT = field.panel.OUT = OUT
parent.DOC = DOC
field.panel.OWN = 1792*1024
field.panel.ADMISSION = 10721479884 + 52*2**20
LIMITS = dict(main=110, audit=20, sync=60)
UNITS = {m:f'stage-t502-sector2-drive-{m}.service' for m in LIMITS}
SUP = 'stage-t502-sector2-drive-supervisor.service'
PATHS = [p.relative_to(field.ROOT) for p in (ENTRY,PLAN,DOC)]
read, save, sha = field.read, field.save, parent.Night.sha


def sources():
    paths = [ENTRY, PLAN, ENTRY.with_name('far_fork.py'), parent.Night.HERE/'stage1130_driver.py',
             parent.Night.HERE/'stage1130_support.py',field.DOC/'RESULTS.json']
    return {**field.source(),**{str(p.relative_to(field.ROOT)):sha(p) for p in paths}}


def inputs():
    assert sha(PLAN)=='3bcdad6010c72dd88ca4d5d1c17e1ea8049c56af5043c4f9b248d5db9fe691d4'
    assert sha(field.PANEL)=='84927273ce184ca6def7e24ed16764226dcf3caf6ccd0fe8f3654951fadf69ef'
    spec = read(field.PANEL)
    job = next(j for j in spec['jobs'] if j['task']==TASK)
    assert job['step_cap']==CAP and job['initial']==read(field.ZERO/'INPUT_CONTRACT.json')['tasks'][TASK]['job']['initial_contract']
    assert sha(Path(job['t501_record']))==job['t501_record_sha256']
    assert spec['field_limit_m']==7.5 and spec['actor_checkpoints']['D']['policy_sha256']==POLICY
    assert sha(field.MODELS['D'])==spec['actor_checkpoints']['D']['file_sha256']==WEIGHTS
    row = next(r for r in read(field.DOC/'RESULTS.json')['result']['rows'] if r['task']==TASK and r['arm']=='D')
    assert sha(ORIGINAL)==RAW_SHA==row['raw_sha256'] and field.ROOT/row['record']==ORIGINAL
    assert row['timeout'] and row['physics']==CAP and read(field.DOC/'EVIDENCE_REMOTE_RECEIPT.json')['state']=='FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED'
    return job


def actor(logic):
    L = logic.L
    checkpoint = L.torch.load(field.MODELS['D'],map_location='cpu',weights_only=True)
    assert L.M.digest(checkpoint)==read(field.PANEL)['actor_checkpoints']['D']['state_sha256']
    q = L.make_actor()
    L.set_adapters(q,checkpoint['adapters'])
    q.requires_grad_(False)
    q.sample, q.rng = False,None
    assert q.phash()==checkpoint['policy']==POLICY
    return q


def prefix_gate(logic, a, original):
    for key in ('states','next_states','actions','poses','next_poses','native_counts','end_flags',
                'hidden_before','locations','raw_actions','hold_sha256','max_abs_xy'):
        assert logic.same(a[key][:FIRST],original[key][:FIRST]),key
    for key in ('history_poses','history_goals','history_times'):
        assert logic.same(a[key][:FIRST+1],original[key][:FIRST+1]),key
    assert logic.same(a['initial'],original['initial']) and logic.same(a['goal'],original['goal'])
    assert logic.same(a['scene'],original['scene']) and int(a['native_counts'][:FIRST].sum())==41900
    assert P.sha(a['hold_sha256'][:FIRST].tobytes())==PREFIX_SHA


def collect(logic,q,j,original,end):
    np,torch = logic.np,logic.L.torch
    w = logic.Native.worker
    w['module'].ACTIVE = dict(w['original'],circle_shift_x_m=j['source_job']['circle_shift_x_m'])
    native = w['native']
    original_step = native.step_checked
    q.reset_noise()
    session = integration = applied = expected = None
    counts,submitted,maxima = [],[],[]
    sent = charged = 0
    max_xy = next_check = 0.

    def guard(physical=False):
        nonlocal next_check
        assert time.time()<end-1.5,'Main deadline reserve for partial capture'
        if time.monotonic()>=next_check:
            field.check_cpu(8)
            next_check = time.monotonic()+.4

    def charge():
        nonlocal charged,max_xy
        charged += 1
        assert charged<=CAP
        max_xy = max(max_xy,float(abs(session.env.data.qpos[:2]).max()))

    def observed(env,command):
        nonlocal sent,applied
        if sent==0:
            applied = command.copy()
            assert logic.same(applied,expected)
        else:
            assert command.tobytes()==applied.tobytes()
        sent += 1
        return original_step(env,command)

    def capture(error=None):
        return logic.recording.capture(session,task=TASK,seed=[-1,-1],policy=POLICY,
                                       max_abs_xy=maxima,error=error)

    def persist(path,error=None):
        data = capture(error)
        data.update(applied=np.asarray(submitted,'f4').reshape(-1,2),applied_count=np.asarray(counts,'u1'),
                    fork_integration=np.asarray(integration if integration is not None else [],'f8'))
        logic.recording.persist(path,field.panel.store_record(logic,data),BRANCH_SLOT)
        return data

    try:
        native.step_checked = observed
        session = w['owner'].Session(field.job(j),native,w['create'],w['wrapper'],guard,charge,q)
        assert logic.same(session.initial,original['initial'])
        while not session.done():
            i = len(session.rows)
            forced = None
            if i <= FIRST:
                assert logic.same(session.packet(),original['states'][i]) and logic.same(session.hidden[0,0].numpy(),original['hidden_before'][i])
            if i==FIRST:
                prefix_gate(logic,capture(),original)
                assert session.steps==charged==41900
                integration = w['owner'].E.N.K.R.integration(session.env).copy()
                assert logic.same(integration[1:3],original['poses'][FIRST,:2])
                save(OUT/'PREFIX_PASS.json',dict(physics=charged,decisions=i,holds_sha256=PREFIX_SHA,
                     observation=P.sha(session.packet().tobytes()),carry=P.sha(session.hidden[0,0].numpy().tobytes()),
                     integration=P.sha(integration.tobytes()),epoch=time.time()))
            if i<FIRST:
                expected = original['actions'][i]
            else:
                assert integration is not None
                with torch.no_grad():
                    x = q.normalized(torch.from_numpy(session.packet()[None]))
                    enc,_ = q.core(q.encoder(x)[None],session.hidden)
                    proposed = q.location(enc[0],x)[0].clamp(-1,1).float().numpy()
                forced = proposed.copy()
                forced[0] = 1.
                if i==FIRST:
                    assert logic.same(proposed,original['actions'][FIRST]) and proposed[0]!=forced[0]
                expected = forced
            sent,applied = 0,None
            max_xy = float(abs(session.env.data.qpos[:2]).max())
            row,digest = session.step(forced=forced,owner=int(forced is not None))
            submitted.append(applied)
            counts.append(sent)
            maxima.append(max_xy)
            assert sent==row[2] and logic.same(applied,row[1])
            if i<FIRST:
                assert logic.same(digest,original['hold_sha256'][i])
            else:
                assert logic.same(proposed,q.tape[-1]['raw_actions'].clip(-1,1).astype('f4'))
        data = persist(RECORD)
        logic.recording.check_capture(data)
        assert int(data['steps_charged'])==charged
    except BaseException as exc:
        save(OUT/'native_failure.json',dict(physics=charged,error=traceback.format_exc(),terminal_evaluated=False))
        if session is not None and not RECORD.exists():
            persist(OUT/'partial.npz',exc)
        raise
    finally:
        native.step_checked = original_step
        if session is not None:
            session.close()


def comparison(np,a,n):
    section = slice(FIRST,FIRST+n)
    starts,ends = a['poses'][section,:2],a['next_poses'][section,:2]
    start = a['poses'][FIRST,:2]
    stop = ends[-1] if n else start
    return dict(travel_m=float(np.linalg.norm(ends-starts,axis=1).sum()),
                approach_m=float(np.linalg.norm(start-a['goal'])-np.linalg.norm(stop-a['goal'])))


def inspect(logic,q,original):
    np = logic.np
    a = restore(logic,RECORD)
    prefix_gate(logic,a,original)
    logic.recording.check_capture(a)
    assert logic.record_audit.REQUIRED<=a.keys() and a['record_origin'].item()=='LIVE_NATIVE'
    assert a['task'].item()==TASK and a['policy'].item()==POLICY and a['seed'].tolist()==[-1,-1]
    n = len(a['states'])
    assert FIRST<n<=838 and a['states'].shape==a['next_states'].shape==(n,120)
    assert logic.same(a['states'][1:],a['next_states'][:-1]) and logic.same(a['poses'][1:],a['next_poses'][:-1])
    assert logic.same(a['states'][1:,117:119],a['actions'][:-1])
    assert logic.same(a['states'][FIRST],original['states'][FIRST]) and logic.same(a['hidden_before'][FIRST],original['hidden_before'][FIRST])
    assert logic.same(a['poses'][FIRST],original['poses'][FIRST])
    assert logic.same(a['ownership'],(np.arange(n)>=FIRST).astype('u1')) and not a['stochastic'].any() and not a['innovations'].any()
    proposal = a['raw_actions'].clip(-1,1).astype('f4')
    assert logic.same(a['raw_actions'],a['locations'])
    expected = proposal.copy()
    expected[FIRST:,0] = 1.
    assert proposal[FIRST,0]!=1 and logic.same(proposal[FIRST],original['actions'][FIRST])
    assert logic.same(expected,a['actions']) and logic.same(expected,a['applied'])
    assert logic.same(a['applied_count'],a['native_counts']) and (a['native_counts'][:-1]==100).all()
    assert 0<int(a['native_counts'][-1])<=100
    # Rebuild the original actor on actual executed histories; above checks bind its proposals to the simulator.
    logic.record_audit.causal(dict(a,actions=proposal),q,logic.L.torch,autonomous=True)
    g = read(OUT/'PREFIX_PASS.json')
    assert g['holds_sha256']==PREFIX_SHA and g['physics']==41900 and g['decisions']==FIRST
    assert g['integration']==P.sha(a['fork_integration'].tobytes()) and a['fork_integration'].shape==(203,)
    assert g['observation']==P.sha(a['states'][FIRST].tobytes()) and g['carry']==P.sha(a['hidden_before'][FIRST].tobytes())
    assert logic.same(a['fork_integration'][1:3],a['poses'][FIRST,:2]) and abs(a['fork_integration'][0]-a['initial'][0]-83.8)<1e-9
    physics = int(a['native_counts'].sum())
    term = logic.record_audit.read_json(a['terminal_json'])
    assert physics==int(a['steps_charged'])==term['physics_steps']<=int(a['step_cap'])==CAP
    assert not a['end_flags'][:-1].any() and a['end_flags'][-1].sum()==1 and not term['administrative_censor']
    coll,goal,timeout = map(bool,a['end_flags'][-1])
    assert [coll,goal,timeout]==[term['collision'],term['success'],term['timeout']] and (not timeout or physics==CAP)
    assert logic.same(a['final'][1:3],a['next_poses'][-1,:2]) and abs(a['final'][0]-a['initial'][0]-physics*.002)<1e-9
    dist = np.linalg.norm(a['next_poses'][:,:2]-a['goal'],axis=1)
    assert abs(dist[-1]-term['remaining_m'])<1e-12 and (not goal or dist[-1]<=.2+1e-12)
    peak = float(a['max_abs_xy'].max())
    assert np.all(a['max_abs_xy']>=np.maximum(abs(a['poses'][:,:2]).max(1),abs(a['next_poses'][:,:2]).max(1)))
    for key,v in a.items():
        if np.issubdtype(v.dtype,np.number):
            assert np.isfinite(v).all(),key
    complete_holds = min(50,(physics-41900)//100)
    def metrics(record):
        return comparison(np,record,complete_holds)
    return dict(task=TASK,policy=POLICY,physics=physics,commands=4,optimizer=0,prefix_physics=41900,
        suffix_physics=physics-41900,decisions=n,changed_drive=int((expected[:,0]!=proposal[:,0]).sum()),
        autonomous_steering_suffix_holds=n-FIRST,steer_mismatches=0,first_proposed=proposal[FIRST].tolist(),
        first_executed=expected[FIRST].tolist(),goal=goal,timeout=timeout,collision=coll,boundary=peak>7.5,
        safe=goal and not (coll or timeout or peak>7.5),remaining_m=float(dist[-1]),min_endpoint_m=float(dist.min()),
        peak_abs_xy=peak,original_remaining_m=float(np.linalg.norm(original['last_pose'][:2]-original['goal'])),
        original_physics=CAP,original_timeout=True,window_s=complete_holds*.2,ten_seconds_complete=complete_holds==50,
        original_window=metrics(original),branch_window=metrics(a),branch_sha256=sha(RECORD),original_sha256=RAW_SHA)


def scientific(mode):
    end = float(os.environ['STAGE_NIGHT_ACTION_STOP'])
    with (P.RUNS/'.stage_writer.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if mode=='main':
            assert not OUT.exists()
            field.panel.storage()
            OUT.mkdir()
        logic = field.base.R.load_logic()
        field.pin_all(14)
        job = inputs()
        q = actor(logic)
        original = restore(logic,ORIGINAL)
        baseline = field.panel.read_episode(logic,q,ORIGINAL,TASK,field.job(job),
                                            record_slot=1310720,boundary_limit=7.5)
        assert baseline['timeout'] and baseline['physics']==CAP and not baseline['boundary']
        assert P.sha(original['hold_sha256'][:FIRST].tobytes())==PREFIX_SHA
        assert P.sha(original['states'][FIRST].tobytes())=='27efe53f07af47cfb51bf0fe0ec43ab11fb2024848bbac16119b99f2996b4eb6'
        assert P.sha(original['hidden_before'][FIRST].tobytes())=='71f70314c8b5e231b5d03caa8263cd92a0707f526e3517b37a3cd335a4f1b93d'
        assert capacity(logic,original)==1269540<BRANCH_SLOT
        if mode=='main':
            logic.C.OUT,logic.C.DOC = OUT,field.ZERO
            logic.Native.start(0,end)
            try:
                field.pin_all(8)
                save(OUT/'worker.json',dict(pid=os.getpid(),cpu=8,cgroup=Path('/proc/self/cgroup').read_text(),
                     startticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))
                with logic.L.torch.no_grad():
                    assert field.panel.collect(logic,q,TASK,field.job(job),0,end,cancel=True,
                               check_resources=lambda:field.check_cpu(8))=='ZERO_STEP_PASS'
                    save(OUT/'reset.json',dict(task=TASK,physics=0,initial=job['initial'],policy=POLICY))
                    collect(logic,q,job,original,end)
            finally:
                assert logic.Native.close()==os.getpid()
        else:
            assert read(OUT/'reset.json')==dict(task=TASK,physics=0,initial=job['initial'],policy=POLICY)
        result = inspect(logic,q,original)
        if mode=='audit':
            assert read(OUT/'main.json')==result
        assert time.time()<end
        save(OUT/(mode+'.json'),result)


def action(mode):
    parent.exited(UNITS.values())
    parent.Resources.require_available()
    end = time.time()+LIMITS[mode]
    assert end<(field.NATIVE_STOP if mode=='main' else field.ALL_STOP)
    cpu,allowed,mem = {'main':('14','8 14 15','3G'),'audit':('14','14 15','3G'),'sync':('15','15','512M')}[mode]
    if mode=='sync':
        save(DOC/'evidence_sync/AUTHORIZATION.json',dict(unit=UNITS[mode],transport_stop=end))
    env = dict(STAGE_NIGHT_ACTION_STOP=end,MESA_SHADER_CACHE_DISABLE='true',OPENBLAS_NUM_THREADS=1,
               MKL_NUM_THREADS=1,OMP_NUM_THREADS=1)
    binary = '/usr/bin/python3' if mode=='sync' else str(field.ROOT/'run_stage.sh')
    launch = parent.start(UNITS[mode],end-time.time(),cpu,allowed,mem,[binary,str(ENTRY),mode],mode,env)
    parent.wait(UNITS[mode],launch,end,mode)


def register():
    DOC.mkdir(exist_ok=True)
    with (DOC/'launch.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not (DOC/'AUTHORIZATION.json').exists() and not OUT.exists()
        parent.exited([SUP,*UNITS.values()])
        assert not subprocess.check_output(['systemctl','--user','list-units','--state=active,activating',
                      '--no-legend','--plain','stage-*.service'],text=True).strip()
        j = inputs()
        space = field.panel.storage()
        save(DOC/'AUTHORIZATION.json',dict(task=TASK,units=UNITS,supervisor=SUP,limits_seconds=LIMITS,
             initial=j['initial'],source_episode_sha256=RAW_SHA,policy=POLICY,checkpoint=WEIGHTS,
             native_stop=field.NATIVE_STOP,all_stop=field.ALL_STOP,raw_runs=1,physics=CAP,commands=4,
             drive=1.,steer='own deterministic D-prime on actual branch history',first_decision=FIRST,
             own_bytes=field.panel.OWN,hard_bytes=field.panel.HARD,admission_bytes=field.panel.ADMISSION,
             admission_extra_mib=52,storage=space,optimizer=0,cpu_only=True,exclude_heldout=True,
             approval='按方案开始，同意仅本轮准入+52 MiB。只跑sector2_offset3。'))
        save(DOC/'SOURCE_LOCK.json',sources())
        head = parent.publish('Register one fixed-drive T502 sector2 counterfactual',PATHS)
        save(DOC/'SOURCE_REMOTE_RECEIPT.json',dict(commit=head,lsremote_verified=True))
        assert time.time()+sum(LIMITS.values())+240<field.NATIVE_STOP
        parent.start(SUP,field.ALL_STOP-time.time(),'15','15','384M',
                     ['/usr/bin/python3',str(ENTRY),'supervise'],'supervisor')


def supervise():
    assert SUP in Path('/proc/self/cgroup').read_text()
    error = sync_error = None
    try:
        while time.time()+sum(LIMITS.values())+240<field.NATIVE_STOP:
            try:
                isolation = field.stable()
                break
            except RuntimeError:
                time.sleep(3)
        else:
            raise TimeoutError('No isolated window before cutoff')
        save(DOC/'PRE_WINDOW_ISOLATION.json',isolation)
        action('main')
        action('audit')
        assert (OUT/'audit.json').is_file()
    except Exception:
        error = traceback.format_exc()
    parent.exited(UNITS.values())
    result = read(OUT/'audit.json') if error is None else None
    save(DOC/'RESULTS.json',dict(audit_pass=result is not None,result=result,error=error))
    if OUT.is_dir():
        try:
            parent.publish('Record the sector2 drive fork result before backup',PATHS)
            field.panel.storage()
            action('sync')
            save(DOC/'EVIDENCE_REMOTE_RECEIPT.json',parent.validate_backup())
        except Exception:
            sync_error = traceback.format_exc()
    parent.exited(UNITS.values())
    save(DOC/'CLOSURE.json',dict(audit_pass=result is not None,error=error,backup_error=sync_error,
         backup_complete=(DOC/'EVIDENCE_REMOTE_RECEIPT.json').exists(),originals_deleted=0))
    parent.publish('Publish sector2 drive fork evidence and restore receipts',PATHS)


if __name__=='__main__':
    mode = sys.argv[1]
    if mode=='register':
        register()
    else:
        assert sources()==read(DOC/'SOURCE_LOCK.json')
        if mode=='supervise':
            supervise()
        else:
            assert UNITS[mode] in Path('/proc/self/cgroup').read_text()
            parent.Resources.require_available()
            if mode=='sync':
                import transport
                transport.C.DOC,transport.C.OUT,transport.C.IDENTIFIER = DOC,OUT,'t502-sector2-drive-dec01'
                def guard(units):
                    parent.Resources.require_available()
                    parent.exited(units)
                transport.C.exited=guard
                transport.main()
            else:
                signal.signal(signal.SIGTERM,field.base.runner.fail_on_signal)
                try:
                    scientific(mode)
                except BaseException:
                    if OUT.exists():
                        save(OUT/(mode+'_failure.json'),dict(traceback=traceback.format_exc()))
                    raise

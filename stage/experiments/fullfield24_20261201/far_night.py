"""Single-use overnight queue for the preregistered T502 steering mechanism."""
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

import panel as field
import far_fork as fork
import far_student as student

ENTRY = Path(__file__).resolve()
P, parent = field.P, field.parent
DOC, OUT = fork.DOC, fork.OUT
parent.OUT = field.panel.OUT = OUT
parent.DOC = DOC
field.panel.OWN = 19712*1024
field.panel.ADMISSION = 10721479884+69*2**20
UNITS = {k:f'stage-t502-far-steering-{k}.service' for k in ('main','audit','sync')}
SUP = 'stage-t502-far-steering-supervisor.service'
LIMITS = dict(main=1200,audit=120,sync=180)
LEARN_STOP = field.NATIVE_STOP-45*60
FILES = [ENTRY,Path(fork.__file__),Path(student.__file__),fork.PRIOR/'FAR_REVIEW_AND_PROPOSAL.md']
PATHS = [p.relative_to(field.ROOT) for p in [*FILES,DOC]]
save,read = field.save,field.read


def source():
    result = field.source()
    for p in FILES+[Path(field.__file__),fork.PRIOR/'RESULTS.json',
                    field.P.HERE.parent/'night_20261130_1201/stage1130_driver.py',
                    field.P.HERE.parent/'night_20261130_1201/stage1130_support.py']:
        result[str(p.relative_to(field.ROOT))] = parent.Night.sha(p)
    return result


def preflight(logic, spec, jobs, rows):
    q = field.actors(logic,spec)['D']
    j = jobs[fork.TASK]
    path = field.ROOT/rows[fork.TASK]['record']
    row = field.panel.read_episode(logic,q,path,fork.TASK,field.job(j),record_slot=field.slot(spec,j),boundary_limit=7.5)
    assert row['collision'] and row['raw_sha256']==rows[fork.TASK]['raw_sha256']
    a = fork.restore(logic,path)
    assert int(a['counts'][:fork.FIRST].sum())==6700 and not a['flags'][:fork.FIRST].any()
    first = a['actions'][fork.FIRST]
    cmds = [fork.steer(logic.np,first,s) for s in (1,-1)]
    assert all(c[0]==first[0] and c[1]!=first[1] for c in cmds)
    assert logic.same(cmds[0][:1],cmds[1][:1])
    return dict(actor=q.phash(),trajectory=row['raw_sha256'],base_command=first.tolist(),
                first_commands=[c.tolist() for c in cmds],fork_capacity=fork.capacity(logic,a),
                branch_slot=fork.BRANCH_SLOT,retention_decisions=sum(rows[k]['decisions'] for k in fork.SAFE),
                independent_starts=len(jobs),physics=0,optimizer=0)


def winner(branches):
    return next((r['sign'] for r in branches if r['safe']),None)


def load_student(logic,q):
    saved = logic.L.torch.load(OUT/'student.pt',weights_only=True,map_location='cpu')
    logic.L.set_adapters(q,saved['adapters'])
    assert q.phash()==saved['policy']==read(OUT/'fit.json')['policy']
    assert logic.L.M.digest(saved['adam'])==read(OUT/'fit.json')['optimizer_digest']
    return q


def run_fit(logic,spec,rows,sign,end,audit):
    q = field.actors(logic,spec)['D']
    report,checkpoint = student.fit(logic,q,rows,sign,min(end,LEARN_STOP) if not audit else end)
    if audit:
        assert report==read(OUT/'fit.json')
        saved = logic.L.torch.load(OUT/'student.pt',weights_only=True,map_location='cpu')
        assert logic.L.M.digest(checkpoint)==logic.L.M.digest(saved)
    else:
        with (OUT/'student.pt').open('xb') as f:
            logic.L.torch.save(checkpoint,f)
        save(OUT/'fit.json',report)
        load_student(logic,field.actors(logic,spec)['D'])
    return report


def reset(logic,q,j,end):
    with logic.L.torch.no_grad():
        assert field.panel.collect(logic,q,j['task'],field.job(j),0,end,cancel=True,
                    check_resources=lambda:field.check_cpu(8))=='ZERO_STEP_PASS'


def native(logic,spec,jobs,rows,end):
    q = field.actors(logic,spec)['D']
    original = fork.restore(logic,field.ROOT/rows[fork.TASK]['record'])
    logic.C.OUT,logic.C.DOC = OUT,field.ZERO
    start = end-LIMITS['main']
    branch_end = min(end,start+180)
    checked_starts, branches, panel = [],[],[]
    commands = 0
    def receipt(stage):
        save(OUT/'progress.json',dict(stage=stage,pid=os.getpid(),commands=commands,
                                     reset_starts=checked_starts,branches=branches,panel=panel,epoch=time.time()))
    commands += 1
    logic.Native.start(0,end)
    try:
        field.pin_all(8)
        save(OUT/'native_identity.json',dict(pid=os.getpid(),cpu=8,cgroup=Path('/proc/self/cgroup').read_text(),
             startticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))
        def with_reset(task,stop):
            nonlocal commands
            if task not in checked_starts:
                commands += 1
                reset(logic,q,jobs[task],stop)
                checked_starts.append(task)
        with_reset(fork.TASK,branch_end)
        first = None
        for sign in (1,-1):
            commands += 1
            receipt('RUNNING_POSITIVE' if sign==1 else 'RUNNING_NEGATIVE')
            a = fork.collect(logic,q,jobs[fork.TASK],original,sign,branch_end,first)
            branches.append(fork.verify(logic,q,a,original,sign))
            first = a['fork_integration']
        assert branches[0]['fork_hash']==branches[1]['fork_hash']
        sign = winner(branches)
        receipt('BRANCHES_COMPLETE')
        if sign is not None:
            middle_end = min(start+600,end,LEARN_STOP)
            assert time.time()<middle_end
            subprocess.run([sys.executable,str(ENTRY),'fit',str(sign)],check=True,
                           timeout=middle_end-time.time(),env=dict(os.environ,STAGE_FIT_STOP=str(middle_end)))
            if read(OUT/'fit.json')['pass_gate']:
                q = load_student(logic,q)
                for i,task in enumerate(fork.ORDER):
                    stop = min(end,start+600) if i<8 else end
                    with_reset(task,stop)
                    commands += 1
                    receipt('AUTONOMOUS_'+task)
                    j = jobs[task]
                    with logic.L.torch.no_grad():
                        field.panel.collect(logic,q,task,field.job(j),i,stop,check_resources=lambda:field.check_cpu(8),
                                            record_slot=field.slot(spec,j))
                    row = field.panel.read_episode(logic,q,OUT/f'episode_{i:02}.npz',task,field.job(j),
                                                    record_slot=field.slot(spec,j),boundary_limit=7.5)
                    panel.append(row)
                    if i<8 and not row['safe']:
                        break
    finally:
        assert logic.Native.close()==os.getpid()
        commands += 1
        receipt('WORKER_CLOSED')
    assert commands==2+len(checked_starts)+len(branches)+len(panel)<=34
    save(OUT/'main.json',dict(branches=branches,panel=panel,commands=commands,reset_starts=checked_starts))


def audit(logic,spec,jobs,rows,end):
    main = read(OUT/'main.json')
    assert read(OUT/'timeout_profile.json')==student.timeout_profile()
    assert preflight(logic,spec,jobs,rows)==read(DOC/'PREFLIGHT.json')
    q = field.actors(logic,spec)['D']
    orig = fork.restore(logic,field.ROOT/rows[fork.TASK]['record'])
    branches = [fork.verify(logic,q,fork.restore(logic,fork.branch_path(s)),orig,s) for s in (1,-1)]
    assert branches==main['branches'] and branches[0]['fork_hash']==branches[1]['fork_hash']
    sign = winner(branches)
    assert (sign is not None)==(OUT/'fit.json').exists()==(OUT/'student.pt').exists()
    panel = []
    if sign is not None and run_fit(logic,spec,rows,sign,end,True)['pass_gate']:
        q = load_student(logic,q)
        for i,task in enumerate(fork.ORDER):
            field.check_cpu(14)
            path = OUT/f'episode_{i:02}.npz'
            panel.append(field.panel.read_episode(logic,q,path,task,field.job(jobs[task]),
                         record_slot=field.slot(spec,jobs[task]),boundary_limit=7.5))
            if i<8 and not panel[-1]['safe']:
                break
    assert panel==main['panel'] and len(list(OUT.glob('episode_*.npz')))==len(panel)
    starts = list(dict.fromkeys([fork.TASK,*[r['task'] for r in panel]]))
    assert starts==main['reset_starts']
    commands = 4+len(starts)+len(panel)
    assert commands==main['commands']<=34
    phys = sum(r['physics'] for r in branches+panel)
    assert phys<=1139369 and len(panel)+2<=17 and time.time()<end
    old = [r for r in panel if r['task'] in fork.SAFE]
    far = [r for r in panel if r['task'] not in fork.SAFE]
    old_pass = len(old)==7 and all(r['safe'] for r in old)
    transfer = (old_pass and len(far)==8 and sum(r['safe'] for r in far)>=2 and
                sum(r['collision'] for r in far)<=6 and not any(r['boundary'] for r in far))
    save(OUT/'audit.json',dict(branches=branches,selected_sign=sign,panel=panel,old_tested=len(old),
        old_safe=sum(r['safe'] for r in old),far_tested=len(far),far_safe=sum(r['safe'] for r in far),
        acquired_and_retained=bool(old_pass and far[0]['safe']) if len(panel)>=8 else None,
        transfer_pass=bool(transfer) if len(far)==8 else None,missing=[t for t in fork.ORDER if t not in {r['task'] for r in panel}],
        native=len(panel)+2,physics=phys,commands=commands,actor_steps_each_role=0 if sign is None else 32,value_steps=0,
        timeout_profile=read(OUT/'timeout_profile.json')))


def scientific(mode):
    end = float(os.environ['STAGE_NIGHT_ACTION_STOP'])
    if mode=='analysis':
        field.pin_all(10)
        save(OUT/'timeout_profile.json',student.timeout_profile())
        return
    logic = field.base.R.load_logic()
    field.pin_all(14)
    spec,jobs,rows = fork.inputs()
    if mode=='fit':
        run_fit(logic,spec,rows,int(sys.argv[2]),float(os.environ['STAGE_FIT_STOP']),False)
        return
    if mode=='check':
        report = preflight(logic,spec,jobs,rows)
        save(DOC/'PREFLIGHT.json',report)
        print(report)
        return
    with (P.RUNS/'.stage_writer.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if mode=='audit':
            audit(logic,spec,jobs,rows,end)
            return
        assert preflight(logic,spec,jobs,rows)==read(DOC/'PREFLIGHT.json')
        field.panel.storage()
        OUT.mkdir()
        profile = subprocess.Popen([sys.executable,str(ENTRY),'analysis'])
        try:
            native(logic,spec,jobs,rows,end)
            assert profile.wait(timeout=max(.1,end-time.time()))==0
        except BaseException:
            save(OUT/'main_failure.json',dict(traceback=traceback.format_exc(),epoch=time.time()))
            raise
        finally:
            if profile.poll() is None:
                profile.terminate()
                profile.wait(timeout=3)


def register():
    DOC.mkdir(exist_ok=True)
    with (DOC/'launch.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not (DOC/'AUTHORIZATION.json').exists() and not OUT.exists()
        parent.exited([SUP,*UNITS.values()])
        assert not subprocess.check_output(['systemctl','--user','list-units','--state=active,activating',
                  '--no-legend','--plain','stage-*.service'],text=True).strip()
        space = field.panel.storage()
        assert read(DOC/'PREFLIGHT.json')['physics']==0
        save(DOC/'SOURCE_LOCK.json',source())
        save(DOC/'AUTHORIZATION.json',dict(units=UNITS,supervisor=SUP,limits_seconds=LIMITS,science_s=1200,
             learning_stop=LEARN_STOP,native_stop=field.NATIVE_STOP,all_stop=field.ALL_STOP,storage=space,
             admission_bytes=field.panel.ADMISSION,admission_extra_mib=69,own_bytes=field.panel.OWN,hard_bytes=field.panel.HARD,
             fresh_at_most=17,physics=1139369,commands=34,optimizer_per_role=32,
             order=fork.ORDER,sign_order=[1,-1],steering_offset=.25,first=67,exclusive_end=87,
             worker_cpu=8,analysis_cpu=10,audit_fit_cpu=14,upload_cpu=15,excluded='dev_task6_00 and derivatives',
             user_approval='是，你自己考虑安排；沿用完整条件队列，硬上限不增加。'))
        head = parent.publish('Register conditional T502 far steering fork and independent retention gates',PATHS)
        save(DOC/'SOURCE_REMOTE_RECEIPT.json',dict(commit=head,lsremote_verified=True))
        assert time.time()+sum(LIMITS.values())+240 < LEARN_STOP
        parent.start(SUP,field.ALL_STOP-time.time(),'15','15','384M',
                     ['/usr/bin/python3',str(ENTRY),'supervise'],'supervisor')


def action(mode):
    parent.exited(UNITS.values())
    parent.Resources.require_available()
    end = time.time()+LIMITS[mode]
    assert end < (field.NATIVE_STOP if mode=='main' else field.ALL_STOP)
    cpu,allowed,memory = {'main':('14','8 10 14 15','6G'),'audit':('14','14 15','3G'),
                          'sync':('15','15','512M')}[mode]
    if mode=='sync':
        save(DOC/'evidence_sync/AUTHORIZATION.json',dict(unit=UNITS[mode],transport_stop=end))
    env = dict(STAGE_NIGHT_ACTION_STOP=end,MESA_SHADER_CACHE_DISABLE='true',OPENBLAS_NUM_THREADS=1,
               MKL_NUM_THREADS=1,OMP_NUM_THREADS=1)
    cmd = ['/usr/bin/python3' if mode=='sync' else str(field.ROOT/'run_stage.sh'),str(ENTRY),mode]
    launch = parent.start(UNITS[mode],end-time.time(),cpu,allowed,memory,cmd,mode,env)
    parent.wait(UNITS[mode],launch,end,mode)


def supervise():
    assert SUP in Path('/proc/self/cgroup').read_text()
    error = backup_error = None
    try:
        assert source()==read(DOC/'SOURCE_LOCK.json')
        while time.time()+sum(LIMITS.values())+300 < LEARN_STOP:
            try:
                isolation = field.stable()
                break
            except RuntimeError:
                time.sleep(3)
        else:
            raise TimeoutError('No disjoint core window in time for full closure')
        save(DOC/'PRE_WINDOW_ISOLATION.json',isolation)
        action('main')
        action('audit')
    except Exception:
        error = traceback.format_exc()
    parent.exited(UNITS.values())
    result = read(OUT/'audit.json') if (OUT/'audit.json').exists() and error is None else None
    save(DOC/'RESULTS.json',dict(audit_pass=result is not None,result=result,error=error))
    if OUT.is_dir():
        try:
            parent.publish('Record T502 steering fork outcomes and independent audit',PATHS)
            field.panel.storage()
            action('sync')
            save(DOC/'EVIDENCE_REMOTE_RECEIPT.json',parent.validate_backup())
        except Exception:
            backup_error = traceback.format_exc()
    parent.exited(UNITS.values())
    save(DOC/'CLOSURE.json',dict(audit_pass=result is not None,error=error,backup_error=backup_error,
         backup_complete=(DOC/'EVIDENCE_REMOTE_RECEIPT.json').exists(),originals_deleted=0,
         units={u:parent.show(u) for u in UNITS.values()}))
    parent.publish('Publish T502 far steering restore receipts and closure',PATHS)


if __name__=='__main__':
    mode = sys.argv[1]
    if mode=='register':
        register()
    elif mode=='supervise':
        supervise()
    elif mode=='check':
        parent.Resources.require_available()
        scientific(mode)
    else:
        unit = UNITS['main' if mode in ('fit','analysis') else mode]
        assert unit in Path('/proc/self/cgroup').read_text() and source()==read(DOC/'SOURCE_LOCK.json')
        parent.Resources.require_available()
        if mode=='sync':
            import transport
            transport.C.DOC,transport.C.OUT,transport.C.IDENTIFIER = DOC,OUT,'t502-far-steering-dec01'
            def guard(units):
                parent.Resources.require_available()
                parent.exited(units)
            transport.C.exited = guard
            transport.main()
        else:
            signal.signal(signal.SIGTERM,field.base.runner.fail_on_signal)
            scientific(mode)

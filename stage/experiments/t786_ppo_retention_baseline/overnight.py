"""Register once and run one unattended baseline through audited backup."""
from pathlib import Path
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
import traceback

# The system Python branch performs only metadata and transport.
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
RUNS=ROOT/'stage/runs'
DOC=ROOT/'stage/docs/day_20261130/t786'
OUT=RUNS/'t786_ppo_retention_baseline'
sys.path.insert(0,str(HERE.parent/'night_20261130_1201'))
import stage1130_driver as Night
import stage1130_resources as Resources

read,save,show=Night.read,Night.save,Night.show
NIGHT=Night.NIGHT
MODES=('preflight','main','audit','sync')
SECONDS=dict(preflight=120,main=720,audit=300,sync=180)
UNITS={m:f'stage-night-t786-{m}.service' for m in MODES}
SCIENCE_SYNC='stage-night-t786-science-sync.service'
RECOVERY='stage-night-t786-recovery.service'
SUPERVISOR='stage-night-t786-supervisor.service'
LIMIT=15*2**20
LOCK_PATHS=[HERE.relative_to(ROOT),DOC.relative_to(ROOT),
            Path('stage/docs/day_20261130/RECURRENT_PPO_RETENTION_PILOT.md')]


def publish(message, paths=LOCK_PATHS):
    cmd=lambda *args, **kw: subprocess.run(['git',*args],cwd=ROOT,check=True,timeout=kw.pop('timeout',45),**kw)
    cmd('add','--',*paths)
    # Only this root and its exact registration files are committed.
    changed=subprocess.run(['git','diff','--cached','--quiet','--',*paths],cwd=ROOT)
    if changed.returncode==1:
        cmd('commit','--only','-m',message,'--',*paths)
    else:
        changed.check_returncode()
    cmd('push','origin','main')
    head=cmd('rev-parse','HEAD',capture_output=True,text=True).stdout.strip()
    remote=cmd('ls-remote','origin','refs/heads/main',capture_output=True,text=True).stdout.split()[0]
    assert head==remote
    return head


def exited(units):
    assert all(show(u)['MainPID']=='0' for u in units)


def space(night):
    total=Night.used(RUNS)
    assert total+LIMIT+128*2**20<night['admission_bytes']
    assert total+LIMIT<night['hard_bytes'] and shutil.disk_usage(ROOT).free>40*2**30
    assert total-night['original_stage_runs_file_bytes']+LIMIT<=night['max_new_output_bytes']
    return total


def controls():
    for suffix in ('deadline','awake','queue'):
        state=show(f'stage-night-20261130-{suffix}.service')
        assert state['ActiveState']=='active' and state['MainPID']!='0'


def register():
    night=read(NIGHT/'AUTHORIZATION.json')
    registry=read(NIGHT/'REGISTERED_UNITS.json')
    assert read(NIGHT/'QUEUE_SCIENCE_DONE.json')['state']=='FINITE_QUEUE_COMPLETE'
    assert night['optimizer_max']==night['backward_max']==0
    assert not (DOC/'AUTHORIZATION.json').exists() and not OUT.exists()
    assert time.time()+1440<night['learning_stop']
    controls()
    exited(registry['units']+[SUPERVISOR,*UNITS.values()])
    total=space(night)
    ledger=read(NIGHT/'LEDGER.json')
    assert not any(r['id']=='T786' for r in ledger['roots'])
    bounds=dict(id='T786',science_s=960,audit_s=300,transport_s=180,native_runs=22,
                physics=943868,commands=38,own_bytes=LIMIT,max_backward_per_role=80,
                actor_per_role=16,value_per_role=64,closed_form_per_role=0)
    charges={'science_reserved_s':('science_s','new_science_reserve_s'),
             'audit_reserved_s':('audit_s','new_audit_reserve_s'),
             'transport_reserved_s':('transport_s','new_transport_reserve_s'),
             'native_runs_reserved':('native_runs','max_runs'),
             'physics_reserved':('physics','max_physics'),
             'commands_reserved':('commands','max_commands')}
    for key,(charge,cap) in charges.items():
        ledger[key]+=bounds[charge]
        assert ledger[key]<=night[cap]
    ledger['roots'].append(bounds)
    assert sum(r['id']!='NIGHT_PREPARATION' for r in ledger['roots'])<=night['scientific_roots_max']
    registry['units'] += list(UNITS.values())
    registry['owners'].update({u:'all' if m=='sync' else 'learning' for m,u in UNITS.items()})
    registry['queue_supervisor_units'].append(SUPERVISOR)
    auth=dict(id='T786',only_arm='A',units=UNITS,supervisor=SUPERVISOR,epoch=time.time(),
              user_source='你可以结合其他方法来创新，然后开启今天的通宵实验，跑满，不要中途停止',
              scope='单独 T786 A 主程序及独立重建。此前有限队列零优化器授权保持原记录。',
              learning_stop=night['learning_stop'],native_stop=night['native_stop'],all_stop=night['all_stop'],
              own_bytes=LIMIT,max_backward_per_role=80,actor_per_role=16,value_per_role=64,
              input_contract_sha256=Night.sha(DOC/'INPUT_CONTRACT.json'),admitted_current_bytes=total)
    save(DOC/'AUTHORIZATION.json',auth)
    save(NIGHT/'LEDGER.json',ledger)
    save(NIGHT/'REGISTERED_UNITS.json',registry)
    head=publish('Register T786 independent recurrent PPO baseline',
                 LOCK_PATHS+[p.relative_to(ROOT) for p in (NIGHT/'LEDGER.json',NIGHT/'REGISTERED_UNITS.json')])
    save(DOC/'SOURCE_REMOTE_RECEIPT.json',dict(commit=head,lsremote_verified=True))
    return night


def start(unit, seconds, cpu, allowed, memory, command, tag, env=None):
    env=env or {}
    log=DOC/(tag+'.log')
    subprocess.run(['systemd-run','--user','--quiet','--unit='+unit,
                    '-p','Type=exec','-p','Slice=stageovernight.slice',
                    '-p','CPUAffinity='+cpu,'-p','AllowedCPUs='+allowed,
                    '-p','CPUQuota='+('300%' if tag=='main' else '100%'),
                    '-p','Nice=19','-p','MemoryMax='+memory,'-p','MemorySwapMax=0',
                    '-p','TimeoutStopSec=2','-p','KillMode=control-group',
                    '-p',f'RuntimeMaxSec={seconds:.3f}',
                    '-p','WorkingDirectory='+str(ROOT),
                    '-p','StandardOutput=append:'+str(log),'-p','StandardError=inherit',
                    '--setenv=CUDA_VISIBLE_DEVICES=',
                    *[f'--setenv={k}={v}' for k,v in env.items()],*command],check=True)
    state=show(unit)
    assert state['MainPID']!='0'
    pid=Path('/proc',state['MainPID'])
    state.update(epoch=time.time(),
                 startticks=(pid/'stat').read_text().rsplit(')',1)[1].split()[19],
                 cgroup=(pid/'cgroup').read_text().strip(),action_stop=env.get('STAGE_NIGHT_ACTION_STOP'))
    save(DOC/f'ACTUAL_{tag.upper()}_LAUNCH.json',state)
    return state


def wait(unit, launch, end, mode):
    while True:
        state=show(unit)
        if state['MainPID']=='0' and state['ActiveState'] in ('inactive','failed'):
            break
        if time.time()>end+4:
            assert state['InvocationID']==launch['InvocationID']
            subprocess.run(['systemctl','--user','stop',unit],check=True)
            raise TimeoutError(unit)
        time.sleep(1)
    output=subprocess.check_output(['journalctl','--user','-u',unit,'-o','json','--no-pager'],text=True)
    journal=[row for line in output.splitlines()
             if (row:=json.loads(line)).get('USER_INVOCATION_ID')==launch['InvocationID']]
    messages=[dict(monotonic_us=int(row['__MONOTONIC_TIMESTAMP']),message=row.get('MESSAGE',''),
                   cpu_usage_nsec=row.get('CPU_USAGE_NSEC')) for row in journal]
    bounds=[v['monotonic_us'] for v in messages]
    state.update(observed_s=time.time()-launch['epoch'],
                 journal_lifetime_s=(max(bounds)-min(bounds))/1e6 if len(bounds)>1 else None,
                 journal=messages)
    save(DOC/f'ACTUAL_{mode.upper()}_EXIT.json',state)
    state_ok=state['Result']=='success' and not any('Failed with result' in v['message'] for v in messages)
    assert state_ok,unit


def action(mode, hard_stop, require_cpu=True):
    if require_cpu:
        while Resources.snapshot()['overlap']:
            assert time.time()+sum(SECONDS[m] for m in MODES[MODES.index(mode):])+120<hard_stop
            time.sleep(5)
    controls()
    assert time.time()+SECONDS[mode]<hard_stop
    assert not (DOC/f'ACTUAL_{mode.upper()}_LAUNCH.json').exists()
    exited(list(UNITS.values()))
    end=time.time()+SECONDS[mode]
    env={'STAGE_NIGHT_ACTION_STOP':end}
    unit=SCIENCE_SYNC if mode=='sync' and (DOC/'ENGINEERING_RECOVERY.json').exists() else UNITS[mode]
    if mode=='sync':
        sync_root=DOC/'science_backup' if unit==SCIENCE_SYNC else DOC
        save(sync_root/'evidence_sync/AUTHORIZATION.json',dict(transport_stop=end,unit=unit))
        cmd=['/usr/bin/python3',str(HERE/'overnight.py'),'transport']
    else:
        script='preflight.py' if mode=='preflight' else 'run.py'
        cmd=[str(ROOT/'run_stage.sh'),str(HERE/script),'reset' if mode=='preflight' else mode]
    launch=start(unit,end-time.time(),'14' if mode in ('main','audit') else '15',
                 '8-9 14-15' if mode=='main' else '8 14-15' if mode=='preflight'
                 else '14-15' if mode=='audit' else '15',
                 '512M' if mode=='sync' else '6G',cmd,mode,env)
    wait(unit,launch,end,mode)


def transport():
    import transport as Existing
    recovery=(DOC/'ENGINEERING_RECOVERY.json').exists()
    Existing.C.DOC=DOC/'science_backup' if recovery else DOC
    Existing.C.IDENTIFIER='t786-science' if recovery else 't786'
    if recovery:
        class NewEvidence:
            def rglob(self, pattern):
                yield from (p for p in OUT.rglob(pattern) if not p.relative_to(OUT).parts[0]=='preflight')
        Existing.C.OUT=NewEvidence()
    else:
        Existing.C.OUT=OUT
    Existing.C.exited=exited
    Existing.main()


def validate_backup():
    recovery=(DOC/'ENGINEERING_RECOVERY.json').exists()
    sync=(DOC/'science_backup' if recovery else DOC)/'evidence_sync'
    assert read(sync/'PROGRESS.json')['state']=='COMPLETE'
    idx=read(sync/'REMOTE_INDEX_RECEIPT.json')
    assert idx['state']=='FULL_REMOTE_INDEX_READBACK_VERIFIED'
    inv=read(sync/'INVENTORY.json')['files']
    assert {r['path'] for r in inv}=={str(p.relative_to(ROOT)) for p in OUT.rglob('*') if p.is_file() and (not recovery or p.relative_to(OUT).parts[0]!='preflight')}
    return dict(state='FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED',paths=len(inv),
                bytes=sum(r['bytes'] for r in inv),index=idx,
                release=read(sync/'RESTORE_INDEX.json')['release'],originals_deleted=0)


def supervise():
    from subprocess import check_output
    auth=read(DOC/'AUTHORIZATION.json')
    recovery=(DOC/'ENGINEERING_RECOVERY.json').exists()
    assert (RECOVERY if recovery else SUPERVISOR) in Path('/proc/self/cgroup').read_text().splitlines()[-1].split('/')
    head=read(DOC/('RECOVERY_SOURCE_REMOTE_RECEIPT.json' if recovery else 'SOURCE_REMOTE_RECEIPT.json'))['commit']
    assert check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()==head
    error=None
    try:
        if not recovery:
            action('preflight',auth['learning_stop'])
        receipt=preflight_receipt()
        assert receipt['reset_checks']==8 and receipt['physics']==receipt['optimizer']==0
        action('main',auth['learning_stop'])
        action('audit',auth['learning_stop'])
        assert read(OUT/'main.json')==read(OUT/'audit.json')
    except Exception:
        error=traceback.format_exc()
    exited(list(UNITS.values()))
    result=read(OUT/'main.json') if (OUT/'main.json').exists() else None
    audited=error is None
    save(DOC/'RESULTS.json',dict(state='VERIFIED' if audited else 'PARTIAL',error=error,baseline=result,
                                independent_audit=audited,probe_and_method_followups='MISSING',
                                source_commit=head))
    (DOC/'RESULTS.md').write_text(
        '# T786 循环 PPO 基线\n\n'
        + ('独立重建通过。' if audited else '验收缺测或独立重建未完成。')
        + (f" 新任务获得 {result['gained']}。旧任务丢失 {result['lost']}。" if result else '')
        + '\n\n逐任务终态、训练更新和失败原因见 RESULTS.json。\n')
    if OUT.exists():
        assert Night.used(OUT)<=LIMIT
    publish('Record T786 recurrent PPO baseline results')
    try:
        if OUT.exists():
            action('sync',auth['all_stop'])
            save(DOC/'EVIDENCE_REMOTE_RECEIPT.json',validate_backup())
    except Exception:
        save(DOC/'BACKUP_INCOMPLETE.json',dict(error=traceback.format_exc(),originals_deleted=0))
    exited(list(UNITS.values()))
    save(DOC/'POST_FINALIZER_CHECK.json',dict(phase_units={u:show(u) for u in [*UNITS.values(), SCIENCE_SYNC]},
         backup_complete=(DOC/'EVIDENCE_REMOTE_RECEIPT.json').exists(),science_complete=audited))
    publish('Publish T786 closed-run and backup verification receipts')


def launch():
    with (DOC/'launch.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        night=register()
        seconds=night['all_stop']-time.time()-10
        state=start(SUPERVISOR,seconds,'15','15','384M',
                    ['/usr/bin/python3',str(HERE/'overnight.py'),'supervise'],'supervisor')
        print(json.dumps(state,indent=2))


def preflight_receipt():
    log=(DOC/'preflight.log').read_text()
    return json.loads(log[log.rfind('{'):])


def recover():
    with (DOC/'launch.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        night=read(NIGHT/'AUTHORIZATION.json')
        controls()
        registry=read(NIGHT/'REGISTERED_UNITS.json')
        exited(registry['units']+[SUPERVISOR,RECOVERY])
        assert not (DOC/'ENGINEERING_RECOVERY.json').exists()
        assert not (DOC/'ACTUAL_MAIN_LAUNCH.json').exists() and not (OUT/'main_start.json').exists()
        assert read(DOC/'ACTUAL_PREFLIGHT_EXIT.json')['Result']=='success'
        receipt=preflight_receipt()
        assert receipt['reset_checks']==8 and receipt['physics']==receipt['optimizer']==0
        assert read(DOC/'evidence_sync/PROGRESS.json')['state']=='COMPLETE'
        # Keep the prep-only closure, including the successful readback; science is new evidence.
        prep=DOC/'preflight_only_closure'
        prep.mkdir()
        for name in ('RESULTS.json','RESULTS.md','EVIDENCE_REMOTE_RECEIPT.json','POST_FINALIZER_CHECK.json',
                     'ACTUAL_SYNC_LAUNCH.json','ACTUAL_SYNC_EXIT.json'):
            (DOC/name).rename(prep/name)
        ledger=read(NIGHT/'LEDGER.json')
        ledger['transport_reserved_s']+=180
        assert ledger['transport_reserved_s']<=night['new_transport_reserve_s']
        next(r for r in ledger['roots'] if r['id']=='T786')['transport_s']+=180
        registry['units'].append(SCIENCE_SYNC)
        registry['owners'][SCIENCE_SYNC]='all'
        registry['queue_supervisor_units'].append(RECOVERY)
        save(NIGHT/'LEDGER.json',ledger)
        save(NIGHT/'REGISTERED_UNITS.json',registry)
        save(DOC/'ENGINEERING_RECOVERY.json',dict(preflight=receipt,preflight_not_repeated=True,
             cause='Simulator stdout preceded the engineering preflight JSON footer',
             original_science_launched=False,prep_bytes_already_verified=True,additional_transport_s=180))
        auth=read(DOC/'AUTHORIZATION.json')
        save(DOC/'science_backup/AUTHORIZATION.json',dict(auth,units=dict(UNITS,sync=SCIENCE_SYNC)))
        head=publish('Reuse passed T786 preflight after receipt parsing error',
                     LOCK_PATHS+[p.relative_to(ROOT) for p in (NIGHT/'LEDGER.json',NIGHT/'REGISTERED_UNITS.json')])
        save(DOC/'RECOVERY_SOURCE_REMOTE_RECEIPT.json',dict(commit=head,lsremote_verified=True))
        state=start(RECOVERY,night['all_stop']-time.time()-10,'15','15','384M',
                    ['/usr/bin/python3',str(HERE/'overnight.py'),'supervise'],'recovery')
        print(json.dumps(state,indent=2))


if __name__=='__main__':
    {'launch':launch,'recover':recover,'supervise':supervise,'transport':transport}[sys.argv[1]]()

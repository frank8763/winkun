"""Finite unattended Stage experiments, per-round audit/backup, and morning close."""
from pathlib import Path
import datetime
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from zoneinfo import ZoneInfo
import stage1130_resources as resources

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
NIGHT=ROOT/'stage/docs/night_20261130_1201'
RUNS=ROOT/'stage/runs'


def read(path):
    return json.loads(path.read_text())


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    os.replace(temporary,path)


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda:file.read(2**20),b''):
            h.update(block)
    return h.hexdigest()


def used(path):
    return sum(p.stat().st_size for p in path.rglob('*') if p.is_file())


def show(unit):
    raw=subprocess.check_output(['systemctl','--user','show',unit,
         '-pId','-pMainPID','-pActiveState','-pResult','-pInvocationID',
         '-pExecMainStartTimestampMonotonic','-pExecMainExitTimestampMonotonic',
         '-pMemoryPeak','-pCPUUsageNSec'],text=True)
    return dict(line.split('=',1) for line in raw.splitlines() if '=' in line)


def git_publish(identifier, message):
    doc=ROOT/'stage/docs/day_20261130'/identifier
    subprocess.run(['git','add','--',str(HERE.relative_to(ROOT)),str(NIGHT.relative_to(ROOT)),
                    str(doc.relative_to(ROOT))],cwd=ROOT,check=True)
    logs=list(doc.rglob('*.log'))
    if logs:
        subprocess.run(['git','add','-f','--',*[str(p.relative_to(ROOT)) for p in logs]],cwd=ROOT,check=True)
    result=subprocess.run(['git','diff','--cached','--quiet'],cwd=ROOT)
    if result.returncode:
        subprocess.run(['git','commit','-m',message],cwd=ROOT,check=True)
    subprocess.run(['git','push','origin','main'],cwd=ROOT,check=True,timeout=45)
    head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    remote=subprocess.check_output(['git','ls-remote','origin','refs/heads/main'],cwd=ROOT,text=True,timeout=20).split()[0]
    assert head==remote
    return head


def source_records():
    rows=[json.loads(line) for line in (RUNS/'t769_overlap_support_native/records.jsonl').read_text().splitlines()]
    return {number:next(r for r in rows if r['path'].endswith(f'record_{number:03d}_candidate.npz')) for number in (17,5)}


def register(identifier,stage,extra):
    night=read(NIGHT/'AUTHORIZATION.json')
    assert time.time()<night['learning_stop']
    resources.require_available()
    bounds={
        't782':dict(science=1200,audit=600,transport=180,own=1*2**20,runs=0,physics=0,commands=0),
        't783':dict(science=1800,audit=900,transport=180,own=8*2**20,runs=5,physics=5*23334,commands=24),
        't784':dict(science=3600,audit=1200,transport=180,own=8*2**20,runs=3,physics=3*23334,commands=16),
        't785':dict(science=3600,audit=1200,transport=180,own=20*2**20,runs=11,physics=11*64112,commands=24),
    }[identifier]
    ledger=read(NIGHT/'LEDGER.json')
    assert not any(r['id']==identifier.upper() for r in ledger['roots'])
    assert ledger['science_reserved_s']+bounds['science']<=night['new_science_reserve_s']
    assert ledger['audit_reserved_s']+bounds['audit']<=night['new_audit_reserve_s']
    assert ledger['transport_reserved_s']+bounds['transport']<=night['new_transport_reserve_s']
    assert ledger['native_runs_reserved']+bounds['runs']<=night['max_runs']
    assert ledger['physics_reserved']+bounds['physics']<=night['max_physics']
    assert ledger['commands_reserved']+bounds['commands']<=night['max_commands']
    assert sum(r.get('closed_form_per_role',0) for r in ledger['roots'])+int(stage=='student')<=night['closed_form_main_per_role_max']
    doc=ROOT/'stage/docs/day_20261130'/identifier
    out=RUNS/f'{identifier}_overnight'
    assert not doc.exists() and not out.exists()
    assert used(RUNS)+bounds['own']+128*2**20<night['admission_bytes']
    doc.mkdir();out.mkdir()
    now=time.time()
    modes=('main','shadow','preflight','native','audit','sync')
    units={mode:f'stage-night-{identifier}-{mode}.service' for mode in modes}
    root_stop=min(now+bounds['science']+bounds['audit']+bounds['transport']+600,night['all_stop'])
    auth=dict(id=identifier.upper(),stage=stage,epoch=now,absolute_all_stop=root_stop,
        absolute_native_stop=min(root_stop-300,night['native_stop']),
        learning_stop=night['learning_stop'],units=units,out=str(out),worker_cpus=[8,9],
        own_bytes=bounds['own'],global_hard_bytes=night['hard_bytes'],admission_bytes=night['admission_bytes'],
        record_bytes=1450000,max_physics=bounds['physics'],max_native_runs=bounds['runs'],
        max_commands=bounds['commands'],bounds=bounds,**extra)
    expected=read(ROOT/'stage/docs/day_20261130/t781/EXECUTION_INPUT_MANIFEST.json')
    paths={Path(name):row['sha256'] for name,row in expected.items()}
    paths[NIGHT/'AUTHORIZATION.json']=sha(NIGHT/'AUTHORIZATION.json')
    for p in HERE.glob('*.py'):
        paths[p]=sha(p)
    def collect(value):
        if isinstance(value,dict):
            if 'path' in value and isinstance(value['path'],str):
                p=Path(value['path'])
                if p.exists():
                    paths[p]=value.get('sha256') or sha(p)
                else:
                    assert p==out/'main/candidate.npz' and stage=='student',p
            for item in value.values():collect(item)
        elif isinstance(value,list):
            for item in value:collect(item)
        elif isinstance(value,str) and value.startswith('/home/'):
            p=Path(value)
            if p.is_file():paths.setdefault(p,sha(p))
    collect(extra)
    manifest={}
    for p,wanted in sorted(paths.items()):
        st=p.stat();actual=sha(p)
        assert actual==wanted,p
        manifest[str(p)]=dict(sha256=actual,stat=[st.st_size,st.st_mtime_ns])
    save(doc/'AUTHORIZATION.json',auth)
    save(doc/'INPUT_MANIFEST.json',manifest)
    save(doc/'REGISTERED.json',dict(authorization_sha256=sha(doc/'AUTHORIZATION.json'),
         input_manifest_sha256=sha(doc/'INPUT_MANIFEST.json'),input_count=len(manifest)))
    ledger['science_reserved_s']+=bounds['science']
    ledger['audit_reserved_s']+=bounds['audit']
    ledger['transport_reserved_s']+=bounds['transport']
    ledger['native_runs_reserved']+=bounds['runs']
    ledger['physics_reserved']+=bounds['physics']
    ledger['commands_reserved']+=bounds['commands']
    ledger['roots'].append(dict(id=identifier.upper(),science_s=bounds['science'],audit_s=bounds['audit'],
        transport_s=bounds['transport'],native_runs=bounds['runs'],physics=bounds['physics'],
        commands=bounds['commands'],own_bytes=bounds['own'],closed_form_per_role=int(stage=='student')))
    save(NIGHT/'LEDGER.json',ledger)
    registry=read(NIGHT/'REGISTERED_UNITS.json')
    registry['units']+=list(units.values())
    registry['owners'].update({unit:'learning' if mode in ('main','shadow','preflight') else 'native' if mode=='native' else 'all'
                              for mode,unit in units.items()})
    save(NIGHT/'REGISTERED_UNITS.json',registry)
    (doc/'PROTOCOL.md').write_text(f'''# {identifier.upper()} 无人值守有界阶段

科学问题为{stage}，阶段由night_20261130_1201/PLAN.md和本目录AUTHORIZATION.json事前锁定。
主与独立输入、门函数和执行接口相同。新主拟合只允许一次，独立重建一次。原生所有前缀和worker启停收费，保护84,451旧命令和自身carry必须精确。采用T779同幅度公式和既定反馈符号对照，失败不换seed、阈值、半径或更新数。
本阶段原生最多{bounds['runs']}次、{bounds['physics']}物理步、{bounds['commands']}命令，输出{bounds['own']}字节。独立审计预留{bounds['audit']}秒，备份{bounds['transport']}秒。完整stage输入和固定root停止时间见授权。root未完成的验收项记录MISSING。

一手来源及查看范围沿用本夜PLAN.md中DAgger、SPIBB及其限制综述的正式摘要。本轮使用单独原生终止与全程场界验收，有限保持没有引申为全状态安全。
''')
    head=git_publish(identifier,'Register '+identifier.upper()+' unattended '+stage+' stage')
    save(doc/'SOURCE_REMOTE_RECEIPT.json',dict(commit=head,lsremote_verified=True))
    return auth


def launch(a,mode,script,argument,seconds,cpu,interpreter='stage'):
    doc=ROOT/'stage/docs/day_20261130'/a['id'].lower()
    assert not (doc/f'ACTUAL_{mode.upper()}_LAUNCH.json').exists()
    night=read(NIGHT/'AUTHORIZATION.json')
    latest=a['learning_stop'] if mode in ('main','shadow','preflight') else a['absolute_native_stop'] if mode=='native' else a['absolute_all_stop']
    end=min(time.time()+seconds,latest)
    assert end-time.time()>30
    while resources.snapshot()['overlap']:
        assert time.time()<end-30
        time.sleep(5)
    assert show(a['units'][mode])['MainPID']=='0'
    script_command=[str(ROOT/'run_stage.sh'),str(HERE/script)] if interpreter=='stage' else ['/usr/bin/python3',str(HERE/script)]
    before=time.time()
    subprocess.run(['systemd-run','--user','--quiet','--unit='+a['units'][mode],
        '-p','Type=exec','-p','Slice=stageovernight.slice','-p','CPUAffinity='+str(cpu),
        '-p','AllowedCPUs='+('8-9 15' if mode in ('preflight','native') else str(cpu)),
        '-p','CPUQuota='+('300%' if mode in ('preflight','native') else '100%'),
        '-p','Nice=19','-p','MemoryMax='+('512M' if mode=='sync' else '6G' if mode in ('preflight','native') else '3G'),
        '-p','MemorySwapMax=0','-p',f'RuntimeMaxSec={end-time.time()}',
        '-p','TimeoutStopSec=2','-p','KillMode=control-group',
        '-p',f'StandardOutput=append:{doc/(mode+".log")}',
        '-p',f'StandardError=append:{doc/(mode+".log")}',
        '--setenv=CUDA_VISIBLE_DEVICES=',f'--setenv=STAGE_NIGHT_JOB={a["id"].lower()}',
        f'--setenv=STAGE_NIGHT_ACTION_STOP={end}',*script_command,*([argument] if argument else [])],check=True)
    state=show(a['units'][mode])
    if state['MainPID']!='0':
        proc=Path('/proc',state['MainPID'])
        state.update(startticks=proc.joinpath('stat').read_text().rsplit(')',1)[1].split()[19],cgroup=proc.joinpath('cgroup').read_text())
    state.update(epoch=before,action_stop=end)
    save(doc/f'ACTUAL_{mode.upper()}_LAUNCH.json',state)
    return state


def wait(a,mode,launch):
    unit=a['units'][mode]
    while True:
        state=show(unit)
        if state['MainPID']=='0' and state['ActiveState'] in ('inactive','failed'):
            break
        if time.time()>launch['action_stop']+5:
            if state['InvocationID']==launch['InvocationID']:
                subprocess.run(['systemctl','--user','stop',unit],check=True)
            raise TimeoutError(unit)
        time.sleep(1)
    state.update(epoch=time.time(),observed_launch_to_exit_s=time.time()-launch['epoch'])
    doc=ROOT/'stage/docs/day_20261130'/a['id'].lower()
    raw=subprocess.check_output(['journalctl','--user','-u',unit,'-o','json','--no-pager'],text=True)
    matching=[json.loads(line) for line in raw.splitlines() if json.loads(line).get('USER_INVOCATION_ID')==launch['InvocationID']]
    starts=[int(x['__MONOTONIC_TIMESTAMP']) for x in matching if x.get('MESSAGE','').startswith('Starting ')]
    ends=[int(x['__MONOTONIC_TIMESTAMP']) for x in matching if 'CPU_USAGE_NSEC' in x or 'Failed with result' in x.get('MESSAGE','')]
    state['journal_lifetime_s']=(max(ends)-min(starts))/1e6 if starts and ends else None
    state['zero_systemctl_after_GC_unavailable']=True
    save(doc/f'ACTUAL_{mode.upper()}_EXIT.json',state)
    save(doc/f'{mode.upper()}_COST_JOURNAL.json',matching)
    return state['Result']=='success'


def action(a,mode,script,argument,seconds,cpu,interpreter='stage'):
    started=launch(a,mode,script,argument,seconds,cpu,interpreter)
    assert wait(a,mode,started),'Stage failed: '+mode


def offline_pair(a):
    left=launch(a,'main','stage1130_offline.py','main',600,12)
    right=launch(a,'shadow','stage1130_offline.py','audit',600,13)
    success_left=wait(a,'main',left)
    success_right=wait(a,'shadow',right)
    assert success_left and success_right,'Offline branch failed'
    out=Path(a['out'])
    first=read(out/'main/main.json')['result']
    second=read(out/'audit/audit.json')['result']
    assert first==second,'Independent results disagree'
    save(out/'independent.json',dict(state='PASS',result=first))
    return first


def conclude(a,failed=None):
    out=Path(a['out']);doc=ROOT/'stage/docs/day_20261130'/a['id'].lower()
    summary=dict(state='FAILED' if failed else 'COMPLETE',id=a['id'],stage=a['stage'],error=failed,
                 optimizer=0,source=sha(HERE/'stage1130_driver.py'),physics=0,native_commands=0)
    for key in ('independent','native','audit','teacher'):
        file=out/(key+'.json')
        if file.exists():summary[key]=read(file)
    if 'native' in summary:
        summary['physics']=summary['native']['physics']
        summary['native_commands']=summary['native']['commands']
    if (out/'preflight.json').exists():summary['native_commands']+=read(out/'preflight.json')['commands']
    assert summary['physics']<=a['max_physics'] and summary['native_commands']<=a['max_commands']
    save(doc/'RESULTS.json',summary)
    rows=summary.get('native',{}).get('records',[])
    lines=[f'# {a["id"]} 本地自动队列结果','',f'状态 {summary["state"]}。物理步 {summary["physics"]}，全部原生命令 {summary["native_commands"]}。','']
    if failed:lines+=['失败与缺测保留。完整错误见RESULTS.json。','']
    if a['stage']=='coverage' and 'independent' in summary:
        lines+=['主与独立结果一致。覆盖分解如下。','', '| 存档 | 决策 | 示范尺度内无邻居 | 无保护空间 | 同中心两条件成立 |','|---|---:|---:|---:|---:|']
        for key,row in summary['independent']['result']['reports'].items():
            lines.append(f'| {key} | {row["decisions"]} | {row["no_local_demonstration"]} | {row["no_protection_space"]} | {row["joint_support"]} |')
    if rows:
        lines+=['','| 条件 | 分支 | 安全到达 | 碰撞 | 越界 | 物理步 |','|---|---|---|---|---|---:|']
        for row in rows:
            lines.append(f'| {row["case"]} | {row["arm"]} | {bool(row["success"] and not row["boundary"])} | {row["collision"]} | {row["boundary"]} | {row["physics"]} |')
    lines+=['','完整审计及原始备份状态见本目录AUDIT.json与EVIDENCE_REMOTE_RECEIPT.json。']
    (doc/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    save(doc/'AUDIT.json',dict(state='PASS' if not failed else 'INCOMPLETE',
         independent=summary.get('independent',{}).get('state'),native_audit=summary.get('audit',{}).get('state')))
    git_publish(a['id'].lower(),'Record '+a['id']+' results before raw evidence backup')
    return summary


def backup(a):
    doc=ROOT/'stage/docs/day_20261130'/a['id'].lower()
    end=min(time.time()+180,a['absolute_all_stop'])
    save(doc/'evidence_sync/AUTHORIZATION.json',dict(epoch=time.time(),transport_stop=end,
         unit=a['units']['sync'],maximum_seconds=180))
    action(a,'sync','transport.py',None,180,15,'system')
    receipt=read(doc/'evidence_sync/REMOTE_INDEX_RECEIPT.json')
    progress=read(doc/'evidence_sync/PROGRESS.json')
    assert receipt['state']=='FULL_REMOTE_INDEX_READBACK_VERIFIED' and progress['state']=='COMPLETE'
    batches=list((doc/'evidence_sync').glob('batch_*.json'))
    members=sum(len(read(path)['members']) for path in batches)
    save(doc/'EVIDENCE_REMOTE_RECEIPT.json',dict(state='FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED',
         members=members,release=read(doc/'evidence_sync/RESTORE_INDEX.json')['release'],index=receipt,
         originals_deleted=0,disk_archive_bytes=0))
    states={unit:show(unit) for unit in a['units'].values()}
    assert all(s['MainPID']=='0' for s in states.values())
    save(doc/'POST_FINALIZER_CHECK.json',dict(epoch=time.time(),actual_units=states,
         backup_complete=True,runs_bytes=used(RUNS)))
    git_publish(a['id'].lower(),'Publish '+a['id']+' complete evidence and restore-index receipts')


def execute_root(identifier,stage,extra):
    a=register(identifier,stage,extra)
    error=None
    try:
        if stage=='coverage':
            offline_pair(a)
        elif stage=='feedback':
            action(a,'preflight','stage1130_native_run.py','preflight',600,15)
            action(a,'native','stage1130_native_run.py','native',1200,15)
            action(a,'audit','stage1130_native_run.py','audit',900,14)
        elif stage=='student':
            result=offline_pair(a)
            if result['physical_admission']:
                # The learned artifact remains an explicitly locked derived output of this root.
                derived=dict(path=str(Path(a['out'])/'main/candidate.npz'),sha256=sha(Path(a['out'])/'main/candidate.npz'))
                save(ROOT/'stage/docs/day_20261130'/identifier/'DERIVED_INPUT.json',dict(learned=derived))
                action(a,'native','stage1130_native_run.py','native',1200,15)
                action(a,'audit','stage1130_native_run.py','audit',1200,14)
        else:
            action(a,'native','stage1130_native_run.py','native',2400,15)
            action(a,'audit','stage1130_native_run.py','audit',1200,14)
    except BaseException:
        error=traceback.format_exc()
        save(Path(a['out'])/'driver_failure.json',dict(epoch=time.time(),error=error))
    summary=conclude(a,error)
    backup(a)
    return a,summary


def queue():
    source=source_records()
    candidate=RUNS/'t781_query_gate_overnight/main/candidate.npz'
    coverage_records={str(n):dict(path=row['path'],sha256=row['sha256']) for n,row in source.items()}
    a_prime=RUNS/'t779_aprime_feedback/attempt_00.npz'
    coverage_records['A_prime']=dict(path=str(a_prime),sha256=sha(a_prime))
    _,coverage_result=execute_root('t782','coverage',dict(
        locked_candidate=dict(path=str(candidate),sha256=sha(candidate)),coverage_records=coverage_records))
    # Source17 was locked before any new candidate output. It remains the sole feedback source.
    ref=source[17]
    feedback,feedback_result=execute_root('t783','feedback',dict(reference=ref,job=ref['job']))
    teacher=feedback_result.get('teacher',{})
    if feedback_result['state']!='COMPLETE' or not teacher.get('qualified'):
        save(NIGHT/'STUDENT_NOT_ADMITTED.json',dict(reason='No audited safe feedback source',
             roots_not_run=['T784','T785'],native_missing=True))
        return
    record=teacher['record']
    learned_path=RUNS/'t784_overnight/main/candidate.npz'
    student,student_result=execute_root('t784','student',dict(reference=ref,job=ref['job'],
        teacher=record,teacher_arm=teacher['arm'],teacher_spec=teacher['spec_path'],
        learned=dict(path=str(learned_path),sha256=None)))
    records=student_result.get('native',{}).get('records',[])
    if student_result['state']!='COMPLETE' or len(records)!=3 or not all(r['success'] and not r['boundary'] for r in records):
        save(NIGHT/'TRANSFER_NOT_ADMITTED.json',dict(reason='Audited autonomous source recovery gate failed or missing',roots_not_run=['T785']))
        return
    yaw=json.loads(json.dumps(ref['job']))
    yaw['id']='NIGHT_heldout_source17_yaw_plus_0p7'
    yaw['delta_yaw_deg']+=.7
    _,transfer=execute_root('t785','transfer',dict(reference=ref,job=ref['job'],
        teacher=record,teacher_arm=teacher['arm'],teacher_spec=teacher['spec_path'],
        learned=dict(path=str(learned_path),sha256=sha(learned_path)),
        eval_jobs=dict(yaw=yaw,different_task=source[5]['job'])))


def handoff(state):
    ledger=read(NIGHT/'LEDGER.json')
    reports={}
    for identifier in ('t782','t783','t784','t785'):
        p=ROOT/'stage/docs/day_20261130'/identifier/'RESULTS.json'
        if p.exists():reports[identifier.upper()]=read(p)
    raw=sum(used(RUNS/f'{identifier}_overnight') for identifier in ('t782','t783','t784','t785'))+used(RUNS/'t781_query_gate_overnight')
    assert raw<=read(NIGHT/'AUTHORIZATION.json')['max_new_output_bytes']
    save(NIGHT/'HANDOFF.json',dict(epoch=time.time(),state=state,ledger=ledger,reports=reports,
         night_new_output_bytes=raw,retained_models=True,old_backup='95/228 partial remains historical',
         paper_entry='stage/docs/weekend_20261127_29/paper_evidence/README.md'))
    lines=['# 本地无人值守通宵交接','',f'队列状态 {state}。','',
           'T781已核旧命令逐位保持，预锁两条异历史新门均未打开。T782及后续结果如下。','']
    for identifier,result in reports.items():
        lines.append(f'- {identifier} {result["state"]}，物理{result["physics"]}，命令{result["native_commands"]}。详见day_20261130/{identifier.lower()}/RESULTS.md。')
    lines+=['','原件与模型保留。每轮备份完整性以对应EVIDENCE_REMOTE_RECEIPT.json为准，旧95/228批历史缺口继续标partial。',
            '学习07:30、原生08:15、全部09:00停止。聊天轮询已按用户指令取消，本地硬截止与资源检查持续执行。']
    (NIGHT/'HANDOFF.md').write_text('\n'.join(lines)+'\n')


def main():
    a=read(NIGHT/'AUTHORIZATION.json')
    with (NIGHT/'driver.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not (NIGHT/'QUEUE_STARTED.json').exists()
        save(NIGHT/'QUEUE_STARTED.json',dict(epoch=time.time(),pid=os.getpid(),all_stop=a['all_stop']))
        state='FINITE_QUEUE_COMPLETE'
        try:
            queue()
        except BaseException:
            state='QUEUE_STOPPED_WITH_SAVED_FAILURE'
            save(NIGHT/'QUEUE_FAILURE.json',dict(epoch=time.time(),error=traceback.format_exc()))
        handoff(state)
        save(NIGHT/'QUEUE_SCIENCE_DONE.json',dict(epoch=time.time(),state=state))
        # Deadline ownership remains local until the authorized morning handoff.
        while time.time()<a['all_stop']:
            time.sleep(min(30,a['all_stop']-time.time()))
        registry=read(NIGHT/'REGISTERED_UNITS.json')
        for unit in registry['units']:
            if show(unit)['MainPID']!='0':
                subprocess.run(['systemctl','--user','stop',unit],check=True)
        handoff('MORNING_CLOSED')
        for unit in a['control_units']:
            subprocess.run(['systemctl','--user','stop',unit],check=True)
        save(NIGHT/'FINAL_LOCAL_CLOSURE.json',dict(epoch=time.time(),units={unit:show(unit) for unit in registry['units']},controls={unit:show(unit) for unit in a['control_units']},chat_automation_deleted=True))
        git_publish('t782','Publish unattended overnight final local handoff')


if __name__=='__main__':
    main()

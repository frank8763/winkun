"""Continue only the three unrun conditions; repair producer evidence within five runs."""
from pathlib import Path
import fcntl
import importlib.util
import json
import os
import subprocess
import sys
import time
import traceback

import contract as P
BASE = P.DOC
spec = importlib.util.spec_from_file_location('t792_recovery_control', P.HERE / 'recover.py')
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)
P.DOC = BASE / 'continuation_002'
P.OUT = P.RUNS / 't792_paired_noise_continuation_002'
P.UNITS = {m:f'stage-day-t792-continuation-{m}.service' for m in ('main','audit','sync')}
P.SUPERVISOR = 'stage-day-t792-continuation-supervisor.service'
R.Parent.DOC, R.Parent.OUT = P.DOC, P.OUT
R.ENTRY = Path(__file__)
R.LIMITS = dict(main=90., audit=20., sync=30.)
R.PATHS = [P.HERE.relative_to(P.ROOT), P.DOC.relative_to(P.ROOT)]
OLD = BASE / 'recovery_001'
PARTIAL = P.RUNS / 't792_paired_noise_recovery_001/partial_00.npz'


def launch():
    P.DOC.mkdir(exist_ok=True)
    with (P.DOC/'launch.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not (P.DOC/'AUTHORIZATION.json').exists() and not P.OUT.exists()
        prior=P.read(OLD/'AUTHORIZATION.json')
        R.Parent.exited([*prior['units'].values(),'stage-day-t792-recovery-supervisor.service',*P.UNITS.values(),P.SUPERVISOR])
        P.inputs()
        R.space(prior)
        now=time.time()
        own=P.LIMIT-sum(R.Parent.Night.used(p) for p in (R.BASE_OUT,PARTIAL.parent))
        assert own>3*P.SLOT
        auth=dict(prior, units=P.UNITS, epoch=now, state='CONTINUE_UNRUN_CONDITIONS_NO_SCIENCE_RETRY',
             user_source=prior['user_source'],outer_stop=now+900+155,latest_admission=now+900,
             limits=R.LIMITS, own_bytes=own,prior_native=1,prior_physics=19016,
             new_native_max=4,new_physics_max=4*23334,native_total_max=5,physics_total_max=116670,
             prior_science_upper_s=90.,new_science_max_s=105.,audit_max_s=20.,
             prior_transport_upper_s=18.090120077133178,new_transport_max_s=30.,
             repair_rule='Run seeds1,2,3. If either old-safe seed is lost, repeat earliest loss and leave seed0 gain MISSING. Otherwise use the sole remaining replay for exact recovery of damaged seed0, matching original partial arrays. No sixth episode.',
             partial=dict(path=str(PARTIAL.relative_to(P.ROOT)),sha256=P.sha(PARTIAL.read_bytes())))
        P.save(P.DOC/'AUTHORIZATION.json',auth)
        P.save(P.DOC/'SOURCE_LOCK.json',R.locked_sources())
        ledger=P.read(OLD/'LEDGER.json')
        ledger['cumulative']['commands_reserved']+=3
        ledger['current_root']['commands']=14
        next(r for r in ledger['cumulative']['roots'] if r['id']=='T792')['commands']=14
        assert ledger['cumulative']['commands_reserved']==ledger['caps']['max_commands']==120
        P.save(P.DOC/'LEDGER.json',dict(ledger,native_reservations_added=0,physics_reservations_added=0,
             scientific_roots_added=0,global_caps_increased=False,
             explanation='Prior zero-step attempt3 + first producer attempt4 + remaining worker/precheck/3conditions/soleReplay<=7 =14 total bookkeeping commands; global120 unchanged.'))
        P.save(P.DOC/'REGISTERED_UNITS.json',dict(units=P.UNITS,supervisor=P.SUPERVISOR))
        source=R.Parent.publish('Continue remaining T792 seeds after ownership field producer error',R.PATHS)
        P.save(P.DOC/'SOURCE_REMOTE_RECEIPT.json',dict(commit=source,lsremote_verified=True))
        actual=R.Parent.start(P.SUPERVISOR,auth['outer_stop']-time.time(),'15','15','384M',
             ['/usr/bin/python3',str(__file__),'supervise'],'supervisor')
        print(json.dumps(actual,indent=2))


def scientific(mode):
    spec=importlib.util.spec_from_file_location('t792_corrected_frozen_loop',P.HERE/'run.py')
    L=importlib.util.module_from_spec(spec);spec.loader.exec_module(L)
    auth=P.read(P.DOC/'AUTHORIZATION.json')
    assert P.UNITS[mode] in Path('/proc/self/cgroup').read_text().splitlines()[-1].split('/')
    P.save(P.DOC/f'{mode}_import_ready.json',dict(epoch=time.time(),pid=os.getpid(),models_loaded=False,physics=0))
    clock_path=P.DOC/f'{mode}_clock.json'
    while P.read(clock_path)['started'] is None:
        assert time.time()<auth['outer_stop'];time.sleep(.05)
    clock=R.B.WorkClock(clock_path,auth['outer_stop'])
    L.time=L.Native.time=clock
    def forbidden(*args,**kwargs):raise RuntimeError('No learning in T792')
    L.L.torch.Tensor.backward=L.L.torch.autograd.grad=L.L.torch.optim.Adam.step=forbidden
    with (P.RUNS/'.stage_writer.lock').open('a+b') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if mode=='main':P.OUT.mkdir()
        P.save(P.OUT/f'{mode}_start.json',dict(epoch=time.time(),pid=os.getpid()))
        try:run(L,mode,auth)
        except BaseException:
            (P.OUT/f'{mode}_failure.txt').write_text(traceback.format_exc());raise


def run(L,mode,auth):
    import numpy as np
    s=P.inputs();main=mode=='main';end=150. if main else 20.
    old,current=L.L.make_actor(),L.L.make_actor()
    cp=L.L.torch.load(P.checked(s['candidate']),map_location='cpu',weights_only=False)
    L.L.set_adapters(current,cp['adapters'])
    assert current.phash()==cp['policy_hash'] and old.phash()==s['t501_behavior_policy_hash']
    baseline=[]
    for row in s['seeds']:
        a=L.load(P.checked(row['original']))
        baseline.append(L.verify(old,L.compact(a),row['seed'],s,end))
    job=dict(s['job'],exact_snapshot=str(P.checked(s['reset_snapshot'])),initial_contract=s['initial_contract'])
    c=dict(tasks={P.TASK:dict(job=job)})
    L.C.OUT=L.C.DOC=P.OUT;L.C.requests=lambda:[(P.TASK,None)]
    rows=[dict(seed=s['seeds'][0]['seed'],old_terminal=s['seeds'][0]['old_terminal'],old_safe=False,current=None)]
    data={};started=False;extra=None;extra_kind=None
    try:
        if main:
            P.save(P.OUT/'INPUT_CONTRACT.json',c)
            L.Native.start(0,end);started=True
            assert L.Native.collect(0,cp['adapters'],True)=='ZERO_STEP_PASS'
            assert L.time.time()<30,'Unchanged 30s active preflight exhausted'
            P.save(P.OUT/'PREFLIGHT.json',dict(state='PASS',physics=0,optimizer=0,baseline=baseline,
                  seed0_prior_physics=19016,remaining_seeds=[1,2,3],excluded='dev_task6_00'))
        else:
            assert P.read(P.OUT/'PREFLIGHT.json')['state']=='PASS'
            assert P.read(P.OUT/'INPUT_CONTRACT.json')==c
        for i in (1,2,3):
            a=L.collect(i,s['seeds'][i]['seed'],cp['adapters'],end) if main else L.load(P.OUT/f'episode_{i:02d}.npz')
            data[i]=a;v=L.verify(current,a,s['seeds'][i]['seed'],s,end)
            rows.append(dict(seed=s['seeds'][i]['seed'],old_terminal=s['seeds'][i]['old_terminal'],
                 old_safe=baseline[i]['safe'],current=v,sha256=P.sha((P.OUT/f'episode_{i:02d}.npz').read_bytes())))
        losses=[i for i in (1,3) if not rows[i]['current']['safe']]
        target=losses[0] if losses else 0
        extra_kind='FIRST_OLD_SUCCESS_LOSS_REPLAY' if losses else 'EXACT_PRODUCER_RECORD_RECOVERY'
        a=L.collect(4,s['seeds'][target]['seed'],cp['adapters'],end) if main else L.load(P.OUT/'episode_04.npz')
        v=L.verify(current,a,s['seeds'][target]['seed'],s,end)
        if target:
            exact=a.keys()==data[target].keys() and all(L.same(a[k],data[target][k]) for k in a)
        else:
            assert P.sha(PARTIAL.read_bytes())==auth['partial']['sha256']
            partial=L.load(PARTIAL)
            exact=(L.same(partial['states'],a['states']) and L.same(partial['actions'],a['actions'])
                   and L.same(partial['hold_sha256'],a['hold_sha256']) and L.same(partial['integration'],a['final'])
                   and int(partial['steps'])==v['physics'])
            rows[0]=dict(rows[0],current=v,sha256=P.sha((P.OUT/'episode_04.npz').read_bytes()),
                         original_partial_bitwise=exact,record_recovered_by_charged_physical_replay=True)
        assert exact,'Sole replay did not match existing original evidence'
        extra=dict(kind=extra_kind,target_seed=s['seeds'][target]['seed'],exact=exact,physics=v['physics'])
    finally:
        if started:assert L.Native.close()==os.getpid()
    physics=sum(rows[i]['current']['physics'] for i in (1,2,3))+extra['physics']
    assert physics+19016<=116670 and len(list(P.OUT.glob('episode_*.npz')))==4
    outcome=dict(task=P.TASK,paired=rows,lost=len(losses),loss_indices=losses,
        gained=sum(not r['old_safe'] and r['current']['safe'] for r in rows if r['current'] is not None),
        gain_missing_seeds=[0] if losses else [],complete_four_pairs=not losses,
        confirmed_first_loss=s['seeds'][losses[0]]['seed'] if losses else None,
        replay=extra,native_this_continuation=4,native_cumulative=5,
        physics_this_continuation=physics,physics_cumulative=physics+19016,
        commands_this_continuation=7,commands_cumulative=14,
        optimizer=0,backward=0,audit_new_physics=0,heldout_used=False)
    if not main:assert P.read(P.OUT/'main.json')==outcome
    P.save(P.OUT/f'{mode}.json',outcome)


def supervise():
    auth=P.read(P.DOC/'AUTHORIZATION.json');error=None
    assert P.read(P.DOC/'SOURCE_LOCK.json')==R.locked_sources()
    try:
        R.await_stable(auth);R.phase('main',auth);R.phase('audit',auth)
        assert P.read(P.OUT/'main.json')==P.read(P.OUT/'audit.json')
    except Exception:error=traceback.format_exc()
    R.Parent.exited(P.UNITS.values())
    data=P.read(P.OUT/'main.json') if (P.OUT/'main.json').exists() else None
    P.save(P.DOC/'RESULTS.json',dict(state='VERIFIED' if error is None else 'PARTIAL',error=error,
          result=data,independent_audit=error is None,all_old_failures_preserved=True))
    lines=['# T792 剩余固定对照与记录恢复','', '独立审计通过。' if error is None else '独立审计未完成。','']
    if data:
        lines+=['| 种子尾号 | T501 | T786 | 物理步 |','|---|---|---|---:|']
        for r in data['paired']:
            v=r['current'];term='MISSING' if v is None else 'SAFE_GOAL' if v['safe'] else 'COLLISION' if v['collision'] else 'TIMEOUT'
            lines.append(f"| {r['seed'][-1]} | {r['old_terminal']} | {term} | {v['physics'] if v else 'MISSING'} |")
        lines+=['',f"旧成功丢失{data['lost']}，获得{data['gained']}，完整四对{data['complete_four_pairs']}。",
                f"累计5次原生、{data['physics_cumulative']}物理步（含原19016记录错误及收费重放），0训练。",
                f"唯一复现用途：{data['replay']['kind']}；逐位一致={data['replay']['exact']}。"]
    lines+=['','dev_task6_00未触碰，无自动下一轮。单起点按历史成败选定的噪声对照，不作为泛化或算法创新证明。']
    (P.DOC/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    R.Parent.publish('Record completed T792 paired conditions and independent causal audit',R.PATHS)
    backed=False
    try:
        if P.OUT.exists():
            assert sum(R.Parent.Night.used(p) for p in (R.BASE_OUT,PARTIAL.parent,P.OUT))<=P.LIMIT
            R.phase('sync',auth);P.save(P.DOC/'EVIDENCE_REMOTE_RECEIPT.json',R.Parent.validate_backup());backed=True
    except Exception:P.save(P.DOC/'BACKUP_FAILURE.json',dict(error=traceback.format_exc(),originals_deleted=0))
    R.Parent.exited(P.UNITS.values())
    P.save(P.DOC/'POST_FINALIZER_CHECK.json',dict(audit_pass=error is None,backup_complete=backed,
           units={u:R.Parent.show(u) for u in P.UNITS.values()},originals_deleted=0,heldout_used=False))
    R.Parent.publish('Publish T792 continuation full evidence readback and final receipts',R.PATHS)


def transport():
    import transport as A
    A.C.DOC,A.C.OUT,A.C.IDENTIFIER=P.DOC,P.OUT,'t792-continuation002';A.C.exited=R.Parent.exited;A.main()


if __name__=='__main__':
    {'launch':launch,'supervise':supervise,'main':lambda:scientific('main'),
     'audit':lambda:scientific('audit'),'transport':transport}[sys.argv[1]]()

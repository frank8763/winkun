"""Fixed 12-run C/F/S evaluation of already audited frozen candidates."""
from pathlib import Path
import fcntl
import hashlib
import json
import os
import signal
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[3]
DOC=ROOT/'stage/docs/closeout_20261202/cfs_closed_loop'
OUT_ROOT=ROOT/'stage/runs/t792_cfs_closed_loop'
OUT=OUT_ROOT/'execution'
PRIOR=ROOT/'stage/runs/t792_cfs_saved_history_qualification'
LOCK=ROOT/'stage/docs/day_20261201/t792/CONSTRAINED_PPO_NEXT_LOCK.json'
TASKS=('dev_task6_21','hold_task6_06','t502_field_sector2_offset1','t502_field_sector5_offset1')
ARMS=('C','F','S')
SLOTS={23334:448*1024,34697:576*1024}
READS=set()
import resource_isolation as Resources

def read(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
    with Path(p).open('x') as f:
        json.dump(v,f,indent=2,ensure_ascii=False,allow_nan=False); f.write('\n')

def guard_files(event,args):
    if event!='open' or not isinstance(args[0],(str,bytes)): return
    p=Path(os.fsdecode(args[0])).absolute()
    if not p.is_relative_to(ROOT/'stage/runs'): return
    assert 'dev_task6_00' not in str(p) and 'dev_task6_23' not in str(p), 'Sealed task'
    if args[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC):
        assert p.is_relative_to(OUT) or p==ROOT/'stage/runs/.stage_writer.lock', ('Historical write',str(p))
    elif not p.is_relative_to(OUT): READS.add(p)

def storage():
    def size(path):
        return sum(p.stat().st_size for p in path.rglob('*') if p.is_file())
    ours=size(OUT_ROOT); total=size(ROOT/'stage/runs'); auth=read(DOC/'AUTHORIZATION.json')
    assert ours<=auth['own_bytes'] and total<=10737418240
    assert total+max(0,auth['own_bytes']-ours)+134217728<=10721479884
    free=os.statvfs(ROOT); assert free.f_bavail*free.f_frsize>=40*1024**3
    return dict(runs_bytes=total,own_bytes=ours,free_bytes=free.f_bavail*free.f_frsize)

def main(mode):
    start=time.monotonic(); stop=float(os.environ['STAGE_ACTION_STOP'])
    def deadline(*args):
        if args or time.time()>=stop: raise TimeoutError('Fixed action deadline')
    signal.signal(signal.SIGTERM,deadline); signal.signal(signal.SIGINT,deadline)
    sys.addaudithook(guard_files)
    sys.path.insert(0,str(ROOT/'stage/experiments/t792_paired_noise'))
    import constrained_ppo_preflight as Q
    E=Q.engine; logic=E.original.R.load_logic(); L=logic.L
    E.affinity(14)
    original_check=E.runner.confirm_threads
    def check(narrow=False):
        Resources.require_available()
        return original_check(narrow=narrow)
    E.runner.confirm_threads=check
    check()
    E.panel.OUT=OUT; logic.C.OUT=OUT; logic.C.DOC=DOC
    assert E.panel.collect.__globals__['OUT']==logic.C.OUT==OUT
    def forbidden(*a,**k): raise AssertionError('Frozen evaluation forbids updates')
    L.torch.Tensor.backward=L.torch.optim.Adam.step=forbidden
    for n,h in read(DOC/'SOURCE_LOCK.json').items(): assert sha(ROOT/n)==h,n
    expected=read(PRIOR/'frozen.json')['core']['candidates']; actors={}
    for arm in ARMS:
        p=PRIOR/f'{arm}.pt'; state=L.torch.load(p,map_location='cpu',weights_only=False)
        assert sha(p)==expected[arm]['file_sha256'] and L.M.digest(state)==expected[arm]['state_sha256']
        actor=L.make_actor().requires_grad_(False); L.set_adapters(actor,state['adapters'])
        assert actor.phash()==expected[arm]['policy_sha256']==read(LOCK)['policies'][arm]['expected_policy_sha256']
        actors[arm]=actor
    jobs=E.panel.contract(); assert tuple(jobs['tasks'])==TASKS
    for task,item in jobs['tasks'].items():
        entry=read(LOCK)['task_inputs'][task]
        assert item['job']['initial_contract']==entry['initial']
        assert item['job']['case']['step_cap']==entry['step_cap']
    identity=dict(pid=os.getpid(),startticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19],
                  cgroup=Path('/proc/self/cgroup').read_text(),cpus=sorted(os.sched_getaffinity(0)))
    save(DOC/f'{mode}_recovery_identity.json',identity)
    if mode=='preflight':
        logic.Native.start=forbidden
        capacity=E.original.capacity(logic)
        fixture={'fixture':logic.np.array([0],dtype='i8'),'record_origin':logic.np.asarray('ZERO_PHYSICS_WRITE_PROBE')}
        path=OUT/'write_probe.npz'; logic.recording.persist(path,fixture,limit=4096)
        assert all(logic.same(v,logic.load(path)[k]) for k,v in fixture.items())
        try: logic.recording.persist(path,fixture,limit=4096)
        except FileExistsError: pass
        else: raise AssertionError('Exclusive-write protection missing')
        save(DOC/'INPUT_CONTRACT.json',jobs)
        save(DOC/'PREFLIGHT.json',dict(state='PASS',capacity={k:capacity[k] for k in ('23334','34697')},
            candidates=expected,storage=storage(),elapsed_s=time.monotonic()-start,native=0,optimizer=0))
        return
    assert jobs==read(DOC/'INPUT_CONTRACT.json')
    assert mode in ('main','audit') and read(DOC/'PREFLIGHT.json')['state']=='PASS'
    assert time.time()<stop
    before={str(p.relative_to(ROOT)):sha(p) for p in sorted(READS) if p.is_file()}
    rows=[]; started=False; calls=0; resets=[]
    writer=None
    if mode=='main':
        iso=read(DOC/'ISOLATION.json'); assert iso['elapsed_s']>=30 and time.time()-iso['completed_epoch']<60
        writer=(ROOT/'stage/runs/.stage_writer.lock').open('a'); fcntl.flock(writer,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not list(OUT.glob('episode_*.npz')) and not (OUT/'worker0').exists()
        # Exercise the actual persistence route in this fresh native process.
        logic.recording.persist(OUT/'main_write_probe.npz',{'zero_physics_fixture':logic.np.int64(0)},limit=4096)
        save(OUT/'command_01.json',dict(command='Native.start',epoch=time.time())); calls+=1
        import frozen_native_setup
        save(OUT/'NATIVE_CONFIGURATION.json',frozen_native_setup.install(logic))
        logic.Native.start(0,stop); started=True
        save(OUT/'worker_identity.json',dict(identity,actual_pid=os.getpid(),threads=E.runner.confirm_threads(narrow=True)))
    try:
        if mode=='main':
            for task in TASKS:
                deadline(); E.runner.confirm_threads()
                save(OUT/f'command_{calls+1:02d}.json',dict(command='zero_reset',task=task,epoch=time.time())); calls+=1
                assert E.panel.collect(logic,actors['C'],task,jobs['tasks'][task]['job'],0,stop,cancel=True,
                    check_resources=E.runner.confirm_threads)=='ZERO_STEP_PASS'
                resets.append(dict(task=task,state='ZERO_STEP_PASS'))
            save(OUT/'RESET_PREFLIGHT.json',resets)
        else:
            assert read(OUT/'RESET_PREFLIGHT.json')==[dict(task=t,state='ZERO_STEP_PASS') for t in TASKS]
        for arm in ARMS:
            for task in TASKS:
                deadline(); E.runner.confirm_threads()
                i=len(rows); job=jobs['tasks'][task]['job']; slot=SLOTS[job['case']['step_cap']]
                if mode=='main':
                    storage()
                    save(OUT/f'command_{calls+1:02d}.json',dict(command='collect',arm=arm,task=task,index=i,epoch=time.time())); calls+=1
                    E.panel.collect(logic,actors[arm],task,job,i,stop,check_resources=E.runner.confirm_threads,record_slot=slot)
                result=E.panel.read_episode(logic,actors[arm],OUT/f'episode_{i:02d}.npz',task,job,record_slot=slot)
                row=dict(result,arm=arm,policy_sha256=actors[arm].phash()); rows.append(row)
                if mode=='main': save(OUT/f'progress_{i+1:02d}.json',dict(row=row,completed=len(rows),epoch=time.time()))
                print(json.dumps(dict(arm=arm,task=task,safe=row['safe'],physics=row['physics'])),flush=True)
    finally:
        if started:
            save(OUT/f'command_{calls+1:02d}.json',dict(command='Native.close',epoch=time.time())); calls+=1
            logic.Native.close()
    assert len(rows)==len(list(OUT.glob('episode_*.npz')))==12
    assert sum(r['physics'] for r in rows)<=348186
    if mode=='main': assert calls==18
    arms={}
    for arm in ARMS:
        r=[x for x in rows if x['arm']==arm]
        arms[arm]=dict(old_losses=[x['task'] for x in r[:2] if not x['safe']],old_safe=sum(x['safe'] for x in r[:2]),
            recent_safe=sum(x['safe'] for x in r[2:]),collisions=sum(x['collision'] for x in r),boundaries=sum(x['boundary'] for x in r))
    core=dict(rows=rows,arms=arms,native=12,physics=sum(r['physics'] for r in rows),commands=18,optimizer=0)
    if mode=='audit': assert core==read(OUT/'main.json')['core']
    for n,h in before.items(): assert sha(ROOT/n)==h,n
    save(OUT/f'{mode}.json',dict(state='PASS',core=core,input_sha256=before,storage=storage(),elapsed_s=time.monotonic()-start))

if __name__=='__main__':
    try: main(sys.argv[1])
    except BaseException:
        save(OUT/f'{sys.argv[1]}_failure_{time.time_ns()}.json',dict(traceback=traceback.format_exc(),epoch=time.time()))
        raise

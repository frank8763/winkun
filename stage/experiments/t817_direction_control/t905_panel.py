"""T905. Reuse signed Stage constructors and the audited mixed-environment harness."""
from pathlib import Path
from unittest.mock import patch
from contextlib import ExitStack
import fcntl, hashlib, os, sys, time
import numpy as np
import t904_policy_equivalence as eq
from t904_policy_equivalence import base, leases, fixed, core, loader, side

read, write = base.read, base.dump
ENTRY = Path(__file__).resolve()
PROTOCOL = base.DOC / 'T905_PROTOCOL.md'
DESIGN = base.DOC / 'T905_DESIGN.json'
ZERO = fixed.RUNS / 't904_reverse_native_zero'
ZA = base.DOC / 'T904_NATIVE_ZERO_AUTHORIZATION.json'
COLD = fixed.RUNS / 't904_policy_equivalence_cold'
OLD = fixed.RUNS / 't904_execution_reconciliation'
PRE = fixed.RUNS / 't905_preflight'
NAMES = [f't905_reverse_s{i:02d}_{g}' for i in range(8) for g in ('main','constants')]
ENVS = ('static','dynamic')
CAP = 83766
BALANCE = 5947386
ORIGINAL = base.window.configuration
assert __debug__ and sys.flags.optimize == 0

def task(i):
    return 't904_reverse_' + loader.t.task(i)

def jobs(i):
    arms = eq.ARMS[:3] if i % 2 == 0 else eq.ARMS[3:]
    return [dict(task=task(i//2), arm=a, environment=e, seed=None, limit=CAP)
            for a in arms for e in ENVS]

def check_receipt(p):
    d = read(p)
    assert d['state']=='LOCAL_SHA256_READBACK_PASS' and d['members']
    for m in d['members']:
        f = fixed.ROOT/m['path']
        assert f.stat().st_size==m['bytes'] and fixed.sha(f)==m['sha256'],f

def receipt(files, out):
    rows = [dict(path=base.pin(f),bytes=f.stat().st_size,sha256=fixed.sha(f)) for f in files]
    write(out,dict(state='LOCAL_SHA256_READBACK_PASS',members=rows,bytes=sum(m['bytes'] for m in rows),remote_readback=False))
    check_receipt(out)

def schedule(d):
    assert d['order']==NAMES and list(d['blocks'])==NAMES
    assert len({(j['task'],j['arm'],j['environment']) for b in d['blocks'].values() for j in b})==80
    assert all(d['blocks'][n]==jobs(i) for i,n in enumerate(NAMES))
    assert len(set(d['policies'].values()))==5
    orig = read(ZA)['cards']
    assert set(orig)==set(d['cards'])=={task(i) for i in range(8)}
    for k,c in d['cards'].items():
        assert c==dict(orig[k],reset=read(ZERO/'main/RESULT.json')['checks'][k]['identity'],windows=[])
        assert c['reset']['native_steps']==0 and c['job']['id']==k
        assert c['motion']['id']==c['source_task'] and c['motion']['cap']==CAP

def prepare():
    assert not DESIGN.exists() and not PRE.exists()
    assert not any((base.BASE/n).exists() or fixed.authorization(n).exists() for n in NAMES)
    z=read(ZERO/'CHECKED_RESULTS.json')
    assert z['state']=='NATIVE_ZERO_PASS' and z['eligible']==8 and z['authorization_sha256']==fixed.sha(ZA)
    assert z['local_readback_sha256']==fixed.sha(ZERO/'LOCAL_READBACK.json')
    for f in (ZERO,COLD,OLD):check_receipt(f/'LOCAL_READBACK.json')
    assert read(OLD/'AUDIT.json')['archived_physics']==753894
    acc=read(OLD/'ACCOUNTING.json')
    assert acc['remaining_physics_ceiling']==BALANCE and acc['valid_scientific_episodes']==0
    assert all(r['exited'] for r in acc['runs'])
    hist=read(eq.OUT/'main.json')
    assert fixed.sha(eq.OUT/'main.json')==fixed.sha(COLD/'main.json')=='35137d36f349b878f0c12ea2ed909f458bebfd9e58536569d45e210972435f50'
    assert hist['script_sha256']==fixed.sha(Path(eq.__file__)) and hist['decisions']==35125
    policies=dict(parent=read(side.parent.DESIGN)['policy'],initial=read(side.DESIGN)['policy'],**read(loader.DESIGN)['policies'])
    pins={}
    for source in (loader.DESIGN,ZA):
        leases.verify_inputs(read(source))
        pins.update(read(source)['inputs'])
    files=[ENTRY,PROTOCOL,ZA,loader.DESIGN,loader.ENTRY,core.PARENT,Path(eq.__file__),eq.OUT/'main.json',
           eq.OUT/'bad_main.json',COLD/'main.json',COLD/'AUDIT.json',OLD/'ACCOUNTING.json',OLD/'AUDIT.json',
           ZERO/'CHECKED_RESULTS.json',ZERO/'main/RESULT.json',ZERO/'audit/RESULT.json',
           *(p/'LOCAL_READBACK.json' for p in (ZERO,COLD,OLD))]
    for f in files:pins[base.pin(f)]=fixed.sha(f)
    for r in hist['rows']:
        assert r['expected_policy']==r['policy']==policies[r['arm']] and r['first_mismatch'] is None
        pins[r['trace']]=r['trace_sha256']
    cards=read(ZA)['cards']
    for k,c in cards.items():
        a,b=[read(ZERO/role/'RESULT.json')['checks'][k] for role in ('main','audit')]
        assert a['identity']==b['identity'] and a['motion']==b['motion']==c['motion']
        c.update(reset=a['identity'],windows=[])
    d=dict(inputs=pins,cards=cards,roots={},policies=policies,order=NAMES,blocks={n:jobs(i) for i,n in enumerate(NAMES)},
           previous=753894,remaining=BALANCE,training=0,preflight_physics=0)
    schedule(d)
    leases.verify_inputs(d)
    write(DESIGN,d)
    PRE.mkdir()
    print('registered preflight',len(pins),flush=True)

def configuration(name):
    panel,rows=ORIGINAL(name)
    cards=read(ZA)['cards']
    out=[]
    for row in rows:
        k='t904_reverse_'+row['id']
        if k in cards:
            assert row['motion']==cards[k]['motion']
            out.append(dict(row,id=k))
    return panel,out

def proof(j,d):
    arm=j['arm']
    rec=next(r for r in read(eq.OUT/'main.json')['rows'] if r['arm']==arm and r['environment']==j['environment']
             and task(r['sector'])==j['task'])
    assert rec['policy']==d['policies'][arm]
    p=fixed.ROOT/rec['trace']
    assert fixed.sha(p)==rec['trace_sha256']
    return rec,p

def model(L,j,full=False):
    assert not full
    d=read(DESIGN)
    r,p=proof(j,d)
    q=eq.restored_model(L,j['arm'])
    assert q.phash()==r['policy']
    base.set_stream(q,None)
    with np.load(p) as z,L.torch.no_grad():
        a=q.step(L.torch.from_numpy(z['states'][:1]),None)[0][0].numpy()
        base.equal(a,z['actions'][0])
        base.equal(q.tape[-1]['locations'],z['location'][0])
        base.equal(q.tape[-1]['raw_actions'],z['raw'][0])
    base.set_stream(q,None)
    if sys.argv[1]=='worker' and len(sys.argv)>3:
        n,slot=sys.argv[2],int(sys.argv[3])
        assert d['blocks'][n][slot-8]==j
        write(base.BASE/n/f'PROOF_{slot}.json',dict(policy=q.phash(),spec=j,trace=r['trace_sha256'],pid=os.getpid()))
    return (q,)

def row_id(n,i,j):
    return f"{n}_{i}_{j['task']}"

def validate(j,reset,pr,d,pid):
    assert reset==d['cards'][j['task']]['reset'] and reset['native_steps']==0
    assert pr==dict(policy=d['policies'][j['arm']],spec=j,trace=proof(j,d)[0]['trace_sha256'],pid=pid)

def paired(n):
    folder=base.BASE/n
    d=read(DESIGN)
    cfg=read(fixed.authorization(n))
    assert cfg['row_ids']==[row_id(n,i,j) for i,j in enumerate(d['blocks'][n])]
    for i,j in enumerate(d['blocks'][n]):
        r=read(folder/f'READY_{8+i}.json')
        validate(j,r['resets'][str(i)],read(folder/f'PROOF_{8+i}.json'),d,r['pid'])

def budget(used,worst):
    assert 0<=used and used+worst<=BALANCE,'insufficient worst-case budget'

def complete(a,p,b):
    assert p['state']=='COMPLETE' and a['state']=='AUDIT_PASS' and not a['audit_physics'] and a['update'] is None
    assert len(a['rows'])==len(b)==p['native_attempts']==p['completed']
    assert sum(r['steps'] for r in a['rows'])==a['physics']==p['steps_recorded']
    for r,j in zip(a['rows'],b,strict=True):
        assert all(r[k]==j[k] for k in ('task','arm','environment','seed'))
        assert 0<r['steps']<=CAP and r['outcome'] in ('arrival','collision','timeout','boundary')

def check(n):
    run=base.BASE/n
    a,p=side.checked(run)
    d=read(DESIGN)
    b=d['blocks'][n]
    paired(n)
    complete(a,p,b)
    cfg=read(fixed.authorization(n))
    leases.verify_inputs(cfg)
    assert sum(f.stat().st_size for f in run.rglob('*') if f.is_file())<=cfg['own_bytes']
    for i,(r,j) in enumerate(zip(a['rows'],b,strict=True)):
        assert read(run/f'ATTEMPT_{i:02d}.json')==dict(id=cfg['row_ids'][i],spec=j,policy=d['policies'][j['arm']])
        assert r['policy']==d['policies'][j['arm']]
    return a

def consumed():
    return {read(f)['id'] for pat in ('t904_reverse_*','t905_reverse_*') for f in base.BASE.glob(pat+'/ATTEMPT_*.json')}

def setup():
    # Do not replace any of the original policy constructors.
    core.NAMES=NAMES
    core.configure()
    base.ENTRY=leases.ENTRY=ENTRY
    base.DESIGN=DESIGN
    fixed.consumed_attempts=consumed
    base.window.configuration=configuration
    leases.checked_mask=side.recovery.mask_snapshot

def guard():
    assert os.sched_getaffinity(0)=={14} and 14 in leases.resource_sample()[0]

def preflight(role):
    import copy
    guard()
    start=time.monotonic()
    d=read(DESIGN)
    leases.verify_inputs(d)
    schedule(d)
    assert not (PRE/(role+'.json')).exists()
    rows=[r for b in base.window.BLOCKS for r in configuration(b)[1]]
    assert len(rows)==8 and {r['id']:r['motion'] for r in rows}=={k:c['motion'] for k,c in d['cards'].items()}
    sys.path.insert(0,str(ENTRY.parent.parent/'t786_ppo_retention_baseline'))
    import t786_learner as L
    guard()
    seen=[]
    def reject(label,fn,*args):
        try:fn(*args)
        except (AssertionError,ValueError,KeyError):seen.append(label)
        else:raise RuntimeError(label)
    for key in ('missing','duplicate','clock'):
        v=copy.deepcopy(d)
        b=v['blocks'][NAMES[0]]
        if key=='missing':b.pop()
        elif key=='duplicate':b[0]=b[1]
        else:v['cards'][task(0)]['motion']['window_start']+=1
        reject(key,schedule,v)
    j=jobs(0)[0]
    reset=d['cards'][task(0)]['reset']
    token=dict(policy=d['policies']['parent'],trace=proof(j,d)[0]['trace_sha256'],spec=j,pid=1)
    validate(j,reset,token,d,1)
    reject('forward',validate,j,read(side.DESIGN)['cards'][loader.t.task(0)]['reset'],token,d,1)
    reject('bad_v10',validate,j,reset,dict(token,policy=read(eq.OUT/'bad_main.json')['rows'][0]['policy']),d,1)
    reject('wrong_arm',validate,j,reset,dict(token,policy=d['policies']['initial']),d,1)
    reject('stale',leases.verify_inputs,dict(inputs={base.pin(ENTRY):'0'*64}))
    reject('over_budget',budget,BALANCE-1,4*CAP)
    reject('failed_audit',complete,dict(state='FAILED'),dict(state='COMPLETE'),jobs(0))
    with patch.object(fixed,'sha',return_value='corrupt'):reject('bad_receipt',check_receipt,COLD/'LOCAL_READBACK.json')
    with patch.object(leases,'supervise',return_value=1):
        try:supervise(NAMES[0])
        except SystemExit as e:assert e.code==1;seen.append('exit_status')
        else:raise AssertionError()
    mixed=[]
    mode='worker' if role=='main' else 'audit'
    with patch.object(sys,'argv',[str(ENTRY),mode]),L.torch.no_grad():
        for i,n in enumerate(NAMES):
            guard()
            for j in jobs(i):
                q,=model(L,j)
                if i==0 and j['arm']=='parent':
                    r,f=proof(j,d)
                    idx=int(f.parents[1].name[5:])
                    folder=f.parents[2]
                    original=read(folder/f'ATTEMPT_{idx:02d}.json')['spec']
                    ready=read(folder/f'READY_{8+idx}.json')['resets'][str(idx)]
                    account=read(folder/f'DONE_{idx:02d}.json')['episodes'][0]
                    prior=read(side.DESIGN)
                    prior['cards'][original['task']]['windows']=[]
                    with patch.object(base.window,'configuration',ORIGINAL):
                        row=core.trial.evaluation_review(L,q,original,f.parent,account,ready,n,prior,None,guard)
                    assert row['environment']==j['environment'] and row['policy']==r['policy']
                    mixed.append(row)
    assert len(mixed)==2 and len(seen)==11 and time.monotonic()-start<240
    result=dict(state='PASS',design=fixed.sha(DESIGN),rejected=seen,first_packets=80,mixed=mixed,physics=0,optimizer=0)
    write(PRE/(role+'.json'),result)
    if role=='audit':
        assert result==read(PRE/'main.json')
        receipt([DESIGN,ENTRY,PROTOCOL,PRE/'main.json',PRE/'audit.json'],PRE/'LOCAL_READBACK.json')
    print(role,'PASS',seen,flush=True)

def supervise(n):
    sys.exit(leases.supervise(n))

def execute():
    guard()
    d=read(DESIGN)
    schedule(d)
    check_receipt(PRE/'LOCAL_READBACK.json')
    assert read(PRE/'main.json')==read(PRE/'audit.json') and read(PRE/'audit.json')['state']=='PASS'
    used=0
    for i,n in enumerate(NAMES):
        guard()
        budget(used,len(jobs(i))*CAP)
        assert not (base.BASE/n).exists() and not fixed.authorization(n).exists()
        assert len(leases.resource_sample()[0])>=len(jobs(i))+1
        deps=[PRE/'LOCAL_READBACK.json',PRE/'audit.json',PRE/'main.json']
        if i:deps.append(fixed.authorization(NAMES[i-1]))
        original_dump=base.dump
        def bind_registration(path,cfg):
            assert path==fixed.authorization(n)
            cfg['inputs'].update({base.pin(f):fixed.sha(f) for f in deps})
            cfg.update(previous_invalid_steps=753894,previous_valid_steps=used,remaining=BALANCE-used,optimizer_updates=0)
            leases.verify_inputs(cfg)
            original_dump(path,cfg)
        with patch.object(base,'dump',bind_registration):base.register(n)
        # Registration already includes design and previous signed closeout.
        cfg=read(fixed.authorization(n))
        assert cfg['row_ids']==[row_id(n,z,j) for z,j in enumerate(jobs(i))]
        assert set(cfg['row_ids']).isdisjoint(consumed())
        assert cfg['max_physics']==len(jobs(i))*CAP
        base.execute(n)
        a=check(n)
        used+=a['physics']
        print(n,used,'remaining',BALANCE-used,[r['outcome'] for r in a['rows']],flush=True)

def main():
    mode,*args=sys.argv[1:]
    setup()
    if mode in ('prepare','main','audit_pre'):
        with (fixed.RUNS/'.stage_writer.lock').open('a+b') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            guard()
            if mode=='prepare':return prepare()
            return preflight('main' if mode=='main' else 'audit')
    if mode=='execute':return execute()
    n=args[0]
    assert n in NAMES
    check_receipt(PRE/'LOCAL_READBACK.json')
    assert read(PRE/'audit.json')['design']==fixed.sha(DESIGN)
    d=read(DESIGN)
    cfg=read(fixed.authorization(n))
    assert d['blocks'][n]==jobs(NAMES.index(n))
    assert cfg['row_ids']==[row_id(n,i,j) for i,j in enumerate(d['blocks'][n])]
    if mode=='supervise':
        used=sum(read(base.BASE/prev/'AUDIT.json')['physics'] for prev in NAMES[:NAMES.index(n)])
        assert used==cfg['previous_valid_steps'] and cfg['remaining']==BALANCE-used
        budget(used,cfg['max_physics'])
        original=fixed.base.write
        def checked_write(path,data):
            if path.name=='GO.json':
                assert data['tasks']==cfg['row_ids']
                paired(n)
            original(path,data)
        with patch.object(fixed.base,'write',checked_write):supervise(n)
    base.model=model
    base.source_model=lambda name,job:job
    if mode=='worker':
        slot,cpu,end=args[1:]
        j=d['blocks'][n][int(slot)-8]
        with patch.object(base,'DYNAMIC',[n] if j['environment']=='dynamic' else []):
            base.worker(n,int(slot),int(cpu),float(end))
    elif mode=='audit':
        paired(n)
        with patch.object(base,'review_episode',core.trial.evaluation_review):base.audit(n,int(args[1]))
    else:raise ValueError(mode)

if __name__=='__main__':main()

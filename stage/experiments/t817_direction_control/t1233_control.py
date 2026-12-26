"""Exclusive one-shot supervisor for T1233. Does not launch any learner."""
from t1178_control import *
import numpy as np
from t1233_worker import O,F,W,M,HASH,old
from t1202_control import same
P=D/'T1233_VISIBLE_BOUNDARY_PROTOCOL.md'
CODE=E/'t1233_worker.py'
PRIOR='b19c0bb0ad22a0350b1232d4e6f3ad525b11cba084ba88a4696c825821d44f4e'
CPUS=(8,9,10,11,12,13,15)
def partition():
    need=dict(TRAIN=8,CALIBRATION=20,DEVELOPMENT=64,HOLDOUT=8)
    groups={k:[] for k in need}
    for j in range(3000):
        f=f'T1233-F{j:04d}'
        v=int.from_bytes(hashlib.sha256(('T1091-R1-layout-split-v1|'+f).encode()).digest(),'big')%100
        k=['TRAIN','CALIBRATION','DEVELOPMENT','HOLDOUT'][sum(v>=x for x in (60,75,85))]
        assert k==old.x.partition(f)
        if len(groups[k])<need[k]:groups[k].append(f)
        if all(len(groups[s])==need[s] for s in need):break
    assert {s:len(a) for s,a in groups.items()}==need
    cards={'CAL':{},'DEV':{}}
    for split,names in groups.items():
        if split=='HOLDOUT':continue
        for j,f in enumerate(names):
            num=int(f[-4:]);u=np.random.default_rng([1233,num]).uniform
            a,b=u(-3.61,-1.32),u(-1.77,1.41)
            s=(-1)**j;rx,w=u(-.106,-.055),u(.40,.46)
            fx,fy,front=u(.55,.61),u(1.015,1.08),u(.20,.24)
            goal=[a+u(1.675,1.81),b+s*u(-.065,.065)]
            for v in range(3):
                ry=.525+1.599*w+.08*(v==1)
                cards['DEV' if split=='DEVELOPMENT' else 'CAL'][f+'-V'+str(v)]=dict(
                    pose=[a,b,0.],goal=goal,limit=900,origin=[[a+fx,b+s*fy],[a+rx,b-s*ry],[a+2.86,b+s*1.13],[a+3.17,b-s*1.63],[a+3.72,b+s*.18]],
                    velocity=[[0.,-s*front],[0.,s*(w-.05*(v==2))],[0.,0.],[0.,0.],[0.,0.]],
                    radius=[.22,.22,.21,.21,.21],family=1233000+num,layout=f,mirror=int(s<0),speed=v,split=split,edge=False)
    assert [len(z) for z in cards.values()]==[84,192]
    return groups,cards
def pins():
    base=R/'t1232_support_contract_audit'
    assert sha(S)==PRIOR and sha(base/'RECEIPT.sha256')=='2bfb40c99ba1ca5a8f1096175c2b393f78c9afae04bcde7932621d7eae83037e'
    for f in ['RECEIPT.sha256','SHA256.txt']:
        verify({s[66:]:s[:64] for s in (base/f).read_text().splitlines()})
    reg=R/'t1097_returns/REGISTRATION.json'
    p=load(reg)['sources'];verify(p)
    p.update({rel(F):'2a6cba15558ef6bac42983497010beeb157048cff0edca6d172353e60676642b',
        rel(M):'62f3e34aaaef96a54a3de3604831f6fe1b7fd0ffc4e270c1140d0868c313e54d',
        rel(old.ACT):'19a93bc9175647a957cbfb9c0fe1397164253f5d357a76a29b531b0a2b151ae1'})
    prior=[*R.glob('t122[89]*/CAPTURE_START*.json'),*R.glob('t123[012]*/*IDENTITY.json')]
    ids=set()
    for file in prior:
        z=load(file);z=z.get('resources',z)
        if 'ticks' in z:ids.add((z['pid'],z['ticks']))
    retire(ids)
    files=[P,reg,base/'RECEIPT.sha256',base/'REPORT.md',W/'TRAIN.json',W/'INDEPENDENT.json',W/'FREEZE.json',W/'REPORT.md',
           R/'t1230_frozen_prior_actor_fusion/RESULT.json',ROOT/'run_stage.sh',*prior]
    for t in ['1091','1113','1202','1229','1231','1232']:files.extend(D.glob('T'+t+'*.md'))
    for t in ['1097','1098','1173','1176','1178','1201','1202','1233']:files.extend(E.glob('t'+t+'*.py'))
    p.update({rel(f):sha(f) for f in files})
    assert load(W/'FREEZE.json')['radius']==.059487946491457305
    assert load(R/'t1230_frozen_prior_actor_fusion/RESULT.json')['scientific']['fused_state_sha']==HASH
    verify(p)
    return p,sorted(ids)
def check():
    assert time.monotonic()<until and not (O/'STOP').exists() and sha(S)==PRIOR
    assert bytes_used(O)<768*2**20
    verify(src);return health()
def run(stage,mode):
    root=O/stage;procs=[]
    pre=check()
    print(stage,mode,'start',time.strftime('%T'),flush=True)
    try:
        for cpu in CPUS if mode=='COLLECT' else (14,):
            env=dict(os.environ,STAGE_PROCESS_CPU=str(cpu),REG_SHA=regsha,CUDA_VISIBLE_DEVICES=DEVICE if mode in ('GPU','MAIN') else '',
                     CUDA_CACHE_DISABLE='1',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
            if stage=='DEV':env['Q_SHA']=qsha
            if mode in ('AUDIT','MAIN'):env['SEAL_SHA']=sealsha
            with (root/(mode+'_'+str(cpu)+'.log')).open('xb') as log:
                p=subprocess.Popen(['taskset','-c',str(cpu),sys.executable,'-B',str(CODE),stage,mode,str(cpu)],
                                     env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                t=ticks(p.pid);assert t;procs.append((p,t,cpu))
        put(root/(mode+'_START.json'),dict(pre=pre,workers=[[p.pid,t,cpu] for p,t,cpu in procs]))
        last=0
        while any(p.poll() is None for p,t,cpu in procs):
            assert time.monotonic()<until and not (O/'STOP').exists()
            if time.monotonic()-last>1:
                isolation.require_available()
                assert bytes_used(O)<768*2**20 and shutil.disk_usage(ROOT).free>40*2**30
                assert int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])*1024>4*2**30
                others=cmd('nvidia-smi','-i',DEVICE,'--query-compute-apps=pid','--format=csv,noheader,nounits')
                assert not ({int(z) for z in others.splitlines()}-{p.pid for p,t,cpu in procs})
                last=time.monotonic()
            time.sleep(.2)
        assert all(p.wait()==0 for p,t,cpu in procs),[(p.pid,p.returncode) for p,t,cpu in procs]
        for p,t,cpu in procs:
            z=load(root/(mode+('_'+str(cpu) if mode=='COLLECT' else '')+'_ID.json'))
            assert (z['pid'],z['ticks'],z['cpu'])==(p.pid,t,[cpu])
        retire([(p.pid,t) for p,t,cpu in procs])
    finally:
        for p,t,cpu in procs:
            if p.poll() is None and ticks(p.pid)==t:p.terminate()
        for p,t,cpu in procs:
            try:p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                if ticks(p.pid)==t:p.kill()
                p.wait()
def pinfiles(files):return {rel(f):sha(f) for f in files if f.is_file()}
def stage_run(stage,expected,seen):
    global sealsha
    root=O/stage;root.mkdir();(root/'input').mkdir()
    for mode in ('AUDIT_RESET','MAIN_RESET'):run(stage,mode)
    a=load(root/'AUDIT_RESET/RESULT.json')
    assert a==load(root/'MAIN_RESET/RESULT.json') and a['physics']==0 and len(a['cards'])==expected
    run(stage,'COLLECT')
    files=sorted((root/'input').glob('*.json'));assert len(files)==expected
    stamps=[tuple(load(f)[2]) for f in files]
    assert len(set(stamps))==expected and not seen.intersection(stamps)
    seen.update(stamps)
    raw=pinfiles([*files,*root.glob('COLLECT_*/*/ticks.jsonl.gz'),*root.glob('COLLECT_*/*/decisions.jsonl')])
    assert len(raw)==3*expected
    put(root/'CAPTURE_HASHES.json',raw)
    run(stage,'COLD');cold=sha(root/'COLD.json')
    run(stage,'GPU');assert cold==sha(root/'COLD.json')
    cpu,gpu=[load(root/(mode+'.json')) for mode in ('COLD','GPU')]
    stats=same(cpu,gpu);missing=[k for k,v in cpu.items() if v[0] is None]
    pp=pinfiles([root/(s+'.json') for s in ['COLD','GPU','CAPTURE_HASHES']])
    pp.update(raw);verify(pp)
    put(root/'PREDICTION_SEAL.json',dict(time_ns=time.time_ns(),pins=pp,registration=regsha,
        comparisons=stats,unregistered_tracks=missing,rows=expected,decoded_labels=False))
    assert not missing,missing
    sealsha=sha(root/'PREDICTION_SEAL.json')
    run(stage,'AUDIT');a=sha(root/'AUDIT.json')
    run(stage,'MAIN');assert a==sha(root/'AUDIT.json')
    audit=load(root/'AUDIT.json');main=load(root/'MAIN.json')
    match=same(audit,main)
    steps=sum(f.stat().st_size for f in root.glob('COLLECT_*/steps.u8'))
    assert steps==audit['steps']<=expected*900 and len(main['truth'])==expected
    verify(pp)
    put(root/'COMPARE.json',dict(predictions=stats,score=match,audit=a,main=sha(root/'MAIN.json'),seal=sealsha,steps=steps))
    return audit
def summarize(result):
    score=result['risk'];full=score['full'];known=score['known']
    pair={}
    for j,rows in result['pairs'].items():
        rev={k:v for k,v in rows.items() if bool(v[0][0])!=bool(v[0][1])}
        pair[j]=dict(full=len(rows),reversals=len(rev),both=sum(z[3] for z in rev.values()),
                 probability_correct=sum(z[2]*(int(bool(z[0][0]))-int(bool(z[0][1])))>0 for z in rev.values()),
                 false_flip=sum(bool(z[1][0])!=bool(z[1][1]) for k,z in rows.items() if k not in rev))
    matrix=full['matrix'];events=sum(map(sum,matrix[1:]))
    d=result['points'];radius=.059487946491457305
    points=[[sum(z[j]<=radius for z in d.values()),len(d),max(z[j] for z in d.values())] for j in (0,1)]
    mm,base=score['errors_mm'],score['direct_mm']
    checks=dict(events20=events>=20,observable_both=all(z['reversals']>0 for z in pair.values()),
        rear_seen_all=sum(matrix[2])>0 and matrix[2][2]==sum(matrix[2]),zero_false_positive=sum(matrix[0][1:])==0,
        coverage=score['coverage']>=.95,wilson=score['wilson']>=.90,
        full_brier=full['brier']<=full['constant'],known_brier=known['brier']<=known['constant'],
        ece_full=full['ece']<=.05,ece_known=known['ece']<=.05,
        no_disagreement=known['disagree']==0,zero_false_permit=not score['false_permit'],
        all_point_support=all(a==b for a,b,_ in points),
        errors=all(mm[i][j]<=base[i][j] for i,j in [(1,0),(2,0),(2,1)]))
    for i,r in [(1,'front'),(2,'rear')]:
        checks['known_'+r]=known['matrix'][i][i]>=known['old'][i][i] if sum(known['matrix'][i]) else None
    import collections
    return dict(checks=checks,full_events=events,pair=pair,points=points,coverage_ci=result['coverage_ci'],
        full=full['n'],known=known['n'],censored=score['censored'],complete_cm=matrix,known_cm=known['matrix'],
        full_by_arm={str(j):sum(y[0]==300 and y[1] in ('front','rear') for k,y in result['truth'].items() if k.endswith(str(j))) for j in range(3)},
        early_clock=dict(collections.Counter(str(y[0]) for y in result['truth'].values() if y[0]<300 and y[1] in ('front','rear'))),
        terminals=dict(collections.Counter(y[5] for y in result['truth'].values())),
        short_run_50mm=sum(min(y[6])>=50 for y in result['truth'].values()),
        observed_risk_panel='FAILED_OR_INCOMPLETE' if not all(checks.values()) else 'PANEL_ONLY',
        action_reversals='NOT_TESTED',training_authorized=False,closed_loop_benefit='NOT_MEASURED')
def main():
    global until,src,regsha,qsha
    with locked():
        assert not O.exists()
        assert not [d for d in R.glob('t123[3-9]*')]
        pre=health();src,ids=pins();groups,cards=partition()
        until=time.monotonic()+1200
        O.mkdir()
        try:
            put(O/'REGISTRATION.json',dict(task='T1233',actor=HASH,groups=groups,cards=cards,pins=src,retired=ids,
                   admission=pre,previous_status=PRIOR,budget=dict(seconds=1200,MiB=768,steps=248400,episodes=276),
                   actor_updates=0,critic_updates=0,optimizer_steps=0,fit=False,training_authorized=False,remote='NOT_VERIFIED'))
            regsha=sha(O/'REGISTRATION.json')
            put(O/'OWNER.json',dict(**who(),until=until,registration=regsha))
            (O/'SYNTH').mkdir()
            for m in ('INDEP','PRIMARY'):run('SYNTH',m)
            assert load(O/'SYNTH/INDEP.json')==load(O/'SYNTH/PRIMARY.json')
            seen=set()
            cal=stage_run('CAL',84,seen)
            put(O/'Q95.json',dict(q=cal['q'],rank=cal['rank'],maxima=cal['maxima'],check=sha(O/'CAL/COMPARE.json'),**who()))
            qsha=sha(O/'Q95.json')
            if cal['q'] is None:
                put(O/'RESULT.json',dict(reason='INSUFFICIENT_CALIBRATION',steps=cal['steps'],training_authorized=False))
            else:
                dev=stage_run('DEV',192,seen)
                assert sha(O/'Q95.json')==qsha
                put(O/'RESULT.json',dict(**summarize(dev),steps=cal['steps']+dev['steps'],q=cal['q'],
                      dev_comparison=sha(O/'DEV/COMPARE.json'),actor_updates=0,critic_updates=0,optimizer_steps=0))
            put(O/'CLOSEOUT.json',dict(registration=regsha,end=check(),seconds=time.monotonic()-until+1200,**who()))
        except BaseException:
            put(O/'FAILED.json',dict(error=traceback.format_exc(),steps_written=sum(p.stat().st_size for p in O.rglob('steps.u8')),**who()))
            raise
if __name__=='__main__':main()

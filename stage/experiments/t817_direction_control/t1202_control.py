"""One sequential risk-only dispatch. No simulator or Actor entry points."""
from t1178_control import *
import collections,math,itertools,numpy as np
from t1201_register import T,A
UP=R/'t1201r1_motion_continuation'
O=R/'t1202_motion_risk'
P=D/'T1202_MOTION_RISK.md'
OLD='46e001cfc49aba55641d56247ee97ca307a8347ba571c73471af171502c3963f'
G=R/'t1168_real_support'
L=R/'t1169_frozen_transfer'
PREDS=A.parent/'score/PREDICTIONS.json'
OLDMODEL=A.parent/'risk/MODEL.json'
roles=['COLD_TRAIN','FIT','COLD_CAL','GPU_CAL','CHECK_CAL','Q95','COLD_EVAL','GPU_EVAL','CHECK_EVAL','INDEPENDENT','MAIN','RESULT']
def freeze():
    assert sha(UP/'RECEIPT.sha256')=='c7cbf65e88c7d0801b3c60eefa5a62601f9461d986db81b0017f38395c042184'
    pins={rel(UP/'RECEIPT.sha256'):sha(UP/'RECEIPT.sha256')}
    for p in [UP/'RECEIPT.sha256',UP/'SHA256.txt']:
        verify(pins)
        for s in p.read_text().splitlines():assert pins.setdefault(s[66:],s[:64])==s[:64]
    assert load(UP/'RESULT.json')['diagnostic_ready'] and load(UP/'LOCAL_READBACK.json')['status_after']==OLD
    r=load(UP/'REGISTRATION.json')
    ids=set(map(tuple,r['retired']))
    for p in [UP/'REGISTRATION.json',UP/'LOCAL_READBACK.json',UP/'CLOSEOUT.json',*UP.glob('*_IDENTITY.json')]:
        d=load(p);ids.add((d['pid'],d['ticks']))
    for k,h in load(T/'cold/AUTH.json')['pins'].items():
        if k.endswith('/decisions.jsonl'):assert pins.setdefault(k,h)==h
    assert sum(k.endswith('/decisions.jsonl') for k in pins)==1868
    for f in [P,*E.glob('t1202_*.py'),D/'T1097_RETURNS_PROTOCOL.md',D/'T1174_LINK_PROTOCOL.md',
              A.parent/'risk/FROZEN.json',E/'t1098_score.py',E/'t1168_cold.py',E/'t1168_main.py']:
        pins[rel(f)]=sha(f)
    for p,h in [(PREDS,'397d6dcab107912cad49a5f713db28e3cf4176b427de118f1248be24c11bb6d7'),
            (OLDMODEL,'62f3e34aaaef96a54a3de3604831f6fe1b7fd0ffc4e270c1140d0868c313e54d'),
            (G/'INDEPENDENT.json','653d6f20815cce897c320f2dea2bcaf007dcff80239471b1e96921fd09805c4c'),
            (G/'TRAIN.json','c602929d5e305930fa28c8016fd8f935ad30134bb58bf705ab21cf9d5c965a63'),
            (L/'INDEPENDENT.json','5b3ca379f82c00530f7eca9babbb89034f17b16a676cb10364a4cdf4118daa88'),
            (L/'MAIN.json','332c05d22c669d76c42a29f2a74ceeddb49910632a4da48ff81ce02e18f542bf')]:
        pins[rel(p)]=h
    verify(pins);retire(ids)
    return pins,ids
def writeout(name,info):
    put(O/(name+'.json'),info)
    assert bytes_used(O)<90*2**20
    return sha(O/(name+'.json'))
def same(a,b,stats=None):
    if stats is None:stats=[0,0.]
    if isinstance(a,dict):
        assert a.keys()==b.keys(),a.keys()^b.keys()
        for k in a:same(a[k],b[k],stats)
    elif isinstance(a,(tuple,list)):
        for x,y in zip(a,b,strict=True):same(x,y,stats)
    elif isinstance(a,float) or isinstance(b,float):
        diff=abs(a-b)
        assert math.isfinite(diff) and diff<=1e-9,(a,b,diff)
        stats[1]=max(stats[1],diff);stats[0]+=1
    else:assert a==b,(a,b)
    return stats
def digest(v):
    return hashlib.sha256(json.dumps(v,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()).hexdigest()
def labels(split):
    assert split in ('TRAIN','CALIBRATION','DEVELOPMENT')
    if split!='TRAIN':assert (O/('CHECK_CAL.json' if split=='CALIBRATION' else 'CHECK_EVAL.json')).is_file()
    token=('"split":"'+split+'"').encode()
    fam=set(load(T/'split_manifest.json')[split])
    rec={}
    with (A/'manifest.jsonl').open('rb') as f:
        for line in f:
            if token not in line:continue
            row=json.loads(line);h=row.pop('row_hash');z=row['label']
            assert digest(row)==h and row['split']==split and row['layout_family_id'] in fam
            assert digest(z)==row['label_hash'] and z['full']==(z['observed_steps']==300)
            assert z['y']==(1 if z['cause'] else 0 if z['full'] else None)
            key=row['episode_id']+':'+str(row['decision_index'])
            assert key not in rec
            rec[key]=[[row['observation_hash'],row['action_hash']],row['action_normalized'],z['observed_steps'],
                     z['cause'] or ('none' if z['full'] else 'censored'),[z['front_mm'],z['rear_mm']],h,not any(z['prior_below'])]
    assert len(rec)=={'TRAIN':2214,'CALIBRATION':1386,'DEVELOPMENT':837}[split]
    return rec
def inputs(split):
    assert split in ['CALIBRATION','DEVELOPMENT']
    if split=='DEVELOPMENT':assert (O/'Q95.json').exists()
    fam=load(T/'split_manifest.json')[split]
    files=sorted(ROOT/p for p in load(O/'REGISTRATION.json')['pins'] if p.endswith('/decisions.jsonl') and
                 '/t1097_returns/physical/' in p and Path(p).parent.name.split('-V')[0] in fam)
    assert len(files)==(405 if split=='CALIBRATION' else 243)
    for j,p in enumerate(files):
        if j%128==0:health()
        window=[]
        with p.open('rb') as f:
            for k,line in enumerate(f):
                o=json.loads(line);fr=o['frame']
                assert k<=8 and o['k']==k and fr['step']==100*k and abs(fr['time']-.2*k)<1e-10
                window=(window+[fr['packet']])[-6:]
                if k<5:continue
                a=o['command']['a'];ids=[o['observation_hash'],o['action_hash']]
                assert ids==[digest(window),digest(a)] and np.shape(window)==(6,120) and max(map(abs,a))<=1
                yield p.parent.name+':'+str(k),ids,a,np.asarray(window)
def panel(cold,grid):
    allrows=load(UP/('INDEPENDENT.json' if cold else 'MAIN.json'))['rows']
    return {k:v[:5] for k,v in allrows.items() if (int(k.split('-B')[1].split(':')[0])>=1000)==grid}
def observations(cold,group,pred):
    assert (O/'CHECK_EVAL.json').is_file()
    if group=='grid':
        raw=load(G/('INDEPENDENT.json' if cold else 'TRAIN.json'))['findings']['rows']
        old=load(L/('INDEPENDENT.json' if cold else 'MAIN.json'))['findings']['pred']
        assert raw.keys()==old.keys()==pred.keys()
        for k,(h,a,n,c,mm,*_) in raw.items():
            assert pred[k][0]==[h,digest(a)] and pred[k][1]==a
            yield k,[n,c,mm,old[k][4],old[k][3],False]
    else:
        raw=labels('DEVELOPMENT')
        z=load(PREDS)
        prior=dict(zip(z['riskkeys'],zip(z['risk'][3],z['risk'][2],strict=True),strict=True))
        assert raw.keys()==pred.keys() and len(prior)==595
        for k,(ids,a,n,c,mm,h,early) in raw.items():
            assert pred[k][:2]==[ids,a] and (h in prior)==(c!='censored')
            d,p=prior.get(h,([0.,0.],[1.,0.,0.]))
            yield k,[n,c,mm,d,p,early and k.endswith(':5')]
def run():
    signal.signal(signal.SIGALRM,timeout)
    with locked():
        at=time.monotonic();signal.alarm(150)
        assert not list(R.glob('t1202*')) and sha(S)==OLD
        pre=health();pins,ids=freeze()
        O.mkdir();stage='REGISTRATION';completed={}
        try:
            reg=writeout(stage,dict(task='T1202',**pre,prior_status=OLD,pins=pins,retired=sorted(ids),roles=roles,
               max_bytes=96*2**20,seconds=1200,per_stage=150,seed=1202,adam_steps_max=1000,optimizer='risk_only',actor_updates=0,
               q_hat_fit=False,holdout_rows=0,physics=0,grid_fit_rows=0,train_rows=2214,train_known=1522,full=709,
               cal=1386,dev=837,grid=2052,threshold=.5,tolerance=1e-9,locks=[rel(p) for p in LOCKS],protocol=rel(P)))
            print('REGISTERED',reg,flush=True)
            for stage in roles:
                signal.alarm(0)
                assert not (O/'STOP').exists() and sha(S)==OLD and sha(O/'REGISTRATION.json')==reg
                assert time.monotonic()-at<1050
                verify(pins);verify(completed)
                before=health()
                name='cold' if stage.startswith('COLD') or stage=='INDEPENDENT' else 'gpu' if stage in ('FIT','MAIN','GPU_CAL','GPU_EVAL') else 'check'
                script=E/('t1202_'+name+'.py')
                writeout(stage+'_START',dict(**before,code=sha(script),registration=reg))
                env=dict(os.environ,STAGE_ROLE=stage,STAGE_REG_HASH=reg,STAGE_EVIDENCE_DIR=str(O),
                         CUDA_VISIBLE_DEVICES=DEVICE if name=='gpu' else '',CUBLAS_WORKSPACE_CONFIG=':4096:8',
                         CUDA_CACHE_DISABLE='1',TORCH_DEVICE_BACKEND_AUTOLOAD='0')
                subprocess.run([sys.executable,'-B',str(script)],env=env,check=True,timeout=150)
                p=O/(stage+'.json');z=load(p)
                assert z['role']==stage and z['registration']==reg and z['cpu']==[14]
                retire([(z['pid'],z['ticks'])])
                completed[rel(p)]=sha(p)
                print(stage,z['status'],sha(p),flush=True)
            signal.alarm(150);stage='CLOSEOUT'
            verify(completed);verify(pins)
            assert sha(S)==OLD and time.monotonic()-at<1200
            writeout(stage,dict(**health(),registration=reg,attempts={k:1 for k in roles},completed=completed,
                     elapsed=time.monotonic()-at,risk_head_fit=True,optimizer_steps=1000,q_hat_fit=False,actor_updates=0,actor_gate='NO-GO'))
        except BaseException:
            put(O/('FAILURE_'+str(time.time_ns())+'.json'),dict(**who(),phase=stage,completed=completed,trace=traceback.format_exc(),actor_updates=0))
            raise
        finally:signal.alarm(0)
def done(stage,payload):
    writeout(stage,dict(**who(),role=stage,registration=os.environ['STAGE_REG_HASH'],status='SEALED',
        actor_updates=0,q_hat_fit=False,optimizer_steps_this_process=1000 if stage=='FIT' else 0,resource_end=health(),data=payload))
def result(stage):return load(O/(stage+'.json'))['data']
if __name__=='__main__':run()

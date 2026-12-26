"""T1059. Score observations before opening physical outcomes. One-shot roles."""
import sys,os,time,traceback,fcntl,hashlib,io
from pathlib import Path
import numpy as np
import t1053_uncertainty as fitdev
import t1035_audit as old
from t1035_audit import s,R,D,E,ROOT,guard,workers,read,write,t,base,IdleGPU,_sha,_retired,_receipt,_unpack,_ledger,_counts
from t1035_risk import score,decision_equal,confirm
from t1049_update import updated
from t1005_beams import echo
import t1059_cross as cross
from t1057_risk import features,predict
STORED=R/'t1057_split'

HERE=Path(__file__).resolve()
H=old.H=R/'t1058_factor'
REG=old.REG=D/'T1058_FACTOR_AUTHORIZATION.json'
OUT=old.OUT=s.pilot.OUT=R/'t1059_response'
AUTH=s.pilot.AUTH=D/'T1059_RESPONSE_AUTHORIZATION.json'
FROZEN=R/'t1035_evidence/FROZEN.json'
old.clone_read=lambda i,base:(None,None)
ROLES=['zero','verify','test_read','forecast','read','matrix','scalar','check']
def prior():
    assert not OUT.exists() and not AUTH.exists()
    import shutil
    assert shutil.disk_usage(R).free>40*2**30
    assert _sha(REG)==os.environ['STAGE_T1058_SHA']
    c=read(REG);assert _retired(c['service_pid'],c['service_ticks'])
    assert not (H/'STOP').exists() and not list(H.rglob('FAIL*'))
    assert read(H/'audit/RESULT.json')['state']=='AUDIT_PASS'
    assert not read(H/'audit/RESULT.json')['missing'] and not read(H/'audit/RESULT.json')['actor_updates']
    assert not list(H.rglob('clone_steps.u8'))
    assert read(H/'zero/RESULT.json')==read(H/'verify/RESULT.json')
    assert read(H/'audit/RESULT.json')['score_sha']==_sha(H/'score/RESULT.json')
    assert len(list(H.rglob('steps.u8')))==len(list(H.rglob('DONE.json')))==256
    assert _sha(FROZEN)=='139cb2c7294bd7df1b88fe1f575c0ea61b25b6f16f8af5fe1c25cc1fb6a9a6fe'
    assert c['inputs'][base.pin(E/'t1049_update.py')]==_sha(E/'t1049_update.py')
    from t1052_margin import margin
    dev=R/'t1035_evidence'
    assert margin(read(dev/'FORECAST.json')['predictions'],read(dev/'read/RESULT.json'))==c['reference_margin']
    assert c['layout_seed']==2026121758 and c['roots']==64 and c['optimizer_steps']==0
    audit=_receipt(H,REG,guard)
    for j,(name,digest) in enumerate(c['inputs'].items()):
        if j%64==0:guard()
        assert _sha(ROOT/name)==digest,name
    procs=list(H.rglob('START.json'));assert len(procs)==58
    for f in procs:
        x=read(f);assert _retired(x['pid'],x['ticks']) and x['auth']==_sha(REG) and read(f.parent/'END.json')['state']=='PASS'
    for role in ['center','measure','sequence']:_ledger(H/role,read(H/role/'SAMPLING.json'))
    assert _sha(fitdev.DEST/'LOCAL_READBACK.json')=='f39d859cc9870572a74741c12ef435b09459ee08932f84c2b08eaf0cfa9311ef'
    t.check_receipt(fitdev.DEST/'LOCAL_READBACK.json')
    for k in ['t1053_uncertainty.py','t1049_update.py']:
        assert _sha(E/k)==c['inputs'][base.pin(E/k)]
    assert c['inputs'][base.pin(fitdev.DEST/'vector.json')]==_sha(fitdev.DEST/'vector.json')
    assert _sha(STORED/'LOCAL_READBACK.json')=='ffddc3e8174ab6ebf1dfeba8cf1e4caffd9ceca5916e7877ac7c73c4ea19e044'
    t.check_receipt(STORED/'LOCAL_READBACK.json')
    extra=[STORED/f for f in ['vector.json','scalar.json','LOCAL_READBACK.json','CHECK.json']]+[E/'t1057_risk.py',E/'t1057_fit.py',D/'T1057_SPLIT_AUTHORIZATION.json']
    for f in extra:assert c['inputs'][base.pin(f)]==_sha(f)
    deps=extra+[E/'t1059_cross.py',REG,E/'t1053_uncertainty.py',fitdev.DEST/'vector.json',fitdev.DEST/'scalar.json',fitdev.DEST/'LOCAL_READBACK.json',E/'t1055_counts.py',E/'t1055_scalar.py',E/'t1052_margin.py',E/'t1052_groups.py',dev/'FORECAST.json',dev/'read/RESULT.json',H/'LOCAL_READBACK.json',H/'audit/RESULT.json',H/'score/RESULT.json',FROZEN,
          D/'T1058_FACTOR_PROTOCOL.md',D/'T1058_FACTOR_SOURCES.md',D/'T1047_CORRECTION.md',HERE,
          E/'t1059_chain.sh',E/'t1049_update.py',E/'t1049_counts.py',E/'t1049_recount.py',
          E/'t1035_audit.py',E/'t1035_risk.py',E/'t1031_risk.py',E/'t1005_beams.py',E/'t1007_features.py',
          E/'t988_workers.py',E/'t990_confirm.py',E/'t1006_readback.py',E/'t969_analysis.py']
    assert workers._resources()[0]==workers.CORES
    pid=int(os.environ['STAGE_SERVICE_PID'])
    write(AUTH,dict(inputs={base.pin(f):_sha(f) for f in deps},service_pid=pid,service_ticks=workers.fixed.base.service.startticks(pid),
        physical_processes=58,physical_receipt=audit,starts=64,bootstrap=10000,seed=1048,fit=0,physics=0,actor_updates=0,
        optimizer_steps=0,cpus=workers.topology(),roles=ROLES,bytes_max=88*2**20,seconds=3600,start_ns=time.time_ns()))
    OUT.mkdir()
def observe(i):
    with np.load(old.loc(i,3)/'trace.npz',allow_pickle=False) as z:
        state=z['states']
        x=state[[0,1,2,3,4,5,6,18]] if len(state)>18 else state[:0]
    out={}
    for cold,key in [(False,'primary'),(True,'cold')]:
        v=old.observation_only(i,cold)
        new,used=updated(x,cold)
        assert (new is None)==(v['late'] is None)
        if new is not None:
            assert new[:7]+new[10:]==v['late'][:7]+v['late'][10:]
        trajectory=features(state[:19],cold)
        out[key]=dict(**v,trajectory=trajectory,obs19=hashlib.sha256(state[:19].tobytes()).hexdigest(),updated=new,used=used,scan_hash=hashlib.sha256(x.tobytes()).hexdigest())
    confirm(out['primary'],out['cold'])
    return out
def forecast(data):
    frozen=read(FROZEN);ans={}
    for name,col in [('base','late'),('update','updated')]:
        sides=[]
        for k,weight in [('primary','model'),('cold','shadow')]:
            rows=[dict(v[k],late=v[k][col]) for v in data]
            sides.append(score(rows,frozen[weight],k=='cold'))
        decision_equal(*sides);ans[name]=sides[0]
    for i in range(64):
        v=data[i]['primary']
        if not v['used']:assert ans['base'][i]==ans['update'][i]
        j=i//8*8+i%2
        assert v['early_hash']==data[j]['primary']['early_hash']
        assert ans['base'][i]['early']==ans['base'][j]['early']
        a,b=v['late'],data[i^2]['primary']['late']
        if a is not None and b is not None:assert a[:19]==b[:19]
    from t1052_margin import projected
    q=read(REG)['reference_margin']['q']
    bounded=[projected(row['late'],q,False) for row in ans['update']]
    assert bounded==[projected(row['late'],q,True) for row in ans['update']]
    model=read(fitdev.DEST/'vector.json')['output']
    other=read(fitdev.DEST/'scalar.json')['output']
    controls=[fitdev.inference(r['late'],model) for r in ans['update']]
    second=[fitdev.inference(r['late'],other,True) for r in ans['update']]
    confirm(controls,second)
    for a,b in zip(controls,bounded):
        assert [v['raw'] for v in a]==b['raw_allow']
    split=[]
    for file,tag,cold in [('vector','primary',False),('scalar','cold',True)]:
        m=read(STORED/(file+'.json'))['output']['folds']['3']['model'];side=[]
        for v in data:
            f=v[tag]['trajectory'];z=predict(f,m,cold)
            z['geometry']=[bool(f is not None and min(f[k][0] for k in [0,1,j,j+1])>=.05) for j in [2,4]]
            side.append(z)
        split.append(side)
    confirm(*split)
    return dict(**ans,split=split[0],split_sha=_sha(STORED/'vector.json'),q=q,bounded=bounded,controls=controls,calibration_sha=_sha(fitdev.DEST/'vector.json'),used=[v['primary']['used'] for v in data],test_sha=_sha(OUT/'test_read/RESULT.json'),frozen_sha=_sha(FROZEN))
def details(i,card):
    hashes=[]; visibility=None
    for arm in range(4):
        ep=old.loc(i,arm);d=read(ep/'DONE.json')
        with np.load(ep/'trace.npz',allow_pickle=False) as tr:z=dict(tr)
        b=np.frombuffer(_unpack(ep,d,'physics.f64',136),'<f8').reshape(-1,17)
        g=np.load(io.BytesIO(_unpack(ep,d,'geometry.npy',240)),allow_pickle=False)
        h=hashlib.sha256()
        for x in (z['states'][:6],z['poses'][:6],z['actions'][:5],z['ids'][:6],b[:500],g[:501]):h.update(x.tobytes())
        hashes.append(h.hexdigest())
        if arm==3:
            visibility=[]
            for person in (0,1):
                seq=[]
                for k in range(min(19,len(z['states']))):
                    a=echo(z,b,card,person,k,False)
                    assert a==echo(z,b,card,person,k,True)
                    seq.append(a)
                visibility.append(seq)
    return dict(prefix10=hashes,visibility=visibility)
def unit(work,d,role,slot):
    if role=='test_read':
        assert not (OUT/'read').exists()
        return [observe(i) for i in range(slot,64,16)]
    assert role=='read' and _sha(OUT/'FORECAST.json')==read(OUT/'forecast/RESULT.json')['sha']
    spec=read(REG);proof=read(H/'verify/RESULT.json')
    raw={(r['key'],r['arm']):r for r in read(H/'score/RESULT.json')['rows']};assert len(raw)==256
    ans=[]
    for i in range(slot,64,16):
        guard();v,_=old.read_one(i,spec,proof,raw)
        v.update(details(i,spec['cards'][f'L{i:02d}']));ans.append(v)
    return ans
def execute(role,d):
    if role in ('zero','verify'):
        from t1049_counts import synthetic
        assert synthetic() and updated([],False)==(None,False)
        return old.synthetic()
    if role in ('test_read','read'):
        rows=[r for slot in workers.supervise(OUT/role,d,role,HERE) for r in slot]
        key=lambda v:v['i'] if role=='read' else v['primary']['i']
        rows.sort(key=key);assert list(map(key,rows))==list(range(64))
        if role=='read':
            old.prefixes(rows)
            cards=read(REG)['cards']
            for i in range(0,64,2):
                a,b=[cards[f'L{j:02d}'] for j in (i,i+1)]
                assert a['radii']==b['radii'] and a['policy_sha']==b['policy_sha']
                for k in ('pose','org','goal'):
                    np.testing.assert_array_equal(np.array(a[k])*([1,-1,1] if k=='pose' else [1,-1]),b[k])
                for p,q in zip(a['paths'],b['paths'],strict=True):np.testing.assert_array_equal(np.array(p)*[1,1,-1],q)
                assert a['paths'][0][0][0]==.5 and a['paths'][1][0][0]==1.
            for i,r in enumerate(rows):
                assert r['prefix10']==rows[i^2]['prefix10']
                assert r['arms'][2]['pre']==r['arms'][3]['pre']
                for a in r['arms'][2:]:
                    if a['future'] is not None:assert np.minimum(a['pre'],a['future']).tolist()==a['gap']
            assert _counts([a for r in rows for a in r['arms']])==read(H/'audit/RESULT.json')['totals']
        return rows
    if role=='forecast':
        assert not (OUT/'read').exists()
        data=s.end('test_read');v=forecast(data)
        write(OUT/'FORECAST.json',v)
        return dict(sha=_sha(OUT/'FORECAST.json'),n=64,fit=0,actor_updates=0)
    rows=s.end('read');pred=read(OUT/'FORECAST.json')
    if role=='matrix':
        from t1049_counts import evaluate
        with (R.parent/'.stage_gpu.lock').open('rb') as lk:
            try:fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:os.environ['CUDA_VISIBLE_DEVICES']=''
            from t1052_groups import vector
            gpu=IdleGPU()
            result=evaluate(rows,pred,gpu)
            result['compare']=evaluate(rows,cross.package(pred),gpu)
            result['cross']=cross.vector(rows,pred)
            result['balanced']=vector(rows,pred,result)
            from t1055_counts import assess
            result['adaptive']=assess(rows,pred,result)
            return result
    if role=='scalar':
        from t1049_recount import recount
        from t1052_groups import scalar
        result=recount(rows,pred,guard)
        result['compare']=recount(rows,cross.package(pred),guard)
        result['cross']=cross.scalar(rows,pred,s.end('test_read'),read(STORED/'scalar.json')['output']['folds']['3']['model'])
        result['balanced']=scalar(rows,pred,result,read(REG))
        from t1055_scalar import verify
        result['adaptive']=verify(rows,pred,result,read(fitdev.DEST/'scalar.json')['output'],guard)
        return result
    a=s.end('matrix');b=s.end('scalar')
    for k,v in b.items():
        if k=='compare':
            for key,val in v.items():confirm(val,a[k][key])
        else:confirm(v,a[k])
    gates=cross.gates(a['cross'],a['compare'])
    assert gates==cross.gates(b['cross'],b['compare'])
    assert a['physical']['by_arm']==read(H/'audit/RESULT.json')['analysis']['by_arm']
    ledger={role:_ledger(w/role,read(w/role/'SAMPLING.json')) for w,roles in [(H,['center','measure','sequence']),(OUT,['test_read','read'])] for role in roles}
    assert (OUT/'FORECAST.json').stat().st_mtime_ns<(OUT/'read/START.json').stat().st_mtime_ns
    assert _sha(OUT/'test_read/RESULT.json')==pred['test_sha']
    return dict(state='AUDIT_PASS',totals=read(H/'audit/RESULT.json')['totals'],ledger=ledger,
                independent=list(b),strict=all(gates.values()),gates=gates,actor_updates=0,fit=0,physics=0)
def main(role):
    guard()
    if role=='prepare':return prior()
    d=read(AUTH);s.leases.verify_inputs(d)
    assert time.time_ns()-d['start_ns']<3600e9 and not list(OUT.rglob('FAIL*')) and not (OUT/'STOP').exists()
    assert d['roles']==ROLES and not (OUT/'LOCAL_READBACK.json').exists()
    if role=='close':
        assert s.end('check')['state']=='AUDIT_PASS'
        procs=list(OUT.rglob('START.json'));assert len(procs)==len(ROLES)+32
        for f in procs:
            v=read(f);assert _retired(v['pid'],v['ticks']) and v['auth']==_sha(AUTH)
        files=[ROOT/f for f in d['inputs']]+[AUTH]+[p for p in sorted(OUT.rglob('*')) if p.is_file()]
        assert sum(f.stat().st_size for f in files)<d['bytes_max']-8*2**20
        t.receipt(files,OUT/'LOCAL_READBACK.json');print('SEALED',len(files));return
    assert role in ROLES and not (OUT/role).exists()
    if role!='zero':s.end(ROLES[ROLES.index(role)-1])
    if ROLES.index(role)>=ROLES.index('read'):
        assert _sha(OUT/'FORECAST.json')==s.end('forecast')['sha']
    s.l.record(OUT/role,lambda:execute(role,d))
    print(role,'PASS',flush=True)
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='worker':workers.worker(sys.argv[2],int(sys.argv[3]),unit)
    else:
        with (R/'.stage_writer.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:main(sys.argv[1])
            except BaseException:
                p=OUT/('FAILURE_'+sys.argv[1]+'.json')
                if OUT.exists() and not p.exists() and not (OUT/'LOCAL_READBACK.json').exists():write(p,dict(error=traceback.format_exc()))
                raise


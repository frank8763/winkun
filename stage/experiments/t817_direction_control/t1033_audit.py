"""New factorial panel independent reader. No rollout, intervention scheduler, or physical scorer import."""
from pathlib import Path
import math,hashlib,io,os,sys,fcntl,time,traceback
import numpy as np
from t990_confirm import _read,_receipt,_sha,_unpack,_ledger,_counts,_retired,_unroll,CPUS,ROOT
from t1033_risk import feature,fit,score,confirm,decision_equal
from t1006_readback import IdleGPU
from t1026_early import s,workers,guard,write,read,R,D,E,base,fixed,t
HERE=Path(__file__).resolve()
H=R/'t1032_factor';PRE=R/'t1031_evidence';OLD=R/'t1030_mirror';OUT=R/'t1033_evidence'
REG=D/'T1032_FACTOR_AUTHORIZATION.json';AUTH=D/'T1033_TEMPORAL_AUTHORIZATION.json'
s.pilot.OUT=OUT;s.pilot.AUTH=AUTH
ARMS=['center','base','advance','unbraked']
def control(action):
    wheel=(1.+float(action[0]))**2*1.25
    theta=math.radians(25)*float(action[1])
    q=math.tan(theta)
    # sign-symmetric left/right equations derived directly from turn curvature
    return np.clip([math.atan(q/(1.-.45*q)),math.atan(q/(1.+.45*q)),wheel*(1.-.9*q),wheel*(1.+.9*q)],
            [-.45,-.45,-20,-20],[.45,.45,20,20])
def changes(j,k):
    start=1 if j in (2,3) else 4
    drive=0 if j==0 else .4 if start<=k<18 else -.4 if j!=3 and 18<=k<30 else 0.
    turn=(-.31 if j==4 else .31) if k==4 and j in (4,5) else 0.
    return drive,turn
def _episode(out, row, card, proof, ref):
    ep = (ROOT/row['source']).resolve()
    assert ep.is_relative_to(out)
    d = _read(ep/'DONE.json')
    assert (row['key'], row['arm']) == (d['key'], d['arm'])
    for name in ('trace.npz', 'steps.u8', 'ATTEMPT.json'):
        assert _sha(ep/name) == d['hashes'][name]
    with np.load(ep/'trace.npz', allow_pickle=False) as archive:
        z = dict(archive)
    b = np.frombuffer(_unpack(ep, d, 'physics.f64', 136), '<f8').reshape(-1, 17)
    g = np.load(io.BytesIO(_unpack(ep, d, 'geometry.npy', 240)), allow_pickle=False)
    n = len(b)
    assert n == d['steps'] == row['steps'] and 0 < n <= card['limit']
    assert (ep/'steps.u8').read_bytes() == b'1'*n
    assert n//100 + int(n % 100 != 0) == len(z['actions']) == row['decisions']
    assert g.shape == (n+1, 30) and np.isfinite(b).all() and np.isfinite(g).all()
    assert np.array_equal(g[1:, :2], b[:, :2]) and np.array_equal(g[0, :2], card['pose'][:2])
    assert np.array_equal(z['goal'], card['goal'])
    assert np.array_equal(z['states'][1:,117:119],z['actions'][:-1])
    assert hashlib.sha256(z['states'][0].tobytes()).hexdigest() == proof['packet']
    assert np.array_equal(z['actions'][0], proof['action'])
    _unroll(card, b)
    assert not b[:-1, 3:7].any() and np.array_equal(z['flags'], b[-1, 3:7])
    goals = np.linalg.norm(b[:, :2]-z['goal'], axis=1) <= .2
    assert np.array_equal(goals, b[:, 4]) and np.array_equal(abs(b[:, :2]).max(axis=1) > 7.5, b[:, 6])
    assert bool(b[-1, 5]) == (n == card['limit']) and bool(b[-1, 3]) == bool(d['contacts'])
    collision = bool(b[-1, 3])
    result = next(k for k, col in [('collision', 3), ('boundary', 6), ('arrival', 4), ('timeout', 5)]
                  if b[-1, col])
    assert result == row['outcome'] == d['outcome'] and row['goal'] == (result == 'arrival')
    contact = None
    if collision:
        [name] = d['contacts']
        contact = ['real_circle_obs_0', 'real_circle_obs_1'].index(name)
    assert contact == row['contact']
    gap = [float(np.min(g[:, j])) for j in (20, 21, 22)]
    if collision:
        gap[contact] = 0.
    assert gap == row['gap']
    clear = result == 'arrival' and min(gap) >= .05
    stopped = collision and n > 500 and math.dist(b[-1, :2], b[-501, :2]) < .025
    assert clear == row['clear'] and stopped == row['stopped']
    outrow = dict(outcome=result, clear=clear, contact=contact, stopped=stopped, steps=n,
                  decisions=len(z['actions']))
    assert n>=600 and gap[2]>.15 and card['pose'][2]==0.
    def mark(k):
        m=hashlib.sha256()
        for a in [z['initial'],z['goal'],z['states'][:k+1],z['poses'][:k+1],z['ids'][:k+1],z['actions'][:k],b[:100*k],g[:100*k+1]]:
            m.update(a.tobytes())
        return m.hexdigest()
    arm=ARMS.index(row['arm'])
    assert d['cal']['sha']==card['policy_sha']==('851888b5d0ea558f09f7575a4ce032de5c8906a3a9170e8e45e8725a0826dbd9' if card['index']%16<8 else '379cfb85e47e5ecf3d074302b096f8dee7044bcdefe806f5ebead58791b600e1')
    if ref is None:
        assert arm==0 and row['k']==d['cal']['fork']==None
        ref=dict(p1=mark(1),p4=mark(4))
    else:
        k=1 if arm in (2,3) else 4
        assert row['k']==d['cal']['fork']==k and row['arm']==d['cal']['name'] and mark(k)==ref['p'+str(k)]
    if arm==2:ref['p18']=mark(18)
    if arm==3:assert ref['p18']==mark(18)
    assert len(row['mu'])==min(len(z['actions']),30)
    assert _sha(ep/'control.npy')==d['hashes']['control.npy']
    ctrl=np.load(ep/'control.npy',allow_pickle=False)
    assert len(ctrl)==len(row['mu'])
    for k,mu in enumerate(row['mu']):
        val=np.tanh(np.asarray(mu)+changes(arm,k)).astype('f4')
        assert np.array_equal(val,z['actions'][k])
        np.testing.assert_allclose(control(val),ctrl[k],atol=2e-10,rtol=0)
    if arm==1:
        assert _sha(ep/'means.npy')==d['hashes']['means.npy']
        assert np.array_equal(np.load(ep/'means.npy',allow_pickle=False),row['mu'][4])
        ref['base']=dict(initial=g[0,:20].copy(),reference=g[1:1401][:,[0,1,7,9,11,12]].copy(),actions=z['actions'][:14].copy(),steer=row['mu'][4][1])
    h05=hashlib.sha256()
    for arr in [z['states'][:3],z['ids'][:3],z['poses'][:3],z['actions'][:3],b[:250],g[:251]]:h05.update(arr.tobytes())
    assert n>=1400
    event=g[:,20:22].copy()
    if contact is not None:event[-1,contact]=0.
    def first(j):
        ids=np.flatnonzero(event[:,j]<.05)
        return int(ids[0]) if len(ids) else None
    outrow.update(prefix05=h05.hexdigest(),future=event[1801:].min(0).tolist() if n>1800 else None,arm=ARMS[arm],gap=gap[:2],ncontrol=len(ctrl),threshold=[first(0),first(1)],
        xy=((g[[500,600,1400],:2]-g[0,:2])*1000).tolist(),rate=float((g[1400,11:13]-g[500,11:13]).mean()/1.8),
        mean_cmd=float(ctrl[5:14,2:].mean()),pre=event[:1801].min(0).tolist(),upper=g[:,26:28].min(0).tolist(),
        seed_action=z['actions'][4].tolist(),velocity=[float((g[k,0]-g[k-100,0])/.2) if n>=k else None for k in [200,500,1400,1800,1900,2500,3000]])
    return outrow,ref
def loc(i,j):
    if j==0:role='center';n=i
    elif j<3:role='measure';n=2*i+j-1
    else:role='sequence';n=i
    block,offset=divmod(n,16)
    return H/role/f'slot{(offset-block)%16}'/str(block)
def observation_only(i,cold):
    data=dict(i=i)
    for task,j in [('early',0),('late',3)]:
        p=loc(i,j)/'trace.npz'
        with np.load(p,allow_pickle=False) as z:
            x=z['states']
            limited=x[[0,1]] if not j else x[[0,1,2,3,4,18]] if len(x)>18 else x[:0]
        data[task]=feature(limited,j==3,cold)
        data[task+'_hash']=hashlib.sha256(limited.tobytes()).hexdigest()
    return data
def oldloc(i,j):
    n=3*i+j-1;b,k=divmod(n,16)
    return OLD/'measure'/f'slot{(k-b)%16}'/str(b)
def training(i,cold):
    assert i<48
    from t988_pairs import raw
    labels=[];prefix=None
    for j in [3,2]:
        ep=oldloc(i,j);d=read(ep/'DONE.json')
        assert d['key']==f'L{i:02d}' and d['arm']==ARMS[j] and d['steps']>1800
        assert _sha(ep/'trace.npz')==d['hashes']['trace.npz']
        with np.load(ep/'trace.npz',allow_pickle=False) as z:x=z['states'][[0,1,2,3,4,18]]
        buf=_unpack(ep,d,'geometry.npy',240) if cold else raw(ep,'geometry.npy',d)
        g=np.load(io.BytesIO(buf),allow_pickle=False)
        if j==3:
            prefix=g[:1801].copy();obs=x.copy()
            h=[float(min(g[:1801,l])) for l in [20,21]] if cold else g[:1801,20:22].min(0).tolist()
            labels.extend(h)
        else:assert np.array_equal(prefix,g[:1801]) and np.array_equal(obs,x)
        f=[float(min(g[1801:,l])) for l in [20,21]] if cold else g[1801:,20:22].min(0).tolist()
        if d['contacts']:
            [name]=d['contacts'];f[int(name[-1])]=0.
        labels.extend(f)
    v=feature(obs,True,cold)
    assert v is not None
    return dict(i=i,late=v,labels=labels)
def clone_read(i,base):
    ep=loc(i,3);d=read(ep/'DONE.json')
    for f in ['replay.npz','clone_steps.u8']:assert _sha(ep/f)==d['hashes'][f]
    assert (ep/'clone_steps.u8').read_bytes()==b'1'*16800
    with np.load(ep/'replay.npz',allow_pickle=False) as z:data=dict(z)
    xyz=data['series'];hit=data['events']
    assert xyz.shape==(12,1400,6) and np.isfinite(xyz).all() and hit.shape==(12,) and min(hit)>=0 and max(hit)<=1400
    assert np.array_equal(data['initial'],base['initial'])
    err=float(abs(xyz[0]-base['reference']).max());assert err<=1e-9
    other=loc(i^1,1);oc=read(other/'DONE.json')
    assert _sha(other/'trace.npz')==oc['hashes']['trace.npz'] and _sha(other/'means.npy')==oc['hashes']['means.npy']
    with np.load(other/'trace.npz',allow_pickle=False) as z:mirror=z['actions'][:14].copy()
    osign=float(np.load(other/'means.npy',allow_pickle=False)[1])
    for j in range(12):
        guard();block,sym=divmod(j,3)
        for k in range(14):
            flip=block==3 or (k==4 and block==2) or (block==1 and k<4)
            val=mirror[k].copy() if flip else base['actions'][k].copy()
            if flip:val[1]=-val[1]
            if k==4 and sym:val[1]=math.tanh((-osign if flip else base['steer'])+(-1)**i*(-1 if sym==1 else 1)*.31)
            assert np.array_equal(val,data['actions'][j,k])
            np.testing.assert_allclose(control(val),data['cmds'][j,k],atol=2.e-10,rtol=0)
    pos=(xyz[:,:,:2]-data['initial'][:2])*1000
    return dict(err=err,hit=hit.tolist(),xy=pos[:,[499,599,1399]].tolist(),steer=base['actions'][4].tolist()),pos
def read_one(i,spec,proof,raw):
    key=f'L{i:02d}';c=spec['cards'][key];ref=None;arms=[]
    assert c['index']==i and c['front_side']==(-1)**i and c['family']==i//8 and c['variant']==(i%8)//2
    assert c['layout']==('ordinary','transition','stress','stress')[(i//16)%4]
    for j,name in enumerate(ARMS):
        guard();v=raw[key,name];assert (ROOT/v['source']).resolve()==loc(i,j)
        val,ref=_episode(H,v,c,proof[key],ref);arms.append(val)
    clone=pos=None
    if i%8<2:clone,pos=clone_read(i,ref['base'])
    return dict(i=i,side=c['front_side'],layout=c['layout'],family=i//8,variant=c['variant'],policy=c['policy_sha'][:5],arms=arms,clone=clone),pos
def unit(work,d,role,slot):
    out=[]
    if role in ('train_read','test_read'):
        for i in range(slot,128 if role=='test_read' else 48,16):
            guard()
            fn=training if role=='train_read' else observation_only
            a=fn(i,False);b=fn(i,True);confirm(a,b)
            out.append(dict(primary=a,cold=b))
        return out
    assert role=='read' and (OUT/'FORECAST.json').is_file()
    spec=read(REG);proof=read(H/'verify/RESULT.json')
    records=read(H/'score/RESULT.json')['rows'];raw={(r['key'],r['arm']):r for r in records}
    assert len(raw)==len(records)==512
    for v in range(4):
        i=slot*8+v*2
        (a,x),(b,y)=[read_one(i+j,spec,proof,raw) for j in range(2)]
        c,e=[spec['cards'][f'L{j:02d}'] for j in (i,i+1)]
        assert c['radii']==e['radii'] and c['policy_sha']==e['policy_sha']
        for k in ('pose','org','goal'):
            np.testing.assert_array_equal(np.array(c[k])*([1,-1,1] if k=='pose' else [1,-1]),e[k])
        for p,q in zip(c['paths'],e['paths'],strict=True):np.testing.assert_array_equal(np.array(p)*[1,1,-1],q)
        if v==0:
            for rec,p,q in [(a,x,y),(b,y,x)]:
                rec['clone']['mirror_max']=np.abs(p[:3]*[1.,-1.]-q[9:]).max(1).tolist()
        out.extend([a,b])
    for side in (0,1):
        cases=out[side::2]
        for j in range(4):
            assert len(set(r['arms'][j]['prefix05'] for r in cases))==1
        cs=[spec['cards'][f"L{r['i']:02d}"] for r in cases]
        for k in ('pose','goal','org','radii','policy_sha'):assert all(u[k]==cs[0][k] for u in cs)
        for j in (0,1):
            assert len(set(c['paths'][j][0][2] for c in cs))==1
            after=[abs(c['paths'][j][1][2]) for c in cs]
            if j==0:assert .181<=after[0]==after[1]<=.191<.231<=after[2]==after[3]<=.241
            else:assert .209<=after[0]==after[2]<=.224<.271<=after[1]==after[3]<=.281
    return out
def prior():
    import shutil
    assert not OUT.exists() and not AUTH.exists()
    assert shutil.disk_usage(R).free>40*2**30 and workers._resources()[0]==workers.CORES
    assert _sha(REG)=='a27c0cb9fd3eff1e3e0c58ac886c0a815e58ceb1d6d6815f55a68706b26c32e7'
    assert _sha(H/'LOCAL_READBACK.json')=='e0e862b9362d2093c3f1b290d16156160b6febbda9562be236c3725118f73e40'
    q=read(REG);assert _retired(q['service_pid'],q['service_ticks']) and q['optimizer_steps']==0
    assert not (H/'STOP').exists() and not list(H.rglob('FAIL*'))
    receipt=_receipt(H,REG,guard)
    for j,(k,v) in enumerate(q['inputs'].items()):
        if j%64==0:guard()
        assert _sha(ROOT/k)==v,k
    procs=list(H.rglob('START.json'));assert len(procs)==58
    for f in procs:
        b=read(f)
        assert b['auth']==_sha(REG) and _retired(b['pid'],b['ticks']) and b['cpu'] in CPUS and read(f.parent/'END.json')['state']=='PASS'
    assert read(H/'zero/RESULT.json')==read(H/'verify/RESULT.json')
    qc=read(H/'audit/RESULT.json')
    assert qc['state']=='AUDIT_PASS' and not qc['actor_updates'] and not qc['missing'] and qc['score_sha']==_sha(H/'score/RESULT.json')
    assert len(list(H.rglob('steps.u8')))==len(list(H.rglob('DONE.json')))==512
    assert len(list(H.rglob('clone_steps.u8')))==32
    assert read(H/'matched/RESULT.json')['measure_sha']==_sha(H/'measure/RESULT.json')
    assert (H/'matched/END.json').stat().st_mtime_ns<(H/'sequence/START.json').stat().st_mtime_ns
    ledgers={k:_ledger(H/k,read(H/k/'SAMPLING.json')) for k in ('center','measure','sequence')}
    for old,sha in [(OLD,'86bf49bc4bb8d2b98da9b864582b90121fc16e10df3c2d5c1d31b7f650481f6d'),(PRE,'f7bcf6095821ef371f759dc089e03fcaa87aa3cedb39c8ee9dcd604191831fc9')]:
        assert _sha(old/'LOCAL_READBACK.json')==sha
        t.check_receipt(old/'LOCAL_READBACK.json')
    assert _sha(PRE/'FROZEN.json')=='ac3a0b734e5ba274e925d6a6ff602d5d0e0f1192cee2ef7f4a5c38467e7ea9ec'
    files=[HERE,E/'t1031_risk.py',PRE/'FROZEN.json',PRE/'train_read/RESULT.json',OLD/'LOCAL_READBACK.json',E/'t1033_stats.py',E/'t1033_risk.py',E/'t1033_recount.py',E/'t1026_early.py',E/'t990_confirm.py',E/'t988_workers.py',E/'t1007_features.py',E/'t1005_beams.py',
           E/'t1006_readback.py',E/'t969_analysis.py',E/'t988_pairs.py',REG,H/'LOCAL_READBACK.json',H/'matched/RESULT.json',H/'score/RESULT.json',
           D/'T1032_FACTOR_PROTOCOL.md',D/'T1032_FACTOR_SOURCES.md',PRE/'LOCAL_READBACK.json',E/'t1033_chain.sh']
    write(AUTH,dict(physical_receipt=receipt,physical_inputs=len(q['inputs']),physical_processes=58,ledgers=ledgers,inputs={base.pin(f):_sha(f) for f in files},
              fit_max=1,qr_max=1,train='J',train_i=[0,47],test='new',test_i=[0,127],actor_updates=0,physics=0,start_ns=time.time_ns(),cpu=workers.topology(),bytes_max=84*2**20,seconds=3600))
    OUT.mkdir()
def synthetic():
    x=np.array([[changes(j,k) for k in range(35)] for j in range(4)])
    assert np.array_equal(np.flatnonzero((x[1]!=x[2]).any(1)),[1,2,3])
    assert np.array_equal(np.flatnonzero((x[2]!=x[3]).any(1)),np.arange(18,30))
    assert (x[:,0]==0).all() and len(set(m.tobytes() for m in x))==4
    assert np.array_equal(control([0.,0.]),[0.,0.,1.25,1.25])
    assert len(set(loc(i,j) for i in range(128) for j in range(4)))==512
    return dict(arms=4,layouts=16,starts=128,passed=True)
ROLES=['zero','verify','train_read','fit','test_read','forecast','read','check']
def main(role):
    if role=='prepare':prior();return
    d=read(AUTH);s.leases.verify_inputs(d)
    assert role in ROLES and not (OUT/role).exists() and not list(OUT.rglob('FAIL*'))
    assert time.time_ns()-d['start_ns']<3600*10**9
    if role!='zero':s.end(ROLES[ROLES.index(role)-1])
    def run():
        if role in ('zero','verify'):return synthetic()
        if role in ('read','train_read','test_read'):
            rows=[v for arr in workers.supervise(OUT/role,d,role,HERE) for v in arr]
            rows=sorted(rows,key=lambda v:(v if role=='read' else v['primary'])['i'])
            assert [(v if role=='read' else v['primary'])['i'] for v in rows]==list(range(48) if role=='train_read' else range(128))
            return rows
        if role=='fit':
            assert not (OUT/'test_read').exists() and not (OUT/'read').exists()
            gpu=IdleGPU();data=s.end('train_read')
            prior_J=read(PRE/'train_read/RESULT.json')
            for rec,ref in zip(data,prior_J,strict=True):
                val=rec['primary'];assert val['late']==ref['primary']['late']
                h,u,aa=np.array(val['labels']).reshape(3,2)
                assert [np.minimum(h,v).tolist() for v in [u,aa]]==ref['primary']['labels']['late']
            model=fit([r['primary'] for r in data],gpu)
            shadow=fit([r['cold'] for r in data],gpu,True)
            confirm(model,shadow);gpu.check()
            write(OUT/'FROZEN.json',dict(model=model,shadow=shadow,train_sha=_sha(OUT/'train_read/RESULT.json')))
            return dict(frozen=_sha(OUT/'FROZEN.json'),gpu=gpu.meta,n=model['n'])
        if role=='forecast':
            assert not (OUT/'read').exists() and s.end('fit')['frozen']==_sha(OUT/'FROZEN.json')
            v=read(OUT/'FROZEN.json');data=s.end('test_read')
            old=read(PRE/'FROZEN.json')
            left=score([r['primary'] for r in data],v['model'],old['model'],False)
            right=score([r['cold'] for r in data],v['shadow'],old['shadow'],True)
            for i in range(0,128,8):
                for side in [0,1]:
                    same=range(i+side,i+8,2)
                    assert len(set(data[j]['primary']['early_hash'] for j in same))==1
                    assert all(left[j]['early']==left[i+side]['early'] for j in same)
            decision_equal(left,right)
            write(OUT/'FORECAST.json',dict(predictions=left,frozen=s.end('fit')['frozen'],test_sha=_sha(OUT/'test_read/RESULT.json')))
            return dict(n=len(left),sha=_sha(OUT/'FORECAST.json'))
        from t1033_stats import evaluate
        assert s.end('forecast')['sha']==_sha(OUT/'FORECAST.json')
        rows=s.end('read');q=read(H/'audit/RESULT.json')
        totals=_counts([v for r in rows for v in r['arms']])
        assert totals==q['totals'] and totals['steps']<=4300800 and q['aux_steps']==537600
        by={arm:_counts([r['arms'][i] for r in rows]) for i,arm in enumerate(ARMS)}
        assert by==q['analysis']['by_arm']
        data=s.end('test_read')
        for i in range(128):
            if i%4==0:guard()
            assert data[i]['primary']==observation_only(i,False)
            u,v=rows[i]['arms'][2:4]
            assert u['pre']==v['pre']
            for x in [u,v]:
                if x['future'] is not None:assert np.minimum(x['pre'],x['future']).tolist()==x['gap']
        ledger={k:_ledger(OUT/k,read(OUT/k/'SAMPLING.json')) for k in ('train_read','test_read','read')}
        from t1033_recount import check
        preds=read(OUT/'FORECAST.json')['predictions']
        result=evaluate(rows,preds)
        recount=check(result,rows,preds)
        return dict(state='AUDIT_PASS',totals=totals,by_arm=by,ledger=ledger,actor_updates=0,missing=0,auxiliary=537600,independent=recount,**result)
    result=s.l.record(OUT/role,run)
    print(role,'PASS',len(result),flush=True)
if __name__=='__main__':
    assert __debug__
    if sys.argv[1]=='worker':workers.worker(sys.argv[2],int(sys.argv[3]),unit)
    else:
        with (R/'.stage_writer.lock').open('rb') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:main(sys.argv[1])
            except BaseException:
                if OUT.exists() and not (OUT/'LOCAL_READBACK.json').exists():write(OUT/('FAILURE_'+sys.argv[1]+'.json'),dict(error=traceback.format_exc()))
                raise

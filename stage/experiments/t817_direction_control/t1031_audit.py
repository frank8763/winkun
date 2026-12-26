"""J/K independent reader. No rollout, intervention scheduler, or physical scorer import."""
from pathlib import Path
import math,hashlib,io,os,sys,fcntl,time,traceback
import numpy as np
from t990_confirm import _read,_receipt,_sha,_unpack,_ledger,_counts,_retired,_unroll,CPUS,ROOT
from t1031_risk import feature,fit,score,confirm,decision_equal
from t1006_readback import IdleGPU
from t1026_early import s,workers,guard,write,read,R,D,E,base,fixed,t
HERE=Path(__file__).resolve()
H=R/'t1030_mirror';PRE=R/'t1029_evidence';OUT=R/'t1031_evidence'
REG=D/'T1030_MIRROR_AUTHORIZATION.json';AUTH=D/'T1031_RISK_AUTHORIZATION.json'
s.pilot.OUT=OUT;s.pilot.AUTH=AUTH
ARMS=['center','base','advance','unbraked','minus','plus']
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
def replay(ep,d,g,z,side,mu):
    for f in ('replay.npz','clone_steps.u8'):assert _sha(ep/f)==d['hashes'][f]
    assert (ep/'clone_steps.u8').read_bytes()==b'1'*8400
    with np.load(ep/'replay.npz',allow_pickle=False) as f:c=dict(f)
    assert np.array_equal(c['initial'],g[0,:20]) and np.array_equal(c['mu'],mu[4])
    u=c['actions'];h=c['series'];events=c['events']
    assert h.shape==(6,1400,6) and np.isfinite(h).all() and u.shape==(6,14,2)
    assert all(0<=x<=1400 for x in events)
    for j in range(6):
        sign=[0,-1,1][j%3]
        for k in range(14):
            if j<3:a=np.tanh([.55+.4*(k>=4),side*sign*.31*(k==4)]).astype('f4')
            else:
                a=z['actions'][k].copy()
                if k==4:a[1]=np.tanh(mu[4][1]+sign*.31)
            assert np.array_equal(a,u[j,k])
            np.testing.assert_allclose(control(a),c['cmds'][j,k],atol=2e-10,rtol=0)
    err=float(abs(g[1:1401][:,[0,1,7,9,11,12]]-h[3]).max())
    assert err<=1.e-9
    return dict(err=err,hits=events.tolist(),xy=((h[:,[499,599,1399],:2]-g[0,:2])*1000).tolist(),
        rate=((h[:,1399,4:6]-h[:,499,4:6]).mean(1)/1.8).tolist())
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
    assert d['cal']['sha']==card['policy_sha']==('851888b5d0ea558f09f7575a4ce032de5c8906a3a9170e8e45e8725a0826dbd9' if card['index']%4<2 else '379cfb85e47e5ecf3d074302b096f8dee7044bcdefe806f5ebead58791b600e1')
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
    if arm==1:ref['replay']=replay(ep,d,g,z,card['front_side'],row['mu'])
    assert n>=1400
    event=g[:,20:22].copy()
    if contact is not None:event[-1,contact]=0.
    def first(j):
        ids=np.flatnonzero(event[:,j]<.05)
        return int(ids[0]) if len(ids) else None
    outrow.update(arm=ARMS[arm],gap=gap[:2],ncontrol=len(ctrl),threshold=[first(0),first(1)],
        xy=((g[[500,600,1400],:2]-g[0,:2])*1000).tolist(),rate=float((g[1400,11:13]-g[500,11:13]).mean()/1.8),
        mean_cmd=float(ctrl[5:14,2:].mean()),pre=event[:1801].min(0).tolist(),upper=g[:,26:28].min(0).tolist(),
        seed_action=z['actions'][4].tolist(),velocity=[float((g[k,0]-g[k-100,0])/.2) if n>=k else None for k in [200,500,1400,1800,1900,2500,3000]])
    return outrow,ref
def loc(i,j):
    if j==0:role='center';n=i
    elif j<4:role='measure';n=3*i+j-1
    else:role='sequence';n=2*i+j-4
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
def training(i,cold):
    assert i<48
    rec=observation_only(i,cold);gaps={}
    for j in (1,2,3):
        ep=loc(i,j);d=read(ep/'DONE.json')
        assert d['arm']==ARMS[j] and d['key']==f'L{i:02d}'
        if cold:
            g=np.load(io.BytesIO(_unpack(ep,d,'geometry.npy',240)),allow_pickle=False)
            margin=[float(min(g[:,k])) for k in (20,21)]
        else:
            from t988_pairs import raw
            g=np.load(io.BytesIO(raw(ep,'geometry.npy',d)),allow_pickle=False)
            margin=g[:,20:22].min(0).tolist()
        if d['contacts']:
            [name]=d['contacts'];margin[int(name[-1])]=0.
        gaps[j]=margin
    rec['labels']=dict(early=[gaps[1],gaps[2]],late=[gaps[3],gaps[2]])
    return rec
def read_one(i,spec,proof,raw):
    key=f'L{i:02d}';c=spec['cards'][key];ref=None;arms=[]
    assert c['index']==i and c['front_side']==(-1)**i and c['family']==i//2
    assert c['layout']==('ordinary','transition','stress','stress')[(i//4)%4] and c['split']==('J' if i<48 else 'K')
    for j,name in enumerate(ARMS):
        guard();v=raw[key,name];assert (ROOT/v['source']).resolve()==loc(i,j)
        a,ref=_episode(H,v,c,proof[key],ref);arms.append(a)
    clone=ref['replay']
    mr=read(H/'matched/RESULT.json')['rows'][i]
    assert clone['err']==mr['error'] and clone['hits']==mr['hits'] and mr['i']==i
    return dict(i=i,side=c['front_side'],layout=c['layout'],family=i//2,split=c['split'],policy=c['policy_sha'][:5],arms=arms,clone=clone)
def unit(work,d,role,slot):
    out=[]
    if role in ('train_read','test_read'):
        for i in range(slot+(48 if role=='test_read' else 0),96 if role=='test_read' else 48,16):
            guard()
            fn=training if role=='train_read' else observation_only
            a=fn(i,False);b=fn(i,True);confirm(a,b)
            out.append(dict(primary=a,cold=b))
        return out
    assert role=='read' and (OUT/'FORECAST.json').is_file()
    spec=read(REG);proof=read(H/'verify/RESULT.json')
    records=read(H/'score/RESULT.json')['rows'];raw={(r['key'],r['arm']):r for r in records}
    assert len(raw)==len(records)==576
    for f in range(slot,48,16):
        a,b=[read_one(2*f+j,spec,proof,raw) for j in range(2)]
        c,e=[spec['cards'][f'L{i:02d}'] for i in (2*f,2*f+1)]
        assert c['radii']==e['radii'] and c['policy_sha']==e['policy_sha']
        for k in ('pose','org','goal'):
            np.testing.assert_array_equal(np.array(c[k])*([1,-1,1] if k=='pose' else [1,-1]),e[k])
        for p,q in zip(c['paths'],e['paths'],strict=True):np.testing.assert_array_equal(np.array(p)*[1,1,-1],q)
        for card in [c,e]:
            for path in card['paths'][:2]:
                assert path[0][0]==.5 and math.isclose(abs(path[0][2])+abs(path[1][2]),.438,abs_tol=1.e-12)
        def common(i):
            ep=loc(i,1)
            with np.load(ep/'replay.npz',allow_pickle=False) as z:
                return z['series'][:3,:,:2]-z['initial'][:2]
        residual=1000*np.abs(common(2*f)*[1,-1]-common(2*f+1))
        a['mechanical_max_mm']=residual.max(axis=1).tolist()
        out.extend([a,b])
    return out
def prior():
    import shutil
    assert not OUT.exists() and not AUTH.exists()
    assert shutil.disk_usage(R).free>40*2**30 and workers._resources()[0]==workers.CORES
    assert _sha(REG)=='cb71ec659c7b4d18650009c8b1c8e936049db11fb913b7ac38fd06a7bebc7ff2'
    assert _sha(H/'LOCAL_READBACK.json')=='86bf49bc4bb8d2b98da9b864582b90121fc16e10df3c2d5c1d31b7f650481f6d'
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
    assert len(list(H.rglob('steps.u8')))==len(list(H.rglob('DONE.json')))==576
    assert len(list(H.rglob('clone_steps.u8')))==96
    assert read(H/'matched/RESULT.json')['measure_sha']==_sha(H/'measure/RESULT.json')
    assert (H/'matched/END.json').stat().st_mtime_ns<(H/'sequence/START.json').stat().st_mtime_ns
    ledgers={k:_ledger(H/k,read(H/k/'SAMPLING.json')) for k in ('center','measure','sequence')}
    files=[HERE,E/'t1031_stats.py',E/'t1031_risk.py',E/'t1031_recount.py',E/'t1026_early.py',E/'t990_confirm.py',E/'t988_workers.py',E/'t1007_features.py',E/'t1005_beams.py',
           E/'t1006_readback.py',E/'t969_analysis.py',E/'t988_pairs.py',REG,H/'LOCAL_READBACK.json',H/'matched/RESULT.json',H/'score/RESULT.json',
           D/'T1030_MIRROR_PROTOCOL.md',D/'T1030_MIRROR_SOURCES.md',PRE/'LOCAL_READBACK.json',E/'t1031_chain.sh']
    write(AUTH,dict(physical_receipt=receipt,physical_inputs=len(q['inputs']),physical_processes=58,ledgers=ledgers,inputs={base.pin(f):_sha(f) for f in files},
              fit_max=4,qr_max=4,train_i=[0,47],test_i=[48,95],actor_updates=0,physics=0,start_ns=time.time_ns(),cpu=workers.topology(),bytes_max=84*2**20,seconds=3600))
    OUT.mkdir()
def synthetic():
    x=np.array([[changes(j,k) for k in range(35)] for j in range(6)])
    assert np.array_equal(np.flatnonzero((x[1]!=x[2]).any(1)),[1,2,3])
    assert np.array_equal(np.flatnonzero((x[2]!=x[3]).any(1)),np.arange(18,30))
    assert (x[:,0]==0).all() and len(set(m.tobytes() for m in x))==6
    assert np.array_equal(control([0.,0.]),[0.,0.,1.25,1.25])
    assert len(set(loc(i,j) for i in range(96) for j in range(6)))==576
    return dict(arms=6,layouts=48,starts=96,passed=True)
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
            assert [(v if role=='read' else v['primary'])['i'] for v in rows]==list(range(96) if role=='read' else range(48) if role=='train_read' else range(48,96))
            return rows
        if role=='fit':
            assert not (OUT/'test_read').exists() and not (OUT/'read').exists()
            gpu=IdleGPU();data=s.end('train_read')
            model=fit([r['primary'] for r in data],gpu)
            shadow=fit([r['cold'] for r in data],gpu,True)
            confirm(model,shadow);gpu.check()
            write(OUT/'FROZEN.json',dict(model=model,shadow=shadow,train_sha=_sha(OUT/'train_read/RESULT.json')))
            return dict(frozen=_sha(OUT/'FROZEN.json'),gpu=gpu.meta,n=[model[k]['n'] for k in ('early','late')])
        if role=='forecast':
            assert not (OUT/'read').exists() and s.end('fit')['frozen']==_sha(OUT/'FROZEN.json')
            v=read(OUT/'FROZEN.json');data=s.end('test_read')
            left=score([r['primary'] for r in data],v['model'],False);right=score([r['cold'] for r in data],v['shadow'],True)
            decision_equal(left,right)
            write(OUT/'FORECAST.json',dict(predictions=left,frozen=s.end('fit')['frozen'],test_sha=_sha(OUT/'test_read/RESULT.json')))
            return dict(n=len(left),sha=_sha(OUT/'FORECAST.json'))
        from t1031_stats import evaluate
        assert s.end('forecast')['sha']==_sha(OUT/'FORECAST.json')
        rows=s.end('read');q=read(H/'audit/RESULT.json')
        totals=_counts([v for r in rows for v in r['arms']])
        assert totals==q['totals'] and totals['steps']<=4838400 and q['aux_steps']==806400
        by={arm:_counts([r['arms'][i] for r in rows]) for i,arm in enumerate(ARMS)}
        assert by==q['analysis']['by_arm']
        for i in range(96):
            z=s.end('train_read' if i<48 else 'test_read')[i%48]
            assert z['primary']==(training(i,False) if i<48 else observation_only(i,False))
            if i<48:
                w=rows[i]['arms']
                assert z['primary']['labels']==dict(early=[w[j]['gap'] for j in (1,2)],late=[w[j]['gap'] for j in (3,2)])
            if i%4==0:guard()
        ledger={k:_ledger(OUT/k,read(OUT/k/'SAMPLING.json')) for k in ('train_read','test_read','read')}
        from t1031_recount import check
        preds=read(OUT/'FORECAST.json')['predictions']
        result=evaluate(rows,preds)
        recount=check(result,rows,preds)
        return dict(state='AUDIT_PASS',totals=totals,by_arm=by,ledger=ledger,actor_updates=0,missing=0,auxiliary=806400,independent=recount,**result)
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

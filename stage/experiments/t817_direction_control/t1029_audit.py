"""I independent reader. No rollout, intervention scheduler, or physical scorer import."""
from pathlib import Path
import math,hashlib,io,os,sys,fcntl,time,traceback
import numpy as np
from t990_confirm import _read,_receipt,_sha,_unpack,_ledger,_counts,_retired,_unroll,CPUS,ROOT
from t1026_early import s,workers,guard,write,read,R,D,E,base,fixed,t
HERE=Path(__file__).resolve()
H=R/'t1029_matched';PRE=R/'t1028_coupling';OUT=R/'t1029_evidence'
REG=D/'T1029_MATCHED_AUTHORIZATION.json';AUTH=OUT/'READBACK_INPUTS.json'
s.pilot.OUT=OUT;s.pilot.AUTH=AUTH
ARMS=['center','drive','match_minus','match_plus','sustain','return','pair_minus','pair_plus']
def control(action):
    wheel=(1.+float(action[0]))**2*1.25
    theta=math.radians(25)*float(action[1])
    q=math.tan(theta)
    # sign-symmetric left/right equations derived directly from turn curvature
    return np.clip([math.atan(q/(1.-.45*q)),math.atan(q/(1.+.45*q)),wheel*(1.-.9*q),wheel*(1.+.9*q)],
            [-.45,-.45,-20,-20],[.45,.45,20,20])
def changes(arm,match,k):
    if k<4 or arm==0:return (0.,0.)
    if arm in (2,3):return match[arm-2,:2] if k==4 else (0.,0.)
    if arm==1:return (.4 if k==4 else 0.,0.)
    drive=.4 if k<18 else -.4 if arm>=5 and k<30 else 0.
    return drive,(-.31 if arm==6 else .31) if k==4 and arm>=6 else 0.
def clones(ep,d,g):
    for f in ('clone_steps.u8','clone.npz'):assert _sha(ep/f)==d['hashes'][f]
    assert (ep/'clone_steps.u8').read_bytes()==b'1'*3200
    with np.load(ep/'clone.npz',allow_pickle=False) as f:c=dict(f)
    assert np.array_equal(c['initial'],g[400,:20])
    u=c['mu'];h=c['series'];plan=c['design'];m=c['match']
    assert h.shape==(32,100,10) and np.isfinite(h).all() and plan.shape==(32,6)
    assert np.array_equal(plan[:8,:2],np.array([[0.,0.]]+[[0.,-.31]]*3+[[0.,.31]]*3+[[.4,0.]]))
    std=control(np.tanh(u).astype('f4'))
    for j,values in enumerate(plan):
        out=control(np.tanh(u+values[:2]).astype('f4'))
        if j in (1,4):out[2:]=std[2:]
        if j in (2,5):out[:2]=std[:2]
        np.testing.assert_allclose(out,values[2:],atol=2e-11,rtol=0)
    disp=h[:,-1,0]-g[400,0]
    for j,s0 in enumerate((8,20)):
        lo,hi=-3.,.4;sign=(-1,1)[j]
        assert list(plan[s0:s0+2,0])==[lo,hi] and np.all(plan[s0:s0+12,1]==sign*.31)
        for i in range(s0+2,s0+12):
            midpoint=.5*(lo+hi);assert plan[i,0]==midpoint
            if disp[i]<disp[7]:lo=midpoint
            else:hi=midpoint
        assert list(m[j])==[midpoint,sign*.31,float(disp[s0]<=disp[7]<=disp[s0+1]),float(disp[i]-disp[7])]
    # First 8 same-time windows. Units mm for x/y, rad/s for wheel angular velocity.
    vals=np.column_stack([1000*(h[:8,-1,:2]-g[400,:2]),(h[:8,-1,4:6]-g[400,11:13]).mean(1)/.2,
                          np.max(abs(h[:8,:,6:8]),axis=(1,2)),np.max(abs(h[:8,:,8:10]),axis=(1,2))])
    return m,h[[0,7,19,31],:,:6],vals.tolist()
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
        assert arm==0 and d['cal']['fork'] is None
        tt,hh,trial=clones(ep,d,g)
        ref=dict(prefix=mark(4),match=tt,clone=hh,trial=trial)
    else:
        assert arm and row['k']==d['cal']['fork']==4 and row['arm']==d['cal']['name'] and mark(4)==ref['prefix']
    assert len(row['mu'])==min(30,len(z['actions']))-4
    assert _sha(ep/'control.npy')==d['hashes']['control.npy']
    control_log=np.load(ep/'control.npy',allow_pickle=False)
    assert len(control_log)==len(row['mu'])
    for k,mu in enumerate(row['mu'],4):
        pred=np.tanh(np.array(mu)+changes(arm,ref['match'],k)).astype('f4')
        assert np.array_equal(pred,z['actions'][k])
        np.testing.assert_allclose(control(pred),control_log[k-4],atol=2e-10,rtol=0)
    clone_error=None
    if arm<4:
        test=g[401:501,:][:,[0,1,7,9,11,12]]
        clone_error=float(np.max(abs(test-ref['clone'][arm])))
    if arm==1:ref['drive']=g[400:501,:2].copy()
    path_err=0.
    if arm in (2,3):path_err=float(np.max(abs(g[400:501,0]-ref['drive'][:,0])))
    if arm==4:ref['long']=(mark(18),n)
    if arm==5:
        assert ref['long'][0]==mark(18)
        assert (ref['long'][1]>1800 and n>1800) or ref['long'][1]==n
    # Descriptive only. Preserve censoring whenever contact or a 50 mm breach has not occurred.
    event=np.array(g[:,20:22],copy=True)
    if contact is not None:event[-1,contact]=0.
    def first(j):
        q=np.flatnonzero(event[:,j]<.05)
        return int(q[0]) if len(q) else None
    outrow.update(first_below=[first(0),first(1)],pre_min=event[:1801].min(0).tolist(),
          speed04=[float((g[ix,0]-g[ix-100,0])/.2) if n>=ix else None for ix in (500,1800,1900,2500,3000)],
          gap=gap[:2],arm=ARMS[arm],clone_error=clone_error,peak_x=path_err,
          xy=[(g[j,:2]-g[400,:2]).tolist() if n>=j else None for j in (500,600,1400,1800,2500,3000)],
          early_end=n<=1800,action=z['actions'][4].tolist(),min_time=(g[:,20:22].argmin(0)/500).tolist(),ncontrol=len(control_log))
    return outrow,ref
def unit(work,d,role,i):
    spec=read(REG);proof=read(H/'verify/RESULT.json')
    records=read(H/'score/RESULT.json')['rows']
    raw={(v['key'],v['arm']):v for v in records}
    assert len(raw)==len(records)==512
    accum=[]
    for j in range(i,64,16):
        key=f'L{j:02d}';c=spec['cards'][key];ref=None;arms=[]
        assert c['index']==j and c['front_side']==(-1)**j and c['layout']==('ordinary','transition','ordinary','stress')[(j//4)%4]
        assert np.sign(c['org'][0][1]-c['pose'][1])==c['front_side']
        for arm in ARMS:
            guard();a,ref=_episode(H,raw[key,arm],c,proof[key],ref)
            arms.append(a)
        dx=[arms[k]['xy'][0][0]-arms[1]['xy'][0][0] for k in [2,3]]
        pair=bool(ref['match'][:,2].all() and all(abs(x)<=.0001 for x in dx))
        item=read(H/'matched/RESULT.json')['rows'][j]
        assert item['matched']==pair and item['i']==j
        np.testing.assert_allclose(item['dx'],dx,atol=1.e-12,rtol=0.)
        accum.append(dict(id=j,key=key,side=c['front_side'],layout=c['layout'],policy=c['policy_sha'][:5],cal=ref['match'].tolist(),windows=ref['trial'],arms=arms,dx=dx,matched=pair))
    return accum
def prior():
    assert _sha(REG)=='65c2af045d3dc33058bb2b94def6ea6dbe24ed9c8eb7e9374844582644746095'
    assert _sha(PRE/'LOCAL_READBACK.json')=='b97bb0bb7f1e57ecf1ce909596bee8fe9a35e14fba545a9f04a118c53518c5ae'
    assert _sha(H/'LOCAL_READBACK.json')=='47e585328a3b1689ebdd0e1bbf2af307a1a7e45eeb2055382f48693476e0627c'
    assert not (H/'STOP').exists() and not list(H.rglob('FAIL*'))
    info={};pins={}
    for p,auth,roles,n in [(PRE,D/'T1028_COUPLING_AUTHORIZATION.json',['extract','cold'],37),(H,REG,['center','measure','sequence'],58)]:
        guard();a=read(auth);assert _retired(a['service_pid'],a['service_ticks'])
        seal=_receipt(p,auth,guard)
        for k,v in a['inputs'].items():assert pins.setdefault(k,v)==v
        procs=list(p.rglob('START.json'));assert len(procs)==n
        for f in procs:
            b=read(f)
            assert b['auth']==_sha(auth) and _retired(b['pid'],b['ticks']) and b['cpu'] in CPUS
            assert read(f.parent/'END.json')['state']=='PASS'
        a0=read(p/'audit/RESULT.json')
        assert a0['state']=='AUDIT_PASS' and a0['actor_updates']==0
        ledgers={r:_ledger(p/r,read(p/r/'SAMPLING.json')) for r in roles}
        info[p.name]=dict(receipt=seal,ledgers=ledgers,exited=n,service=[a['service_pid'],a['service_ticks']])
    for j,(k,v) in enumerate(pins.items()):
        if j%64==0:guard()
        assert _sha(ROOT/k)==v,k
    assert read(H/'zero/RESULT.json')==read(H/'verify/RESULT.json')
    assert read(H/'audit/RESULT.json')['score_sha']==_sha(H/'score/RESULT.json')
    assert len(list(H.rglob('steps.u8')))==len(list(H.rglob('DONE.json')))==512
    assert len(list(H.rglob('clone_steps.u8')))==64
    assert read(H/'matched/RESULT.json')['measure_sha']==_sha(H/'measure/RESULT.json')
    assert (H/'matched/END.json').stat().st_mtime_ns<(H/'sequence/START.json').stat().st_mtime_ns
    return dict(previous=info,inputs_checked=len(pins))
def synthetic():
    ref=np.array([[-.3,-.31,1,0],[-.25,.31,1,0]])
    sequence=np.array([[changes(i,ref,k) for k in range(35)] for i in range(8)])
    assert not sequence[:,:4].any() and not sequence[:,30:].any()
    assert np.all(sequence[5:,18:30,0]==-.4) and np.all(sequence[4:,4:18,0]==.4)
    assert len(set(x.tobytes() for x in sequence))==8
    assert np.array_equal(control([0.,0.]),[0.,0.,1.25,1.25])
    return dict(arms=8,n=64,passed=True)
def main(role):
    if role=='prepare':
        assert not OUT.exists()
        info=prior()
        files=[HERE,E/'t1029_stats.py',E/'t1026_early.py',E/'t990_confirm.py',E/'t988_workers.py',REG,H/'LOCAL_READBACK.json',PRE/'LOCAL_READBACK.json',H/'matched/RESULT.json',PRE/'audit/RESULT.json',D/'T1029_MATCHED_PROTOCOL.md']
        OUT.mkdir();write(AUTH,dict(**info,inputs={base.pin(f):_sha(f) for f in files},fit=0,actor_updates=0,physics=0))
        return
    d=read(AUTH);s.leases.verify_inputs(d)
    def run():
        if role in ('zero','verify'):return synthetic()
        if role=='read':
            a=workers.supervise(OUT/role,d,role,HERE)
            rows=sorted([r for slot in a for r in slot],key=lambda r:r['id'])
            assert [r['id'] for r in rows]==list(range(64))
            return rows
        assert role=='check'
        from t1029_stats import evaluate
        rows=s.end('read')
        q=read(H/'audit/RESULT.json');assert not q['missing']
        totals=_counts([v for r in rows for v in r['arms']])
        assert q['totals']==totals and totals['steps']<=4300800 and q["aux_steps"]==204800
        by={arm:_counts([r['arms'][i] for r in rows]) for i,arm in enumerate(ARMS)}
        assert by==q['analysis']['by_arm']
        ledger=_ledger(OUT/'read',read(OUT/'read/SAMPLING.json'))
        return dict(state='AUDIT_PASS',totals=totals,by_arm=by,ledger=ledger,actor_updates=0,missing=0,auxiliary=204800,**evaluate(rows))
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
                if OUT.exists():write(OUT/('FAILURE_'+sys.argv[1]+'.json'),dict(error=traceback.format_exc()))
                raise

"""H independent reader. No rollout, intervention scheduler, or physical scorer import."""
from pathlib import Path
import math,hashlib,io,os,sys,fcntl,time,traceback
import numpy as np
from t990_confirm import _read,_receipt,_sha,_unpack,_ledger,_counts,_retired,_unroll,CPUS,ROOT
from t1026_early import s,workers,guard,write,read,R,D,E,base,fixed,t,feature
HERE=Path(__file__).resolve()
H=R/'t1027_intervention';PRE=R/'t1026_early';OUT=R/'t1027_evidence'
REG=D/'T1027_INTERVENTION_AUTHORIZATION.json';AUTH=OUT/'READBACK_INPUTS.json'
s.pilot.OUT=OUT;s.pilot.AUTH=AUTH
ARMS=['center','drive_a','drive_b','early','left_minus','left_plus','joint_minus','joint_plus']
# Separately specify interventions by position in this readout.
DELTA=[(0.,0.),(-.4,0.),(.4,0.),(.4,0.),(0.,-.31),(0.,.31),(.4,-.31),(.4,.31)]
def plain(x):
    return None if x is None else float(x)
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
    assert n>=600 and gap[2]>.15
    def mark(k):
        m=hashlib.sha256()
        for a in [z['initial'],z['goal'],z['states'][:k+1],z['poses'][:k+1],z['ids'][:k+1],z['actions'][:k],b[:100*k],g[:100*k+1]]:
            m.update(a.tobytes())
        return m.hexdigest()
    arm=ARMS.index(row['arm']);k=5 if arm in (1,2) else 4
    assert d['cal']['sha']==card['policy_sha']==('851888b5d0ea558f09f7575a4ce032de5c8906a3a9170e8e45e8725a0826dbd9' if card['index']%4<2 else '379cfb85e47e5ecf3d074302b096f8dee7044bcdefe806f5ebead58791b600e1')
    if ref is None:
        assert arm==0 and d['cal']['fork'] is None
        ref=dict(mark={j:mark(j) for j in (4,5)},actions=z['actions'][:6].copy(),x=feature(z['states'][:5],True))
    else:
        assert arm and k==d['cal']['fork']==row['k'] and ref['mark'][k]==mark(k)
        assert list(DELTA[arm])==d['cal']['delta']
        u=np.array(row['mu'])
        assert np.array_equal(np.tanh(u).astype('f4'),ref['actions'][k]) and np.array_equal(row['reference'],ref['actions'][k])
        assert np.array_equal(np.tanh(u+DELTA[arm]).astype('f4'),z['actions'][k]) and np.array_equal(z['actions'][k],row['action'])
        assert row['prefix_min']==float(g[:100*k+1,20:23].min())
    speed=[]
    for j in (300,400,500):
        v=5*math.fsum(math.dist(a,c) for a,c in zip(g[j:j+100,:2],g[j+1:j+101,:2]))
        assert abs(v-np.linalg.norm(np.diff(g[j:j+101,:2],axis=0),axis=1).sum()*5)<1e-10
        speed.append(v)
    assert float(g[:501,20:23].min())>=.05
    first=np.flatnonzero(g[:,20:23].min(1)<.05)
    outrow.update(gap=gap[:2],speed=speed,arm=ARMS[arm],first_breach=float(first[0]/500) if len(first) else None,
                  min_t=(g[:,20:22].argmin(0)/500).tolist(),action=z['actions'][k].tolist(),xy12=g[600,:2].tolist(),
                  rear_beams=[int((a==1).sum()) for a in z['ids'][:5]],pre_gap=float(g[:401,20:23].min()))
    return outrow,ref

def unit(work,d,role,i):
    spec=read(REG);proof=read(H/'verify/RESULT.json')
    records=read(H/'score/RESULT.json')['rows']
    raw={(v['key'],v['arm']):v for v in records}
    assert len(raw)==len(records)==640
    accum=[]
    for j in range(i,80,16):
        key=f'L{j:02d}';c=spec['cards'][key];ref=None;arms=[]
        assert c['index']==j and c['front_side']==(-1)**j and c['layout']==('stress' if j%8>=4 else 'ordinary')
        assert np.sign(c['org'][0][1]-c['pose'][1])==c['front_side']
        for arm in ARMS:
            guard();a,ref=_episode(H,raw[key,arm],c,proof[key],ref)
            arms.append(a)
        accum.append(dict(id=j,key=key,side=c['front_side'],layout=c['layout'],policy=c['policy_sha'][:5],x=ref['x'],arms=arms))
    return accum
def prior():
    assert _sha(REG)=='acb77ccbb4e55dcce39bbd9c2591bfbdcc0e173802722d7c23d05d689237b9fb'
    assert _sha(PRE/'LOCAL_READBACK.json')=='dbbc5249c8a07a95985cb412566e986c560edd39cb1d7e940c96080cfd1eccff'
    assert _sha(H/'LOCAL_READBACK.json')=='c09ebe2e48a16148759fcab648ecd76fb15a432f585378ae3c41b1be4f476efa'
    assert not (H/'STOP').exists() and not list(H.rglob('FAIL*'))
    info={};pins={}
    for p,auth,roles,n in [(PRE,D/'T1026_EARLY_AUTHORIZATION.json',['extract','cold'],37),(H,REG,['center','measure'],40)]:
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
    assert len(list(H.rglob('steps.u8')))==len(list(H.rglob('DONE.json')))==640
    a=read(H/'PREDICTIONS.json')
    assert _sha(H/'PREDICTIONS.json')=='99baae20ff8848767e4bed02ef44284b7839f6138d1254c3082cdf3277d3e131'
    assert _retired(a['pid'],a['ticks']) and not a['fit'] and a['prefix_seconds']==.8
    assert a['freeze']==_sha(PRE/'FROZEN.json')==read(REG)['frozen']
    assert a['center_sha']==_sha(H/'center/RESULT.json')
    assert read(H/'schedule/RESULT.json')['predictions']==_sha(H/'PREDICTIONS.json')
    assert a['issued_ns']<=(H/'PREDICTIONS.json').stat().st_mtime_ns+10000000
    assert (H/'PREDICTIONS.json').stat().st_mtime_ns<=(H/'schedule/START.json').stat().st_mtime_ns<(H/'measure/START.json').stat().st_mtime_ns
    return dict(previous=info,inputs_checked=len(pins),forecast=[a['pid'],a['ticks']],prediction_sha=_sha(H/'PREDICTIONS.json'))
def synthetic():
    assert len(ARMS)==len(set(zip([0,5,5,4,4,4,4,4],DELTA)))==8
    row=dict(outcome='collision',contact=1,stopped=False,steps=500,decisions=5,clear=False)
    assert _counts([row])['rear']==1
    return dict(roles=8,starts=80,tests=True)
def main(role):
    if role=='prepare':
        assert not OUT.exists()
        info=prior()
        files=[HERE,E/'t1027_stats.py',E/'t1026_early.py',E/'t990_confirm.py',E/'t988_workers.py',REG,H/'LOCAL_READBACK.json',PRE/'LOCAL_READBACK.json',H/'PREDICTIONS.json',PRE/'FROZEN.json',D/'T1026_EARLY_PROTOCOL.md']
        OUT.mkdir();write(AUTH,dict(**info,inputs={base.pin(f):_sha(f) for f in files},fit=0,actor_updates=0,physics=0))
        return
    d=read(AUTH);s.leases.verify_inputs(d)
    def run():
        if role in ('zero','verify'):return synthetic()
        if role=='read':
            a=workers.supervise(OUT/role,d,role,HERE)
            rows=sorted([r for slot in a for r in slot],key=lambda r:r['id'])
            assert [r['id'] for r in rows]==list(range(80))
            return rows
        assert role=='check'
        from t1027_stats import evaluate
        rows=s.end('read')
        q=read(H/'audit/RESULT.json');assert not q['missing']
        totals=_counts([v for r in rows for v in r['arms']])
        assert q['totals']==totals and totals['steps']<=5376000
        by={arm:_counts([r['arms'][i] for r in rows]) for i,arm in enumerate(ARMS)}
        assert by==q['analysis']['by_arm']
        ledger=_ledger(OUT/'read',read(OUT/'read/SAMPLING.json'))
        return dict(state='AUDIT_PASS',totals=totals,by_arm=by,ledger=ledger,actor_updates=0,missing=0,**evaluate(rows,read(H/'PREDICTIONS.json'),read(PRE/'FROZEN.json')))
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

"""New factorial panel independent reader. No rollout, intervention scheduler, or physical scorer import."""
from pathlib import Path
import math,hashlib,io,os,sys,fcntl,time,traceback
import numpy as np
from t990_confirm import _read,_receipt,_sha,_unpack,_ledger,_counts,_retired,_unroll,CPUS,ROOT
from t1035_risk import feature,fit,score,confirm,decision_equal
from t1006_readback import IdleGPU
from t1026_early import s,workers,guard,write,read,R,D,E,base,fixed,t
HERE=Path(__file__).resolve()
H=OUT=R/'t1071_cross'
REG=AUTH=D/'T1071_FACTOR_AUTHORIZATION.json'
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
    assert d['cal']['sha']==card['policy_sha']==('851888b5d0ea558f09f7575a4ce032de5c8906a3a9170e8e45e8725a0826dbd9' if (card['index']//4)%2==0 else '379cfb85e47e5ecf3d074302b096f8dee7044bcdefe806f5ebead58791b600e1')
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
    if contact is not None:
        # Apply contact convention to the minimum of the actual segment.
        event[-1,contact]=0.
    h=event[:1801].min(0).tolist();f=event[1801:].min(0).tolist() if n>1800 else None
    if contact is not None:(h if f is None else f)[contact]=0.
    assert (h if f is None else np.minimum(h,f).tolist())==gap[:2]
    def first(j):
        ids=np.flatnonzero(event[:,j]<.05)
        return int(ids[0]) if len(ids) else None
    outrow.update(prefix05=h05.hexdigest(),future=f,arm=ARMS[arm],gap=gap[:2],ncontrol=len(ctrl),threshold=[first(0),first(1)],
        xy=((g[[500,600,1400],:2]-g[0,:2])*1000).tolist(),rate=float((g[1400,11:13]-g[500,11:13]).mean()/1.8),
        mean_cmd=float(ctrl[5:14,2:].mean()),pre=h,upper=g[:,26:28].min(0).tolist(),
        seed_action=z['actions'][4].tolist(),velocity=[float((g[k,0]-g[k-100,0])/.2) if n>=k else None for k in [200,500,1400,1800,1900,2500,3000]])
    h10=hashlib.sha256()
    for x in (z['states'][:6],z['poses'][:6],z['actions'][:5],z['ids'][:6],b[:500],g[:501]):
        h10.update(x.tobytes())
    outrow.update(prefix10=h10.hexdigest(),third=gap[2],
                  obs19=hashlib.sha256(z['states'][:19].tobytes()).hexdigest())
    return outrow,ref
def loc(i,j):
    if j==0:role='center';n=i
    elif j<3:role='measure';n=2*i+j-1
    else:role='sequence';n=i
    block,offset=divmod(n,16)
    return H/role/f'slot{(offset-block)%16}'/str(block)

def reconstruct(d,pred):
    audit=s.end('audit');proof=s.end('verify')
    assert audit['state']=='AUDIT_PASS' and not audit['missing'] and proof==s.end('zero')
    raw={(v['key'],v['arm']):v for v in s.end('score')['rows']}
    assert len(raw)==len(list(OUT.rglob('steps.u8')))==256
    cards=d['cards'];rows=[]
    for i in range(64):
        guard();key=f'L{i:02d}';c=cards[key];ref=None;arms=[]
        m=cards[f'L{i^1:02d}'];q=cards[f'L{i^2:02d}']
        assert (c['index'],c['family'],c['variant'],c['front_side'])==(i,i//8,(i//2)%2,(-1)**i)
        twin=cards[f'L{i^32:02d}']
        assert c['geometry']==i//8%4 and c['front_level']==i//32
        assert all(c[k]==twin[k] for k in c if k not in ('index','family','front_level','paths'))
        assert c['paths'][1:]==twin['paths'][1:] and c['paths'][0][0]==twin['paths'][0][0]
        assert (abs(c['paths'][0][1][2])<abs(twin['paths'][0][1][2]))==(i<32)
        peer=cards[f'L{i^4:02d}']
        assert c['controller']==(i//4)%2 and peer['controller']!=c['controller']
        assert all(c[k]==peer[k] for k in c if k not in ('index','controller','policy_sha'))
        assert c['policy_sha']!=peer['policy_sha'] and c['stratum']==(i//8)%4
        assert c['radii']==m['radii'] and c['policy_sha']==m['policy_sha']
        for k in ('pose','org','goal'):
            np.testing.assert_array_equal(np.asarray(c[k])*([1,-1,1] if k=='pose' else [1,-1]),m[k])
        for x,y in zip(c['paths'],m['paths'],strict=True):np.testing.assert_array_equal(np.array(x)*[1,1,-1],y)
        assert all(c[k]==q[k] for k in c if k not in ('index','variant','paths'))
        assert c['paths'][::2]==q['paths'][::2] and c['paths'][1][0]==q['paths'][1][0]
        assert c['paths'][1][0][0]==1 and c['paths'][1][1][:2]==q['paths'][1][1][:2]
        assert (abs(c['paths'][1][1][2])<abs(q['paths'][1][1][2]))==(c['variant']==0)
        for j,k in enumerate(ARMS):
            guard();r=raw[key,k];assert ROOT/r['source']==loc(i,j)
            a,ref=_episode(H,r,c,proof[key],ref);arms.append(a)
        assert arms[2]['pre']==arms[3]['pre'] and arms[2]['obs19']==arms[3]['obs19']==pred[i]['obs19']
        rows.append(dict(i=i,controller=c['controller'],family=c['family'],side=c['front_side'],variant=c['variant'],arms=arms))
    for i,r in enumerate(rows):
        for a,b in zip(r['arms'],rows[i^32]['arms'],strict=True):assert a['prefix05']==b['prefix05']
        for a,b in zip(r['arms'],rows[i^2]['arms'],strict=True):assert a['prefix10']==b['prefix10']
    assert _counts([a for r in rows for a in r['arms']])==audit['totals']
    assert {k:_counts([r['arms'][j] for r in rows]) for j,k in enumerate(ARMS)}==audit['analysis']['by_arm']
    return rows

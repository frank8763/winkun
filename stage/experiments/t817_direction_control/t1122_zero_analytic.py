"""Post-rejection checks only. Read sealed cards, no model calls or dynamics."""
import math
import os
from pathlib import Path
import traceback
import numpy as np
import t1091_r1_exporter as x

U = x.RUNS / 't1122_local_action_preflight'
V = x.RUNS / 't1122_local_action_preflight_v2'
O = V / 'geometry_audit'
D = x.DOC / 'T1122_LOCAL_ACTION_PROTOCOL.md'
SUP = x.RUNS / 't1098_readout/preflight/support_contract.json'
GEO = x.RUNS / 'memory_weighted_fork/vehicle_geometry_topology'
OLD = [x.RUNS / s / 'REGISTRATION.json' for s in ['t1097_returns', 't1100_timing', 't1109_fork']]
PROTOCOL = x.DOC / 'T1122_ZERO_AUDIT_PROTOCOL.md'
FILES = [U / 'RESULT.json', V / 'FAILURE_RECEIPT.json']
SCENE = [x.V1 / 'assets' / s for s in ['phase10_original_scene.mjb', 'phase10_original_scene_state.npz']]


def rel(p):
    return str(p.relative_to(x.ROOT))


def save(p, payload):
    with p.open('xb') as f:
        f.write(payload)


def provenance():
    pinned = [D, PROTOCOL, SUP, *OLD, *SCENE, GEO / 'main_result.json', GEO / 'audit_result.json',
              x.ENV, x.EX / 'retention_memory/resource_isolation.py',
              *(x.HERE / name for name in ['t1091_r1_exporter.py', 't1091_r1_native_export.py',
                't899_mit.py', 't915_pair.py', 't1096_geometry_audit.py', 't1106_independent.py',
                't947_range.py', 't946_geometry.py']),
              *x.HERE.glob('t1122*.py'), *(p for d in [U,V] for p in d.iterdir() if p.is_file())]
    assert x.sha(PROTOCOL) == 'fe41ce86c81435c6b497678261328ff4ec4210c2294550defe36410f811e498c'
    assert all(x.sha(f) == x.read(OLD[0])['sources'][rel(f)] for f in SCENE)
    reg = dict(pins={rel(p):x.sha(p) for p in sorted(set(pinned))},
               cap=dict(static_forward=16, physics=0, seconds_per_stage=210, bytes=4*2**20),
               **x.BASE, **x.identity())
    x.write(O/'REGISTRATION.json',reg)
    for i, d in enumerate((U,V),1):
        snapshot = O / f'v{i}_protocol_snapshot.md'
        save(snapshot, D.read_bytes().split(f'## v{i}'.encode())[0].rstrip()+b'\n')
        lines = (d / 'SHA256.txt').read_bytes().splitlines(keepends=True)
        rc = x.read(d / 'LOCAL_READBACK.json')
        old = O / f'v{i}_original_SHA256.txt'
        save(old,b''.join(lines[:rc['files']]))
        assert x.sha(old) == rc['sha256_list']
        for line in lines:
            digest,key = line.decode().strip().split('  ')
            path = x.ROOT / key
            assert x.sha(snapshot if path==D else path) == digest
        assert rc['result_sha'] == x.sha(FILES[i-1])
    x.write(O/'INCIDENTS.json',dict(
        provenance='Observed console failures summarized after the fact. No original traceback files were produced.',
        lock='An outer lock conflicted with the nonblocking inner lock before v2 output creation.',
        design='The v2 feasibility count assertion stopped before any physical step. Receipt reconstructed by closeout.',
        verifier='First independent card check interchanged V0 and V1. Corrected mapping verified against sealed cards.',
        semantics='Both variants change world y velocity, not longitudinal x. Slot 1 is the second role, not necessarily behind.',
        hash='Protocol appended twice. Both historical protocol prefixes and the six-line v2 list match the original SHA-256 receipts. Live-path checks fail on the protocol.',
        independence='INDEPENDENT_FAILURE_RECHECK.json is same-process bookkeeping. INDEPENDENT_VERIFY.json is the separate verifier.',
        decision='STOP_BEFORE_PHYSICAL'))
    return reg


def key(c):
    return tuple(tuple(round(v,10) for v in part) for part in [c['pose'],c['goal'],*c['origin'],c['radius']])


def main(g):
    assert not O.exists()
    O.mkdir()
    reg = provenance()
    source = x.read(GEO/'main_result.json')
    assert source == x.read(GEO/'audit_result.json')
    chassis = next(z for z in source['geometries'] if z['name']=='chassis_collision')
    assert chassis['center_body_m']==[0,0,0] and np.array_equal(chassis['axes_body'],np.eye(3))
    hx,hy,hz = chassis['size_m']
    old = [c for p in OLD for c in x.read(p)['cards'].values()]
    prior = {key(c) for c in old}
    names = {c['layout'] for c in old}
    train = x.read(SUP)
    cloud = np.asarray(train['train_actions'])
    assert cloud.shape==(677,2) and len(np.unique(cloud,axis=0))==677
    mat = np.linalg.norm(cloud[:,None,:]-cloud[None,:,:],axis=2)
    np.fill_diagonal(mat,np.inf)
    rank=math.ceil(.95*len(cloud))
    radius=float(np.sort(mat.min(1))[rank-1])
    assert rank==train['rank'] and abs(radius-train['d_max'])<1e-12
    data = [x.read(p) for p in FILES]
    assert data[0]['actions']==data[1]['actions']
    act=np.asarray(data[0]['actions'],dtype=np.float32).astype(float)
    assert act.shape==(9,2) and len(np.unique(act,axis=0))==9
    distances=np.linalg.norm(act[:,None,:]-cloud[None,:,:],axis=2).min(1)
    support=dict(radius=radius,rank=rank,train=len(cloud),actions=act.tolist(),
                 distances=distances.tolist(),inside=int(sum(distances<=radius)),actual_actor='NOT_TESTED')
    cards={}
    for version,r in enumerate(data,1):
        assert len(r['families'])==4 and len(r['cards'])==8
        for family in r['families']:
            lo,hi=[r['cards'][family+f'-V{k}'] for k in (0,1)]
            assert all(lo[z]==hi[z] for z in lo if z not in ('speed','velocity'))
            assert lo['velocity'][0]==hi['velocity'][0] and lo['velocity'][2:]==hi['velocity'][2:]
            assert lo['velocity'][1][0]==hi['velocity'][1][0]==0
            assert abs(lo['velocity'][1][1])<abs(hi['velocity'][1][1])
        for name,c in r['cards'].items():
            g.check()
            assert c['pose'][2]==0 and c['limit']==900 and c['radius'][:2]==[.22,.22]
            a,b=np.asarray(c['origin'][:2])-c['pose'][:2]
            f,s=np.asarray(c['velocity'][:2])
            assert f[0]==s[0]==0
            meet=float((a[1]-b[1])/(s[1]-f[1]))
            cap=.002*c['limit']
            moment=max(0.,min(cap,meet))
            closest=int(round(moment*500))
            proxy=1000*math.dist(a+closest*.002*f,b+closest*.002*s)-650
            assert abs(proxy-r['geometry_upper_mm'][name])<1e-9
            gaps=[1000*(math.hypot(max(abs(px)-hx,0),max(abs(py)-hy,0))-rr)
                  for (px,py),rr in zip([a,b],c['radius'][:2])]
            assert all(abs(p[0])>hx or abs(p[1])>hy for p in (a,b))
            cards[name]=dict(version=version,second_x_mm=float(1000*b[0]),gap_mm=gaps,
                overlap=[bool(v<0) for v in gaps],meet_s=meet,in_window=0<=meet<=cap,
                closest_tick=closest,screen_mm=proxy,split=c['split'],prior_geometry=key(c) in prior,
                prior_family=c['family'] in names)
    assert all(x.sha(x.ROOT/p)==h for p,h in reg['pins'].items())
    x.write(O/'ANALYTIC.json',dict(cards=cards,support=support,registration=x.sha(O/'REGISTRATION.json'),
            prior_cards=len(old),physics=0,decision='STOP_BEFORE_PHYSICAL',resources=g.stats(),**x.BASE,**x.identity()))
    print('analytic complete',len(cards),g.stats())


if __name__=='__main__':
    with x.locked():
        g=x.Guard()
        assert not O.exists()
        try:
            main(g)
        except Exception:
            if O.exists():
                x.write(O/'ERROR_ANALYTIC.json',dict(trace=traceback.format_exc(),**x.identity()))
            raise

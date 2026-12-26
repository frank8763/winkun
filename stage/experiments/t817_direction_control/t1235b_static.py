"""Static attribution at one boundary only. Never reads a raw tick log."""
from t1178_control import *
import itertools, math,re,numpy as np
from t1165_compare import match
A=R/'t1235a_geometry_check'
B=R/'t1235_action_timing'
C=R/'t1234_train_two_windows'
M=R/'t1128_factory/ASSEMBLY_CONTRACT.json'
CARDS=R/'t1167_train_capture/REGISTRATION.json'
P=D/'T1235B_STEER_GEOMETRY.md'
PRIOR='63e00fe44f82a52adb2cda12c1a90c5b0c4048900d4048cf2422f627ac47a6a1'
def ledger(p):return {s[66:]:s[:64] for s in p.read_text().splitlines() if s}
def freeze():
    pins={};ids=set()
    for d,expected in [(A,'b966945b02d420b50f60c677419a77ba4172e95ef2b40ed0c8a8f603a8be958f'),(C,'bd70393aa573b191d59ab88936c1058b9b0e1e166129a67b7471039140e02895')]:
        assert sha(d/'RECEIPT.sha256')==expected
        pins[rel(d/'RECEIPT.sha256')]=expected
        pins.update(ledger(d/'RECEIPT.sha256'));verify(pins)
        for k,v in ledger(d/'SHA256.txt').items():
            if k.endswith('decisions.jsonl') or (ROOT/k).parent in (A,B,C,E) or ROOT/k in (M,CARDS):pins[k]=v
        verify(pins)
        ids.update(map(tuple,load(d/'REGISTRATION.json')['retired']))
        for f in [d/'REGISTRATION.json',d/'LOCAL_READBACK.json',*d.glob('*_IDENTITY.json'),*d.glob('INCIDENT.json')]:
            z=load(f);ids.add((z['pid'],z['ticks']))
    files=load(C/'REGISTRATION.json')['source']['files']
    assert len(files)==1528 and set(files.values())=={s for s in pins if s.endswith('decisions.jsonl')}
    assert not any(k.endswith('ticks.jsonl.gz') for k in pins)
    assert rel(CARDS) in pins and rel(M) in pins
    return pins,ids,dict(files=files,training_authorized=False,posthoc=True)
def boundary(path,ind):
    with (ROOT/path).open('rb') as f:
        line=next(itertools.islice(f,6,None))
    if ind:
        q,=re.findall(rb'"qpos":(\[[^\]]+\])',line)
        assert b'"k":6' in line and b'"step":600' in line
        q=json.loads(q)
    else:
        o=json.loads(line)
        assert o['k']==6 and o['frame']['step']==600 and abs(o['frame']['time']-1.2)<=1e-9
        q=o['frame']['qpos']
    assert len(q)>=13 and all(math.isfinite(v) for v in q)
    return q[:13]
def forecast_free(src,ind):
    keys=sorted(src['files']);model=load(M)
    cards=load(CARDS)['cards']
    poses={}
    for j,k in enumerate(keys):
        if j%256==0:health()
        assert cards[k.rsplit('-B',1)[0]]['split']=='TRAIN'
        poses[k]=boundary(src['files'][k],ind)
    ref=[k.rsplit('-B',1)[0]+'-B0' for k in keys]
    if ind:
        from t1179_cold import geometry
        points=[];mixed=[]
        fields=[[0,1,2],[3,4,5,6],[7,9],[8,10,11,12]]
        for n,b in zip(keys,ref,strict=True):
            card=cards[n.rsplit('-B',1)[0]]
            xy=[[x+1.2*vx,y+1.2*vy] for (x,y),(vx,vy) in zip(card['origin'][:2],card['velocity'][:2])]
            for mask in range(16):
                q=list(poses[b])
                for i,ff in enumerate(fields):
                    if (1<<i)&mask:
                        for j in ff:q[j]=poses[n][j]
                points.append(xy);mixed.append(q)
        q=np.asarray(mixed);xy=np.asarray(points)
        geom=np.stack([geometry(q,xy[:,i],.22,model) for i in (0,1)],1)
        minima=geom.min((1,2)).reshape(-1,16)*1000
        out={}
        for name,v,z in zip(keys,minima,geom.reshape(-1,16,2,5)):
            pieces=[[] for _ in range(4)]
            for order in itertools.permutations(range(4)):
                mask=0
                for index in order:
                    add=mask|(1<<index)
                    pieces[index].append(v[add]-v[mask]);mask=add
            out[name]=[v.tolist(),[math.fsum(col)/24 for col in pieces],(z[15]*1000).tolist()]
    else:
        from t1179_main import geometry,Device
        dev=Device();t=dev.t;t.set_num_threads(1)
        q=np.asarray([poses[k] for k in keys]);base=np.asarray([poses[k] for k in ref])
        bits=np.array([1,1,1,2,2,2,2,4,8,4,8,8,8])
        mixed=np.where((np.arange(16)[:,None]&bits)>0,q[:,None],base[:,None])
        cards0=[cards[k[:-3]] for k in ref]
        xy=np.array([v['origin'][:2] for v in cards0])+np.array([v['velocity'][:2] for v in cards0])*(600/500)
        pts=np.repeat(xy[:,None,:,:],16,axis=1).reshape(-1,2)
        geom=geometry(dev,np.repeat(mixed.reshape(-1,13),2,axis=0),pts,np.full(len(pts),.22),model).reshape(-1,16,2,5)
        val=dev.tensor(geom).amin((2,3))*1000
        weights=np.zeros((16,4))
        for n in range(16):
            for j in range(4):
                sub=n&~(1<<j)
                size=bin(sub).count('1')
                weights[n,j]=(1 if n!=sub else -1)/(4*math.comb(3,size))
        phi=val@dev.tensor(weights)
        out={k:[m,p,z] for k,m,p,z in zip(keys,val.tolist(),phi.tolist(),(geom[:,15]*1000).tolist(),strict=True)}
    assert max(abs(math.fsum(phi)-(v[15]-v[0])) for v,phi,_ in out.values())<=1e-9
    return out
def compare(out):
    a=load(out/'INDEPENDENT.json');b=load(out/'MAIN.json')
    assert a['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
    stat=dict(exact=0,numeric=0,max_error=0.)
    match(a['items'],b['items'],stat)
    rows=a['items']
    orig=load(A/'INDEPENDENT.json')
    verify(orig['arrays'])
    source=orig['findings']
    pre=np.load(A/'INDEPENDENT.npy',allow_pickle=False)
    offset=0;d={};err=[];raw_err=[]
    assert list(source['row_order'])==sorted(rows)
    for k,n in source['row_order'].items():
        assert n>=100
        obs=pre[offset+99];offset+=n
        full=rows[k][0][15]
        err.append(abs(full-min(obs[2:4])));raw_err.append(abs(full-min(obs[:2])))
        d[k]=float(min(obs[:2]))
    assert offset==len(pre)
    groups=load(out/'SEAL.json')['groups']
    results={}
    for names in groups.values():
        lo=min(names,key=lambda k:rows[k][0][15]);hi=max(names,key=lambda k:rows[k][0][15])
        a,b=rows[lo],rows[hi]
        parts=[y-x for x,y in zip(a[1],b[1])]
        delta=b[0][15]-a[0][15]
        assert abs(delta-math.fsum(parts))<1e-9
        results[lo.rsplit('-B',1)[0]]=dict(lo=lo,hi=hi,components=parts,spread=delta,
           roles_and_parts=[list(map(int,np.unravel_index(np.argmin(g[2]),(2,5)))) for g in (a,b)],
           logged=d[hi]-d[lo],dominant=int(np.argmax(abs(np.array(parts)))),minima=[a[0][15],b[0][15]])
    return dict(groups=results,agreement=stat,max_prior_projection_difference=float(max(err)),
        max_native_discrepancy=float(max(raw_err)),prior_agreement_1e9=bool(max(err)<=1e-9),
        fields=['xyz','attitude','steer','spin'],largest_component=[sum(v['dominant']==j for v in results.values()) for j in range(4)],
        training_authorized=False,full_trajectory_check='INCOMPLETE_T1235A')
def main():
    role=os.getenv('STAGE_ROLE')
    if not role:
        return launch('T1235B','t1235b_step600',P,PRIOR,freeze,[[m,'t1235b_static.py'] for m in ['SEAL','INDEPENDENT','MAIN','RESULT']],
                      dict(MiB=48,step=600,arms=1528,static_combinations=24448,training=False))
    out=start(role)
    if role=='SEAL':
        z=load(B/'SEAL.json');verify(z['previous_forecast_hashes'])
        assert len(z['groups'])==72 and load(A/'INCIDENT.json')['outcome']=='INCOMPLETE'
        finish(out,role,'PRIOR_FROZEN',groups=z['groups'])
    elif role in ('INDEPENDENT','MAIN'):
        assert (out/'SEAL.json').is_file()
        if role=='INDEPENDENT':assert not (out/'MAIN_START.json').exists()
        finish(out,role,'STATIC_DECOMPOSITION',items=forecast_free(load(out/'REGISTRATION.json')['source'],role=='INDEPENDENT'))
    else:finish(out,role,'BOUNDARY_ONLY',**compare(out))
if __name__=='__main__':main()

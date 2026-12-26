"""Proposed k6 commands only. No trajectory, event or reward is generated."""
from t1178_control import *
from t1240_response import resource
from t1290_motion import poolmap
from fractions import Fraction as F
import math,re,struct,itertools
import numpy as np
W=R/'t1173_strict_w'
U=R/'t1168_real_support'
M=R/'t1098_readout/preflight/manifest.jsonl'
SPL=R/'t1097_returns/split_manifest.json'
H=R/'t1236_handoff_feasibility'
CAP=.059487946491457305
EPS=2**-24
def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def select(raw,key):
    i,=[m.end() for m in re.finditer('"'+key+r'"\s*:\s*',raw)]
    return json.JSONDecoder().raw_decode(raw,i)[0]
def roster():
    fs=sorted(select(SPL.read_text(),'TRAIN'))
    assert len(fs)==len(set(fs))==32
    assert all(int(hashlib.sha256(('T1091-R1-layout-split-v1|'+n).encode()).hexdigest(),16)%100<60 for n in fs)
    return fs
def records(cold):
    f='INDEPENDENT.json' if cold else 'TRAIN.json'
    cloud=select((W/f).read_text(),'cloud')
    assert len(cloud)==2105
    meta={};seen=set()
    for line in M.open('r'):
        if '"split":"TRAIN"' not in line:continue
        if cold:
            h=select(line,'observation_hash');p=select(line,'action_normalized')
            ep=select(line,'episode_id');k=select(line,'decision_index')
        else:
            h=re.search(r'"observation_hash":"([0-9a-f]+)"',line)[1]
            p=list(map(float,line.split('"action_normalized":[',1)[1].split(']',1)[0].split(',')))
            ep=line.split('"episode_id":"',1)[1].split('"',1)[0];k=int(line.split('"decision_index":',1)[1].split(',',1)[0])
        assert len(h)==64 and len(p)==2
        seen.add((h,*p))
        if k==6 and ep.endswith('-V0-B0'):
            meta[ep]=(h,p,select(line,'sensor_steps'),select(line,'mirror_id'),select(line,'source'))
    assert len(seen)==2214
    for folder,n in ((U,4266),(W,5498)):
        # Read just the identity prefix of each array. Do not decode its labels.
        raw=(folder/f).read_text()
        pairs=re.findall(r'"T1097-F\d+-V\d+-B\d+:\d+"\s*:\s*\[\s*"([a-f0-9]{64})"\s*,\s*\[([^\]]+)\]',raw)
        for h,action in pairs:
            x,y=json.loads('['+action+']') if cold else map(float,action.split(','))
            seen.add((h,x,y))
        assert len(seen)==n,(folder,n,len(seen))
    return cloud,meta,seen
def clocks(fs,meta,out,cold):
    paths=load(out/'REGISTRATION.json')['source']['prefixes']
    def one(pair):
        i,n=pair;ep=n+'-V0-B0';file=ROOT/paths[ep]
        with file.open('rb') as f:ds=[json.loads(z) for z in itertools.islice(f,7)]
        if len(ds)!=7 or ep not in meta:return [ep,None]
        h,p,st,m,files=meta[ep]
        assert files[rel(file)]==sha(file) and m==i%2
        assert all(z['k']==j and z['query']==z['command']['a'] and z['command']['source']=='frozen' for j,z in enumerate(ds))
        frames=[z['frame'] for z in ds]
        assert st==[x['step'] for x in frames[1:]]==[100,200,300,400,500,600]
        assert all(abs(x['time']-j/5)<1e-9 and len(x['packet'])==120 for j,x in enumerate(frames))
        if cold:
            packets=[x['packet'] for x in frames[-6:]]
            assert digest(packets)==h==ds[6]['observation_hash']
        else:
            history='['+','.join(json.dumps(ds[k]['frame']['packet'],separators=(',',':')) for k in range(1,7))+']'
            assert hashlib.sha256(history.encode()).hexdigest()==h==ds[-1]['observation_hash']
        assert ds[6]['query']==p and digest(p)==ds[-1]['action_hash']
        return [ep,h]
    return dict(poolmap(list(enumerate(fs)),one,out))
def rational():
    h,w=F(17,200),F(24,275);e=F(1,2**24)
    x=[F(2,25)+i*h for i in range(9)]
    y=[F(-24,25)+i*w for i in range(23)]
    def box(a,b,c,d):
        return list(itertools.product([a-e,b+e],[c-e,d+e]))
    blocks=[]
    for (a,b),(c,d) in itertools.product(zip(x,x[1:]),zip(y,y[1:])):
        blocks.append(box(a+h/8,b-h/8,c,d)+box(a,b,c+w/8,d-w/8))
    for a,b in itertools.product(x,y):
        blocks.append(box(max(a-h/8,x[0]),min(a+h/8,x[-1]),max(b-w/8,y[0]),min(b+w/8,y[-1])))
    return blocks
def numeric():
    west,south=.08,-.96;dx,dy=.68/8,1.92/22
    signs=list(itertools.product((-1.,1.),repeat=2))
    blocks=[]
    for z in range(176):
        i,j=divmod(z,22);x=west+dx*(i+.5);y=south+dy*(j+.5)
        blocks.append([[x+u*(dx*a+EPS),y+v*(dy*b+EPS)] for a,b in [(.5,.375),(.375,.5)] for u,v in signs])
    for z in range(207):
        i,j=divmod(z,23);x=west+dx*i;y=south+dy*j
        blocks.append([[min(.76,max(.08,x+u*dx/8))+u*EPS,min(.96,max(-.96,y+v*dy/8))+v*EPS] for u,v in signs]*2)
    return blocks
def cpu(out,pts):
    v=np.array(pts);blocks=rational()
    def row(corners):
        distances=np.zeros(len(v))
        for a,b in corners:
            np.maximum(distances,(v[:,0]-float(a))**2+(v[:,1]-float(b))**2,out=distances)
        return np.sqrt(distances)
    ds=np.array(poolmap(blocks,row,out))
    def nn(pt):
        d=np.square(v[:,0]-pt[0])+np.square(v[:,1]-pt[1])
        return math.sqrt(float(min(d[d>0])))
    q=sorted(poolmap(pts,nn,out))[(95*len(pts)+99)//100-1]
    return ds,q
def gpu(out,pts):
    import torch as t
    assert t.cuda.is_available()
    x=t.tensor(pts,device='cuda',dtype=t.float64)
    y=t.tensor(numeric(),device='cuda',dtype=t.float64)
    d=t.linalg.vector_norm(x[None,:,:]-x[:,None,:],dim=-1)
    d.fill_diagonal_(float('inf'))
    q=t.kthvalue(d.amin(dim=0),math.ceil(.95*len(pts))).values.item()
    blocks=t.linalg.vector_norm(y[:,:,None,:]-x[None,None,:,:],dim=-1).amax(dim=1)
    return blocks.cpu().numpy(),q
def greedy_cpu(matrix,base,candidates):
    left=set(range(len(matrix)))
    cover=[set(np.flatnonzero(col).tolist()) for col in matrix.T]
    for idx in base:left-=cover[idx]
    chosen=[];initial=len(left)
    while left:
        score,neg=max((len(left & cover[i]),-i) for i in candidates)
        if not score:break
        chosen.append(-neg);left-=cover[-neg]
    return chosen,initial,sorted(left)
def greedy_main(matrix,base,candidates):
    need=~matrix[:,base].any(axis=1);initial=int(need.sum())
    chosen=[];arr=matrix[:,candidates]
    while need.any():
        counts=arr[need].sum(axis=0);idx=int(counts.argmax())
        if counts[idx]==0:break
        need=need & ~arr[:,idx];chosen.append(candidates[idx])
    return chosen,initial,np.flatnonzero(need).tolist()
def bounds(ds,indices,pts,cold,limit):
    cert=[]
    if cold:boxes=rational()
    for j,row in enumerate(ds):
        possible=[i for i in indices if row[i]<=limit]
        if not possible:
            cert.append(None);continue
        i=min(possible)
        if cold:
            x,y=map(F,pts[i])
            sq=max((a-x)**2+(b-y)**2 for a,b in boxes[j])
            assert sq<=min(F(11,200),F(CAP))**2
            rad=math.sqrt(sq)
        else:rad=float(row[i])
        cert.append([i,rad])
    return cert
def design(out,cold):
    fs=roster();cloud,meta,seen=records(cold)
    hs=clocks(fs,meta,out,cold)
    allpt=sorted({(x,y) for fam,k,x,y in cloud})
    assert len(allpt)==1731 and all(fam in fs and k in (5,6) for fam,k,x,y in cloud)
    ids={p:i for i,p in enumerate(allpt)}
    mirrors=[sorted({ids[(x,y)] for fam,k,x,y in cloud if k==6 and fs.index(fam)%2==m}) for m in range(2)]
    assert len(set(mirrors[0]+mirrors[1]))==1041
    ds,q=(cpu if cold else gpu)(out,allpt)
    assert ds.shape==(383,1731) and np.isfinite(ds).all()
    r=min(CAP,q);limit=min(.055,r)
    def f32(x):return struct.unpack('!f',struct.pack('!f',x))[0] if cold else float(np.float32(x))
    candidates=[i for i,(x,y) in enumerate(allpt) if .08-EPS<=x<=.76+EPS and abs(y)<=.96+EPS and x==f32(x) and y==f32(y)]
    result=[];conflicts=[];missing=[k for k,v in hs.items() if v is None]
    for m,base in enumerate(mirrors):
        resource(out)
        selected,left,holes=(greedy_cpu if cold else greedy_main)(ds<=limit,base,candidates)
        plan=[]
        for j,i in enumerate(selected):
            fam=fs[2*(j%16)+m];ep=fam+'-V0-B0';p=allpt[i];key=(hs[ep],*p)
            if key in seen:conflicts.append([m,j,ep,i])
            seen.add(key);plan.append([ep,i])
        assert len(selected)<=383 and len(set(base+selected))==len(base)+len(selected)
        cert=bounds(ds,base+selected,allpt,cold,limit)
        assert holes==[i for i,v in enumerate(cert) if v is None]
        result.append(dict(existing=base,initial_missing=left,plan=plan,holes=holes,certificate=cert,
                           peak=max((v[1] for v in cert if v),default=None)))
    n=sum(len(z['plan']) for z in result)
    budget=dict(commands=n,steps=900*n,queries=9*n,zero_queries=64,total_MiB=n+196+48)
    ready=not (missing or conflicts or any(z['holes'] for z in result)) and r==CAP and n<=766 and budget['total_MiB']<=1024
    return dict(actions=allpt,candidates=len(candidates),sides=result,budget=budget,clocks=hs,duplicate=conflicts,
                missing=missing,old_identities=5498,q95=q,radius=r,ready=ready)

def lines(out,cold):
    from t1307_graph import independent,tensor
    seal=load(out/'SEAL.json');verify(seal['files'])
    z=load(out/('INDEPENDENT.json' if cold else 'MAIN.json'))['design']
    sup=load(H/('COLD_SUPPORT.json' if cold else 'MAIN_SUPPORT.json'))
    assert not sup['tick_labels_read'] and sup['radius']==CAP
    source={k:[row['a'],row['b']] for k,row in sorted(sup['edges'].items()) if row['k']==6}
    assert len(source)==416 and not any(sup['edges'][k]['same'][4] for k in source)
    ids=[set(s['existing'])|{i for ep,i in s['plan']} for s in z['sides']]
    inside={k:all(.08-EPS<=x<=.76+EPS and abs(y)<=.96+EPS for x,y in pair) for k,pair in source.items()}
    tables={}
    for tag,idx in [('union',ids[0]|ids[1]),('even',ids[0]),('odd',ids[1])]:
        resource(out)
        pts=np.array([z['actions'][i] for i in sorted(idx)],dtype='f8')
        edges=list(source.values())
        if cold:values=poolmap(edges,lambda pair:independent(pts,pair,z['radius']),out)
        else:values=tensor(pts,edges,z['radius'],'cuda')
        assert len(values)==416
        rows=dict(zip(source,values))
        assert all((not a[3] or a[2]) and a[3]==(a[5]==0) for a in values)
        if z['ready']:assert all(rows[k][3] for k in source if inside[k])
        tables[tag]=dict(points=len(pts),covered=sum(v[3] for v in values),ends=sum(v[2] for v in values),
            failed=[k for k,v in rows.items() if not v[3]],rows=rows)
    return dict(tables=tables,inbox=inside,inside=sum(inside.values()),hypothesis=bool(z['ready'] and tables['union']['covered']==416))

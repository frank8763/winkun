"""Allowlisted decision data and predictions only."""
from t1210b_control import *
from t1091_r1_cold import check_units,hash_obj
def scalar(b):
    def val(k,s):return json.loads(re.findall(b'"'+k+b'":('+s+b')',b)[0])
    tail=b.split(b'"packet":')[1].split(b'"query":')[0]
    return (val(b'k',rb'\d+'),int(re.findall(rb'"step":(\d+)',tail)[-1]),
        float(re.findall(rb'"time":([-+.eE0-9]+)',tail)[-1]),val(b'packet',rb'\[[^\]]+\]'),
        val(b'a',rb'\[[^\]]+\]'),[val(k,rb'"[0-9a-f]{64}"') for k in [b'observation_hash',b'action_hash']] if b'"action_hash":' in b else [])
def vector(b):
    def get(k):return b.partition(b'"'+k+b'":')[2]
    def flat(k):return json.loads(get(k).split(b']',1)[0]+b']')
    f=get(b'packet').partition(b'"query":')[0]
    def end(k):return f.rpartition(b'"'+k+b'":')[2].split(b',')[0].split(b'}')[0]
    k=int(get(b'k').partition(b',')[0])
    return k,int(end(b'step')),float(end(b'time')),flat(b'packet'),flat(b'a'),([] if k<5 else
        [get(key).split(b'"')[1].decode() for key in [b'observation_hash',b'action_hash']])
def digest(x,typ):
    z=np.asarray(x,dtype=typ).copy();z[z==0]=0
    return hashlib.sha256(z.tobytes()).hexdigest()
def geometric(cold,x,fold,gs):
    if cold:
        d=np.empty((len(x),len(x)))
        for i,v in enumerate(x):
            d[i]=np.max(abs(x-v),axis=1)
        nn=np.argmin(np.where(fold[:,None]==fold[None,:],np.inf,d),axis=1).tolist()
        first=[[[next((i for i,y in enumerate(col,1) if y<=0),0) for col in row.T] for row in g] for g in gs]
    else:
        import torch as t
        a=t.as_tensor(x,device='cuda',dtype=t.float64)
        z=t.cdist(a,a,p=float('inf'))
        ff=t.as_tensor(fold,device='cuda')
        nn=z.masked_fill(ff[:,None]==ff[None,:],t.inf).argmin(1).tolist()
        d=z.cpu().numpy();first=[]
        for g in gs:
            a=t.as_tensor(g,device='cuda',dtype=t.float64)
            j=t.arange(1,g.shape[1]+1,device='cuda')[None,:,None]
            h=t.where(a<=0,j,999).amin(1)
            first.append(h.masked_fill(h==999,0).tolist())
    return d,nn,first
def run(src,tag):
    cold=tag=='COLD';decode=scalar if cold else vector
    lo,hi=check_units(load(F/'FIELD_UNIT_MAP.json'))
    meta={};six={};seen={};counts={}
    for part,paths in src['files'].items():
        total=0
        for n,path in sorted(paths.items()):
            fold=src['family_fold'][n.split('-V')[0]];history=[]
            with (ROOT/path).open('rb') as f:
                for i,b in enumerate(f):
                    k,step,sec,p,a,key=decode(b)
                    assert k==i<=8 and step==100*i and abs(sec-i/5)<1e-10
                    assert len(p)==120 and (p>=lo).all() and (p<=hi).all() and len(a)==2 and max(map(abs,a))<=1
                    history.append(p)
                    if i<5:continue
                    h=history[-6:];assert key==[hash_obj(h),hash_obj(a)]
                    x=np.asarray([*itertools.chain.from_iterable(h),*a],dtype='f8')
                    codes=[digest(x[:l],dt) for dt in ['<f8','<f4'] for l in (720,722)]
                    assert seen.setdefault(codes[0],fold)==fold
                    meta[n+':'+str(i)]=[part,i,fold,key,codes,a]
                    if i==6:six[n]=x
                    total+=1
        counts[part]=total
    assert counts=={'fit':2214,'grid':2052} and len(six)==1220
    ns=sorted(six);grid=sorted(src['files']['grid'])
    doc=load(Y/(tag+'5.json'));old=load(Q/(tag+'5.json'))
    assert not doc['labels_read'] and not old['labels_read'] and doc['order']==grid
    assert load(Y/'CHECK.json')['status']=='LOCKED_BEFORE_LABELS' and not load(Q/'CHECK.json')['labels_read']
    assert load(P/'CHECK_GAP.json')['status']=='SEALED'
    r3=load(P/(tag+'_INPUT.json'))['detail']['rows']
    y=np.load(Y/(tag+'5.npy'),allow_pickle=False);p=np.load(P/(tag+'_GAP_distances.npy'),allow_pickle=False)
    assert y.shape==(572,401,10) and p.shape==(5,572,300,2) and np.isfinite(y).all() and np.isfinite(p).all()
    d,idx,first=geometric(cold,np.stack([six[n] for n in ns]),np.array([meta[n+':6'][2] for n in ns]),[y[:,1:,8:],p[0],p[4]])
    arch={};blocks=load(Q/'CHECK.json')['blocks']
    assert len(blocks)==143 and sorted(sum(blocks.values(),[]))==grid
    for i,n in enumerate(grid):
        r=doc['arms'][n];v=old['predictions']['arms'][n];m=meta[n+':5'];w=meta[n+':6']
        assert r['input']==v['input']==m[3] and v['a']==m[5] and r['fold']==v['fold']==m[2]
        assert r3[n]==[w[3],w[5],w[2]] and first[0][i]==r['first']
        assert r['L']==v['L']
        ten=[]
        for value in [r['old'],r['new']]:
            z=[float(c) for c in [*value[:2],*v['parts'][:3],value[3],*v['parts'][3:]]]
            assert len(z)==10 and abs(math.fsum(z)-value[4])<1e-9
            ten.append(z)
        assert abs(math.fsum(ten[0])-v['scores'][3])<1e-9
        arch[n]=dict(first=[f[i] for f in first],ten=ten,L=r['L'])
    for names in blocks.values():assert len({meta[n+':5'][4][0] for n in names})==1
    return dict(meta=meta,order=ns,nearest=[ns[j] for j in idx],forecast=arch,blocks=blocks,counts=counts),d

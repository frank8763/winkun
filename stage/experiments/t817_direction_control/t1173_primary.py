"""Rebuild from primary observations, then audit sealed W on CUDA in another process."""
from t1168_io import *
import numpy as np,math
V=R/'t1172_train_vertex'
U=R/'t1168_real_support'
def train(out):
    import t1091_r1_exporter as x
    tr=load(U/'TRAIN.json')['findings']
    plan=load(R/'t1171_train_tiling/MAIN.json')['findings']
    seen={(v['observation_hash'],v['action_hash']) for v in read('TRAIN')}
    seen.update((v[0],x.digest(v[1])) for v in tr['rows'].values())
    assert len(seen)==4266
    rows={}; new=[]
    for ep in sorted((V/'physical').glob('slot*/T1097*-B*')):
        z=load(ep/'DONE.json')
        ds=list(map(json.loads,(ep/'decisions.jsonl').read_text().splitlines()))
        name=z['name']; fam=name[:-3]
        slot=plan['table'][str(z['b']-1000)]
        assert name in slot['starts'] and x.partition(fam)=='TRAIN' and ds[5]['command']['a']==slot['a']
        for v in z['rows']:
            k=v['k']; d=ds[k]; a=d['command']['a']
            h=x.digest([p['frame']['packet'] for p in ds[k-5:k+1]])
            key=(h,x.digest(a))
            assert key==(d['observation_hash'],d['action_hash']) and key not in seen
            seen.add(key)
            l=v['r1']
            who=v['horizons'][2]['cause'] if l['collision'] else 'none' if l['window_complete'] else 'censored'
            if l['eligible_regression']:new.append([fam,k,*a])
            rows[ep.name+':'+str(k)]=[h,a,l['observed_steps'],who,[l['c_f_mm'],l['c_r_mm']],v['rtg'],z['status'],z['steps']]
    cloud=sorted(new+tr['old']+tr['new'])
    p=np.unique(np.array([q[2:] for q in cloud]),axis=0)
    assert len(p)<=3000
    distances=np.linalg.norm(p[:,None]-p[None,:],axis=2)
    np.fill_diagonal(distances,np.inf)
    j=int(np.ceil(.95*len(p)))-1
    quant=float(np.partition(distances.min(1),j)[j])
    cards=load(V/'REGISTRATION.json')['cards']
    lower=np.array([.08,-.96]); upper=np.array([.76,.96])
    step=(upper-lower)/[8,22]
    v=lower+np.indices((9,23)).reshape(2,-1).T*step
    corners=np.where(np.array([[1,0],[1,1],[0,0],[0,1]])[None,:,:],
            (np.minimum(upper,v+step/8)+2.**-24)[:,None],(np.maximum(lower,v-step/8)-2.**-24)[:,None])
    scores=[]
    centers=load(R/'t1166_train_cover/MAIN.json')['findings']['table']
    for side in [0,1]:
        group={(a,b) for n,k,a,b in cloud if k==5 and cards[n+'-V0']['mirror']==side}
        assert all(tuple(z['a']) in group for z in centers.values())
        d=np.linalg.norm(corners[:,:,None,:]-np.array(sorted(group))[None,None,:,:],axis=-1)
        scores.append(d.max(1).min(1).tolist())
    cert={str(i):list(z) for i,z in enumerate(zip(*scores))}
    finish(out,'TRAIN','PRIMARY_TRAIN_ONLY',findings=dict(rows=rows,cloud=cloud,cert=cert,count=len(p),
           q95=quant,core=max(plan['core'].values()),k5=sum(v[1]==5 for v in new)))
def diagnose(a,b,pts,r):
    from decimal import Decimal as D,localcontext
    with localcontext() as ctx:
        ctx.prec=55
        x,y=map(D,a)
        u,v=D(b[0])-x,D(b[1])-y
        length=(u*u+v*v).sqrt()
        data=[]
        for c,d in pts:
            dx,dy=D(c)-x,D(d)-y
            data.append(((dx*u+dy*v)/length,((dx*v-dy*u)/length)**2))
        def gaps(radius):
            arcs=[]
            for loc,dist in data:
                delta=radius**2-dist
                if delta<0:continue
                half=delta.sqrt()
                if loc+half<0 or loc-half>length:continue
                arcs.append((max(0,loc-half),min(length,loc+half)))
            blocks=[]
            for left,right in sorted(arcs):
                if blocks and left<=blocks[-1][1]:blocks[-1][1]=max(right,blocks[-1][1])
                else:blocks.append([left,right])
            cuts=[]
            cursor=D(0)
            for left,right in blocks+[[length,length]]:
                if cursor<left:cuts.append([float(cursor/length),float(left/length),float(left-cursor)])
                cursor=right
            return cuts
        lo,hi=D(0),D(4)
        for _ in range(70):
            mid=(lo+hi)/2
            if gaps(mid):lo=mid
            else:hi=mid
        miss=gaps(D(r))
        return dict(peak=float(hi),start=min(math.dist(a,z) for z in pts),end=min(math.dist(b,z) for z in pts),
                    radius=r,uncovered=miss,passed=not miss)
def geo(out):
    import torch as t
    from t1148_rank import segment
    def gpu(a):return t.tensor(a,dtype=t.float64,device='cuda')
    for startpoint,end,centers,expected in [(0,2,[0,2],True),(0,2.00000001,[0,2.00000001],False),(0,0,[0],True),(2,2,[0],False)]:
        src=[float(startpoint),0.]; dest=[float(end),0.]; cloud=[[float(x),0.] for x in centers]
        assert segment(t,gpu([src]),gpu([dest]),gpu(cloud),1.)[1]==[expected]
        if startpoint!=end:assert diagnose(src,dest,cloud,1.)['passed']==expected
    lock=load(out/'FREEZE.json')
    assert lock['status']=='TRAIN_SEALED_BEFORE_DEV'
    c=load(out/'TRAIN.json')['findings']['cloud']
    r=lock['radius']
    bad,=[k for k,z in load(U/'MAIN.json')['findings']['strict']['rows'].items() if len(z)==7 and not z[-1]]
    before=load(U/'TRAIN.json')['findings']
    previous=sorted({(x,y) for _,k,x,y in before['old']+before['new'] if k==5})
    dev=sorted(read('DEVELOPMENT'),key=lambda z:z['row_hash'])
    five=[z for z in dev if z['decision_index']==5]
    assert len(five)==243 and len(dev)==837
    def centers(exclude):return sorted(set((p,q) for n,k,p,q in c if k==5 and n!=exclude))
    def nearest(a,p):return t.cdist(a,p,compute_mode='donot_use_mm_for_euclid_dist').amin(1).tolist()
    allpts=gpu(sorted({(x,y) for _,_,x,y in c}))
    near=nearest(gpu([z[k] for z in dev for k in ('action_normalized','query')]),allpts)
    rows={v['row_hash']:[d,d<=r,q,q<=r] for v,d,q in zip(dev,near[::2],near[1::2],strict=True)}
    a,b=[gpu([z[k] for z in five]) for k in ['query','action_normalized']]
    dist,ok=segment(t,a,b,gpu(centers(None)),r)
    diag={}
    for z,d,v in zip(five,dist,ok,strict=True):
        rows[z['row_hash']]+=[d,d<=r,v]
        if z['row_hash']==bad:
            for tag,pts,rad in [('prior',previous,lock['prior']),('current',centers(None),r)]:
                diag[tag]=diagnose(z['query'],z['action_normalized'],pts,rad)
    wide=before['wide']
    keys=sorted(load(R/'t1165_alias_connectivity/MAIN.json')['findings']['pairs'])
    lines={k:[] for k in keys}
    for exclude in [None]+sorted({s.split(':')[0] for s in keys}):
        batch=[s for s in keys if not exclude or s.split(':')[0]==exclude]
        a,b=[gpu([wide[s.split(':')[0]+s[i]] for s in batch]) for i in (-2,-1)]
        ref=gpu(centers(exclude))
        d,ok=segment(t,a,b,ref,r)
        for n,x,y,z in zip(batch,nearest(a,ref),d,ok,strict=True):
            lines[n].append([x<=r,y<=r,z])
    finish(out,'MAIN','CUDA_AND_BISECTION',device=t.cuda.get_device_name(),
           findings=dict(rows=rows,lines=lines,prior_failure=bad,diagnostic=diag))
if __name__=='__main__':
    role=os.environ['STAGE_ROLE']
    (train if role=='TRAIN' else geo)(start(role))

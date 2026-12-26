"""Independent CPU calculation. Scalar group contributions and ordered cell sums."""
from t1206_transfer import *
from t1205_cold import channels

def predict(src):
    (fit,grid),fam,fold,h=context(src,'COLD')
    x,s,w,p,g=feature_data('COLD')
    result=np.empty((648,300,4))
    def design(i):
        mu,sd=s[fold[i]]
        return np.r_[1.,np.clip((x[i]-mu)/sd,-6.,6.)]
    for i in range(648):
        result[i]=np.einsum('j,tjk->tk',design(i),w[fold[i]])
    q=array(G/'COLD6.npy')
    meta=load(G/'COLD6.json')['findings']
    info={}
    for n in CASES:
        i=grid.index(n);j=648+i
        terms=design(j)*w[fold[j],299,:,1]
        blocks=[math.fsum(terms[u:v]) for u,v in [(0,1),(1,46),(46,55),(55,60),(60,67),(67,74)]]
        val=float(p[i,299,1])
        assert abs(math.fsum(blocks)-val)<=1e-9
        b,l,y,t,a=(float(k)*1000 for k in g[:,i,299,1])
        x0,y0,_,r,i1,i2,i3=q[i,0,:7]
        axis=complex(1-2*(i2*i2+i3*i3),2*(r*i3+i1*i2))
        end=complex(q[i,299,0]-x0,q[i,299,1]-y0)*abs(axis)/axis
        v=meta[n]['people'][1]
        pos=complex(*v[:2])+.6*complex(*v[2:])-end
        info[n]=dict(fold=int(fold[j]),terms=blocks,pred=val,person_xy_m=[pos.real,pos.imag],
            gaps_mm=[b,l,y,t,a],change_mm=[l-b,y-b,t-b,a-b,a-l-y-t+2*b],
            slope=(y-b)/val if abs(val)>1e-10 else None,
            min_mm=(g[:,i,:,1].min(1)*1000).tolist())
    return result,dict(histories=h,rows=1220,details=info)

def decode(src,grid):
    buf=np.zeros((572,300,13));buf[:,:,3]=1
    counts=[]
    for i,k in enumerate(grid):
        if i%100==0:health()
        path=(ROOT/src['files']['grid'][k]).with_name('ticks.jsonl.gz')
        with gzip.open(path) as fh:
            for step,row in enumerate(fh,1):
                if step<600:continue
                assert step<=900
                z=json.loads(row)
                assert z['step']==step and abs(z['time']-.002*step)<1e-10
                if step<900:buf[i,step-600]=z['qpos'][:13]
        counts.append(step-600)
    assert sum(counts)+572*600==482808 and counts.count(300)==384 and min(counts)>0
    mod=load(MOD)
    r=channels(buf,mod)-channels(array(G/'COLD6.npy')[:,:300],mod)
    return r[:,:,CH],np.array(counts)

def describe(r,p):
    errs=r-p
    def dist(z):
        a=np.sort(np.abs(z))
        def percentile(num):
            u,j=divmod((len(z)-1)*num,10)
            return float(a[u]+(a[min(u+1,len(a)-1)]-a[u])*j/10)
        return [float(np.mean(z)),float(np.std(z)),percentile(5),percentile(9)]
    a,b=np.abs(r),np.abs(errs)
    d=b-a
    sq=d*(b+a)
    m0,m1=map(lambda z:float(np.sqrt(np.mean(z*z))),(a,b))
    idx=np.select([np.abs(p)<=1e-10,r*p<=0,np.abs(p)>2*a],[0,1,2],default=3)
    z={}
    for k,key in enumerate(GROUPS):
        mask=idx==k
        z[key]=[int(mask.sum()),float(d[mask].sum()/len(d)),float(sq[mask].sum()/len(d))]
    energy=float(np.mean(p*p));gain=float(2*np.mean(r*p))
    assert abs(energy-gain-float(sq.mean()))<=1e-9
    assert abs(sum(v[1] for v in z.values())-float(d.mean()))<=1e-9
    assert abs(sum(v[2] for v in z.values())-float(sq.mean()))<=1e-9
    change=float(sq.mean())/(m1+m0) if m1+m0 else 0.
    assert abs(change-(m1-m0))<=1e-9
    return dict(r=dist(r),p=dist(p),base_mae=float(a.mean()),joint_mae=float(b.mean()),
        base_rmse=m0,joint_rmse=m1,delta_mae=float(d.mean()),delta_mse=float(sq.mean()),delta_rmse=change,
        energy=energy,gain=gain,classes=z)

def report(r,p,l,f):
    j=np.arange(1,301)[None,:]
    valid=j<=l[:,None]
    out={}
    for label,m in zip(NAMES,[valid,valid&(j==300),valid&(j<=100),valid&(j>100)&(j<=200),valid&(j>200)]
                           +[valid&(f[:,None]==k) for k in range(5)]):
        assert m.any()
        out[label]=dict(n=int(m.sum()),arms=int(m.any(1).sum()))
        for k,ch in enumerate(LABELS):
            out[label][ch]=describe(r[:,:,k][m],p[:,:,k][m])
    return out

def cells(r,p,l,f):
    maps={}
    for i,group in enumerate(f):
        n=int(l[i])
        a=r[i,:n];y=a-p[i,:n]
        z=np.stack([abs(a),a*a,abs(y)-abs(a),y*y-a*a],axis=-1)
        if group not in maps:maps[group]=(np.zeros((300,4,4)),np.zeros(300,dtype=int))
        sm,cnt=maps[group]
        sm[:n]+=z
        cnt[:n]+=1
    return {(int(k),j):(int(n),sm[j]/n) for k,(sm,cnt) in maps.items() for j,n in enumerate(cnt) if n}

def contrast(left,right,x,y):
    out={}
    for name in ['prefix','terminal']:
        L=x[name]['n'];R0=y[name]['n']
        counts=[0,0,0];mass=[0,0]
        terms=np.zeros((3,4,4))
        for k in sorted(left.keys()|right.keys()):
            if name=='terminal' and k[1]!=299:continue
            if k in left and k in right:
                counts[0]+=1
                a,u=left[k];b,v=right[k]
                mass[0]+=a;mass[1]+=b
                terms[0]+=(v-u)*((a/L+b/R0)/2)
                terms[1]+=(u+v)*((b/R0-a/L)/2)
            elif k in left:
                counts[1]+=1
                a,u=left[k];terms[2]-=u*(a/L)
            else:
                counts[2]+=1
                b,v=right[k];terms[2]+=v*(b/R0)
        out[name]=dict(cell_counts=counts,shared_points=mass,terms=terms.tolist())
        for i,ch in enumerate(LABELS):
            for j,k in enumerate(KEYS):
                def get(data):
                    d=data[name][ch]
                    return d['base_rmse']**2 if k=='base_mse' else d[k]
                assert abs(terms[:,i,j].sum()-(get(y)-get(x)))<1e-9
    return out

def analyze(src):
    (fit,grid),family,fold,_=context(src,'COLD')
    u,v,l,r,prev=post(src,'COLD')
    actual,L=decode(src,grid)
    a=report(r,u,l,fold[:648]);b=report(actual,v,L,fold[648:])
    old=check_prior(actual,v,L,grid,prev,b)
    left=cells(r,u,l,family[:648]);right=cells(actual,v,L,family[648:])
    dist=contrast(left,right,a,b)
    cases={}
    for name,d in load(O/'COLD_READ.json')['findings']['details'].items():
        i=grid.index(name)
        assert L[i]==300 and max(abs(a-b) for a,b in zip(d['min_mm'],d['gaps_mm']))<=1e-9
        t=float(actual[i,299,1])
        cases[name]=dict(**d,required=t,before=-t,after=d['pred']-t)
    order=[a-b for a,b in zip(cases[CASES[2]]['min_mm'],cases[CASES[3]]['min_mm'])]
    return dict(original=a,grid=b,cases=cases,order_mm=order,distribution=dist),old

"""Sequential reference. Physical values and exact stored-value differences."""
from t1207_six import *
from collections import Counter,defaultdict

def sign(x):
    return (x>EPS).astype(np.int8)-(x< -EPS).astype(np.int8)
def forecast(fold):
    x,scale,w=inputs('COLD')
    expected=(-4*x[:,0]-x[:,1]+2*x[:,2]+5*x[:,3]+8*x[:,4])/10
    delta=(x[:,5]-x[:,4])*SCALE
    change=(10*x[:,5]+4*x[:,0]+x[:,1]-2*x[:,2]-5*x[:,3]-8*x[:,4])*SCALE/10
    parts=np.empty((1220,300,5))
    for i,f in enumerate(fold):
        mean,sd=scale[f]
        def norm(z):return np.clip((z-mean)/sd,-6.,6.)
        parts[i]=w[f]*(norm(x[i,5])-norm(expected[i]))
    s=parts.sum(axis=2)
    vote=sign(s)
    p=magnitude_reference('COLD')
    return dict(observed=x*SCALE,step=delta,innovation=change,contributions=parts,score=s,vote=vote,
                old=p,probe=vote*np.abs(p),saturation=(np.abs(x)==LIMIT).astype(np.uint8))

def targets(keys,src):
    q=np.zeros((572,300,4));q[:,:,0]=1.
    L=[]
    for i,n in enumerate(keys):
        if i%100==0:health()
        f=(ROOT/src['files']['grid'][n]).with_name('ticks.jsonl.gz')
        with gzip.open(f) as fp:
            for j,line in enumerate(fp,1):
                if j<600:continue
                z=json.loads(line)
                assert z['step']==j and abs(z['time']-.002*j)<EPS and j<=900
                if j<900:q[i,j-600]=z['qpos'][3:7]
        L.append(j-600)
    assert sum(L)+572*600==482808 and L.count(300)==384
    def turn(u):
        w,x,y,z=u.transpose(2,0,1)
        h=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
        return np.arctan2(np.sin(h-h[:,:1]),np.cos(h-h[:,:1]))
    return 1000*(turn(q)-turn(array(G/'COLD6.npy')[:,:300,3:7])),np.array(L)
def matrix(y,p):
    return np.bincount((y.astype(int)+1)*3+p.astype(int)+1,minlength=9).reshape(3,3).tolist()
def metrics(v,y,ix,j):
    target=y[ix,j]
    t=sign(target)
    p=v['old'][ix,j];q=v['probe'][ix,j]
    ref=sign(p);pred=sign(q);direction=v['vote'][ix,j]
    both=(ref==t).astype(int)*2+(pred==t)
    errs=[target,target-p,target-q]
    return dict(n=len(t),arms=int(len(np.unique(ix))),old=matrix(t,ref),vote=matrix(t,direction),
        probe=matrix(t,pred),transitions=np.bincount(both,minlength=4).tolist(),
        raw_correct=[int((sign(v['innovation'][ix,k])==t).sum()) for k in range(5)],
        errors=[[float(abs(e).mean()),float(np.sqrt((e**2).mean()))] for e in errs])
def collisions(x,y):
    bins=defaultdict(Counter)
    for z,t in zip(x,y):bins[tuple(z)][int(t)]+=1
    mixed=[c for c in bins.values() if len(c)>1]
    return [len(bins),len(mixed),sum(sum(c.values()) for c in mixed),
            sum(sum(c.values())-max(c.values()) for c in mixed)]
def audit(src):
    keys,fold,v,lf,r=scoreset('COLD',src)
    u,lg=targets(keys[1],src)
    L=np.r_[lf,lg].astype(int);y=np.vstack([r,u])
    labels=keys[0]+keys[1]
    assert np.all((L>0)&(L<=300)) and (lf==300).sum()==349
    groups={};conflicts={};per={};focus={};by_arm={}
    for group,mask in [('original',np.arange(1220)<648),('grid',np.arange(1220)>=648),('all',np.ones(1220,dtype=bool))]:
        ii,jj=np.nonzero(mask[:,None]&(np.arange(300)<L[:,None]))
        z=np.arange(len(ii))
        sets={'prefix':z,'endpoint':z[jj==L[ii]-1],'terminal':z[jj==299]}
        for k in range(3):sets[f'steps_{k*100+1}_{k*100+100}']=z[jj//100==k]
        for f in range(5):sets['fold_'+str(f)]=z[fold[ii]==f]
        groups[group]={key:metrics(v,y,ii[g],jj[g]) for key,g in sets.items()}
        conflicts[group]={}
        for stage in ['endpoint','terminal']:
            g=sets[stage];ids=ii[g];t=sign(y[ids,jj[g]])
            conflicts[group][stage]={}
            for code in ['step','innovation']:
                x=v[code][ids]
                conflicts[group][stage][code]=[collisions(x,t),collisions(sign(x),t)]
        for i in np.flatnonzero(mask):
            n=labels[i];end=int(L[i]);s=slice(0,end)
            T=y[i,s];p=v['old'][i,s];q=v['probe'][i,s];sg=sign(T)
            loss=np.flatnonzero((sign(p)==sg)&(sign(q)!=sg))+1
            d=np.stack([np.abs(T),np.abs(T-p),np.abs(T-q)],axis=0)
            errs=np.stack((d.mean(1),np.sqrt(np.mean(d*d,axis=1))),1)
            endvals=[float(a[-1]) for a in (T,p,q)]
            endsign=[int(sign(a)[-1]) for a in (T,p,q)]
            per[n]=dict(length=end,errors=errs.tolist(),end=endvals,signs=endsign,lost_steps=loss.tolist())
            if n in CASES:
                focus[n]=dict(frame6=v['observed'][i,5].tolist(),step=v['step'][i].tolist(),
                   innovation=v['innovation'][i].tolist(),terms=v['contributions'][i,end-1].tolist(),
                   target=endvals[0],old=endvals[1],probe=endvals[2],vote=int(v['vote'][i,end-1]),
                   target_sign=endsign[0],probe_sign=endsign[2],score=float(v['score'][i,end-1]))
        by_arm[group]={}
        for k,key in enumerate(['mae','rmse']):
            for j,against in enumerate(['base','old']):
                diff=np.array([per[labels[i]]['errors'][2][k]-per[labels[i]]['errors'][j][k] for i in np.flatnonzero(mask)])
                by_arm[group][key+'_'+against]=np.bincount(sign(diff)+1,minlength=3).tolist()
    order={}
    for m in (3,4):
        order[str(m)]={}
        for key in ['frame6','step','innovation']:
            col=np.array([focus[n][key] for n in CASES[:m]])
            order[str(m)][key]=np.stack([col[:2].min(0)-col[2:].max(0),col[2:].min(0)-col[:2].max(0)]).tolist()
    ref=check_reference('COLD',y,L,keys,groups)
    return dict(groups=groups,by_arm=by_arm,focus=focus,conflicts=conflicts,order=order,per_arm=per),ref

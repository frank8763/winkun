"""Read-only CPU audit using sealed classifications, scalar group keys and algebraic loss terms."""
from t1209f_control import *
from collections import defaultdict

def audit(names,fold,p,q,x,code,r,cl,v):
    i,j=np.nonzero(v);n=len(i)
    a,b,y=p[v],q[v],r[v]
    state,cat=cl[v].T
    z=abs(y);u=abs(b)
    same=np.sign(b)==np.sign(y)
    off=(u<=EPS)|(z<=EPS)
    band=np.where(u>2*z+EPS,2,np.where(u>z+EPS,1,0))
    cross=np.where(off,6,band+3*(~same))
    assert np.array_equal(cat,np.array([4,3,2,1,1,1,0])[cross])
    ids=np.stack([state,cat,cross],1).astype('int8')
    m=abs(z-u);d=np.where(~same,2*np.minimum(z,u),0.)
    d2=np.where(~same,4*z*u,0.)
    scores=np.stack([z,z*z,abs(a-y),(a-y)**2,abs(b-y),(b-y)**2,m,d,m*m,d2],axis=1)
    diff=np.column_stack((scores[:,4:6]-scores[:,:2],scores[:,4:6]-scores[:,2:4]))
    index=np.full(v.shape,-1,np.int64);index[i,j]=np.arange(n)
    def stats(idx):
        N=len(idx)
        if N==0:return dict(n=0,arms=0)
        vals=scores[idx]
        means=np.array([np.mean(col) for col in vals.T])
        costs=diff[idx]
        ct=cat[idx];cs=cross[idx];tr=state[idx]
        def by(code,levels):
            return [np.bincount(code,weights=col,minlength=levels)/N for col in costs.T]
        high=(u[idx]>z[idx])
        totals=[[float(val[mask].sum()/N) for val in (vals[:,6],vals[:,8])] for mask in [~high,high]]
        errors=[[float(k),float(np.sqrt(h))] for k,h in means[:6].reshape(3,2)]
        return dict(n=N,arms=len(np.unique(i[idx])),trans=np.bincount(tr,minlength=4).tolist(),
          counts=np.bincount(ct,minlength=5).tolist(),joint=np.bincount(cs,minlength=7).tolist(),
          errors=errors,loss=means.tolist(),under_over=totals,vs_zero_old=np.stack(by(ct,5),1).tolist(),
          joint_delta=np.stack(by(cs,7),1).tolist(),moves=np.stack(by(tr,4),1).tolist())
    rows={}
    def record(name,choose):
        rows[name]=stats(np.flatnonzero(choose))
    for key,batch in [('original',i<648),('grid',i>=648),('all',i>=0)]:
        wait_clear()
        masks={'prefix':batch,'endpoint':batch&(j+1==v.sum(1)[i]),'terminal':batch&(j==299)}
        for k in range(3):
            seg=batch&(j//100==k)
            masks[f'steps_{100*k+1}_{100*k+100}']=seg
            masks['complete_'+str(k)]=seg&v[i,299]
            for f in range(5):
                masks[f'fold_{f}_segment_{k}']=seg&(fold[i]==f)
        for f in range(5):masks[f'fold_{f}']=batch&(fold[i]==f)
        if key=='grid':
            for name,keep in [('f2',fold[i]==2),('others',fold[i]!=2)]:
                masks[name+'_late']=batch&keep&(j>=200);masks[name+'_early']=batch&keep&(j<200)
        for name,pick in masks.items():record(key+'/'+name,pick)
    end={};peers={}
    for name in CASES:
        h=names.index(name)
        steps=index[h];steps=steps[steps>=0]
        end[name]=[float(t[h,-1]) for t in [r,p,q]]
        rows[name+'/prefix']=stats(steps)
        rows[name+'/terminal']=stats(steps[-1:])
        for k in range(3):rows[name+'/seg'+str(k)]=stats(steps[k*100:k*100+100])
        if name in CASES[2:4]:
            mates=[k for k in range(len(v)) if v[k,299] and np.array_equal(code[k,299],code[h,299])]
            peers[name]={names[k]:[int(np.sign(r[k,299])),int(np.sign(p[k,299])),int(np.sign(q[k,299]))] for k in mates}
    take=(i>=648)&(fold[i]==2)&(j>=200)
    wrong=take&(cat==1); high=take&((cat==2)|(cat==3))
    intervals={}
    for key,col in [('abs_q',u),('abs_s',abs(x[i,j,4]))]:
        f=col[wrong];g=col[high]
        intervals[key]=[float(f.min()),float(f.max()),float(g.min()),float(g.max()),
                        float(f.min()-g.max()),float(g.min()-f.max())]
    mixing={}
    for clock in (0,1):
        dic=defaultdict(lambda:[[],[]])
        for k in np.flatnonzero(wrong|high):
            key=tuple(code[i[k],j[k]])+((j[k]+1,) if clock else ())
            dic[key][int(high[k])].append(int(k))
        shared=[a for a in dic.values() if a[0] and a[1]]
        example=min(([a[0],b[0]] for a,b in shared),default=[])
        mixing[str(clock)]=dict(bins=len(dic),mixed=len(shared),affected=sum(len(a)+len(b) for a,b in shared),
                floor=sum(min(len(a),len(b)) for a,b in shared),witness=[[names[i[k]],int(j[k]+1),float(y[k]),float(b[k])] for k in example])
    return rows,dict(end=end,peers=peers,intervals=intervals,mixing=mixing),scores,ids

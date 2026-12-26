"""T1265. Interval weights and isolated laser readout. No scoring sources."""
from t1178_control import *
from t1264_flow import D0,I,P,B,mmap,forward,resource,scalar,vector,cross,save
from t1251_rays import cold_rays,tensor_rays
import itertools,math,numpy as np
LAST=R/'t1264_motion_return'
def shifts(d,x,cold):
    if cold:
        v=x[:,0]-d[:,0]
        a=np.repeat(v[:-1:100],100)[:len(v)-1]
        return a,v[1:]-a
    ref=np.arange(len(x)-1)//100*100
    return x[ref,0]-d[ref,0],(x[1:,0]-x[ref,0])-(d[1:,0]-d[ref,0])
def allocate(y,cold):
    # Low two bits are nested within one longitudinal group.
    k=int(math.log2(y.shape[1]))-1
    if cold:
        ab=np.zeros((len(y),2))
        for order in itertools.permutations(range(k)):
            mask=sum(1<<(j+1) for j in order[:order.index(0)])
            r,a,b,z=y[:,mask:mask+4].T
            ab[:,0]+=((a-r)+(z-b))*.5
            ab[:,1]+=((b-r)+(z-a))*.5
        ab/=math.factorial(k)
    else:
        import torch as t
        z=t.as_tensor(y,dtype=t.float64,device='cuda').reshape(len(y),-1,4)
        size=t.tensor([j.bit_count() for j in range(z.shape[1])],device='cuda')
        whole=z[:,:,3]-z[:,:,0];diff=z[:,:,1]-z[:,:,2]
        both=t.stack((whole+diff,whole-diff),2)*.5
        ab=t.stack([both[:,size==s].mean(1) for s in range(k)]).mean(0).cpu().numpy()
    return np.column_stack((ab,y[:,-1]-y[:,0]-ab.sum(1)))
def grid(d,x,p,w,cold):
    a,b=shifts(d,x,cold)
    m=16 if w is None else 32
    if cold:
        result=[]
        for j in range(m):
            q=(x if j&8 else d)[1:].copy()
            q[:,0]=d[1:,0]+(a if j&1 else 0.)+(b if j&2 else 0.)
            if j&3==3:q[:,0]=x[1:,0]
            if j&3==2:q[:,0]=x[1:,0]-a
            q[:,1]=(x if j&4 else d)[1:,1]
            result.append(cold_rays(q,w if j&16 else p)[:,1])
        y=np.stack(result,1)
    else:
        j=np.arange(m)
        q=np.where((j&8).astype(bool)[None,:,None],x[1:,None,:],d[1:,None,:])
        q[:,:,1]=np.where(j&4,x[1:,1,None],d[1:,1,None])
        opts=np.column_stack((d[1:,0],d[1:,0]+a,x[1:,0]-a,x[1:,0]))
        q[:,:,0]=opts[:,j%4]
        h=np.where((j&16).astype(bool)[None,:,None,None],(w if w is not None else p)[:,None],p[:,None])
        y=tensor_rays(q.reshape(-1,13),h.reshape(-1,2,2))[:,1].reshape(len(p),m)
    return y,allocate(y,cold)
def fixtures():
    from t1264_attribution import permute
    ans=[]
    for L in (1,100,201):
        x=np.zeros((L+1,2));x[:,0]=np.arange(L+1)
        u=shifts(x*0,x,True);v=shifts(x*0,x,False)
        assert np.array_equal(u,v) and u[0][-1]==100*((L-1)//100) and u[1][-1]==(L-1)%100+1
        y=np.arange(32,dtype=float)[None,:]**2
        z=allocate(y,True)
        assert abs(z[0,:2].sum()-permute(y[:,[0,3,4,7,8,11,12,15,16,19,20,23,24,27,28,31]])[0,0])<1e-9
        assert abs(z.sum()-961.)<1e-9
        ans.append([L,u[0][-1].item(),u[1][-1].item(),z.tolist()])
    return ans
def compute(raw,cold):
    d,i,p,gd,gi,f=raw
    y,v=grid(d,i,p,None,cold)
    m=scalar(gd,gi)[:-1,1] if cold else vector(gd,gi,'cuda')[:-1,1].cpu().numpy()
    z=m[:,None]*v
    assert abs(z.sum(1)-(f[:,5]-f[:,3])).max()<=1e-9
    h=f[:,5]+m*(y[:,14]-y[:,15]) if cold else f[:,3]+m*(y[:,14]-y[:,0])
    assert abs(h[:100]-f[:100,5]).max()<=1e-9
    return np.column_stack((z,h,1000*(i[1:,0]-d[1:,0])))
def worker(jobs,cold,out):
    tr=[mmap(v/'FORECAST_TRACE.npy') for v in (D0,I)];flow=mmap(LAST/'FORECAST_FLOW.npy')
    result={}
    for j,(n,start,L,ld,li,persons) in enumerate(jobs):
        if j%5==0:resource(out)
        g,h=[u[start:start+L] for u in tr]
        raw=(np.vstack((g[:,:13],ld)),np.vstack((h[:,:13],li)),forward(persons,L,cold),
             g[:,13:15].copy(),h[:,13:15].copy(),flow[start:start+L].copy())
        result[n]=compute(raw,True) if cold else raw
    return result
def forecast(src,out,role,parallel):
    cold=role=='FORECAST'
    d,i,b,f=[load(v/'FORECAST.json') for v in (D0,I,B,LAST)]
    for v in (d,i,b,f):
        assert not v['labels_read'];verify(v['arrays'])
    jobs=[];arms={}
    for n,(k,folder) in sorted(src['tasks'].items()):
        a=d['records'][n];u=i['records'][n];z=b['predictions'][n];v=f['arms'][n]
        assert a['valid']==u['valid']==v['valid'] and a['ids']==u['ids']==z['ids'] and v['k']==k
        arms[n]=dict(valid=a['valid'],k=k)
        if v['valid']:
            assert a['start']==u['start']==v['start'] and a['length']==u['length']==100*(18-k)
            jobs.append((n,a['start'],a['length'],a['last'],u['last'],z['people']))
    rows={n:r for block in parallel(out,role,cold,jobs) for n,r in block.items()}
    assert len(jobs)==len(rows)==610
    seq=[];total=0
    for j,(n,pos,L,*_) in enumerate(jobs):
        if j%10==0:resource(out)
        t=rows.pop(n);a=t if cold else compute(t,False)
        assert pos==total and a.shape==(L,5)
        v=f['arms'][n];ten=list(v['ten']);ten[6]=math.fsum(a[:,3]) if cold else float(a[:,3].sum())
        arms[n].update(start=pos,stop=v['stop'],goal=v['goal'],ten=ten,G=math.fsum(ten),parts=a[:,:3].sum(0).tolist())
        seq.append(a);total+=L
    groups={}
    for field,tab in f['groups'].items():
        g=groups[field]={}
        for k,r in tab.items():
            ns=r['names'];v=g[k]=dict(names=ns,valid=r['valid'])
            if not r['valid']:continue
            assert len({arms[n]['k'] for n in ns})==1
            vals=[arms[n]['G'] for n in ns]
            v['H']=cross(vals,cold) if field=='squares' else vals[1]-vals[0]
            if field!='squares':
                v['parts']=[y-x for x,y in zip(*(arms[n]['parts'] for n in ns))]
    return dict(arms=arms,groups=groups,forecast_steps=total,labels_read=False,
                columns=['FE_carry','FE_local','FE_rest','H_near','ID_x_mm'],arrays=save(out,role+'_FLOW',np.concatenate(seq)))

"""T1305. Post-seal error budgets only. No replacement trajectory or predicted labels."""
from t1305_limits import *
def interval_gap(target,base,band,cold):
    if cold:
        a=target-abs(target)/2-base;b=target+abs(target)/2-base
        return np.maximum(a-band[:,1],band[:,0]-b)
    return abs((target-base)-band.mean(1))-abs(target)*.5-(band[:,1]-band[:,0])*.5
def score(out,role):
    cold=role=='INDEPENDENT';tag='FORECAST' if cold else 'MAIN_FORECAST'
    assert (out/'SEAL.json').is_file()
    def get(home,name):return np.load(home/(name+'.npy'),mmap_mode='r')
    prior=load(PRE/(role+'.json'))['summary'];assert prior['order'][-1]=='A04'
    hist=load(out/(tag+'.json'))['data']['arms']
    ix=get(Z,role+'_LABEL')[:,0].astype(int)
    assert len(set(ix))==len(ix)==4975
    spans={}
    for n,(o,l) in hist.items():
        jj=np.flatnonzero((ix>=o)&(ix<o+l))
        if len(jj):
            assert np.array_equal(ix[jj],o+np.arange(len(jj)))
            spans[n]=jj
    ns=sorted(spans,key=lambda n:spans[n][0])
    assert len(ns)==608 and np.array_equal(np.concatenate([spans[n] for n in ns]),np.arange(4975))
    def align(a):return a.reshape(6774,100,-1)[ix].reshape(497500,-1)
    v=align(get(out,tag+'_LIMITS'));p=align(get(PRE,tag+'_YAW'))
    g=get(G,role+'_GEOMETRY');old=get(PRE,role+'_YAW_PARTS')
    assert np.max(abs(g[:,0]-old[:,0]))<1e-9 and np.max(abs(p[:,10]-old[:,2]))<1e-9
    resource(out)
    if cold:
        def one(n):
            ids=spans[n];j=slice(ids[0]*100,(ids[-1]+1)*100)
            z=p[j];s=g[j];m,M,mn,mx,cost=v[j].T
            U=d*s[:,5]-z[:,2];pos=U.clip(min=0.);neg=(-U).clip(min=0.)
            comp=-d*(np.sin(z[:,0]+s[:,0])-np.sin(z[:,1]+z[:,10]))
            rows=np.c_[s[:,0],z[:,10],d*s[:,1],z[:,9],d*s[:,5],z[:,2],U,comp,pos,neg,
                neg/M-pos/m,neg/m-pos/M,pos*mn-neg*mx,pos*mx-neg*mn,
                -pos/m,neg/m,-neg*mx,pos*mx,d*s[:,3],d*s[:,4]]
            h0=np.array([[math.fsum(y) for y in x.T] for x in rows.reshape(-1,50,20)]).reshape(-1,2,20)
            b=np.array([[math.fsum(y) for y in x.T] for x in rows.reshape(-1,100,20)])
            return rows,h0,b,b.cumsum(0)
        data,half,beats,cum=[np.vstack(y) for y in zip(*poolmap(ns,one,out))]
    else:
        import torch as th
        def gpu(x):return th.tensor(x,dtype=th.float64,device='cuda')
        z=gpu(p);s=gpu(g);m,M,mn,mx,cost=gpu(v).T
        u=s[:,11]*d
        neg=(u.abs()-u)/2;pos=(u.abs()+u)/2
        angle=z[:,1]+z[:,10]
        t=z[:,0]+s[:,0]
        comp=-2*d*th.cos((t+angle)/2)*th.sin((t-angle)/2)
        yl=th.where(u>=0,-u/m,-u/M);yh=th.where(u>=0,-u/M,-u/m)
        rl=th.minimum(u*mn,u*mx);rh=th.maximum(u*mn,u*mx)
        rows=th.stack([s[:,0],z[:,10],d*s[:,1],z[:,9],d*s[:,5],z[:,2],u,comp,pos,neg,
             yl,yh,rl,rh,yl.clamp(max=0),yh.clamp(min=0),rl.clamp(max=0),rh.clamp(min=0),d*s[:,3],d*s[:,4]],1)
        h0=rows.reshape(-1,2,50,20).sum(2);b=h0.sum(1)
        c=th.cat([x.cumsum(0) for x in b.split([len(spans[n]) for n in ns])])
        data,half,beats,cum=[x.cpu().numpy() for x in (rows,h0,b,c)]
    assert data.shape==(497500,20)
    closure=[]
    for x in (data,half.reshape(-1,20),beats,cum):
        closure.append(float(np.max(abs(x[:,2]-x[:,3]-x[:,6]-x[:,7]))))
        assert np.max(abs(x[:,2]-x[:,18]-x[:,19]))<1e-9
    assert max(closure)<1e-9
    assert np.min(data[:,12]-data[:,16])>=-1e-12 and np.max(data[:,13]-data[:,17])<=1e-12
    step=v.reshape(-1,100,5)
    ms=step[:,:,0].min(1);Ms=step[:,:,1].max(1);Ks=step[:,:,3].max(1)
    exitcost=step[:,:,4].min(1)
    guard=(v[:,4]-abs(data[:,6])).reshape(-1,100).min(1)>1e-9
    ok=np.concatenate([np.logical_and.accumulate(guard[spans[n]]) for n in ns])
    # Signed displacement needed to reach the nearest point of the half-error set.
    def signed(t,b):
        if cold:return np.clip(b,t-abs(t)/2,t+abs(t)/2)-b
        return np.sign(t-b)*np.maximum(abs(t-b)-abs(t)/2,0.)
    gr=signed(beats[:,2],beats[:,3]);gy=signed(cum[:,0],cum[:,1])
    rearneed=np.maximum(abs(gr)-d*1e-9,0.)/Ks
    yawneed=np.maximum(abs(gy)-1e-9,0.)
    prefix_m=np.concatenate([np.minimum.accumulate(ms[spans[n]]) for n in ns])
    prefix_exit=np.concatenate([np.minimum.accumulate(exitcost[spans[n]]) for n in ns])
    def joint(i,jj):
        tau=int(np.sign(gy[i]))
        if not cold:
            j=np.array(jj,dtype=int)
            oppose=(gr[j]*tau>0)
            O=float(rearneed[j][oppose].sum());S=float(rearneed[j][~oppose].sum())
            P=float((rearneed[j][oppose]/Ms[j][oppose]).sum())
        else:
            O=S=P=0.
            for j in jj:
                if gr[j]*tau>0:
                    O+=float(rearneed[j]);P+=float(rearneed[j]/Ms[j])
                else:S+=float(rearneed[j])
        cost=O+max(S,prefix_m[i]*(yawneed[i]+P))
        return dict(rows=[int(j) for j in jj],yaw_sign=tau,opposing_m=O,aligned_m=S,
            opposing_rad=P,local_m=float(cost),exit_m=float(prefix_exit[i]),lower_m=float(min(cost,prefix_exit[i])))
    # Full and fractional error envelopes. Neither is an evaluated predictor.
    def bandtest(x,y,offset):
        return np.c_[interval_gap(x[:,2],x[:,3],x[:,offset+2:offset+4],cold)/d,
           interval_gap(y[:,0],y[:,1],y[:,offset:offset+2],cold)]
    full=bandtest(beats,cum,10);frac=bandtest(beats,cum,14)
    assert (full+1e-10>=frac).all()
    def describe(ids):
        a=beats[ids];r=a[:,2]-a[:,3];l=a[:,6];z=a[:,7]
        def counts(g):
            yes=(g[ids]>1e-9)&np.c_[guard[ids],ok[ids]]
            return [int(yes[:,0].sum()),int(yes[:,1].sum()),int(yes.any(1).sum())]
        return dict(n=len(ids),valid=[int(guard[ids].sum()),int(ok[ids].sum())],
             lateral=int((abs(l)>abs(z)+d*1e-10).sum()),sine=int((abs(z)>abs(l)+d*1e-10).sum()),
             cancel=int(((l*z<0)&(abs(l)>d*1e-10)&(abs(z)>d*1e-10)).sum()),
             mae_m=[float(abs(q).mean()) for q in (r,l,z)] if len(ids) else [],
             full_excluded=counts(full),partial_excluded=counts(frac))
    labels={'B4':'B','B2':'B2',**{str(i):'row'+str(i) for i in (1156,1425,1547,2340,2751)}}
    cases={}
    for key,k in labels.items():
        rec=prior['yaw']['cases'][k];n=rec['name'];i=rec['label'];ids=spans[n];jj=ids[ids<=i]
        assert jj[-1]==i and len(jj)+1==rec['beat']
        mandatory=[int(jj[q-2]) for q in (4,5)] if key=='B4' else []
        diagnostic=[int(jj[q-2]) for q in (5,7)] if key=='B2' else mandatory
        cases[key]=dict(name=n,label=i,beat=rec['beat'],segments=beats[jj].tolist(),halves=half[jj].tolist(),
             cumulative=cum[jj].tolist(),guard=np.c_[guard[jj],ok[jj]].tolist(),
             gaps=np.c_[full[jj],frac[jj]].tolist(),budget=np.c_[gr[jj],rearneed[jj],gy[jj],prefix_m[jj]*yawneed[jj]].tolist(),
             endpoint=joint(i,mandatory),diagnostic=joint(i,diagnostic),hard_endpoint=key in ('B4','B2'))
    flags={k:dict(required_rows=v0['endpoint']['rows'],exclude_yaw=v0['guard'][-1][1] and v0['gaps'][-1][1]>1e-9,
             exclude_rear=[j for j in v0['endpoint']['rows'] if guard[j] and full[j,0]>1e-9]) for k,v0 in cases.items() if v0['hard_endpoint']}
    evidence=any(w['exclude_yaw'] or w['exclude_rear'] for w in flags.values())
    return dict(data=dict(arms={n:describe(ii) for n,ii in spans.items()},
           columns='Y_TI Y_A04 R_TO Rhat L_TO L_QO u minus_d_sine pos neg Ylo Yhi Rlo Rhi partialYlo partialYhi partialRlo partialRhi R3 negative_tilt, m and rad'),
       summary=dict(cases=cases,all=describe(np.arange(4975)),flags=flags,full_error_excluded=bool(evidence),
           closure=closure,full=prior['full'],inherited=prior['inherited'],watched=prior['watched'],
           reference_checks=prior['checks'],new_predictions=0,actor_authorized=False),
       arrays=save(out,role+'_PARTS',data))

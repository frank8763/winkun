"""Use only previously sealed TRAIN witnesses. Refuse to score before H89 is sealed."""
from t1289_motion import *
from t1288_rays import split
from t1289_factor import primary,independent
LETTERS='QVH'
def describe(rows):
    ans={}
    for k,name in enumerate(('swap','origin','tangent','other')):
        r=rows[rows[:,4]==k]
        if not len(r) or k==0:
            ans[name]=dict(n=len(r),frames=len(set(r[:,0])),passed=False);continue
        m=r[:,6]-r[:,5];p=r[:,7:12]
        assert np.max(abs(p.sum(1)-m))<1e-9
        f=np.column_stack([p[:,0],p[:,1],p[:,2]+p[:,3],p[:,4]])
        dominant=(f*m[:,None]>0)&(2*abs(f)-abs(f).sum(1,keepdims=True)>1e-10)
        group,idx=np.unique(r[:,0],return_inverse=True)
        weights=1/np.bincount(idx)[idx];prop=weights@dominant/len(group)
        n=dominant.sum(0);j=0 if k==1 else 2
        ans[name]=dict(n=len(r),frames=len(group),dominant=n.tolist(),mean=prop.tolist(),absolute_mm=(np.mean(abs(p),0)*1000).tolist(),
             cancellation=int((p[:,2]*p[:,3]<-1e-20).sum()),zero=int(r[:,12].sum()),
             passed=bool(k in (1,2) and n[j]*2>len(r) and prop[j]>.5 and not np.any(r[:,12])))
    return ans
def score(out,role):
    assert (out/'SEAL.json').exists()
    cold=role=='INDEPENDENT';tag='FORECAST' if cold else 'MAIN_FORECAST'
    meta=load(out/(tag+'.json'))['data'];prior=load(PRE/(role+'.json'))
    frozen=load(PRE/'CLOSEOUT.json')['completed']
    verify({rel(PRE/(role+suffix)):frozen[rel(PRE/(role+suffix))] for suffix in ['.json','_LABEL.npy']})
    y=np.load(PRE/(role+'_LABEL.npy'),mmap_mode='r');ix=y[:,0].astype(int)
    assert len(ix)==4975 and len(np.unique(ix))==len(ix)
    a=y[:,1:200];old=np.load(PRE/(tag+'_RAYS.npy'),mmap_mode='r')
    q,v=np.split(old[ix],2,axis=1)
    h=np.load(out/(tag+'_RAYS.npy'),mmap_mode='r')[ix]
    arrays=[q,v,h];resource(out)
    target,who,_=split(a);trial=[split(x) for x in arrays]
    dist=np.stack([z[0] for z in trial]);rid=np.stack([z[1] for z in trial])
    ok=rid==who
    arms=prior['data']['arms'];groups=prior['data']['groups']
    assert set(arms)==set(meta['arms'])
    spans={n:np.arange(w['offset'],w['offset']+w['frames']) for n,w in arms.items()}
    def stats(ids):
        n=len(ids);truth=who[ids]
        flags=ok[:,ids];found=rid[:,ids]
        def counts(x):return np.count_nonzero(x,axis=tuple(range(1,x.ndim))).tolist()
        if cold:mae=[math.fsum(abs(z[ids]-target[ids]).ravel())/(n*48) if n else None for z in dist]
        else:mae=abs(dist[:,ids]-target[ids]).mean((1,2)).tolist() if n else [None]*3
        return dict(frames=n,rays=n*48,mae=mae,wrong=counts(~flags),miss=counts((found<0)&(truth>=0)),
           phantom=counts((found>=0)&(truth<0)),swap=counts((found>=0)&(truth>=0)&(~flags)),
           fixed=counts(flags[2]&~flags[:2]),lost=counts(~flags[2]&flags[:2]))
    full=stats(np.arange(len(ix)));base=prior['summary']['full']
    for col in ['wrong','miss','phantom']:assert full[col][:2]==base[col]
    assert max(abs(x-y0) for x,y0 in zip(full['mae'],base['mae']))<1e-9
    assert all(full['wrong'][i]-full['fixed'][i]+full['lost'][i]==full['wrong'][2] for i in [0,1])
    def errors(n):
        span=spans[n];s,m=meta['arms'][n]
        assert np.array_equal(ix[span],np.arange(s,s+len(span))) and m>=len(span)
        rows=[]
        for t,w in enumerate(arrays):
            p,j=np.nonzero(~ok[t,span])
            if not len(j):continue
            current=span[p]
            r=who[current,j];pred=rid[t,current,j];sel=(r<0)|(pred<0)
            reps=np.maximum(r,pred)
            details=np.zeros((len(j),9))
            if sel.any():
                z=a[span,:7];b=w[span,:7]
                if cold:
                    details[sel]=[independent(z,b,k,g,u) for k,g,u in zip(p[sel],j[sel],reps[sel])]
                else:details[sel]=primary(z,b,p[sel],j[sel],reps[sel])
            u=np.column_stack([current,j,r,pred,details,np.full(len(p),t)])
            rows.extend(u.tolist())
        return rows
    names=sorted(arms)
    raw=poolmap(names,errors,out)
    buf=np.asarray([w for r in raw for w in r],dtype=float)
    assert buf.shape==(sum(full['wrong']),14)
    reports={}
    for i,k in enumerate(LETTERS):
        rows=buf[buf[:,13]==i]
        reports[k]=describe(rows)
        assert sum(t['n'] for t in reports[k].values())==full['wrong'][i]
    resource(out)
    statarm={n:dict(offset=arms[n]['offset'],**stats(spans[n])) for n in names}
    data87=load(R/'t1287_drive_attribution'/(role+'.json'))['data']['groups']
    watch={};g={}
    for f,lines in groups.items():
        g[f]={}
        for k,z in lines.items():
            n=f+'/'+k;g[f][k]=dict(valid=z['valid'])
            if not z['valid']:continue
            members=data87[f][k]['names']
            d=stats(np.concatenate([spans[h0] for h0 in members]))
            assert d['wrong'][:2]==z['wrong']
            g[f][k].update(d,complete=z['complete'])
            if n in prior['summary']['watched']:watch[n]=d
    assert set(watch)==set(prior['summary']['watched'])
    focus={}
    for key,(n,b,_) in meta['focus'].items():
        r=spans[n][b-2];beams=[*range(8),*range(38,48)] if key=='D6' else [32]
        idx=44 if key=='D6' else 32
        sel=buf[(buf[:,0]==r)&(buf[:,1]==idx)&(buf[:,13]==0)]
        assert len(sel)==1
        focus[key]=dict(right=ok[:,r,beams].sum(1).tolist(),total=len(beams),ref=sel[0].tolist(),
                        distances=[float(target[r,idx]),*dist[:,r,idx].tolist()])
    tests=dict(targets=all(f['right'][2]==f['total'] for f in focus.values()),zero_lost=not any(full['lost']),
               mae=full['mae'][2]<min(full['mae'][:2]))
    mech=reports['Q']['origin']['passed'] and reports['Q']['tangent']['passed']
    return dict(arrays=save(out,role+'_FACTORS',buf),data=dict(arms=statarm,groups=g,
      columns='T1288 label row, beam, actual role, predicted role, kind (0 swap,1 inside,2 tangent,3 other), actual m, predicted m, forward, lateral, path turn, end turn, person, degenerate, condition (0 Q,1 V,2 H)'),
      summary=dict(full=full,focus=focus,mechanism=mech,reports=reports,tests=tests,candidate=all(tests.values()),
      inherited=prior['summary']['inherited'],watched=watch,actor_authorized=False))

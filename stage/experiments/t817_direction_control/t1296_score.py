"""T1296: post-seal scoring, in metres, with frozen segment and ray clocks."""
from t1296_motion import *
from t1296_boundary import leader,account
from t1288_rays import split
J=R/'t1290_axial_segments'
H=R/'t1289_body_turn'
EPS=1e-10
def score(out,role):
    assert (out/'SEAL.json').exists()
    cold=role=='INDEPENDENT';tag='FORECAST' if cold else 'MAIN_FORECAST'
    def read(d,name):return np.load(d/(name+'.npy'),mmap_mode='r')
    meta=load(out/(tag+'.json'))['data']
    prior=load(Y/(role+'.json'));before=prior
    score91=load(M91/(role+'.json'));arms=prior['data']['arms']
    y=read(Z,role+'_LABEL');ix=y[:,0].astype(int);orig=read(M91,role+'_PARTS')
    assert np.array_equal(ix,orig[:,0]) and len(ix)==4975
    a=y[:,1:200];q,v=np.split(read(Z,tag+'_RAYS')[ix],2,axis=1)
    h,j90=[read(d,tag+'_RAYS')[ix] for d in [H,J]]
    k92=read(K,tag+'_TRANSFER')[ix,:199];w93=read(W,tag+'_COMPONENT')[ix,:199];u94=read(U,tag+'_LIMIT')[ix,:199];y95=read(Y,tag+'_MEMORY')[ix];trans=read(out,tag+'_HALF')[ix]
    arrays=[q,v,h,j90,k92,w93,u94,y95[:,:199],trans[:,:199]]
    assert np.array_equal(trans[:,2:7],j90[:,2:7])
    resource(out)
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
        else:mae=abs(dist[:,ids]-target[ids]).mean((1,2)).tolist() if n else [None]*9
        return dict(frames=n,rays=n*48,mae=mae,wrong=counts(~flags),miss=counts((found<0)&(truth>=0)),
           phantom=counts((found>=0)&(truth<0)),swap=counts((found>=0)&(truth>=0)&(~flags)),
           fixed=counts(flags[8]&~flags[:8]),lost=counts(~flags[8]&flags[:8]))
    full=stats(np.arange(len(ix)));base=before['summary']['full']
    for col in ['wrong','miss','phantom']:assert full[col][:8]==base[col]
    assert max(abs(x-y0) for x,y0 in zip(full['mae'],base['mae']))<1e-9
    assert all(full['wrong'][i]-full['fixed'][i]+full['lost'][i]==full['wrong'][8] for i in range(8))
    entries=score91['data']['entries'];previous=score91['summary']
    origerr=orig[:,2:8];terms=trans[:,199:235].reshape(-1,6,6);pred=terms[:,:3].sum(1)-terms[:,3:].sum(1);res=origerr-pred
    assert np.max(abs(res[:,0]-res[:,1:4].sum(1)))<=1.e-9
    sums=np.zeros((len(ix),2))
    for n,ids in spans.items():
        assert [int(arms[n]['offset']),len(ids)]==score91['data']['spans'][n]
        if not len(ids):continue
        assert np.array_equal(orig[ids,1],np.arange(1,len(ids)+1))
        if cold:
            for k,i in enumerate(ids):
                sums[i]=[math.fsum(z[ids[:k+1],0]) for z in [origerr,res]]
        else:sums[ids]=np.cumsum(np.column_stack((origerr[ids,0],res[ids,0])),axis=0)
    buf=np.column_stack([orig[:,:2],origerr,pred,res,sums])
    def flag(z):
        return np.sign(z)*(abs(z)>EPS)
    def vec(z):
        return np.column_stack((z[:,0:4],z[:,2]+z[:,3]))
    def mean(z):
        if cold:return [math.fsum(abs(x))/len(x) for x in z.T]
        return abs(z).mean(0).tolist()
    def err_stats(ids):
        e,p,r=map(lambda z:vec(z[ids]),[origerr,pred,res])
        actual=flag(e[:,1])*flag(e[:,4])<0;claim=flag(p[:,1])*flag(p[:,4])<0
        hit=(flag(e)==flag(p))&(flag(e)!=0)
        return dict(rows=len(ids),old=mean(np.column_stack((e,sums[ids,0]))),
            new=mean(np.column_stack((r,sums[ids,1]))),sign=hit.sum(0).tolist(),
            actual=int(actual.sum()),claim=int(claim.sum()),tp=int((actual&claim).sum()),
            both=int((actual&hit[:,1]&hit[:,4]).sum()),fp=int((~actual&claim).sum()),
            improved=(abs(e)-abs(r)>EPS).sum(0).tolist(),worse=(abs(r)-abs(e)>EPS).sum(0).tolist())
    motion=err_stats(np.arange(len(ix)))
    assert motion['actual']==3304
    def boundary(rows):
        ids=np.array([v['label'] for v in rows],dtype=int);z=abs(sums[ids])
        return dict(frames=len(ids),mae=mean(z),gain=int((z[:,0]-z[:,1]>EPS).sum()),loss=int((z[:,1]-z[:,0]>EPS).sum()))
    oo=boundary([w for w in entries if w['kind']==1]);tt=boundary([w for w in entries if w['kind']==2])
    assert [oo['frames'],tt['frames']]==[4,148]
    focus={}
    for key,w in previous['focus'].items():
        r=w['label'];n=w['name'];b=w['beat'];ids=spans[n][:b-1]
        assert ids[-1]==r and abs(origerr[ids]-np.array(w['values'])).max()<1e-9
        beams={'3240':[*range(8),*range(38,48)],'B2':[32],'B4':[22],'F0013':[35]}.get(key,[])
        focus[key]=dict(name=n,beat=b,beams=beams,right=ok[:,r,beams].sum(1).tolist(),
          true=who[r,beams].tolist(),predicted=rid[:,r,beams].tolist(),
          old=vec(origerr[ids]).tolist(),pred=vec(pred[ids]).tolist(),new=vec(res[ids]).tolist(),
          cum=sums[r].tolist(),label=r)
    rows,counts,watch96=account(j90,u94,trans[:,:199],y95[:,:199],trans[:,235:247].reshape(-1,6,2),who,rid,ok,focus,cold)
    for w in focus.values():
        ids=spans[w['name']][:w['beat']-1]
        w['ONC']=(terms[ids,:3,:4]-terms[ids,3:,:4]).tolist()
        w['transfer']=trans[ids,247:].tolist()
    def tally(rr):
        return dict(n=len(rr),unique=len({z['label'] for z in rr}),
            toward=sum(z['toward'] for z in rr),leads={k:sum(z['lead']==k for z in rr) for k in ['O','N','C','none']},right=sum(z['recovered'] for z in rr),
            **{k:sum(z['geometry']==k for z in rr) for k in ['origin','tangent','other']})
    mech={k:tally([v for v in rows if v['kind']==k]) for k in ['loss','fix']}
    assert len(rows)<=224 and mech['fix']['n']==91 and mech['loss']['n']==55
    nam=prior['summary']['mechanism']['F0012']['name']
    assert 'F0012' in nam and 'B4' in nam
    special=[v for v in rows if v['kind']=='loss' and v['label'] in spans[nam]]
    assert len(special)==19
    mech['F0012']=dict(name=nam,**tally(special),beats=sorted({int(orig[v['label'],1])+1 for v in special}))
    mech['B4']=dict(geometry=watch96['B4']['geometry'],lead=watch96['B4']['lead'],toward=watch96['B4']['toward'],right=watch96['B4']['recovered'])
    mech['predicted_leaders']=mech['B4']['lead']=='N' and mech['F0012']['leads']['C']==19
    mech['lag_repair']=mech['F0012']['toward']==mech['F0012']['right']==19 and mech['B4']['toward'] and mech['B4']['right']
    def packet(ids):
        return dict(clock=trans[ids,247:253].tolist(),end=trans[ids,253].tolist(),wheel=trans[ids,254:].tolist(),parts=terms[ids,:,0].tolist(),
            halves=terms[ids,:,4:6].tolist(),dist_change=(trans[ids,:2]-u94[ids,:2]).tolist())
    mech['detail']={'F0012':packet(spans[nam][:max(mech['F0012']['beats'])-1]),
            'B4':packet(spans[focus['B4']['name']][:focus['B4']['beat']-1])}
    end,avg=trans[:,253],trans[:,249]
    both=orig[:,1]>1
    assert abs(end-y95[:,249]).max()<1e-9 and np.count_nonzero(~both)==608
    def flag_stats(mask):
        a=end[mask];b=avg[mask]
        return dict(n=len(a),reverse=int((flag(a)*flag(b)<0).sum()),
                    smaller=int((abs(b)+EPS<abs(a)).sum()),larger=int((abs(a)+EPS<abs(b)).sum()),
                    mean_abs=mean(np.stack((a,b),1)) if len(a) else None)
    mech['window']=flag_stats(both)
    mech['wheels']=dict(old_end_half_mae=mean(trans[:,[258,259,264,265]]),new_wheel_changes='UNAVAILABLE')
    hist={k:[v for v in rows if v['lag_kind']==k] for k in ['fix','loss']}
    assert len(hist['fix'])==14 and len(hist['loss'])==43
    mech['prior']={k:tally(rr) for k,rr in hist.items()}
    for key,expected in [('577',17),('3240',18)]:
        ids=spans[focus[key]['name']]
        rr=[v for v in hist['loss'] if v['label'] in ids]
        assert len(rr)==expected
        mech['prior'][key]=dict(**tally(rr),beats=sorted({int(orig[v['label'],1])+1 for v in rr}))
        mech['detail'][key]=packet(ids[:max(mech['prior'][key]['beats'])-1])
    mech['restore35']=sum(mech['prior'][k]['right'] for k in ['577','3240'])
    mech['kept14']=mech['prior']['fix']['right']
    assert full['fixed'][7]>=mech['prior']['loss']['right'] and full['lost'][7]>=14-mech['kept14']
    cur,last=trans[:,247],trans[:,248]
    regimes={'start':(cur!=0)&(last==0),'same':cur*last>0,'reverse':cur*last<0,
             'stop':(cur==0)&(last!=0),'zero':(cur==0)&(last==0)}
    assert (np.stack(list(regimes.values())).sum(0)==1).all()
    mech['regime']={}
    for regime,sel in regimes.items():
        idx=np.flatnonzero(sel)
        d0=abs(origerr[idx,0]-terms[idx,:3,0].sum(1));d1=abs(res[idx,0])
        mech['regime'][regime]=dict(n=len(idx),active=int((abs(terms[idx,3:,0].sum(1))>EPS).sum()),
           transmitted=(abs(trans[idx,250:253])>EPS).sum(0).tolist(),
           improve=int((d1+EPS<d0).sum()),worse=int((d0+EPS<d1).sum()),
           mae=mean(np.column_stack([d0,d1])) if len(idx) else None,
           abs_sums=abs(terms[idx,:,0]).sum(0).tolist(),fixed=int((ok[8,idx]&~ok[6,idx]).sum()),lost=int((ok[6,idx]&~ok[8,idx]).sum()))
    assert sum(z['fixed'] for z in mech['regime'].values())==full['fixed'][6]
    assert sum(z['lost'] for z in mech['regime'].values())==full['lost'][6]
    dtests=[]
    for t in [1,2]:
        f=focus['3240'];e,r,p=[np.asarray(f[k][t]) for k in ['old','new','pred']]
        dtests.append(dict(X=bool(abs(r[0])+EPS<abs(e[0])),A=bool(abs(r[4])+EPS<abs(e[4])),
                     early=bool(flag(e[2])*flag(p[2])>0),late=bool(flag(e[3])*flag(p[3])>0)))
    log=load(V/(role+'.json'))['data']
    names=sorted(arms)
    statarm={n:dict(offset=arms[n]['offset'],**stats(spans[n])) for n in names}
    data87=log['groups']
    watch={};g={}
    for f,lines in groups.items():
        g[f]={}
        for k,z in lines.items():
            n=f+'/'+k;g[f][k]=dict(valid=z['valid'])
            if not z['valid']:continue
            members=data87[f][k]['names']
            d=stats(np.concatenate([spans[h0] for h0 in members]))
            assert d['wrong'][:8]==z['wrong']
            g[f][k].update(d,complete=z['complete'])
            if n in prior['summary']['watched']:watch[n]=d
    assert set(watch)==set(prior['summary']['watched'])
    n6=watch['squares/N6:T1109-F0006-W1-V0']
    assert len(watch)==32 and n6['rays']==1680 and n6['wrong'][3]==0
    tests=dict(mae=all(motion['new'][k]+EPS<motion['old'][k] for k in [0,1,2,3,5]),
       joint=motion['both']*2>motion['actual'],d6motion=all(all(x.values()) for x in dtests),
       d6=focus['3240']['right'][8]==18,n6=n6['wrong'][8]==0 and all(focus[k]['right'][8]==1 for k in ['B2','B4']),
       f13=focus['F0013']['right'][8]==1,zero_lost=not any(full['lost']),rays=full['mae'][8]+EPS<min(full['mae'][:8]),restore=mech['restore35']==35,protect=mech['kept14']==14,lag=mech['lag_repair'],f12=mech['F0012']['right']==19)
    return dict(data=dict(boundaries=rows,arms=statarm,groups=g,columns='forecast index, beat, 3x (X S Aearly Alate Xfirst Xsecond) old/proxy/residual, cum old X, cum new X in m'),
        summary=dict(boundary=watch96,leaders=counts,mechanism=mech,full=full,motion=motion,origin=oo,tangent=tt,focus=focus,watched=watch,dtests=dtests,
        inherited=previous['inherited'],tests=tests,candidate=all(tests.values()),actor_authorized=False),
        arrays=save(out,role+'_PARTS',buf))

"""T1290. No training. Sealed predictions only until both routes match."""
from t1290_motion import *
from t1288_rays import split,AZ
from t1290_segments import scalar,matrix,packet,record,summarize
import cmath
OLD=R/'t1289_body_turn'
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
    before=load(OLD/(role+'.json'))
    h=np.load(OLD/(tag+'_RAYS.npy'),mmap_mode='r')[ix]
    j90=np.load(out/(tag+'_RAYS.npy'),mmap_mode='r')[ix]
    arrays=[q,v,h,j90];resource(out)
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
        else:mae=abs(dist[:,ids]-target[ids]).mean((1,2)).tolist() if n else [None]*4
        return dict(frames=n,rays=n*48,mae=mae,wrong=counts(~flags),miss=counts((found<0)&(truth>=0)),
           phantom=counts((found>=0)&(truth<0)),swap=counts((found>=0)&(truth>=0)&(~flags)),
           fixed=counts(flags[3]&~flags[:3]),lost=counts(~flags[3]&flags[:3]))
    full=stats(np.arange(len(ix)));base=before['summary']['full']
    for col in ['wrong','miss','phantom']:assert full[col][:3]==base[col]
    assert max(abs(x-y0) for x,y0 in zip(full['mae'],base['mae']))<1e-9
    assert all(full['wrong'][i]-full['fixed'][i]+full['lost'][i]==full['wrong'][3] for i in range(3))
    names=sorted(arms)
    oldrows=np.load(OLD/(role+'_FACTORS.npy'),mmap_mode='r')
    oldrows=oldrows[oldrows[:,13]==0]
    assert len(oldrows)==222 and np.all(np.isin(oldrows[:,4],[1.,2.]))
    log=load(R/'t1287_drive_attribution'/(role+'.json'))['data']
    def decompose(n):
        span=spans[n];s,m=meta['arms'][n]
        assert np.array_equal(ix[span],np.arange(s,s+len(span))) and m>=len(span)
        if len(span)==0:return [],[],0.
        selected=oldrows[(oldrows[:,0]>=span[0])&(oldrows[:,0]<=span[-1])]
        if not len(selected):return [],[],0.
        A=a[span,:7];Q=q[span,:7];cmd=log['arms'][n]['commands']
        seq=packet(A,Q,cmd,cold)
        ledger=[];units={};err=0.
        for line in selected:
            r,j,true,pred,k=map(int,line[:5]);i=r-int(span[0]);L=i+1
            assert who[r,j]==true and rid[0,r,j]==pred and true!=pred and min(true,pred)<0
            assert max(true,pred) in (0,1)
            piece=(scalar if cold else matrix)(A,Q,i,j,max(true,pred),seq)
            err=max(err,abs(float(piece[:,0].sum()-line[7])),float(abs(piece[:,0]-piece[:,1]-piece[:,2]).max()))
            assert err<=1e-9
            ledger.append(np.column_stack([np.tile([r,j,k],(L,1)),np.arange(1,L+1),seq[:L],piece]))
            units[(r,k)]=units.get((r,k),0)+1
        items=[record(n,r,k,seq[:r-int(span[0])+1],count) for (r,k),count in sorted(units.items())]
        return ledger,items,err
    pieces=poolmap(names,decompose,out)
    buf=np.concatenate([z for rows,_,_ in pieces for z in rows])
    allitems=[u for _,items,_ in pieces for u in items]
    maxerr=max(float(t[2]) for t in pieces)
    oset=[r for r in allitems if r['kind']==1];tset=[r for r in allitems if r['kind']==2]
    origin=summarize(oset);tangent=summarize(tset)
    assert (len(oset),len(tset),origin['rays'],tangent['rays'])==(4,148,72,150)
    assert len({(r['label'],r['kind']) for r in allitems})==152
    common=origin['both']==4 and tangent['both']*2>148
    peak=origin['distributed']==4 and all(r['peak']>0 for r in oset) and len({(r['peak'],r['peak_sign']) for r in oset})==1
    resource(out)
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
            assert d['wrong'][:2]==z['wrong']
            g[f][k].update(d,complete=z['complete'])
            if n in prior['summary']['watched']:watch[n]=d
    assert set(watch)==set(prior['summary']['watched'])
    def margin(p,j):
        if cold:
            z=((complex(*p[3:5])-complex(*p[:2]))*cmath.exp(-1j*p[2])-.48)*cmath.exp(-1j*AZ[j])
            return float(abs(z-min(6.,max(0.,z.real)))-.22)
        d=p[3:5]-p[:2]-.48*np.array([np.cos(p[2]),np.sin(p[2])])
        theta=p[2]+AZ[j];unit=np.array([np.cos(theta),np.sin(theta)])
        return float(np.linalg.norm(d-unit*np.clip(d@unit,0,6))-.22)
    n2=meta['focus']['N6'][0];n4=n2[:-2]+'B4'
    assert n2.endswith('-B2') and n4 in spans
    key='squares/N6:T1109-F0006-W1-V0'
    nn=stats(np.concatenate([spans[p] for p in log['groups']['squares'][key.split('/')[1]]['names']]))
    focus={}
    for code,n,b,j in [('B2',n2,11,32),('B4',n4,7,22)]:
        r=spans[n][b-2];ms=[margin(z[r],j) for z in [a]+arrays]
        delta=[ms[4]-ms[1],ms[3]-ms[4]]
        assert abs(sum(delta)-(ms[3]-ms[1]))<=1e-9
        focus[code]=dict(name=n,beat=b,beam=j,margins=ms,turn_then_path=delta,
            roles=[int(who[r,j]),*rid[:,r,j].tolist()],right=ok[:,r,j].tolist(),distances=[float(target[r,j]),*dist[:,r,j].tolist()])
    d=spans[meta['focus']['D6'][0]][3];beams=[*range(8),*range(38,48)]
    dr=ok[:,d,beams].sum(1).tolist()
    assert dr[0]==0 and focus['B2']['right'][0:3:2]==[False,True] and focus['B4']['right'][0:3:2]==[True,False]
    tests=dict(n6=all(u['right'][3] for u in focus.values()) and nn['lost'][0]==nn['lost'][2]==0,
               d6=dr[3]==18,zero_lost=not any(full['lost']),mae=full['mae'][3]<min(full['mae'][:3]))
    return dict(arrays=save(out,role+'_FACTORS',buf),data=dict(arms=statarm,groups=g,segments=allitems,
        columns='label row, beam, kind, start beat (end=start+1), actual, predicted, e, c, e-c, cum_e, cum_c, cum_rest, projected e, projected c, projected residual (m)',
        order='Q86 V87 H89 J90. Focus roles, distances and margins prepend actual. Segment records correspond to columns 4:12.'),
        summary=dict(full=full,origin=origin,tangent=tangent,origin_frames=oset,common=common,peak_match=peak,
             rows=len(buf),max_projection_error=maxerr,n6=nn,focus=focus,d6=dr,tests=tests,candidate=all(tests.values()),
             inherited=prior['summary']['inherited'],watched=watch,actor_authorized=False))

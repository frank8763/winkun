"""T1297: certificate audit. Read scoring records only after the double seal."""
from t1297_motion import *
from t1288_rays import split
from t1297a_pending import world_gap
EPS=1e-9
def combine(forms,cold):
    # Work with the outward relaxation of BOTH necessary inequalities.
    a,b=(forms[k]['form'] for k in ('A','B'))
    if cold:
        from fractions import Fraction as F
        aa,bb=[[F.from_float(t)-F(1,10**9) for t in line] for line in (a,b)]
        dual=[float(x+8*y) for x,y in zip(aa,bb)]
    else:
        mat=np.array([a,b])-EPS
        aa,bb=mat
        dual=(np.array([1.,8.])@mat).tolist()
    bounds={}
    for k,ix in [('Y',[1]),('M',[2]),('cone',[1,2])]:
        sa=min(aa[i] for i in ix);sb=min(bb[i] for i in ix)
        upper=math.ceil(-aa[0]*10000/sa)/10000 if sa>0 else None
        lower=math.floor(-bb[0]*10000/sb)/10000 if sb<0 else None
        bounds[k]=dict(upper=upper,lower=lower,empty=bool(upper is not None and lower is not None and upper<lower))
    return dict(dual=dual,bounds=bounds,proved=bool(min(dual)>0 and all(x['empty'] for x in bounds.values())))
def score(out,role):
    cold=role=='INDEPENDENT';tag='FORECAST' if cold else 'MAIN_FORECAST'
    assert (out/'SEAL.json').is_file()
    def read(d,key):return np.load(d/(key+'.npy'),mmap_mode='r')
    meta=load(out/(('SUPPORT' if cold else tag)+'.json'))['data'];forms=meta['support']
    raw=read(R/'t1288_ray_boundary',role+'_LABEL')
    ix=raw[:,0].astype(int);assert len(set(ix))==len(ix)==4975
    prior=load(SOURCES[-1][0]/(role+'.json'))
    s=prior['summary'];arms=prior['data']['arms'];resource(out)
    _,ref,src=endpoints(tag)
    assert meta['arms']==ref and set(ref)==set(arms)
    def label(arr):
        if cold:
            x=arr[:,7:55];y=arr[:,55:103]
            return np.where((x>=6)&(y>=6),-1,np.where(x<=y,0,1))
        return split(arr)[1]
    truth=label(raw[:,1:200]);est=np.stack([label(z[ix]) for z in src])
    flags=est==truth
    assert (~flags).sum((1,2)).tolist()==s['full']['wrong'][-3:]
    # Only the still unstarted scoring test. A correct vertex precludes forced error.
    need=(~flags).any(0)
    for k in ('B2','B4','F0013'):
        d=s['focus'][k];need[d['label'],d['beams']]=True
    for k,q in forms.items():
        r,=np.flatnonzero(ix==q['index']);need[r,q['beam']]=True
    assert int(need.sum())<=628
    rows0=np.argwhere(need)
    if cold:
        shadow={}
        miss=np.zeros_like(need);phantom=np.zeros_like(need)
        for i,b in rows0:
            bounds=world_gap(src,ix[i],b)
            shadow[i,b]=bounds
            h=truth[i,b]
            if h in (0,1):miss[i,b]=bounds[h][3]>EPS
            else:phantom[i,b]=any(z[4]<-EPS for z in bounds)
    else:
        table=read(out,tag+'_CONE')[ix]
        lo=table[:,:,:,3];hi=table[:,:,:,4]
        miss=(truth>=0)&(np.take_along_axis(lo,truth.clip(min=0)[:,None],1)[:,0]>EPS)
        phantom=(truth<0)&(hi.min(1)<-EPS)
        shadow={(i,b):table[i,:,b].tolist() for i,b in rows0}
    proof=[[int(i),int(b),shadow[i,b]] for i,b in rows0]
    bad=miss|phantom
    assert not (flags&bad).any()
    spans={n:np.arange(r['offset'],r['offset']+r['frames'],dtype=int) for n,r in arms.items()}
    for n,ids in spans.items():
        assert np.array_equal(ix[ids],ref[n][0]+np.arange(len(ids)))
    def counts(ids):
        return dict(rays=48*len(ids),forced=int(bad[ids].sum()),miss=int(miss[ids].sum()),phantom=int(phantom[ids].sum()),
                    wrong=(~flags[:,ids]).sum((1,2)).tolist(),frames=int(bad[ids].any(1).sum()))
    byarm={n:counts(ids) for n,ids in spans.items()}
    full=counts(np.arange(len(ix)));full['arms']=sum(v['forced']>0 for v in byarm.values())
    assert sum(v['forced'] for v in byarm.values())==full['forced']
    def rays(i,b):
        return dict(index=int(ix[i]),label=int(i),beam=int(b),truth=int(truth[i,b]),roles=est[:,i,b].tolist(),
                    forced=bool(bad[i,b]),gaps=shadow[i,b])
    witnesses={}
    for key,d in forms.items():
        idx=spans[d['name']][d['beat']-2];beam=d['beam']
        assert ix[idx]==d['index']
        selected=s['focus'][{'A':'3240','B':'B4'}[key]]
        assert int(idx)==selected['label'] and selected['name']==d['name'] and selected['beat']==d['beat']
        witnesses[key]=rays(idx,beam)
    cert=combine(forms,cold)
    cert['front_verified']=all(v['truth']==0 for v in witnesses.values())
    cert['impossible']=cert['proved'] and cert['front_verified']
    gain=~flags[0]&flags[1];loss=flags[0]&~flags[1]
    def pack(mask):
        i,b=np.where(mask)
        return dict(n=len(i),forced=int(bad[i,b].sum()),right=flags[:,i,b].sum(1).tolist(),
                    rows=[rays(j,k) for j,k in zip(i,b)])
    groups={'gain14':pack(gain),'loss43':pack(loss)}
    assert groups['gain14']['n']==14 and groups['loss43']['n']==43
    for key,n0 in [('577',17),('3240',18),('F0012',19)]:
        n=s['mechanism'][key]['name'] if key=='F0012' else s['focus'][key]['name']
        mask=np.zeros_like(bad);ids=spans[n];mask[ids]=(~flags[0] if key=='F0012' else loss)[ids]
        groups[key]=pack(mask);assert groups[key]['n']==n0
    for k in ('B2','B4','F0013'):
        d=s['focus'][k];mask=np.zeros_like(bad);mask[d['label'],d['beams']]=True
        groups[k]=pack(mask)
    watch={};lines=load(R/'t1287_drive_attribution'/(role+'.json'))['data']['groups']
    for k,v in s['watched'].items():
        f,g=k.split('/',1)
        ids=np.concatenate([spans[n] for n in lines[f][g]['names']])
        w=counts(ids);assert w['wrong']==v['wrong'][-3:];watch[k]=w
    assert len(watch)==32
    summary=dict(full=full,certificate=cert,witnesses=witnesses,forms=forms,
        focus={k:{i:w[i] for i in ('n','forced','right')} for k,w in groups.items()},watched=watch,
        inherited=s['inherited'],actor_authorized=False)
    rows=np.stack([truth,*est,miss.astype(int)+2*phantom.astype(int)],axis=1).astype('i1')
    return dict(data=dict(arms=byarm,groups=groups,checked_bounds=proof,columns='label order: truth U Y M reason (1=forced target absent, 2=forced phantom, 0=uncertified)'),
                summary=summary,arrays=save(out,role+'_PARTS',rows))

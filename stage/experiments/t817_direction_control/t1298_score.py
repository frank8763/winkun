"""T1298. Score only after forecast sealing. No parameter choices."""
from t1298_motion import *
from t1298_normal import account
from t1288_rays import split
from t1297_motion import SOURCES
P=R/'t1297a_pending'
Z=R/'t1288_ray_boundary'
ORDER=['Q86','V87','H89','J90','K92','W93','U94','Y95','M96','R98']
def score(out,role):
    cold=role=='INDEPENDENT';tag='FORECAST' if cold else 'MAIN_FORECAST'
    assert (out/'SEAL.json').is_file()
    def get(folder,s):return np.load(folder/(s+'.npy'),mmap_mode='r')
    truth=get(Z,role+'_LABEL');ix=truth[:,0].astype(int);a=truth[:,1:200]
    assert len(set(ix))==len(ix)==4975
    x,y=np.split(get(Z,tag+'_RAYS')[ix],2,axis=1)
    arr=[x,y]+[get(R/f,tag+'_'+k)[ix,:199] for f,k in [('t1289_body_turn','RAYS'),('t1290_axial_segments','RAYS'),('t1292_axial_transfer','TRANSFER'),('t1293_drive_component','COMPONENT')]]
    arr.extend([get(d,tag+'_'+k)[ix,:199] for d,k in SOURCES])
    arr.append(get(out,tag+'_TURN')[ix])
    prev=load(P/(role+'.json'));hist=load(SOURCES[-1][0]/(role+'.json'))
    arms=hist['data']['arms'];s=hist['summary'];ref=load(out/(tag+'.json'))['data']['arms']
    assert set(arms)==set(ref)
    spans={n:np.arange(r['offset'],r['offset']+r['frames'],dtype=int) for n,r in arms.items()}
    for n,i in spans.items():assert np.array_equal(ix[i],ref[n][0]+np.arange(len(i)))
    def ray(x):
        if cold:
            f=x[:,7:55];r=x[:,55:103];d=np.minimum(f,r)
            return d,np.where(d>=6.,-1,np.where(f<=r,0,1))
        return split(x)[:2]
    td,who=ray(a);dist,pred=map(np.stack,zip(*(ray(x) for x in arr)))
    ok=pred==who;new=ok[-1]
    before=get(P,role+'_PARTS');assert np.array_equal(before[:,:4],np.stack([who,*pred[6:9]],1))
    def count(mask):return mask.sum((1,2)).astype(int).tolist()
    def stats(ids):
        o=ok[:,ids];p=pred[:,ids];d=td[ids];v=who[ids]
        m=abs(dist[:,ids]-d)
        mae=([math.fsum(z.ravel())/z.size for z in m] if cold else m.mean((1,2)).tolist()) if len(ids) else [None]*10
        return dict(rays=len(ids)*48,wrong=count(~o),mae=mae,miss=count((p<0)&(v>=0)),phantom=count((p>=0)&(v<0)),
                    swap=count((p>=0)&(v>=0)&~o),fixed=count(~o[:-1]&o[-1]),lost=count(o[:-1]&~o[-1]))
    allrows=np.arange(len(ix));full=stats(allrows)
    assert full['wrong'][:9]==s['full']['wrong']
    assert all(full['wrong'][i]-full['fixed'][i]+full['lost'][i]==full['wrong'][-1] for i in range(9))
    byarm={n:stats(k) for n,k in spans.items()}
    lines=load(V/(role+'.json'))['data']['groups'];watch={}
    for name,last in s['watched'].items():
        f,g=name.split('/',1);keys=lines[f][g]['names'];watch[name]=stats(np.concatenate([spans[n] for n in keys]))
        assert watch[name]['wrong'][:9]==last['wrong']
    assert len(watch)==32
    groups={};cases={};mask0=ok[6]&~ok[7]
    def group(k,m,n):
        i,b=np.nonzero(m);assert int(i.size)==n,(k,i.size,n)
        groups[k]=dict(n=n,right=ok[:,i,b].sum(1).tolist(),remaining=np.stack([i,b],1)[~new[i,b]].tolist())
    group('gain14',~ok[6]&ok[7],14);group('loss43',mask0,43);group('cert171',before[:,4]>0,171)
    for k,num in [('577',17),('3240',18),('F0012',19)]:
        n=(s['mechanism'] if k=='F0012' else s['focus'])[k]['name']
        m=np.zeros_like(new);ids=spans[n];m[ids]=(~ok[6] if k=='F0012' else mask0)[ids];group(k,m,num)
    for k in ('B2','B4','F0013'):
        t=s['focus'][k];m=np.zeros_like(new);m[t['label'],t['beams']]=True;group(k,m,1)
    for key,k,b in [('A','3240',44),('B','B4',22),('B2','B2',32),('F0013','F0013',35),('B0','577',0)]:
        t=s['focus'][k];i=t['label']
        if key in ('A','B'):
            q=prev['summary']['forms'][key]
            assert ix[i]==q['index'] and b==q['beam'] and t['name']==q['name'] and who[i,b]==0
        r=int(max(who[i,b],*pred[6:,i,b]))
        if r<0:r=int(np.argmin([a[i,7+b],a[i,55+b]]))
        cases[key]=dict(label=i,name=t['name'],beat=t['beat'],beam=b,person=r,truth=int(who[i,b]),
             roles=pred[6:,i,b].tolist(),details=[account(x[i],a[i],b,r,cold) for x in arr[6:]])
    resource(out)
    def scan(n):
        result=[]
        for j in range(6,10):
            ii,jj=np.nonzero(~ok[j,spans[n]])
            for off,b in zip(ii,jj):
                i=spans[n][off]
                for r in sorted({int(who[i,b]),int(pred[j,i,b])}-{-1}):
                    result.append(dict(index=j,label=int(i),beat=int(off)+2,beam=int(b),person=r,
                        truth=int(who[i,b]),found=int(pred[j,i,b]),**account(arr[j][i],a[i],b,r,cold)))
        return result
    parts=[z for t in poolmap(sorted(arms),scan,out) for z in t]
    assert len(parts)+20<=4096
    def summary(rows):
        den={}
        for r in rows:den[r['label']]=den.get(r['label'],0)+1
        return dict(n=len(rows),frames=len(den),leaders=[sum(x['leader']==j for x in rows) for j in range(7)],
          lateral_yaw=sum(x['lateral_yaw'] for x in rows),opposed=sum(x['opposed'] for x in rows),undefined=sum(x['undefined'] for x in rows),
          equal_frame=[math.fsum(1/den[x['label']] for x in rows if x['leader']==j)/len(den) if den else None for j in range(7)])
    mechs={ORDER[k]:{kind:summary([x for x in parts if x['index']==k and x['kind']==kind]) for kind in ('origin','tangent','other')} for k in range(6,10)}
    f={k:v['right'][-1] for k,v in groups.items()}
    checks=dict(A_Y_long=cases['A']['details'][1]['leader']==0,B_U_transverse_yaw=cases['B']['details'][0]['lateral_yaw'],
         fix43=f['loss43']==43,keep14=f['gain14']==14,keep35=f['577']+f['3240']==35,repair19=f['F0012']==19,
         B2=f['B2']==1,B4=f['B4']==1,F0013=f['F0013']==1,N6=watch['squares/N6:T1109-F0006-W1-V0']['wrong'][-1]==0,
         escape=f['cert171']>0,no_loss=not any(full['lost']),range_mae=full['mae'][-1]+1e-10<min(full['mae'][:-1]))
    rows=np.stack([who,*pred,before[:,4]],axis=1).astype('i1')
    return dict(data=dict(arms=byarm,parts=parts,groups=groups,columns='truth, ten roles in order, T1297A triangle reason'),
          summary=dict(full=full,order=ORDER,groups={k:{'n':v['n'],'right':v['right']} for k,v in groups.items()},
          cases=cases,mechanism=mechs,checks=checks,candidate=all(checks.values()),watched=watch,inherited=s['inherited'],actor_authorized=False),
          arrays=save(out,role+'_PARTS',rows))

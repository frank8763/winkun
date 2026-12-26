"""T1306. Score only after forecast sealing. No parameter choices."""
from t1306_motion import *
from t1306_split import breakdown
from t1298_normal import account
from t1288_rays import split
from t1297_motion import SOURCES
P=R/'t1297a_pending'
Z=R/'t1288_ray_boundary'
ORDER=['Q86','V87','H89','J90','K92','W93','U94','Y95','M96','R98','C99','A00','A02','A03','A04','A06']
def score(out,role):
    cold=role=='INDEPENDENT';tag='FORECAST' if cold else 'MAIN_FORECAST'
    assert (out/'SEAL.json').is_file()
    def get(folder,s):return np.load(folder/(s+'.npy'),mmap_mode='r')
    truth=get(Z,role+'_LABEL');ix=truth[:,0].astype(int);a=truth[:,1:200]
    assert len(set(ix))==len(ix)==4975
    x,y=np.split(get(Z,tag+'_RAYS')[ix],2,axis=1)
    arr=[x,y]+[get(R/f,tag+'_'+k)[ix,:199] for f,k in [('t1289_body_turn','RAYS'),('t1290_axial_segments','RAYS'),('t1292_axial_transfer','TRANSFER'),('t1293_drive_component','COMPONENT')]]
    arr.extend([get(d,tag+'_'+k)[ix,:199] for d,k in SOURCES])
    arr.append(get(OLD,tag+'_TURN')[ix]);arr.append(get(C,tag+'_RAYS')[ix]);arr.append(get(A,tag+'_RAYS')[ix]);arr.append(get(P02,tag+'_RAYS')[ix]);arr.append(get(P03,tag+'_RAYS')[ix]);arr.append(get(P04,tag+'_RAYS')[ix]);arr.append(get(out,tag+'_RAYS')[ix])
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
        mae=([math.fsum(z.ravel())/z.size for z in m] if cold else m.mean((1,2)).tolist()) if len(ids) else [None]*16
        return dict(rays=len(ids)*48,wrong=count(~o),mae=mae,miss=count((p<0)&(v>=0)),phantom=count((p>=0)&(v<0)),
                    swap=count((p>=0)&(v>=0)&~o),fixed=count(~o[:-1]&o[-1]),lost=count(o[:-1]&~o[-1]))
    allrows=np.arange(len(ix));full=stats(allrows)
    assert full['wrong'][:9]==s['full']['wrong']
    last98=get(OLD,role+'_PARTS');assert np.array_equal(pred[:10],last98[:,1:11].transpose(1,0,2))
    last99=get(C,role+'_PARTS');assert np.array_equal(pred[:11],last99[:,1:12].transpose(1,0,2))
    last00=get(A,role+'_PARTS');assert np.array_equal(pred[:12],last00[:,1:13].transpose(1,0,2))
    last02=get(P02,role+'_PARTS');assert np.array_equal(pred[:13],last02[:,1:14].transpose(1,0,2))
    last03=get(P03,role+'_PARTS');assert np.array_equal(pred[:14],last03[:,1:15].transpose(1,0,2))
    last04=get(P04,role+'_PARTS');assert np.array_equal(pred[:15],last04[:,1:16].transpose(1,0,2))
    assert all(full['wrong'][i]-full['fixed'][i]+full['lost'][i]==full['wrong'][-1] for i in range(15))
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
    group('Rgain1',~ok[6]&ok[9],1);group('Rloss3',ok[6]&~ok[9],3)
    group('A00gain3',~ok[6]&ok[11],3);group('A00loss5',ok[6]&~ok[11],5)
    group('A02gain9',~ok[6]&ok[12],9);group('A02loss24',ok[6]&~ok[12],24)
    group('A03gain22',~ok[6]&ok[13],22);group('A03loss27',ok[6]&~ok[13],27)
    group('A04gain4',~ok[6]&ok[14],4);group('A04loss1',ok[6]&~ok[14],1)
    assert int(np.nonzero(ok[6]&~ok[14])[0][0])==1547
    focus={k:(u['name'],u['label']) for k,u in cases.items()}
    changed={}
    for i,b in np.argwhere(ok[6]!=ok[9]):
        n,=[k for k,v0 in spans.items() if i in v0]
        key='R'+str(i)
        focus[key]=(n,int(i));changed[key]=dict(name=n,label=int(i),beam=int(b),truth=int(who[i,b]),roles=pred[6:,i,b].tolist())
    assert set(changed)=={'R2114','R3615','R4329','R4477'}
    for i,b in np.argwhere((ok[6]!=ok[11])|(ok[6]!=ok[12])|(ok[6]!=ok[13])|(ok[6]!=ok[14])|(ok[6]!=new)|(ok[11]!=new)):
        n,=[k for k,v0 in spans.items() if i in v0]
        key='row'+str(i)
        focus[key]=(n,int(i))
        if key not in changed:changed[key]=dict(name=n,label=int(i),beams=[],truth=[],roles=[])
        changed[key]['beams'].append(int(b));changed[key]['truth'].append(int(who[i,b]))
        changed[key]['roles'].append(pred[6:,i,b].tolist())
    dec,extra=breakdown(out,role,spans,ref,ix,a,arr[6],arr[15],focus)
    f={k:v['right'][-1] for k,v in groups.items()}
    u=dec['transport']['step'];v=dec['baseline']
    tests=dict(keep4=f['A04gain4']==4,repair1=f['A04loss1']==1,
        req_yaw=u['yaw']['model']+1e-10<u['yaw']['zero'],req_rear=u['rear']['model']+1e-10<u['rear']['zero'],
        beat_A04=dec['increments']['rear'][2]+1e-10<v['rear'],yaw_A04=dec['all']['yaw'][2]+1e-10<v['yaw'],
        across_A04=dec['across']['half_mae'][2]+1e-10<v['across'],keep22=f['A03gain22']==22,repair27=f['A03loss27']==27,keep9=f['A02gain9']==9,repair24=f['A02loss24']==24,cross_improves=dec['across']['half_mae'][2]+1e-10<min(dec['across']['half_mae'][:2]),keep3=f['A00gain3']==3,repair5=f['A00loss5']==5,rear_both=all(dec['B4_segments']),rear_mae=dec['increments']['rear'][2]+1e-10<min(dec['increments']['rear'][:2]),B2_half=dec['cases']['B2']['same_half'],half=dec['cases']['B']['same_half'],yaw_mae=dec['all']['yaw'][2]+1e-10<min(dec['all']['yaw'][:2]),
        keep1=f['Rgain1']==1,repair3=f['Rloss3']==3,fix43=f['loss43']==43,keep14=f['gain14']==14,
        keep35=f['577']+f['3240']==35,repair19=f['F0012']==19,
        B2=f['B2']==1,B4=f['B4']==1,F0013=f['F0013']==1,N6=watch['squares/N6:T1109-F0006-W1-V0']['wrong'][-1]==0,
        escape=f['cert171']>0,no_loss=not any(full['lost']),range_mae=full['mae'][-1]+1e-10<min(full['mae'][:-1]))
    rows=np.stack([who,*pred,before[:,4]],axis=1).astype('i1')
    extra.update(save(out,role+'_PARTS',rows))
    return dict(data=dict(arms=byarm,groups=groups,columns='truth, sixteen roles in order, T1297A triangle reason'),
          summary=dict(full=full,order=ORDER,groups={k:{'n':v['n'],'right':v['right']} for k,v in groups.items()},
          cases=cases,changed=changed,yaw=dec,checks=tests,candidate=all(tests.values()),watched=watch,
          inherited=s['inherited'],actor_authorized=False),arrays=extra)

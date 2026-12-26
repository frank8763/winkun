"""T1291 post-seal. Reconstruct active local motion only. No future controls."""
from t1291_motion import *
from t1288_rays import split
OLD=R/'t1290_axial_segments'
ATTR=R/'t1283_ray_attribution'
EPS=1.e-10
def lead(x):
    e,s=float(x[0]),float(x[1]);a=float(x[2]+x[3])
    if abs(e)<=EPS:return 'tie'
    if abs(s)>abs(a)+EPS and s*e>0:return 'S'
    if abs(a)>abs(s)+EPS and a*e>0:return 'A'
    return 'tie'
def result(x):
    y=x.sum(0);assert abs(y[0]-y[1:4].sum())<=1e-9
    return dict(values=x.tolist(),total=y.tolist(),dominant=lead(y),by_step=[lead(w) for w in x],
                opposed=bool(y[1]*(y[2]+y[3])<0 and min(abs(y[1]),abs(y[2]+y[3]))>EPS))
def count(items):
    return dict(n=len(items),S=sum(i['dominant']=='S' for i in items),A=sum(i['dominant']=='A' for i in items),
                tie=sum(i['dominant']=='tie' for i in items),opposed=sum(i['opposed'] for i in items))
def score(out,role):
    assert (out/'SEAL.json').exists()
    cold=role=='INDEPENDENT';tag='FORECAST' if cold else 'MAIN_FORECAST'
    prev=load(OLD/(role+'.json'));meta=load(out/(tag+'.json'))['data']
    arms=prev['data']['arms'];labels=load(ATTR/(role+'.json'))['data']['arms']
    anchor=load(P/(tag+'.json'))['data']['arms']
    def read(root,name):return np.load(root/(name+'.npy'),mmap_mode='r',allow_pickle=False)
    q=read(out,tag+'_MOTION');raw=read(P,tag+'_DELTA');parts=read(ATTR,role+'_PARTS')
    y=read(Z,role+'_LABEL');ix=y[:,0].astype(int)
    assert len(ix)==4975 and len(set(ix))==4975 and set(arms)==set(meta['arms'])==set(anchor)==set(labels)
    def one(n):
        off,L=meta['arms'][n];u=arms[n];i=u['offset'];m=u['frames']
        assert np.array_equal(ix[i:i+m],np.arange(off,off+m))
        start=anchor[n]['start'];length=labels[n]['length'];t=100*m
        assert 0<=m<=L and t<length<=t+100 and length<=anchor[n]['length']
        sl=slice(start,start+t)
        assert np.all(parts[sl,17]>=0)
        if cold:
            a=raw[sl,3:6]-parts[sl,25:28]
            a[:,2]=np.angle(np.exp(1j*a[:,2]))
        else:
            a=np.empty((t,3));a[:,:2]=np.subtract(raw[sl,3:5],parts[sl,25:27])
            u0=raw[sl,5]-parts[sl,27];a[:,2]=np.arctan2(np.sin(u0),np.cos(u0))
        return np.vstack(([0.,0.,0.],a)),float(anchor[n]['velocity'][0])
    names=sorted(arms,key=lambda n:(arms[n]['offset'],n))
    vals=poolmap(names,one,out);resource(out)
    active=[(x,v) for x,v in vals if len(x)>1]
    obs=combine(active,cold);pred=q[ix]
    assert obs.shape==pred.shape==(4975,9)
    pose_err=max(float(np.max(abs(obs[:,:2]-y[:,1:3]))),float(np.max(abs(np.exp(1j*obs[:,2])-np.exp(1j*y[:,3])))))
    assert pose_err<=1e-9,pose_err
    e=pred[:,3:]-obs[:,3:]
    assert max(abs(e[:,0]-e[:,1:4].sum(1)).max(),abs(e[:,0]-e[:,4:].sum(1)).max())<1.e-9
    beat=np.concatenate([np.arange(1,arms[n]['frames']+1) for n in names]);first=beat==1
    assert abs(e[first,1]).max()<1e-10
    buf=np.column_stack((ix,beat,e,obs[:,3:],pred[:,3:]))
    def get(n,b):
        i=arms[n]['offset'];assert 2<=b<=arms[n]['frames']+1
        return dict(name=n,beat=b,label=i+b-2,**result(e[i:i+b-1]))
    entries=[];match=0.
    for r in prev['data']['segments']:
        item=get(r['name'],r['beat'])
        assert r['label']==item['label']
        sl=slice(arms[r['name']]['offset'],r['label']+1)
        truth=np.array(r['segments'])
        match=max(match,float(abs(np.column_stack((obs[sl,3],pred[sl,3],e[sl,0]))-truth[:,:3]).max()))
        entries.append(dict(kind=r['kind'],rays=r['rays'],**item))
    assert match<=1e-9,match
    oo=[r for r in entries if r['kind']==1];tt=[r for r in entries if r['kind']==2]
    assert len(oo)==4 and len(tt)==148 and sum(v['rays'] for v in entries)==222
    focus={str(r['label']):r for r in oo}
    n=meta['focus']['N6'][0];n4=n[:-2]+'B4'
    focus.update(B2=get(n,11),B4=get(n4,7))
    harmed=[k for k,v in arms.items() if v['lost'][2]]
    assert len(harmed)==1 and harmed[0].endswith('F0013-W1-V0-B4')
    n=harmed[0];j=arms[n]['offset'];sl=slice(j,j+arms[n]['frames'])
    actual=split(y[sl,1:200])[1]
    h,jj=[split(read(folder,tag+'_RAYS')[ix[sl]])[1] for folder in (R/'t1289_body_turn',OLD)]
    lost=np.argwhere((actual==h)&(actual!=jj))
    assert lost.shape==(1,2)
    focus['F0013']=dict(beam=int(lost[0,1]),**get(n,int(lost[0,0])+2))
    d6=focus['3240'];t16=focus['16']
    assert d6['name']==meta['focus']['D6'][0] and d6['beat']==5
    two=d6['by_step'][1:3]==['S','S'];single=t16['by_step'][2]=='A'
    orig=count(oo);tan=count(tt)
    def steps(w):
        return count([result(z[None]) for z in w])
    stats=dict(origin=orig,tangent=tan,all_segments=steps(e),first=steps(e[first]),later=steps(e[~first]))
    return dict(arrays=save(out,role+'_PARTS',buf),data=dict(entries=entries,focus=focus,
        columns='T1288 prediction row, start beat, [Q minus actual, actual, Q] each X S Aearly Alate dfirst dsecond in metres',
        spans={n:[arms[n]['offset'],arms[n]['frames']] for n in names}),
        summary=dict(stats=stats,focus=focus,full=dict(frames=len(buf),arms=len(names),rays=4975*48),
          pose_error=pose_err,prior_error=match,d6_entry=two,single_peak=single,distinction=two and single,
          common=orig['S']==4 and tan['S']*2>148,actor_authorized=False,inherited=prev['summary']['inherited'],
          previous_tests=prev['summary']['tests'],previous_rays=prev['summary']['full'],candidate=False))

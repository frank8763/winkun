"""T1135. Fixed velocity sources evaluated at the same decision. No policy or simulator."""
import math,json,fcntl,gzip,statistics
from collections import Counter,defaultdict
import numpy as np
from t1135_io import x,O,G,H,T,R,BASE,REG,check,retired,verify,run
def pose(q):
    w,i,j,k=q[3:7]
    assert abs(w*w+i*i+j*j+k*k-1)<1e-8
    return np.array([q[0],q[1],math.atan2(2*(w*k+i*j),1-2*(k*k+j*j))])
def delta(a,b):
    z=a-b
    z[2]=math.atan2(math.sin(z[2]),math.cos(z[2]))
    return z
def rot(yaw):
    c=math.cos(yaw);s=math.sin(yaw)
    return np.array([[c,s,0.],[-s,c,0.],[0.,0.,1.]])
def instantaneous(q,v):
    w,i,j,k=q[3:7]
    roll=math.atan2(2*(w*i+j*k),1-2*(i*i+j*j))
    pitch=math.asin(2*(w*j-i*k))
    assert math.cos(pitch)>1e-6
    return np.array([*v[:2],(v[4]*math.sin(roll)+v[5]*math.cos(roll))/math.cos(pitch)])
def encode(a,v):
    raw=np.array([*(rot(a)@np.array([*v[:2],0]))[:2],v[5]/2,math.hypot(*v[:2])])
    val=np.clip(raw,[-2,-2,-2,0],2)
    return val.astype('f').astype(float),raw!=val
def synthetic():
    p=[0,0,0,1,0,0,0];v=[3,0,0,0,2,5]
    assert np.allclose(instantaneous(p,v),[3,0,5])
    p[3:5]=[math.cos(.2),math.sin(.2)]
    assert abs(instantaneous(p,v)[2]-2*math.sin(.4)-5*math.cos(.4))<1e-12
    assert abs(delta(np.array([0,0,-math.pi+.03]),np.array([0,0,math.pi-.02]))[2]-.05)<1e-12
    z,clip=encode(0,v);assert list(z)==[2,0,2,2] and clip.tolist()==[True,False,True,True]
    return 4
def load_inputs(reg,dev):
    cards=x.read(H/'REGISTRATION.json')['cards']
    meta=[];data={};clock=packet=0.
    counts=np.zeros((2,2,4),dtype=int)
    for key,path in sorted(reg['decisions'].items()):
        dev.check()
        with (x.ROOT/path).open('rb') as f:ds=[json.loads(next(f)) for _ in range(7)]
        history=[]
        for j,d in enumerate(ds):
            f=d['frame'];p=f['packet'];history.append(p)
            a=f['inner'][-1];q=f['qpos'];v=f['qvel'];now=pose(q)
            assert len(p)==120 and d['k']==j and f['step']==a['step']==j*100 and len(q)==20
            clock=max(clock,abs(f['time']-j*.2),abs(a['time']-j*.2))
            assert max(abs(now-a['pose']))<=1e-8 and v[:2]+[v[5]]==a['velocity']
            if j:
                assert d['observation_hash']==x.digest(history[-6:]) and f['previous_count']==100
                for h in (f['previous'],p[117:119],a['prev']):
                    assert max(abs(np.subtract(h,ds[j-1]['command']['a'])))<=1e-7
            if j>=5:
                raw,clipped=encode(now[2],v);y=np.asarray(p[53:57])
                assert ((y>=[-2,-2,-2,0])&(y<=2)).all()
                packet=max(packet,float(max(abs(raw-y))))
                counts[j-5,0]+=clipped
                counts[j-5,1]+=(np.abs(y)==2)|((y==0)&[False,False,False,True])
                if j==5:past=now
        rates=np.stack([5*delta(now,past),rot(now[2]).T@(y[:3]*[1,1,2]),instantaneous(q,v)])
        assert np.isfinite(rates).all()
        c=cards[key.split(':')[0]]
        meta.append([*c['origin'][1],*c['velocity'][1],c['radius'][1]])
        data[key]=dict(past=past.tolist(),pose=now.tolist(),rates=rates.tolist(),local_z=v[5],packet=y.tolist())
    assert clock<=1e-10 and packet<=3e-7
    return data,meta,counts.tolist(),clock,packet
def predict(data,meta,dev):
    t=dev.t;dev.check()
    b=dev.tensor([d['pose'] for d in data.values()])[:,None,None,:]
    vel=dev.tensor([d['rates'] for d in data.values()])[:,:,None,:]
    dt=dev.tensor(np.arange(1,301))[None,None,:,None]*.002
    h=dev.tensor(meta)[:,None,None,:]
    p=b+vel*dt
    x1,y1=(h[...,:2]+h[...,2:4]*(dt+1.2)-p[...,:2]).unbind(-1)
    a=p[...,2]
    u=x1*a.cos()+y1*a.sin();v=y1*a.cos()-x1*a.sin()
    def rect(cx,cy,s,r):
        dx=(u-cx).abs()-s;dy=(v-cy).abs()-r
        return t.hypot(dx.clamp_min(0),dy.clamp_min(0))+t.maximum(dx,dy).clamp_max(0)-h[...,4]
    arr=t.stack([rect(0,0,.43,.27),rect(-.30,.27,.12,.035),rect(-.30,-.27,.12,.035)]).amin(0)
    assert arr.is_cuda and arr.shape==(192,3,300) and arr.dtype==t.float64 and t.isfinite(arr).all()
    ans=arr.cpu().numpy();dev.check()
    return ans
def motion(d,points,target):
    start=np.array(d['pose']);basis=rot(start[2]);rates=np.array(d['rates'])
    elapsed=(target-600)*.002
    actual=delta(points[target],start)
    pre=(rates[0]-rates[2])*elapsed;post=rates[2]*elapsed-actual
    segments=[];prev=600;total=np.zeros(3)
    for j in [700,800,900]:
        stop=min(j,target)
        dt=.002*(stop-prev);change=delta(points[stop],points[prev])
        assert dt>0
        err=rates[2]*dt-change;total+=err
        segments.append(dict(end=stop,mean=(basis@change/dt).tolist(),post=(basis@err).tolist()))
        prev=stop
        if stop==target:break
    assert max(abs(total-post))<1e-10 and max(abs(pre+post-(elapsed*rates[0]-actual)))<1e-10
    return dict(segments=segments,world=[a.tolist() for a in (actual,pre,post)],body=[(basis@a).tolist() for a in (actual,pre,post)])
def classify(data,pred,reg,dev):
    geo=x.read(G/'CASES.json');prior=x.read(T/'WHEEL_CASES.json');raw=x.read(T/'CASES.json')
    scale=x.read(G/'SCALE.json')['rows'];mat=np.load(G/'STEPS.npy',allow_pickle=False)
    lines=poses=parts=0;clock=err=0.
    for i,(k,d) in enumerate(data.items()):
        dev.check();c=geo[k];w=prior[k];r=raw[k];end=c['end'];target=c['truth'] or end
        assert end==min(r['steps'],900) and c['truth']==w['rear']['actual'] and c['label']==w['rear']['after']
        points={};need={j for j in [500,600,700,800,900,target,end] if j<=end}
        with gzip.open(x.ROOT/reg['tracks'][k],'rb') as f:
            for j in range(1,end+1):
                line=next(f);lines+=1
                if j in need:
                    z=json.loads(line);assert z['step']==j
                    points[j]=pose(z['qpos']);clock=max(clock,abs(z['time']-j*.002))
                    if j==target:
                        row=mat[c['start']+j-601]
                        assert row[0]==j and abs(row[1]-z['gap'][1])<=1e-8
                        P=float(min(row[5:8]))
        assert set(points)==need and max(abs(points[600]-d['pose']))<1e-8 and max(abs(points[500]-d['past']))<1e-8
        poses+=len(need)
        d.update(end=end,target=target,P=P,truth=[w[j]['actual'] for j in ('rear','either')],front=r['prediction'][0]['alarm'])
        d['motion']=motion(d,points,target);parts+=len(d['motion']['segments'])
        for mode,values in zip('EVJ',pred[i]):
            idx=np.flatnonzero(values<.05);first=601+int(idx[0]) if len(idx) else None
            join=min((a for a in [first,d['front']] if a),default=None)
            m=d[mode]=dict(minimum=float(min(values)),at=float(values[target-601]),alarm=[first,join],labels=[])
            for a,(name,s) in enumerate(zip(('rear','either'),m['alarm'])):
                truth=d['truth'][a]
                m['labels'].append(('TP' if s else 'FN') if truth else ('censored' if end<900 else ('FP' if s else 'TN')))
                if mode=='E':assert m['labels'][a]==w[name]['after'] and s==w[name]['alarm']
        err=max(err,abs(w['minimum']-d['E']['minimum']))
        if c['target']:err=max(err,abs(c['P']['at']-P))
        ej=d['E']['at']-d['J']['at'];jp=d['J']['at']-P;vj=d['V']['at']-d['J']['at']
        if c['truth']:err=max(err,abs(w['at_event']-d['E']['at']),abs(scale[k]['terms'][0]-ej-jp))
        assert abs(ej+jp-d['E']['at']+P)<1e-10 and abs(vj+jp-d['V']['at']+P)<1e-10
        d['terms']=[ej,jp,vj]
        d['dominant']='post' if jp>abs(ej)+abs(vj)+1e-10 else 'pre' if ej>abs(jp)+abs(vj)+1e-10 else 'other'
    assert lines==167841 and poses<=1344 and parts<=576 and clock<=1e-10 and err<=1e-8
    return dict(lines=lines,poses=poses,segments=parts,tick_clock=clock,prior_error=err)
def stats(values):
    v=list(values)
    if not v:return None
    return [len(v),min(v),statistics.median(v),max(v),sum(a>1e-10 for a in v),sum(a< -1e-10 for a in v)]
def summarize(data):
    groups=defaultdict(list)
    for k,d in data.items():
        label,joint=d['E']['labels']
        group=['all',label,k[-3],k[-1],k[-3]+k[-1]]
        if label!='censored':group.append('comparable')
        if label=='FN':group.append('masked' if joint=='TP' else 'both_miss')
        for a in group:groups[a].append(d)
    profiles={}
    for tag,ds in groups.items():
        s=profiles[tag]=dict(n=len(ds),dominant=dict(Counter(d['dominant'] for d in ds)))
        for j,name in enumerate(('rear','either')):
            t=s[name]={}
            for m in 'EVJ':
                t[m]=dict(counts=dict(Counter(d[m]['labels'][j] for d in ds)),
                    lead100=sum(d[m]['labels'][j]=='TP' and d['truth'][j]>=700 for d in ds),
                    lost=sum(d['E']['labels'][j]=='TP' and d[m]['labels'][j]!='TP' for d in ds),
                    fixed=sum(d['E']['labels'][j]=='FN' and d[m]['labels'][j]=='TP' for d in ds),
                    added=sum(d['E']['labels'][j]!='FP' and d[m]['labels'][j]=='FP' for d in ds),
                    censor_alarm=sum(d[m]['labels'][j]=='censored' and d[m]['alarm'][j]!=None for d in ds))
        s['terms']=[stats(d['terms'][j] for d in ds) for j in range(3)]
        s['rate_diff']=[stats(d['rates'][a][i]-d['rates'][2][i] for d in ds) for a in (0,1) for i in range(3)]
        s['z_minus_yaw']=stats(d['local_z']-d['rates'][2][2] for d in ds)
        s['body_errors']=[stats(d['motion']['body'][j][i] for d in ds) for j in (1,2) for i in range(3)]
        seg=[d['motion']['segments'] for d in ds]
        s['first_200']=stats(v[0]['post'][0] for v in seg if v[0]['end']==700)
        s['later']=stats(sum(a['post'][0] for a in v[1:]) for v in seg if len(v)>1)
        s['mean_longitudinal']=[stats(v[i]['mean'][0] for v in seg if len(v)>i) for i in range(3)]
    assert [profiles[a]['n'] for a in ('TP','TN','FN','censored','comparable','masked','both_miss')]==[92,65,19,16,176,10,9]
    improve=all(profiles[a]['rear']['V']['counts'].get('FN',0)<profiles[a]['rear']['E']['counts']['FN']
        and all(not profiles[a][task]['V'][c] for task in ('rear','either') for c in ('added','lost')) for a in 'OM')
    strict=not any(profiles['all'][j]['V']['counts'].get(e,0) for j in ('rear','either') for e in ['FP','FN'])
    return profiles,dict(improve=improve,strict=strict,pre=profiles['FN']['dominant'].get('pre',0)==19,post=profiles['FN']['dominant'].get('post',0)==19)
def main(g,stack):
    reg=x.read(REG);retired(reg);verify(reg['pins'],g);assert set(O.iterdir())=={REG}
    for path in [R.parent/'.stage_gpu.lock',R/'.stage_gpu.lock']:
        lock=stack.enter_context(path.open('rb'));fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    from t1093_gpu import smi
    from t1098_fit import Device
    assert not smi('compute-apps=pid') and int(smi('gpu=memory.free'))>=3072 and int(smi('gpu=temperature.gpu'))<80
    x.write(O/'START.json',dict(reg=x.sha(REG),**BASE,**x.identity()))
    tests=synthetic();dev=Device(g);assert dev.gpu
    stack.enter_context(dev.t.inference_mode());dev.check()
    data,people,counts,clock,packet=load_inputs(reg,dev)
    arr=predict(data,people,dev)
    with (O/'PREDICTIONS.npy').open('xb') as f:np.save(f,arr,allow_pickle=False)
    x.write(O/'FORECAST.json',dict(order=list(data),methods=list('EVJ'),first=601,last=900,sha=x.sha(O/'PREDICTIONS.npy'),
        **x.identity(),**BASE))
    info=classify(data,arr,reg,dev);profiles,gates=summarize(data)
    x.write(O/'CASES.json',data);dev.check()
    x.write(O/'RESULT.json',dict(reg=x.sha(REG),start=x.sha(O/'START.json'),cases=x.sha(O/'CASES.json'),forecast=x.sha(O/'FORECAST.json'),
        profiles=profiles,gates=gates,clipping_saturation=counts,packet_error=packet,decision_clock=clock,tests=tests,frames=len(data)*7,
        resources=dev.summary(),**info,**x.identity(),**BASE))
    print('main',gates,info,x.sha(O/'RESULT.json'))
if __name__=='__main__':run(main)

"""Scalar reconstruction. No import of the torch producer or its measurement routines."""
import json,gzip,itertools,struct,cmath,math,hashlib
from collections import Counter
from pathlib import Path
import numpy as np
from t1135_io import x,O,G,T,H,A,REG,BASE,run,check,verify,retired
def load(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def same(a,b,loc=''):
    if isinstance(a,dict):
        assert set(a)==set(b),loc
        return max((same(a[k],b[k],loc+'/'+k) for k in a),default=0.)
    if isinstance(a,list):
        assert len(a)==len(b),loc
        return max((same(u,v,loc+'/'+str(j)) for j,(u,v) in enumerate(zip(a,b))),default=0.)
    if isinstance(a,float):
        assert math.isfinite(a) and abs(a-b)<=1e-8,(loc,a,b)
        return abs(a-b)
    assert a==b,(loc,a,b)
    return 0.
def axes(q):
    a,b,c,d=q[3:7]
    return (complex(1-2*(c*c+d*d),2*(a*d+b*c)),complex(2*(b*c-a*d),1-2*(b*b+d*d)),complex(2*(b*d+a*c),2*(c*d-a*b)))
def orient(q):
    return complex(*q[:2]),cmath.phase(axes(q)[0])
def rate(q,v):
    forward,left,up=axes(q)
    assert abs(forward)>1.e-6
    derivative=v[5]*left-v[4]*up
    return (derivative/forward).imag
def signed_angle(a,b):return math.remainder(a-b,math.tau)
def store32(a):return struct.unpack('<f',struct.pack('<f',min(2,max(-2,a))))[0]
def tests():
    assert rate([0,0,0,1,0,0,0],[0,0,0,2,3,4])==4
    assert abs(rate([0,0,0,math.cos(.25),0,math.sin(.25),0],[0,0,0,1,2,3])-3/math.cos(.5))<1e-12
    assert abs(signed_angle(math.pi-.01,-math.pi+.01)+.02)<1e-12
    assert [store32(z) for z in (2.4,-3.1,1.5)]==[2,-2,1.5]
    return 4
def gap(z,rad):
    def rectangle(a,b,w,h):
        u=abs(a)-w;v=abs(b)-h
        if u<=0 and v<=0:return max(u,v)
        return math.sqrt(max(u,0)**2+max(v,0)**2)
    return min(rectangle(z.real,z.imag,.43,.27),rectangle(z.real+.3,abs(z.imag)-.27,.12,.035))-rad
def independent_sources(reg):
    source={}
    for s in reg['pins']:
        if not s.endswith('/ticks.jsonl.gz'):continue
        p=Path(s);base=p.parents[3].name;name,b=p.parent.name.rsplit('-B',1)
        if base=='t1130_turn':k=name+':'+'NLR'[int(b)]
        else:
            assert b=='0'
            k=name+'_O:'+{'t1111_early':'N','t1109_fork':'L'}[base]
        assert k not in source and str(p.with_name('decisions.jsonl'))==reg['decisions'][k]
        source[k]=s
    assert len(source)==192 and source==reg['tracks']
    return source
def reconstruct(reg,cards,src,g):
    counts=[[[0]*4 for _ in range(2)] for _ in range(2)]
    forecasts={};info={};packet=clock=0.
    for k in sorted(src):
        check(g)
        with (x.ROOT/Path(src[k]).with_name('decisions.jsonl')).open() as f:
            frames=list(map(json.loads,itertools.islice(f,7)))
        assert len(frames)==7
        series=[]
        for i,d in enumerate(frames):
            h=d['frame'];inner=h['inner'][-1];p=h['packet'];series.append(p)
            assert d['k']==i and h['step']==inner['step']==100*i and len(p)==120
            clock=max(clock,abs(h['time']-i/5),abs(inner['time']-i/5))
            if i:
                digest=hashlib.sha256(json.dumps(series[max(0,i-5):],ensure_ascii=False,allow_nan=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
                assert digest==d['observation_hash'] and h['previous_count']==100
                assert all(math.dist(z,frames[i-1]['command']['a'])<=1.e-7 for z in [inner['prev'],p[117:119],h['previous']])
            if i<5:continue
            q=h['qpos'];v=h['qvel'];base,theta=orient(q)
            assert math.dist([base.real,base.imag,theta],inner['pose'])<=1.e-8
            assert math.dist([*v[:2],v[5]],inner['velocity'])<=1.e-8
            velocity=complex(*v[:2]);heading=cmath.exp(1j*theta)
            uv=velocity/heading
            for j,a in enumerate((uv.real,uv.imag,v[5]*.5,abs(velocity))):
                b=p[53+j];lo=0 if j==3 else -2
                assert lo<=b<=2
                packet=max(packet,abs(b-store32(a)))
                counts[i-5][0][j]+=int(a<lo or a>2)
                counts[i-5][1][j]+=int(b in (lo,2))
            if i==5:prev,prior=base,theta
        vels=[((base-prev)/.2,signed_angle(theta,prior)/.2),(complex(p[53],p[54])*heading,p[55]+p[55]),(velocity,rate(q,v))]
        info[k]=dict(past=[prev.real,prev.imag,prior],pose=[base.real,base.imag,theta],rates=[[a.real,a.imag,w] for a,w in vels],local_z=v[5],packet=p[53:57])
        c=cards[k[:-2]]
        assert c['split']=='TRAIN' and int(hashlib.sha256(('T1091-R1-layout-split-v1|'+c['layout']).encode()).hexdigest(),16)%100<60
        origin=complex(*c['origin'][1]);speed=complex(*c['velocity'][1])
        forecasts[k]=[]
        for v,w in vels:
            ys=[]
            for step in range(601,901):
                dt=(step-600)/500
                relative=(origin+speed*(step/500)-base-dt*v)*cmath.exp(-1j*(theta+w*dt))
                ys.append(gap(relative,c['radius'][1]))
            forecasts[k].append(ys)
    assert len(info)==len(forecasts)==192 and packet<=3e-7 and clock<=1.e-10
    return forecasts,info,counts,packet,clock
def dissect(row,track,at):
    u=complex(*row['pose'][:2]);yaw=row['pose'][2]
    h=cmath.rect(1,-yaw)
    def transform(vals):
        b=complex(*vals[:2])*h
        return [b.real,b.imag,vals[2]]
    past=track[600];t=600;segments=[]
    actual=[];inst=row['rates'][2]
    for stop in sorted(j for j in track if 600<j<=at):
        z=track[stop]
        distance=z[0]-past[0]
        f=[distance.real,distance.imag,signed_angle(z[1],past[1])]
        dt=(stop-t)/500
        avg=[a/dt for a in f]
        segments.append(dict(end=stop,mean=transform(avg),post=transform([(a-b)*dt for a,b in zip(inst,avg)])))
        actual.append(f);t=stop;past=z
    assert t==at
    move=[math.fsum(col) for col in zip(*actual)]
    displacement=track[at][0]-u
    assert math.dist(move,[displacement.real,displacement.imag,signed_angle(track[at][1],yaw)])<1.e-10
    duration=(at-600)/500
    post=[w*duration-a for w,a in zip(inst,move)]
    e=[w*duration-a for w,a in zip(row['rates'][0],move)]
    pre=[u-v for u,v in zip(e,post)]
    world=[move,pre,post];body=list(map(transform,world))
    assert math.dist(body[2],[sum(c) for c in zip(*(m['post'] for m in segments))])<=1.e-10
    return dict(segments=segments,world=world,body=body)
def outcomes(pred,info,source,cards,g):
    prior=load(T/'CASES.json');baseline=load(T/'WHEEL_CASES.json');geo=load(G/'CASES.json')
    matrix=np.load(G/'STEPS.npy',allow_pickle=False);scale=load(G/'SCALE.json')['rows']
    lines=poses=segments=offset=0;clock=err=0.
    for k,d in info.items():
        check(g);s=prior[k];w=baseline[k];c=cards[k[:-2]];end=min(900,s['steps'])
        steps=matrix[offset:offset+end-600];offset+=len(steps)
        assert list(steps[:,0])==list(range(601,end+1))
        rear=next((int(a) for a,b in steps[:,:2] if b<.05),None)
        both=min((j for j in s['first'] if j and j<=900),default=None)
        assert rear==geo[k]['truth']==w['rear']['actual'] and both==w['either']['actual']
        assert end==geo[k]['end'] and (rear or (900 if end==900 else None))==geo[k]['target']
        at=rear or end;front=s['prediction'][0]['alarm'];track={}
        with gzip.open(x.ROOT/source[k],'rt') as f:
            for j,line in enumerate(itertools.islice(f,end),1):
                lines+=1
                if j not in (at,end) and (j<500 or j%100):continue
                a=json.loads(line);assert j==a['step']
                clock=max(clock,abs(a['time']-j/500));track[j]=orient(a['qpos'])
                if j==at:assert abs(a['gap'][1]-steps[j-601,1])<=1e-8
        poses+=len(track)
        for j,n in [(500,'past'),(600,'pose')]:
            b,t=track[j];assert math.dist([b.real,b.imag,t],d[n])<1e-8
        h,t=track[at]
        pos=complex(*c['origin'][1])+complex(*c['velocity'][1])*(at/500)
        P=gap((pos-h)/cmath.rect(1,t),c['radius'][1])
        err=max(err,abs(P-min(steps[at-601,5:8])))
        if geo[k]['target']:err=max(err,abs(P-geo[k]['P']['at']))
        d.update(end=end,target=at,P=P,truth=[rear,both],front=front,motion=dissect(d,track,at))
        segments+=len(d['motion']['segments'])
        for m,distances in zip('EVJ',pred[k]):
            first=next((n for n,v in enumerate(distances,601) if v<.05),None)
            alarms=[first,min(first,front) if first and front else first or front]
            labels=[]
            for j,truth in enumerate((rear,both)):
                status=('TP' if truth else 'FP') if alarms[j] else ('FN' if truth else 'TN')
                if not truth and end<900:status='censored'
                labels.append(status)
                if m=='E':
                    z=w[('rear','either')[j]]
                    assert (z['after'],z['alarm'])==(status,alarms[j])
            d[m]=dict(minimum=min(distances),at=distances[at-601],alarm=alarms,labels=labels)
        err=max(err,abs(w['minimum']-d['E']['minimum']))
        r=d['E']['at']-P;post=d['J']['at']-P;obs=d['V']['at']-P
        if rear:err=max(err,abs(r-scale[k]['terms'][0]),abs(d['E']['at']-w['at_event']))
        pre=r-post;packet=obs-post;d['terms']=[pre,post,packet]
        d['dominant']='other'
        if pre-abs(post)-abs(packet)>1.e-10:d['dominant']='pre'
        if post-abs(pre)-abs(packet)>1.e-10:d['dominant']='post'
    assert lines==167841 and offset==52641 and clock<=1.e-10 and err<=1e-8 and segments<=576 and poses<=1344
    return dict(lines=lines,poses=poses,segments=segments,tick_clock=clock,prior_error=err)
def describe(a):
    v=np.array(list(a))
    if not len(v):return None
    return [len(v),float(v.min()),float(np.median(v)),float(v.max()),int((v>1e-10).sum()),int((v< -1e-10).sum())]
def groups(info):
    filters={'all':lambda k,d:True,'comparable':lambda k,d:d['E']['labels'][0]!='censored',
      'masked':lambda k,d:d['E']['labels']==['FN','TP'],'both_miss':lambda k,d:d['E']['labels']==['FN','FN']}
    for name in ['TP','FN','TN','censored']:filters[name]=lambda k,d,n=name:d['E']['labels'][0]==n
    for side,arm in itertools.product(['O','M',''],['N','L','R','']):
        if side or arm:filters[side+arm]=lambda k,d,s=side,a=arm:k.split(':')[0].endswith(s) and k.endswith(a)
    out={}
    for key,select in filters.items():
        ds=[v for k,v in info.items() if select(k,v)]
        z=out[key]=dict(n=len(ds),dominant=dict(Counter(r['dominant'] for r in ds)))
        for j,task in enumerate(['rear','either']):
            z[task]={}
            for m in 'EVJ':
                total=Counter();lead=fix=lose=add=unk=0
                for r in ds:
                    a=r['E']['labels'][j];b=r[m]['labels'][j];total[b]+=1
                    if b=='TP':
                        lead+=int(r['truth'][j]-600>=100)
                        fix+=int(a=='FN')
                    elif a=='TP':lose+=1
                    if b=='FP' and a=='TN':add+=1
                    if b=='censored' and r[m]['alarm'][j]:unk+=1
                z[task][m]=dict(counts=dict(total),lead100=lead,lost=lose,fixed=fix,added=add,censor_alarm=unk)
        z['terms']=list(map(describe,zip(*(d['terms'] for d in ds))))
        z['rate_diff']=list(map(describe,(np.array([d['rates'] for d in ds])[:,:2]-np.array([d['rates'][2] for d in ds])[:,None]).reshape(len(ds),6).T))
        z['z_minus_yaw']=describe(d['local_z']-d['rates'][2][-1] for d in ds)
        z['body_errors']=list(map(describe,np.array([d['motion']['body'][1:] for d in ds]).reshape(len(ds),6).T))
        parts=[d['motion']['segments'] for d in ds]
        z['first_200']=describe(p[0]['post'][0] for p in parts if p[0]['end']-600==100)
        z['later']=describe(math.fsum(w['post'][0] for w in p if w['end']>700) for p in parts if p[-1]['end']>700)
        z['mean_longitudinal']=[describe(p[j]['mean'][0] for p in parts if j<len(p)) for j in (0,1,2)]
    assert [out[a]['n'] for a in ('FN','TP','TN','censored','comparable','masked','both_miss')]==[19,92,65,16,176,10,9]
    improve=strict=True
    for s in ['O','M']:
        if out[s]['rear']['V']['fixed']<=out[s]['rear']['V']['lost']:improve=False
        for field in ['rear','either']:
            z=out[s][field]['V']
            if z['added'] or z['lost']:improve=False
            if 'FN' in z['counts'] or 'FP' in z['counts']:strict=False
    gates=dict(improve=improve,strict=strict,pre=out['FN']['dominant']=={'pre':19},post=out['FN']['dominant']=={'post':19})
    return out,gates
def audit(g,stack):
    reg=load(REG);retired(reg);start=load(O/'START.json');retired(start)
    assert not (O/'AUDIT_START.json').exists() and (O/'RESULT.json').exists()
    verify(reg['pins'],g)
    x.write(O/'AUDIT_START.json',dict(reg=sha(REG),result=sha(O/'RESULT.json'),**x.identity(),**BASE))
    ntests=tests();source=independent_sources(reg);cards=load(H/'REGISTRATION.json')['cards']
    assembly=load(A);idx=[j for j,b in enumerate(assembly['geom_bodyid']) if b]
    for j,sign in [(29,1),(31,-1)]:
        b=assembly['geom_bodyid'][j]
        assert assembly['body_pos'][b][:2]==[-.30,.27*sign] and assembly['vehicle_geom_size'][idx.index(j)][:2]==[.12,.035]
    assert assembly['vehicle_geom_size'][idx.index(23)][:2]==[.43,.27]
    pred,info,counts,packet,clock=reconstruct(reg,cards,source,g)
    meta=load(O/'FORECAST.json')
    assert meta['order']==sorted(source) and meta['methods']==list('EVJ') and (meta['first'],meta['last'])==(601,900)
    assert meta['sha']==sha(O/'PREDICTIONS.npy')
    saved=np.load(O/'PREDICTIONS.npy',allow_pickle=False);arr=np.array(list(pred.values()))
    assert saved.shape==arr.shape==(192,3,300)
    diff=float(np.max(abs(saved-arr)))
    assert diff<=1e-8 and np.array_equal(saved<.05,arr<.05)
    summary=outcomes(pred,info,source,cards,g);profiles,gates=groups(info)
    res=load(O/'RESULT.json')
    assert res['reg']==sha(REG) and res['forecast']==sha(O/'FORECAST.json') and res['cases']==sha(O/'CASES.json')
    assert res['resources']['device']=='cuda' and res['resources']['peak_bytes']>0 and res['tests']==ntests==4
    assert counts==res['clipping_saturation'] and gates==res['gates'] and res['frames']==7*len(info)==1344
    assert res['packet_error']<=3.e-7 and max(res['decision_clock'],res['tick_clock'])<=1e-10
    rowerr=same(info,load(O/'CASES.json'));grperr=same(profiles,res['profiles'])
    same(summary,{k:res[k] for k in summary})
    assert sha(O/'RESULT.json')==load(O/'AUDIT_START.json')['result']
    check(g)
    x.write(O/'INDEPENDENT.json',dict(status='PASS_RECONSTRUCTION',reg=sha(REG),result=sha(O/'RESULT.json'),start=sha(O/'AUDIT_START.json'),
        cases=res['cases'],forecast=res['forecast'],forecast_error=diff,forecast_points=arr.size,class_disagreements=0,case_error=rowerr,
        group_error=grperr,profiles=profiles,gates=gates,clipping_saturation=counts,packet_error=packet,decision_clock=clock,tests=ntests,
        frames=1344,resources=g.stats(),**summary,**x.identity(),**BASE))
    print('audit',diff,rowerr,grperr,gates,sha(O/'INDEPENDENT.json'))
if __name__=='__main__':run(audit)

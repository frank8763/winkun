"""T1134. Measured pose projections on a previously sealed window. No simulator."""
import gzip,json,math,itertools,fcntl
from collections import Counter,defaultdict
import numpy as np
from t1134_io import x,O,H,T,L,A,R,REG,BASE,check,verify,retired,run

def geometry(dev,q0,points,radii,model):
    t=dev.t
    q=dev.tensor(q0)
    p=dev.tensor(points)-q[:,:2]
    r=dev.tensor(radii)
    w,i,j,k=q[:,3:7].unbind(1)
    assert (w*w+i*i+j*j+k*k-1).abs().max().item()<1e-10
    rx=t.stack((1-2*(j*j+k*k),2*(i*j+w*k)),1)
    ry=t.stack((2*(i*j-w*k),1-2*(i*i+k*k)),1)
    rz=t.stack((2*(i*k+w*j),2*(j*k-w*i)),1)
    e=rx/t.linalg.vector_norm(rx,dim=1,keepdim=True)
    dot=lambda a,b:(a*b).sum(1)
    cross=lambda a,b:a[:,0]*b[:,1]-a[:,1]*b[:,0]
    norm=lambda v:t.linalg.vector_norm(v,dim=1)
    u,v=dot(p,e),cross(e,p)
    def rect(a,b,s,h):
        m=a.abs()-s;n=b.abs()-h
        return t.hypot(m.clamp_min(0),n.clamp_min(0))+t.maximum(m,n).clamp_max(0)-r
    planar=[rect(u,v,.43,.27)]+[rect(u+.30,v-z,.12,.035) for z in [.27,-.27]]
    generators=[.43*rx,.27*ry,.10*rz]
    inside=t.ones_like(u,dtype=t.bool)
    best=t.full_like(u,t.inf)
    for n,d in enumerate(generators):
        a,b=[w for h,w in enumerate(generators) if n!=h]
        inside&=cross(d,p).abs()<=cross(d,a).abs()+cross(d,b).abs()
        for m,h in itertools.product([-1,1],repeat=2):
            delta=p-m*a-h*b
            f=(dot(delta,d)/dot(d,d).clamp_min(1.e-32)).clamp(-1,1)
            best=t.minimum(best,norm(delta-f[:,None]*d))
    full=[t.where(inside,0.,best)-r]
    center=[]
    for idx,part in enumerate((29,31)):
        h,g,_,_=model['geom_quat'][part]
        # Tilted wheel axis in joint coordinates, including the measured wheel spin.
        s=q[:,11+idx];ny=-2*h*g;nz=1-2*g*g
        ax=(nz*s.sin())[:,None]*rx+ny*ry+(nz*s.cos())[:,None]*rz
        az=nz*s.sin()*2*(i*k-w*j)+ny*2*(j*k+w*i)+nz*s.cos()*(1-2*(i*i+j*j))
        hxy=norm(ax)
        assert (hxy>.5).all() and (hxy**2+az**2-1).abs().max().item()<1e-9
        delta=p+.30*rx-(.27 if idx==0 else -.27)*ry+.12*rz
        center.append(rect(dot(delta,e),cross(e,delta),.12,.035))
        unit=ax/hxy[:,None]
        a=(dot(unit,delta).abs()-.035*hxy).clamp_min(0)
        b=cross(unit,delta).abs()
        radius=.12*az.abs()
        # Projection onto a convex elliptical disk with the segment already removed.
        lo=t.zeros_like(a);hi=1+.12*(a+b)
        for _ in range(64):
            mid=(lo+hi)*.5
            above=(radius*a/(radius**2+mid))**2+(.12*b/(.0144+mid))**2>1
            lo=t.where(above,mid,lo);hi=t.where(above,hi,mid)
        d=t.hypot(a*hi/(radius**2+hi),b*hi/(.0144+hi))
        inside_disk=(a<=radius*t.sqrt((1-(b/.12)**2).clamp_min(0)))&(b<=.12)
        full.append(t.where(inside_disk,0.,d)-r)
    m=t.stack([u,v,*planar,*center,*full],1)
    assert m.is_cuda and m.dtype==t.float64 and t.isfinite(m).all()
    return m.cpu().numpy()

def synthetic(dev,model):
    q=np.zeros((4,20));q[:,3]=1
    q[1,3]=q[1,6]=math.sqrt(.5)
    m=geometry(dev,q,[[1,0],[0,1],[-.3,.8],[-.3,-.8]],[.22]*4,model)
    assert np.allclose(m[:,:2],[[1,0],[1,0],[-.3,.8],[-.3,-.8]],atol=1e-12,rtol=0)
    vals=m[:,2:5].min(1)
    assert max(abs(vals-[.35,.35,.275,.275]))<1e-12 and max(abs(m[:,5:7]-m[:,3:5]).ravel())<1e-12
    a,b,*_=model['geom_quat'][29]
    wheel=.8-.27-.035*abs(2*a*b)-.12*abs(1-2*b*b)-.22
    assert max(abs(m[:,-3:].min(1)-[.35,.35,wheel,wheel]))<1e-10
    return 4

def load_data(g,reg):
    paths=reg['tracks'];cards=x.read(H/'REGISTRATION.json')['cards'];cases=x.read(T/'CASES.json')
    raw=[];points=[];radii=[];poses=[];spans={};lines=0;clock=0.
    for key,path in sorted(paths.items()):
        check(g)
        name,arm=key.split(':');c=cards[name];z=cases[key]
        assert x.partition(c['layout'])==c['split']=='TRAIN' and arm==z['arm']
        start=len(raw);stop=min(900,z['steps'])
        with gzip.open(x.ROOT/path,'rb') as f:
            for j in range(1,stop+1):
                line=next(f);lines+=1
                if j<=600:continue
                d=json.loads(line)
                assert d['step']==j and len(d['qpos'])==20
                clock=max(clock,abs(d['time']-.002*j))
                raw.append((j,d['gap'][1],d['surface'][1]))
                poses.append(d['qpos'])
                points.append([a+(j*.002)*b for a,b in zip(c['origin'][1],c['velocity'][1])])
                radii.append(c['radius'][1])
        spans[key]=(start,len(raw))
        assert len(raw)-start==stop-600>0
    assert lines==167841 and len(raw)==52641 and clock<=1e-10
    return np.asarray(raw),np.asarray(poses),np.asarray(points),np.asarray(radii),spans,clock,lines

def first(mask):
    return int(np.argmax(mask))+601 if mask.any() else None

def reduce(rows):
    methods={}
    for method in 'PCF':
        subsets=defaultdict(list)
        for key,c in rows.items():
            for tag in ['all',key[-1],key[-3],c['label'],c['subset'],key[-3]+key[-1]]:
                subsets[tag].append(c)
        methods[method]={}
        for tag,v in subsets.items():
            records=[a[method] for a in v];dt=[w['delta'] for w in records if w['delta'] is not None]
            err=[abs(w['error']) for w in records if w['error'] is not None]
            methods[method][tag]=dict(n=len(v),counts=dict(Counter(w['outcome'] for w in records)),
                max_abs_dt=max(map(abs,dt),default=None),evaluated_steps=sum(c['length'] for c in v),
                tick_fn=sum(w['tick_fn'] for w in records),tick_fp=sum(w['tick_fp'] for w in records),
                at_target_wrong=sum(w['wrong'] is True for w in records),
                mae_m=sum(err)/len(err) if err else None,max_error_m=max(err,default=None))
    return methods

def classify(mat,spans):
    known=x.read(L/'IMPACT.json')['rows'];old=x.read(T/'CASES.json')
    data={};ref=0.
    for key,(a,b) in spans.items():
        v=mat[a:b];orig=old[key];y=v[:,1]<.05
        event=first(y);end=int(v[-1,0])
        assert event==orig['prediction'][1]['actual']
        assert event==(orig['first'][1] if (orig['first'][1] or 901)<=900 else None)
        target=event or (900 if end==900 else None)
        assert (target is not None)==(key in known)
        ix=target-601 if target else None
        if event:
            evidence=orig['snap'][str(event)][1]
            assert not evidence['contact'] and abs(evidence['distance']-v[ix,2])<=1e-8
        parts=orig['snap'][str(event)][1]['parts'] if event else []
        subset='censored_prefix' if not target else ('conflict17' if known[key]['below_pose']!=known[key]['below_surface'] else 'controls159')
        if target:
            ref=max(ref,abs(known[key]['surface']-v[ix,2]),abs(known[key]['pose']-v[ix,5:8].min()))
            assert target==known[key]['target']
        row=dict(start=a,length=b-a,end=end,truth=event,target=target,parts=parts,label=orig['prediction'][1]['label'],
            subset=subset,uv=v[ix,3:5].tolist() if target else None,surface=float(v[ix,2]) if target else None,
            gap_zero_override=int((v[:,1]!=v[:,2]).sum()),minimum=float(v[:,1].min()))
        for method,cols in [('P',[5,6,7]),('C',[5,8,9]),('F',[10,11,12])]:
            s=v[:,cols];value=s.min(1);hit=value<.05;e=first(hit)
            delta=e-event if event and e else None
            if not target:out='censored_hit' if e else 'censored_clear'
            elif not event:out='false' if e else 'negative'
            elif not e:out='unseen'
            else:out='late' if delta>0 else 'early' if delta<0 else 'exact'
            row[method]=dict(first=e,delta=delta,outcome=out,minimum=float(value.min()),
                tick_fn=int((y&~hit).sum()),tick_fp=int((~y&hit).sum()),
                at=float(value[ix]) if target else None,error=float(value[ix]-v[ix,2]) if target else None,
                wrong=bool(y[ix]!=hit[ix]) if target else None,
                parts=[g for g,f in zip([23,29,31],s[ix]) if f-value[ix]<=1e-10] if target else [])
        assert (row['P']['wrong'] is True)==(subset=='conflict17')
        data[key]=row
    assert sum(r['subset']=='conflict17' for r in data.values())==17 and ref<=1e-8
    return data,float(ref)

def main(g,stack):
    reg=x.read(REG);retired(reg);verify(reg['pins'],g)
    assert set(O.iterdir())=={REG}
    for f in [R.parent/'.stage_gpu.lock',R/'.stage_gpu.lock']:
        lock=stack.enter_context(f.open('rb'));fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    from t1093_gpu import smi
    from t1098_fit import Device
    assert not smi('compute-apps=pid') and int(smi('gpu=memory.free'))>=3072 and int(smi('gpu=temperature.gpu'))<80
    x.write(O/'START.json',dict(reg=x.sha(REG),**x.identity(),**BASE))
    model=x.read(A);dev=Device(g);assert dev.gpu
    stack.enter_context(dev.t.inference_mode());dev.check()
    tests=synthetic(dev,model);dev.check()
    raw,q,points,radii,spans,clock,lines=load_data(g,reg)
    dev.check()
    blocks=[]
    for p in range(0,len(raw),8192):
        dev.check();s=slice(p,p+8192)
        blocks.append(geometry(dev,q[s],points[s],radii[s],model))
    dev.check()
    mat=np.column_stack((raw,np.concatenate(blocks)))
    assert mat.shape==(52641,13) and np.isfinite(mat).all()
    data,ref=classify(mat,spans);groups=reduce(data)
    gates={}
    for m,b in groups.items():
        v=b['all'];cnt=v['counts']
        gates[m]=dict(first=cnt.get('exact',0)==111 and cnt.get('negative',0)==65,
                      ticks=v['tick_fn']==v['tick_fp']==0)
    check(g)
    with (O/'STEPS.npy').open('xb') as f:np.save(f,mat,allow_pickle=False)
    x.write(O/'CASES.json',data)
    x.write(O/'RESULT.json',dict(status='COMPLETE',reg=x.sha(REG),start=x.sha(O/'START.json'),
       columns='step gap surface u v P23 P29 P31 C29 C31 F23 F29 F31'.split(),units='step, then metres. C23=P23',
       steps=x.sha(O/'STEPS.npy'),cases=x.sha(O/'CASES.json'),clock_error=clock,target_error=ref,lines=lines,
       seen=len(mat),tracks=len(data),synthetic=tests,gates=gates,groups=groups,resources=dev.summary(),**x.identity(),**BASE))
    print(gates,{k:b['all'] for k,b in groups.items()})
if __name__=='__main__':run(main)

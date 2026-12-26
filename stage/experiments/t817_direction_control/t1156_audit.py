"""T1156 independent reference. CPU complex geometry, explicit interval interpolation and LU."""
import numpy as np
import math,cmath,struct,hashlib,json
from t1156_io import x,O,get,check,retired,write,run,BASE

def read(k):
    with np.load(O/(k+'.npz'),allow_pickle=False) as data:return {s:data[s] for s in data.files}
def ray_track(hist):
    beams=[cmath.exp(1j*struct.unpack('f',struct.pack('f',(i/47.-.5)*1.5*math.pi))[0]) for i in range(48)]
    result=[];reference=1+0j;origin=0j
    for i in range(5,-1,-1):
        r=hist[i]
        if i!=5:
            old=reference;reference*=cmath.exp(-.2j*(r[55]+hist[i+1][55]))
            origin-=(old*complex(*hist[i+1][53:55])+reference*complex(*r[53:55]))/10
        for half in (0,1):
            pts=[beams[j]*r[j]*6 for j in range(half*24,half*24+24) if 0<r[j]<.25]
            if len(pts)<2:continue
            a=pts[0];b=pts[-1];z=b-a
            if not .000001<abs(z)<=.44001:continue
            mid=(a+b)/2;disp=1j*z*math.sqrt(max(.0484-abs(z)**2/4,0))/abs(z)
            center=.48+max((mid+disp,mid-disp),key=abs)
            result.append((int(center.real<.15),i,half,origin+reference*center))
    res=[]
    for role in range(2):
        data=[(i,h,p) for a,i,h,p in result if a==role]
        if len(data)<2 or len({h for i,h,p in data})>1 or len({i for i,h,p in data})!=len(data):
            res.append([0]*5);continue
        pts=[((i-5)/5,p) for i,h,p in data]
        num=sum((t-u)*(p-q) for t,p in pts for u,q in pts)
        den=sum((t-u)**2 for t,p in pts for u,q in pts)
        vel=num/den;now=sum(p-t*vel for t,p in pts)/len(pts)
        res.append([1,now.real,now.imag,vel.real,vel.imag])
    return res
def packet(data):
    features=[];speeds=[];tracks=[];groups=[];hist=data['history']
    for idx in range(288):
        family,arm=divmod(idx,9)
        assert family==data['family'][idx] and arm==data['arm'][idx]
        h=hist[family];r=h[5];prev=r[118];u=r[53];v=r[54];w=r[55]*2
        a,b=data['actions'][idx];speed2=a*a
        f=[val for pkt in h for val in (pkt[54],pkt[55]+pkt[55])]
        f.extend([prev,u*prev,r[117]**2*prev,u*v,u*w,sum(row[118] for row in h)/6])
        assert len(f)==18
        f.extend([b,b*u,b*speed2,prev*speed2,v*speed2,w*speed2])
        assert len(f)==24
        groups.append(family);features.append(f);speeds.append([u,v,w])
        if not arm:tr=ray_track(h)
        tracks.append(tr)
    return dict(family=np.array(groups),track=np.array(tracks,dtype=float),X=np.array(features),ego=np.array(speeds))
def targets(data,obs):
    y=np.zeros((288,300,2));meta=[];valid=np.zeros((288,300),bool)
    for i,q in enumerate(data['pose']):
        end=int(data['raw_n'][i]);who=int(data['who'][i])
        if end>300:end=300;who=0
        kind=who or (3 if end<300 else 0);last=end-int(bool(who))
        valid[i,:last]=True
        at=complex(*q[0,:2]);axis=cmath.rect(1,q[0,2]);u,v,w=obs['ego'][i]
        for j in range(1,last+1):
            dz=(complex(*q[j,:2])-at)/axis
            delta=cmath.phase(cmath.rect(1,q[j,2])/axis)
            y[i,j-1]=[dz.imag*1000-2*v*j,delta*1000-2*w*j]
        row=[end,last,kind]
        for r in range(2):
            if data['prior'][i,r]:row.append(-1);continue
            first=next((j for j in range(1,end+1) if data['gap'][i,j-1,r]<.05),None)
            row.append(first or (0 if end==300 else -3 if who and who!=r+1 else -2))
        meta.append(row)
    difference=float(np.max(np.abs(y-data['oracle'])))
    assert difference<1e-8 and valid.sum()<=86400
    return dict(y=y,meta=np.asarray(meta),mask=valid),difference

def ref_fit(g,obs,lab):
    # Build explicit rows from nonzero interval endpoints in column-major (feature, knot) order.
    F=obs['X'];groups=obs['family']
    stats={};pred=np.zeros((288,3,301,2));visited={};hits=0
    def evaluate(key,mat=None,rhs=None):
        nonlocal hits
        if key in visited:
            hits+=1
            return visited[key]
        if len(visited)==64:raise OverflowError('independent solve limit')
        visited[key]=np.linalg.solve(mat,rhs)
        return visited[key]
    excluded=np.zeros((32,32),bool)
    for mid,tag,width in [(1,'H',18),(2,'A',24)]:
        grams=[];targets=[];models=[];scales=[]
        for k in range(32):
            check(g)
            ids=np.flatnonzero(groups==k)
            row,tick=np.nonzero(lab['mask'][ids])
            j=tick+1;interval=(j-1)//100;alpha=(j-interval*100)*.01
            weights=np.zeros((len(j),4));idx=np.arange(len(j))
            weights[idx,interval]=1-alpha;weights[idx,interval+1]=alpha
            x0=F[ids[row],:width]
            mat=(x0[:,:,None]*weights[:,None,1:]).reshape(-1,3*width)/10
            grams.append(mat.T@mat);targets.append(mat.T@(lab['y'][ids[row],tick]/10))
        for k in range(32):
            check(g)
            eligible=np.where(groups!=k)[0];chosen=sorted(set(groups[eligible].tolist()))
            assert k not in chosen and len(chosen)==31 and len(eligible)==279
            excluded[k,chosen]=True
            scale=np.maximum(np.linalg.norm(F[eligible,:width],axis=0)/math.sqrt(len(eligible)),1e-8)
            factors=np.repeat(scale,3)
            A=sum(grams[i] for i in chosen)/np.outer(factors,factors)+np.eye(3*width)
            B=sum(targets[i] for i in chosen)/factors[:,None]
            assert (k,tag) not in visited and len(visited)<64
            sol=evaluate((k,tag),A,B)
            assert evaluate((k,tag)) is sol
            assert np.max(abs(A@sol-B))<1.e-6
            models.append(sol.reshape(width,3,2).transpose(1,0,2).reshape(3*width,2));scales.append(scale)
            for i in np.where(groups==k)[0]:
                knots=np.zeros((4,2));knots[1:]=np.einsum('f,fko->ko',F[i,:width]/scale,sol.reshape(width,3,2))
                for a in (0,1):
                    pred[i,mid,:,a]=np.interp(np.arange(301),[0,100,200,300],knots[:,a])
        stats[tag+'_coeff']=np.stack(models);stats[tag+'_scale']=np.stack(scales)
    try:evaluate((32,'A'))
    except OverflowError:pass
    else:raise AssertionError('independent budget')
    assert len(visited)==hits==64 and not np.any(np.diag(excluded))
    return dict(**stats,train=excluded,motion=pred)

def project(obs,lab,curve):
    events=np.zeros((288,3,2,4));classes=np.full((288,3,2),-3,int)
    def gap(p):
        def box(center,radius,h):
            return abs((p.real-np.clip(p.real,center-radius,center+radius))+1j*(p.imag-np.clip(p.imag,-h,h)))
        return 1000*(np.minimum(box(0,.43,.27),np.minimum(box(.30,.12,.305),box(-.30,.12,.305)))-.22)
    def first(mask):
        inds=np.flatnonzero(mask)
        return int(inds[0])+1 if len(inds) else 0
    for i in range(len(obs['X'])):
        end,_,kind,*_=lab['meta'][i]
        u,v,w=obs['ego'][i];seconds=np.arange(301)/500
        for j in range(3):
            xy=seconds*complex(u,v)+1j*curve[i,j,:,0]*.001
            heading=np.exp(1j*(seconds*w+curve[i,j,:,1]*.001))
            for r in (0,1):
                ok,a,b,c,d=obs['track'][i,r]
                if not ok:
                    events[i,j,r]=[-1,-1,0,0];h=-1
                else:
                    person=complex(a,b)+seconds[1:]*complex(c,d)
                    pre=gap((person-xy[:-1])/heading[:-1]);post=gap((person-xy[1:])/heading[1:])
                    h=first(pre<=0)
                    events[i,j,r]=[h,first(post<50),pre[end-1],post[end-1]]
                if kind==1+r:
                    classes[i,j,r]=-2 if h<0 else -1 if h==0 else 0 if end<h else 2 if end-h<2 else 1
    return events,classes
def paired(lab,curves):
    out=[]
    for k in range(32):
        for i in range(k*9,k*9+9):
            for j in range(i+1,k*9+9):
                local=int(not {i%9,j%9}.intersection({1,2,3,4}))
                row=[k,i%9,j%9,local]
                for d in [0,1]:
                    y=lab['y'][j,99,d]-lab['y'][i,99,d]
                    h=curves[j,2,100,d]-curves[i,2,100,d]
                    if not (lab['mask'][j,99] and lab['mask'][i,99]):row.append(-2)
                    elif abs(y)<=1e-7:row.append(-1)
                    else:row.append(int((y>0 and h>1e-7) or (y<0 and h< -1e-7)))
                out.append(row)
    return np.array(out)
def audit(g,stack):
    assert not (O/'AUDIT_START.json').exists()
    start=get('START');pid=retired(start);inp=get('INPUTS');retired(inp)
    assert start['inputs']==x.sha(O/'INPUTS.json')
    assert x.sha(O/'PACKETS.npz')==inp['packets']
    marks={k:x.sha(O/p) for k,p in dict(reg='REGISTRATION.json',result='RESULT.json',features='FEATURES.npz',numeric='NUMERIC.npz').items()}
    write('AUDIT_START',dict(**marks,primary_retired=pid,**x.identity(),**BASE))
    obs=packet(read('PACKETS'));check(g)
    assert x.sha(O/'LABELS.npz')==inp['labels']
    lab,err=targets(read('LABELS'),obs)
    sol=ref_fit(g,obs,lab)
    check(g);events,classes=project(obs,lab,sol['motion'])
    pairs=paired(lab,sol['motion'])
    data=dict(**lab,**sol,events=events,timing=classes,pairs=pairs)
    arr=lab['meta']
    summary=dict(labels=[int(sum(arr[:,2]==i)) for i in range(4)],valid=int(sum(arr[:,1])),
        missing=[int(sum(obs['track'][:,k,0]==0)) for k in (0,1)],nodes=[int(sum(arr[:,1]>=n)) for n in (100,200,300)],
        end_without_motion=int(sum(arr[:,1]==0)),pairs=1152,local=320,empty=dict(n=0,status='NOT_ESTIMABLE',value=None))
    result=get('RESULT');assert retired(result)==pid and result['start']==x.sha(O/'START.json')
    assert all(result[k]==marks[k] for k in ['reg','numeric','features'])
    assert result['summary']==summary and result['solves']==result['cache_hits']==64 and result['overflow_rejected']
    assert result['gpu_checks']>=10 and result['peak_bytes']>0 and result['resources']['gpu']
    errors={};counts={}
    for name,mapping in [('FEATURES',obs),('NUMERIC',data)]:
        saved=read(name);assert set(saved)==set(mapping)
        for k,v in mapping.items():
            check(g);u=saved[k];assert u.shape==v.shape and np.isfinite(u).all() and np.isfinite(v).all(),k
            counts[k]=int(u.size)
            if k=='events':assert np.array_equal(u[:,:,:,:2],v[:,:,:,:2])
            if v.dtype.kind in 'iub':assert np.array_equal(u,v),k
            else:
                errors[k]=float(np.max(abs(u-v)))
                assert errors[k]<=(1e-7 if name=='FEATURES' or k.endswith('_scale') else 1e-4),(k,errors[k])
    assert pairs.shape==(1152,6) and sum(pairs[:,3])==320
    check(g)
    write('INDEPENDENT',dict(status='PASS_SYNTHETIC_ONLY',start=x.sha(O/'AUDIT_START.json'),**marks,summary=summary,
        solves=64,cache_hits=64,overflow_rejected=True,oracle_error=err,max_abs=errors,values_compared=counts,resources=g.stats(),**x.identity(),**BASE))
    print('INDEPENDENT',summary,errors,err)
if __name__=='__main__':run(audit)

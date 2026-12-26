"""T1125 independent scalar/NumPy audit. No import of production interval code."""
import gzip,json,math,time,traceback
from contextlib import ExitStack
from unittest.mock import patch
from pathlib import Path
import numpy as np
import t1091_r1_exporter as x

O=x.RUNS/'t1125_shift'
S=x.RUNS/'t1124_two'
M=x.V1/'assets/phase10_original_scene.mjb'
def commit(p,obj):
    s=json.dumps(obj,indent=2,sort_keys=True,allow_nan=False,default=lambda z:z.item())+'\n'
    with p.open('x') as f:f.write(s)

def span(m,i,v,length):
    k=int(m.geom_type[i]);a,b,c=m.geom_size[i]
    if k==6:return abs(v[...,0])*a+abs(v[...,1])*b+abs(v[...,2])*c
    if k==2:return length*a
    if k==3:return length*a+b*abs(v[...,2])
    assert k==5
    return a*np.hypot(v[...,0],v[...,1])+b*abs(v[...,2])

def independently(m,parts,X,R,Y,radii,g):
    # X and R are positions and orientations in a car-yaw frame, Y is pedestrian position.
    mat=R[:,0]
    a,b,c,d=mat[:,0,0],mat[:,0,1],mat[:,1,0],mat[:,1,1]
    u,v=X[:,0,0],X[:,0,1]
    det=a*d-b*c
    L,W=m.geom_size[parts[0],:2]
    # Test the four local half-plane inequalities on a scaled rectangle via Cramer's rule.
    p=(L*abs(det)-abs(d*u-b*v))/(L*abs(d)+W*abs(b))
    q=(W*abs(det)-abs(c*u-a*v))/(L*abs(c)+W*abs(a))
    scale=np.minimum(np.minimum(p,q),1.)
    z=X[:,0,2]
    h=np.max([s*L*mat[:,2,0]+r*W*mat[:,2,1] for s in [-1,1] for r in [-1,1]],axis=0)
    ok=(abs(det)>1e-7)&(z>=h)&(z+h<=.5)&(scale>0)&(Y[:,0,0]>0)&(Y[:,1,0]<0)
    boundary=np.empty((len(Y),4))
    slope=np.array([math.tan(k*math.pi/128.) for k in range(-63,64)])
    length=np.hypot(slope,1)
    for j in [1,0]:
        rhs=np.abs(Y[:,j,1])
        radius=radii[j]+.05-1e-8
        dy=np.maximum(rhs-W*scale,0)
        reach=np.where(dy<radius,L*scale+np.sqrt(np.maximum((radius+dy)*(radius-dy),0)),0.)
        side=1-2*j
        boundary[:,1-j]=Y[:,j,0]-side*reach
        extra=radii[j]+.05+1.e-8
        envelope=np.full(len(Y),1e-8)
        for k,i in enumerate(parts):
            g.check()
            C=X[:,k];B=R[:,k]
            hz=span(m,i,B[:,2],1.)
            hy=span(m,i,B[:,1],1.)
            lateral=Y[:,j,1]-C[:,1]
            active=np.flatnonzero((np.abs(lateral)<=hy+extra)&(C[:,2]+hz>=-.05-1e-8)&(C[:,2]-hz<=.55+1e-8))
            if not len(active):continue
            # Unnormalized half-plane normals (side, slope, 0) do not require cosine division.
            directions=side*B[active,None,0,:]+slope[None,:,None]*B[active,None,1,:]
            extent=span(m,i,directions,length)
            upper=extent+extra*length-lateral[active,None]*slope
            limit=np.min(upper,axis=1)+side*C[active,0]
            envelope[active]=np.maximum(envelope[active],limit)
        boundary[:,3-j]=Y[:,j,0]-side*envelope
    return boundary,ok

def classify(rows,ok,forward,first,ref):
    counts=dict(impossible=0,feasible=0,undecided=0,invalid=0)
    earliest=None;windows=[]
    for step,(values,usable) in enumerate(zip(rows,ok),first):
        if not usable:counts['invalid']+=1;continue
        a,b,c,d=values
        if forward:a,c=max(0.,a),max(0.,c)
        windows.append((a,b,c,d))
        if a>b:
            counts['impossible']+=1
            if earliest==None:earliest=step
        elif c<=d:counts['feasible']+=1
        else:counts['undecided']+=1
    point=next(k for k in ('impossible','invalid','undecided','feasible') if counts[k])
    assert ref['counts']==list(counts.values()) and ref['first_impossible']==earliest and ref['pointwise']==point
    if not windows:
        assert ref['constant']=='invalid'
        return
    lo,hi,innerlo,innerhi=zip(*windows)
    ext=[max(lo),min(hi),max(innerlo),min(innerhi)]
    actual='impossible' if ext[0]>ext[1] else 'invalid' if counts['invalid'] else 'feasible' if ext[2]<=ext[3] else 'undecided'
    assert actual==ref['constant'] and np.allclose(ext,ref['window_bounds_m'],rtol=0,atol=1e-8)
    for j,st in enumerate(ref['extrema_steps']):
        ix=st-first
        assert ok[ix] and 0<=ix<len(rows)
        val=rows[ix,j]
        if forward and j in [0,2]:val=max(0.,val)
        assert abs(val-ext[j])<=1e-8
    worst=[min(r[j+1]-r[j] for r in windows) for j in (0,2)]
    assert np.allclose(worst,ref['worst_width_m'],rtol=0,atol=1e-8)

def audit(g,stack):
    import mujoco as mj
    def forbid(*a,**k):raise AssertionError('no integration')
    for f in ['mj_step','mj_step1','mj_step2']:stack.enter_context(patch.object(mj,f,forbid))
    src=x.read(O/'REGISTRATION.json');main=x.read(O/'RESULT.json')
    assert main['prereg_sha']==x.sha(O/'REGISTRATION.json')
    for k,h in src['pins'].items():
        g.check();assert x.sha(x.ROOT/k)==h,k
    m=mj.MjModel.from_binary_path(str(M));d=mj.MjData(m)
    people=[m.geom('real_circle_obs_'+str(j)).id for j in range(2)]
    def interacts(i,j):
        return m.geom_bodyid[i]!=0 and bool(m.geom_contype[j]&m.geom_conaffinity[i] or m.geom_conaffinity[j]&m.geom_contype[i])
    parts=[i for i in range(m.ngeom) if all(interacts(i,j) for j in people)]
    assert parts==main['parts'] and len(parts)==26 and parts[0]==m.geom('chassis_collision').id
    cards=x.read(S/'REGISTRATION.json')['cards']
    old=x.read(S/'analysis/CASES.json')
    expected={name for name,z in old.items() if z['B0']['hit'] in (0,1)}
    assert len(expected)==18 and expected==set(main['cases'])==set(src['selected'])
    # Analytic axis-aligned examples use the exact central slice of a 430 x 270 mm half-box.
    tests=np.asarray(main['controls'])
    nominal=np.array([[-.03,.05], [.01,-.01],[-.10,-.02],[-.12,.10]])
    assert tests.shape==(4,4) and np.max(abs(tests-np.tile(nominal,(1,2))))<=1.1e-8
    total=static=0;maxerr=0.;zero_bad=[];sets={};sources={};verified=0
    for i,name in enumerate(sorted(cards)):
        if name not in expected:continue
        g.check()
        card=cards[name]
        assert x.partition(card['layout'])=='TRAIN' and card['split']=='TRAIN'
        v=main['cases'][name];orig=old[name]
        assert v['group']==('rear' if orig['B0']['hit']==1 else 'front') and v['width']==card['group'] and v['speed']==card['speed']
        ep=S/'physical'/('slot%d'%(i%16))/(name+'-B0')
        assert ep==x.ROOT/v['source']
        with gzip.open(ep/'ticks.jsonl.gz','rt') as f:log=[json.loads(s) for s in f]
        total+=len(log)
        assert total<=32400
        assert len(log)==v['steps']==orig['H']['steps'] and log[-1]['status']==orig['H']['status']
        assert log[-1]['contact']==([] if v['hit']==None else ['real_circle_obs_'+str(v['hit'])])
        first=next(j for j,z in enumerate(log,1) if min(z['gap'])*1000<50)
        p0,p1=card['origin'][:2];v0,v1=card['velocity'][:2]
        meeting=int(math.floor(500*(p0[1]-p1[1])/(v1[1]-v0[1])+.5))
        last=min(meeting+300,len(log)-(log[-1]['status']=='collision'))
        assert (first,meeting,last,last>=meeting+300,last-first+1)==(v['first'],v['meeting'],v['end'],v['complete'],v['count'])
        fn=O/(name+'.npz')
        sources[name]=x.sha(fn)
        with np.load(fn,allow_pickle=False) as ar:
            assert np.array_equal(ar['step'],np.arange(first,last+1))
            ans=ar['bounds_m'];usable=ar['valid']
        X=[];B=[];Y=[]
        for j in range(first,last+1):
            g.check()
            z=log[j-1]
            assert z['step']==j and abs(z['time']-j/500)<1.e-10
            assert z['status']=='running' and not z['contact']
            d.qpos[:]=z['qpos']
            mj.mj_fwdPosition(m,d);static+=1
            assert static<=32400 and d.time==0
            w,a,b,c=d.qpos[3:7]
            yaw=math.atan2(2*(a*b+c*w),w*w+a*a-b*b-c*c)
            C,T=math.cos(yaw),math.sin(yaw)
            world=np.array([[C,T,0],[-T,C,0],[0,0,1.]])
            delta=d.geom_xpos[parts].copy()
            delta[:,:2]-=d.qpos[:2]
            X.append(np.einsum('ij,kj->ki',world,delta))
            B.append(np.einsum('ij,kjl->kil',world,d.geom_xmat[parts].reshape((-1,3,3))))
            Y.append([world[:2,:2]@(np.array(p)+(j/500)*np.array(vel)-d.qpos[:2]) for p,vel in [(p0,v0),(p1,v1)]])
        got,valid=independently(m,parts,np.array(X),np.array(B),np.array(Y),card['radius'],g)
        assert np.array_equal(valid,usable)
        err=float(np.max(abs(got-ans)))
        assert err<=1e-8,(name,err)
        maxerr=max(maxerr,err)
        for j,(r,t) in enumerate(zip(got,ans),first):
            if not valid[j-first]:continue
            for forward in (True,False):
                def state(u):
                    low=0 if forward else -math.inf
                    return (max(low,u[0])>u[1],max(low,u[2])<=u[3])
                assert state(r)==state(t)
            # 0 must not be certified feasible on an unsafe log row, or disallowed on a safe one.
            confirmed=r[2]<=0<=r[3]
            excluded=not (r[0]<=0<=r[1])
            safe=min(log[j-1]['gap'])>=.05
            if confirmed and not safe or excluded and safe:zero_bad.append([name,j,r.tolist(),log[j-1]['gap']])
            verified+=1
        for label in ('forward','signed'):classify(got,valid,label=='forward',first,v[label])
        cohort=v['group']+'_'+v['width']
        sets.setdefault(cohort,[]).append(name)
    assert not zero_bad,zero_bad[:3]
    assert total==main['raw_ticks'] and static==main['static_calls']
    groups={}
    for label,ns in sets.items():
        vals=[main['cases'][n] for n in ns]
        groups[label]=dict(n=len(ns),complete=sum(v['complete'] for v in vals),steps=sum(v['count'] for v in vals),
            **{k:{test:{q:sum(v[k][test]==q for v in vals) for q in ('feasible','impossible','undecided','invalid')}
              for test in ('pointwise','constant')} for k in ('forward','signed')})
    commit(O/'INDEPENDENT.json',dict(status='PASS_INDEPENDENT_RECOMPUTATION',groups=groups,step_files=sources,read_ticks=total,
        static_calls=static,valid_zero_checks=verified,zero_contradictions=len(zero_bad),max_error_m=maxerr,
        comparisons=static*4,main_sha=x.sha(O/'RESULT.json'),resources=g.stats(),physics=0,actor_gate='NO-GO',**x.identity(),**x.BASE))
    print(static,verified,maxerr)
if __name__=='__main__':
    with x.locked(),ExitStack() as stack:
        try:
            assert not (O/'AUDIT_START.json').exists()
            commit(O/'AUDIT_START.json',dict(**x.identity(),inputs=x.sha(O/'RESULT.json')))
            audit(x.Guard(),stack)
        except BaseException:
            commit(O/f'AUDIT_FAIL_{time.time_ns()}.json',dict(error=traceback.format_exc(),**x.identity(),**x.BASE))
            raise

"""Independent reconstruction for T1131. Uses saved ticks, scalar pose propagation and CPU quadratic ray equations."""
import fcntl,gzip,hashlib,json,math,time,traceback
from collections import Counter,defaultdict
from contextlib import ExitStack
from unittest.mock import patch
from pathlib import Path
import numpy as np
import t1091_r1_exporter as x
R=x.RUNS;O=R/'t1131_clearance';T=R/'t1130_turn'
errors=Counter();checks=Counter()
def same(a,b,tol=1.e-8):
    if type(a)==dict:
        assert set(a)==set(b),(set(a)-set(b),set(b)-set(a))
        for k in a:same(a[k],b[k],tol)
    elif type(a) in (list,tuple):
        for r,s in zip(a,b,strict=True):same(r,s,tol)
    elif type(a)==float:
        e=abs(a-b);assert e<=tol,(a,b,e)
        errors['numeric']=max(errors['numeric'],e);checks['numeric']+=1
    else:
        assert type(a)==type(b) and a==b,(a,b)
        checks['discrete']+=1
def angle(q):
    w,u,v,z=q[3:7]
    return math.atan2(2*(w*z+u*v),1-2*(v*v+z*z))
def source(c,rows):
    points=np.array([[v['qpos'][0],v['qpos'][1],angle(v['qpos'])] for v in rows])
    phi=points[:,2:3]
    theta=phi+np.array([float(np.float32((j/47-.5)*1.5*math.pi)) for j in range(48)])
    co=np.cos(theta);si=np.sin(theta)
    x0=points[:,0:1]+.48*np.cos(phi);y0=points[:,1:2]+.48*np.sin(phi)
    t=.002*np.arange(1,len(rows)+1).reshape(-1,1)
    mins=[]
    for (px,py),(vx,vy),r in zip(c['origin'],c['velocity'],c['radius'],strict=True):
        dx=px+t*vx-x0;dy=py+t*vy-y0
        proj=dx*co+dy*si
        k=dx*dx+dy*dy-r*r
        delta=proj*proj-k
        exit=proj+np.sqrt(np.maximum(delta,0))
        with np.errstate(divide='ignore',invalid='ignore'):root=np.where(k<0,exit,k/exit)
        mins.append(np.where((delta>=0)&(exit>0)&(root>=0)&(root<6.),root,6.).min(axis=1))
    vals=np.stack(mins)
    near=np.sort(vals,axis=0)
    measured=np.float32(near[0]/6)*np.float32(6)
    calc=-.25*(np.maximum(.28-measured.astype(float),0)/.28)**2
    actual=np.array([v['terms'][6] for v in rows])
    assert np.all(actual<=0)
    gap=np.abs(calc-actual)
    origin=np.argmin(vals,axis=0)
    origin[origin>=2]=2
    origin[(gap>1e-8)|(near[1]-near[0]<=1e-10)]=3
    origin[actual==0]=-1
    return origin.tolist(),gap,near[0]
def setup(mj):
    import t1128_guard as provenance
    model=provenance.load_baseline()
    contract=x.read(R/'t1128_factory/ASSEMBLY_CONTRACT.json')
    assert len(contract)==54
    provenance.require_assembly(model,contract)
    assert list(model.geom_size[23])[:2]==[.43,.27]
    assert int(model.geom_bodyid[23])==model.body('mkmini_base').id
    return model
def locate(mj,m,c,rows,source_id,nearest,starts):
    from t1096_geometry_audit import refit_world
    from t947_range import repair
    post=[m.geom(f'real_circle_obs_{j}').id for j in range(5)]
    issues=[]
    for j in range(1,22):
        if j in post:continue
        m.geom_pos[j]=[50.+12*j,40.,.25]
        for node in range(m.body_bvhadr[0],m.body_bvhadr[0]+m.body_bvhnum[0]):
            if m.bvh_nodeid[node]==j and max(m.bvh_child[node])==-1:m.bvh_aabb[node,:3]=m.geom_pos[j]
    parts=[j for j in range(m.ngeom) if m.geom_bodyid[j] and (m.geom_conaffinity[j]&m.geom_contype[post[0]] or m.geom_contype[j]&m.geom_conaffinity[post[0]])]
    assert len(parts)==26
    d=mj.MjData(m)
    selected={i for i in range(1,len(rows)+1) if i==600 or i in starts or i+1 in starts}
    assert len(selected)<=5
    snapshots={}
    for i in sorted(selected):
        v=rows[i-1];q=v['qpos']
        for g,p,u,r in zip(post,c['origin'],c['velocity'],c['radius'],strict=True):
            m.geom_pos[g]=[p[0]+(i*.002)*u[0],p[1]+(i*.002)*u[1],.25];m.geom_size[g,:2]=[r,.25]
        refit_world(m,post);d.qpos[:]=q;mj.mj_forward(m,d)
        assert d.time==0
        contact={frozenset([int(z.geom1),int(z.geom2)]) for z in d.contact}
        snapshots[str(i)]=[]
        for j,human in enumerate(post[:2]):
            distances=[]
            for part in reversed(parts):
                raw=mj.mj_geomDistance(m,d,part,human,1.,None)
                if raw<=0 or m.geom_type[part]==6:
                    raw=repair(m,d,part,human,raw,frozenset([part,human]) in contact,True)[0]
                distances.append((float(raw),part))
            lo=min(distances)[0]
            ids=sorted(k for val,k in distances if abs(val-lo)<=1e-10)
            touched=m.geom(human).name in v['contact']
            e=max(abs(v['surface'][j]-lo),abs(v['gap'][j]-(0 if touched else lo)))
            assert e<2e-8,(e,ids,i)
            errors['geometry']=max(errors['geometry'],e)
            body=m.body(int(m.geom_bodyid[ids[0]])).name
            kind='base' if body=='mkmini_base' else 'front_wheel' if 'front_wheel' in body else 'rear_wheel' if 'rear_wheel' in body else 'other'
            if len(ids)>1:kind='tie'
            if touched:kind='contact'
            snapshots[str(i)].append(dict(distance=lo,parts=ids,contact=touched,kind=kind,source=source_id[i-1],proximity=v['terms'][6]))
        yaw=angle(q)
        origin=np.array([q[0]+.48*math.cos(yaw),q[1]+.48*math.sin(yaw),.36])
        gid=np.array([-1],dtype=np.int32);beams=[]
        for a in np.linspace(-.75*math.pi,.75*math.pi,48,dtype='f4'):
            th=yaw+float(a)
            r=mj.mj_ray(m,d,origin,np.array([math.cos(th),math.sin(th),0.]),np.ones(6,dtype='u1'),1,m.body('mkmini_base').id,gid)
            if 0<=r<6:beams.append((r,int(gid[0])))
        val,obj=min(beams,default=(6.,-1))
        dry=float(np.float32(val/6)*np.float32(6))
        pred=-.25*max((.28-dry)/.28,0.)**2
        delta=abs(pred-v['terms'][6])
        errors['native_reward']=max(errors['native_reward'],delta)
        errors['native_range']=max(errors['native_range'],abs(float(nearest[i-1])-val))
        assert delta<=1e-8,(delta,i,obj)
        if source_id[i-1] in (0,1,2):
            assert obj in post and min(post.index(obj),2)==source_id[i-1]
        checks['native_beams']+=48
    return snapshots
def predict(c,rows):
    n=len(rows)
    if n<=600:return [dict(label='excluded') for _ in range(3)]
    q0=rows[499]['qpos'];q1=rows[599]['qpos']
    vx=(q1[0]-q0[0])*5;vy=(q1[1]-q0[1])*5
    w=math.remainder(angle(q1)-angle(q0),2*math.pi)*5
    series=[[],[],[]]
    for k in range(601,901):
        dt=.002*(k-600);yaw=angle(q1)+dt*w
        px=q1[0]+dt*vx;py=q1[1]+dt*vy
        for j in (0,1):
            dx=c['origin'][j][0]+k*.002*c['velocity'][j][0]-px
            dy=c['origin'][j][1]+k*.002*c['velocity'][j][1]-py
            along=abs(math.cos(yaw)*dx+math.sin(yaw)*dy)-.43
            lateral=abs(math.cos(yaw)*dy-math.sin(yaw)*dx)-.27
            gap=max(along,lateral) if max(along,lateral)<0 else math.hypot(max(along,0),max(lateral,0))
            series[j].append(gap-c['radius'][j])
        series[2].append(min(series[0][-1],series[1][-1]))
    results=[]
    for j,arr in enumerate(series):
        def low(v):return (v['gap'][j] if j<2 else min(v['gap']))<.05
        if any(low(v) for v in rows[:600]):results.append(dict(label='excluded'));continue
        alarm=next((i for i,z in enumerate(arr,601) if z<.05),None)
        step=next((v['step'] for v in rows[600:900] if low(v)),None)
        outcome={(True,True):'TP',(True,False):'FP',(False,True):'FN',(False,False):'TN'}[bool(alarm),bool(step)]
        if not step and n<900:outcome='censored'
        results.append(dict(label=outcome,actual=step,alarm=alarm,minimum=min(arr),at_event=arr[step-601] if step else None))
    return results
def window(rows,roles):
    sums=[[] for j in range(4)];states=[[] for j in range(4)]
    for v,j in zip(rows,roles,strict=True):
        p=v['terms'][6]
        if p==0:continue
        assert j>=0
        sums[j].append(p)
        a,b=v['gap'];states[2*int(b<.05)+int(a<.05)].append(p)
    return dict(total=math.fsum(z['terms'][6] for z in rows),steps=len(rows),active=sum(map(len,sums)),
                by_source=list(map(math.fsum,sums)),by_breach=list(map(math.fsum,states)))
def groups(cases,cards):
    buckets=defaultdict(list)
    for key,z in cases.items():
        n,a=key.split(':')
        prefix=n[-1]+a+'_'
        buckets[prefix+'all'].append(z)
        if cards[n]['group']=='narrow' and cases[n+':N']['end']=='rear':
            buckets[prefix+'narrow'].append(z)
            if cases[n+':L']['end']==cases[n+':R']['end']=='front':buckets[prefix+'both_front'].append(z)
    answer={}
    for k,v in buckets.items():
        fst=[];pred=[]
        for j in range(2):
            loc=[z['first'][j] for z in v if z['first'][j]!=None]
            obs=[z['snap'][str(z['first'][j])][j] for z in v if z['first'][j]!=None]
            fst.append(dict(breaches=len(loc),times=[min(loc),max(loc)] if loc else [],by_600=len([i for i in loc if i<601]),
                            active=len([b for b in obs if b['proximity']<0]),same=len([b for b in obs if b['source']==j]),
                            kind=dict(Counter(b['kind'] for b in obs))))
        for j in range(3):
            records=[z['prediction'][j] for z in v]
            pred.append(dict(count=dict(Counter(z['label'] for z in records)),lead100=len([z for z in records if z['label']=='TP' and z['actual']-600>=100])))
        answer[k]=dict(n=len(v),first=fst,prediction=pred)
    return answer
def audit(g,stack):
    saved=x.read(O/'REGISTRATION.json');result=x.read(O/'RESULT.json')
    assert result['status']=='COMPLETE' and result['reg']==x.sha(O/'REGISTRATION.json')
    for k,h in saved['pins'].items():
        g.check();assert x.sha(x.ROOT/k)==h,k
    for k,h in result['sha'].items():assert x.sha(O/(k+'.json'))==h
    f=Path('/proc',str(result['pid']),'stat')
    assert not f.exists() or int(f.read_text().rsplit(')',1)[1].split()[19])!=result['ticks']
    x.write(O/'AUDIT_START.json',dict(result=x.sha(O/'RESULT.json'),reg=result['reg'],**x.identity(),**x.BASE))
    import mujoco as mj
    def blocked(*a,**kw):raise AssertionError('integration blocked')
    for method in ('mj_step','mj_step1','mj_step2'):stack.enter_context(patch.object(mj,method,blocked))
    m=setup(mj)
    cards=x.read(T/'REGISTRATION.json')['cards'];org=x.read(R/'t1109_fork/REGISTRATION.json')['cards']
    for n,c in cards.items():
        ref=org[n[:-2]]
        if c==ref:assert n.endswith('_O')
        else:
            assert n.endswith('_M') and c['mirror']+ref['mirror']==1
            assert all(c[k]==v for k,v in ref.items() if k not in ['origin','goal','mirror','velocity'])
            for (a,b),(u,v) in zip(c['origin']+[c['goal']],ref['origin']+[ref['goal']],strict=True):
                assert a==u and abs(b+v-2*c['pose'][1])<1e-12
            assert all(a==u and b==-v for (a,b),(u,v) in zip(c['velocity'],ref['velocity'],strict=True))
    data={};total=nstatic=bad=unmapped=0;peak=0.
    cases=x.read(O/'CASES.json')
    for path in sorted(k for k in saved['pins'] if k.endswith('/ticks.jsonl.gz')):
        g.check();assert not (O/'STOP').exists()
        p=x.ROOT/path;name,b=p.parent.name.rsplit('-B',1)
        if p.parents[3]==T:a=['N','L','R'][int(b)]
        else:
            a={'t1109_fork':'L','t1111_early':'N'}[p.parents[3].name];name+='_O';assert int(b)==0
        card=cards[name];key=name+':'+a
        assert saved['paths'][key]==path and key not in data
        with gzip.open(p,'rt') as f:rows=[json.loads(z) for z in f]
        n=len(rows);total+=n
        assert total<=268588 and all(z['step']==i and abs(z['time']-i/500)<=1e-10 for i,z in enumerate(rows,1))
        starts=[next((t['step'] for t in rows if t['gap'][j]<.05),None) for j in (0,1)]
        ids,err,nearest=source(card,rows)
        bad+=int(np.sum(err>1.e-8));peak=max(peak,float(err.max()));unmapped+=ids.count(3)
        snap=locate(mj,m,card,rows,ids,nearest,starts);nstatic+=len(snap)
        windows=[window(rows[s],ids[s]) for s in [slice(100,None),slice(100,600),slice(600,None)]]
        last=rows[-1]
        end=last['status']
        if last['contact']:end={('real_circle_obs_0',):'front',('real_circle_obs_1',):'rear'}[tuple(last['contact'])]
        rt=math.fsum(math.fsum(z['terms']) for z in rows[100:])
        full=end=='timeout' and n==1800 and not any(starts)
        z=data[key]=dict(arm=a,steps=n,first=starts,snap=snap,windows=windows,prediction=predict(card,rows),G=rt,end=end,full=full,
                error=float(err.max()),mismatch=int(np.sum(err>1e-8)),unknown=ids.count(3),source_hash=x.digest(ids))
        same(z,cases[key])
    assert total==result['steps']==268588 and len(data)==len(cases)==192
    assert nstatic==result['static']<=960 and bad==result['mismatch'] and unmapped==result['unknown']
    assert abs(peak-result['reward_error'])<=1e-8
    stats=groups(data,cards);same(stats,x.read(O/'GROUPS.json'))
    pairs={};dis=Counter()
    for k,u in data.items():
        if not u['full']:continue
        n,a=k.split(':')
        for b in 'NLR':
            v=data[n+':'+b]
            if v['full'] or v['end']!='timeout' or v['steps']!=1800:continue
            label='-'.join(sorted([a,b],key='RLN'.index))
            d=u['G']-v['G'];left=u['windows'];right=v['windows']
            def sub(k):return [p-q for p,q in zip(left[0][k],right[0][k],strict=True)]
            prox=math.fsum(sub('by_source'));rest=d-prox
            seg=[left[i]['total']-right[i]['total'] for i in [1,2]]
            pairs[n+':'+label]=dict(safe=a,G=d,wrong=d< -1.e-10,prox=prox,rest=rest,source=sub('by_source'),breach=sub('by_breach'),segment=seg)
            if d< -1e-10:
                dis['wrong']+=1
                for j,r in zip(('prox','rest','early','late'),[prox,rest,*seg]):
                    dis[j+('_wrong' if r< -1e-10 else '_right' if r>1e-10 else '_tie')]+=1
    same(pairs,x.read(O/'PAIRS.json'));assert len(pairs)==24 and dis['wrong']==9
    for k,h in result['sha'].items():assert x.sha(O/(k+'.json'))==h
    x.write(O/'INDEPENDENT.json',dict(status='PASS_RECONSTRUCTION',result=x.sha(O/'RESULT.json'),start=x.sha(O/'AUDIT_START.json'),
        reg=result['reg'],steps=total,episodes=len(data),static=nstatic,distances=nstatic*52,rays=total*48,mismatch=bad,unknown=unmapped,
        peak_reward_error=peak,errors=dict(errors),checks=dict(checks),equal_clean=len(pairs),directions=dict(dis),groups=x.digest(stats),
        resources=g.stats(),physics=0,policy_queries=0,**x.identity(),**x.BASE))
if __name__=='__main__':
    with x.locked(),(R.parent/'.stage_native_exclusive.lock').open('rb') as fd,ExitStack() as stack:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:audit(x.Guard(),stack)
        except BaseException:
            x.write(O/f'INDEPENDENT_FAIL_{time.time_ns()}.json',dict(trace=traceback.format_exc(),**x.identity(),**x.BASE))
            raise

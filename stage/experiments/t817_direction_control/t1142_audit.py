"""T1142 independent scalar reconstruction. No producer or producer events."""
import math,gzip,json,hashlib
from collections import Counter
from unittest.mock import patch
import numpy as np
from t1142_io import x,R,T,H,O,REG,BASE,get,retired,run,check,rel

def compare(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys(),a.keys()^b.keys()
        return max([compare(v,b[k]) for k,v in a.items()]+[0.])
    if isinstance(a,list):
        assert len(a)==len(b)
        return max([compare(u,v) for u,v in zip(a,b)]+[0.])
    if isinstance(a,float):
        assert math.isfinite(a) and math.isfinite(b) and abs(a-b)<=1e-8,(a,b)
        return abs(a-b)
    assert type(a)==type(b) and a==b,(a,b)
    return 0.

def corridor(mj,poses,people):
    factor=1.;angles=[];buf=np.empty(9)
    lo=[min(q[i] for q in poses) for i in (0,1)]
    hi=[max(q[i] for q in poses) for i in (0,1)]
    for q in poses:
        assert 0<=q[2]<=.5
        quat=np.array(q[3:7],dtype=float);quat/=math.hypot(*quat)
        mj.mju_quat2Mat(buf,quat)
        norm=math.hypot(buf[0],buf[3]);ex,ey=buf[0]/norm,buf[3]/norm
        angles.append(math.atan2(ey,ex))
        for a,b in ((.43,.27),(.43,-.27),(-.43,.27),(-.43,-.27)):
            X,Y=a*ex-b*ey,a*ey+b*ex
            for col,limit in enumerate((.43,.27,.10)):
                v=abs(buf[col]*X+buf[col+3]*Y)
                if v>limit:factor=min(factor,limit/v)
    th=max(map(abs,angles));assert th<math.pi*.5
    sn=math.sin(th);(fx,fy),(rx,ry)=people
    dist=min(math.dist(*people),abs(rx-fx)+sn*abs(ry-fy))
    free=max(0.,(dist-.86*factor)/2)
    lateral=max(abs(y-cy)+sn*abs(x-cx) for x,y in people for cx in (lo[0],hi[0]) for cy in (lo[1],hi[1]))
    b=.27*factor
    certain=free<.27-1e-8 and free**2+max(0.,lateral+1e-8-b)**2<.27**2
    target=b+math.sqrt(max(0.,(.27-free)*(.27+free)))
    deficit=target-lateral
    return [th,factor,dist,free,target,lateral,deficit,deficit if certain else 0.],angles

def tests(mj):
    count=0
    for w,y,angle,valid in ((1.38,0.,0.,True),(1.40,0.,0.,False),(1.48,0.,0.,False),
            (1.38,.6,0.,False),(1.38,.27+math.sqrt(.27**2-.26**2),0.,False),(1.38,0.,-.3,True)):
        p=[[0,0,.2,math.cos(angle/2),0.,0.,math.sin(angle/2)]]*4
        q,angles=corridor(mj,p,[(w/2,y),(-w/2,y)])
        assert (q[-1]>0)==valid and abs(angles[0]-angle)<1e-12
        count+=1
    return count

def setup(mj):
    import t1128_guard as provenance
    model=provenance.load_baseline()
    provenance.require_assembly(model,x.read(R/'t1128_factory/ASSEMBLY_CONTRACT.json'))
    assert list(model.geom_size[23])==[.43,.27,.1] and model.geom_bodyid[23]==model.body('mkmini_base').id
    assert list(model.geom_pos[23])==[0.,0.,0.] and list(model.geom_quat[23])==[1.,0.,0.,0.]
    post=[model.geom(f'real_circle_obs_{j}').id for j in range(5)]
    assert all(model.geom_type[h]==5 and list(model.geom_quat[h])==[1.,0.,0.,0.] for h in post)
    for j in range(1,22):
        if j in post:continue
        model.geom_pos[j]=[50.+12*j,40.,.25]
        for node in range(model.body_bvhadr[0],model.body_bvhadr[0]+model.body_bvhnum[0]):
            if model.bvh_nodeid[node]==j and max(model.bvh_child[node])==-1:model.bvh_aabb[node,:3]=model.geom_pos[j]
    parts=[j for j in range(model.ngeom) if model.geom_bodyid[j] and (model.geom_conaffinity[j]&model.geom_contype[post[0]] or model.geom_contype[j]&model.geom_conaffinity[post[0]])]
    assert len(parts)==26
    return model,mj.MjData(model),post,parts

def snapshot(mj,world,c,v,angle):
    from t1096_geometry_audit import refit_world
    from t947_range import repair
    m,d,post,parts=world
    k=v['step']
    for g,p,u,r in zip(post,c['origin'],c['velocity'],c['radius'],strict=True):
        m.geom_pos[g]=[p[0]+(k*.002)*u[0],p[1]+(k*.002)*u[1],.25];m.geom_size[g,:2]=[r,.25]
    refit_world(m,post);d.qpos[:]=v['qpos'];mj.mj_forward(m,d)
    assert d.time==0
    contact={frozenset([int(z.geom1),int(z.geom2)]) for z in d.contact}
    ids=[];surf=[];err=0.
    for j,human in enumerate(post[:2]):
        distances=[]
        for part in reversed(parts):
            raw=mj.mj_geomDistance(m,d,part,human,1.,None)
            if raw<=0 or m.geom_type[part]==6:
                raw=repair(m,d,part,human,raw,frozenset([part,human]) in contact,True)[0]
            distances.append((float(raw),part))
        low=min(distances)[0];surf.append(low)
        ids.append(sorted(i for val,i in distances if abs(val-low)<=1e-10))
        touched=m.geom(human).name in v['contact']
        err=max(err,abs(v['surface'][j]-low),abs(v['gap'][j]-(0 if touched else low)))
    assert err<=2e-8
    steer=[v['qpos'][m.jnt_qposadr[m.actuator_trnid[i,0]]] for i in (0,1)]
    return dict(xy=d.geom_xpos[23,:2].tolist(),yaw=angle,steer=steer,ctrl=v['ctrl'],gap=v['gap'],surface=surf,ids=ids,contact=v['contact']),err

def load(folder,m,uid):
    sig=hashlib.sha256();out={};err=0.
    meta=x.read(folder/'DONE.json');assert uid==meta['actor_sha']
    with gzip.open(folder/'ticks.jsonl.gz') as f:
        for k in range(1,m+1):
            line=next(f)
            if k<=600:sig.update(line)
            if k<600:continue
            r=json.loads(line);assert k==r['step']
            assert r['gap']==[0. if 'real_circle_obs_'+str(i) in r['contact'] else r['surface'][i] for i in range(2)]
            if k<meta['steps']:assert not r['contact'] and r['status']=='running'
            err=max(err,abs(r['time']-k/500));out[k]=r
    assert err<=1e-10 and min(out[600]['gap'])>=.05
    return out,sig.digest(),err

def tabulate(data,model):
    def category(ids):
        if len(ids)!=1:return 'tie'
        body=model.body(int(model.geom_bodyid[ids[0]])).name
        if body=='mkmini_base' and ids[0]==23:return 'base'
        for name in ('front_wheel','rear_wheel'):
            if name in body:return name
        return 'other'
    membership={'all':list(data)}
    for n,r in data.items():
        sub=r['width']+('_other' if r['N']!='rear' else '_rear');vel=n.split('_')[0][-2:]
        for tag in [n[6:11],n[-1],vel,r['width'],sub,sub+'_'+vel,sub+'_'+n[-1]]:
            membership.setdefault(tag,[]).append(n)
    groups={}
    for tag,names in membership.items():
        rows=[data[n] for n in names];e=[r for r in rows if r['first'] is not None]
        f=[r for r in rows if r['F'] is not None]
        u=Counter(cards=len(rows),arms=len(rows)*4,pairs=len(rows)*2,ticks=sum(r['count'] for r in rows),
            witness=len(e),F=len(f),pairs_F=2*len(f),by700=sum(r['first']<701 for r in e),
            by900=sum(r['first']<901 for r in e),by_F=sum(r['F'] is not None and r['first']<=r['F'] for r in e),
            by_first=sum(r['earliest'] is not None and r['first']<=r['earliest'] for r in e))
        for r in rows:
            for q in r['delta']['700'].values():u['trade700']+=q['trade']
            if r['F']:
                for d,q in r['delta']['F'].items():
                    b=r['delta']['700'][d]['trade']
                    u['tradeF']+=q['trade'];u['trade700_with_F']+=b;u['both']+=b and q['trade']
            for arm,values in r['snap'].items():
                j=r['own'][arm]
                if j is None:u['no_first']+=1
                for i,lbl in enumerate(('F','R')):
                    if j and values[str(j)]['gap'][i]<.05:u['first_'+lbl+'_'+category(values[str(j)]['ids'][i])]+=1
                    if r['F']:u['atF_'+lbl+'_'+category(values[str(r['F'])]['ids'][i])]+=1
        groups[tag]=dict(+u)
    return dict(groups=groups,gates=dict(narrow_all=all(data[k]['count']>0 for k in membership['narrow_rear']),
        wide_none=not any(data[k]['count'] for k in membership['wide_rear']),
        both_every_F=all(r['delta']['700'][d]['trade'] and r['delta']['F'][d]['trade'] for r in data.values() if r['F'] for d in 'RL'),
        all700=all(z['trade'] for r in data.values() for z in r['delta']['700'].values())))

def audit(g,stack):
    retired(get('RESULT'));retired(get('START'));assert not (O/'AUDIT_START.json').exists()
    x.write(O/'AUDIT_START.json',dict(reg=x.sha(REG),result=x.sha(O/'RESULT.json'),**x.identity(),**BASE))
    import mujoco as mj
    for name in ['mj_step','mj_step1','mj_step2']:stack.enter_context(patch.object(mj,name,side_effect=AssertionError('no dynamics')))
    world=setup(mj);nt=tests(mj)
    root0=R/'t1109_fork';orig=x.read(root0/'REGISTRATION.json')['cards']
    cfg=x.read(T/'REGISTRATION.json');cards=cfg['cards'];uid=cfg['actor_sha']
    natural=x.read(H/'analysis/CASES.json');book=get('REGISTRATION')['pairs']
    result=get('RESULT');assert result['reg']==x.sha(REG) and result['cases']==x.sha(O/'CASES.json') and result['bounds']==x.sha(O/'BOUNDS.npz')
    archive=stack.enter_context(np.load(O/'BOUNDS.npz',allow_pickle=False))
    assert sorted(archive.files)==sorted(cards)
    data={};lines=steps=poses=0;err=clk=arrerr=0.
    for i,root in enumerate(sorted(orig)):
        for suffix in ('_O','_M'):
            n=root+suffix;c=cards[n];folders={};seq={};own={};snap={};delta={}
            assert int(hashlib.sha256(('T1091-R1-layout-split-v1|'+c['layout']).encode()).hexdigest(),16)%100<60
            assert c['radius'][:2]==[.22,.22]
            for arm,num in [('L',1),('R',2)]:
                d='physical/slot'+str(i%16);ep=n+'-B'+str(num)
                folders[arm+'B']=root0/d/(root+'-B0') if suffix=='_O' and arm=='L' else T/d/ep
                folders[arm+'H']=H/d/ep
                assert book[n+':'+arm]==[rel(folders[arm+j]/'ticks.jsonl.gz') for j in 'BH']
            m=min(x.read(p/'DONE.json')['steps'] for p in folders.values());assert 700<=m<=1800
            for arm,p in folders.items():
                check(g);seq[arm],digest,e=load(p,m,uid);clk=max(clk,e)
                if arm.endswith('B'):old=digest
                else:assert digest==old
                own[arm]=next((j for j,z in seq[arm].items() if min(z['gap'])<.05),None)
            F=next((k for k in range(600,m+1) if all(a[k]['gap'][0]<.05 for a in seq.values())),None)
            earliest=min((k for k in own.values() if k is not None),default=None)
            table=[];angles={};seen=[]
            for k in range(600,m+1):
                if k%128==0:check(g)
                people=[(px+vx*(k/500),py+vy*(k/500)) for (px,py),(vx,vy) in zip(c['origin'][:2],c['velocity'][:2])]
                row,ang=corridor(mj,[a[k]['qpos'] for a in seq.values()],people)
                table.append(row);angles[k]=dict(zip(seq,ang))
                if row[-1]>0:seen.append(k)
            a=np.asarray(table);b=archive[n]
            assert a.shape==b.shape and np.array_equal(a[:,-1]>0,b[:,-1]>0) and np.isfinite(b).all()
            e=float(np.abs(a-b).max());assert e<=1e-8;arrerr=max(e,arrerr)
            peak=max(q[-1] for q in table)
            at=next((j for j in seen if abs(table[j-600][-1]-peak)<=1e-10),None)
            for arm,a in seq.items():
                check(g);snap[arm]={}
                for j in a:
                    if j not in (600,700,earliest,F,at,own[arm]):continue
                    snap[arm][str(j)],e=snapshot(mj,world,c,a[j],angles[j][arm]);err=max(err,e);poses+=1
            for tag,j in [('F',F),('700',700)]:
                if j is None:continue
                delta[tag]={}
                for d in 'RL':
                    hold=snap[d+'H'][str(j)];base=snap[d+'B'][str(j)]
                    vals={k:[y-x0 for x0,y in zip(base[k],hold[k],strict=True)] for k in ['gap','steer','ctrl','xy']}
                    df,dr=vals['gap'];vals.update(yaw=hold['yaw']-base['yaw'],trade=min(-df,dr)>1e-10)
                    delta[tag][d]=vals
            data[n]=dict(m=m,width=c['group'],speed=c['speed'],N=natural[n+':L']['natural']['end'],F=F,earliest=earliest,
                own=own,first=seen[0] if seen else None,peak=at,max_d=peak,count=len(seen),snap=snap,delta=delta)
            steps+=len(table);lines+=m*4
    summary=tabulate(data,world[0]);caseerr=compare(data,get('CASES'));compare(summary,result['summary'])
    assert lines==result['lines']<=460800 and steps==result['card_steps']<=76864 and poses==result['static']<=1536
    assert poses*52==result['distances']<=79872
    check(g)
    x.write(O/'INDEPENDENT.json',dict(status='PASS_INDEPENDENT_RECONSTRUCTION',summary=summary,tests=nt,
        lines=lines,card_steps=steps,static=poses,distances=poses*52,clock_error=clk,static_error=err,case_error=caseerr,
        bounds_error=arrerr,start=x.sha(O/'AUDIT_START.json'),resources=g.stats(),**x.identity(),**BASE))
    print('audit',summary['gates'],poses,arrerr,caseerr,err,clk)
if __name__=='__main__':run(audit)

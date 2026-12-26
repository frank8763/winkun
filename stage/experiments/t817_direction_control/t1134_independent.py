"""Independent CPU geometry by rotated corners and ellipse parameter angle."""
from collections import Counter
import math,json,gzip,itertools,hashlib
from pathlib import Path
import numpy as np
from t1134_io import x,O,T,L,H,B,A,REG,BASE,run,check,retired,verify

def load(p):return json.loads(p.read_bytes())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def geometry(q,person,r,model):
    q=np.asarray(q);p=np.asarray(person)-q[:,:2]
    quat=q[:,3:7]
    def rotate(v):
        xyz=quat[:,1:];a=quat[:,:1]
        return v+2*np.cross(xyz,np.cross(xyz,v)+a*v)
    xaxis=rotate(np.array([1.,0.,0.]))
    yaw=np.arctan2(xaxis[:,1],xaxis[:,0]);si=np.sin(yaw);co=np.cos(yaw)
    def flat(point):
        a,b=point.T
        return co*a+si*b,co*b-si*a
    def rect(u,v,a,b):
        outside=np.hypot(u-np.clip(u,-a,a),v-np.clip(v,-b,b))
        return np.where(outside>0,outside,-np.minimum(a-np.abs(u),b-np.abs(v)))-r
    u,v=flat(p)
    P=[rect(u,v,.43,.27),rect(u+.30,v-.27,.12,.035),rect(u+.30,v+.27,.12,.035)]
    vertices=np.stack([rotate(np.array(s)*[.43,.27,.1])[:,:2] for s in itertools.product([-1,1],repeat=3)])
    gap2=np.full(len(p),np.inf)
    inner=np.ones(len(p),dtype=bool)
    for h in (1,2,4):
        vx,vy=(vertices[h]-vertices[0]).T
        products=vertices[:,:,0]*vy-vertices[:,:,1]*vx
        proj=p[:,0]*vy-p[:,1]*vx
        inner&=(proj>=products.min(0))&(proj<=products.max(0))
    for a,b in itertools.combinations(vertices,2):
        d=b-a;t=p-a
        w=np.clip(np.sum(t*d,axis=1)/np.maximum(1.e-32,np.sum(d*d,axis=1)),0,1)
        gap2=np.minimum(gap2,np.sum((t-d*w[:,None])**2,axis=1))
    C=[];F=[np.where(inner,0,np.sqrt(gap2))-r]
    for part in [29,31]:
        link=model['geom_bodyid'][part]
        j=model['body_jntadr'][link]
        delta=p-rotate(np.asarray(model['body_pos'][link]))[:,:2]
        C.append(rect(*flat(delta),.12,.035))
        spin=q[:,model['jnt_qposadr'][j]]
        q0,q1,q2,q3=model['geom_quat'][part];assert q2==q3==0
        geom_angle=2*math.atan2(q1,q0)
        axis=rotate(np.column_stack([np.sin(spin)*math.cos(geom_angle),np.full(len(q),-math.sin(geom_angle)),
                                     np.cos(spin)*math.cos(geom_angle)]))
        ux,uy,uz=axis.T
        length=np.hypot(ux,uy)
        trans=np.arctan2(uy,ux)
        X=np.maximum(np.abs(delta[:,0]*np.cos(trans)+delta[:,1]*np.sin(trans))-.035*length,0)
        Y=np.abs(delta[:,0]*np.sin(trans)-delta[:,1]*np.cos(trans))
        # Solve for the first-quadrant polar parameter of the nearest boundary point.
        a=.12*np.abs(uz);b=.12
        lo=np.zeros(len(q));hi=np.full(len(q),np.pi/2)
        for _ in range(64):
            mid=(lo+hi)/2;s=np.sin(mid);c=np.cos(mid)
            pos=(b*b-a*a)*s*c+a*X*s-b*Y*c>=0
            hi=np.where(pos,mid,hi);lo=np.where(pos,lo,mid)
        separation=np.hypot(X-a*np.cos(hi),Y-b*np.sin(hi))
        inside=(Y<=b)&(X*X+(Y*a/b)**2<=a*a)
        F.append(np.where(inside,0,separation)-r)
    return np.stack([u,v,*P,*C,*F],1)

def synthetic(model):
    q=np.zeros((4,20));q[:,3]=1
    q[1,3]=math.cos(-math.pi/4);q[1,6]=math.sin(-math.pi/4)
    vals=geometry(q,[[-1.,0],[0,1],[-.3,.8],[-.3,-.8]],.22,model)
    assert np.max(abs(vals[:,:2]-[[-1,0],[-1,0],[-.3,.8],[-.3,-.8]]))<1e-10
    # At x=-1, rear tires are farther laterally and are shorter in x than the box.
    assert np.max(abs(vals[:,2:5].min(1)-[.35,.35,.275,.275]))<1e-10
    assert np.max(abs(vals[:,3:5]-vals[:,5:7]))<1e-10
    s=2*math.atan2(model['geom_quat'][31][1],model['geom_quat'][31][0])
    d=.31-.035*abs(math.sin(s))-.12*abs(math.cos(s))
    assert np.max(abs(vals[:,-3:].min(1)-[.35,.35,d,d]))<1e-10
    return 4

def audit(g,stack):
    reg=load(REG);result=load(O/'RESULT.json');retired(reg);retired(result)
    assert result['status']=='COMPLETE' and result['reg']==digest(REG) and result['start']==digest(O/'START.json')
    assert result['resources']['device']=='cuda' and result['resources']['peak_bytes']>0
    assert result['cases']==digest(O/'CASES.json') and result['steps']==digest(O/'STEPS.npy')
    assert not (O/'AUDIT_START.json').exists()
    verify(reg['pins'],g)
    x.write(O/'AUDIT_START.json',dict(reg=digest(REG),result=digest(O/'RESULT.json'),**BASE,**x.identity()))
    model=load(A);tests=synthetic(model)
    source={}
    for f in reg['pins']:
        if not f.endswith('/ticks.jsonl.gz'):continue
        path=Path(f);root=path.parents[3].name
        name,b=path.parent.name.rsplit('-B',1)
        if root=='t1130_turn':key=name+':'+'NLR'[int(b)]
        else:
            assert b=='0';key=name+'_O:'+{'t1111_early':'N','t1109_fork':'L'}[root]
        assert key not in source
        source[key]=path
    assert len(source)==192 and {k:str(v) for k,v in source.items()}==reg['tracks']
    endpoints=load(H/'analysis/CASES.json');cards=load(H/'REGISTRATION.json')['cards']
    prior=load(B/'CASES.json');snap=load(T/'CASES.json');known=load(L/'IMPACT.json')['rows']
    saved=np.load(O/'STEPS.npy',allow_pickle=False);cases=load(O/'CASES.json')
    assert saved.shape==(52641,13) and np.isfinite(saved).all() and set(cases)==set(source)
    new={};offset=lines=0;clock_error=err=target_err=0.
    for key,path in sorted(source.items()):
        check(g);card,arm=key.split(':');c=cards[card]
        assert c['split']=='TRAIN' and int(hashlib.sha256(('T1091-R1-layout-split-v1|'+c['layout']).encode()).hexdigest(),16)%100<60
        end=min(900,snap[key]['steps'])
        assert snap[key]['end']==endpoints[card][arm]['end']
        values=[];q=[]
        with gzip.open(x.ROOT/path,'rt') as f:
            for j,line in enumerate(itertools.islice(f,end),1):
                lines+=1
                if j<601:continue
                d=json.loads(line);assert d['step']==j
                clock_error=max(clock_error,abs(j/500-d['time']))
                q.append(d['qpos']);values.append([j,d['gap'][1],d['surface'][1]])
        assert len(q)==end-600
        raw=np.asarray(values);person=raw[:,0:1]/500*np.asarray(c['velocity'][1])+np.asarray(c['origin'][1])
        m=geometry(q,person,c['radius'][1],model)
        block=np.column_stack([raw,m]);n=len(block)
        assert np.isfinite(block).all()
        diff=abs(saved[offset:offset+n]-block)
        assert diff[:,:3].max()==0 and diff.max()<=1e-8,(key,diff.max())
        err=max(err,float(diff.max()))
        true_set=set(np.nonzero(raw[:,1]<.05)[0].tolist())
        actual=min(true_set)+601 if true_set else None
        target=actual if actual else (900 if end>=900 else None)
        witness=prior[key+':1'];assert target==witness['target']
        assert (witness['kind']=='event')==bool(actual)
        at=target-601 if target else None
        parts=snap[key]['snap'][str(actual)][1]['parts'] if actual else []
        if actual:assert not snap[key]['snap'][str(actual)][1]['contact']
        if target:
            j0=witness['values']
            target_err=max(target_err,abs(j0['actual']-min(m[at,2:5])),abs(j0['surface']-raw[at,2]))
            discordant=(j0['actual']<.05)!=(j0['surface']<.05)
            assert discordant==(known[key]['below_pose']!=known[key]['below_surface'])
        group=('conflict17' if discordant else 'controls159') if target else 'censored_prefix'
        z=dict(start=offset,length=n,end=end,truth=actual,target=target,parts=parts,label=witness['label'],subset=group,
               uv=m[at,:2].tolist() if target else None,surface=float(raw[at,2]) if target else None,
               gap_zero_override=sum(1 for _,a,b in values if a!=b),minimum=min(v[1] for v in values))
        for tag,part in [('P',m[:,2:5]),('C',m[:,[2,5,6]]),('F',m[:,7:])]:
            h=[min(a) for a in part];cross={idx for idx,y in enumerate(h) if y<.05}
            pred=min(cross)+601 if cross else None
            if actual:
                kind='unseen' if pred is None else ('early' if pred<actual else 'late' if actual<pred else 'exact')
            elif end==900:kind='negative' if not cross else 'false'
            else:kind='censored_hit' if cross else 'censored_clear'
            z[tag]=dict(first=pred,delta=(min(cross)-min(true_set)) if true_set and cross else None,
              outcome=kind,minimum=float(min(h)),tick_fn=len(true_set-cross),tick_fp=len(cross-true_set),
              at=float(h[at]) if target else None,error=float(h[at]-raw[at,2]) if target else None,
              wrong=((at in true_set)!=(at in cross)) if target else None,
              parts=[idx for idx,w in zip((23,29,31),part[at]) if abs(w-h[at])<=1e-10] if target else [])
        new[key]=z;offset+=n
    assert lines==result['lines']==167841 and offset==result['seen']==52641
    assert clock_error<=1e-10 and target_err<=1e-8
    counts=Counter(v['subset'] for v in new.values());assert counts=={'conflict17':17,'controls159':159,'censored_prefix':16}
    assert sum(v['truth'] is not None for v in new.values())==111
    exact=0;floats=0;high=0.
    def compare(a,b):
        nonlocal exact,floats,high
        if isinstance(a,dict):
            assert a.keys()==b.keys(),(a.keys(),b.keys())
            for key in a:compare(a[key],b[key])
        elif isinstance(a,list):
            for v,w in zip(a,b,strict=True):compare(v,w)
        elif isinstance(a,float):
            assert type(b)==float and abs(a-b)<=1e-8,(a,b)
            high=max(high,abs(a-b));floats+=1
        else:
            assert type(a)==type(b) and a==b,(a,b)
            exact+=1
    compare(new,cases)
    groups={};gates={}
    keys={'all'}|set('NLRMO')|{k[-3]+k[-1] for k in new}|{r['label'] for r in new.values()}|set(counts)
    for method in 'PCF':
        groups[method]={}
        for tag in sorted(keys):
            group=[r for k,r in new.items() if tag in ('all',k[-1],k[-3],k[-3]+k[-1],r['label'],r['subset'])]
            v=[r[method] for r in group]
            errs=[abs(z['at']-r['surface']) for r,z in zip(group,v) if r['target']]
            groups[method][tag]=dict(n=len(group),counts=dict(Counter(z['outcome'] for z in v)),
              max_abs_dt=max((abs(z['delta']) for z in v if z['delta'] is not None),default=None),
              evaluated_steps=sum(x['end']-600 for x in group),tick_fn=sum(z['tick_fn'] for z in v),tick_fp=sum(z['tick_fp'] for z in v),
              at_target_wrong=sum(bool(z['wrong']) for z in v),mae_m=math.fsum(errs)/len(errs) if errs else None,max_error_m=max(errs,default=None))
        gates[method]=dict(first=all(r[method]['first']==r['truth'] for r in new.values() if r['target']),
            ticks=all(r[method]['tick_fp']+r[method]['tick_fn']==0 for r in new.values()))
    compare(groups,result['groups']);compare(gates,result['gates'])
    assert digest(O/'RESULT.json')==load(O/'AUDIT_START.json')['result']
    check(g)
    x.write(O/'INDEPENDENT.json',dict(status='PASS_RECONSTRUCTION',reg=digest(REG),result=digest(O/'RESULT.json'),
        cases=digest(O/'CASES.json'),steps=digest(O/'STEPS.npy'),start=digest(O/'AUDIT_START.json'),
        lines=lines,tracks=len(new),seen=offset,step_entries=saved.size,step_error=err,summary_error=high,
        clock_error=clock_error,target_error=float(target_err),discrete=exact,numeric=floats,synthetic=tests,
        groups=groups,gates=gates,resources=g.stats(),**x.identity(),**BASE))
    print('PASS',gates,'max',err,high,exact,floats)
if __name__=='__main__':run(audit)

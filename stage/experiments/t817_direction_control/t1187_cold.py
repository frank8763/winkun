"""Scalar/complex audit of archived trajectories. This program never makes policy calls."""
from t1178_control import *
from t1182_cold import geometry
import numpy as np, gzip, math, cmath
PART=[23,29,31,25,27]
BASE84=R/'t1184_wheel_constraint'
def yaw(q):
    a,b,c,d=q[...,3:7].T
    return np.arctan2(2*(a*d+b*c),1-2*(c*c+d*d))
def spin(q,angle):
    a,b,c,d=q[...,3:7].T.copy()
    co=np.cos(.5*angle);si=np.sin(.5*angle)
    q[...,3:7]=np.stack([co*a-si*d,co*b-si*c,co*c+si*b,co*d+si*a],axis=-1)
def xy(q):return q[...,0]+1j*q[...,1]
def frame(q,g,w):
    # q starts at the local anchor. g and w are supplied in that path's world frame.
    origin=complex(*q[0,:2]);a=float(yaw(q[0]))
    rot=cmath.rect(1.,-a);z=(xy(q)-origin)*rot
    u=q.copy();u[:,0]=z.real;u[:,1]=z.imag;spin(u,-a)
    assert abs(yaw(u[0]))<1e-12 and max(abs(np.diff(z)))<.02
    goal=(g-origin)*rot
    point=(w-origin)*rot
    return u,np.array([goal.real,goal.imag]),np.stack([point.real,point.imag],-1)
def forecast(q,info,start):
    home=complex(*q[0,:2]);rot=cmath.rect(1.,float(yaw(q[0])))
    g=home+rot*complex(*info['goal'])
    m=np.asarray(info['people'])
    person=home+rot*(xy(m)+np.arange(start+1,start+301)[:,None]*xy(m[:,2:])/500)
    return frame(q[start:],g,person)
def dot(a,b):return float((a.conjugate()*b).real)
def pieces(real,pred,tt,period):
    r,g,_=real;p,f,_=pred
    z=xy(r);v=xy(p);zr=complex(*g)-z;zp=complex(*f)-v
    u=(zr+zp)/(np.abs(zr)+np.abs(zp))
    ar,ap=yaw(r),yaw(p);a=np.exp(1j*ar[:-1]);b=np.exp(1j*ap[:-1])
    m=np.diff(z)*a.conj();n=np.diff(v)*b.conj()
    dx=(a+b)*.5*(n-m).real
    dy=(a+b)*.5j*(n-m).imag
    dw=(b-a)*.5*(n+m)
    def wrap(angle):return math.atan2(math.sin(angle),math.cos(angle))
    out=[]
    for l,h in period:
        if h<=l:out.append([]);continue
        delta=(v[h]-z[h])-(v[l]-z[l]);vec=[sum(x[l:h]) for x in [dx,dy,dw]]
        assert abs(sum(vec)-delta)<1e-9
        estimate=math.fsum(80*(abs(zp[j])-abs(zp[j+1])) for j in range(l,h))
        true=math.fsum(tt[l:h])
        terms=[80*dot(u[h],x) for x in vec]
        terms.extend([80*dot(u[h]-u[l],v[l]-z[l]),80*dot(u[l]-u[h],complex(*(f-g))),
                      80*(abs(zr[l])-abs(zr[h]))-true])
        assert abs(estimate-true-math.fsum(terms))<1e-9
        dangle=ap-ar
        out.append(list(map(float,[estimate,estimate-true,*terms,delta.real,delta.imag,wrap(dangle[h]-dangle[l]),
                    (v[h]-z[h]).real,(v[h]-z[h]).imag,wrap(dangle[h])])))
    return out

def scan(q,points,model):
    tables=[]
    for j in range(0,len(q),24000):
        if j%96000==0:health()
        tables.append(geometry(q[j:j+24000],points[j:j+24000],.22,model))
    return np.concatenate(tables)

def describe(dist,period):
    minimum=dist.min(1)
    first=next((j for j,b in enumerate(minimum,1) if b<=0),0)
    rows=[]
    for l,h in period:
        if l>=h:rows.append([]);continue
        j=l+int(minimum[l:h].argmin())
        rows.append([j+1,PART[int(dist[j].argmin())],float(minimum[j]),PART[int(dist[h-1].argmin())],float(minimum[h-1])])
    return [first,rows]

def run():
    out=start('INDEPENDENT')
    assert not (out/'MAIN_START.json').exists()
    records=[];ns=None;meta=[];proof={}
    for k in (5,6):
        p=load(BASE84/f'COLD{k}.json');verify(p['arrays'])
        q=np.load(BASE84/f'COLD{k}.npy',allow_pickle=False)
        m=p['findings'];keys=sorted(m)
        if ns is None:ns=keys
        assert keys==ns and q.shape==(572,901-k*100,13)
        paths={}
        for i,n in enumerate(ns):
            assert int(hashlib.sha256(('T1091-R1-layout-split-v1|'+n.split('-V')[0]).encode()).hexdigest(),16)%100<60
            paths[n]=forecast(q[i],m[n],600-k*100)
        records.append(paths);meta.append(m)
        proof[str(k)]=[dict(shape=list(a.shape),sha256=hashlib.sha256(a.tobytes()).hexdigest())
                       for a in [np.stack([paths[n][j] for n in ns]) for j in range(3)]]
    stamp=out/'COLD_FRAME.json';put(stamp,proof);pin=sha(stamp)
    labels=load(C/'REGISTRATION.json')['cards']
    files={f.parent.name:f for f in (C/'physical').glob('slot*/T1097*-B*/ticks.jsonl.gz')}
    ref=load(R/'t1186_wheel_tail/INDEPENDENT.json')['findings']
    score=load(R/'t1185_wheel_score/INDEPENDENT.json')['findings']
    model=load(R/'t1128_factory/ASSEMBLY_CONTRACT.json')
    assert sorted(files)==ns==sorted(ref['arms'])
    real={};arms={};count=0;steps=0
    for i,n in enumerate(ns):
        if i%24==0:health()
        with gzip.open(files[n]) as fp:
            t=[]
            for j,line in enumerate(fp,1):
                if j<600:continue
                x=json.loads(line);assert x['step']==j;t.append(x)
        count+=j;L=j-600;steps+=L
        r=ref['arms'][n]
        assert r['T']==L+100 and L>0 and meta[1][n]['actions'][0]==t[1]['entered']
        assert t[-1]['contact']==dict(rear=['real_circle_obs_1'],front=['real_circle_obs_0'],none=[])[r['event']]
        assert r['hist']==meta[0][n]['input'][0] and all(meta[k][n]['input'][0]==score['wheels'][n][str(k+5)][0] for k in range(2))
        car=np.array([x['qpos'][:13] for x in t]);card=labels[n.split('-B')[0]]
        assert card['split']=='TRAIN' and card['radius'][:2]==[.22,.22]
        people=np.array([[complex(*o)+complex(*v)*(600+j)/500 for o,v in zip(card['origin'][:2],card['velocity'][:2])] for j in range(1,L+1)])
        actual=frame(car,complex(*card['goal']),people);real[n]=actual
        tt=[x['terms'][0] for x in t[1:]]
        periods=[(0,min(100,L)),(100,L)]
        truth=[math.fsum(tt[a:b]) for a,b in periods]
        assert abs(sum(truth)-r['actual'][1])<1e-9
        motion=[]
        for k,source in enumerate(records):
            q,g,points=source[n]
            vals=pieces(actual,(q[:L+1],g,points[:L]),tt,periods)
            assert abs(sum(v[0] for v in vals if v)-r['version'][1]['gains'][k+2])<1e-9
            motion.append(vals)
        arms[n]=dict(hist=r['hist'],steps=L,event=r['event'],truth=truth,motion=motion,near=[],attr=[[[],[]],[[],[]]])
    assert count==482808 and steps==139608
    data=[real]+records
    # Interleave both persons in step order.
    distances=[]
    for branch in data:
        qs=np.concatenate([branch[n][0][:arms[n]['steps']] for n in ns])
        xy_all=np.concatenate([branch[n][2][:arms[n]['steps']] for n in ns])
        d=scan(qs.repeat(2,axis=0),xy_all.reshape(-1,2),model).reshape(-1,2,5)
        results={};u=0
        for n in ns:
            h=arms[n]['steps'];results[n]=d[u:u+h];u+=h
            arms[n]['near'].append([describe(results[n][:,person],[(0,min(100,h)),(100,h)]) for person in range(2)])
        assert u==len(d)
        distances.append(results)
    todo=[];poses=[];centers=[]
    for n in ns:
        a=arms[n];h=a['steps']
        for v in range(2):
            for role in range(2):
                e=score['rows'][n][2][str(v+5)]
                first,periods=a['near'][v+1][role]
                assert abs((periods[1] or periods[0])[-1]-e['last'][role])<=1e-9
                if v==1:assert first==e['first'][role] and abs(min(p[2] for p in periods if p)-e['minimum'][role])<=1e-9
                for b,segment in enumerate(a['near'][0][role][1]):
                    a['attr'][v][role].append([])
                    if not segment:continue
                    for where,tick in enumerate([segment[0],min(100,h) if b==0 else h]):
                        j=tick-1
                        todo.append((n,v,role,b,where,j))
                        for source in (real,records[v]):
                            poses.append(source[n][0][j]);centers.append(source[n][2][j,role])
    q0,q1=np.asarray(poses).reshape(-1,2,13).transpose(1,0,2)
    u0,u1=np.asarray(centers).reshape(-1,2,2).transpose(1,0,2)
    # Forward intermediate states. Backward complements replace person, tilt/joints, yaw, y.
    angle=yaw(q1)-yaw(q0)
    r1=q0.copy();r1[:,0]=q1[:,0]
    r2=q0.copy();r2[:,:2]=q1[:,:2]
    r3=r2.copy();spin(r3,angle)
    r4=q1.copy()
    s1=q0.copy()
    s2=q1.copy();s2[:,:2]=q0[:,:2];spin(s2,-angle)
    s3=q1.copy();s3[:,:2]=q0[:,:2]
    s4=q1.copy();s4[:,0]=q0[:,0]
    gaps=scan(np.concatenate([r1,r2,r3,r4,s1,s2,s3,s4]),np.concatenate([u0]*4+[u1]*4),model).min(1).reshape(8,-1)
    for i,(n,v,role,b,where,j) in enumerate(todo):
        a=arms[n]
        z=distances[0][n][j,role];p=distances[v+1][n][j,role]
        lo=float(z.min());hi=float(p.min())
        x=np.diff([lo,*gaps[:4,i],hi]);y=np.diff([lo,*gaps[4:,i],hi])[::-1]
        shift=a['near'][v+1][role][1][b][2]-hi if where==0 else 0.
        assert max(abs(sum(z0)-hi+lo) for z0 in [x,y])<=1e-9
        a['attr'][v][role][b].append([x.tolist(),y.tolist(),((x+y)/2).tolist(),shift,lo,hi,
            PART[int(z.argmin())],PART[int(p.argmin())]])
    pairs={};inter={}
    for k,info in ref['pairs'].items():
        ns2=info['arms'];l,r=[arms[n] for n in ns2];lines=[]
        for v in (0,1):
            stages=[]
            for b in (0,1):
                def row(z):return [z['truth'][b]]+(z['motion'][v][b][:8] or [0.]*8)
                stages.append([j-i for i,j in zip(row(l),row(r))])
            assert abs(sum(x[2] for x in stages)-info['version'][1][5+v])<=1e-9
            lines.append(stages)
        pairs[k]=[ns2,lines]
    for g in ref['inter']:
        high,low=[np.asarray(pairs[g+s][1]) for s in [':23',':01']]
        inter[g]=(high-low).tolist()
    assert len(pairs)==286 and len(inter)==143 and sha(stamp)==pin and 8*len(todo)<=73216
    finish(out,'INDEPENDENT','CPU_COMPLEX_POLAR',read_main=False,frame_hash=pin,physics=0,policy_queries=0,
        findings=dict(arms=arms,pairs=pairs,inter=inter,ticks=count,steps=steps,paths=steps*6,hybrids=8*len(todo)))
if __name__=='__main__':run()

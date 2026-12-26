from t1178_control import *
import numpy as np, math,cmath,itertools,gzip
P=R/'t1181_visible_state'
F=R/'t1170_steer_boundary'
V=R/'t1175_progress'
angles=np.linspace(-.75*np.pi,.75*np.pi,48,dtype='f4').astype(float)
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
    for part in [29,31,25,27]:
        link=model['geom_bodyid'][part]
        j=model['body_jntadr'][link]
        parent=model['body_parentid'][link] if part<29 else link
        delta=p-rotate(np.asarray(model['body_pos'][parent]))[:,:2]
        C.append(rect(*flat(delta),.12,.035))
        spin=q[:,model['jnt_qposadr'][j]]
        q0,q1,q2,q3=model['geom_quat'][part];assert q2==q3==0
        geom_angle=2*math.atan2(q1,q0)
        vec=np.column_stack([np.sin(spin)*math.cos(geom_angle),np.full(len(q),-math.sin(geom_angle)),
                             np.cos(spin)*math.cos(geom_angle)])
        if part<29:
            steer=q[:,model['jnt_qposadr'][model['body_jntadr'][parent]]]
            a,b=vec[:,:2].T.copy()
            vec[:,0]=a*np.cos(steer)-b*np.sin(steer)
            vec[:,1]=b*np.cos(steer)+a*np.sin(steer)
        axis=rotate(vec)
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
    return np.stack(F,1)

def ang(q):
    w,x,y,z=q[3:7]
    return math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
def xy(q):
    return complex(*q[:2])
def in_plane(q):
    s=xy(q[0]);c=cmath.exp(-1j*ang(q[0]))
    return [(xy(v)-s)*c for v in q]
def centers(r,q,i):
    x,y,v,w=r['people'][i]
    p=xy(q[0]);u=cmath.rect(1.,ang(q[0]))
    steps=np.arange(1,len(q))/500
    a=p+u*(complex(x,y)+complex(v,w)*steps)
    return np.column_stack((a.real,a.imag))
def hit(d):
    return next((j for j,val in enumerate(d,1) if val<=0),0)
def returns(q,r,d,persons):
    a,b=map(hit,d.T)
    h=min([x for x in [a,b] if x]+[400])
    collision=bool(a or b)
    g=complex(*r['goal']);loc=in_plane(q[:h+1])
    ds=[abs(g-x) for x in loc]
    u=np.array(r['previous'],dtype='f4');terms=[]
    rays=np.exp(1j*angles)
    for j in range(1,h+1):
        v=np.array(r['actions'][(j-1)//100],dtype='f4')
        smooth=float(((v-u)**2).sum());u=v
        ratio=(.5*(1+float(v[0])))**2
        body=cmath.rect(1.,-ang(q[j]))
        goal=(g-loc[j])*cmath.rect(1.,ang(q[0]))*body
        nearest=6.
        for track in persons:
            center=(complex(*track[j-1])-xy(q[j]))*body-.48
            if abs(center)>.501:continue
            z=center*rays.conjugate()
            ok=(z.real>0)&(np.abs(z.imag)<=.22)
            ray=z[ok].real-np.sqrt(.22**2-z[ok].imag**2)
            nearest=min(nearest,min(ray[ray>0],default=6.))
        y=ds[j];contact=j==h and collision
        assert y>.35
        terms.append([80*min(.02,max(-.02,ds[j-1]-y)),.03*ratio*max(0.,goal.real/y),
            -.005*y,-.005,0.,-12. if contact else 0.,-.25*max(0.,1-nearest/.28)**2,
            -.005*smooth,0.,-.02 if ratio<.04 and not contact else 0.])
    return [h,[a,b],[math.fsum(v) for v in zip(*terms)],math.fsum(t[0] for t in terms[:100])]
def run():
    out=start('INDEPENDENT')
    assert not (out/'MAIN_START.json').exists()
    model=load(R/'t1128_factory/ASSEMBLY_CONTRACT.json')
    fixture=np.zeros((2,13));fixture[:,3]=1;fixture[1,7]=.25
    test=geometry(fixture,np.array([[.30,.80],[.30,.80]]),.22,model)
    assert test.shape==(2,5) and test[0,3]<test[0,0] and test[1,3]!=test[0,3]
    paths={p.parent.name:p for p in (C/'physical').glob('slot*/*/ticks.jsonl.gz')}
    keys=sorted(paths);assert len(keys)==572
    assert all(int(hashlib.sha256(('T1091-R1-layout-split-v1|'+n.split('-V')[0]).encode()).hexdigest(),16)%100<60 for n in keys)
    pred={};q={};gaps={};plans={}
    for k in [5,6]:
        packet=load(P/f'COLD{k}.json');verify(packet['arrays'])
        pred[k]=packet['findings']
        assert sorted(pred[k])==keys
        q[k]=dict(zip(keys,np.load(P/f'COLD{k}.npy',allow_pickle=False),strict=True))
        gaps[k]={}
        for pos in range(0,len(keys),24):
            health()
            group=keys[pos:pos+24]
            table=np.concatenate([q[k][n][:-1] for n in group])
            people=[[centers(pred[k][n],q[k][n],i) for n in group] for i in range(2)]
            both=[geometry(table,np.vstack(v),.22,model).min(1) for v in people]
            for index,n in enumerate(group):
                size=len(q[k][n])-1;arr=np.stack([v[index*size:(index+1)*size] for v in both],1)
                gaps[k][n]=arr
                if k==5:plans[n]=returns(q[k][n],pred[k][n],arr,[v[index] for v in people])
    snap=out/'COLD_VALUE.json'
    put(snap,plans);pin=sha(snap)
    old=load(F/'INDEPENDENT.json')['findings']['arms']
    rows={};total=0
    for idx,n in enumerate(keys):
        if idx%20==0:health()
        with gzip.open(paths[n]) as fp:
            tail=[]
            for count,line in enumerate(fp,1):
                if count<500:continue
                z=json.loads(line);assert z['step']==count
                tail.append(z)
        total+=count
        assert [z['contact'],count]==old[n][2:4] and abs(math.fsum(x['reward'] for x in tail[1:])-old[n][5])<1e-9
        tag={'real_circle_obs_0':'front','real_circle_obs_1':'rear'}[z['contact'][0]] if z['contact'] else 'none'
        w={}
        for k in (5,6):
            logs=tail[100*(k-5):];num=len(logs)-1
            real=[x['qpos'] for x in logs]
            p=q[k][n];tr=in_plane(real);est=in_plane(p)
            def err(j):
                dy=(ang(p[j])-ang(p[0]))-(ang(real[j])-ang(real[0]))
                return [float(abs(est[j]-tr[j])),abs(math.atan2(math.sin(dy),math.cos(dy))),
                        *[float(abs(p[j,i]-real[j][i])) for i in range(7,13)]]
            errors={str(j):err(j) for j in range(100,num+1,100)}
            errors['end']=err(num);errors['pre']=err(num-1)
            act=[list(map(lambda a,b:abs(a-b),u,logs[100*j+1]['entered'])) for j,u in enumerate(pred[k][n]['actions']) if 100*j<num]
            assert act[0]==[0.,0.]
            d=gaps[k][n][:num]
            w[str(k)]=dict(nodes=errors,du=act,first=list(map(hit,d.T)),last=d[-1].tolist(),minimum=d.min(0).tolist(),
                         prev=d[-2].tolist(),entire=list(map(hit,gaps[k][n].T)))
        rows[n]=[count,tag,w]
    assert total==482808
    pairs={}
    archived=load(V/'INDEPENDENT.json')['findings']['pairs']
    for key,(names,_,signs,values,split) in archived.items():
        a,b=names;pa,pb=plans[a],plans[b]
        delta=pb[2][0]-pa[2][0]
        base=math.fsum(old[b][7][j]-old[a][7][j] for j in [1,2,3])
        ten=[t-s for s,t in zip(pa[2],pb[2])]
        truth=old[b][5]-old[a][5]
        assert abs(values[0]-truth)<1e-9
        pairs[key]=[names,[*values,delta,base+delta,math.fsum(ten)],ten,[pb[3]-pa[3],delta-(pb[3]-pa[3])],[y-x for x,y in zip(old[a][6],old[b][6])]]
    assert len(pairs)==858 and sha(snap)==pin
    # All truth values enter only after both full predicted-value snapshots exist within their own routes.
    prior79=load(R/'t1179_ego_score/INDEPENDENT.json')['findings']
    paired={};segments={}
    for n,(end,tag,w) in rows.items():
        old_end,old_tag,oldw=prior79['rows'][n]
        assert old_end==end and old_tag==tag
        def extract(e):
            def channels(v):
                return [v[0],v[1],max(v[2],v[4]),max(v[3],v[5],v[6],v[7])]
            return [e['first'][1],e['last'][1],e['minimum'][1],
                    channels(e['nodes']['100']) if '100' in e['nodes'] else [],channels(e['nodes']['pre'])]
        paired[n]={k:[extract(oldw[k]),extract(w[k])] for k in ['5','6']}
    def sign(x):return int(x>1e-10)-int(x< -1e-10)
    for k,z in pairs.items():
        if not k.endswith(('01','23')):continue
        a=prior79['pairs'][k]
        assert a[0]==z[0] and a[1][:6]==z[1][:6]
        h=archived[k][4][0];c=archived[k][4][2]
        vals=[h,c,*a[3],*z[3],z[1][0],a[1][7],z[1][7],a[1][8],z[1][8]]
        assert abs(h+c-z[1][3])<1e-9
        segments[k]=[vals,list(map(sign,vals))]
    assert len(segments)==286
    finish(out,'INDEPENDENT','COLD_SCORED',forecast=pin,read_main=False,physics=0,policy_queries=0,
           findings=dict(paired=paired,segments=segments,pairs=pairs,rows=rows,plans=plans,ticks_read=total))
if __name__=='__main__':run()

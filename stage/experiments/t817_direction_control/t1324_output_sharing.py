"""Offline necessary conditions for partial sharing. No policy or rollout imports."""
from t1178_control import *
from t1316_cone import cold,rays
import itertools,math,numpy as np
B=R/'t1323_shared_cone'
PRE='b7466ef8a607af61f3799e349361a2bad94dadd81872f90ed31458f7e3100dc4'
ANCHOR='6f086ef385bf9570a984a53db40fe41057d205527415846478151aa40a3cc7e1'
MODES={'drive':[0,2],'steer':[1,3]}
def freeze():
    pins={rel(B/'RECEIPT.sha256'):ANCHOR}
    for n in ('RECEIPT.sha256','SHA256.txt'):
        verify(pins);pins.update({s[66:]:s[:64] for s in (B/n).read_text().splitlines()})
    verify(pins)
    for p in [E/'t1316_cone.py',B/'SEAL.json',B/'INDEPENDENT.json',B/'MAIN.json']:
        assert rel(p) in pins
    r=load(B/'REGISTRATION.json')
    ids=r['retired']+[[v['pid'],v['ticks']] for v in map(load,[B/'REGISTRATION.json',B/'CLOSEOUT.json',*B.glob('*IDENTITY.json')])]
    return pins,ids,dict(parent=ANCHOR,split='sealed TRAIN',shared_axes=MODES)
def normal(x):
    n=np.linalg.norm(x)
    assert n>1e-12
    return x/n

def independent(hs,qs):
    # First two coordinates common, others in independent blocks.
    n=len(hs);dim=2+2*n
    def lift(row,i):
        z=np.zeros(dim);z[:2]=row[:2];z[2+2*i:4+2*i]=row[2:]
        return z
    a=np.stack([lift(row,i) for i,h in enumerate(hs) for row in h])
    q=np.stack([lift(row,i) for i,row in enumerate(qs)])
    loc=np.eye(dim)[:2]
    targets=np.vstack([q,loc,-loc])
    def unpack(z):
        return np.stack([np.r_[z[:2],z[2+2*i:4+2*i]] for i in range(n)])
    # Expanded Euclidean norm counts common coordinates n times.
    cert=cold(a,targets)
    for r in cert:
        if r['positive']:r['full']=normal(unpack(r['vector'])).tolist()
    zero=cold(a[:,2:],q[:,2:])
    for r in zero:
        if r['positive']:r['full']=normal(unpack(np.r_[0.,0.,r['vector']])).tolist()
    return cert,zero

def eliminate(h):
    # Project one private coordinate using each upper/lower bound combination.
    pos=h[h[:,-1]>1e-12];neg=h[h[:,-1]<-1e-12]
    rest=list(h[abs(h[:,-1])<=1e-12,:-1])
    for p in pos:
        for m in neg:rest.append(p[-1]*m[:-1]-m[-1]*p[:-1])
    return np.asarray([normal(r) for r in rest if np.linalg.norm(r)>1e-12]).reshape(-1,h.shape[1]-1)

def fill(h,s):
    # Closest point in the 2-D private half-plane intersection is the origin,
    # an edge projection or a vertex.
    m=h[:,2:];b=-h[:,:2]@s
    cand=[np.zeros(2)]
    for v,u in zip(m,b):
        if v@v>1e-24:cand.append(v*(u/(v@v)))
    for i,j in itertools.combinations(range(len(h)),2):
        mat=m[[i,j]]
        if abs(np.linalg.det(mat))>1e-12:cand.append(np.linalg.solve(mat,b[[i,j]]))
    okay=[x for x in cand if np.max(m@x-b,initial=0.)<=1e-9]
    assert okay
    return np.r_[s,min(okay,key=np.linalg.norm)]
def primary(hs,qs):
    n=len(hs);projected=[eliminate(eliminate(h)) for h in hs]
    cert=[];zero=[];extra=[]
    for i,h in enumerate(hs):
        other=np.vstack([p for j,p in enumerate(projected) if j!=i])
        h4=np.vstack([h,np.pad(other,((0,0),(0,2)))])
        test=np.array([qs[i]]) if i else np.vstack([qs[i],np.eye(4)[:2],-np.eye(4)[:2]])
        found=rays(h4,test)
        for r in found:
            if r['positive']:
                d=np.array(r['vector'])
                r['full']=normal(np.stack([d if j==i else fill(m,d[:2]) for j,m in enumerate(hs)])).tolist()
        cert.append(found[0]);extra.extend(found[1:])
        p=h[:,2:];a=np.vstack([np.eye(2),p[:,::-1]*[1.,-1.]])
        u=np.array([normal(v) for v in a if np.linalg.norm(v)>1e-12])
        u=np.vstack([u,-u,np.zeros(2)])
        u=u[(u@p.T<=1e-9).all(axis=1)]
        scores=u@qs[i][2:]
        j=int(np.argmax(scores))
        r=dict(positive=bool(scores[j]>1e-8),maximum=float(scores[j]))
        if r['positive']:
            x=np.zeros((n,4));x[i,2:]=u[j];r['full']=x.tolist()
        zero.append(r)
    return cert+extra,zero

def solve(hs,qs,ind):
    n=len(hs)
    cert,zero=(independent if ind else primary)(hs,qs)
    flags=[v['positive'] for v in cert];zflags=[v['positive'] for v in zero]
    def combine(items,nonzero):
        if not all(u['positive'] for u in items[:n]):return None
        x=sum(np.array(u['full']) for u in items[:n])
        if nonzero:
            if not any(flags[n:]):return None
            if np.max(abs(normal(x)[0,:2]))<=1e-8:
                x+=np.array(next(v['full'] for v in items[n:] if v['positive']))
        return normal(x).tolist()
    base=combine(cert,False);active=combine(cert,True);fixed=combine(zero,False)
    impact=None if active is None else max(float(np.max(abs(h[:,:2]@np.array(active[i][:2])),initial=0.)) for i,h in enumerate(hs))
    return dict(cert=cert,zero=zero,flags=flags,zflags=zflags,base=base,active=active,fixed=fixed,impact=impact)

def fixtures(ind):
    e=np.eye(4)
    for h,q,expect in [([e[:1],e[:1]],[-e[0],-e[0]],(1,1,0)),
                       ([np.r_[e[:2],e[2:3]],np.r_[-e[:2],e[2:3]]],[-e[2],-e[2]],(1,0,1)),
                       ([np.r_[e[2:3],-e[2:3]],e[2:3]],[-e[2],-e[2]],(0,0,0)),
                       ([e[:1],-e[:1]],[-e[0],e[0]],(0,0,0))]:
        r=solve(h,q,ind)
        assert tuple(int(r[k] is not None) for k in ('base','active','fixed'))==expect
def compute(out,ind):
    fixtures(ind)
    frozen=load(B/'SEAL.json')['frozen']
    src=load(B/('INDEPENDENT.json' if ind else 'MAIN.json'))['analysis']
    proofs=src['proofs']
    sets=[''.join(map(str,x)) for x in frozen['subsets'] if len(x)>1]
    assert len(sets)==13 and all(proofs[str(i)]['missing']==[] for i in range(8))
    answer={}
    for mode,pair in MODES.items():
        order=pair+[x for x in range(4) if x not in pair]
        answer[mode]={}
        for k in sets:
            if ind:
                hs=[np.array(proofs[i]['H'])[:,order] for i in k]
                qs=[np.array(proofs[i]['Q'][0])[order] for i in k]
            else:
                z=proofs[k]
                hs=[np.asarray([v for name,v in zip(z['names'],z['H']) if name.startswith('F0'+i+'_') or name=='R'+i])[:,order] for i in k]
                qs=np.array(z['Q'])[:,order]
            r=solve(hs,qs,ind)
            if src['summary']['states'][k]=='shared':assert r['base'] is not None
            answer[mode][k]=dict(H=[v.tolist() for v in hs],Q=np.asarray(qs).tolist(),order=order,**r)
    return dict(data=answer,zero=src['summary']['zero'],sets=sets,components=sorted(src['summary']['union']),prior=src['summary']['states'])

def audit(out):
    x,y=[load(out/(name+'.json'))['analysis'] for name in ('INDEPENDENT','MAIN')]
    for name in ('zero','sets','components','prior'):assert x[name]==y[name]
    stats=dict(inputs=0.,violation=0.,dual=0.,checked=0,upper=0,min_gain=math.inf)
    summary={}
    for mode in MODES:
        table={}
        for k in x['sets']:
            a,b=[z['data'][mode][k] for z in (x,y)]
            for name in ('flags','zflags','order'):assert a[name]==b[name]
            n=len(k);hs=[np.array(h) for h in a['H']];q=np.array(a['Q'])
            for l,r in zip(a['H']+[a['Q']],b['H']+[b['Q']],strict=True):
                stats['inputs']=max(stats['inputs'],float(abs(np.subtract(l,r)).max()))
            assert stats['inputs']<=1e-9
            # Build the adjoint action directly in the original member blocks.
            def validate(v,zero,index=None,active=False):
                d=np.array(v)
                assert d.shape==(n,4) and abs(np.linalg.norm(d)-1)<1e-9
                assert np.max(abs(d[:,:2]-d[0,:2]))<=1e-10
                if zero:assert abs(d[:,:2]).max()<=1e-10
                if active:assert abs(d[0,:2]).max()>1e-8
                mx=max(float((h@w).max()) for h,w in zip(hs,d))
                stats['violation']=max(stats['violation'],mx)
                assert mx<=1e-9
                gains=(d*q).sum(1)
                value=float(gains.min() if index is None else gains[index] if index<n else np.r_[d[0,:2],-d[0,:2]][index-n])
                assert value>1e-8
                stats['min_gain']=min(stats['min_gain'],value)
                return [round(float(j),12) for j in gains]
            for field in ('cert','zero'):
                iszero=field=='zero'
                for i,(u,v) in enumerate(zip(a[field],b[field],strict=True)):
                    stats['checked']+=1
                    assert u['positive']==v['positive']
                    if u['positive']:
                        for z in (u,v):validate(z['full'],iszero,i)
                    else:
                        w=np.array(u['dual']);assert w.min()>=0. and v['maximum']<=1e-8
                        pieces=np.split(w,np.cumsum([len(h) for h in hs])[:-1])
                        block=np.vstack([h.T@p for h,p in zip(hs,pieces)])
                        if i<n:block[i]-=q[i]
                        else:block[0,(i-n)%2]-=1. if i<n+2 else -1.
                        vec=block[:,2:].flatten() if iszero else np.r_[block[:,:2].sum(0),block[:,2:].flatten()]
                        err=float(np.linalg.norm(vec));assert err<=1e-10
                        stats['dual']=max(stats['dual'],err);stats['upper']+=1
            check={}
            for field in ('base','active','fixed'):
                check[field]=a[field] is not None
                assert check[field]==(b[field] is not None)
                if check[field]:
                    for z in (a,b):validate(z[field],field=='fixed',active=field=='active')
            if check['fixed']:assert check['base']
            impact=[a['impact'],b['impact']]
            table[k]=dict(**check,blocked=[int(c) for c,f in zip(k,a['flags'][:n]) if not f],
                          signs=a['flags'][n:],impact=impact,visible=all(z is not None and z>1e-8 for z in impact),
                          previous=x['prior'][k])
        summary[mode]=dict(table=table,passed=all(table[k]['active'] and table[k]['visible'] for k in x['components']),
                           totals={f:sum(z[f] for z in table.values()) for f in ('base','active','fixed','visible')})
    return dict(audit=stats,summary=summary,components=x['components'],zero=x['zero'])
if __name__=='__main__':
    role=os.environ.get('STAGE_ROLE')
    if role is None:
        launch('T1324','t1324_output_sharing',D/'T1324_OUTPUT_SHARING.md',PRE,freeze,
           [[k,Path(__file__).name] for k in ('INDEPENDENT','MAIN','RESULT')],
           dict(MiB=32,TRAIN_only=True,episodes=0,updates=0,subsets=13,structures=2))
    else:
        out=start(role)
        if role=='RESULT':finish(out,role,'OFFLINE_ONLY',**audit(out))
        else:finish(out,role,'PARTIAL_SHARING',analysis=compute(out,role=='INDEPENDENT'))

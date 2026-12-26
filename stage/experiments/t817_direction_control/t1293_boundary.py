"""T1293. Exact finite-ray distance changes for J-to-K fixes, losses and designated rays."""
import cmath,math,numpy as np
from t1288_rays import AZ
EPS=1e-10
def leader(x):
    total=sum(x)
    for key,v in zip('BDR',x):
        if abs(total)>EPS and total*v>0 and abs(v)>sum(map(abs,x))-abs(v)+EPS:return key
    return 'none'
def boundary(p,j,z,who,cold):
    g=3+2*who
    if cold:
        angle=float(AZ[j]);ray=cmath.exp(-1j*angle);axis=cmath.exp(-1j*p[0,2])
        vals=[((complex(*q[g:g+2])-complex(*q[:2]))*axis-.48)*ray for q in p]
        def gap(w):return complex(w.real-min(6.,max(w.real,0.)),w.imag)
        x,y=vals[:2];a,b=gap(x),gap(y)
        if x.real!=y.real:sl=(b.real-a.real)/(y.real-x.real)
        else:sl=.5 if x.real in (0.,6.) else float(x.real<0 or x.real>6)
        weight=complex(sl*(a.real+b.real),a.imag+b.imag)/(abs(a)+abs(b) or 1.)
        terms=[(weight.conjugate()*axis*ray*complex(*v)).real for v in z]
        margins=[abs(gap(w))-.22 for w in vals]
    else:
        th=float(p[0,2]);a=th+AZ[j]
        rot=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
        xy=(p[:,g:g+2]-p[:,:2]-.48*np.array([np.cos(th),np.sin(th)]))@rot
        d=xy.copy();d[:,0]-=xy[:,0].clip(0.,6.)
        lo,hi=sorted(xy[:2,0])
        if hi>lo:slope=(max(0.,min(0.,hi)-lo)+max(0.,hi-max(6.,lo)))/(hi-lo)
        else:slope=.5 if lo in (0.,6.) else float(lo<0 or lo>6)
        r=np.linalg.norm(d,axis=1);weight=(d[0]+d[1])*[slope,1.]/(r[0]+r[1] or 1.)
        terms=(z@rot@weight).tolist();margins=(r-.22).tolist()
    assert abs(margins[1]-margins[0]-sum(terms))<=1e-9
    return dict(margins=margins,pieces=terms,lead=leader(terms))
def account(j,k,w,parts,truth,rid,ok,focus,cold):
    special={(x['label'],b):key for key,x in focus.items() for b in x['beams']}
    changes={(int(i),int(b)) for i,b in np.argwhere(ok[3]!=ok[4])}
    assert len(changes)==175 and len(special)==21
    rows=[];counts={};watch={}
    for i,b in sorted(changes|set(special)):
        key=special.get((i,b),'')
        role=0 if key else int(truth[i,b] if truth[i,b]>=0 else max(rid[3,i,b],rid[4,i,b]))
        assert role in (0,1)
        u=boundary(np.stack((j[i],k[i],w[i])),b,parts[i],role,cold)
        typ=('fix' if ok[4,i,b] else 'loss') if (i,b) in changes else 'same'
        r=dict(**u,label=i,beam=b,person=role,focus=key,kind=typ)
        rows.append(r)
        if key and (key!='3240' or b==44):watch[key]=r
        if typ!='same':
            t=counts.setdefault(typ,dict(B=0,D=0,R=0,none=0));t[u['lead']]+=1
    return rows,counts,watch

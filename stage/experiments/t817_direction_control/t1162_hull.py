"""Cold route: exact supporting segments, with inverse images of the minimizers."""
from fractions import Fraction as F
from itertools import product,combinations
from t1162_control import start,finish,isolation

def blend(x,y,w):
    return tuple((1-w)*a+w*b for a,b in zip(x,y))

def outside_edges(points):
    # Every maximal oriented supporting segment, with the polygon on its left.
    for u,v in combinations(sorted(points),2):
        dx,dy=v[0]-u[0],v[1]-u[1]
        def area(q):
            return dx*(q[1]-u[1])-dy*(q[0]-u[0])
        sides=[area(q) for q in points]
        if min(sides)<0<max(sides):continue
        if any(not u<=q<=v for q in points if area(q)==0):continue
        yield (v,u) if min(sides)<0 else (u,v)

def nearest(points):
    edges=list(outside_edges(points))
    assert len(edges)>=3 and {u for u,v in edges}=={v for u,v in edges}
    assert any(u[0]*v[1]-v[0]*u[1]<0 for u,v in edges)  # strict separation of origin
    candidates=[]
    for u,v in edges:
        # On a segment the maximum of x,-x,y,-y is piecewise affine.
        knots={F(0),F(1)}
        for i,j in [(1,1),(1,-1),(0,1),(1,0)]:
            p=i*u[0]+j*u[1]
            q=i*v[0]+j*v[1]
            if p!=q and 0<=p/(p-q)<=1:knots.add(p/(p-q))
        for w in knots:
            xy=blend(u,v,w)
            candidates.append((max(map(abs,xy)),u,v,w))
    radius,left,right,w=min(candidates)
    pair=blend(points[left],points[right],w)
    return radius,pair,dict(segments=[[[str(x) for x in q] for q in seg] for seg in edges],
                         edge=[[str(x) for x in p] for p in (left,right)],right_weight=str(w),
                         source_endpoints=[[str(x) for x in points[p]] for p in (left,right)])

def run():
    out=start('INDEPENDENT')
    assert not (out/'MAIN_START.json').exists()
    results={}
    for key,lo,hi,c,t0,t1 in [('B',1170,1250,270,1520,1710),('A_edge',946,1014,525,1792,1807),
                                ('A_main',946,1014,525,1330,1530)]:
        def make(isfast):
            if not isfast and key!='B':
                return [(F(x,1000),F(y,1000)) for x,y in product((lo,hi),(164,220))]
            offset=0 if isfast else 240
            return [(F(x,1000),F(x-c,y+offset)) for x,y in product((lo,hi),(t0,t1))]
        fast,slow=make(True),make(False)
        def params(x,y,quick):
            assert lo<=x*1000<=hi
            time=None
            if quick or key=='B':
                time=(x-F(c,1000))/y
                offset=0 if quick else 240
                assert t0+offset<=time*1000<=t1+offset
            else:assert 164<=y*1000<=220
            return [str(x),str(y),None if time is None else str(time)]
        def at(p,k):
            return p[0]-F(k,500)*p[1]
        low=min(fast,key=lambda p:p[1])
        high=max(slow,key=lambda p:p[1])
        if low[1]<high[1]:
            high=(F(c,1000)+low[1]*F(t0+240,1000),low[1])
        vel_pair=[params(*low,True),params(*high,False)]
        for i,(l,h) in enumerate([(0,100),(100,200),(0,500),(100,600)],1):
            isolation.require_available()
            pts={}
            for p,q in product(fast,slow):
                pt=(at(p,l)-at(q,l),at(p,h)-at(q,h))
                pts[pt]=p+q
            rad,(x,u,y,v),cert=nearest(pts)
            differences=[at((x,u),k)-at((y,v),k) for k in range(l,h+1)]
            assert max(map(abs,differences))==rad>0
            tau=F(t1,1000)
            gap=min(y-v*tau for y,v in slow)-max(x-u*tau for x,u in fast)
            width=F(h-l,500)
            norm=(2*tau-F(l+h,500))/width
            cross=F(78,1000)*F(h-l,h+l)
            assert cross>rad/2
            results[key+'_W'+str(i)]=dict(steps=list(range(l,h+1,100)),vectors=16,distinct=len(pts),
                epsilon=str(rad/2),endpoint_d=[str(differences[0]),str(differences[-1])],
                pair=[params(x,u,True),params(y,v,False)],boundary=cert,
                support=[[str(min(z)),str(max(z))] for z in (list(zip(*fast))[1],list(zip(*slow))[1])],
                speed_witness=vel_pair,speed_eps=str((low[1]-high[1])*width/4),
                velocity_coeff=str(2/width),tau=str(tau),mixed_bound=str(cross),ext=str(gap/2/norm),
                steps_checked=len(differences),max_abs=str(rad))
    finish(out,'INDEPENDENT','EXACT_HULL_CERTIFICATES',cells=results,convex_hulls=len(results),
           simultaneous_world_error='midpoint',read_primary=False,real_rows=0)
if __name__=='__main__':run()

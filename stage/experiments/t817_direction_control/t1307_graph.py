"""T1307. No outcome fields enter the graph or the signed predictions."""
from t1178_control import *
from t1240_response import compare,resource
from t1290_motion import poolmap
import math,itertools,re,collections
import numpy as np
W=R/'t1173_strict_w'
H=R/'t1236_handoff_feasibility'
P=R/'t1252_scan_clock'
RAD=.059487946491457305
EPS=1e-10
def get_cloud(cold):
    # Decode only the pre-frozen action list, never rows or events in this container.
    raw=(W/('INDEPENDENT.json' if cold else 'TRAIN.json')).read_text()
    pos,=[m.end() for m in re.finditer(r'"cloud"\s*:\s*(?=\[)',raw)]
    items,_=json.JSONDecoder().raw_decode(raw,pos)
    assert len(items)==2105
    pts={k:sorted(set((x,y) for fam,j,x,y in items if j==k)) for k in (5,6)}
    assert [len(pts[k]) for k in (5,6)]==[690,1041]
    return pts
def sweep(intervals,L,r,rev):
    # Walk the uncovered set in opposite directions. A new disk covers at most 2*r.
    if rev: intervals=[(L-y,L-x) for x,y in intervals]
    right=0.;holes=[]
    for a,b in sorted(intervals):
        if a>right:holes.append((right,a))
        right=max(right,b)
    if right<L:holes.append((right,L))
    budget=0;reach=0.
    for a,b in holes:
        while reach<b:
            reach=max(reach,a)+2*r
            budget+=1
    return [not holes,float(math.fsum(b-a for a,b in holes)),int(budget)]
def independent(points,edge,r):
    a,b=edge;xy=np.asarray(points,dtype='f8')
    dx=b[0]-a[0];dy=b[1]-a[1];L=math.hypot(dx,dy)
    u,v=(xy-np.asarray(a)).T
    start=float(np.hypot(u,v).min());end=float(np.hypot(u-dx,v-dy).min())
    if not L:return [start,end,start<=r,start<=r,0.,int(start>r)]
    # q(t)=t²-2Bt+C with t measured in action units.
    B=(u*dx+v*dy)/L;C=u*u+v*v-r*r
    disc=B*B-C;ok=disc>=0
    w=np.sqrt(disc[ok]);mid=B[ok]
    spans=[(max(0.,l),min(L,h)) for l,h in zip((mid-w).tolist(),(mid+w).tolist()) if h>=0 and l<=L]
    return [start,end,max(start,end)<=r,*sweep(spans,L,r,False)]
def tensor(points,edges,r,device):
    import torch as t
    make=lambda x:t.as_tensor(x,device=device,dtype=t.float64)
    xy=make(points);a,b=make(edges).unbind(1);d=b-a
    L=t.linalg.vector_norm(d,dim=1)
    unit=d/t.where(L>0,L,t.ones_like(L))[:,None]
    v=xy[None,:,:]-a[:,None,:]
    start=t.linalg.vector_norm(v,dim=2).amin(1);end=t.linalg.vector_norm(xy[None,:,:]-b[:,None,:],dim=2).amin(1)
    m=(v*unit[:,None,:]).sum(2)
    z=(v[:,:,0]*unit[:,None,1]-v[:,:,1]*unit[:,None,0]).abs()
    q=((r-z)*(r+z)).clamp_min(0).sqrt()
    l=(m-q).clamp_min(0);h=t.minimum(m+q,L[:,None])
    valid=(z<=r)&(l<=h)
    ids=valid.nonzero()[:,0].tolist()
    cut=[[] for _ in edges]
    for i,k in zip(ids,t.stack((l[valid],h[valid]),1).tolist()):cut[i].append(k)
    result=[]
    for i,(a0,b0,L0) in enumerate(zip(start.tolist(),end.tolist(),L.tolist())):
        if not L0:result.append([a0,b0,a0<=r,a0<=r,0.,int(a0>r)]);continue
        # Complement of an interval union from the right, independent of sweep().
        cursor=L0;free=L0;gaps=[];number=0
        for hi,lo in sorted([(h,l) for l,h in cut[i]]+[(0.,0.)],reverse=True):
            if hi<cursor:
                gaps.append(cursor-hi)
                t0=min(cursor,free)
                if t0>hi:
                    n=math.ceil((t0-hi)/(2*r))
                    number+=n;free=t0-2*r*n
            cursor=min(cursor,lo)
        result.append([a0,b0,a0<=r and b0<=r,not gaps,float(sum(gaps)),number])
    return result
def fixture():
    tests=[([[0,0]],[[0,0],[0,0]],.5,True,0),([[0,0],[1,0]],[[0,0],[1,0]],.5,True,0),
        ([[0,0],[1,0]],[[0,0],[1,0]],.499999,False,1),([[0,0],[2,0]],[[0,0],[2,0]],.3,False,3),
        ([[0,0]],[[0,0],[1,0]],.4,False,1),([[0,0],[1,0],[2,0]],[[0,0],[2,0]],.31,False,2)]
    out=[]
    for p,e,r,yes,count in tests:
        x=independent(p,e,r);y=tensor(p,[e],r,'cpu')[0]
        assert x[3]==yes and x[-1]==count and compare(x,y)['max_error']<=1e-12
        out.append(x)
    return out
def graph(cold):
    sup=load(H/('COLD_SUPPORT.json' if cold else 'MAIN_SUPPORT.json'))
    assert not sup['tick_labels_read'] and sup['radius']==RAD
    p=load(P/('FORECAST.json' if cold else 'MAIN_FORECAST.json'));assert not p['labels_read']
    spec=load(H/'REGISTRATION.json')['source'];people={};edges={};groups={}
    for key,x in sorted(p['registered'].items()):
        g=sup['edges'][key];k,l,r,card,tag=spec['pairs'][key]
        assert k==g['k'] and tag!='N5'
        family=card.split('-W')[0]
        assert int(hashlib.sha256(('T1091-R1-layout-split-v1|'+family).encode()).hexdigest(),16)%100<60
        left,right=x['names']
        assert [left,right]==[str(k)+'|'+spec['roots'][n] for n in [l,r]]
        for n,action in ((left,g['a']),(right,g['b'])):
            z=p['records'][n];case=z.get('case') if z['valid'] else None
            assert z['k']==k and z['ids'][0]==g['h'] and z['ids'][1]==hashlib.sha256(json.dumps(action,separators=(',',':')).encode()).hexdigest()
            row=dict(k=k,family=family,h=g['h'],u=action,case=None if case is None else [case['safe'],case['G'],case['event'],case['mm']])
            assert people.setdefault(n,row)==row
        edges[key]=dict(left=left,right=right,base=left,family=family,k=k,original=True,kind=tag,W=bool(g['same'][4]))
        groups.setdefault(left,[]).append(key)
    assert len(edges)==448 and len(groups)==224 and len(people)==672
    assert len({p['family'] for p in people.values()})==8
    for anchor,keys in sorted(groups.items()):
        if cold:pairs=itertools.combinations(sorted(keys),2)
        else:pairs=((i,j) for j in keys for i in keys if i<j)
        for i,j in pairs:
            u,v=edges[i]['right'],edges[j]['right']
            assert people[u]['u']!=people[v]['u'] and people[u]['h']==people[v]['h']==people[anchor]['h']
            name='ALT/'+i+'~'+j
            edges[name]=dict(left=u,right=v,base=anchor,k=people[u]['k'],family=people[u]['family'],kind='ALT',original=False,parents=[i,j])
    assert 448<len(edges)<=1472
    for z in edges.values():
        x,y=[people[z[k]]['case'] for k in ('left','right')]
        if x is None or y is None:z['pred']=None;continue
        if cold:
            q=y[1]-x[1];s=int(y[0])-int(x[0])
            mv=s if q*s>EPS else 0
        else:
            q=math.fsum([y[1],-x[1]]);s=1 if y[0] and not x[0] else -1 if x[0] and not y[0] else 0
            mv=1 if s==1 and q>EPS else -1 if s==-1 and q< -EPS else 0
        z['pred']=[s,q,mv]
    return people,edges
def geometry(out,cold,people,edges,mode,complete=None):
    w=get_cloud(cold);results={};counts={}
    for family,k in sorted({(v['family'],v['k']) for v in edges.values()}):
        resource(out)
        ids=sorted(i for i,z in edges.items() if z['family']==family and z['k']==k and (mode!='W' or not z['original']))
        if not ids:continue
        pts=set(w[k])
        if mode!='W':
            pts.update(tuple(z['u']) for name,z in people.items() if z['family']!=family and z['k']==k and (complete is None or complete[name]))
        points=np.array(sorted(pts),dtype='f8')
        counts[family+'/'+str(k)]=len(pts)
        lines=[(people[edges[i]['left']]['u'],people[edges[i]['right']]['u']) for i in ids]
        if cold:
            values=poolmap(lines,lambda e:independent(points,e,RAD),out)
        else:values=tensor(points,lines,RAD,'cuda')
        for i,v in zip(ids,values):
            assert not v[3] or v[2]
            assert v[3]==(v[5]==0)
            results[i]=v
    return dict(rows=results,centers=counts)
def forecast(out,cold):
    people,edges=graph(cold)
    new=geometry(out,cold,people,edges,'W')
    for i,z in edges.items():
        if not z['original']:z['W']=new['rows'][i][3]
    upper=geometry(out,cold,people,edges,'upper')
    return dict(arms=people,edges=edges,official_extra=new,upper=upper)

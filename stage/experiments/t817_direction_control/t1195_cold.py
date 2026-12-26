"""Forecast route one. Scalar frozen effects, complex coordinates and direct first passage."""
from t1195_sources import *
def run():
    out=start('COLD5')
    ns,blocks,meta,pack,obs,q,e,old,model=inputs(out,'COLD5')
    feature,=pure('t1098_precheck.py',['cold_features'])
    gap,=pure('t1098_independent.py',['gap'])
    effects,=pure('t1170_cold.py',['effects'],gap=gap)
    geometry,ang,xy,centers,hit=pure('t1182_cold.py',['geometry','ang','xy','centers','hit'])
    dist=np.empty((572,400,2))
    for i in range(0,572,24):
        health()
        batch=ns[i:i+24];paths=[];people=[[],[]]
        for j,n in enumerate(batch,i):
            m=meta[n];L=m['L'];r=obs[n]
            _,A,R0,B=effects(old,list(map(float,feature(pack[j][0]))),pack[j][1])
            u=q[j].copy();org=xy(u[0]);rot=cmath.rect(1.,ang(u[0]))
            end=org+complex(*r['goal'])*rot
            offset=0j;parts=[[] for _ in range(4)]
            for t in range(1,401):
                offset+=e[j,t-1]*cmath.rect(1.,ang(u[t-1]))
                u[t,0]-=offset.real;u[t,1]-=offset.imag
                if t<=L:
                    v=(end-xy(u[t]))*cmath.rect(1.,-ang(u[t]))
                    assert abs(v)>.35
                    b=(t-1)//100
                    ratio=((1+r['actions'][b][0])/2)**2
                    parts[b].append(.03*ratio*max(0,v.real/abs(v)))
            assert abs(80*(abs(end-org)-abs(end-xy(u[L])))-m['P'])<1e-9
            heading=list(map(math.fsum,parts))
            m.update(heading=heading,terms=[m['P'],A,math.fsum(heading),R0,B])
            paths.append(u[:-1])
            for k in range(2):people[k].append(centers(r,u,k))
        shapes=np.vstack(paths)
        for k in range(2):
            d=geometry(shapes,np.vstack(people[k]),.22,model).min(1)
            dist[i:i+len(batch),:,k]=d.reshape(len(batch),400)
    for n,d in zip(ns,dist,strict=True):
        m=meta[n];a,b=map(hit,d.T)
        k=min([t for t in [a,b] if t]+[401])
        ev='none' if k==401 else 'both' if a==b else 'front' if k==a else 'rear'
        minimum=[float(min(v)) for v in d.T]
        loss=-12/(1+math.exp(max(-60.,min(60.,5000*min(minimum)))))
        m['terms'].append(loss)
        P,A0,A1,rest,B0,B1=m['terms']
        scores=[math.fsum([P,A,rest,B]) for B in [B0,B1] for A in [A0,A1]]
        m.update(first=[a,b],event=ev,step=k if k<=400 else 0,minimum=minimum,last=d[-1].tolist(),scores=scores)
    def sub(a,b):return [float(y-x) for x,y in zip(a,b,strict=True)]
    pairs={};inter={}
    for k,arms in blocks.items():
        for i,j in itertools.combinations(range(4),2):
            x,y=[meta[arms[t]] for t in (i,j)]
            pairs[k+':'+str(i)+str(j)]=sub(x['terms']+x['scores'],y['terms']+y['scores'])
        inter[k]=sub(pairs[k+':01'],pairs[k+':23'])
    save(out,'COLD5',meta,pairs,inter,dist,'CPU complex and angular projection')
if __name__=='__main__':run()

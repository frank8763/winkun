"""Independent labels route. Use individual arm endpoints, direct sums and ordered gaps."""
from t1193_sources import *
import math,itertools
def sign(a):return int(a>1e-10)-int(a< -1e-10)
def same(x,y):
    assert len(x)==len(y) and all(abs(a-b)<=1e-9 for a,b in zip(x,y)),(x,y)
def diff(x,y):return [b-a for a,b in zip(x,y,strict=True)]
def triplet(w):
    assert w[0]==100
    z=[]
    for v in w[1:]:
        travel=-.5*(v[10]+v[11]);anti=.5*(v[14]+v[15])
        same([travel,anti,travel+anti],[-v[32],-v[33],-v[0]])
        z.extend([-v[0],travel,anti])
    same([x+y for x,y in zip(z[:3],z[3:6])],z[6:])
    return z
def run():
    out=start('INDEPENDENT')
    obs,a,w=scoring(out,'INDEPENDENT')
    arms={};pairs={};blocks={}
    for n,x in obs.items():
        m=triplet(w['arms'][n]);e=a['arms'][n]['motion']['H']
        same([m[6]],[e[1]])
        arms[n]=m+x['signal'][:5]+[e[2]]
    for block in sorted(w['inter']):
        pp={};names=[]
        for i,j in itertools.combinations(range(4),2):
            side=str(i)+str(j);k=block+':'+side
            u=a['pairs'][k];lo,hi=u['arms'];p=u['values']
            pp[side]=p
            same([p[0]], [a['arms'][hi]['actual'][2]-a['arms'][lo]['actual'][2]])
            if side in ('01','23'):
                names.extend([lo,hi])
                rows=diff(arms[lo],arms[hi])
                same(rows[:9],triplet(w['pairs'][k]))
                same([rows[6],rows[14]],u['motion']['H'][1:3])
                pairs[k]=dict(arms=[lo,hi],motion=rows,sat=obs[lo]['sat'] or obs[hi]['sat'],
                    fold=obs[lo]['fold'],q=p[:3],progress=p[5:11])
        assert len(set(names))==4
        scores=[[0.]+[pp['0'+str(i)][j] for i in (1,2,3)] for j in range(3)]
        for side,p in pp.items():
            i,j=map(int,side);same([v[j]-v[i] for v in scores],p[:3])
            assert [names[i],names[j]]==a['pairs'][block+':'+side]['arms'] and sign(p[0])
        order=sorted(range(4),key=scores[0].__getitem__)
        coeff=[1,-1,-1,1]
        co=[sum(coeff[i] for i in order[j:]) for j in (1,2,3)]
        sigma=1 if min(co)>=0 else (-1 if max(co)<=0 else 0)
        weight=sum(map(abs,co))
        d=diff(pp['01'],pp['23']);I=d[:3]
        gains=[];proof=[]
        rev=sign(pp['01'][0])!=sign(pp['23'][0])
        sr=sign(pp['23'][0]) if rev else 0
        for j,x in enumerate(scores):
            gaps=[x[v]-x[u] for u,v in zip(order,order[1:])]
            same([I[j]],[math.fsum(k*r for k,r in zip(co,gaps))])
            if j==0:continue
            H=d[5+2*j]-d[5];C1=d[6+2*j]-d[6]
            O=I[j]-I[0]-H-C1
            same([O],[d[1]-d[0]-(d[7]-d[5])-(d[8]-d[6])])
            gains.append([H,C1,O])
            steer_gap=2e-10-sr*I[j] if rev else 0.
            rank_gap=weight*1e-10-sigma*I[j] if sigma else 0.
            proof.append([steer_gap,rank_gap])
        m=diff(pairs[block+':01']['motion'],pairs[block+':23']['motion'])
        same(m[:9],triplet(w['inter'][block]))
        blocks[block]=dict(arms=names,order=order,coeff=co,orientation=[sr,sigma],interaction=I,
                           errors=gains,deficit=proof,motion=m)
    assert len(blocks)==143 and len(pairs)==286
    assert {k:v['arms'] for k,v in blocks.items()}==load(out/'CHECK.json')['blocks']
    finish(out,'INDEPENDENT','SCALAR_CERTIFICATES',read_main=False,
           findings=dict(arms=arms,pairs=pairs,blocks=blocks))
if __name__=='__main__':run()

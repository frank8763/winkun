"""Independent scalar transfer. Neither scores nor target labels enter the forecast."""
from t1168_io import *
from t1098_precheck import cold_features
import gzip, math, itertools, cmath
from collections import defaultdict

def horizon(f):
    for j in range(1,401):
        h=j/500
        for k in (4,10):
            x,y,dx,v=f[k:k+4]
            z=complex(abs(x+dx*h),y-v*h)
            for left,right,edge in ((0.,.43,.27),(.18,.42,.305)):
                closest=complex(min(right,max(left,z.real)),min(z.imag,edge))
                if abs(z-closest)<=.22:return j
    return 400

def path(p):
    pts=[]
    with gzip.open(p/'ticks.jsonl.gz') as f:
        for j,b in enumerate(f,1):
            if j<500:continue
            t=json.loads(b)
            assert j==t['step']
            x,y,_,w,a,b,c=t['qpos'][:7]
            if j==500:
                origin=complex(x,y)
                inv=cmath.exp(-1j*math.atan2(2*(w*c+a*b),1-2*(b*b+c*c)))
            pts.append((complex(x,y)-origin)*inv)
    assert j==900 and len(pts)==401
    return pts

def run():
    out=start('INDEPENDENT')
    obs={}; bank=defaultdict(list); tracks={}; groups=defaultdict(dict); bound=0.
    for i,p in enumerate(sorted((C/'physical').glob('slot*/T1097*-B*'))):
        if i%24==0:health()
        with (p/'decisions.jsonl').open() as fh:seq=[json.loads(next(fh)) for _ in range(6)]
        assert [x['k'] for x in seq]==list(range(6))
        frames=[x['frame']['packet'] for x in seq]
        g=complex(*frames[-1][51:53])*10.
        assert abs(g)<20 and abs(abs(g)-frames[-1][48]*10)<2e-6
        command=tuple(seq[-1]['command']['a'])
        key,ix=p.name.split('-B')
        row,col=divmod(int(ix)-1000,22)
        block=key+':'+str((row//2)*11+col//2)
        groups[block][(row%2)*2+col%2]=p.name
        obs[p.name]=(key.split('-V')[0],command,horizon(cold_features(frames)),g)
        if key.endswith('V0'):
            bank[command].append(p.name)
            v=path(p)
            bound=max(bound,max(abs(y-x) for x,y in zip(v,v[1:])))
            tracks[p.name]=v
    assert len(tracks)==352 and bound<.02 and len(bank)==176 and len(obs)==572
    pred={}
    for n,(family,action,h,g) in obs.items():
        other,=[k for k in bank[action] if obs[k][0]!=family]
        values=[abs(g-v) for v in tracks[other][:h+1]]
        rewards=[80*min(.02,max(-.02,x-y)) for x,y in zip(values,values[1:])]
        pred[n]=[other,h,math.fsum(rewards),math.fsum(rewards[:100])]
    sealed=out/'COLD_FORECAST.json'
    ctl.put(sealed,dict(pred=pred,bound=bound))
    seal=sha(sealed)
    health()
    ev=load(R/'t1170_steer_boundary/INDEPENDENT.json')['findings']
    prior=load(R/'t1169_frozen_transfer/INDEPENDENT.json')['findings']['pairs']
    pairs={}
    def sgn(x):return int(x>1e-10)-int(x< -1e-10)
    for key,v in groups.items():
        assert len(v)==4 and len({pred[k][1] for k in v.values()})==1
        for i,j in itertools.combinations(range(4),2):
            ka,kb=v[i],v[j]
            k=key+':'+str(i)+str(j)
            a,b=[ev['arms'][n] for n in [ka,kb]]
            assert tuple(a[0])==obs[ka][1] and tuple(b[0])==obs[kb][1]
            real=b[5]-a[5]
            dif=[y-x for x,y in zip(a[7],b[7])]
            old=math.fsum(dif)
            P=b[6][0]-a[6][0]
            newP=pred[kb][2]-pred[ka][2]
            q=math.fsum([newP]+dif[1:])
            signs=list(map(sgn,[real,old,q,P,dif[0],newP]))
            assert prior[k]==signs[:2]
            split=[]
            if k in ev['pairs']:
                arm,_,m,_=ev['pairs'][k]
                assert arm==[ka,kb]
                dh=pred[kb][3]-pred[ka][3]
                split=[m[0][0],dh,m[1][0]+m[2][0],newP-dh]
            pairs[k]=[[ka,kb],[a[4],b[4]],signs,[real,old,q,P,dif[0],newP],split]
    assert len(pairs)==858 and sha(sealed)==seal
    finish(out,'INDEPENDENT','COLD_PAIRED_TRANSFER',read_main=False,forecast=seal,
        findings=dict(pred=pred,bound=bound,pairs=pairs))
if __name__=='__main__':run()

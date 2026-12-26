"""Independent exact box geometry and integer indexing. TRAIN only."""
from t1168_io import *
import math,struct,itertools,hashlib
from fractions import Fraction as F
def pack(x):return struct.unpack('!f',struct.pack('!f',float(x)))[0]
def run():
    out=start('INDEPENDENT')
    fs=sorted(load(R/'t1097_returns/split_manifest.json')['TRAIN'])
    assert len(fs)==32 and all(int(hashlib.sha256(('T1091-R1-layout-split-v1|'+n).encode()).hexdigest(),16)%100<60 for n in fs)
    tr=load(R/'t1168_real_support/INDEPENDENT.json')['findings']
    old=list(read('TRAIN'))
    hist={x['start_id']:x['observation_hash'] for x in old if x['decision_index']==5 and x['start_id'].endswith('V0')}
    seen={(x['observation_hash'],*x['action_normalized']) for x in old}
    seen.update((v[0],*v[1]) for v in tr['rows'].values())
    assert len(seen)==4266 and len(hist)==32
    xy=[(fs.index(f)%2,F(x),F(y)) for f,k,x,y in tr['old']+tr['new'] if k==5]
    actual=set(xy)
    assert len(xy)==756
    h,w=F(17,200),F(24,275)
    eps=F(1,2**24)
    limit=F(11,200)**2
    X=[F(2,25)+i*h for i in range(9)]
    Y=[F(-24,25)+j*w for j in range(23)]
    core={}
    for i,j in itertools.product(range(8),range(22)):
        if j==0:health()
        a,b=pack(X[i]+h/2),pack(Y[j]+w/2)
        assert all((m,F(a),F(b)) in actual for m in [0,1])
        ax=[(abs(X[i]+h*k/8-F(a))+eps)**2 for k in range(9)]
        by=[(abs(Y[j]+w*k/8-F(b))+eps)**2 for k in range(9)]
        far=max(max(ax[k:k+2])+max(by[l:l+2]) for k in range(8) for l in range(8) if k not in (0,7) or l not in (0,7))
        assert far<limit
        core[str(22*i+j)]=math.sqrt(far)
    table={}
    for v,(x,y) in enumerate(itertools.product(X,Y)):
        if v%20==0:health()
        a=[pack(x),pack(y)]
        x0=max(X[0],x-h/8)-eps; x1=min(X[-1],x+h/8)+eps
        y0=max(Y[0],y-w/8)-eps; y1=min(Y[-1],y+w/8)+eps
        def bound(u,v):return max((x0-u)**2,(x1-u)**2)+max((y0-v)**2,(y1-v)**2)
        previous=[min(bound(u,z) for side,u,z in actual if side==m) for m in (0,1)]
        after=bound(*map(F,a))
        assert after<limit
        starts=[]
        for mirror,d in enumerate(previous):
            if d<=limit:continue
            name=fs[2*(v%16)+mirror]+'-V0'
            key=(hist[name],*a)
            assert key not in seen
            seen.add(key)
            starts.append(name)
        table[str(1000+v)]=dict(a=a,starts=starts,old=list(map(math.sqrt,previous)),vertex=math.sqrt(after))
    finish(out,'INDEPENDENT','COLD_CERTIFICATE',read_main=False,findings=dict(table=table,hist=hist,core=core))
if __name__=='__main__':run()

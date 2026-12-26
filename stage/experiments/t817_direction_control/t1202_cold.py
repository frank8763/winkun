"""Scalar CPU reconstruction and independent arithmetic. No training or main-route import."""
from t1202_control import *
from t1176_cold_continued import measure,gap
from statistics import fmean,pstdev
def basis(z):
    ids,(d,s),v,(f,b),g=z
    u=(1+d)**2/4
    return v+[d,s,u,u*s,u*s*s,u*(v[3]+v[4])/2,math.copysign(s,f[1]) if s>=0 else -math.copysign(-s,f[1]),
              f[3]*b[3],abs(f[1]+.6*f[3])+abs(b[1]+.6*b[3])-1.05,(g[0]-g[1])/1000]+f+b
def train():
    src=panel(True,False)
    y=labels('TRAIN')
    assert src.keys()==y.keys()
    keys=[];groups=collections.defaultdict(list);full=[]
    for k in sorted(src):
        assert src[k][:2]==y[k][:2]
        if y[k][3]=='censored':continue
        if y[k][2]==300:
            full.append(len(keys))
            if k.endswith(':5'):groups[src[k][0][0]].append(len(keys))
        keys.append(k)
    pairs=sorted([list(t) for g in groups.values() for t in itertools.combinations(g,2)])
    X=[basis(src[k]) for k in keys]
    assert len(keys)==1522 and len(full)==709 and len(pairs) in range(1,2593) and len(X[0])==27
    return dict(keys=keys,full=full,pairs=pairs,mean=[fmean(v) for v in zip(*X)],
                scale=[max(.005,pstdev(v)) for v in zip(*X)],x=X)
def soft(z):return max(0.,z)+math.log1p(math.exp(-abs(z)))
def dot(x,w):return math.fsum(a*b for a,b in zip(x,w,strict=True))
def predict(z,m):
    x=[min(6,max(-6,(v-a)/b)) for v,a,b in zip(basis(z),m['mean'],m['scale'],strict=True)]
    h=[math.tanh(dot(x,w)+v) for w,v in zip(m['w'],m['b'],strict=True)]
    o=[dot(h,w)+v for w,v in zip(m['out'],m['bias'],strict=True)]
    mu=[z[4][j]+o[j] for j in (0,1)]
    sd=[1+50*soft(v) for v in o[2:]]
    logits=[-v*math.sqrt(3)/max(.05,abs(r[3])) for v,r in zip(mu,z[3],strict=True)]
    p=math.exp(-soft(-max(logits)))
    cls=0 if p<.5 else 1 if logits[0]>=logits[1] else 2
    return [*z[:2],mu,sd,p,cls,max(logits),z[4]]
def loss(m):
    z=panel(True,False);y=labels('TRAIN');d=result('COLD_TRAIN')
    pred=[predict(z[k],m) for k in d['keys']]
    bce=fmean(soft(-v[6] if y[k][3]!='none' else v[6]) for k,v in zip(d['keys'],pred,strict=True))
    hub=[];nll=[];rank=[]
    c=[y[k][4] for k in d['keys']]
    for i in d['full']:
        for j in (0,1):
            diff=abs(pred[i][2][j]-c[i][j])/50
            sigma=pred[i][3][j]/50
            hub.append(diff**2/2 if diff<1 else diff-.5)
            nll.append(math.log(sigma)+.5*(diff/sigma)**2)
    for a,b in d['pairs']:
        for j in (0,1):
            delta=c[a][j]-c[b][j]
            rank.append(max(0.,.02-((delta>0)-(delta<0))*(pred[a][2][j]-pred[b][2][j])/50))
    return [fmean(hub),fmean(nll),fmean(rank),bce]
def forecast(cal):
    m=result('FIT')['model']
    ans={}
    for k,ids,a,h in inputs('CALIBRATION' if cal else 'DEVELOPMENT'):
        mv=measure(h)
        assert len(mv)==2,k
        g=[1000*gap(complex(x+.6*vx-.598*h[5,53],y+.6*vy)) for x,y,vx,vy in mv]
        ans[k]=predict([ids,a,list(h[5,53:56])+list(h[5,113:119]),mv,g],m)
    assert len(ans)==(1386 if cal else 837)
    if cal:return dict(cal=ans,loss=loss(m))
    return dict(dev=ans,grid={k:predict(z,m) for k,z in panel(True,True).items()})
def calibrate():
    rows=result('COLD_CAL')['cal'];lab=labels('CALIBRATION')
    assert rows.keys()==lab.keys()
    groups=collections.defaultdict(list);n=0
    for k,z in rows.items():
        assert z[:2]==lab[k][:2]
        if lab[k][2]!=300:continue
        n+=1
        groups[k.split('-V')[0]].extend((z[2][i]-lab[k][4][i])/z[3][i] for i in (0,1))
    vals={f:max(seq) for f,seq in groups.items()}
    rank=math.ceil(.95*(len(vals)+1))
    assert len(vals)==rank==20 and n==442
    return dict(n=n,rank=rank,maxima=vals,q=max(0.,sorted(vals.values())[rank-1]))
def score(tag,pr,q):
    truth=dict(observations(True,tag,pr))
    full=sorted(k for k,v in truth.items() if v[0]==300)
    known=sorted(k for k,v in truth.items() if v[1]!='censored')
    early=[k for k in known if truth[k][5]]
    model=load(OLDMODEL)
    def events(rows,base):
        if not rows:return None
        cm=[[0]*3 for i in range(3)];old=[[0]*3 for i in range(3)]
        bs=[];bo=[];bc=[];bins=[0.]*10;errors={};newfalse=[];dis=0
        for k in rows:
            t=truth[k];c=['none','front','rear'].index(t[1]);v=pr[k]
            p,a=v[4:6];o=1-t[4][0];b=0 if o<.5 else 2 if t[4][2]>t[4][1] else 1
            cm[c][a]+=1;old[c][b]+=1
            y=int(c!=0)
            if a!=c:errors[k]=[c,b,a,v[2][1],p]
            if c==0 and b==0 and a>0:newfalse.append(k)
            bins[min(9,int(10*p))]+=p-y
            dis+=int((min(v[2])<=0)!=(a>0))
            bs.append((p-y)**2);bo.append((o-y)**2);bc.append((base-y)**2)
        return dict(n=len(rows),matrix=cm,old=old,brier=fmean(bs),constant=fmean(bc),previous=fmean(bo),
                    ece=sum(map(abs,bins))/len(rows),errors=errors,newfalse=newfalse,disagree=dis)
    fam=collections.defaultdict(lambda:[0,0]);fp=[];perm=0;safe=0;hits=0
    for k in full:
        v=pr[k];c=truth[k][2];b=[m-q*s for m,s in zip(v[2],v[3])]
        ok=all(a>=z for a,z in zip(c,b));hits+=int(ok)
        item=fam[k.split('-V')[0]];item[0]+=ok;item[1]+=1
        safe+=int(min(c)>=50);perm+=int(min(b)>=50)
        if min(b)>=50 and min(c)<50:fp.append(k)
    def err(new):
        dif=[[abs((pr[k][2] if new else truth[k][3])[j]-truth[k][2][j]) for k in full] for j in (0,1)]
        return [[math.sqrt(fmean(z*z for z in v)),fmean(v)] for v in [*dif,dif[0]+dif[1]]]
    n=len(full);z=1.959963984540054;r=hits/n
    w=(r+z*z/(2*n)-z*math.sqrt(r*(1-r)/n+z*z/(4*n*n)))/(1+z*z/n)
    return dict(total=len(pr),full=events(full,model['full_rate']),known=events(known,model['known_rate']),
                pre50=events(early,model['known_rate']),early=events([k for k in known if truth[k][0]<300],model['known_rate']),
                censored=len(pr)-len(known),errors_mm=err(True),direct_mm=err(False),covered=hits,
                wilson=w,coverage=r,families=dict(fam),false_permit=fp,permit=perm,safe=safe)
if __name__=='__main__':
    role=os.environ['STAGE_ROLE'];start(role)
    if role=='COLD_TRAIN':payload=train()
    elif role=='COLD_CAL':payload=forecast(True)
    elif role=='COLD_EVAL':payload=forecast(False)
    elif role=='INDEPENDENT':
        q=result('Q95')['q'];payload={tag:score(tag,p,q) for tag,p in result('COLD_EVAL').items()}
    else:raise ValueError(role)
    done(role,payload)

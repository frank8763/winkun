"""Label-side scalar reconstruction, including independent matched-time differences."""
from t1188_io import *
import gzip,math,cmath
def pose(q):
    w,x,y,z=q[3:7]
    t=math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
    return complex(*q[:2]),cmath.rect(1,t)
def tab(rows,index):
    records=[r[index] for r in rows]
    def sign(a):return int(a>1e-10)-int(a< -1e-10)
    def errs(v):
        return [math.fsum(map(abs,v))/len(v),math.sqrt(math.fsum(x*x for x in v)/len(v))]
    axes=[]
    for i in range(3):
        x=[r[i] for r in records];y=[r[i+3] for r in records]
        z=[a-b for a,b in zip(x,y)]
        change=[sign(abs(a)-abs(b)) for a,b in zip(x,z)]
        axes.append(dict(base=errs(x),new=errs(z),movable=sum(sign(b)!=0 for b in y),
               eligible=sum(sign(a)!=0 for a in x),hit=sum(sign(a)==sign(b)!=0 for a,b in zip(x,y)),
               changes=[change.count(j) for j in (1,-1,0)]))
    return dict(n=len(rows),axes=axes)
def run():
    out=start('INDEPENDENT')
    assert not (out/'MAIN_START.json').exists()
    pred,meta=inputs(out,'COLD')
    ref=load(OLD/'INDEPENDENT.json')['findings']
    ns=sorted(meta[0]);path={f.parent.name:f for f in (C/'physical').glob('slot*/*/ticks.jsonl.gz')}
    assert ns==sorted(path)==sorted(ref['arms'])
    count=decoded=0;states={};length={}
    for i,n in enumerate(ns):
        if i%64==0:health()
        with gzip.open(path[n]) as file:
            raw=[]
            for t,line in enumerate(file,1):
                if 500<=t<=700:
                    x=json.loads(line);decoded+=1
                    assert x['step']==t
                    if t>500:assert meta[int(t>600)][n][1]==x['entered']
                    raw.append(pose(x['qpos']))
        count+=t
        assert t-600==ref['arms'][n]['steps']>0
        assert ref['arms'][n]['hist']==meta[0][n][0][0]
        length[n]=t
        for h,base in enumerate([0,100]):
            z,r=raw[base];arr=[[0.]*6]
            for j,(pt,rot) in enumerate(raw[base+1:base+101]):
                p=pred[h][i,j].tolist()
                relative=(pt-z)/r
                diff=cmath.phase(rot/r*cmath.rect(1.,-p[2]))
                arr.append([relative.real-p[0],relative.imag-p[1],diff]+p[3:])
            states[h,n]=arr
        old=ref['arms'][n]['motion'][1][0][8:11]
        assert max(abs(a+b) for a,b in zip(old,states[1,n][-1][:3],strict=True))<=1e-9
    assert count==482808
    membership={'arms':{n:[n] for n in ns},'pairs':{k:v[0] for k,v in ref['pairs'].items()},
                'inter':{k:ref['pairs'][k+':01'][0]+ref['pairs'][k+':23'][0] for k in ref['inter']}}
    records={};stats={}
    for h in range(2):
        k=str(5+h);records[k]={};stats[k]={}
        for kind,members in membership.items():
            group={}
            for key,names in members.items():
                m=min(len(states[h,n])-1 for n in names)
                weights={1:[1],2:[-1,1],4:[1,-1,-1,1]}[len(names)]
                def combine(j):
                    return [math.fsum(w*states[h,n][j][axis] for w,n in zip(weights,names)) for axis in range(6)]
                group[key]=[m,combine(m),combine(m-1)]
            records[k][kind]=group
            rows=list(group.values())
            stats[k][kind]=dict(end=tab(rows,1),prior=tab(rows,2),full=tab([r for r in rows if r[0]==100],1))
    finish(out,'INDEPENDENT','SCALAR_SCORE',read_main=False,physics=0,policy_queries=0,
           findings=dict(records=records,stats=stats,members=membership,lines=count,decoded=decoded))
if __name__=='__main__':run()

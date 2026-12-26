"""First scoring route. Complex body coordinates and direct sums on common prefixes."""
from t1192s_io import *
import math,gzip,cmath
def segments(err,estimate):
    out={};T=len(err)
    for key,i,j in [('H',0,100),('E',100,200),('M',200,300),('N',300,400),('late',200,400),('C',100,400)]:
        count=min(j,T)-i
        if count<=0:out[key]=None;continue
        raw=math.fsum(err[i:j]);pred=math.fsum(estimate[i:j])
        out[key]=[count,raw,pred,raw-pred]
    return out
def check(a,b):
    assert len(a)==len(b) and all(abs(x-y)<=1e-9 for x,y in zip(a,b)),(a,b)
def main():
    out=start('INDEPENDENT')
    ns,data,z,score,files=scoring(out,'INDEPENDENT')
    arms={};bank={};scanned=used=0
    for i,n in enumerate(ns):
        if i%48==0:health()
        raw=[];g=[];r=[]
        with gzip.open(files[n]) as fp:
            for j,line in enumerate(fp,1):
                if j<500:continue
                row=json.loads(line);assert row['step']==j
                q=row['qpos'];w,x,y,k=q[3:7]
                pos=complex(*q[:2])
                if j>500:
                    raw.append(((pos-last)/vec).real)
                    g.append(row['terms'][0]);r.append(row['reward'])
                last=pos;vec=cmath.rect(1.,math.atan2(2*(w*k+x*y),1-2*(y*y+k*k)))
        T=len(raw);assert 100<T<=400 and j==T+500==score['rows'][n][0] and row['status']!='running'
        scanned+=j;used+=T+1
        v=z[i,:T,0]-raw;e=z[i,:T,1]
        bank[n]=(v,e)
        arms[n]=dict(T=T,L=data[n]['stop'],fold=data[n]['fold'],actual=[math.fsum(g[:100]),math.fsum(g[100:]),math.fsum(r)],
                     motion=segments(v,e))
    pairs={}
    for key,(names,values,ten,split,truth) in score['pairs'].items():
        lo,hi=names;a,b=data[lo],data[hi]
        assert a['input'][0]==b['input'][0] and a['fold']==b['fold']
        H,C,y=[v-u for u,v in zip(arms[lo]['actual'],arms[hi]['actual'])]
        oldH,oldC,P=[v-u for u,v in zip(a['old'],b['old'])]
        newH,newC,R1=[v-u for u,v in zip(a['new'],b['new'])]
        d=R1-P;Q=values[7];ten0=math.fsum(ten)
        check([y,H+C,oldH,oldC,P,ten0,d,math.fsum(truth)],[values[0],values[3],*split,values[6],values[8],b['delta'][2]-a['delta'][2],y])
        coeff=[[v-u for u,v in zip(left,right)] for left,right in zip(a['coef'],b['coef'])]
        lower=math.fsum(map(min,coeff))-b['penalty']-1e-9
        upper=math.fsum(map(max,coeff))+a['penalty']+1e-9
        assert lower<=d<=upper and abs(y)>1e-10
        s=1 if y>0 else -1
        m,M=sorted([s*(Q+lower),s*(Q+upper)])
        motions=None
        if key.endswith(('01','23')):
            count=min(arms[n]['T'] for n in names)
            v,e=[h[:count]-l[:count] for l,h in zip(bank[lo],bank[hi])]
            motions=segments(v,e)
            check([H,C,oldH,oldC,y,Q,ten0],[score['segments'][key][0][k] for k in (0,1,4,5,6,8,10)])
        pairs[key]=dict(arms=names,fold=a['fold'],motion=motions,
           values=[y,Q,Q+d,ten0,ten0+d,H,C,oldH,oldC,newH,newC,d,lower,upper,s*Q,s*(Q+d),m,M])
    assert (scanned,used,len(pairs))==(482808,197380,858)
    finish(out,'INDEPENDENT','COMPLEX_PREFIX_AUDIT',read_main=False,forecast=sha(out/'COLD5.json'),
       findings=dict(arms=arms,pairs=pairs,log_rows=scanned,decoded=used))
if __name__=='__main__':main()

"""Independent CPU audit. Slices observed and predicted sequences separately, then differences."""
from t1194_sources import *
import math,gzip
def check(a,b):
    assert len(a)==len(b) and all(abs(x-y)<=1e-9 for x,y in zip(a,b)),(a,b)
def delta(a,b):
    return [float(y-x) for x,y in zip(a,b,strict=True)]
def pack(rows):
    errors=[delta(rows[0],v) for v in rows[1:]]
    for v in rows+errors:check([math.fsum(v[2:10])],[v[13]+v[14]])
    return dict(rows=rows,errors=errors,q=[math.fsum(v[:13]) for v in rows])
def difference(a,b):
    return pack([delta(x,y) for x,y in zip(a['rows'],b['rows'],strict=True)])
def run():
    out=start('INDEPENDENT')
    data,pred,files,blocks,old,score,cross,prior=labels(out,'INDEPENDENT')
    index={n:i for i,n in enumerate(sorted(data))}
    arms={};pairs={};inter={};lines=used=0
    for num,(key,ns) in enumerate(sorted(blocks.items())):
        if num%10==0:health()
        observed={};u={}
        for n in ns:
            assert n not in arms
            vals=[];archive=old['arms'][n]
            with gzip.open(files[n],'rb') as fp:
                for step,line in enumerate(fp,1):
                    if step<=500:continue
                    v=json.loads(line)
                    assert v['step']==step and abs(v['time']-step*.002)<1e-10
                    assert (v['status']=='running')==(step<archive[3])
                    assert len(v['terms'])==10 and abs(math.fsum(v['terms'])-v['reward'])<1e-10
                    assert float(v['terms'][5])==(-12. if v['contact'] else 0.)
                    if step<archive[3]:assert not v['contact']
                    vals.append(v['terms'])
            assert [v['status'],v['contact'],step,len(vals)]==archive[1:5]
            assert 100<len(vals)<=400
            lines+=step;used+=len(vals)
            sums=[float(math.fsum(x)) for x in zip(*vals,strict=True)]
            check(sums,archive[6]);check([math.fsum(sums)],[archive[5]])
            observed[n]=([v[0] for v in vals],sums)
            u[n]=min(len(vals),data[n]['stop'])
        m=min(u.values())
        lengths=[max(0,min(50,m-j)) for j in range(0,400,50)]
        assert sum(lengths)==m
        for n in ns:
            actual,ten=observed[n];T=len(actual);L=data[n]['stop'];cut=u[n]
            ref=cross['arms'][n]
            assert ref['steps'][:2]==[T-100,L-100]
            base=old['arms'][n][7]
            rest=math.fsum(ten[j] for j in (2,3,4,6,7,8,9))
            def row(v,end,non):
                f=math.fsum
                parts=[f(v[j:j+c]) for j,c in zip(range(0,400,50),lengths)]
                parts.extend((f(v[m:cut]),f(v[cut:end])))
                atT=f(v[100:T]);dt=(1 if end>=T else -1)*f(v[min(end,T):max(end,T)])
                check([f(parts)],[f(v[:end])])
                return [float(x) for x in [*parts,*non,atT,dt]]
            x=row(actual,T,[ten[1],rest,ten[5]])
            y,z=[row(v,L,base[1:4]) for v in pred[index[n]].T]
            check([sum(y[:2]),sum(x[:2]),x[13],y[13],sum(y[2:10]),y[14],x[12]],ref['totals'][:7])
            p=pack([x,y,z]);check([p['q'][0]],[old['arms'][n][5]])
            p.update(clock=[T,L,cut,m,cut-m,T-cut,L-cut],coverage=lengths,event=ref['event'],ten=ten,fold=data[n]['fold'])
            arms[n]=p
        for j in (0,2):
            k=key+':'+str(j)+str(j+1)
            a,b=ns[j:j+2];v=difference(arms[a],arms[b])
            ref=score['pairs'][k];rec=prior['pairs'][k]
            assert [a,b]==ref[0]==rec['arms']
            check(delta(arms[a]['ten'],arms[b]['ten']),ref[4])
            check(v['q'][:2],[ref[1][0],ref[1][7]])
            check(v['q'],rec['q'])
            check([sum(s) for r in v['rows'] for s in (r[:2],r[2:10])],rec['progress'])
            check(v['errors'][0][13:15],cross['pairs'][k]['values'][5:7])
            pairs[k]=v
        v=difference(pairs[key+':01'],pairs[key+':23'])
        record=prior['blocks'][key]
        assert ns==record['arms']
        check(v['q'],record['interaction'])
        check(v['errors'][0][13:15],cross['inter'][key][5:7])
        for e,hco in zip(v['errors'],record['errors'],strict=True):
            check([math.fsum(e[:2]),math.fsum(e[2:10]),math.fsum(e[10:13])],hco)
        v.update(arms=ns,m=m,orientation=record['orientation'][0])
        inter[key]=v
    assert (lines,used,len(arms),len(pairs),len(inter))==(482808,196808,572,286,143)
    finish(out,'INDEPENDENT','SCALAR_COMMON_CLOCK',read_main=False,findings=dict(arms=arms,pairs=pairs,
           blocks=inter,decoded=used,log_rows=lines))
if __name__=='__main__':run()

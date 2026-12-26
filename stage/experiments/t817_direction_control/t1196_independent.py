"""Cold post-seal scoring. Armwise sums and high-minus-low comparisons in scalar arithmetic."""
from t1196_sources import *
def close(a,b):
    assert len(a)==len(b) and all(abs(x-y)<=1e-9 for x,y in zip(a,b)),(a,b)
def diff(a,b):return [float(v-u) for u,v in zip(a,b,strict=True)]
def view(ten,w,prior):
    actual=[ten[j] for j in (2,3,4,6,7,8,9)]
    P,A,B=ten[0],ten[1],ten[5]
    truth=[P,A,math.fsum(actual),B]
    p,h,r,s,b,c=w[:6];q=w[6:10];pred=w[10:]
    close(truth,prior['truth'])
    close([math.fsum(ten),q[0],p,h,r,b],[prior['G'],prior['q'][3],*[prior['terms'][i] for i in (0,2,3,5)]])
    close(q,[math.fsum([p,h,i,j]) for j in (b,c) for i in (r,s)])
    exact=[math.fsum([P,h,i,j]) for j in (b,c) for i in (r,s)]
    close(exact,[z-p+P for z in q])
    close([exact[0],s],[prior['exactP'][3],math.fsum(pred)])
    error=diff(actual,pred)
    close([math.fsum(error)+h-A+c-B],[exact[3]-math.fsum(ten)])
    return dict(truth=truth,G=math.fsum(ten),terms=w[:6],q=q,exactP=exact,actual=actual,pred=pred,errors=error)
def run():
    out=start('INDEPENDENT')
    f,blocks,clock,prior=labels(out,'INDEPENDENT')
    arms={};pairs={};inter={}
    for n,v in f['arms'].items():
        ref=clock['arms'][n];a=ref['ten'];T,L=ref['clock'][:2]
        old=prior['arms'][n]
        assert T==old['T'] and v['L']==L and ref['event']==old['event']
        assert a[5]==(0. if ref['event']=='none' else -12.)
        assert v['event']==old['forecast_event'] and v['step']==old['forecast_first']
        arm=view(a,v['terms']+v['scores']+v['parts'],old)
        first=0 if ref['event']=='none' else T
        assert first or T==400
        arm.update(T=T,L=L,event=ref['event'],actual_first=first,forecast_first=v['step'],forecast_event=v['event'],
             observable=v['event'] if v['step']<=T else 'none',fold=v['fold'])
        arms[n]=arm
    for k,ns in blocks.items():
        both={}
        for i,j in itertools.combinations(range(4),2):
            key=k+':'+str(i)+str(j)
            lo,hi=ns[i],ns[j]
            d=diff(clock['arms'][lo]['ten'],clock['arms'][hi]['ten'])
            both[key[-2:]]=d
            row=view(d,f['pairs'][key],prior['pairs'][key])
            close(row['q'],diff(arms[lo]['q'],arms[hi]['q']))
            close(row['errors'],diff(arms[lo]['errors'],arms[hi]['errors']))
            pairs[key]=row
        u=view(diff(both['01'],both['23']),f['inter'][k],prior['inter'][k])
        close(u['q'],diff(pairs[k+':01']['q'],pairs[k+':23']['q']))
        inter[k]=u
    assert (len(arms),len(pairs),len(inter))==(572,858,143)
    finish(out,'INDEPENDENT','COLD_SEVEN_TERMS_AUDIT',read_main=False,gate=sha(out/'CHECK.json'),
           findings=dict(arms=arms,pairs=pairs,inter=inter))
if __name__=='__main__':run()

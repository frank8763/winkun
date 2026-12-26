"""Independent scalar scoring after the two prediction seals."""
from t1199_sources import *
def series(q,y,actual,base):
    # Compare G, frozen value, forecast and posthoc substitute at every level.
    assert abs(q[4]-base[1])<1e-9 and abs(y-base[0])<1e-9
    assert abs(sum(actual)-y)<1e-9
    assert abs(sum(q[:4])-q[4])<1e-9 and abs(sum(q[5:9])-q[9])<1e-9
    assert abs(q[2]-q[7])<1e-9
    assert abs(y-q[4]+sum(base[2:]))<1e-9
    return dict(G=float(y),truth=actual,old=q[:5],new=q[5:],post=[q[4]-q[0]+actual[0],q[9]-q[5]+actual[0]])
def run():
    out=start('INDEPENDENT')
    f,z,blocks,prev,actual=evidence(out,'INDEPENDENT')
    rows={}
    for i,n in enumerate(f['order']):
        v=prev['arms'][n];r=f['arms'][n];u=actual['arms'][n]
        T=v['T'];assert T==u['T'] and v['L']==r['L'] and v['event']==u['event']
        assert r['before'][:2]==[u['forecast_event'],u['forecast_first']]
        beats=[]
        for j,w in enumerate(v['beats']):
            a=100*j;b=min(T-1,a+100)
            assert a<b
            D=w[1]-w[0];Y=w[4];S=w[3]-w[2]
            assert abs(D-.54*Y-S)<1e-9
            d=z[i,b]-z[i,a]
            if j<2:assert max(abs(d[:8]))==0.
            fields={}
            for k,old,vec in [('D',D,d[0:8:2]),('yaw',Y,d[1:8:2]),('slip',S,d[:8:2]-.54*d[1:8:2])]:
                adjusted=old+vec[3]
                lo,hi=[old+x-vec[2] for x in (min(vec[:3]),max(vec[:3]))]
                assert lo-1e-9<=adjusted<=hi+1e-9
                fields[k]=[float(x) for x in [old,-vec[3],adjusted,lo,hi,max(0.,lo,-hi)]]
            beats.append(dict(count=b-a,roll=w[5],pitch=w[6],**fields))
        rows[n]=dict(T=T,event=v['event'],target=u['actual_first'],fold=v['fold'],history=r['input'][0],
            before=r['before'],after=r['after'],beats=beats)
    def delta(lo,hi):return [b-a for a,b in zip(lo,hi,strict=True)]
    pairs={};inter={}
    for k,ns in blocks.items():
        for i,j in itertools.combinations(range(4),2):
            key=k+':'+str(i)+str(j)
            u,v=[actual['arms'][ns[h]] for h in (i,j)]
            pairs[key]=series(f['pairs'][key],v['G']-u['G'],delta(u['truth'],v['truth']),prev['pairs'][key])
        u,v=[pairs[k+':'+side] for side in ('01','23')]
        inter[k]=series(f['inter'][k],v['G']-u['G'],delta(u['truth'],v['truth']),prev['inter'][k])
    pos=[k for k,r in rows.items() if r['T']==400 and r['event']=='rear']
    neg=[k for k,r in rows.items() if r['event']=='none']
    assert len(pos)==5 and len(neg)==379
    rank={}
    for idx,key in [(2,'last'),(3,'minimum')]:
        rank[key]={}
        for which in ['before','after']:
            bad={}
            for p in pos:
                for n in neg:
                    score=rows[p][which][idx]-rows[n][which][idx]
                    if score>=-1e-10:bad[p+'|'+n]=score
            rank[key][which]=dict(bad=bad,ties=sum(abs(v)<=1e-10 for v in bad.values()),total=len(pos)*len(neg))
    done(out,'INDEPENDENT',rows,pairs,inter,rank)
if __name__=='__main__':run()

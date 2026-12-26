"""Cold scoring from independent, previously verified arm receipts. No main score access."""
from t1195s_sources import *
def close(a,b):
    assert len(a)==len(b) and all(abs(x-y)<=1e-9 for x,y in zip(a,b)),(a,b)
def diff(a,b):return [float(v-u) for u,v in zip(a,b,strict=True)]
def view(truth,w):
    P,A,R0,B=truth
    p,a,h,r,b,c=w[:6]
    q=w[6:]
    close(q,[math.fsum([p,i,r,j]) for j in (b,c) for i in (a,h)])
    exact=[math.fsum([P,i,r,j]) for j in (b,c) for i in (a,h)]
    close(exact,[z-p+P for z in q])
    return dict(truth=truth,G=math.fsum(truth),terms=w[:6],q=q,exactP=exact)
def run():
    out=start('INDEPENDENT')
    f,blocks,clock,wheel,equal=labels(out,'INDEPENDENT')
    arms={};pairs={};inter={}
    for n,v in f['arms'].items():
        ref=clock['arms'][n];a=ref['ten'];T,L=ref['clock'][:2]
        assert wheel['rows'][n][:2]==[500+T,ref['event']] and v['L']==L
        assert equal['arms'][n]['T']==T and equal['arms'][n]['L']==L
        real=[a[0],a[1],math.fsum(a[i] for i in (2,3,4,6,7,8,9)),a[5]]
        assert real[-1]==(0. if ref['event']=='none' else -12.)
        truth=math.fsum(a)
        close([truth],[equal['arms'][n]['actual'][2]])
        close([*real],[math.fsum(ref['rows'][0][:10]),*ref['rows'][0][10:13]])
        close([v['terms'][i] for i in [0,1,3,4]],[math.fsum(ref['rows'][2][:10]),*ref['rows'][2][10:13]])
        arm=view(real,v['terms']+v['scores'])
        first=0 if ref['event']=='none' else T
        assert first or T==400
        arm.update(T=T,event=ref['event'],actual_first=first,forecast_first=v['step'],forecast_event=v['event'],
             observable=v['event'] if v['step']<=T else 'none',fold=v['fold'])
        arms[n]=arm
    for k,ns in blocks.items():
        for i,j in itertools.combinations(range(4),2):
            key=k+':'+str(i)+str(j)
            lo,hi=ns[i],ns[j];x,y=arms[lo],arms[hi]
            a=equal['pairs'][key];w=wheel['pairs'][key]
            assert a['arms']==w[0]==[lo,hi]
            close(diff(clock['arms'][lo]['ten'],clock['arms'][hi]['ten']),w[4])
            t=diff(x['truth'],y['truth']);u=f['pairs'][key]
            r=view(t,u)
            close([r['G'],r['q'][0]], [a['values'][0],a['values'][2]])
            close([r['G']],[w[1][0]])
            if (i,j) in [(0,1),(2,3)]:
                z=clock['pairs'][key]
                close([r['G'],r['q'][0],r['exactP'][0]],[z['q'][0],z['q'][2],z['q'][2]-sum(z['errors'][1][:10])])
            pairs[key]=r
        low,high=pairs[k+':01'],pairs[k+':23']
        u=view(diff(low['truth'],high['truth']),f['inter'][k])
        close(u['q'],diff(low['q'],high['q']))
        close([u['G'],u['q'][0]],[clock['blocks'][k]['q'][v] for v in [0,2]])
        inter[k]=u
    assert (len(arms),len(pairs),len(inter))==(572,858,143)
    finish(out,'INDEPENDENT','COLD_FACTORIAL_AUDIT',read_main=False,gate=sha(out/'CHECK.json'),
           findings=dict(arms=arms,pairs=pairs,inter=inter))
if __name__=='__main__':run()

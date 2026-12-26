"""Read sealed CPU forecasts after CHECK. Direct subtractions and permutation margins."""
from t1200_sources import *
def diff(a,b):
    return [diff(u,v) for u,v in zip(a,b,strict=True)] if isinstance(a,list) else b-a
def contrast(a,b,ref):
    r={k:diff(a[k],b[k]) for k in ('old','new','phi','values','received_B')}
    assert r['received_B']==ref['truth'][3]
    for j,x in enumerate(r['values']):
        edges=[[] for _ in range(3)]
        for order in itertools.permutations([1,2,4]):
            m=0
            for bit in order:
                edges[bit.bit_length()-1].append(x[m+bit]-x[m]);m+=bit
        assert all(abs(math.fsum(e)/6-p)<1e-9 for e,p in zip(edges,r['phi'][j],strict=True))
        assert abs(math.fsum(r['phi'][j])-x[-1]+x[0])<=1e-9
        r.setdefault('lo',[]).append([min(e) for e in edges])
        r.setdefault('hi',[]).append([max(e) for e in edges])
    for tag,m in [('old',0),('new',7)]:
        assert max(map(abs,diff(r[tag],ref[tag])))<=1e-9
        assert r['values'][4][m]==r[tag][3] and abs(math.fsum(r[tag][:4])-r[tag][4])<=1e-9
    d=diff(r['old'],r['new'])
    assert d[2]==0. and abs(math.fsum(d[:2]+r['phi'][4])-d[4])<=1e-9
    assert abs(math.fsum(ref['truth'])-ref['G'])<=1e-9
    r.update(G=ref['G'],truth=ref['truth'],post=ref['post'],change=d[:2]+r['phi'][4])
    return r
def run():
    out=start('INDEPENDENT')
    f,raw,old,new,blocks,y=evidence(out,'INDEPENDENT')
    arms={};pairs={};inter={}
    for i,n in enumerate(f['order']):
        a=y['arms'][n];x=f['arms'][n];t=a['T']-1
        assert 0<=t<400 and x['history']==a['history'] and x['fold']==a['fold']
        assert a['target']==(0 if a['event']=='none' else t+1)
        for j,side in [(0,'before'),(7,'after')]:
            assert x['event'][j]==a[side][:2]
            assert max(abs(x['values'][k][j]-a[side][idx]) for k,idx in [(1,2),(3,3)])<=1e-9
        at=[];bound=[]
        for role in [0,1]:
            startgap=float(old[i,t,role])
            row=[startgap]*8 if t<200 else [startgap]+raw[i,t-200,role,:6].tolist()+[float(new[i,t,role])]
            cap=startgap-1e-9 if t<200 else float(raw[i,t-200,role,6])
            assert x['lower'][role]<=cap<=min(row)
            if t==399:assert row==x['values'][role] and cap==x['tail'][role]
            at.append(row);bound.append(cap)
        arms[n]=dict(x,T=t+1,actual=a['event'],target=a['target'],at=at,bound=bound,
            received_B=-12. if a['event']!='none' else 0.)
    for k,ns in blocks.items():
        for i,j in itertools.combinations(range(4),2):
            name=k+':'+str(i)+str(j)
            pairs[name]=contrast(arms[ns[i]],arms[ns[j]],y['pairs'][name])
        inter[k]=contrast(pairs[k+':01'],pairs[k+':23'],y['inter'][k])
    done(out,'INDEPENDENT',arms,pairs,inter)
if __name__=='__main__':run()

from t1168_io import *
from t1168_compare import compare
import math,statistics
from collections import Counter
def run():
    out=start('RESULT')
    allrows,stat=compare(out,'INDEPENDENT','MAIN')
    m=load(R/'t1098_readout/risk/MODEL.json')
    def metrics(table,idx,rate):
        b=[0.]*10; ss=[];base=[]
        c=[[0]*3 for _ in range(3)]
        for r in table:
            y=['none','front','rear'].index(r[2])
            p=1-r[idx][0];d=p-float(y!=0)
            b[min(9,int(10*p))]+=d
            ss.append(d*d);base.append((rate-float(y!=0))**2)
            c[y][r[idx+2]]+=1
        return dict(n=len(table),confusion=c,brier=statistics.mean(ss),constant=statistics.mean(base),
                 ece=sum(map(abs,b))/len(ss),disagree=sum((min(r[4])<=0)!=(r[idx+2]>0) for r in table))
    def score(group):
        full=[r for r in group.values() if r[1]==300]
        known=[r for r in group.values() if r[2]!='censored']
        assert all(v[2]!='censored' for v in full)
        def error(i,j):
            e=[r[i][j]-r[3][j] for r in full]
            return [math.sqrt(statistics.mean(x*x for x in e)),statistics.mean(map(abs,e))]
        def low(r):return [u-2.161338027648744*s for u,s in zip(r[4],r[5])]
        lower=sum(all(u<=g for u,g in zip(low(r),r[3])) for r in full)
        x=lower/len(full);n=len(full);z=1.959963984540054
        wilson=(x+z*z/(2*n)-z*math.sqrt(x*(1-x)/n+z*z/(4*n*n)))/(1+z*z/n)
        pos={k:v for k,v in group.items() if v[1]==300 and v[2]=='rear'}
        neg={k:v for k,v in group.items() if v[1]==300 and v[2]=='none'}
        bound={}
        if pos:
            for tag,func in [('z',lambda r:-r[4][1]/r[5][1]),('minus_mu',lambda r:-r[4][1]),('old_p',lambda r:r[7][2])]:
                worst=min(pos,key=lambda k:func(pos[k]))
                forced=[k for k,v in neg.items() if func(v)>=func(pos[worst])]
                bound[tag]=dict(worst=worst,minimum_fp=len(forced),example=forced[:4])
        stats=dict(count=len(group),censored=len(group)-len(known),lower_covered=lower,wilson=wilson,
            permitted=sum(min(low(r))>=50 for r in full),unsafe_permit=sum(min(low(r))>=50 and min(r[3])<50 for r in full),
            mu=[error(4,j) for j in (0,1)],direct=[error(6,j) for j in (0,1)],bounds=bound,complete_rear=pos)
        for tag,table,rate in [('full',full,m['full_rate']),('known',known,m['known_rate'])]:
            stats[tag]=dict(original=metrics(table,7,rate),link=metrics(table,8,rate))
        return stats
    scores={tag:score({k:r for k,r in allrows.items() if r[0]==tag}) for tag in ('original','grid','vertex')}
    assert [q['count'] for q in scores.values()]==[2214,2052,1232]
    a=scores['grid']; c=a['full']['link']['confusion']
    assert len(a['complete_rear'])==5 and a['full']['original']['confusion'][2]==[5,0,0]
    gates=dict(five=c[2][2]==5,no_more_fp=c[0][0]>=a['full']['original']['confusion'][0][0],
         known_role_noninferior=all(a['known']['link']['confusion'][i][i]>=a['known']['original']['confusion'][i][i] for i in (1,2)),
         probability=all(a[w]['link']['brier']<=min(a[w]['original']['brier'],a[w]['link']['constant']) and a[w]['link']['ece']<=.05 for w in ('full','known')),
         coherent=all((v[10]>0)==(min(v[4])<=0) for v in allrows.values()))
    finish(out,'RESULT','LINK_AUDITED_NO_GO',comparison=stat,scores=scores,gates=gates,
        train_diagnostic=all(gates.values()),development_samples=0,calibration_samples=0,training_authorized=False)
if __name__=='__main__':run()

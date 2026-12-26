"""Two implementations of the predeclared balanced direction and one-sided margin checks."""
import math
import numpy as np
from t1052_margin import projected
def vector(rows,pred,old):
    ok=np.array([i not in old['meta']['missing'] for i in range(64)])
    good=np.array([[r['arms'][j]['clear'] for j in (3,2)] for r in rows])
    truth=np.array(old['observed_mm'])
    sign=lambda x:(x>1e-6).astype(int)-(x< -1.e-6).astype(int)
    y=sign(truth);i=np.arange(64);low=i[i%4<2];a=low[ok[low]&ok[low+2]]
    def rms(x):return float(np.sqrt(np.mean(x**2))) if len(x) else None
    cuts={'slower':i%4<2,'faster':i%4>=2,'positive':i%2==0,'negative':i%2==1,'all':i>=0}
    data={}
    for key in ['base','update','bounded']:
        if key=='bounded':
            x=np.array([(p['point'][1]-p['point'][0])*1000 if p['point'] is not None else 0. for p in pred['bounded']])
            allow=np.array([p['allow'] for p in pred['bounded']])&ok[:,None]
            assert np.array_equal(np.array([p['raw_allow'] for p in pred['bounded']])&ok[:,None],old['samples']['update']['allow'])
            assert not (allow&~np.array(old['samples']['update']['allow'])).any()
        else:
            x=np.array(old['samples'][key]['delta_mm'])
            allow=np.array(old['samples'][key]['allow'])
        err=x-truth;p=sign(x);p[~ok]=0
        sub={}
        for name,cut in cuts.items():
            select=ok&cut
            sub[name]=dict(valid=int(select.sum()),rmse=rms(err[select]),right=int(((p==y)&(y!=0)&cut).sum()),
                      opposite=int(((p*y<0)&cut).sum()),missed=int(((p==0)&(y!=0)&cut).sum()),
                      true_ties=int(((y==0)&cut).sum()),ties=int(((p==0)&(y==0)&select).sum()),
                      kept=[np.flatnonzero(cut&allow[:,j]&good[:,j]).tolist() for j in [0,1]],
                      unsafe=[np.flatnonzero(cut&allow[:,j]&~good[:,j]).tolist() for j in [0,1]])
        data[key]=dict(groups=sub,rear_rmse=rms(err[a+2]-err[a]))
    u=data['update'];z=data['bounded'];g=u['groups']['all'];h=z['groups']['all']
    r=old['pairs']['rear'];sides=all(x is not None and v is not None and x<v for x,v in zip(r['update']['by_side'],r['base']['by_side']))
    one=dict(**old['gates'],sides=sides,balanced=all(u['groups'][k]['valid']>=30 for k in ['slower','faster']))
    two=dict(valid=one['coverage'] and one['speed'] and one['pairs'] and one['balanced'],support=h['true_ties']>0 and all(good.any(0)),
         full=h['rmse'] is not None and h['rmse']<=g['rmse']+1.e-10,paired=z['rear_rmse'] is not None and z['rear_rmse']<=u['rear_rmse']+1.e-10,
         right=h['right']>=g['right'],ties=h['ties']>=g['ties'],no_release=not any(h['unsafe']),removed=any(g['unsafe']) and not any(h['unsafe']),
         retained=all(len(v)>=len(w) for v,w in zip(h['kept'],g['kept'])))
    return dict(data=data,question1=one,question2=two)
def scalar(rows,pred,old,reg):
    q=reg['reference_margin']['q']
    result={};truth=[];valid=[];safe=[];groups={k:[] for k in ('all','faster','slower','positive','negative')}
    for i,row in enumerate(rows):
        card=reg['cards']['L%02d'%i];v0,v1=(abs(u[2]) for u in card['paths'][1])
        assert (v1<v0)==(row['variant'] in [0,2]) and v1!=v0
        groups['slower' if v1<v0 else 'faster'].append(i)
        groups['positive' if card['front_side']==1 else 'negative'].append(i);groups['all'].append(i)
        arm={u['arm']:u for u in row['arms']};u=arm['unbraked'];a=arm['advance']
        truth.append(1000*(min(a['gap'])-min(u['gap'])))
        valid.append(bool(pred['base'][i]['late'] and u['future'] and a['future']))
        safe.append([v['outcome']=='arrival' and min(v['gap'])>=.05 for v in (u,a)])
    assert len(groups['slower'])==len(groups['faster'])==32
    def rms(x):return math.sqrt(math.fsum(v*v for v in x)/len(x)) if x else None
    def sign(x):return 1 if x>1.e-6 else -1 if x< -1.e-6 else 0
    lookup={(r['family'],r['side'],r['variant']):i for i,r in enumerate(rows)}
    for key in ('base','update','bounded'):
        err=[];directions=[];permitted=[]
        for i in groups['all']:
            v=pred['base' if key=='base' else 'update'][i]['late']
            z=projected(v,q,True)
            if key=='bounded':assert z==pred['bounded'][i]
            pair=([0.,0.] if v is None else (z['point'] if key=='bounded' else v['joint']))
            permit=z['allow' if key=='bounded' else 'raw_allow']
            permitted.append(permit if valid[i] else [False,False])
            delta=1000*(pair[1]-pair[0]);directions.append(sign(delta) if valid[i] else 0);err.append(delta-truth[i])
        sub={}
        for name,index in groups.items():
            live=[i for i in index if valid[i]]
            def ids(j,wanted):return [i for i in index if permitted[i][j] and safe[i][j]==wanted]
            sub[name]=dict(valid=len(live),rmse=rms([err[i] for i in live]),
              right=sum(directions[i]!=0 and directions[i]==sign(truth[i]) for i in index),
              opposite=sum(directions[i]*sign(truth[i])<0 for i in index),
              missed=sum(directions[i]==0 and sign(truth[i])!=0 for i in index),
              true_ties=sum(sign(truth[i])==0 for i in index),ties=sum(directions[i]==sign(truth[i])==0 for i in live),
              kept=[ids(j,True) for j in range(2)],unsafe=[ids(j,False) for j in range(2)])
        differences=[]
        for i in groups['slower']:
            r=rows[i];j=lookup[r['family'],r['side'],r['variant']+1]
            if valid[i] and valid[j]:differences.append(err[j]-err[i])
        result[key]=dict(groups=sub,rear_rmse=rms(differences))
    orig=result['update'];new=result['bounded'];u=orig['groups']['all'];z=new['groups']['all']
    r=old['pairs']['rear']
    one=dict(old['gates']);one['sides']=all(r['update']['by_side'][j] is not None and r['base']['by_side'][j]>r['update']['by_side'][j] for j in range(2))
    one['balanced']=min(sum(valid[i] for i in groups[n]) for n in ['slower','faster'])>=30
    two=dict(valid=all(one[n] for n in ['coverage','speed','pairs','balanced']),
          support=bool(z['true_ties'] and all(any(col) for col in zip(*safe))),
          full=z['rmse'] is not None and z['rmse']-u['rmse']<=1.e-10,
          paired=new['rear_rmse'] is not None and new['rear_rmse']-orig['rear_rmse']<=1.e-10,
          right=z['right']>=u['right'],ties=z['ties']>=u['ties'],no_release=z['unsafe']==[[],[]],
          removed=z['unsafe']==[[],[]] and u['unsafe']!=z['unsafe'],
          retained=all(len(z['kept'][i])>=len(u['kept'][i]) for i in [0,1]))
    return dict(data=result,question1=one,question2=two)


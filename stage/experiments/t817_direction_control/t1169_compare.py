"""Summaries after every score, class and pair has independently agreed."""
from t1168_io import *
import math,statistics
from t1165_compare import match
from collections import Counter
def rms(a):return math.sqrt(statistics.mean(x*x for x in a))
def run():
    out=start('RESULT')
    a=load(out/'MAIN.json')
    b=load(out/'INDEPENDENT.json')
    assert b['read_main'] is False and b['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
    stat=dict(numeric=0,exact=0,max_error=0.,cold_first=True,main=sha(out/'MAIN.json'),independent=sha(out/'INDEPENDENT.json'))
    match(a['findings'],b['findings'],stat)
    f=load(R/'t1168_real_support/TRAIN.json')['findings']
    truth=f['rows']
    p=a['findings']['pred']
    pairs=a['findings']['pairs']
    assert len(p)==2052 and len(pairs)==858 and pairs.keys()==f['pairs'].keys()
    assert all(z[0]==f['pairs'][k][0] for k,z in pairs.items())
    risk=load(R/'t1098_readout/risk/MODEL.json')
    known=[k for k,v in truth.items() if v[3]!='censored']
    full=[k for k in known if truth[k][2]==300]
    assert len(known)==1294 and len(full)==780
    def probability(keys,rate):
        matrix=[[0]*3 for i in range(3)]
        bins=[0.]*10
        briers=[]
        baseline=[]
        for k in keys:
            cls=['none','front','rear'].index(truth[k][3])
            matrix[cls][p[k][5]]+=1
            val=1-p[k][3][0]
            err=val-int(cls>0)
            bins[min(int(val*10),9)]+=err
            briers.append(err**2)
            baseline.append((rate-int(cls>0))**2)
        return dict(n=len(keys),confusion=matrix,brier=statistics.mean(briers),
                constant=statistics.mean(baseline),ece=sum(map(abs,bins))/len(keys))
    def error(ix):
        vals=[[p[k][ix][j]-truth[k][4][j] for k in full] for j in [0,1]]
        return {tag:dict(rmse=rms(z),mae=statistics.mean(map(abs,z))) for tag,z in zip(['front','rear','pooled'],[*vals,sum(vals,[])])}
    def summary(keys):
        good=sum(p[k][7] for k in keys)
        fam={k.split('-V')[0] for k in keys}
        missed={k.split('-V')[0] for k in keys if not p[k][7]}
        n=len(keys);x=good/n;z=1.959963984540054
        lo=(x+z*z/(2*n)-z*math.sqrt(x*(1-x)/n+z*z/(4*n*n)))/(1+z*z/n)
        return dict(good=good,coverage=x,wilson=lo,families=len(fam),all_rows_covered_families=len(fam-missed),
                 permission=sum(p[k][6] for k in keys),false_permit=sum(p[k][6] and min(truth[k][4])<50 for k in keys))
    def score(vals):
        return dict(n=len(vals),correct=sum(i*j>0 for i,j in vals),pred_ties=sum(j==0 for i,j in vals),
                    required=math.ceil(.95*len(vals)),accuracy=sum(i*j>0 for i,j in vals)/len(vals) if vals else None)
    assert all(i!=0 for i,j in pairs.values())
    ranking={k:score([v for n,v in pairs.items() if n[-2:] in subset]) for k,subset in [
            ('drive',['02','13']),('steer',['01','23']),('diagonal',['03','12'])]}
    ranking['all']=score(list(pairs.values()))
    ranking['collision_change']=score([v for n,v in pairs.items() if f['pairs'][n][2]])
    for speed in ['V1','V2']:
        for reverse in [True,False]:
            records=[]
            for name,v in pairs.items():
                if '-'+speed+':' not in name:continue
                base=pairs[name.replace('-'+speed+':','-V0:')]
                if (base[0]!=v[0])==reverse:records.append(base[0]==base[1] and v[0]==v[1])
            ranking[speed+('_reverse' if reverse else '_same')]=dict(n=len(records),both_correct=sum(records))
    five=[k for k in truth if k.endswith(':5')]
    rmse=[rms([p[k][8][j]-truth[k][5] for k in five]) for j in (0,1)]
    tail={k:dict(p=p[k][3],predicted=p[k][5],actual_mm=truth[k][4],mu_mm=p[k][1]) for k in full if truth[k][3]=='rear'}
    assert len(tail)==5 and len(five)==572
    finish(out,'RESULT','FROZEN_TRANSFER_AUDITED_ACTOR_NO_GO',comparison=stat,
           full=probability(full,risk['full_rate']),known=probability(known,risk['known_rate']),
           early=probability([k for k in known if truth[k][2]<300],risk['known_rate']),
           risk_error=error(1),direct_error=error(4),lower=summary(full),complete_rear=tail,
           ranking=ranking,q_rmse=rmse[0],state_rmse=rmse[1],new_train_windows=len(p),
           seen_training_starts=True,calibration_samples=0,development_samples=0,
           lateral_reversal_comparator='NOT_ESTIMABLE',actor_gradient='NOT_TESTED',
           reward_direction='UNRESOLVED',training_authorized=False)
if __name__=='__main__':run()

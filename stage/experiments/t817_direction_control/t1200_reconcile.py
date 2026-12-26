"""T1200 reconciliation and preregistered gate audit."""
from t1200_sources import *
from t1165_compare import match
def sign(x):return int(x>1e-10)-int(x< -1e-10)
def cmp(x,y):
    s=dict(exact=0,numeric=0,max_error=0.);match(x,y,s);return s
def run():
    out=start('RESULT')
    cpu=load(out/'INDEPENDENT.json');gpuout=load(out/'MAIN.json')
    assert cpu['wall_ns']<load(out/'MAIN_START.json')['wall_ns']
    stat=cmp(cpu['findings'],gpuout['findings'])
    f=cpu['findings']; arms=f['arms']; pairs=f['pairs']; inter=f['inter']
    risk={}
    for group in ['all','front','rear','none','last_rear']:
        sub={n:r for n,r in arms.items() if group=='all' or r['actual']==group or
             (group=='last_rear' and r['actual']=='rear' and r['T']==400)}
        oldwrong={n for n,r in sub.items() if r['before'][:2]!=[r['actual'],r['target']]}
        newwrong={n for n,r in sub.items() if r['after'][:2]!=[r['actual'],r['target']]}
        risk[group]=dict(n=len(sub),old=len(sub)-len(oldwrong),new=len(sub)-len(newwrong),
            fixed=sorted(oldwrong-newwrong),lost=sorted(newwrong-oldwrong),wrong=sorted(newwrong))
    rear=[n for n,r in arms.items() if r['actual']=='rear' and r['T']==400]
    none=[n for n,r in arms.items() if r['actual']=='none']
    rank={}
    for field,idx in [('last',2),('minimum',3)]:
        rank[field]={}
        for side in ['before','after']:
            bad={}
            for p in rear:
                for n in none:
                    d=arms[p][side][idx]-arms[n][side][idx]
                    if d>=-1e-10:bad[p+'|'+n]=d
            rank[field][side]=dict(bad=bad,ties=sum(abs(v)<=1e-10 for v in bad.values()),total=len(rear)*len(none))
    prior=load(P/'RESULT.json');prior_groups=prior['summary']['groups']
    groups={k:v for k,v in prior_groups.items()}
    allpairs=sorted(pairs)
    score={}
    for name,ks in groups.items():
        vals=[pairs[k] for k in ks if k in pairs]
        score[name]=dict(n=len(vals),old=sum(sign(r['old'][4])*sign(r['G'])==1 for r in vals),
            new=sum(sign(r['new'][4])*sign(r['G'])==1 for r in vals),
            wrong_new=sorted(k for k in ks if k in pairs and sign(pairs[k]['new'][4])*sign(pairs[k]['G'])!=1))
    bkey='T1097-F0062-V1:31'
    b1128=dict(high=pairs.get(bkey+':23'),low=pairs.get(bkey+':01'),inter=inter.get(bkey))
    tests=dict(cpu_gpu_exact=stat['max_error']<=1e-9,
        bounds_all=all(r['bound'][j]<=min(r['at'][j]) for r in arms.values() for j in (0,1)),
        risk_no_loss=not risk['all']['lost'],
        risk_all_correct=(risk['all']['new']==risk['all']['n']),
        order_no_bad=not rank['last']['after']['bad'] and not rank['minimum']['after']['bad'],
        B1128_present=b1128['high'] is not None,
        B1128_direction=(b1128['high'] is not None and sign(b1128['high']['truth'][3])*sign(b1128['high']['new'][3])==1),
        continuous_support=False, q_direction=False, unseen_layouts=False, whole_run_50mm=False)
    summary=dict(risk=risk,rank=rank,groups=score,B1128=b1128,tests=tests,
                 screen_pass=False, direction='UNRESOLVED',
                 note='反事实通道分解已独审，风险头、Q排序和闭环收益门仍未通过')
    finish(out,'RESULT','SEEN_TRAIN_CHANNEL_AUDIT_ONLY',comparison=stat,summary=summary,
        cases={k:arms[k] for k in sorted(set(list(risk['all']['wrong'])+rear))[:64]},
        focus={k:pairs[k] for k in list(pairs)[:32]},
        focus_inter={k:inter[k] for k in list(inter)[:16]},
        original_gates=prior.get('original_gates',{}),direction='UNRESOLVED',
        actor_training_allowed=False,calibrated_risk='NOT_RETESTED',
        continuous_support='NOT_RETESTED',k6='NOT_RETESTED',
        unseen_layouts='NOT_TESTED',gradient='NOT_TESTED',whole_run_50mm='NOT_PASSED',
        development_decoded=0)
if __name__=='__main__':run()

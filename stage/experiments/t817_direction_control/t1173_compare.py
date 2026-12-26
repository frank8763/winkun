from t1168_io import *
from t1168_compare import compare
from collections import Counter
def freeze(out):
    f,stat=compare(out,'INDEPENDENT','TRAIN')
    assert len(f['rows'])==1232 and f['k5']==308 and len(f['cert'])==207
    old=load(R/'t1168_real_support/FREEZE.json')['strict']
    assert old==.059487946491457305
    r=min(RAD,old,f['q95'])
    corner=max(max(z) for z in f['cert'].values())
    assert len(f['cloud'])==709+780+sum(v[2]==300 for v in f['rows'].values())
    assert max(abs(x-y) for role in ['INDEPENDENT'] for k,z in f['cert'].items()
               for x,y in zip(z,load_cert(out)[k]))<=1e-12
    finish(out,'FREEZE','TRAIN_SEALED_BEFORE_DEV',comparison=stat,development_decoded=0,
           prior=old,radius=r,quantile=f['q95'],full_count=len(f['cloud']),unique=f['count'],
           k5_unique=len({(x,y) for _,k,x,y in f['cloud'] if k==5}),k5_added=f['k5'],corner_worst=corner,
           core_worst=f['core'],certificate=max(f['core'],corner)<=r,quarantine=0,
           new_labels=dict(Counter(v[3] for v in f['rows'].values())))
from functools import lru_cache
@lru_cache(None)
def load_cert(out):return load(out/'INDEPENDENT.json')['findings']['cert']
def result(out):
    f,stat=compare(out,'GEOM','MAIN')
    assert stat['max_error']<=1e-12
    lock=load(out/'FREEZE.json')
    raw=load(R/'t1148_rank/MASKS.json')
    failures={n for n,z in raw.items() if not z[0]}
    assert len(failures)==44 and f['rows'].keys()==raw.keys()
    a=list(f['rows'].values())
    b=[z for z in a if len(z)==7]
    assert len(a)==837 and len(b)==243 and all(z[1]>=z[5]>=z[6] for z in b)
    prior=load(R/'t1165_alias_connectivity/INDEPENDENT.json')['findings']['pairs']
    rev={k for k,z in prior.items() if z[0]==-1}
    assert len(rev)==4 and f['lines'].keys()==prior.keys() and len(prior)==192
    stats=dict(behavior=sum(z[1] for z in a),query=sum(z[3] for z in a),same_step=sum(z[5] for z in b),
        straight=sum(z[6] for z in b),original44=sum(f['rows'][key][1] for key in failures),farthest=max(z[0] for z in a))
    for tag,i in [('all',0),('exclude',1)]:
        stats[tag]=sum(z[i][2] for z in f['lines'].values())
        stats[tag+'_rev']=sum(f['lines'][s][i][2] for s in rev)
    prior_key=f['prior_failure']; d=f['diagnostic']
    assert not d['prior']['passed'] and d['current']['passed']==f['rows'][prior_key][6]
    assert d['prior']['start']<=lock['prior'] and d['prior']['end']<=lock['prior']
    assert all(not q[2] or q[0] and q[1] for v in f['lines'].values() for q in v)
    passed=bool(stats['behavior']==837 and stats['query']>=.95*837 and stats['same_step']==stats['straight']==243
                and stats['all']==stats['exclude']==192 and lock['certificate'])
    finish(out,'RESULT','GEOMETRY_AUDITED_ONLY',comparison=stat,stats=stats,geometry_passed=passed,
          diagnostic=d,prior_failure=prior_key,prior_unchanged=True,freeze=sha(out/'FREEZE.json'),
          radius=lock['radius'],training_authorized=False,development=837,risk='FAILED_PRIOR',Q='FAILED_PRIOR',
          direction='UNRESOLVED',new_layout_test='NOT_RUN')
if __name__=='__main__':
    role=os.environ['STAGE_ROLE']
    (freeze if role=='FREEZE' else result)(start(role))

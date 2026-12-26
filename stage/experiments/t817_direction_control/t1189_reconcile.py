"""Prespecified attribution summaries. No forecast substitution or policy learning."""
from t1189_boundary import *
from t1165_compare import match
import math
def sign(a):return int(a>1e-10)-int(a< -1e-10)
def stats(mat,ids):
    rows=[mat[n] for n in sorted(ids)]
    def measures(j):
        v=np.array([r[j] for r in rows if r[j]])
        if not len(v):return None
        assert v.shape[1]==40
        for a,b,c in [(0,2,4),(1,3,5),(0,32,33),(6,34,35)]:
            assert abs(v[:,a]-v[:,b]-v[:,c]).max()<=1e-9
        assert abs(v[:,8:12]-v[:,12:16]-v[:,16:20]).max()<=1e-9
        return dict(n=len(v),mean=v.mean(0).tolist(),rms=np.sqrt(np.mean(v*v,0)).tolist(),
            opposing=[int(((v[:,a]*v[:,b]<0)&(abs(v[:,a])>1e-10)&(abs(v[:,b])>1e-10)).sum())
                      for a,b in [(32,33),(34,35),(2,4)]])
    both=[r for r in rows if r[2]]
    def edge(i):
        out=[sign(abs(r[2][i])-abs(r[1][i])) for r in both]
        return [out.count(j) for j in [1,-1,0]]
    return dict(n=len(rows),whole=sum(r[0]==100 for r in rows),both=len(both),first=measures(1),
        second=measures(2),total=measures(3),later_x=edge(0),later_yaw=edge(6))
def effect(vals):
    (y,q,h,c,o),a=vals
    w=a[0]+a[4];s=a[1]+a[5];lat=a[2]+a[6];pose=a[3]+a[7]
    assert abs(sum(a)-h)<1e-9 and abs(q-y-h-c-o)<1e-9
    return dict(W=w,negative_S=s,net_x=w+s,lateral=lat,attitude=pose,goal=a[8],logged=a[9],
        early=sum(a[:4]),late=sum(a[4:8]),H=h,C=c,O=o)
def qsummary(qs,ids):
    v=[qs[k] for k in sorted(ids)];fx=[effect(r) for r in v]
    def col(key):
        vals=[u[key] for u in fx]
        pos=flip=harm=0
        for x,((y,q,*_),_) in zip(vals,v):
            right=sign(y)==sign(q);new=sign(y)==sign(q-x)
            pos+=int(sign(x)*sign(q-y)>0);flip+=int(not right and new);harm+=int(right and not new)
        return [math.fsum(vals)/len(vals),math.sqrt(math.fsum(y*y for y in vals)/len(vals)),pos,flip,harm]
    return dict(n=len(v),wrong=sum(sign(r[0][0])!=sign(r[0][1]) for r in v),
        largest=[sum(max(['H','C','O'],key=lambda z:abs(x[z]))==k for x in fx) for k in ['H','C','O']],
        components={k:col(k) for k in fx[0]})
def summarize(f,sets,blocks):
    motion={}
    for k,r in f['records'].items():
        motion[k]=dict(arms=stats(r['arms'],r['arms']),
            pairs={s:stats(r['pairs'],ids) for s,ids in sets.items()},
            inter={s:stats(r['inter'],ids) for s,ids in blocks.items()})
    return dict(motion=motion,q={s:qsummary(f['pair_Q'],ids) for s,ids in sets.items()})
def run():
    out=start('RESULT')
    roles=['COLD5','MAIN5','COLD6','MAIN6','INDEPENDENT','MAIN']
    records={r:load(out/(r+'.json')) for r in roles}
    for r,u in zip(roles,roles[1:]+['RESULT']):
        assert records[r]['wall_ns']<load(out/(u+'_START.json'))['wall_ns']
    pose={}
    for k in ['5','6']:
        rows=[]
        for tag in ['COLD','MAIN']:
            d=records[tag+k]
            assert not d['labels_read'] and not d['read_other']
            verify(d['arrays']);v=np.load(ROOT/next(iter(d['arrays'])),allow_pickle=False)
            assert v.shape==(572,101,13) and np.isfinite(v).all()
            rows.append(v)
        assert records['COLD'+k]['names']==records['MAIN'+k]['names']
        diff=abs(rows[0]-rows[1])
        assert diff.max()<=1e-9
        pose[k]=[diff.size,float(diff.max())]
    assert records['INDEPENDENT']['read_main'] is False
    a,b=[records[r]['findings'] for r in roles[-2:]]
    compare=dict(exact=0,numeric=0,max_error=0.)
    match(a,b,compare)
    assert b['lines']==482808 and b['decoded']==114297 and len(b['pair_Q'])==286
    prior=load(T88/'RESULT.json');before=load(T87/'RESULT.json')
    groups=prior['groups'].copy();rev=groups.pop('reversals')
    groups['all']=sorted(b['pair_Q'])
    blocks=dict(all=sorted(b['records']['5']['inter']),true=rev)
    assert blocks['true']==before['blocks']['true']
    assert [len(groups[x]) for x in ('all','current_wrong','correct','focus','focus_persistent','lost','fixed')]==[286,48,238,19,9,29,20]
    assert sorted(k for k,((y,q,*_),_) in b['pair_Q'].items() if sign(y)!=sign(q))==groups['current_wrong']
    for k in ('5','6'):
        r=b['records'][k]
        assert [len(r[s]) for s in ['arms','pairs','inter']]==[572,286,143]
        for unit in r.values():
            for m,v,h,z in unit.values():
                assert 0<m<=100 and bool(h)==(m>50)
                sumv=np.array(v)+(np.array(h) if h else 0.)
                sumv[7]=sumv[6]
                assert np.max(abs(sumv-z))<=1e-9
    s1=summarize(a,groups,blocks);s2=summarize(b,groups,blocks)
    check=dict(exact=0,numeric=0,max_error=0.);match(s1,s2,check)
    cases={}
    for name,x in prior['cases'].items():
        item=before['cases'][name];key=x['pair']
        cases[name]=dict(pair=key,steps=x['steps'],event=x['event'],rear=x['rear'],front=x['front'],
            arms={k:b['records'][k]['arms'][name] for k in ['5','6']},q=b['pair_Q'][key],
            prior_pred_minus_truth_E_L=[y[8:14] for y in item['motion'][1]])
    assert len(cases)==28
    finish(out,'RESULT','WHEEL_IDENTITY_AUDITED_ACTOR_NO_GO',physics=0,policy_queries=0,
        train_only=True,training_authorized=False,comparison=compare,summary_check=check,pose=pose,
        original_score_unchanged=True,prior_eligibility=prior['prior_eligibility'],
        development_decoded=0,direction='UNRESOLVED',whole_run_50mm='NOT_PASSED',unseen_layouts='NOT_TESTED',
        records_hash={r:sha(out/(r+'.json')) for r in roles},groups=groups,blocks=blocks,cases=cases,
        stats=s2,closure=[a['identity_max'],b['identity_max']],endpoints=[a['endpoint_max'],b['endpoint_max']],
        ticks=b['lines'],decoded=b['decoded'])
if __name__=='__main__':run()

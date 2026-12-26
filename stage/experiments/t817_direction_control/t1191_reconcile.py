"""Readback, signed margins and prespecified post-hoc component diagnostics."""
from t1191_inputs import *
from t1165_compare import match
from collections import Counter
import math

KEYS='WL WR minusSL minusSR lateral yawWL yawWR yawMinusSL yawMinusSR carry goal logged'.split()
ORDER='X lateral yaw carry goal logged D'.split()
def sign(v):return 1 if v>1.e-10 else -1 if v< -1.e-10 else 0
def compare(x,y):
    s=dict(numeric=0,exact=0,max_error=0.)
    match(x,y,s)
    return s

def by_arm(z,cold):
    vs=z['parts']
    def total(v):return float(math.fsum(v[:12]) if cold else np.sum(v[:12]))
    if cold:
        rollup=[math.fsum(v[j] for v in vs[:2] if v) for j in range(12)]
        h=[total(v) if v else None for v in vs]
    else:
        rows=np.asarray([v or [0.]*14 for v in vs])
        rollup=rows[:2,:12].sum(0).tolist()
        h=[float(v[12]-v[13]) if ok else None for v,ok in zip(rows,vs)]
    assert abs(sum(rollup)-(z['totals'][3]-z['totals'][2]))<=1e-9
    assert all(abs(sum(t for t in sub if t is not None)-sum(rollup))<=1e-9 for sub in (h[:2],h[2:4],h[4:]))
    return rollup,h

def contrast(f,arm,keys,cold):
    if len(keys)==1:
        k=keys[0];v=f['pairs'][k]['values']
    else:v=f['inter'][keys[0][:-3]]
    names=[n for k in keys for n in f['pairs'][k]['arms']]
    coef=[-1,1] if len(names)==2 else [1,-1,-1,1]
    if cold:
        components=[math.fsum(c*arm[n][0][j] for c,n in zip(coef,names)) for j in range(12)]
        timing=[math.fsum(c*arm[n][1][j] for c,n in zip(coef,names) if arm[n][1][j] is not None) for j in range(10)]
    else:
        val=np.array([arm[n][0]+[0. if x is None else x for x in arm[n][1]] for n in names])
        sub=val[1::2]-val[::2]
        row=sub[0] if len(keys)==1 else sub[1]-sub[0]
        components=row[:12].tolist()
        timing=row[12:].tolist()
    present=[sum(arm[n][1][j] is not None for n in names) for j in range(10)]
    y,q,H,Cerr,O,K,D,c,fee,warn,ten=v
    x=dict(zip(KEYS,components))
    x.update(W=sum(components[:2]),minusS=sum(components[2:4]),X=sum(components[:4]),
             yawW=sum(components[5:7]),yawMinusS=sum(components[7:9]),yaw=sum(components[5:9]),
             H=H,C=Cerr,O=O,K=K,D=D,H_plus_C=H+Cerr)
    phase=['E','late','shared','extra']+['half'+str(j) for j in range(1,7)]
    for k,u,count in zip(phase,timing,present):
        x[k]=u if count else None
    assert max(abs(sum(components)-K),abs(K+D-Cerr),abs(q-y-H-Cerr-O),
               abs(sum(timing[:2])-K),abs(sum(timing[2:4])-K),abs(sum(timing[4:])-K))<=1e-9
    top=max(ORDER,key=lambda j:abs(x[j]))
    s=sign(y);wrong=s!=sign(q)
    gaps=[float(s*(q-x[j])) for j in ('X','C','H_plus_C')] if s else []
    bound=None
    if len(keys)==1 and s and wrong and -s*x['X']>0:
        bound=(1e-10-s*q)/(-s*x['X'])
    return dict(names=names,steps=[f['arms'][n]['steps'] for n in names],present=present,values=v,
                parts=x,dominant=top,wrong=wrong,margin=gaps,X_lower=bound)

def group(rows,keys,cold):
    cols={}
    names=sorted(keys)
    for k in rows[names[0]]['parts']:
        sub=[n for n in names if rows[n]['parts'][k] is not None]
        if not sub:cols[k]=None;continue
        if cold:
            val=[];good=[];bad=[];same=0
            for n in sub:
                z=rows[n];y,q=z['values'][:2];a=z['parts'][k]
                val.append(a)
                same+=int(sign(a)*sign(q-y)>0)
                new=sign(y)==sign(q-a)
                if z['wrong'] and new:good.append(n)
                if not z['wrong'] and not new:bad.append(n)
            mean=math.fsum(val)/len(val);rms=math.sqrt(math.fsum(z*z for z in val)/len(val))
        else:
            a=np.array([rows[n]['parts'][k] for n in sub])
            y,q=np.array([rows[n]['values'][:2] for n in sub]).T
            def s(v):return np.sign(v)*(abs(v)>1e-10)
            wrong=s(y)!=s(q);now=s(y)==s(q-a)
            good=[sub[j] for j in np.flatnonzero(wrong&now)]
            bad=[sub[j] for j in np.flatnonzero(~wrong&~now)]
            same=int((s(a)*s(q-y)>0).sum())
            mean=float(a.mean());rms=float(np.sqrt((a*a).mean()))
        cols[k]=dict(n=len(sub),mean=mean,rms=rms,aligned=same,fix=good,harm=bad)
    winner=Counter(rows[n]['dominant'] for n in names)
    return dict(n=len(names),wrong=sum(rows[n]['wrong'] for n in names),
                any_time_shift=sum(any(t!=l for t,l,_ in rows[n]['steps']) for n in names),
                unequal=sum(any(t!=m for t,l,m in rows[n]['steps']) for n in names),
                dominant={k:winner[k] for k in ORDER},components=cols)

def summary(f,g,b,cold):
    arm={n:by_arm(z,cold) for n,z in f['arms'].items()}
    pairs={k:contrast(f,arm,[k],cold) for k in sorted(f['pairs'])}
    inter={k:contrast(f,arm,[k+':01',k+':23'],cold) for k in sorted(f['inter'])}
    assert sorted(k for k,p in pairs.items() if p['wrong'])==sorted(g['current_wrong'])
    assert sorted(pairs)==sorted(g['all']) and sorted(inter)==sorted(b['all'])
    return dict(pairs=pairs,inter=inter,groups={k:group(pairs,v,cold) for k,v in g.items()},
                blocks={k:group(inter,v,cold) for k,v in b.items()})

def run():
    out=start('RESULT')
    roles=['COLD5','MAIN5','INDEPENDENT','MAIN']
    r={k:load(out/(k+'.json')) for k in roles}
    for k,u in zip(roles,roles[1:]+['RESULT']):
        assert r[k]['wall_ns']<load(out/(u+'_START.json'))['wall_ns']
    assert r['INDEPENDENT']['read_main'] is False
    assert all(not r[k]['labels_read'] for k in roles[:2])
    pred=compare(r['COLD5']['data'],r['MAIN5']['data'])
    poses=[np.load(ROOT/r[k]['trajectory'],allow_pickle=False) for k in roles[:2]]
    delta=abs(poses[0]-poses[1]);assert delta.max()<=1e-9
    a,b=[r[k]['findings'] for k in roles[2:]]
    stat=compare(a,b)
    assert b['log_rows']==482808 and b['decoded']==140180 and len(b['arms'])==572
    assert sum(v['steps'][0] for v in b['arms'].values())==139608
    prior=load(T90/'RESULT.json');groups=prior['groups'];blocks=prior['blocks']
    assert [len(groups[k]) for k in ('all','current_wrong','correct','focus','focus_persistent','lost','fixed','prior_correct')]==[286,48,238,19,9,29,20,247]
    assert len(blocks['true'])==23 and len(blocks['all'])==143
    left=summary(a,groups,blocks,True)
    right=summary(b,groups,blocks,False)
    agg=compare(left,right)
    for label in ['current_wrong','focus_persistent']:
        s=right['groups'][label]
        assert s['wrong']==s['n']
        assert len(s['components']['C']['fix'])=={'current_wrong':40,'focus_persistent':8}[label]
    assert len(right['groups']['correct']['components']['C']['harm'])==5
    finish(out,'RESULT','FIFTH_BEAT_ERROR_DECOMPOSITION_ONLY',train_only=True,training_authorized=False,
           original_score_unchanged=True,prior_eligibility=prior['prior_eligibility'],development_decoded=0,
           direction='UNRESOLVED',whole_run_50mm='NOT_PASSED',unseen_layouts='NOT_TESTED',
           groups=groups,blocks=blocks,comparison=stat,summary_check=agg,prediction_check=pred,
           pose_check=[int(delta.size),float(delta.max())],closure=[a['closure'],b['closure']],
           evidence={k:sha(out/(k+'.json')) for k in roles},log_rows=b['log_rows'],decoded=b['decoded'],
           increments=139608,stats=right)
if __name__=='__main__':run()

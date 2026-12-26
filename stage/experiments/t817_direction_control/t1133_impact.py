"""Post hoc fixed-time threshold accounting from already frozen scalars."""
from pathlib import Path
import fcntl,sys,subprocess,statistics,time,traceback
import t1091_r1_exporter as x
R=x.RUNS;O=R/'t1133_history';B=R/'t1132_pose_error_recovery';H=R/'t1130_turn'
PLAN=O/'IMPACT_PLAN.json'
BASE=dict(physics=0,policy_queries=0,actor_gate='NO-GO',**x.BASE)
def rel(p):return str(p.relative_to(x.ROOT))
def past(d):
    p=Path('/proc',str(d['pid']),'stat')
    assert not p.exists() or int(p.read_text().rsplit(')',1)[1].split()[19])!=d['ticks']
def register(g):
    assert not list(O.glob('IMPACT*'))
    a=x.read(O/'INDEPENDENT.json');past(a)
    assert a['status']=='PASS_RECONSTRUCTION' and a['result']==x.sha(O/'RESULT.json') and not a['gates']['direction']
    assert a['cases']==x.sha(O/'CASES.json') and a['signals']==x.sha(O/'SIGNALS.json')
    files=[*O.iterdir(),B/'CASES.json',H/'analysis/CASES.json',Path(__file__).resolve(),x.HERE/'t1133_impact_independent.py',
           x.HERE/'t1091_r1_exporter.py',x.DOC/'T1133_IMPACT_NOTE.md']
    pins={rel(p):x.sha(p) for p in files}
    prior=x.read(O/'REGISTRATION.json')['pins']
    assert all(k not in prior or v==prior[k] for k,v in pins.items())
    x.write(PLAN,dict(pins=pins,posthoc=True,seconds=120,tracks=192,targets=176,pairs=96,resources=g.stats(),**BASE,**x.identity()))
def span(v):
    if not v:return None
    return [min(v),statistics.median(v),max(v)]
def run(g):
    r=x.read(PLAN);past(r)
    for k,h in r['pins'].items():g.check();assert x.sha(x.ROOT/k)==h
    x.write(O/'IMPACT_START.json',dict(plan=x.sha(PLAN),**x.identity(),**BASE))
    data=x.read(O/'CASES.json');z=x.read(O/'SIGNALS.json');v=x.read(B/'CASES.json');e=x.read(H/'analysis/CASES.json')
    rows={}
    for k,u in data['rows'].items():
        t=v[k+':1'];a=t['values']
        if a is None:continue
        dx,p,s=a['coalitions'][1],a['actual'],a['surface']
        assert s<.05 if u['rear'] else s>=.05
        rows[k]=dict(valid=bool(z[k]['direction']==u['direction']!=0),target=t['target'],x=dx,pose=p,surface=s,
           delta=abs(p-dx),below_x=dx<.05,below_pose=p<.05,below_surface=s<.05)
    groups={}
    for arm in 'NLR*':
        for ok in [True,False]:
            b=[u for k,u in rows.items() if (arm=='*' or k[-1]==arm) and u['valid']==ok]
            a=[(r['below_x'],r['below_pose'],r['below_surface']) for r in b]
            groups[arm+('+' if ok else '-')]=dict(n=len(b),magnitude=span([r['delta'] for r in b]),
             down=sum(not i and j for i,j,s in a),up=sum(i and not j for i,j,s in a),fix=sum(i!=s and j==s for i,j,s in a),
             harm=sum(i==s and j!=s for i,j,s in a),remaining=sum(j!=s for i,j,s in a))
    conflicts={}
    for name in ['rear','full']:
        conflicts[name]={}
        for m in data['floors']['one'][name]['members'].values():
            slow,fast=sorted(m);assert len(m)==2 and data['pairs'][slow]['fast']==fast
            pair=data['pairs'][slow]
            def outcome(k):
                n,arm=k.split(':');return [e[n][arm]['end'],int(e[n][arm]['full']),data['rows'][k]['rear']]
            conflicts[name][slow]=dict(fast=fast,two_equal=not any(pair['frame'][-2:]),early_ok=pair['early_valid'] and pair['early_delta']>0,
                    query_delta=max(pair['query_delta']),slow_outcome=outcome(slow),fast_outcome=outcome(fast))
    assert len(rows)==176 and len(conflicts['rear'])==9 and len(conflicts['full'])==2
    spans=span([p['early_delta'] for k,p in data['pairs'].items() if k.endswith(':N')])
    x.write(O/'IMPACT.json',dict(plan=x.sha(PLAN),start=x.sha(O/'IMPACT_START.json'),rows=rows,groups=groups,
        conflicts=conflicts,early_delta=spans,resources=g.stats(),**x.identity(),**BASE))
    print(groups)
if __name__=='__main__':
    with x.locked(),(R.parent/'.stage_native_exclusive.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not (O/'STOP').exists() and not list(O.glob('*FAIL*')) and not (O/'IMPACT_START.json').exists()
        assert not subprocess.check_output(['systemctl','--user','list-units','stage*.service','--state=running','--no-legend'],text=True).strip()
        try:{'plan':register,'count':run}[sys.argv[1]](x.Guard())
        except BaseException:
            x.write(O/f'IMPACT_FAIL_{time.time_ns()}.json',dict(trace=traceback.format_exc(),**x.identity(),**BASE));raise

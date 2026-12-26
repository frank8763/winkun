"""Audit classifications against the underlying scalar and endpoint ledgers."""
import fcntl,time,subprocess,traceback
from pathlib import Path
from collections import defaultdict
import t1091_r1_exporter as x
R=x.RUNS;O=R/'t1133_history'
BASE=dict(physics=0,policy_queries=0,actor_gate='NO-GO',**x.BASE)
def main(g):
    d=x.read(O/'IMPACT.json');reg=x.read(O/'IMPACT_PLAN.json')
    p=Path('/proc',str(d['pid']),'stat')
    assert not p.exists() or int(p.read_text().rsplit(')',1)[1].split()[19])!=d['ticks']
    assert d['plan']==x.sha(O/'IMPACT_PLAN.json') and d['start']==x.sha(O/'IMPACT_START.json')
    for k,h in reg['pins'].items():g.check();assert x.sha(x.ROOT/k)==h
    x.write(O/'IMPACT_AUDIT_START.json',dict(source=x.sha(O/'IMPACT.json'),**BASE,**x.identity()))
    z=x.read(O/'SIGNALS.json');old=x.read(R/'t1130_turn/analysis/CASES.json');t=x.read(R/'t1132_pose_error_recovery/CASES.json')
    pairs=x.read(O/'CASES.json')['pairs']
    groups={i+j:[] for i in '*NLR' for j in '+-'};bad=[];diffs=[];errors=[]
    def span(v):
        if not v:return None
        a=sorted(v);return [a[0],(a[(len(v)-1)//2]+a[len(v)//2])*.5,a[-1]]
    out={};kinds=defaultdict(list)
    for k,u in sorted(z.items()):
        name,h=k.split(':');end=old[name][h];r=t[k+':1'];v=r['values'];event=None
        if v is not None:
            event=int(r['kind']=='event')
            X=v['coalitions'][1];Y=v['coalitions'][7];S=v['surface']
            exact=(Y-X)*u['side']*u['steer']>1e-10
            assert d['rows'][k]==dict(target=r['target'],valid=exact,x=X,pose=Y,surface=S,delta=abs(X-Y),
                below_x=X<.05,below_pose=Y<.05,below_surface=S<.05)
            for a in ['*',h]:groups[a+('+' if exact else '-')].append((X,Y,S))
            if not exact and (X<.05)!=(Y<.05):bad.append(k)
        kinds[u['group']['one']].append(k)
        out[k]=[end['end'],int(end['complete_clean'] and min(end['mm'])>=50),event]
    assert len(d['rows'])==sum(len(groups[i]) for i in ['*+','*-'])==176
    for k,v in groups.items():
        s=dict(n=len(v),magnitude=span([abs(a-b) for a,b,c in v]),down=0,up=0,fix=0,harm=0,remaining=0)
        for a,b,c in v:
            if (b<.05)!=(c<.05):s['remaining']+=1
            if min(a,b)<.05<=max(a,b):
                s['down' if b<a else 'up']+=1;s['fix' if (b<.05)==(c<.05) else 'harm']+=1
        assert d['groups'][k]==s,(k,s)
    def rate(k):
        a,b,_=z[k]['d_m'];assert a<6 and b<6
        return (a-b)*5.
    for k in z:
        if '-V0_' in k and k[-1]=='R':diffs.append(rate(k.replace('-V0_','-V1_'))-rate(k))
    assert len(diffs)==32
    errors.extend(abs(a-b) for a,b in zip(span(diffs),d['early_delta']))
    for field,idx in [('rear',2),('full',1)]:
        n=0
        for v in kinds.values():
            if len({out[k][idx] for k in v if out[k][idx]!=None})<2:continue
            a,b=sorted(v);r=d['conflicts'][field][a];n+=1
            assert r==dict(fast=b,two_equal=z[a]['group']['two']==z[b]['group']['two'],early_ok=rate(b)>rate(a),
                   query_delta=max(pairs[a]['query_delta']),slow_outcome=out[a],fast_outcome=out[b])
        assert n==len(d['conflicts'][field])
    assert max(errors)<=1e-10 and x.sha(O/'IMPACT.json')==x.read(O/'IMPACT_AUDIT_START.json')['source']
    x.write(O/'IMPACT_INDEPENDENT.json',dict(status='PASS_RECONSTRUCTION',source=x.sha(O/'IMPACT.json'),
        start=x.sha(O/'IMPACT_AUDIT_START.json'),groups=d['groups'],failed_direction_flips=bad,targets=len(d['rows']),
        rear_discordant=len(d['conflicts']['rear']),full_discordant=len(d['conflicts']['full']),error=max(errors),resources=g.stats(),**BASE,**x.identity()))
    print('PASS',bad)
if __name__=='__main__':
    with x.locked(),(R.parent/'.stage_native_exclusive.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not (O/'STOP').exists() and not list(O.glob('*FAIL*')) and not (O/'IMPACT_AUDIT_START.json').exists()
        assert not subprocess.check_output(['systemctl','--user','list-units','stage*.service','--state=running','--no-legend'],text=True).strip()
        try:main(x.Guard())
        except BaseException:
            x.write(O/f'IMPACT_AUDIT_FAIL_{time.time_ns()}.json',dict(trace=traceback.format_exc(),**x.identity(),**BASE));raise

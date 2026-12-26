"""Rebuild group membership with the archived event and warning ledgers."""
from pathlib import Path
import time,fcntl,subprocess,traceback
import t1091_r1_exporter as x
R=x.RUNS;O=R/'t1132_pose_error_recovery';T=R/'t1131_clearance'
BASE=dict(physics=0,policy_queries=0,actor_gate='NO-GO',**x.BASE)
def run(g):
    u=x.read(O/'CONTRAST.json')
    p=Path('/proc',str(u['pid']),'stat');assert not p.exists() or int(p.read_text().rsplit(')',1)[1].split()[19])!=u['ticks']
    assert u['plan']==x.sha(O/'CONTRAST_PLAN.json') and u['start']==x.sha(O/'CONTRAST_START.json')
    for k,h in x.read(O/'CONTRAST_PLAN.json')['pins'].items():g.check();assert x.sha(x.ROOT/k)==h
    x.write(O/'CONTRAST_AUDIT_START.json',dict(source=x.sha(O/'CONTRAST.json'),**BASE,**x.identity()))
    w=x.read(T/'WHEEL_CASES.json');c=x.read(T/'CASES.json');d=x.read(O/'CASES.json')
    assert x.sha(T/'WHEEL_CASES.json')==x.read(T/'WHEEL_INDEPENDENT.json')['rows']
    pos=set();neg=set();miss=set();joint=set();extra={};exceptions={}
    for k in sorted(w):
        z=c[k];last=600
        for j in range(2):
            r=d[k+':'+str(j)];e=z['first'][j];a=z['prediction'][j]['alarm']
            n=e if e is not None and e<=900 else a or 900
            if n>z['steps']:n=None
            assert r['target']==n and r['first']==e and r['alarm']==a and r['label']==z['prediction'][j]['label']
            if n:last=max(n,last)
        stop=min(z['steps'],900)
        if stop!=last:assert stop>last;extra[k]=stop-last
        lab=w[k]['rear']['after']
        assert lab==z['prediction'][1]['label']
        if lab=='censored':continue
        if w[k]['rear']['actual']:pos.add(k)
        else:neg.add(k)
        if lab=='FN':
            miss.add(k)
            if w[k]['either']['after']=='FN':joint.add(k)
            v=d[k+':1']['values']
            if not (v['coalitions'][1]<.05 and v['coalitions'][7]<.05):exceptions[k]=v['coalitions']
    assert (len(pos),len(neg),len(miss),len(joint))==(111,65,19,9)
    assert exceptions==u['exceptions'] and extra==u['read_deviation'] and sum(extra.values())==u['extra']
    for name,members in [('rear_FN',miss),('joint_FN',joint),('rear_TN',neg)]:
        below=[0]*8
        for k in members:
            for i,v in enumerate(d[k+':1']['values']['coalitions']):
                if v<.05:below[i]+=1
        assert dict(n=len(members),below=below)==u['counts'][name]
    assert set(u['scalar'])==set('* O M N L R ON OL OR MN ML MR'.split())
    for tag,v in u['scalar'].items():
        def select(k):return tag=='*' or k[-3::2]==tag or k[-1]==tag or k[-3]==tag
        pp=sorted([w[k]['minimum'],k] for k in pos if select(k))
        nn=sorted([w[k]['minimum'],k] for k in neg if select(k))
        assert v['n_pos']==len(pp) and v['n_neg']==len(nn)
        assert v['largest_pos']==(pp[-1] if pp else None) and v['smallest_neg']==(nn[0] if nn else None)
        assert v['overlap']==(not pp[-1][0]<nn[0][0] if pp and nn else None)
    x.write(O/'CONTRAST_INDEPENDENT.json',dict(status='PASS_ARITHMETIC',source=x.sha(O/'CONTRAST.json'),
       start=x.sha(O/'CONTRAST_AUDIT_START.json'),extra_lines=sum(extra.values()),extra_tracks=len(extra),
       scalar_check=u['scalar']['*'],counts=u['counts'],exceptions=sorted(exceptions),resources=g.stats(),**x.identity(),**BASE))
    print('PASS',len(extra),u['counts'],sorted(exceptions))
if __name__=='__main__':
    with x.locked(),(R.parent/'.stage_native_exclusive.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not subprocess.check_output(['systemctl','--user','list-units','stage*.service','--state=running','--no-legend'],text=True).strip()
        assert not (O/'STOP').exists() and not (O/'CONTRAST_AUDIT_START.json').exists()
        try:run(x.Guard())
        except BaseException:
            x.write(O/f'CONTRAST_AUDIT_ERROR_{time.time_ns()}.json',dict(trace=traceback.format_exc(),**BASE,**x.identity()))
            raise

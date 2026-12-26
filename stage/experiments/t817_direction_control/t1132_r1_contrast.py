"""Post hoc count of signed-distance witnesses only. No simulator or change of cutoff."""
from pathlib import Path
from collections import Counter
import sys,time,fcntl,subprocess,traceback
import t1091_r1_exporter as x
R=x.RUNS;O=R/'t1132_pose_error_recovery';T=R/'t1131_clearance'
PLAN=O/'CONTRAST_PLAN.json'
BASE=dict(physics=0,policy_queries=0,actor_gate='NO-GO',**x.BASE)
def past(d):
    p=Path('/proc',str(d['pid']),'stat')
    assert not p.exists() or int(p.read_text().rsplit(')',1)[1].split()[19])!=d['ticks']
def register(g):
    assert not list(O.glob('CONTRAST*'))
    a=x.read(O/'INDEPENDENT.json');past(a)
    assert a['status']=='PASS_RECONSTRUCTION' and a['pose_gate']=='FAIL'
    assert x.sha(O/'RESULT.json')==a['result'] and x.sha(O/'CASES.json')==a['cases']
    files=[*O.iterdir(),T/'CASES.json',T/'WHEEL_CASES.json',T/'WHEEL_RESULT.json',T/'WHEEL_INDEPENDENT.json',
           x.DOC/'T1132_R1_CONTRAST.md',Path(__file__).resolve(),x.HERE/'t1132_r1_contrast_audit.py',
           x.HERE/'t1132_r1_independent.py',x.HERE/'t1091_r1_exporter.py']
    pins={str(p.relative_to(x.ROOT)):x.sha(p) for p in files};prior=x.read(O/'READOUT_PLAN.json')['pins']
    assert all(k not in prior or h==prior[k] for k,h in pins.items())
    x.write(PLAN,dict(pins=pins,episodes=192,slots=384,posthoc=True,seconds=120,static_forward=0,resources=g.stats(),**BASE,**x.identity()))
def run(g):
    reg=x.read(PLAN);past(reg)
    for k,h in reg['pins'].items():g.check();assert x.sha(x.ROOT/k)==h
    x.write(O/'CONTRAST_START.json',dict(plan=x.sha(PLAN),**BASE,**x.identity()))
    d=x.read(O/'CASES.json');c=x.read(T/'CASES.json');w=x.read(T/'WHEEL_CASES.json')
    assert len(d)==384 and len(c)==len(w)==192
    rear={k:d[k+':1'] for k in c if d[k+':1']['values'] is not None}
    def tally(v):
        return dict(n=len(v),below=[sum(z['values']['coalitions'][i]<.05 for z in v) for i in range(8)])
    fn={k:r for k,r in rear.items() if r['label']=='FN'}
    counts={'rear_FN':tally(list(fn.values())),'joint_FN':tally([r for r in fn.values() if r['joint']=='FN']),
            'rear_TN':tally([r for r in rear.values() if r['label']=='TN'])}
    exceptions={k:r['values']['coalitions'] for k,r in fn.items() if max(r['values']['coalitions'][1],r['values']['actual'])>=.05}
    counter={}
    for key in ['*','O','M','N','L','R','ON','OL','OR','MN','ML','MR']:
        rows={k:w[k]['minimum'] for k,r in rear.items() if key in ('*',r['side'],r['arm'],r['side']+r['arm'])}
        pos=[(v,k) for k,v in rows.items() if rear[k]['kind']=='event']
        neg=[(v,k) for k,v in rows.items() if rear[k]['kind']=='horizon']
        assert len(pos)+len(neg)==len(rows)
        a=max(pos,default=None);b=min(neg,default=None)
        counter[key]=dict(n_pos=len(pos),n_neg=len(neg),largest_pos=a,smallest_neg=b,overlap=(a[0]>=b[0] if a and b else None))
    extra={k:min(900,r['steps'])-max([600]+[d[k+':'+str(j)]['target'] or 0 for j in (0,1)]) for k,r in c.items()}
    assert min(extra.values())==0 and sum(extra.values())==x.read(O/'INDEPENDENT.json')['lines']-x.read(O/'RESULT.json')['lines']
    x.write(O/'CONTRAST.json',dict(counts=counts,exceptions=exceptions,scalar=counter,read_deviation={k:v for k,v in extra.items() if v},
       extra=sum(extra.values()),plan=x.sha(PLAN),start=x.sha(O/'CONTRAST_START.json'),resources=g.stats(),**BASE,**x.identity()))
    print(counts,counter['*'],len(exceptions),sum(extra.values()))
if __name__=='__main__':
    with x.locked(),(R.parent/'.stage_native_exclusive.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not subprocess.check_output(['systemctl','--user','list-units','stage*.service','--state=running','--no-legend'],text=True).strip()
        assert not (O/'STOP').exists() and not (O/'CONTRAST_START.json').exists()
        try:{'register':register,'count':run}[sys.argv[1]](x.Guard())
        except BaseException:
            x.write(O/f'CONTRAST_ERROR_{time.time_ns()}.json',dict(trace=traceback.format_exc(),**BASE,**x.identity()))
            raise

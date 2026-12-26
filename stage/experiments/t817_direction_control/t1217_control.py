"""T1217 one-shot gate. The control process never opens outcomes before the dual seal."""
from t1178_control import *
from t1216_correction import ancestry
from t1215_control import check,agree
from t1215_score import score,same
DOC=D/'T1217_HISTORY_PROTOCOL.md'
OUT=R/'t1217_history'
PRIOR=R/'t1216_correction'
T=R/'t1215_translation'
STATUS='64c4ee972f03c688a5f776821a04f789c511cc7d08bcba68b02488ca59e7c546'
ROLES='COLDH5 COLD5 MAINH5 MAIN5 CHECK5 COLDH6 COLD6 MAINH6 MAIN6 CHECK INDEPENDENT MAIN RESULT'.split()
def freeze():
    pins,ids,source=ancestry(PRIOR,'c0e071b2f2ec3835182f628da78183800855a54bded9d4c66c6ce52883d2c189')
    test=D/'T1217_SYNTHETIC.json';a=D/'T1217_FIXTURE_START.json'
    assert sha(test)=='26c86a8f9a75ee8113fc9ea60e4c925bf2fe6b63bdece26c15c662921e0b9684'
    info=load(test);verify(info['sources'])
    assert info['sources']==load(a)['sources'] and info['real_rows']==0 and info['steps']==32400
    ids.add((info['pid'],info['ticks']))
    for key,v in info['sources'].items():assert pins.setdefault(key,v)==v
    for f in (a,test,Path(__file__).resolve()):pins[rel(f)]=sha(f)
    assert len(source['files'])==572 and len(source['blocks'])==143
    return pins,ids,source
def inspect_history(out,role):
    k=5 if role=='CHECK5' else 6
    h,j=[load(out/(s+'H'+str(k)+'.json')) for s in ('COLD','MAIN')]
    assert h['keys']==j['keys'] and h['index']==j['index'] and h['internal_steps']==j['internal_steps']
    assert h['wall_ns']<load(out/f'COLD{k}_START.json')['wall_ns']<load(out/f'MAINH{k}_START.json')['wall_ns']
    assert j['wall_ns']<load(out/f'MAIN{k}_START.json')['wall_ns']
    assert list(h['arrays'].values())==list(j['arrays'].values())
    for f in (h,j):
        verify(f['arrays']);assert not f['labels_read'] and not f['read_other']
    check(out,role)
def paired(v,route):
    # Compare only after both forecast seals and both complete scores exist.
    t=load(T/(route+'.json'))['findings']
    audit=load(PRIOR/(route+'.json'))['findings']
    keys=set(t['pairs']);assert keys==set(v['pairs'])==set(audit['pairs'])
    if route=='INDEPENDENT':
        before={k for k in keys if audit['pairs'][k][1]}
        now={k for k in keys if same(v['pairs'][k]['Q'],v['pairs'][k]['G'])}
        left=set(audit['progress'])-before
        lost={k for k in keys-before if audit['pairs'][k][0]}
    else:
        before={k for k,w in t['pairs'].items() if w['correct']}
        now={k for k,w in v['pairs'].items() if w['correct']}
        left=set(t['progress35'])-before;lost=set(t['groups']['old818']['lost'])
    assert (len(before),len(left),len(lost))==(825,15,14)
    groups=dict(remaining15=left,lost14=lost,other4=keys-before-left-lost,protected825=before,total=keys)
    data={}
    for name,s in groups.items():
        data[name]=dict(n=len(s),correct=len(s&now),fixed=sorted((s-before)&now),lost=sorted((s&before)-now),failed=sorted(s-now))
    b='T1097-F0062-V1:31'
    hi=v['pairs'][b+':23'];interaction=v['inter'][b]
    def trace(row):return {k:[row[k][j] for j in (0,1,5,10,11,12)] for k in ['truth','pred']}
    risk=v['risk']
    negatives=[n for n,r in risk.items() if r['group']=='none']
    false={j:sorted(n for n in negatives if risk[n][j]['event']!='none') for j in ['5','6']}
    extra=dict(keep825=before<=now,fix15=left<=now,fix14=lost<=now,
        timely149=v['timely']['new']==149,
        high_total=hi['correct'],interaction_total=interaction['correct'],
        B1128_full=risk['T1097-F0062-V1-B1128']['5']['exact'],
        B1150_B1021=all(not any(n.endswith(('B1150','B1021')) for n in bank) for bank in false.values()))
    return dict(groups=data,extra=extra,fp=false,high=trace(hi),interaction=trace(interaction),
                old_metrics=t['metrics'],lost_alerts=sorted(n for n,w in risk.items() if t['risk'][n]['timely'] and not w['timely']))
def result(out):
    x,y=[load(out/(p+'.json')) for p in ['INDEPENDENT','MAIN']]
    assert x['wall_ns']<load(out/'MAIN_START.json')['wall_ns'] and x['gate']==y['gate']==sha(out/'CHECK.json')
    v=y['findings'];stat=agree(x['findings'],v)
    a=paired(x['findings'],'INDEPENDENT');b=paired(v,'MAIN');post=agree(a,b)
    focus={n:w for n,w in v['risk'].items() if w['group']=='last' or n.endswith(('B1021','B1128','B1129','B1150','B1151','B1172','B1106','B1107'))}
    steps={s:load(out/(s+'.json'))['internal_steps'] for s in ROLES[:9] if not s.startswith('CHECK')}
    assert sum(steps.values())<=14032800
    summary={k:z for k,z in v.items() if k not in ('pairs','inter','risk')}
    failed=sorted(k for k,p in {**v['gates'],**b['extra']}.items() if not p)
    finish(out,'RESULT','TRAIN_HISTORY_DIAGNOSTIC',summary=summary,comparison=stat,delta_comparison=post,
        versus_T1215=b,focus=focus,failed=failed,steps=steps,internal_steps=sum(steps.values()),
        synthetic_steps=32400,original_648='NOT_TESTED',blind=False,training_authorized=False,development=0,
        external_gates='NOT PASSED: independent calibration/Q, support, gradients, risk-return direction, front/rear, two-person 50 mm, unseen layouts',
        checks={s:sha(out/(s+'.json')) for s in ROLES[:-1]})
def run(role):
    out=start(role);assert out==OUT
    if role in ('CHECK5','CHECK'):inspect_history(out,role)
    elif role in ('INDEPENDENT','MAIN'):score(role,out)
    elif role=='RESULT':result(out)
    else:
        from t1217_forecast import history,forecast
        (history if 'H' in role else forecast)(role,out)
if __name__=='__main__':
    if os.environ.get('STAGE_ROLE'):run(os.environ['STAGE_ROLE'])
    elif sys.argv[1:]==['--register-once']:
        launch('T1217',OUT.name,DOC,STATUS,freeze,[[s,'t1217_control.py'] for s in ROLES],dict(
            MiB=128,seconds=1950,per_role=150,steps_cap=14032800,synthetic_steps=32400,TRAIN=572,folds=5,
            training_authorized=False,tie=1e-10,tolerance=1e-9,workers=[8,9,10,11,12,13,15]))
    else:raise SystemExit('single registered entry only')

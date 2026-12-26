"""One-shot supplement, compatible with the original R3A closeout."""
from t1205_r3a_roles import *
import math
SCRIPT=Path(__file__).resolve()
PRE=R/'t1205_body_yaw_rear_tilt_r3a_preflight'
def group(r):
    if r['event']=='none':
        assert r['length']==300
        return 'complete_none'
    if r['event']=='front':
        assert r['length']<300
        return 'front'
    return 'last_rear' if r['length']==300 else 'early_rear'

def summary(data):
    arms=data['rows']
    err=data['errors']
    assert len(arms)==572 and len(err)==578
    assert err['all']['terminal']['points']==384 and err['all']['prefix']['points']==482808-572*600
    groups={g:[n for n,r in arms.items() if group(r)==g] for g in COUNTS}
    assert {g:len(v) for g,v in groups.items()}==COUNTS
    groups['all']=list(arms)
    fail={}
    def inspect(r,m):
        v=r['methods'][m]
        pre=v['first']
        t=r['target']
        flags=[]
        for p,h in enumerate(pre):
            if t[p]:
                if h==0:
                    flags.append('miss')
                    flags.append('post_terminal_only' if v['entire'][p] else 'absent_entire')
                elif h<t[p]:flags.append('early')
                else:assert h==t[p]
            elif h:flags.append('competition' if any(t) else 'false_alarm')
        assert (pre==t)==(not flags)
        return flags
    counts={}
    for m in METHODS:
        fail[m]={n:inspect(r,m) for n,r in arms.items() if r['methods'][m]['first']!=r['target']}
        counts[m]={}
        for g,keys in groups.items():
            z=[fail[m].get(k,[]) for k in keys]
            counts[m][g]=dict(n=len(z),exact=z.count([]),**{f:sum(f in a for a in z) for f in
                ['miss','early','competition','false_alarm','post_terminal_only','absent_entire']})
    def diff(a,b):
        a=set(a);b=set(b)
        return dict(new=sorted(b-a),fixed=sorted(a-b),persistent=sorted(a&b))
    changes={m:diff(fail['base'],fail[m]) for m in METHODS[1:]}
    anywin={}
    for m in ['t1202','base','joint']:
        def alert(n):
            r=arms[n]
            return r['t1202_alert'] if m=='t1202' else any(r['methods'][m]['first'])
        anywin[m]={g:[k for k in keys if alert(k)] for g,keys in groups.items() if g!='all'}
    transitions={g:diff(anywin['t1202'][g],anywin['joint'][g]) for g in ['complete_none','last_rear']}
    def change(x,y):
        return 'tie' if abs(x-y)<=1e-10 else ('better' if y<x else 'worse')
    components={}
    for w in ['prefix','terminal']:
        rows=err['all'][w]
        parts={}
        for i,k in enumerate(['y_mm','yaw_mrad','left_elevation_mrad','right_elevation_mrad']):
            parts[k]={}
            for j,metric in enumerate(['mae','rmse']):
                def label(a):
                    row=err[a][w]['values'][i]
                    return change(row[j],row[j+2])
                vals=rows['values'][i]
                changes0=[label(n) for n in arms if w in err[n]]
                parts[k][metric]=dict(base=vals[j],joint=vals[j+2],result=label('all'),
                   folds=[label('fold_'+str(f)) if w in err['fold_'+str(f)] else 'unmeasured' for f in range(5)],
                   arms={s:changes0.count(s) for s in ['better','worse','tie']})
        components[w]=parts
    wins=sum(t['result']=='better' for v in components.values() for q in v.values() for t in q.values())
    focus=load(A/'COLD_SCORE_RESULT.json')['focus']
    assert len(focus)==9
    return dict(group_counts=counts,failures=fail,relative_to_t1185=changes,window_alerts=anywin,
                t1202_to_joint_alert_sets=transitions,components=components,strict_wins=wins,required=16,
                joint_gate=bool(wins==16 and not fail['joint']),focus={n:arms[n] for n in focus},
                units='gaps m, step 2 ms, components mm/mrad',people=['front','rear'],
                matrix_columns=['base_mae','base_rmse','joint_mae','joint_rmse'],training_authorized=False)

def verify_seals():
    assert sha(A/'REGISTRATION.json')=='8c020a06ff304359e7e366781142a554a1dc9633040c0ec4b8107cb6decc8a69'
    assert sha(A/'CLOSEOUT.json')=='00f2d4bb2a94d75b8dbb5bc8b217acedd06d735e427463b889e7de4f4d10cfdf'
    assert sha(T)=='9a3df63c3b4e7d8031d37d5bae8d42a82d0b8543cfe89d2773b00388f65aeb7f'
    r=load(A/'REGISTRATION.json')
    c=load(A/'CLOSEOUT.json')
    assert sha(S)==r['prior_status'] and c['registration']==sha(A/'REGISTRATION.json')
    assert not (A/'STOP').exists() and not list(A.glob('FAILURE*'))
    verify(r['pins']);verify(c['completed']);verify(r['source']['parent_manifest'])
    orig=load(P/'REGISTRATION.json')
    assert r['source']['source']==orig['source']
    ts=[]
    for stage in ['CHECK_BASE','CHECK_FIT','CHECK_GAP']:
        e=load(P/(stage+'.json'))
        assert e['status']=='SEALED' and not e['grid_labels'] and max(e['max_abs'].values())<=1e-9
        verify(e['snapshot'])
        ts.append(e['wall_ns'])
    assert ts[0]<ts[1]<ts[2]<r['wall_ns']<load(A/'COLD_SCORE_START.json')['wall_ns']<c['wall_ns']
    assert {rel(arm(v)):orig['pins'][rel(arm(v))] for v in orig['source']['files']['grid'].values()}==r['source']['label_hashes']
    verify(orig['pins'])
    return r,c

def child(role):
    assert role in ROLES and sha(ADD)==os.environ['SUP_PIN']
    s=load(ADD)
    assert not (A/(role+'.json')).exists()
    verify(s['locked_files'])
    before=health()
    r,c=verify_seals()
    begin=who()
    if role=='SUP_CHECK':
        rec=[load(A/(x+'.json')) for x in ROLES[:2]]
        assert rec[0]['wall_ns']<rec[1]['before']['wall_ns']
        compare=stat()
        match(rec[0]['data'],rec[1]['data'],compare)
        detail=summary(rec[0]['data'])
        val=dict(comparison=compare,summary=detail,status='MATCH',score_hashes=[sha(A/(t+'.json')) for t in ROLES[:2]])
    else:
        if role=='SUP_COLD':assert not (A/'SUP_MAIN_START.json').exists()
        data,oldstat,prior=route(role[4:],r)
        val=dict(data=data,t1185_agreement=oldstat,prior_agreement=prior,status='POST_SEAL_ONLY',
                 ticks=482808,reads_other_supplement=False)
        val['tick_rows']=val.pop('ticks')
    put(A/(role+'.json'),dict(**BASE,**who(),**val,role=role,registration=sha(ADD),before=before,
               after=health(),label_barrier=begin,physics=0,policy_queries=0))
def launch():
    with locked():
        assert not list(A.glob('SUP*')) and not (A/'RECEIPT.sha256').exists()
        initial=health()
        r,c=verify_seals()
        pairs=r['retired']+[[r['pid'],r['ticks']]]+[[load(A/(x+'.json'))[key] for key in ('pid','ticks')] for x in r['roles']]
        retire(pairs)
        inputs={rel(f):sha(f) for f in [*A.iterdir(),*PRE.iterdir(),T,SCRIPT,E/'t1205_r3a_roles.py']}
        assert len(list(PRE.glob('FAILURE*')))==2
        put(ADD,dict(**BASE,**who(),task='T1205-R3A supplemental audit',protocol=rel(T),prior_status=sha(S),
            admission=initial,retired=pairs,locks=[rel(p) for p in LOCKS],locked_files=inputs,
            ordered_roles=ROLES,limit_seconds=450,role_seconds=150,additional_MiB=48,
            read_limits_per_scoring_route=dict(logs=572,ticks=482808),training_authorized=False))
        start_time=time.monotonic()
        new={rel(ADD):sha(ADD)}
        phase='setup'
        try:
            for phase in ROLES:
                check=health()
                verify(inputs);verify(new);retire(pairs)
                assert not (A/'STOP').exists() and sha(S)==r['prior_status']
                put(A/(phase+'_START.json'),dict(**check,registration=sha(ADD)))
                env=dict(os.environ,SUP_PIN=sha(ADD),CUDA_VISIBLE_DEVICES=DEVICE if phase=='SUP_MAIN' else '',
                         CUDA_CACHE_DISABLE='1',TORCH_DEVICE_BACKEND_AUTOLOAD='0')
                proc=subprocess.run([sys.executable,'-B',str(SCRIPT),phase],env=env,capture_output=True,text=True,timeout=150)
                if proc.returncode:
                    raise RuntimeError((proc.returncode,proc.stdout,proc.stderr))
                target=A/(phase+'.json')
                obj=load(target)
                assert obj['role']==phase and obj['registration']==sha(ADD) and obj['cpu']==[14]
                pairs.append([obj['pid'],obj['ticks']]);retire(pairs)
                for f in [target,A/(phase+'_START.json')]:new[rel(f)]=sha(f)
                assert bytes_used(A)-c['bytes_before_close']<48*2**20
                print(phase,obj['status'],new[rel(target)],flush=True)
            verify(new);verify(inputs)
            end=health()
            elapsed=time.monotonic()-start_time
            assert elapsed<=450
            put(A/'SUP_CLOSEOUT.json',dict(**BASE,**end,completed=new,retired=pairs,
                attempts={x:1 for x in ROLES},elapsed_s=elapsed,prior_stage_seconds=(c['wall_ns']-r['wall_ns'])/1e9))
        except BaseException:
            put(A/('SUP_FAILURE_'+str(time.time_ns())+'.json'),dict(**BASE,**who(),phase=phase,trace=traceback.format_exc()))
            raise

if __name__=='__main__':
    if len(sys.argv)==1:launch()
    else:child(sys.argv[1])

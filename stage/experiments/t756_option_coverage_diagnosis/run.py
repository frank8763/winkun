"""Bounded saved-array diagnosis only: no actor, training or native imports."""
from pathlib import Path
import fcntl,gzip,hashlib,importlib.util,json,math,os,subprocess,sys,time,traceback
import numpy as np
ROOT=Path(__file__).resolve().parents[3];HERE=Path(__file__).resolve().parent
OUT=ROOT/'stage/runs/t756_option_coverage_diagnosis';DOC=ROOT/'stage/docs/weekend_20261127_29/t756';WEEK=DOC.parent

def module(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
K=module('t756_pure_codec',ROOT/'stage/experiments/t754_protected_option_validation/t754_codec.py')
G=module('t756_existing_gate',ROOT/'stage/experiments/t753_protected_option_initiation/t753_geometry.py')
Resources=module('t756_resource_metadata',ROOT/'stage/experiments/t698_cross_representation_success/t698_resources.py')
def read(p):return json.loads(Path(p).read_text())
def save(p,v):
    p=Path(p);q=Path(str(p)+'.writing');q.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');q.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def used(p):return sum(f.stat().st_size for f in Path(p).rglob('*') if f.is_file())
def exits():
    units=read(WEEK/'REGISTERED_UNITS.json')['units']
    units=[u for u in units if not u.startswith('stage-t756')]
    v=subprocess.check_output(['systemctl','--user','show',*units,'-p','Id','-p','MainPID','-p','ActiveState'],text=True)
    assert all('MainPID=0' in x and 'ActiveState=active' not in x for x in v.strip().split('\n\n'))
    assert read(WEEK/'t755/POST_FINALIZER_CHECK.json')['state']=='VERIFIED_COMPLETE_ALL_UNITS_AND_FINALIZER_EXITED'

def catalog():
    p=read(ROOT/'stage/experiments/t755_heldout_option_generalization/protocol.json')
    jobs={j['id']:j for j in p['jobs']};allrows=[]
    for arm in ['normal','latched']:
        folder=ROOT/'stage/runs/t755_heldout_option_generalization'/arm
        assert read(folder/'audit.json')['state']=='PASS'
        for line in gzip.decompress((folder/'cases.jsonl.gz').read_bytes()).decode().splitlines():
            r=json.loads(line)
            if r['exact']:continue
            ref=r['request'].pop('_job_reference');j=jobs[r['job_id']]
            h=hashlib.sha256(json.dumps(j,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
            assert ref==dict(id=j['id'],sha256=h);r['request']['job']=j;r['arm']=arm;allrows.append(r)
    assert len(allrows)==16
    return p,allrows

def register():
    exits();assert not OUT.exists() and not (DOC/'REGISTERED.json').exists()
    assert G.contract()['state']=='PASS' and K.selftest()['state']=='PASS'
    assert (DOC/'PRIMARY_REVIEW.md').exists();p,rows=catalog();auth=read(WEEK/'AUTHORIZATION.json');now=time.time()
    files={str(f):sha(f) for f in HERE.glob('*.py')}
    for f in [DOC/'PLAN.md',DOC/'PRIMARY_REVIEW.md',DOC/'AUTHORIZATION.json',ROOT/'stage/experiments/t755_heldout_option_generalization/protocol.json',
              ROOT/'stage/experiments/t754_protected_option_validation/t754_codec.py',ROOT/'stage/experiments/t753_protected_option_initiation/t753_geometry.py',
              ROOT/'stage/experiments/t698_cross_representation_success/t698_resources.py',ROOT/'stage/runs/t753_unexecuted_helper_recovery/live_geometry.npz',
              ROOT/'stage/experiments/t753_protected_option_initiation/protocol.json',WEEK/'t755/POST_FINALIZER_CHECK.json']:
        files[str(f)]=sha(f)
    for arm in ['normal','latched']:
        for name in ['cases.jsonl.gz','audit.json','summary.json']:
            f=ROOT/'stage/runs/t755_heldout_option_generalization'/arm/name;files[str(f)]=sha(f)
    for r in rows:
        assert sha(r['path'])==r['sha256'];files[r['path']]=r['sha256']
    reserved=dict(science_seconds=240,audit_seconds=180,physics=0,commands=4,Actor_per_role=0,Value_per_role=0,closed_form_per_role=0,max_bytes=2*2**20)
    registry=read(WEEK/'STUDY_REGISTRY.json');assert not any(x['id'].startswith('T756') for x in registry['studies'])
    for k,cap in [('science_seconds',100000),('audit_seconds',30000),('physics',250000000),('commands',16000)]:
        assert sum(x['reserved'].get(k,0) for x in registry['studies'])+reserved[k]<=cap
    assert used(ROOT/'stage/runs')+reserved['max_bytes']+auth['margin_bytes']<auth['admission_bytes']
    OUT.mkdir();entries=[[f,h,Path(f).stat().st_size,Path(f).stat().st_mtime_ns] for f,h in sorted(files.items())]
    protocol=dict(id='T756_OPTION_COVERAGE_DIAGNOSIS',registration=now,absolute_all_stop=min(now+420,auth['absolute_all_stop']),
        inputs=entries,reserved=reserved,mean=p['input_mean'],scale=p['input_scale'],zero_native=True,zero_model_forward=True)
    save(HERE/'protocol.json',protocol);save(OUT/'protocol.json',protocol)
    registry['studies'].append(dict(id=protocol['id'],state='REGISTERED',root=str(OUT),docs=str(DOC),reserved=reserved,
        authorization='user restarted weekend experiments after T755, one bounded diagnosis plus at most one dependent fixed neural diagnostic'))
    save(WEEK/'STUDY_REGISTRY.json',registry);save(DOC/'REGISTERED.json',dict(state='REGISTERED',epoch=now,inputs=len(entries),reserved=reserved))

def guard(p,full=False):
    assert time.time()<p['absolute_all_stop'];Resources.resources()
    assert sha(HERE/'protocol.json')==sha(OUT/'protocol.json') and used(OUT)<p['reserved']['max_bytes']
    for f,h,size,stamp in p['inputs']:
        st=Path(f).stat();assert (st.st_size,st.st_mtime_ns)==(size,stamp),f
        if full:assert sha(f)==h,f

def calculate(p,independent=False):
    _,rows=catalog();mean=np.asarray(p['mean'],np.float64);scale=np.asarray(p['scale'],np.float64)
    proof=read(ROOT/'stage/experiments/t753_protected_option_initiation/protocol.json')['normalizer_hashes']
    assert G.typed_hash(mean)==proof['mean'] and G.typed_hash(scale)==proof['scale']
    with np.load(ROOT/'stage/runs/t753_unexecuted_helper_recovery/live_geometry.npz',allow_pickle=False) as z:
        centers=z['centers'];radii=z['radii'].astype(np.float64)
    result=[]
    for row in rows:
        guard(p);assert sha(row['path'])==row['sha256']
        a,_=K.decode(Path(row['path']).read_bytes(),row['record_reference']);n=len(a['states'])
        f=G.features(a,mean,scale)
        d=G.independent_distances2(f,centers) if independent else G.distances2(f,centers)
        ratio=np.sqrt(d)/radii;minimum=ratio.min(axis=1);nearest=ratio.argmin(axis=1)
        before=np.r_[0,np.cumsum(a['native_counts'][:-1])]*.002;after=np.cumsum(a['native_counts'])*.002
        poses=np.vstack([a['poses'],a['next_poses'][-1]])
        unsafe=np.where((abs(poses[:,:2])>7).any(axis=1))[0]
        first_unsafe=int(unsafe[0]) if len(unsafe) else n
        tick=0;last=0;reference=None;predicate=[];modes=[];signals=[];supports=[];mode=False
        for i,state in enumerate(a['states']):
            distance=10.*float(state[48]);previous=int(round(100.*float(state[119])))
            if i==0:assert previous==0;reference=distance
            else:assert previous==int(a['native_counts'][i-1])
            tick+=previous
            if distance<=reference-.05:reference=distance;last=tick
            pred=distance>.3 and (distance<=2. or tick-last>=2000);available=bool((ratio[i]<1.).any())
            signal=pred and available;mode=mode or signal
            predicate.append(pred);supports.append(available);signals.append(signal);modes.append(mode)
        pred=np.asarray(predicate);avail=np.asarray(supports);sig=np.asarray(signals);mode=np.asarray(modes)
        if row['arm']=='latched':
            assert np.array_equal(avail,a['gate_support'].astype(bool)) and np.array_equal(sig,a['gate_signal'].astype(bool))
            assert np.array_equal(mode,a['gate_mode'].astype(bool))
        eligible=np.where(pred&(np.arange(n)<first_unsafe))[0]
        near=int(eligible[np.argmin(minimum[eligible])]) if len(eligible) else None
        first=int(np.where(sig)[0][0]) if sig.any() else None
        record=dict(id=row['job_id'],arm=row['arm'],safe=bool(row['success'] and not row['collision'] and not row['field_boundary']),
            collision=row['collision'],timeout=row['timeout'],boundary=row['field_boundary'],decisions=n,
            terminal_seconds=float(after[-1]),terminal_distance_m=float(row['remaining_m']),
            first_boundary_seconds=float(before[first_unsafe]) if first_unsafe<n else (float(after[-1]) if len(unsafe) else None),
            support_decisions=int(avail.sum()),predicate_decisions=int(pred.sum()),predicate_before_unsafe=int(len(eligible)),
            first_signal_index=first,first_signal_seconds=float(before[first]) if first is not None else None,
            minimum_support_radius_ratio=float(minimum.min()),closest_any_index=int(minimum.argmin()),
            closest_eligible_index=near,closest_eligible_seconds=float(before[near]) if near is not None else None,
            closest_eligible_radius_ratio=float(minimum[near]) if near is not None else None,
            closest_eligible_center=int(nearest[near]) if near is not None else None,
            first_predicate_index=int(eligible[0]) if len(eligible) else None,
            first_predicate_seconds=float(before[eligible[0]]) if len(eligible) else None,
            classification='activated' if first is not None else 'no_predicate_before_unsafe' if not len(eligible) else 'predicate_but_outside_fixed_support',
            source_sha256=row['sha256'])
        if near is not None:
            delta=f[near]-centers[nearest[near]]
            record.update(closest_hidden_distance_squared=float(np.sum(delta[:64]**2)),
                closest_observation_distance_squared=float(np.sum(delta[64:]**2)),closest_radius=float(radii[nearest[near]]))
        result.append(record)
    # Full normal-vs-candidate physical equality for never-activated cases.
    paired=[]
    for job in read(ROOT/'stage/experiments/t755_heldout_option_generalization/protocol.json')['jobs']:
        by={r['arm']:r for r in rows if r['job_id']==job['id']};rec=next(x for x in result if x['id']==job['id'] and x['arm']=='latched')
        a,_=K.decode(Path(by['normal']['path']).read_bytes());b,_=K.decode(Path(by['latched']['path']).read_bytes())
        first=rec['first_signal_index'];length=first if first is not None else len(a['states'])
        keys=['states','actions','native_counts','poses','next_poses','hidden_before','history_poses','history_goals','history_times']
        for key in keys:assert K.same(a[key][:length],b[key][:length]),(job['id'],key)
        paired.append(dict(id=job['id'],identical_pre_entry_decisions=length,never_entered=first is None,
            whole_baseline_physical_equal=first is None,first_signal=first))
    return dict(rows=result,paired=paired,zero_native=0,zero_forward=0,zero_optimizer=0,new_geometry=0,
        normalizer_matches_existing_audited_hashes=True,independent=independent)

def main():
    exits();p=read(OUT/'protocol.json');start=time.time();guard(p,True)
    source=read(DOC/'LOCAL_SOURCE_SNAPSHOT.json')
    assert source['tree']==subprocess.check_output(['git','rev-parse','HEAD^{tree}'],text=True).strip()
    assert not (OUT/'MAIN_STARTED.json').exists();save(OUT/'MAIN_STARTED.json',dict(pid=os.getpid(),epoch=start))
    lock=(ROOT/'stage/runs/.stage_writer.lock').open('a+b');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    try:save(OUT/'analysis.json',calculate(p));guard(p,True)
    finally:fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
    save(OUT/'summary.json',dict(state='COMPLETE',pid=os.getpid(),seconds=time.time()-start,physics=0,commands=0,Actor=0,Value=0,optimizer=0))

def audit():
    p=read(OUT/'protocol.json');guard(p,True);s=read(OUT/'summary.json');assert not Path('/proc',str(s['pid'])).exists()
    start=time.time();actual=calculate(p,True);original=read(OUT/'analysis.json')
    # Different summation order must preserve every selected event and verdict;
    # floating distance diagnostics are compared with explicit tolerance.
    for a,b in zip(actual['rows'],original['rows']):
        assert a.keys()==b.keys()
        for k,v in a.items():
            if isinstance(v,float):assert math.isclose(v,b[k],rel_tol=1e-10,abs_tol=1e-12),(k,v,b[k])
            else:assert v==b[k],(k,v,b[k])
    assert actual['paired']==original['paired'];guard(p,True)
    save(OUT/'audit.json',dict(state='PASS',all16records_independent_reduction=True,all_gate_events_match_logged=True,
        main_exited=True,new_native=0,new_optimizer=0,seconds=time.time()-start))

if __name__=='__main__':
    try:globals()[sys.argv[1]]()
    except BaseException:
        save(DOC/('FAILURE_'+sys.argv[1]+'.json'),dict(epoch=time.time(),error=traceback.format_exc(),originals_preserved=True));raise

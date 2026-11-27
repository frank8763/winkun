"""Stage T753: finite geometry qualification only, never native navigation.

The native integration-ablation remains a separately admitted T754 proposal.
No radius retry, center dropping, model training, or automatic next study.
"""
from pathlib import Path
import fcntl, gzip, importlib.util, json, os, shutil, signal, subprocess, sys, time, traceback
ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OUT = ROOT/'stage/runs/t753_protected_option_initiation'
DOC = ROOT/'stage/docs/weekend_20261127_29/t753'
WEEK = DOC.parent
UNIT = 'stage-t753.service'
sys.path.insert(0, str(HERE))
import t753_geometry as G
read, sha = G.read, G.sha


def save(path, value):
    path = Path(path); tmp = Path(str(path)+'.writing')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n'); tmp.replace(path)


def used(folder):
    return sum(p.stat().st_size for p in Path(folder).rglob('*') if p.is_file())


def unit_stopped(unit):
    r = subprocess.run(['systemctl','--user','show',unit,'-p','MainPID','-p','ActiveState'], capture_output=True, text=True)
    assert 'MainPID=0' in r.stdout and ('ActiveState=inactive' in r.stdout or 'ActiveState=failed' in r.stdout), (unit,r.stdout)


def previous():
    s=importlib.util.spec_from_file_location('t753_all_historical_stop_guard', ROOT/'stage/experiments/t752_recovery_retention18/run.py')
    c=importlib.util.module_from_spec(s); s.loader.exec_module(c); c.stopped()
    assert read(WEEK/'t752/FINAL_CHECK.json')['state']=='VERIFIED_COMPLETE_ALL_STOPPED'
    for name in ['DRIVER_STARTED.json']:
        assert not Path('/proc',str(read(ROOT/'stage/runs/t752_recovery_retention18'/name)['pid'])).exists()
    for unit in ['stage-t752.service','stage-t752-offline-finalizer.service','stage-t753-metadata-inventory.service']:
        unit_stopped(unit)
    sys.path.insert(0,str(HERE))
    return c


def stopped():
    c=previous()
    for unit in [UNIT,'stage-t753-preflight.service','stage-t753-preflight-finish.service','stage-t753-helper-test.service']:
        unit_stopped(unit)
    if Path(sys.argv[0]).name!='offline_finalize.py': unit_stopped('stage-t753-offline-finalizer.service')
    if (OUT/'DRIVER_STARTED.json').exists():
        sealed=read(OUT/'SEALED.json')
        assert sealed['all_scientific_processes_stopped'] and sealed['helper_stopped']
        assert all(not Path('/proc',str(pid)).exists() for pid in sealed['scientific_pids']+[read(OUT/'DRIVER_STARTED.json')['pid']])
    return c


def protocol():
    p=read(OUT/'protocol.json'); ref=p['_input_manifest']
    assert sha(ref['path'])==ref['sha256']
    return p


_outside=None
def verify(p, force=False):
    global _outside
    assert time.time()<p['absolute_all_stop']
    assert sha(OUT/'protocol.json')==sha(HERE/'protocol.json')
    own=used(OUT); assert own<p['max_bytes']
    if _outside is None or force:
        outside=sum(used(x) if x.is_dir() else x.stat().st_size for x in (ROOT/'stage/runs').iterdir() if x!=OUT)
        if _outside is not None: assert outside==_outside,'Another Stage output changed during exclusive qualification'
        _outside=outside
    assert own+_outside+p['margin_bytes']<p['admission_bytes']
    assert own+_outside<p['hard_bytes'] and shutil.disk_usage(ROOT).free>p['free_min_bytes']
    for f,h,size,stamp in read(p['_input_manifest']['path']):
        q=Path(f); stat=q.stat(); assert [stat.st_size,stat.st_mtime_ns]==[size,stamp]
        if force: assert sha(q)==h,'Locked source changed'


def role(name):
    import numpy as np
    p=protocol(); verify(p,True)
    assert time.time()<p['absolute_learning_stop']
    os.sched_setaffinity(0,{15})  # no legacy module imported in a scientific role
    assert os.sched_getaffinity(0)=={15}
    import torch, io
    torch.set_num_threads(1); torch.use_deterministic_algorithms(True)
    def forbidden(*args,**kwargs): raise AssertionError('T753 forbids actor/native/gradient/optimizer work')
    torch.nn.Module.__call__=forbidden; torch.Tensor.backward=forbidden; torch.autograd.grad=forbidden
    torch.optim.Adam.step=forbidden
    model=p['normal_model']; assert sha(model['path'])==model['sha256']
    state=torch.load(io.BytesIO(gzip.decompress(Path(model['path']).read_bytes())),map_location='cpu',weights_only=False)['joint_state']['actor']
    mean=state['mean'].numpy().copy(); scale=state['scale'].numpy().copy()
    assert G.typed_hash(mean)==p['normalizer_hashes']['mean'] and G.typed_hash(scale)==p['normalizer_hashes']['scale']
    centers=[]; center_evidence=[]
    for r in p['center_rows']:
        a=G.arrays(r); positions=np.flatnonzero(a['tree_reason']==1)
        assert len(positions)==1; index=int(positions[0]); assert 0<=index<len(a['states'])
        assert not (np.abs(a['poses'][:index+1,:2])>7.).any()
        f=G.features(a,mean,scale); centers.append(f[index].copy())
        center_evidence.append(dict(id=r['job_id'],index=index,source_sha256=r['sha256'],feature_hash=G.typed_hash(f[index])))
    centers=np.ascontiguousarray(centers,np.float64); assert centers.shape==(3,184)
    events=OUT/'construction_calls.jsonl'
    def event(phase):
        with events.open('a') as f: f.write(json.dumps(dict(role=name,phase=phase,epoch=time.time(),kind='one_fixed_geometry_qualification'))+'\n')
    event('BEFORE'); nearest=np.full(3,np.inf); witnesses=[None]*3
    rows=p['source_rows']; traversal=list(reversed(rows)) if name=='shadow' else rows
    decisions=0; hashes={}; row_stats=[]
    for number,r in enumerate(traversal):
        if number%16==0:
            verify(p); assert time.time()<p['absolute_learning_stop']
            save(OUT/'progress.json',dict(role=name,processed=number,total=len(rows),epoch=time.time()))
        a=G.arrays(r); f=G.features(a,mean,scale); hashes[r['path']]=G.typed_hash(f)
        if r['protected']:
            distance=(G.independent_distances2(f,centers) if name=='independent' else G.distances2(f,centers))
            minimum=distance.min(axis=0)
            for j in range(3):
                if minimum[j]<nearest[j]:
                    nearest[j]=minimum[j]; at=int(distance[:,j].argmin())
                    witnesses[j]=dict(id=r['job_id'],path=r['path'],index=at,feature_hash=G.typed_hash(f[at]))
            decisions+=len(f)
        row_stats.append(dict(path=r['path'],id=r['job_id'],protected=r['protected'],decisions=len(f),
            packed_file_bytes=Path(r['path']).stat().st_size,logical_array_bytes=sum(v.nbytes for v in a.values()),
            physical_key=r['physical_key'],feature_hash=hashes[r['path']]))
    qualified=bool(np.isfinite(nearest).all() and (nearest>0).all())
    radii=None; rejected=None
    if qualified:
        try: radii=G.radii_from_nearest(nearest)
        except AssertionError as error: qualified=False; rejected=str(error)
    else: rejected='CENTER_ALIASES_PROTECTED_HISTORY_OR_NONFINITE'
    event('AFTER')
    if name=='independent':
        live=read(OUT/'live.json')
        assert live['qualified']==qualified
        assert live['feature_hashes']==hashes
        assert np.allclose(nearest,live['nearest_squared'],rtol=2e-13,atol=0.)
        if qualified:
            radii=np.asarray(live['radii_float32'],np.float32)
            assert (radii.astype(np.float64)<=.49*np.sqrt(nearest)).all(),'Live radii not conservative under independent reduction'
    if qualified:
        for number,r in enumerate(rows):
            if number%16==0: verify(p); assert time.time()<p['absolute_learning_stop']
            a=G.arrays(r); f=G.features(a,mean,scale)
            modes=[]
            for latched in [True,False]:
                gate=G.Gate(centers,radii,latched); first=None; active=0
                for index,(x,z) in enumerate(zip(a['states'],f)):
                    telemetry=gate.update(x,z)
                    if telemetry['mode']:
                        active+=1
                        if first is None: first=index
                modes.append(dict(latched=latched,first_activation=first,active_decisions=active,entries=gate.entries))
            if r['protected']: assert not any(m['active_decisions'] for m in modes),'Protected gate leak'
            entry=next(v for v in row_stats if v['path']==r['path']); entry['baseline_path_gate']=modes
        dest=OUT/(name+'_geometry.npz')
        with dest.open('xb') as f: np.savez(f,centers=centers,radii=radii)
    result=dict(state='COMPLETE',role=name,qualified=qualified,rejection=rejected,centers=center_evidence,
        center_hash=G.typed_hash(centers),nearest_squared=nearest.tolist(),nearest_witnesses=witnesses,
        radii_float32=None if radii is None else radii.astype(float).tolist(),
        radii_hash=None if radii is None else G.typed_hash(radii),protected_cases=sum(r['protected'] for r in rows),
        protected_decisions=decisions,feature_hashes=hashes,row_stats=sorted(row_stats,key=lambda x:x['path']),
        no_fresh_native=True,no_ability_result=True,Actor=0,Value=0,optimizer=0,
        closed_form_constructions=1,source_carry_reused_from_immutable_audited_full_histories=True,
        source_network_replayed=False,source_normalization_applied=True)
    if name=='shadow':
        live=read(OUT/'live.json')
        for key in ['qualified','center_hash','nearest_squared','radii_hash','feature_hashes','row_stats']:
            assert live[key]==result[key],('Shadow reconstruction mismatch',key)
    save(OUT/(name+'.json'),result); verify(p,True)


def register():
    stopped(); assert not (OUT/'protocol.json').exists()
    prep=read(DOC/'PREFLIGHT.json'); assert prep['state']=='PASS'
    auth=read(DOC/'AUTHORIZATION.json'); assert auth['geometry_only'] and auth['native']==0
    p=read(OUT/'prepared.json'); p.update(auth)
    p.update(registration_epoch=time.time(),absolute_learning_stop=min(auth['absolute_learning_stop'],time.time()+2100),
             absolute_all_stop=min(auth['absolute_all_stop'],time.time()+2400))
    assert used(ROOT/'stage/runs')+p['max_bytes']+p['margin_bytes']<p['admission_bytes']
    sources={str(f):sha(f) for f in HERE.rglob('*.py')}
    sources.update({str(f):sha(f) for f in DOC.glob('*.md')})
    sources.update({str(DOC/n):sha(DOC/n) for n in ['AUTHORIZATION.json','PREFLIGHT.json','BUDGET_PROPOSAL.json']})
    for name in ['PREPARATION_FAILURE.json','PREPARATION_FAILURE_001.json','PREPARATION_RECOVERY.json',
                 'PREPARATION_INVENTORY_RECEIPT.json','PREPARATION_AUTHORIZATION.json',
                 'MODEL_TENSOR_INVENTORY.json','CORPUS_METADATA_INVENTORY.json']:
        sources[str(DOC/name)]=sha(DOC/name)
    sources.update(p.pop('source_files'))
    old=read(ROOT/'stage/runs/t752_recovery_retention18/protocol.json')
    for f,h,size,stamp in read(old['_input_manifest']['path']): sources[f]=h
    for folder in [ROOT/'stage/runs/t752_recovery_retention18',ROOT/'stage/experiments/t752_recovery_retention18']:
        sources.update({str(f):sha(f) for f in folder.rglob('*') if f.is_file()})
    for n in ['FINAL_CHECK.json','FINALIZER_DONE.json']: sources[str(WEEK/'t752'/n)]=sha(WEEK/'t752'/n)
    entries=[[f,h,Path(f).stat().st_size,Path(f).stat().st_mtime_ns] for f,h in sorted(sources.items())]
    save(HERE/'inputs.json',entries); p['_input_manifest']=dict(path=str(HERE/'inputs.json'),sha256=sha(HERE/'inputs.json'))
    blob=json.dumps(p,separators=(',',':'))+'\n'
    (HERE/'protocol.json').write_text(blob); (OUT/'protocol.json').write_text(blob)
    verify(p,True)
    save(DOC/'REGISTERED.json',dict(state='REGISTERED_NOT_LAUNCHED',inputs=len(entries),native=0,Actor=0,Value=0,
        closed_form_each_role=1,absolute_learning_stop=p['absolute_learning_stop'],absolute_all_stop=p['absolute_all_stop']))
    print('T753_GEOMETRY_REGISTERED',len(entries),flush=True)


def launch():
    stopped(); p=protocol(); verify(p,True); assert not (OUT/'launch.json').exists()
    assert time.time()+p['main_seconds']+p['audit_seconds']+60<p['absolute_all_stop']
    assert time.time()+p['main_seconds']+p['audit_seconds']<p['absolute_learning_stop']
    source=read(DOC/'LOCAL_SOURCE_SNAPSHOT.json')
    assert source['root_tree']==subprocess.check_output(['git','rev-parse','HEAD^{tree}'],text=True).strip()
    cmd=['systemd-run','--user','--collect','--unit=stage-t753','--slice=stage-weekend-20261127.slice',
        '--property=Type=exec','--property=CPUQuota=100%','--property=AllowedCPUs=15','--property=Nice=19',
        '--property=MemoryMax=8G','--property=MemorySwapMax=0','--property=KillMode=control-group','--property=TimeoutStopSec=5',
        f'--property=RuntimeMaxSec={int(p["absolute_all_stop"]-time.time()-3)}',f'--property=WorkingDirectory={ROOT}',
        f'--property=StandardOutput=append:{OUT}/driver.log','--property=StandardError=inherit','--setenv=CUDA_VISIBLE_DEVICES=',
        str(ROOT/'run_stage.sh'),str(HERE/'run.py'),'driver']
    r=subprocess.run(cmd,capture_output=True,text=True); assert r.returncode==0,r.stderr
    save(OUT/'launch.json',dict(epoch=time.time(),unit=UNIT,local_commit=source['local_commit'],remote='DEFERRED'))


def helper():
    spec=importlib.util.spec_from_file_location('t753_resource_only_helper',ROOT/'stage/experiments/t699_unexecuted_continuation/run.py')
    h=importlib.util.module_from_spec(spec); spec.loader.exec_module(h)
    h.OUT,h.DOC,h.UNIT=OUT,DOC,UNIT; h.helper()


def driver():
    p=protocol(); verify(p,True); os.sched_setaffinity(0,{15})
    assert not (OUT/'DRIVER_STARTED.json').exists()
    save(OUT/'DRIVER_STARTED.json',dict(pid=os.getpid(),epoch=time.time()))
    lock=(ROOT/'stage/runs/.stage_writer.lock').open('a+b'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    log=(OUT/'helper.log').open('xb'); h=subprocess.Popen(['/usr/bin/python3',str(HERE/'run.py'),'helper'],stdout=log,stderr=log)
    ids=[h.pid]; items=[]; error=None
    try:
        until=time.time()+10
        while time.time()<until and not (DOC/'AFFINITY_GUARD.json').exists(): time.sleep(.05)
        assert read(DOC/'AFFINITY_GUARD.json')['pid']==h.pid and h.poll() is None
        for name in ['live','shadow','independent']:
            verify(p,True); start=time.time(); duration=p['audit_seconds'] if name=='independent' else p['main_seconds']/2
            with (OUT/(name+'.log')).open('xb') as f:
                child=subprocess.Popen([str(ROOT/'run_stage.sh'),str(HERE/'run.py'),'role',name],stdout=f,stderr=f,start_new_session=True)
                ids.append(child.pid); save(OUT/'status.json',dict(state='ACTIVE',action=name,child_pid=child.pid,absolute_action_stop=start+duration))
                try: child.wait(timeout=duration); assert child.returncode==0,(name,child.returncode)
                except BaseException:
                    if child.poll() is None:
                        os.killpg(child.pid,signal.SIGCONT); os.killpg(child.pid,signal.SIGTERM)
                        try: child.wait(timeout=3)
                        except subprocess.TimeoutExpired: os.killpg(child.pid,signal.SIGKILL); child.wait()
                    raise
                finally: items.append(dict(role=name,pid=child.pid,returncode=child.returncode,seconds=time.time()-start))
        independent=read(OUT/'independent.json'); qualified=independent['qualified']
        save(OUT/'audit.json',dict(state='PASS',qualified=qualified,all_three_roles=True,executable_protected_zero=qualified,
            source_carry_provenance='prior immutable full native audits; not network replayed here',new_native=0,Actor=0,Value=0))
    except BaseException:
        error=traceback.format_exc(); save(OUT/'failure.json',dict(error=error,originals_preserved=True,no_restart=True))
    finally:
        (OUT/'HELPER_STOP').touch()
        try: h.wait(timeout=5)
        except subprocess.TimeoutExpired: h.terminate(); h.wait(timeout=3)
        log.close(); fcntl.flock(lock,fcntl.LOCK_UN); lock.close()
        alive=[i for i in ids if Path('/proc',str(i)).exists()]
        state='FAILED' if error or alive else 'COMPLETE'
        totals=dict(science_seconds=600+sum(x['seconds'] for x in items if x['role']!='independent'),
            audit_seconds=sum(x['seconds'] for x in items if x['role']=='independent'),physics=0,commands=0,Actor=0,Value=0,optimizer=0,
            preparation_upper_once=600,includes_prior_metadata_inventory_upper60=True)
        save(OUT/'LEDGER.json',dict(state=state,totals=totals,roles=items))
        result=dict(state=state,error=error,scientific_pids=ids,all_scientific_processes_stopped=not alive,helper_stopped=h.poll() is not None,epoch=time.time())
        for path in [OUT/'SEALED.json',OUT/'FINAL_REPORT.json',OUT/'status.json',DOC/'FINAL_REPORT.json']: save(path,result)


if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='role': role(sys.argv[2])
    else: dict(register=register,launch=launch,driver=driver,helper=helper)[mode]()

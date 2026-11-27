"""Posthoc geometry coverage on saved T761 arrays; no actor or simulation.

Answers only where the fixed predicate/support lay on actual trajectories.
Never substitutes the changed controller's unknown closed-loop observations.
"""
from pathlib import Path
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
os.sched_setaffinity(0,{15})
import copy,gzip,hashlib,importlib.util,json,sys,time
import numpy as np
START=time.time();B=Path(__file__).resolve().parent;ROOT=B.parents[3];W=B.parent;RUN=ROOT/'stage/runs/t761_shared_native_transfer'
read=lambda p:json.loads(Path(p).read_text());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=read(RUN/'protocol.json');study=p['_study_data'];assert sha(study['path'])==study['sha256'];p.update(read(study['path']))
manifest=read(ROOT/'stage/experiments/t754_protected_option_validation/latched_model.json');geo=manifest['geometry'];assert sha(geo['path'])==geo['sha256']
with np.load(geo['path'],allow_pickle=False) as z:centers=z['centers'].copy();radii=z['radii'].copy()
assert centers.shape==(3,184) and centers.dtype==np.dtype('float64') and radii.dtype==np.dtype('float32')
mean=np.asarray(p['input_mean'],np.float64);scale=np.asarray(p['input_scale'],np.float64);assert (scale>0).all()
spec=importlib.util.spec_from_file_location('saved_support_array_codec',ROOT/'stage/experiments/t754_protected_option_validation/t754_codec.py');K=importlib.util.module_from_spec(spec);spec.loader.exec_module(K)
results=[];sources={str(RUN/'protocol.json'):sha(RUN/'protocol.json'),geo['path']:geo['sha256']}
for arm in ['normal','latched']:
    casefile=RUN/arm/'cases.jsonl.gz';sources[str(casefile)]=sha(casefile)
    rows=[json.loads(l) for l in gzip.decompress(casefile.read_bytes()).decode().splitlines()]
    for row in rows:
        if row['exact']:continue
        job=next(j for j in p['jobs'] if j['id']==row['job_id']);ref=row['request']['_job_reference']
        jhash=hashlib.sha256(json.dumps(job,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest();assert ref==dict(id=job['id'],sha256=jhash)
        assert sha(row['path'])==row['sha256'];sources[row['path']]=row['sha256'];a,_=K.decode(Path(row['path']).read_bytes(),row['record_reference'])
        normalized=np.clip((a['states'].astype(np.float64)-mean)/scale,-10.,10.);features=np.ascontiguousarray(np.c_[a['hidden_before'],normalized])
        delta=np.ascontiguousarray(features[:,None,:]-centers[None,:,:]);d2=np.sum(delta*delta,axis=2,dtype=np.float64)
        ratio=np.sqrt(d2)/radii.astype(np.float64)[None,:];support=(d2<radii.astype(np.float64)[None,:]**2).any(axis=1)
        counts=a['native_counts'].astype(np.int64);ticks=np.r_[0,np.cumsum(counts[:-1])];distance=10.*a['states'][:,48].astype(np.float64)
        reference=None;last=0;signal=[];predicates=[]
        for i,dist in enumerate(distance):
            if reference is None:reference=dist
            if dist<=reference-.05:reference=dist;last=int(ticks[i])
            predicate=bool(dist>.3 and (dist<=2. or ticks[i]-last>=2000));predicates.append(predicate);signal.append(predicate and bool(support[i]))
            if arm=='latched':
                assert int(a['gate_tick'][i])==int(ticks[i]) and int(a['gate_last_progress'][i])==last
                assert float(a['gate_reference'][i])==float(reference)
        predicates=np.asarray(predicates,bool);signal=np.asarray(signal,bool)
        if arm=='latched':assert np.array_equal(support,a['gate_support'].astype(bool)) and np.array_equal(signal,a['gate_signal'].astype(bool))
        ix,center=np.unravel_index(int(np.argmin(ratio)),ratio.shape);first=np.flatnonzero(predicates);eligible=np.flatnonzero(signal)
        safe=bool(row['complete'] and row['success'] and not row['collision'] and not row['field_boundary'])
        results.append(dict(arm=arm,id=row['job_id'],safe=safe,collision=row['collision'],decisions=len(distance),native_seconds=float(counts.sum()*.002),predicate_decisions=int(predicates.sum()),support_decisions=int(support.sum()),eligible_decisions=int(signal.sum()),minimum_distance_over_radius=float(ratio[ix,center]),nearest_center_at_min=int(center),closest_decision=int(ix),closest_seconds=float(ticks[ix]*.002),first_original_predicate_decision=int(first[0]) if len(first) else None,first_original_predicate_seconds=float(ticks[first[0]]*.002) if len(first) else None,first_eligible_decision=int(eligible[0]) if len(eligible) else None,recorded_gate_reconstruction_pass=arm=='latched'))
assert 'torch' not in sys.modules and 'mujoco' not in sys.modules
out=dict(state='VERIFIED_FIXED_GEOMETRY_ON_ACTUAL_SAVED_TRAJECTORIES',epoch=time.time(),cases=results,source_SHA256=sources,normalization_formula='clip((float64states-mean)/scale,-10,10), concatenated with actualpre64carry',support='strict min||feature-center||/radius<1; actualfixed3centers/radii only',no_new_actor_forward=True,new_native=0,new_optimizer=0,new_geometry_construction=0,new_samples=0,actual_seconds=time.time()-START,scope='posthoc coverage; cannot infer changed-gate trajectory or successful recovery if invoked earlier',metadata_upper_once180=True)
(B/'SAVED_SUPPORT_COVERAGE.json').write_text(json.dumps(out,indent=2)+'\n')
lines=['# Fixed support coverage on actual saved T761 trajectories','','This is array-only posthoc analysis. No model or simulator is imported. Distances use the original fixed geometry and normalizer; no radius is changed. Shared-trajectory predicate, support, signal and progress bookkeeping match all recorded gate telemetry. This is not the missing T762 closed-loop experiment.','','| Arm / case | Safe | Contact | Predicate decisions | Support decisions | Eligible decisions | Min distance/radius |','|---|---:|---:|---:|---:|---:|---:|']
for r in results:lines.append(f"|{r['arm']} / {r['id']}|{int(r['safe'])}|{int(r['collision'])}|{r['predicate_decisions']}|{r['support_decisions']}|{r['eligible_decisions']}|{r['minimum_distance_over_radius']:.6f}|")
lines+=['','A ratio below1indicates support only at that actual recorded feature. It does not certify recoverability. Inactive early-contact cases may have neither predicate nor support opportunity; expanding support alone does not create an earlier original predicate. Even jointly altering the gate would leave avoidance capability unproved. Posthoc mask eligibility on latched observations cannot predict the mask controller after its first differing action. All scene/start pairs remain consumed and one-family; this analysis adds no independent samples.']
(B/'SAVED_SUPPORT_COVERAGE.md').write_text('\n'.join(lines)+'\n')
print(json.dumps(dict(state=out['state'],seconds=out['actual_seconds'],cases=results),indent=2))

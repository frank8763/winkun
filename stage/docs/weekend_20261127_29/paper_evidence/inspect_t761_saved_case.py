"""Read an existing T761 fresh record with arrays only. No policy/simulator.

Usage: Stage Python inspect_t761_saved_case.py [normal|latched] [job_id]
No scientific file is modified and no episode is replayed.
"""
from pathlib import Path
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
os.sched_setaffinity(0,{15})
import copy,gzip,hashlib,importlib.util,json,sys
B=Path(__file__).resolve().parent;ROOT=B.parents[3];RUN=ROOT/'stage/runs/t761_shared_native_transfer'
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=read(RUN/'protocol.json');study=p['_study_data'];assert sha(study['path'])==study['sha256'];p.update(read(Path(study['path'])))
arm=sys.argv[1] if len(sys.argv)>1 else 'latched';job_id=sys.argv[2] if len(sys.argv)>2 else 'T761_layout0_sector0'
assert arm in ['normal','latched'];jobs={j['id']:j for j in p['jobs']};assert job_id in jobs
wires=[json.loads(line) for line in gzip.decompress((RUN/arm/'cases.jsonl.gz').read_bytes()).decode().splitlines()]
row=next(copy.deepcopy(r) for r in wires if not r['exact'] and r['job_id']==job_id)
ref=row['request'].pop('_job_reference');job=jobs[ref['id']]
hashjob=hashlib.sha256(json.dumps(job,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest();assert ref['sha256']==hashjob and ref['id']==job_id
row['request']['job']=copy.deepcopy(job);assert sha(row['path'])==row['sha256']
spec=importlib.util.spec_from_file_location('pure_t754_array_decoder',ROOT/'stage/experiments/t754_protected_option_validation/t754_codec.py')
codec=importlib.util.module_from_spec(spec);spec.loader.exec_module(codec)
a,manifest=codec.decode(Path(row['path']).read_bytes(),row['record_reference'])
assert 'torch' not in sys.modules and 'mujoco' not in sys.modules
out=dict(study='T761',arm=arm,id=job_id,path=row['path'],record_sha256=row['sha256'],canonical_reference=row['record_reference'],complete=row['complete'],safe=bool(row['complete'] and row['success'] and not row['collision'] and not row['field_boundary']),collision=row['collision'],timeout=row['timeout'],field_boundary=row['field_boundary'],decisions=len(a['states']),native_steps=int(a['native_counts'].sum()),native_seconds=float(a['native_counts'].sum()*.002),field_count=len(a),record_dtypes_and_shapes={k:dict(dtype=v.dtype.str,shape=list(v.shape)) for k,v in a.items()},new_native=0,new_policy_forward=0,new_optimizer=0,does_not_reaudit_policy_or_physics=True)
if 'gate_mode' in a:out['recorded_recovery_seconds']=float((a['gate_mode']*a['native_counts']*.002).sum())
print(json.dumps(out,indent=2))

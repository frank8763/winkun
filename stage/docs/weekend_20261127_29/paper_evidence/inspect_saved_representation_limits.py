"""Saved normalization/carry telemetry only; no learned representation forward."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
os.sched_setaffinity(0,{15})
from pathlib import Path
import gzip,hashlib,importlib.util,json,sys,time
import numpy as np

B=Path(__file__).resolve().parent; ROOT=B.parents[3]
phase=json.loads((B/'REPRESENTATION_DIAGNOSIS_PHASE.json').read_text())
def guard(): assert time.time()<phase['absolute_stop_epoch'],'original phase expired'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
guard()
pfile=ROOT/'stage/runs/t761_shared_native_transfer/protocol.json'
p=json.loads(pfile.read_text());mean=np.asarray(p['input_mean'],np.float64);scale=np.asarray(p['input_scale'],np.float64)
assert mean.shape==scale.shape==(120,) and (scale>0).all()
codecfile=ROOT/'stage/experiments/t754_protected_option_validation/t754_codec.py'
spec=importlib.util.spec_from_file_location('representation_saved_codec',codecfile)
codec=importlib.util.module_from_spec(spec);spec.loader.exec_module(codec)
casefile=ROOT/'stage/runs/t761_shared_native_transfer/normal/cases.jsonl.gz'
rows=[json.loads(l) for l in gzip.decompress(casefile.read_bytes()).decode().splitlines()]
sources={str(pfile):sha(pfile),str(codecfile):sha(codecfile),str(casefile):sha(casefile)};out=[]
for row in rows:
    if row['exact'] or not row['collision']: continue
    guard();assert sha(row['path'])==row['sha256'];sources[row['path']]=row['sha256']
    a,_=codec.decode(Path(row['path']).read_bytes(),row['record_reference'])
    states=a['states'].astype(np.float64);z=(states-mean)/scale;n=np.clip(z,-10.,10.)
    counts=a['native_counts'].astype(np.int64);ticks=np.r_[0,np.cumsum(counts[:-1])];terminal=counts.sum()
    first=int(np.flatnonzero(ticks<=terminal-500)[-1]);raw_delta=np.diff(z[first:],axis=0);clip_delta=np.diff(n[first:],axis=0)
    erased=(raw_delta!=0.) & (clip_delta==0.)
    # Saved causal recurrent output, not a replay or a cross-policy carry transplant.
    after=np.concatenate([a['hidden_before'][1:],a['last_hidden_after'][None]],axis=0)
    out.append(dict(id=row['job_id'],first_decision=first,preterminal_decisions=len(n)-first,
        first_to_original_contact_seconds=float((terminal-ticks[first])*.002),
        clipped_coordinates_in_window=int((np.abs(z[first:])>10.).sum()),
        max_abs_unclipped_normalized=float(np.abs(z[first:]).max()),
        first_clipped_coordinate_indices=np.flatnonzero(np.abs(z[first])>10.).tolist(),
        changed_coordinate_pairs_before_clip=int((raw_delta!=0.).sum()),
        changed_coordinate_pairs_after_clip=int((clip_delta!=0.).sum()),
        changed_coordinate_pairs_erased_by_clip=int(erased.sum()),
        adjacent_steps_with_identical_normalized_input=int((clip_delta==0.).all(axis=1).sum()),
        adjacent_steps_with_identical_recorded_postcarry=int((np.diff(after[first:],axis=0)==0.).all(axis=1).sum()),
        terminal_state_not_queried='Only decision-start observations; final after-contact observation excluded'))
assert len(out)==3 and 'torch' not in sys.modules and 'mujoco' not in sys.modules
result=dict(state='SAVED_INPUT_CLIPPING_AND_CARRY_DESCRIPTION_COMPLETE',epoch=time.time(),cases=out,
    source_SHA256=sources,new_native=0,new_policy_forward=0,new_optimizer=0,new_model_construction=0,
    metric='Current original normalizer; complete actual final fixed500tick windows, not a radius/timing intervention',
    limits=['Changing inputs or recurrent carry does not prove sufficient collision information or recoverability',
           'No encoder/head activation, Jacobian, gradient rank or alternate action outcome computed',
           'Prior529success lookup uses pre64carry+normalized120: the initiation-gate feature; replay_head uses recorded post64carry+normalized120',
           'Lack of exact gate-feature match is neither necessary nor sufficient for head representational inadequacy'])
guard();dest=B/'REPRESENTATION_LIMITS_SAVED.json';assert not dest.exists();dest.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k!='source_SHA256'},indent=2))

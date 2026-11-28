"""Finite saved-array support query, not policy replay or expert-label creation."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.sched_setaffinity(0, {15})
from pathlib import Path
import gzip, hashlib, importlib.util, json, sys, time
import numpy as np

B = Path(__file__).resolve().parent
ROOT = B.parents[3]
phase = json.loads((B/'SUCCESS_COVERAGE_PHASE.json').read_text())
def guard():
    assert time.time() < phase['absolute_stop_epoch'], 'original metadata deadline expired'
def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):
    return json.loads(Path(p).read_text())
def feature(states, hidden):
    return np.ascontiguousarray(np.c_[hidden, np.clip((states.astype(np.float64)-mean)/scale,-10.,10.)])

guard()
prepared_path = ROOT/'stage/runs/t753_protected_option_initiation/prepared.json'
prepared = read(prepared_path)
p_path = ROOT/'stage/runs/t761_shared_native_transfer/protocol.json'
p = read(p_path)
mean, scale = np.asarray(p['input_mean'], np.float64), np.asarray(p['input_scale'], np.float64)
assert (scale > 0).all()
codec_path = ROOT/'stage/experiments/t754_protected_option_validation/t754_codec.py'
spec = importlib.util.spec_from_file_location('coverage_array_codec', codec_path)
codec = importlib.util.module_from_spec(spec); spec.loader.exec_module(codec)
source_hashes = {str(prepared_path):digest(prepared_path),str(p_path):digest(p_path),str(codec_path):digest(codec_path)}
casefile = ROOT/'stage/runs/t761_shared_native_transfer/normal/cases.jsonl.gz'
source_hashes[str(casefile)] = digest(casefile)
rows = [json.loads(s) for s in gzip.decompress(casefile.read_bytes()).decode().splitlines()]
queries = []
for row in rows:
    if row['exact'] or not row['collision']: continue
    guard(); assert digest(row['path']) == row['sha256']
    source_hashes[row['path']] = row['sha256']
    a,_ = codec.decode(Path(row['path']).read_bytes(),row['record_reference'])
    ticks = np.r_[0,np.cumsum(a['native_counts'].astype(np.int64)[:-1])]
    terminal = int(a['native_counts'].sum())
    ix = int(np.flatnonzero(ticks <= terminal-500)[-1])
    queries.append(dict(id=row['job_id'],decision=ix,entry_seconds=float(ticks[ix]*.002),
                        seconds_to_original_contact=float((terminal-ticks[ix])*.002),
                        feature=feature(a['states'][ix:ix+1],a['hidden_before'][ix:ix+1])[0],
                        action=a['actions'][ix].tolist(),best=None))
assert len(queries) == 3
successes = [r for r in prepared['source_rows'] if r['protected']]
assert len(successes) == 529
decisions = 0
for row in successes:
    guard(); assert digest(row['path']) == row['sha256']
    source_hashes[row['path']] = row['sha256']
    with np.load(row['path'],allow_pickle=False) as z:
        states,hidden,actions = z['states'],z['hidden_before'],z['actions']
        f = feature(states,hidden)
        decisions += len(f)
        for q in queries:
            delta = f-q['feature']; d2 = np.sum(delta*delta,axis=1,dtype=np.float64)
            ix = int(d2.argmin()); value = float(d2[ix])
            if q['best'] is None or value < q['best']['distance_squared']:
                q['best'] = dict(job_id=row['job_id'],decision=ix,path=row['path'],sha256=row['sha256'],
                    source_audit_sha256=row['source_audit_sha256'],physical_key=row['physical_key'],
                    distance_squared=value,observation_distance_squared=float(np.sum(delta[ix,64:]**2)),
                    carry_distance_squared=float(np.sum(delta[ix,:64]**2)),action=actions[ix].tolist())
guard(); assert decisions == 111851
for q in queries:
    del q['feature']
    q['exact_feature_match'] = q['best']['distance_squared'] == 0.
    q['same_scene_hash'] = False  # Not inferred from job names; checked below.
    q['scene_comparison'] = 'MISSING: query scene identity not compared in this feature-only qualification'
    del q['same_scene_hash']
assert 'torch' not in sys.modules and 'mujoco' not in sys.modules
result = dict(state='SAVED_SUCCESS_FEATURE_COVERAGE_COMPLETE_NO_EXPERT_LABEL_QUALIFICATION',epoch=time.time(),
    query_rule='For each of all three T761 normal collision traces, last recorded decision at least500native ticks before actual contact; unchanged trajectories only',
    source_success_histories=529,source_decisions=decisions,queries=queries,source_SHA256=source_hashes,
    metric='Original clipped normalized120 observation plus own64 recurrent carry, float64 Euclidean; no threshold fitted',
    limitations=['Nearest-neighbor distance is descriptive, not a calibrated recovery radius or safety guarantee',
      'A successful source action was executed in its own physical state; copying it to a different state has no measured counterfactual outcome',
      'Feature proximity does not prove identical latent physics or future observations',
      'These consumed source and query traces are development evidence, not a new held-out panel'],
    new_native=0,new_policy_forward=0,new_optimizer=0,new_model_construction=0,new_expert_labels=0,
    new_scientific_admission=False,actual_elapsed_seconds=time.time()-phase['start_epoch'])
dest=B/'SUCCESS_COVERAGE_QUALIFICATION.json'; assert not dest.exists()
dest.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k != 'source_SHA256'},indent=2))

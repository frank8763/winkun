"""Zero-physics matrix: collision, goal, timeout envelopes independently read."""
from pathlib import Path
import gzip
import hashlib
import json
import subprocess
import tempfile
import numpy as np
import importlib.util

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
spec=importlib.util.spec_from_file_location('audit',HERE/'record_audit.py')
A=importlib.util.module_from_spec(spec);spec.loader.exec_module(A)


def main():
    cases=[]
    for line in gzip.open(ROOT/'stage/runs/t669_old_task_onpolicy_signal/cases.jsonl.gz','rt'):
        row=json.loads(line)
        seed=row.get('seed',row.get('request',{}).get('seed',[]))
        if tuple(seed) in [(66920261120,0),(66920261120,1),(66920261120,6)]:cases.append(row)
    assert {tuple(r.get('seed',r.get('request',{}).get('seed',[]))) for r in cases}=={(66920261120,0),(66920261120,1),(66920261120,6)}
    outcomes={tuple(r.get('seed',r.get('request',{}).get('seed',[]))):r for r in cases}
    results=[]
    with tempfile.TemporaryDirectory(prefix='t792_terminal_matrix_') as folder:
        for i in (0,1,6):
            with np.load(ROOT/f'stage/runs/t669_old_task_onpolicy_signal/episodes/{i:04d}_old_original_start.npz',allow_pickle=False) as f:
                a=dict(f)
            n=len(a['states']);seed=[66920261120,i];term=outcomes[tuple(seed)]
            a['next_states']=np.concatenate((a['states'][1:],a['last_next_state'].reshape(1,120)))
            envelope=dict(a, ownership=np.zeros(n,'u1'), task=np.asarray('dev_task6_20'), seed=np.asarray(seed,dtype='i8'),
                policy=np.asarray('9c379a6dd734c926e563a144dea3df475ece066aa6e115ae597e9636e419f1c0'),
                record_schema=np.asarray('T792_SESSION_FULL_V1'), record_origin=np.asarray('ARCHIVED_SESSION_MEMORY_FIXTURE'),
                sigma=np.asarray([.05,.05]), steps_charged=np.asarray(int(a['native_counts'].sum()),'i8'), step_cap=np.asarray(23334,'i8'),
                terminal_json=np.frombuffer(json.dumps(term,separators=(',',':')).encode(),'u1'), capture_errors=np.frombuffer(b'[]','u1'),
                producer_error=np.frombuffer(b'null','u1'), session_array_keys=np.asarray(sorted(set(A.ARRAY_FIELDS)|{'ownership','hold_sha256','task_goal_xy','scene_sha256','terminal_json','capture_errors','steps_charged','step_cap','max_abs_xy','task','seed','policy','record_schema','record_origin','sigma','session_array_keys','producer_error'})),
                max_abs_xy=np.maximum(np.abs(a['poses'][:,:2]).max(1),np.abs(a['next_poses'][:,:2]).max(1)), raw=a['raw_actions'], location=a['locations'], flags=a['end_flags'], counts=a['native_counts'], initial=a['initial_native_integration'], final=a['final_native_integration'], goal=a['task_goal_xy'], scene=np.asarray(bytes(a['scene_sha256']).hex()), last_pose=a['next_poses'][-1])
            path=Path(folder)/f'{i}.npz';np.savez(path,**envelope)
            with np.load(path,allow_pickle=False) as f:loaded=dict(f)
            result=A.structure(loaded);assert result['state']=='FULL_STRUCTURE_PASS'
            audit=subprocess.run([str(ROOT/'run_stage.sh'),str(HERE/'record_audit.py')],input=path.read_bytes(),capture_output=True,check=False)
            assert audit.returncode==0,audit.stderr.decode();assert b'CAUSAL_COMMAND_NOISE_CARRY_PASS' in audit.stdout
            terminal='SAFE_GOAL' if term['success'] else 'TIMEOUT' if term['timeout'] else 'COLLISION'
            results.append(dict(seed=i,terminal=terminal,physics=result['physics'],independent='PASS'))
    print('PASS: complete record schema independently audits collision, goal and timeout terminal variants',json.dumps(results))


if __name__=='__main__':main()

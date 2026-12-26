"""Verify just DS-RNN's single-unicycle example, without running upstream code."""
from pathlib import Path
import hashlib,fcntl,subprocess,json,os,time
import t905_panel as t
from t905_panel import fixed,base,leases,write,read
ROOT=fixed.RUNS/'t914_ds_source'
COMMIT='91fb53c0f81964bbce8dd47960419fa8ab2fa810'
MODEL='data/example_model_unicycle/checkpoints/55554.pt'
EXPECTED='e8b5ee59e289ebe87d98314ff701fe3893882b7e133a64ba5b68d1631a49120f'
PROTO=base.DOC/'T914_DSRNN_SCOPE.md'
HERE=Path(__file__).resolve()
start=time.monotonic()
def guard():
    assert os.sched_getaffinity(0)=={14}
    while 14 not in leases.resource_sample()[0]:
        assert time.monotonic()-start<900
        time.sleep(1)
    assert time.monotonic()-start<1200
def get(url):
    guard()
    return subprocess.check_output(['curl','-fsSL','--max-time','30','--max-filesize','16777216','--retry','2',url])
def main():
    guard()
    assert not (ROOT/'LOCAL_READBACK.json').exists()
    tree=json.loads(get('https://api.github.com/repos/Shuijing725/CrowdNav_DSRNN/git/trees/'+COMMIT+'?recursive=1'))
    assert tree['sha']==COMMIT and not tree['truncated']
    entries={m['path']:m for m in tree['tree'] if m['type']=='blob'}
    src={k:m for k,m in entries.items() if k in ('LICENSE','README.md','test.py',MODEL) or
         (k.endswith('.py') and k.startswith(('crowd_sim/','crowd_nav/policy/','pytorchBaselines/a2c_ppo_acktr/',
              'data/example_model_unicycle/configs/','pytorchBaselines/evaluation.py','crowd_nav/__init__.py','pytorchBaselines/__init__.py')))}
    assert sum(m['size'] for m in src.values())<16*2**20 and MODEL in src and 'crowd_sim/envs/crowd_sim_dict.py' in src
    ROOT.mkdir(exist_ok=True)
    meta=ROOT/'TREE.json'
    if not meta.exists():write(meta,dict(commit=COMMIT,files=src))
    assert read(meta)['files']==src
    files=[meta,PROTO,HERE]
    for k,m in src.items():
        assert not k.startswith('/') and '..' not in Path(k).parts and m['mode'] in ('100644','100755')
        p=ROOT/k
        data=p.read_bytes() if p.exists() else get('https://raw.githubusercontent.com/Shuijing725/CrowdNav_DSRNN/'+COMMIT+'/'+k)
        guard()
        assert len(data)==m['size'] and hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()==m['sha']
        if k==MODEL:assert hashlib.sha256(data).hexdigest()==EXPECTED
        if not p.exists():
            p.parent.mkdir(exist_ok=True,parents=True)
            with p.open('xb') as f:f.write(data)
        files.append(p)
    t.receipt(files,ROOT/'LOCAL_READBACK.json')
    print(len(src),'originals',fixed.sha(ROOT/MODEL),flush=True)
if __name__=='__main__':
    guard()
    with (fixed.RUNS/'.stage_writer.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()

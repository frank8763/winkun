"""One supervised frozen native round; new bounds, immutable historical inputs."""
from pathlib import Path
import hashlib, importlib.util, json, os, shutil, subprocess, time
ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
DOC = ROOT / 'stage/docs/day_20261130/t769'
OUT = ROOT / 'stage/runs/t769_overlap_support_native'

def read(p): return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()
def save(p,v):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f: json.dump(v,f,indent=2,ensure_ascii=False,allow_nan=False); f.write('\n')
def used(p): return sum(f.stat().st_size for f in Path(p).rglob('*') if f.is_file())
_last=[0.]
def resources():
    path=ROOT/'stage/experiments/t698_cross_representation_success/t698_resources.py'
    spec=importlib.util.spec_from_file_location('t769_process_resources',path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m.resources()
def guard(mode='main',full=False):
    a=read(DOC/'AUTHORIZATION.json')
    stop=a['preparation_stop'] if mode=='preflight' else a['absolute_native_stop'] if mode=='main' else a['absolute_all_stop']
    assert time.time()<stop-5,('Fixed T769 stop',mode)
    if not full and time.monotonic()-_last[0]<5:return
    _last[0]=time.monotonic()
    assert used(OUT)<a['own_bytes']
    total=used(ROOT/'stage/runs');assert total<a['global_hard_bytes'] and total+128*2**20<a['admission_bytes']
    assert shutil.disk_usage(ROOT).free>40*2**30
    resources()
    lock=read(DOC/'INPUT_MANIFEST.json')
    assert sha(DOC/'INPUT_MANIFEST.json')==a['input_manifest_sha256']
    for path,row in lock.items():
        st=Path(path).stat();assert [st.st_size,st.st_mtime_ns]==row['stat'],path
        if full:assert sha(path)==row['sha256'],path
def exited(units):
    s=subprocess.check_output(['systemctl','--user','show',*units,'-pId','-pMainPID','-pActiveState'],text=True)
    rows=[dict(l.split('=',1) for l in b.splitlines() if '=' in l) for b in s.strip().split('\n\n')]
    assert len(rows)==len(units) and all(x['MainPID']=='0' and x['ActiveState'] in ('inactive','failed') for x in rows)
    return rows

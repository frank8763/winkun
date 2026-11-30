from pathlib import Path
import os,shutil,sys,time
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
DOC=ROOT/'stage/docs/day_20261130/t781'
OUT=ROOT/'stage/runs/t781_query_gate_overnight'
sys.path.insert(0,str(ROOT/'stage/experiments/t779_aprime_feedback'))
import t779_common as P
read,save,sha,used=P.read,P.save,P.sha,P.used
resources,exited,CACHE=P.resources,P.exited,P.CACHE
CAPS={'main':240,'audit':240}
def guard(*args): assert time.time()<float(os.environ['T781_ACTION_STOP'])
def verify_inputs():
 r=read(DOC/'REGISTERED.json'); assert sha(DOC/'AUTHORIZATION.json')==r['authorization_sha256']; assert sha(DOC/'INPUT_MANIFEST.json')==r['input_manifest_sha256']
 repair=read(DOC/'REPAIR.json'); assert sha(DOC/'EXECUTION_INPUT_MANIFEST.json')==repair['execution_manifest_sha256']
 for n,x in read(DOC/'EXECUTION_INPUT_MANIFEST.json').items():
  st=Path(n).stat(); assert [st.st_size,st.st_mtime_ns]==x['stat'] and sha(n)==x['sha256'],n
def protocol(): return dict(P.protocol(),**read(DOC/'AUTHORIZATION.json'))
def resources_and_space():
 resources(); a=read(DOC/'AUTHORIZATION.json'); total=used(ROOT/'stage/runs'); own=used(OUT)
 assert own<=a['own_bytes'] and total<a['global_hard_bytes'] and total-own+a['own_bytes']+128*2**20<a['admission_bytes']
 assert shutil.disk_usage(ROOT).free>40*2**30

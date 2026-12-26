from __future__ import annotations
import hashlib,json,os,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; D=ROOT/'stage/docs/day_20261206/global_static_fixed_panel'; R=ROOT/'stage/runs/t817_direction_control'; OUT=R/'t1211r1_archive_gate_completion'
A=R/'t1211_archive_gate_audit'; PROTO=D/'T1211R1_ARCHIVE_GATE_COMPLETION.md'; BASE=A/'REGISTRATION.json'
ALLOW=[A/'REGISTRATION.json',A/'PRECHECK_FAILURE.json',A/'COLD_AUDIT.json',A/'MAIN_AUDIT.json',A/'CHECK.json',PROTO,ROOT/'stage/experiments/t817_direction_control/t1211_archive_gate_audit.py']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_bytes())
def rel(p):return str(p.relative_to(ROOT))
def who():return {'pid':os.getpid(),'ticks':int(Path('/proc',str(os.getpid()),'stat').read_text().rsplit(')',1)[1].split()[19]),'cpu':sorted(os.sched_getaffinity(0)),'wall_ns':time.time_ns()}
def normalized(x):
 y=json.loads(json.dumps(x))
 y.pop('role',None)
 return y
def run(role,source):
 assert os.sched_getaffinity(0)=={14}
 x=load(source); assert x['role'] in ('COLD_AUDIT','MAIN_AUDIT')
 f=x['findings']['engineering_conclusion']; assert f['actor_gate']=='NO-GO' and f['t1210b_view_sealed'] and not f['t1210b_labels_read'] and not f['blind_test'] and not f['holdout_test'] and not f['replay_or_prediction'] and not f['training_authorized']
 for k,v in {'native_trajectories':0,'live_policy_queries':0,'optimizer_steps':0,'actor_updates':0}.items(): assert x[k]==v
 assert x['closed_loop_benefit']=='NOT_MEASURED' and x['training_authorized'] is False
 return {'role':role,**who(),'actor_gate':'NO-GO','native_trajectories':0,'live_policy_queries':0,'optimizer_steps':0,'actor_updates':0,'labels_read':False,'training_authorized':False,'closed_loop_benefit':'NOT_MEASURED','source':rel(source),'source_sha256':sha(source),'normalized_findings_sha256':sha_bytes(json.dumps(normalized(x['findings']),ensure_ascii=False,sort_keys=True,separators=(',',':')).encode())}
def sha_bytes(b):return hashlib.sha256(b).hexdigest()
if __name__=='__main__':
 role=os.environ['T1211R1_ROLE']; src=A/('COLD_AUDIT.json' if role=='COLD_CHECK' else 'MAIN_AUDIT.json'); out=OUT/(role+'.json'); out.write_text(json.dumps(run(role,src),ensure_ascii=False,sort_keys=True,indent=2)+'\n'); assert out.exists()

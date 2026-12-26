"""T1147 bounded IO and identity guards. No simulator, learner or policy query."""
import contextlib,fcntl,hashlib,json,os,subprocess,time,shutil
from pathlib import Path
import t1091_r1_exporter as x
ROOT=x.ROOT;RUNS=ROOT/'stage/runs/t817_direction_control';EX=ROOT/'stage/experiments/t817_direction_control';DOC=ROOT/'stage/docs/day_20261206/global_static_fixed_panel';O=RUNS/'t1147_return_duration';STATUS=ROOT/'stage/docs/RESEARCH_STATUS.md';REG=O/'REGISTRATION.json';PROTOCOL=DOC/'T1147_RETURN_DURATION_PROTOCOL.md';PRIOR='44b9a6093203ebbc2086f945fe44592ae7dd85e9c9354e7c4d011ffa051600cc';BASE=dict(actor_gate='NO-GO',actor_updates=0,optimizer_steps=0,physics=0,policy_queries=0,new_layouts=0,risk_head_fit=False,q_hat_fit=False,training_authorized=False,closed_loop_benefit='NOT_MEASURED',remote='NOT_VERIFIED')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x') as f:json.dump(v,f,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
def identity():
 p=os.getpid();return dict(pid=p,ticks=int(Path('/proc/%s/stat'%p).read_text().rsplit(')',1)[1].split()[19]),cpu=sorted(os.sched_getaffinity(0)),wall_ns=time.time_ns())
@contextlib.contextmanager
def locked():
 assert os.sched_getaffinity(0)=={14};assert Path('/sys/devices/system/cpu/cpu14/topology/thread_siblings_list').read_text().strip()=='14,30';assert shutil.disk_usage(ROOT).free>40*2**30
 assert subprocess.check_output(['systemctl','--user','list-units','stage*.service','--state=running,activating','--no-legend'],text=True).strip()==''
 with contextlib.ExitStack() as st:
  for p in [RUNS.parent/'.stage_writer.lock',RUNS/'.stage_writer.lock',RUNS.parent/'.stage_native_exclusive.lock']:
   h=st.enter_context(p.open('rb'));fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
  yield
class Guard:
 def __init__(self):self.start=time.monotonic();self.samples=0;self.min_mem=1e6;self.check()
 def check(self):
  assert time.monotonic()-self.start<210 and not (O/'STOP').exists() and os.sched_getaffinity(0)=={14}
  m=int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])/2**20;self.min_mem=min(self.min_mem,m);self.samples+=1
 def stats(self):self.check();return dict(cpu=14,sibling=30,gpu=False,phase_scope='resource metadata only',minimum_available_GiB=self.min_mem,checks=self.samples,elapsed_s=time.monotonic()-self.start)

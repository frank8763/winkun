"""One-shot evidence runner. No scientific calculation is shared between routes."""
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
E = Path(__file__).resolve().parent
D = ROOT/'stage/docs/day_20261206/global_static_fixed_panel'
R = ROOT/'stage/runs/t817_direction_control'
S = ROOT/'stage/docs/RESEARCH_STATUS.md'
sys.path.insert(0, str(E.parent/'retention_memory'))
import resource_isolation as isolation

DEVICE = 'GPU-07e34f12-1587-473d-2001-3c6b48c11189'
BASE = dict(native_trajectories=0, live_policy_queries=0, optimizer_steps=0, actor_updates=0, q_hat_fit=False,
            risk_head_fit=False, actor_gate='NO-GO', closed_loop_benefit='NOT_MEASURED',
            remote='NOT_VERIFIED', new_layouts=0, holdout_rows=0)
def rel(p):
    assert p.resolve() == p and p.is_relative_to(ROOT)
    return str(p.relative_to(ROOT))

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def load(p):
    return json.loads(p.read_bytes())

def put(p, data):
    raw = data.encode() if isinstance(data, str) else (json.dumps(data, ensure_ascii=False,
                 allow_nan=False, sort_keys=True, indent=2)+'\n').encode()
    with p.open('xb') as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    assert p.read_bytes() == raw, p

def ticks(pid):
    try:
        return int(Path('/proc', str(pid), 'stat').read_text().rsplit(')',1)[1].split()[19])
    except FileNotFoundError:
        return None

def who():
    return dict(pid=os.getpid(), ticks=ticks(os.getpid()), cpu=sorted(os.sched_getaffinity(0)),
                wall_ns=time.time_ns())

def cmd(*args):
    return subprocess.check_output(args,text=True,timeout=8).strip()

def admission():
    assert __debug__ and Path.cwd()==ROOT and os.sched_getaffinity(0)=={14}
    assert os.environ['STAGE_RUN_ROOT']==str(R.parent)
    siblings = {str(i):Path(f'/sys/devices/system/cpu/cpu{i}/topology/thread_siblings_list').read_text().strip()
                for i in [*range(8,16),*range(24,32)]}
    assert all(s==f'{int(i)%16},{int(i)%16+16}' for i,s in siblings.items())
    active = cmd('systemctl','--user','list-units','stage*.service','--state=running,activating','--no-legend')
    assert not active, active
    other = isolation.require_available()
    mem = int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])*1024
    free = shutil.disk_usage(ROOT).free
    assert mem>4*2**30 and free>40*2**30
    smi = ('nvidia-smi','-i',DEVICE,'--format=csv,noheader,nounits')
    temp,util,avail=map(int,cmd(*smi,'--query-gpu=temperature.gpu,utilization.gpu,memory.free').split(','))
    processes=[int(p) for p in cmd(*smi,'--query-compute-apps=pid').splitlines() if p]
    assert temp < 80 and avail>=2048 and not set(processes)-{os.getpid()}, (temp,avail,processes)
    return dict(**who(), active=active, siblings=siblings, available_memory=mem, free_disk=free,
                gpu=DEVICE, gpu_temperature=temp, gpu_util_percent=util, gpu_free_MiB=avail,
                gpu_compute=processes, other_jobs=len(other['other_compute_metadata']),
                phase_resource_only=True, overlap=other['overlap'])

def health():
    until=time.monotonic()+25
    while True:
        try:return admission()
        except RuntimeError as err:
            if str(err)!='Other research line overlaps Stage physical cores' or time.monotonic()>until:raise
            time.sleep(.4)
C=R/'t1167_train_capture'
LOCKS = [R.parent/'.stage_writer.lock',R/'.stage_writer.lock',R.parent/'.stage_native_exclusive.lock',
         R.parent/'.stage_gpu.lock',R/'.stage_gpu.lock']

@contextlib.contextmanager
def locked():
    with contextlib.ExitStack() as stack:
        for p in LOCKS:
            f=stack.enter_context(p.open('rb'))
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield

def bytes_used(out):
    return sum(p.stat().st_size for p in out.rglob('*') if p.is_file())

def verify(pins):
    for name,h in pins.items():
        p=ROOT/name
        assert rel(p)==name and sha(p)==h, name

def retire(pairs):
    for pid,start in pairs:
        assert start and ticks(pid)!=start,(pid,start)

def timeout(*unused):
    raise TimeoutError('stage time limit')

def launch(name, directory, protocol, prior, freeze, routes, details):
    """Register once, then isolate each named computation in a fresh process."""
    out=R/directory
    signal.signal(signal.SIGALRM,timeout)
    signal.alarm(150)
    with locked():
        initial=health()
        assert not list(R.glob(name.lower()+'*')) and not list(D.glob(name+'*FAIL*'))
        assert sha(S)==prior
        phase='registration'
        out.mkdir()
        try:
            pins,ids,extra=freeze()
            for p in [protocol,Path(__file__).resolve(),E.parent/'retention_memory/resource_isolation.py',
                      E.parent/'night_20261130_1201/stage1130_resources.py',ROOT/'run_stage.sh',
                      *[E/f for _,f in routes]]:
                assert pins.setdefault(rel(p),sha(p))==sha(p)
            verify(pins)
            retire(ids)
            reg=dict(**BASE,task=name,protocol=rel(protocol),prior_status=prior,pins=pins,
                     retired=sorted(ids),sec_per_stage=150,max_bytes=details['MiB']*2**20,
                     locks=[rel(p) for p in LOCKS],admission=initial,details=details,source=extra,
                     roles=routes,**who())
            put(out/'REGISTRATION.json',reg)
            rh=sha(out/'REGISTRATION.json')
            print('REGISTERED',name,rh,len(pins),len(ids),flush=True)
            completed={}
            for phase,file in routes:
                signal.alarm(0)
                assert not (out/'STOP').exists() and sha(S)==prior
                assert sha(out/'REGISTRATION.json')==rh
                verify(pins)
                verify(completed)
                before=health()
                put(out/(phase+'_START.json'),dict(**before,registration=rh,code_sha256=sha(E/file)))
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=DEVICE if phase.startswith(('MAIN','CHECK')) else '',
                         CUDA_CACHE_DISABLE='1',TORCH_DEVICE_BACKEND_AUTOLOAD='0',STAGE_EVIDENCE_DIR=str(out),
                         STAGE_REG_HASH=rh,STAGE_ROLE=phase)
                t=time.monotonic()
                subprocess.run([sys.executable,'-B',str(E/file)],env=env,check=True,timeout=150)
                target=out/(phase+'.json')
                raw=load(target)
                retire([(raw['pid'],raw['ticks'])])
                assert raw['role']==phase and raw['registration']==rh and raw['cpu']==[14]
                assert all(raw[k]==v for k,v in BASE.items())
                completed[rel(target)]=sha(target)
                for k,h in raw.get('arrays',{}).items():
                    assert k not in completed and (ROOT/k).parent==out and k.endswith('.npy') and sha(ROOT/k)==h
                    completed[k]=h
                print(phase,raw['status'],round(time.monotonic()-t,3),sha(target),flush=True)
                assert bytes_used(out)<(details['MiB']-4)*2**20
            signal.alarm(150)
            phase='postcheck'
            verify(pins)
            verify(completed)
            assert sha(S)==prior and sha(out/'REGISTRATION.json')==rh
            put(out/'CLOSEOUT.json',dict(**BASE,**health(),completed=completed,registration=rh,
                 attempts={k:1 for k,_ in routes},bytes_before_close=bytes_used(out)))
        except BaseException:
            put(out/('FAILURE_'+str(time.time_ns())+'.json'),dict(phase=phase,trace=traceback.format_exc(),**BASE,**who()))
            raise
        finally:
            signal.alarm(0)

def start(role):
    signal.signal(signal.SIGALRM,timeout)
    signal.alarm(145)
    assert os.environ['STAGE_ROLE']==role
    out=Path(os.environ['STAGE_EVIDENCE_DIR'])
    assert out.parent==R and sha(out/'REGISTRATION.json')==os.environ['STAGE_REG_HASH']
    assert (out/(role+'_START.json')).is_file() and not (out/(role+'.json')).exists()
    assert not (out/'STOP').exists() and not list(out.glob('FAILURE*'))
    put(out/(role+'_IDENTITY.json'),dict(**health(),role=role))
    return out

def finish(out,role,status,**data):
    assert not (out/'STOP').exists()
    put(out/(role+'.json'),dict(**BASE,**who(),role=role,status=status,registration=os.environ['STAGE_REG_HASH'],
                                 resource_end=health(),**data))

def seal(out, report, entry, expected, expected_result):
    """Use an immutable excerpt in the ledger. The status page changes by prepending."""
    signal.signal(signal.SIGALRM,timeout)
    signal.alarm(150)
    with locked():
        res=health()
        assert not list(out.glob('FAILURE*')) and not (out/'STOP').exists()
        assert not (out/'RECEIPT.sha256').exists()
        r=load(out/'REGISTRATION.json')
        c=load(out/'CLOSEOUT.json')
        assert c['registration']==sha(out/'REGISTRATION.json')==expected and sha(out/'RESULT.json')==expected_result
        assert sha(S)==r['prior_status']
        verify(r['pins'])
        verify(c['completed'])
        retire(r['retired']+[(r['pid'],r['ticks'])]+[(load(ROOT/p)['pid'],load(ROOT/p)['ticks']) for p in c['completed'] if p.endswith('.json')])
        old=S.read_bytes()
        put(out/'STATUS_ENTRY.md',entry)
        put(out/'REPORT.md',report)
        payload=sorted(set([p for p in out.iterdir() if p.is_file()]+[ROOT/p for p in r['pins']]))
        ledger={rel(p):sha(p) for p in payload}
        put(out/'SHA256.txt',''.join(h+'  '+s+'\n' for s,h in ledger.items()))
        verify(ledger)
        tmp=S.with_name('.'+r['task']+'.status.pending')
        merged=entry.encode()+old
        assert bytes_used(out)+len(merged)+2**20 < r['max_bytes']
        assert sha(S)==r['prior_status'] and not tmp.exists()
        with tmp.open('xb') as f:
            f.write(merged)
            f.flush()
            os.fsync(f.fileno())
        assert tmp.read_bytes()==merged and S.read_bytes()==old
        os.replace(tmp,S)
        assert S.read_bytes()==merged
        put(out/'LOCAL_READBACK.json',dict(**BASE,**res,items=len(ledger),all_sha256_equal=True,
            input_pins=len(r['pins']),status_before=r['prior_status'],status_after=sha(S),
            previous_status_exact_suffix=True,sha256_list=sha(out/'SHA256.txt'),result=expected_result))
        names=['SHA256.txt','LOCAL_READBACK.json']
        put(out/'RECEIPT.sha256',''.join(sha(out/n)+'  '+rel(out/n)+'\n' for n in names))
        for p in [out/'RECEIPT.sha256',out/'SHA256.txt']:
            verify({s[66:]:s[:64] for s in p.read_text().splitlines()})
        assert bytes_used(out)+len(merged)<r['max_bytes']
        print('SEALED',len(ledger),bytes_used(out),sha(out/'RECEIPT.sha256'),sha(S))
    signal.alarm(0)

"""T1156 synthetic contract. Shared process, provenance and atomic I/O only."""
import os,sys,fcntl,subprocess,time,traceback,contextlib,json,hashlib
from pathlib import Path
import numpy as np
import t1091_r1_exporter as x
R,D,E=x.RUNS,x.DOC,x.HERE
O=R/'t1156_synthetic';I=R/'t1155_motion/incident';T=R/'t1150_contact'
STATUS=x.ROOT/'stage/docs/RESEARCH_STATUS.md';P=D/'T1156_SYNTHETIC_PROTOCOL.md'
PRIOR='d1b04c9c7bf9db5fd2bd14b21faf6f707331ee74dae805232057622a2fde5cfa'
PH='fe14fb184f4cc5ac094ad98cf4c9c8ae93854d7c5005148fd4c325361c533a72'
BASE=dict(actor_gate='NO-GO',synthetic_only=True,physics=0,policy_queries=0,real_rows=0,**x.BASE)
def rel(p):return str(p.relative_to(x.ROOT))
def get(k):return x.read(O/(k+'.json'))
def retired(z):
    path=Path('/proc',str(z['pid']),'stat')
    assert not path.exists() or int(path.read_text().rsplit(')',1)[1].split()[19])!=int(z['ticks'])
    return [int(z['pid']),int(z['ticks'])]
def check(g):
    g.check()
    assert not (O/'STOP').exists() and not list(O.glob('*FAIL*')) and not list(D.glob('T1156_FAIL*'))
    assert not (O/'RECEIPT.sha256').exists() and time.monotonic()-g.start<180
def write(k,obj):
    data=x.dumps(obj)
    assert json.loads(data)==obj
    final=O/(k+'.json');tmp=O/(k+'.pending')
    with tmp.open('x') as f:f.write(data+'\n');f.flush();os.fsync(f.fileno())
    assert x.read(tmp)==obj
    os.link(tmp,final);tmp.unlink()
    assert get(k)==obj
def arrays(k,data):
    p=O/(k+'.npz')
    assert all(v.dtype.kind in 'fiub' and np.isfinite(v).all() for v in data.values())
    with p.open('xb') as f:np.savez(f,**data);f.flush();os.fsync(f.fileno())
    with np.load(p,allow_pickle=False) as z:
        assert set(z.files)==set(data) and all(np.array_equal(z[n],v) for n,v in data.items())
    return x.sha(p)
def load(k):
    with np.load(O/(k+'.npz'),allow_pickle=False) as z:return dict(z)
def services():
    assert not subprocess.check_output(['systemctl','--user','list-units','stage*.service','--state=running,activating','--no-legend'],text=True).strip()
    for n in range(1150,1157):
        name='contact' if n==1150 else 'synthetic' if n==1156 else 'motion'
        assert subprocess.check_output(['systemctl','--user','show',f'stage-t{n}-{name}.service','-p','MainPID','--value'],text=True).strip()=='0'
def verify(g,pins):
    for k,v in pins.items():
        check(g);p=x.ROOT/k
        assert p.resolve().is_relative_to(x.ROOT) and not p.is_symlink() and x.sha(p)==v,k
def locks(stack):
    for p in (R.parent/'.stage_gpu.lock',R/'.stage_gpu.lock'):
        f=stack.enter_context(p.open('rb'));fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
def register(g,stack):
    assert not list(R.glob('t1156*')) and x.sha(P)==PH
    locks(stack)
    pins={};exits=set()
    def pin(p,h=None):
        d=x.sha(p);assert h is None or d==h,p
        assert pins.setdefault(rel(p),d)==d
    for folder,h in [(I,'5befae186ce980bde8a0c4769266b11b234ba8c0130a5c88bf054acd0daecfa5'),
                     (T,'6972e69825104903966094149203e8617e77475b072acd18887895412979bf35')]:
        pin(folder/'RECEIPT.sha256',h)
        for s in (folder/'RECEIPT.sha256').read_text().splitlines():pin(x.ROOT/s[66:],s[:64])
        a=x.read(folder/'LOCAL_READBACK.json');exits.add(tuple(retired(a)))
        for k,pair in a['retired_by_role'].items():
            assert retired(x.read(folder/(k+'.json')))==pair;exits.add(tuple(pair))
    book={s[66:]:s[:64] for s in (I/'SHA256.txt').read_text().splitlines()}
    for p in [I/'SCOPE.json',I/'INDEPENDENT.json',I/'ACCOUNTING.json',I/'STATUS_ENTRY.md',T/'REGISTRATION.json',
            E/'t1091_r1_exporter.py',E/'t1093_gpu.py',E.parent/'retention_memory/resource_isolation.py',
            E.parent/'night_20261130_1201/stage1130_resources.py',
            *[D/(k+'.md') for k in 'T1155_INCIDENT_PROTOCOL T1155_INCIDENT_REPORT T1151_MOTION_PROTOCOL T1150_CONTACT_REPORT T1149_TAIL_PROTOCOL T1091_MIN_REV1_PROTOCOL T1113_ACTOR_DECISION'.split()]]:
        pin(p,book[rel(p)])
    incident=x.read(I/'LOCAL_READBACK.json')
    assert incident['status_after']==PRIOR and STATUS.read_bytes().startswith((I/'STATUS_ENTRY.md').read_bytes())
    assert x.read(I/'INDEPENDENT.json')['science']=='INVALID_NOT_AUDITED'
    for p,t in incident['retired_predecessors']:exits.add(tuple(retired(dict(pid=p,ticks=t))))
    assert len(exits)==182
    for p in [P,*[E/f't1156_{n}.py' for n in ['io','fixtures','motion','audit']]]:pin(p)
    verify(g,pins);check(g);O.mkdir()
    write('REGISTRATION',dict(pins=pins,retired_predecessors=[list(pair) for pair in sorted(exits)],prior_status=PRIOR,
        seconds=180,bytes=32*2**20,seed=1156001,folds=32,arms=9,rows=288,limit_per_route=64,
        split='SYNTHETIC_ONLY',features=[18,24],horizon=300,dt=.002,**x.identity(),**BASE))
    print('REGISTERED',len(pins),len(exits),x.sha(O/'REGISTRATION.json'))
def run(fn):
    with x.locked(),contextlib.ExitStack() as stack:
        f=stack.enter_context((R.parent/'.stage_native_exclusive.lock').open('rb'));fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        services();g=x.Guard();check(g);assert x.sha(STATUS)==PRIOR
        for n in [*range(8,16),*range(24,32)]:
            assert Path(f'/sys/devices/system/cpu/cpu{n}/topology/thread_siblings_list').read_text().strip()==f'{n%16},{n%16+16}'
        if fn is not register:
            reg=get('REGISTRATION');retired(reg);verify(g,reg['pins'])
            for pid,t in reg['retired_predecessors']:retired(dict(pid=pid,ticks=t))
        try:fn(g,stack)
        except BaseException:
            x.write((O if O.is_dir() else D)/('T1156_FAIL_'+str(time.time_ns())+'.json'),dict(stage=fn.__name__,trace=traceback.format_exc(),**x.identity(),**BASE))
            raise
if __name__=='__main__':run(register)

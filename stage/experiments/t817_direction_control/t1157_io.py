"""T1157 synthetic provenance, process isolation and single-entry publication."""
import os,fcntl,subprocess,time,traceback,contextlib,json,hashlib
from pathlib import Path
import numpy as np
from t1156_io import x,rel,retired,locks,services as previous_services
E,D,R=x.HERE,x.DOC,x.RUNS
PREV=R/'t1156_synthetic'
O=R/'t1157_crossing'
STATUS=x.ROOT/'stage/docs/RESEARCH_STATUS.md'
P=D/'T1157_CROSSING_PROTOCOL.md'
PRIOR='b07f1a446eb7c023068096f361997c6f31c88e3eeab5e594a361034e087117b5'
PH='4ee3783a38ad1c3b6975c488680a8fb09be9dd8bf52d1e877b0a9958782d4321'
RC='79ab9b511c2c827e03dec63416584f38801e31889122c39a5306d572d55b7608'
BASE=dict(synthetic_only=True,real_rows=0,physics=0,policy_queries=0,solves=0,actor_gate='NO-GO',**x.BASE)
def get(k):return x.read(O/(k+'.json'))
def digest(k):return x.sha(O/(k+'.json'))
def put(p,b):
    with p.open('xb') as f:f.write(b);f.flush();os.fsync(f.fileno())
    assert p.read_bytes()==b
def write(k,obj):
    dest=O/(k+'.json');draft=O/(k+'.pending')
    b=(x.dumps(obj)+'\n').encode()
    assert json.loads(b)==obj
    put(draft,b);os.link(draft,dest);draft.unlink()
    assert get(k)==obj
def arrays(k,**values):
    assert all(v.dtype.kind in 'fiub' and np.isfinite(v).all() for v in values.values())
    p=O/(k+'.npz')
    with p.open('xb') as f:np.savez(f,**values);f.flush();os.fsync(f.fileno())
    with np.load(p,allow_pickle=False) as z:
        assert set(z.files)==set(values) and all(np.array_equal(z[n],v) for n,v in values.items())
    return x.sha(p)
def services():
    previous_services()
    assert subprocess.check_output(['systemctl','--user','show','stage-t1157-crossing.service','-p','MainPID','--value'],text=True).strip()=='0'
def check(g):
    g.check()
    assert time.monotonic()-g.start<150 and not any((O/k).exists() for k in ['STOP','RECEIPT.sha256'])
    assert not list(O.glob('*FAIL*')) and not list(D.glob('T1157_FAIL*'))
def verify(g,pins):
    for k,h in pins.items():
        check(g);p=x.ROOT/k
        assert p.resolve()==p and p.is_relative_to(x.ROOT) and x.sha(p)==h,k
def register(g,stack):
    assert x.sha(P)==PH and not list(R.glob('t1157*')) and x.sha(PREV/'RECEIPT.sha256')==RC
    locks(stack)
    pins={rel(PREV/'RECEIPT.sha256'):RC}
    def entries(p):
        assert x.sha(p)==pins[rel(p)]
        for s in p.read_text().splitlines():
            assert 'ticks.json' not in s and 'decisions.json' not in s
            assert pins.setdefault(s[66:],s[:64])==s[:64]
    entries(PREV/'RECEIPT.sha256');entries(PREV/'SHA256.txt')
    assert len(pins)==44
    pins[rel(D/'T1104_REWARD_PROTOCOL.md')]='e4c8ae14358b7eb5661992417cc142e25c7810caa3c532505c6639ced9c17db8'
    sources=[P,*[E/f't1157_{n}.py' for n in ['io','rays','forecast','audit']]]
    for p in sources:pins[rel(p)]=x.sha(p)
    verify(g,pins)
    a=x.read(PREV/'LOCAL_READBACK.json')
    assert a['status_after']==PRIOR and a['full_positive_path']=='NOT_EXERCISED' and a['decision']=='NO-GO'
    assert STATUS.read_bytes().startswith((PREV/'STATUS_ENTRY.md').read_bytes())
    ids={tuple(retired(a))}
    for k,pair in a['retired_by_role'].items():
        assert retired(x.read(PREV/(k+'.json')))==pair;ids.add(tuple(pair))
    for pid,t in a['retired_predecessors']:ids.add(tuple(retired(dict(pid=pid,ticks=t))))
    assert len(ids)==187
    spec=json.loads(P.read_text().split('```json\n')[1].split('\n```')[0])
    assert len(spec)==len(set(s[0] for s in spec))==18 and all(len(s)==6 for s in spec)
    assert len(pins)==50
    check(g);O.mkdir()
    write('REGISTRATION',dict(pins=pins,prior_status=PRIOR,retired_predecessors=[list(k) for k in sorted(ids)],
        spec=spec,spec_sha=x.digest(spec),split='SYNTHETIC_ONLY',seconds=150,bytes=16*2**20,
        windows=36,clock_us=2000,history_stride=100,horizon=300,rays=10368,distances_per_kind=43200,
        resources=g.stats(),**x.identity(),**BASE))
    print('registered',len(pins),len(ids),digest('REGISTRATION'))
def run(fn):
    with x.locked(),contextlib.ExitStack() as stack:
        f=stack.enter_context((R.parent/'.stage_native_exclusive.lock').open('rb'))
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        services();g=x.Guard();check(g)
        assert x.sha(STATUS)==PRIOR and x.sha(P)==PH
        for n in [*range(8,16),*range(24,32)]:
            assert Path(f'/sys/devices/system/cpu/cpu{n}/topology/thread_siblings_list').read_text().strip()==f'{n%16},{n%16+16}'
        if fn is not register:
            assert O.resolve()==O and (O/'REGISTRATION.json').resolve()==O/'REGISTRATION.json'
            assert digest('REGISTRATION')==os.environ['T1157_REG_SHA']
            if fn.__name__!='rays':
                assert (O/'INPUTS.json').resolve()==O/'INPUTS.json' and digest('INPUTS')==os.environ['T1157_INPUT_SHA']
            r=get('REGISTRATION');retired(r);verify(g,r['pins'])
            assert r['spec_sha']==x.digest(r['spec']) and r['spec']==json.loads(P.read_text().split('```json\n')[1].split('\n```')[0])
            for p,t in r['retired_predecessors']:retired(dict(pid=p,ticks=t))
        try:fn(g,stack)
        except BaseException:
            x.write((O if O.is_dir() else D)/('T1157_FAIL_'+str(time.time_ns())+'.json'),
                dict(stage=fn.__name__,trace=traceback.format_exc(),**x.identity(),**BASE))
            raise
if __name__=='__main__':run(register)

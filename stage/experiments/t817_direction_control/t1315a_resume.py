"""T1315A. Resume unconsumed roles only, with a separate audit of persisted evidence."""
from t1178_control import *
import t1315_algebra as a
import t1315_control as c
import t965_policy as net
import math
from unittest.mock import patch
ORIG=a.O
O=R/'t1315a_remaining'
FILE=Path(__file__).resolve()
PRO=D/'T1315A_REMAINING.md'
RH='a051b67512894cc5e3b3fdeab6436b6ba64a9768b7e899b7a90f55cdec6ea459'
RAW='cb15b08eb9840946ca76167bb66fadfa6890665dea22aa723e9b1254f1110846'
HIST=str(Path.home()/'catkin_ws/src/mk-mini')
def attach():
    c.O=a.O=O
    assert ORIG!=O

def audit(art):
    p=ORIG/'ZERO_COLD/slot00'
    src=load(ORIG/'REGISTRATION.json')
    assert sha(ORIG/'REGISTRATION.json')==RH and sha(p/'PERSISTED.json')==RAW
    assert sha(ORIG/'RESULT.json')=='fe0102576b69400179c24181e9b991cd5897dcc6845648dc9f68877ef4df3069'
    assert sha(ORIG/'FIXTURE.json')=='30866e61f765b5f543671af9eb1ed427edbc033072a41eb9b7c97fe9f10559fc'
    assert not any((ORIG/q).exists() for q in ['TRAIN','EVAL','ZERO_MAIN','POLICY_SEAL.json'])
    assert not list(ORIG.rglob('*.npz')) and not (p/'DONE.json').exists()
    x=load(p/'PERSISTED.json');y=load(p/'EXCEPTION.json')
    ident=load(p/'IDENTITY.json')
    assert ident['pid']==x['pid'] and ident['ticks']==x['ticks'] and ident['cpu']==x['cpu']
    assert load(ORIG/'FIXTURE.json')['wall_ns']<ident['wall_ns']<x['wall_ns']<y['wall_ns']<load(ORIG/'RESULT.json')['wall_ns']
    verify(src['pins'])
    assert 'cwd in (str(ROOT)' in (ORIG/'ZERO_COLD/ZERO_COLD_00.log').read_text()
    assert x['final_cwd']==HIST and x['cpu']==[14] and x['wall_ns']<y['wall_ns']
    assert [x['pid'],x['ticks']]==[y['pid'],y['ticks']]==load(ORIG/'ZERO_COLD/ZERO_COLD_PIDS.json')['ids'][0]
    assert "cwd in (str(ROOT)" in y['trace'] and 'AssertionError' in y['trace']
    assert load(ORIG/'FAILURE.json')['phase']=='ZERO_COLD'
    assert src['cards']==a.cards() and set(x['data'])==set(src['cards'])
    assert len(list(p.glob('F*/QUERY.json')))==len(list(p.glob('F*/RESET.json')))==24
    for k,rec in x['data'].items():
        assert load(p/k/'RESET.json')==dict(name=k,zero=True)
        initial=load(p/k/'QUERY.json')['initial']
        assert initial=={f:v for f,v in rec.items() if f not in ['action','gap']}
        assert all(key in src['pins'] for key in rec['limits']['producer'].values())
        assert len(rec['frame'])==len(rec['state'])==64 and rec['limits']['dt']==.002
        assert len(rec['action'])==2 and all(abs(v)<=1 for v in rec['action'])
        assert len(rec['gap'])==3 and min(rec['gap'])>0 and rec['gap'][2]>.15
        assert math.isclose(rec['reset_goal_distance'],math.dist(src['cards'][k]['pose'][:2],src['cards'][k]['goal']),abs_tol=1e-10)
    ids=src['retired']+[[q['pid'],q['ticks']] for q in [src,x,load(ORIG/'FIXTURE.json')]]
    retire(ids);verify(art)
    return x['data'],ids

def child():
    attach()
    k=sys.argv.pop(1)
    assert sys.argv[1] in c.STAGES[2:]
    if k=='worker':
        import t1315_worker as w
        w.O=O
        original=os.chdir
        def scoped(path):
            if str(path)==HIST:path=ROOT/'stage/runtime/mk-mini'
            if isinstance(path,int):raise RuntimeError('unrecognized directory descriptor')
            p=Path(path).resolve()
            assert p.is_relative_to(ROOT),p
            original(p)
        with patch.object(os,'chdir',scoped):w.entry()
    else:
        assert k=='compute'
        import t1315_compute as m
        m.O=O;m.entry()

def supervise(role,reg,rh):
    process=subprocess.Popen
    def launch(argv,**kwargs):
        assert argv[5] in [str(E/'t1315_worker.py'),str(E/'t1315_compute.py')]
        kind='worker' if argv[5].endswith('_worker.py') else 'compute'
        return process([*argv[:5],str(FILE),kind,*argv[6:]],**kwargs)
    with patch.object(subprocess,'Popen',launch):
        c.launch_batch(role,reg,rh)

def main():
    attach()
    with locked():
        adm=health();src=load(ORIG/'REGISTRATION.json')
        assert sha(S)==c.PRIOR and not list(R.glob('t1315a*'))
        pins=dict(src['pins'])
        for p in [FILE,PRO,*ORIG.rglob('*')]:
            if p.is_file():pins[rel(p)]=sha(p)
        verify(pins)
        now=time.monotonic();assert now-src['start']<3500
        reg=dict(src,task='T1315A',parent_registration=RH,admission=adm,pins=pins,order=c.STAGES[2:],**who())
        O.mkdir();put(O/'REGISTRATION.json',reg)
        rh=sha(O/'REGISTRATION.json')
        print('REGISTERED',rh,'elapsed',round(now-src['start'],1),flush=True)
        phase='persisted_audit';sealed={}
        try:
            rows,ids=audit(pins)
            put(O/'RECOVERY_AUDIT.json',dict(raw=RAW,items=24,retired=len(ids),prior_exit='FAILED',
                cold_replayed=False,unspent_probe_calls=24,science=0,**who()))
            (O/'ZERO_COLD').mkdir()
            put(O/'ZERO_COLD/SEAL.json',dict(episodes=rows,raw=RAW,source=rel(ORIG),new_calls=0,**who()))
            sealed={rel(p):sha(p) for p in O.rglob('*') if p.is_file()}
            assert net.digest(a.base())==a.HASH
            for phase in reg['order']:
                assert sha(S)==c.PRIOR and sha(O/'REGISTRATION.json')==rh and not (O/'STOP').exists()
                assert bytes_used(O)+bytes_used(ORIG)<2**31 and time.monotonic()-reg['start']<3590
                verify(pins);verify(sealed)
                put(O/(phase+'_ADMIT.json'),health())
                if phase=='TRAIN':
                    assert load(ORIG/'FIXTURE.json')['data']['synthetic'] and (O/'ZERO_MAIN_END.json').exists()
                    put(O/'ADMISSION.json',dict(approved=True,zero_steps=0,zero_updates=0,
                       probes=48,independent=RAW,main=sha(O/'ZERO_MAIN/SEAL.json'),fixture=sha(ORIG/'FIXTURE.json'),**who()))
                if phase=='EVAL':a.states('EVAL')
                supervise(phase,reg,rh)
                verify(sealed)
                sealed={rel(p):sha(p) for p in O.rglob('*') if p.is_file()}
            cnt=c.totals()
            assert cnt['optimizer_steps']==2 and cnt['probe_queries']==cnt['probe_resets']==24
            assert cnt['train']['complete']==64 and cnt['evaluation']['complete']==48
            verify(pins);verify(sealed)
            final=load(O/'MAIN_EVAL.json')['data']
            result=dict(status='PILOT_PASS_NO_PROMOTION' if final['passed'] else 'PILOT_FAIL_ROLLBACK',**final)
        except BaseException:
            put(O/'FAILURE.json',dict(phase=phase,trace=traceback.format_exc(),**who()))
            result=dict(status='STOP_ROLLBACK',failed_phase=phase,passed=False)
        assert net.digest(a.base())==a.HASH and sha(a.ACT)==pins[rel(a.ACT)]
        cnt=c.totals()
        for k in ('probe_resets','probe_queries'):cnt[k]+=24
        put(O/'RESULT.json',dict(**result,counts=cnt,active_model=a.HASH,discard_candidates=not result['passed'],
                 old_gate='NO-GO',promoted=False,remote='NOT_VERIFIED',registration=rh,**who()))
        put(O/'CLOSEOUT.json',dict(result=sha(O/'RESULT.json'),usage=bytes_used(O),elapsed=time.monotonic()-reg['start'],**health()))
        print(result['status'],cnt,sha(O/'RESULT.json'),flush=True)
        if result['status']=='STOP_ROLLBACK':raise SystemExit(1)
if __name__=='__main__':
    if len(sys.argv)>1:child()
    else:main()

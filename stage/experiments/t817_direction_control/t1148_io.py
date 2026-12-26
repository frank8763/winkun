"""T1148 provenance, locks and bounded entry points only."""
import fcntl,subprocess,time,traceback,os,shutil
from contextlib import ExitStack
from pathlib import Path
import t1091_r1_exporter as x
R,D,E=x.RUNS,x.DOC,x.HERE
C=R/'t1144_single';O=R/'t1148_rank';H=R/'t1145_hazard';S=R/'t1097_returns';N=R/'t1119_action_error_audit/recovery';M=R/'t1098_readout/preflight'
P=D/'T1148_RANK_PROTOCOL.md';REG=O/'REGISTRATION.json';STATUS=x.ROOT/'stage/docs/RESEARCH_STATUS.md'
PRIOR='a03ebc954dae7ca9e42159a94f69811ef0872a04dd117732e00901ad285e39b8'
BASE=dict(actor_gate='NO-GO',physics=0,policy_queries=0,new_layouts=0,**x.BASE)
def rel(p):return str(p.relative_to(x.ROOT))
def get(k):return x.read(O/(k+'.json'))
def retired(d):
    p=Path('/proc',str(d['pid']),'stat')
    assert not p.exists() or int(p.read_text().rsplit(')',1)[1].split()[19])!=int(d['ticks'])
    return [int(d['pid']),int(d['ticks'])]
def check(g):
    g.check()
    assert time.monotonic()-g.start<210 and not (O/'STOP').exists() and not (O/'RECEIPT.sha256').exists()
    assert not list(O.glob('*FAIL*')) and not list(D.glob('T1148_FAIL*'))
def verify(pins,g):
    for k,h in pins.items():
        g.check();f=x.ROOT/k
        assert f.resolve().is_relative_to(x.ROOT) and x.sha(f)==h,k
def services():
    assert not subprocess.check_output(['systemctl','--user','list-units','stage*.service','--state=running,activating','--no-legend'],text=True).strip()
    for u in ('stage-t1146-clearance.service','stage-t1147-return-duration.service','stage-t1148-rank.service','stage-t1137-hold.service','stage-t1140-rear.service','stage-t1142-corridor.service','stage-t1143-triangle.service','stage-t1144-single.service','stage-t1145-hazard.service','stage-t1130-turn.service'):
        assert subprocess.check_output(['systemctl','--user','show',u,'-p','MainPID','--value'],text=True).strip()=='0'
DEV=R/'t1099_value_r2/dev.json';MAN=M/'manifest.jsonl';SUP=M/'support_contract.json'
U=R/'t1146_clearance';V=R/'t1147_return_duration'
def register(g,stack):
    assert not list(R.glob('t1148*')) and x.sha(P)==PROTOCOL_HASH
    for n in [*range(8,16),*range(24,32)]:
        assert Path(f'/sys/devices/system/cpu/cpu{n}/topology/thread_siblings_list').read_text().strip()==f'{n%16},{n%16+16}'
    pins={};exits=set()
    def pin(p,h=None):
        check(g);s=x.sha(p);assert h is None or h==s,p
        assert pins.setdefault(rel(p),s)==s
    def ledger(p,h,all_rows=False):
        pin(p,h);book={}
        for line in p.read_text().splitlines():
            q=x.ROOT/line[66:];book[rel(q)]=line[:64]
            if all_rows:pin(q,line[:64])
        return book
    def exited(v):exits.add(tuple(retired(v)))
    ledger(H/'RECEIPT_R1.sha256','314310f97d2df905e29cc5f61d3f818f0b16e3290a33b147de2c5010dc283c3e',True)
    h=ledger(H/'SHA256_R1.txt','a21dd8760ac3e54c03003a3791e6ebfb345b611f836dfbd12484066f93d3d94c')
    a=x.read(H/'LOCAL_READBACK_R1.json');exited(a)
    assert a['identity_audit']=='PASS_IDENTITY_AUDIT'
    for p in [H/'REGISTRATION.json',H/'CASES.json',H/'IDENTITY_AUDIT.json',H/'INDEPENDENT.json',S/'split_manifest.json',E/'t1091_r1_exporter.py',E/'t1093_gpu.py',
              E.parent/'retention_memory/resource_isolation.py',E.parent/'night_20261130_1201/stage1130_resources.py',D/'T1091_MIN_REV1_PROTOCOL.md',D/'T1113_ACTOR_DECISION.md']:
        pin(p,h[rel(p)])
    for pid,t in a['retired']+x.read(H/'REGISTRATION.json')['retired_predecessors']:exited(dict(pid=pid,ticks=t))
    for d,rc,book in [(U,'d3f19e1d0f2c88f28bbab42260fe9cc5ae5d6660e7acbd027dd8da2b7d44bd1d','2bfb365afbca3a5c3fd6ecada14a5cf7b0154a3bd5fad13da6547fb5a4ec1c2e'),
                      (V,'8e013594b0b4af75b66ad65edb344af5328d48c71e8107d897efc060d6728b0e','3700b02722cd9ea7529a0b5b76eb3872718c7b5d154d42257ef619d3ddc411e7')]:
        ledger(d/'RECEIPT.sha256',rc,True);ledger(d/'SHA256.txt',book,True)
        for tag in ['REGISTRATION','RESULT','INDEPENDENT']:
            meta=x.read(d/(tag+'.json'));exited(meta)
            if d==V and tag=='REGISTRATION':prior47=meta['prior_status']
    assert x.sha(STATUS)==PRIOR
    old=STATUS.read_bytes().split(b'\n\n',2)[2]
    assert __import__('hashlib').sha256(old).hexdigest()==prior47==x.read(U/'LOCAL_READBACK.json')['status_after']
    ledger(N/'SHA256.txt','cf405975297bee121c165d77117b0a8cae1064e70136a41996eaebe48f337809',True)
    pin(N/'LOCAL_READBACK.json','c63ae413cabb84092ff931a6d9034af39ce5b250c43c28b147e3832b730674f7')
    assert x.read(N/'INDEPENDENT_RECHECK.json')['pairs']['models']['split']['ok']==884
    for p in [DEV.parent/'FROZEN.json',DEV.parent/'END.json',N/'INDEPENDENT_RECHECK.json']:
        pin(p);exited(x.read(p))
    pin(MAN,'6e99e5b334f1b583d973c13f4ff5ebfbd0650f5d33825da55941c1a489f2f07a')
    pin(DEV,'f6785d45bcdd440d4de422bc99261fe2ae64a9831993380d214563226c9a0068')
    rootbook=ledger(C/'SHA256.txt','d3422eb2ec1b6a3078b70c6b489df0db1fb0ee1ba19b01314da1b254a760272b')
    pin(SUP,rootbook[rel(SUP)]);assert x.sha(SUP)=='290d3bea631135930b8a6d017b57efe7efb6ba50b9e168e18bee4a5ba5495d49'
    for s in 'T1120_MODEL_DISAGREEMENT_REPORT T1121_TERM_ATTRIBUTION_REPORT T1136_HANDOFF_REPORT T1144_SINGLE_REPORT'.split():pin(D/(s+'.md'))
    for p in [P,E/'t1148_io.py',E/'t1148_rank.py',E/'t1148_audit.py']:pin(p)
    verify(pins,g);check(g);O.mkdir()
    x.write(REG,dict(pins=pins,retired_predecessors=sorted(exits),prior_status=PRIOR,split='TRAIN complete for distances, seen DEVELOPMENT for scoring, no holdout',
        quantities=['all_steps','same_step','same_step_segment','no_exemption'],d_max=.0618029965255788,required=924,tie=1e-10,goal=0.95,
        limits=dict(seconds_per_route=210,seal_s=120,bytes=24*2**20,ticks=0,manifest=4437,development=837,scored=243,train=2214,
                    pairs=972,subsets=13824,order_states=41472,fixtures=12,legacy_metadata_only=True),
        resources=g.stats(),**BASE,**x.identity()))
    print('registered',len(pins),len(exits),x.sha(REG))
PROTOCOL_HASH='95988d9b63bc5b87b840e2fb2bd4cf5c6f9ac1b785b8c2e0438f62ffe82dc9e4'
def run(fn):
    with x.locked(),ExitStack() as stack:
        f=stack.enter_context((R.parent/'.stage_native_exclusive.lock').open('rb'));fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        services();g=x.Guard();check(g);assert x.sha(STATUS)==PRIOR
        if fn is register:assert not O.exists()
        else:
            v=x.read(REG);retired(v);assert x.sha(STATUS)==v['prior_status'];verify(v['pins'],g)
        try:fn(g,stack)
        except BaseException:
            x.write((O if O.exists() else D)/('T1148_FAIL_'+str(time.time_ns())+'.json'),dict(trace=traceback.format_exc(),phase=fn.__name__,**x.identity(),**BASE))
            raise
if __name__=='__main__':run(register)

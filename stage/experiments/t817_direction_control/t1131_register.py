"""T1131. Offline component distances, pre-handoff prediction and measured reward attribution."""
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
from collections import Counter
import fcntl,gzip,json,math,sys,subprocess,time,traceback
import numpy as np
import t1091_r1_exporter as x
R=x.RUNS;E=x.HERE;D=x.DOC
O=R/'t1131_clearance';T=R/'t1130_turn';A=T/'analysis'
REG=O/'REGISTRATION.json'
def rel(p):return str(p.relative_to(x.ROOT))
def retired(z):
    p=Path('/proc',str(z['pid']),'stat')
    return not p.exists() or int(p.read_text().rsplit(')',1)[1].split()[19])!=int(z['ticks'])
def verify(reg,g):
    for k,h in reg['pins'].items():
        g.check()
        assert x.sha(x.ROOT/k)==h,k
    assert not (O/'STOP').exists()
def register(g):
    assert not O.exists() and not list(R.glob('t1131*'))
    assert not subprocess.check_output(['systemctl','--user','list-units','stage*.service','--state=running','--no-legend'],text=True).strip()
    for i in range(8,16):assert Path(f'/sys/devices/system/cpu/cpu{i}/topology/thread_siblings_list').read_text().strip()==f'{i},{i+16}'
    for name in ['RECEIPT.sha256','SHA256.txt']:subprocess.run(['sha256sum','--check','--quiet',str(T/name)],check=True,cwd=x.ROOT)
    last=x.read(T/'LOCAL_READBACK.json')
    assert last['files']==1140 and last['decision']=='NO-GO' and last['sha256_list']==x.sha(T/'SHA256.txt')
    assert retired(last) and all(retired(dict(pid=p,ticks=t)) for p,t in last['retired'])
    prior={l.split('  ',1)[1]:l[:64] for l in (T/'SHA256.txt').read_text().splitlines()}
    cold=x.read(T/'cold/RESULT.json')
    assert cold['steps']==268588 and cold['episodes']==192 and cold['status']=='PASS'
    audit=x.read(A/'INDEPENDENT.json')
    assert audit['status']=='PASS_CONTINUED_AGGREGATION' and audit['engineering']=='FAIL'
    old=x.read(R/'t1109_fork/REGISTRATION.json')['cards']
    cards=x.read(T/'REGISTRATION.json')['cards']
    assert len(old)==32 and len(cards)==64
    assert len({c['layout'] for c in cards.values()})==8 and all(x.partition(c['layout'])==c['split']=='TRAIN' for c in cards.values())
    inputs=[T/'REGISTRATION.json',T/'cold/RESULT.json',R/'t1109_fork/REGISTRATION.json',R/'t1111_early/REGISTRATION.json',
            T/'FIELD_UNIT_MAP.json',T/'zero/RESULT.json',T/'AUDIT_FAIL_1797597758312152399.json',D/'T1130_TURN_PROTOCOL.md',D/'T1130_TURN_REPORT.md',
            *[A/(j+'.json') for j in ['INDEPENDENT','RESULT','CASES','PAIRS']],x.ENV,x.V7/'phase10_stage1a_dense_env.py',
            R/'t1128_factory/patched.mjb',R/'t1128_factory/ASSEMBLY_CONTRACT.json',R.parent/'t444_paired_retention/geometry.mjb.gz']
    for s in ['t1091_r1_cold','t1096_cold','t1123_independent','t1093_gpu','t1098_data','t1098_fit','t1091_r1_exporter','t1096_geometry_audit','t1128_guard','t1129_independent',
              't946_geometry','t947_range','t1130_score','t1130_cold','t1130_turn']:
        inputs.append(E/(s+'.py'))
    paths={}
    for i,base in enumerate(sorted(old)):
        for side in ['O','M']:
            n=base+'_'+side
            assert (cards[n]==old[base])==(side=='O')
            for j,a in enumerate('NLR'):
                p=(R/('t1111_early' if not j else 't1109_fork')/'physical'/f'slot{i%16}'/(base+'-B0') if side=='O' and j<2
                   else T/'physical'/f'slot{i%16}'/(n+f'-B{j}'))/'ticks.jsonl.gz'
                paths[n+':'+a]=rel(p);inputs.append(p)
    assert len(set(paths.values()))==len(paths)==192 and set(paths.values())=={k for k in prior if k.endswith('/ticks.jsonl.gz')}
    for p in inputs:
        g.check();assert prior[rel(p)]==x.sha(p),p
    inputs.extend([T/'SHA256.txt',T/'LOCAL_READBACK.json',T/'RECEIPT.sha256',D/'T1131_CLEARANCE_PROTOCOL.md',E/'t1131_clearance.py',E/'t1131_independent.py'])
    assert x.sha(D/'T1131_CLEARANCE_PROTOCOL.md')=='d42c646036bd8fcbf8cb359146bf05eabc73df5b3b63b49b52f63705364d0183'
    assert x.read(T/'REGISTRATION.json')['reward_terms'][6]=='proximity'
    assert np.__version__=='2.2.6'
    f=D/'T1131_FAIL_1797598736543365116.json'
    assert retired(x.read(f)) and 'line 58, in register' in x.read(f)['trace']
    inputs.extend([f,D/'T1131_REGISTRATION_NOTE.md',Path(__file__).resolve()])
    O.mkdir()
    x.write(REG,dict(paths=paths,pins={rel(p):x.sha(p) for p in inputs},split='seen TRAIN only',families=sorted({v['layout'] for v in cards.values()}),
      cap=dict(rows=268588,episodes=192,static_per_episode=5,rays=12892224,seconds=210,bytes=32*2**20),physics=0,policy_queries=0,
      previous_exits=1+len(last['retired']),resources=g.stats(),**x.identity(),**x.BASE))
    print('registered',x.sha(REG))
if __name__=='__main__':
    with x.locked(),(R.parent/'.stage_native_exclusive.lock').open('rb') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:register(x.Guard())
        except BaseException:
            x.write(D/f'T1131_REG_ERROR_{time.time_ns()}.json',dict(trace=traceback.format_exc(),**x.identity(),**x.BASE))
            raise

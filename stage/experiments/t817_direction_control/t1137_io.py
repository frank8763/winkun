"""Isolated T1137 post-service registration and evidence accounting. No metric code."""
from contextlib import ExitStack
from pathlib import Path
import fcntl,subprocess,sys,traceback,time,json,os
import t1091_r1_exporter as x
R,D,E=x.RUNS,x.DOC,x.HERE
O=R/'t1137_hold';A=O/'analysis';P=D/'T1137_HOLD_AUTH.json'
F=R/'t1136_handoff/FROZEN.json';H=R/'t1130_turn/analysis/CASES.json'
S=R/'t1098_readout/preflight/support_contract.json'
STATUS=x.ROOT/'stage/docs/RESEARCH_STATUS.md'
def rel(p):return str(p.relative_to(x.ROOT))
def verify(pins,g):
    for k,h in pins.items():
        g.check()
        p=x.ROOT/k
        assert p.resolve().is_relative_to(x.ROOT) and x.sha(p)==h,k
def old(v):
    p=Path('/proc',str(v['pid']),'stat')
    assert not p.exists() or int(p.read_text().rsplit(')',1)[1].split()[19])!=int(v['ticks'])
    return [int(v['pid']),int(v['ticks'])]
def get(s):return x.read(O/(s+'.json'))
def service():
    keys='ActiveState SubState Result MainPID ExecMainStatus InvocationID ExecMainPID AllowedCPUs MemoryPeak MemoryMax KillMode ExecMainStartTimestampMonotonic ExecMainExitTimestampMonotonic RuntimeMaxUSec ControlGroup TasksCurrent'
    u=get('SERVICE')
    assert u['unit']=='stage-t1137-hold.service' and u['pid']==205305 and u['ticks']==11259702
    s=dict(z.split('=',1) for z in subprocess.check_output(['systemctl','--user','show',u['unit'],'-p',','.join(keys.split())],text=True).splitlines())
    assert s['InvocationID']=='f5d0877f6e504ddabc3c0320c0564d7a' and int(s['ExecMainPID'])==u['pid']
    assert (s['ActiveState'],s['SubState'],s['Result'],s['MainPID'],s['ExecMainStatus'])==('active','exited','success','0','0')
    assert s['AllowedCPUs']=='8-15 24-31' and s['KillMode']=='control-group' and int(s['MemoryPeak'])<=int(s['MemoryMax'])==16*2**30
    dt=(int(s['ExecMainExitTimestampMonotonic'])-int(s['ExecMainStartTimestampMonotonic']))/1e6
    assert 0<dt<=7200
    return s,dt
def register(g,stack):
    assert not A.exists() and not (O/'SERVICE_EXIT.json').exists()
    pre=x.read(P);reg=get('REGISTRATION');c=get('cold/RESULT')
    assert x.sha(P)==get('SERVICE')['pre_sha']=='c3446c5014bad48a3245b63a713c1692cd928499f0b316ccf8fd5a7c3be3ca72'
    assert x.sha(STATUS)==pre['prior_status']
    s,dt=service()
    assert c['status']=='PASS' and c['episodes']==c['prefixes']==c['new_episodes']==128 and c['physics_added']==0
    assert c['steps']==get('physical/END')['steps']==c['reward_checks']<=230400 and c['source_sha']==x.sha(O/'cold/AUTH.json')
    assert c['packet_error']<=3e-7 and max(c['time_error'],c['control_error'])<=1e-10 and c['gap_error']<2e-8 and c['rtg_error']<=1e-8
    assert get('zero/RESULT')==get('verify/RESULT') and reg['cards']==pre['cards']
    ids=[old(v) for v in [pre['registrar'],get('SERVICE'),get('zero/RESOURCE')['parent'],get('verify/RESOURCE')['parent'],reg['registered'],get('cold/AUTH')]]
    samples=[]
    for folder,h in [('physical','REGISTRATION'),('cold/fresh','cold/AUTH')]:
        d=O/folder;st=x.read(d/'SAMPLING.json')
        assert st['ledger_sha256']==x.sha(d/'ISOLATION.jsonl') and st['cpus']==pre['cpu']
        logs=[json.loads(z) for z in (d/'ISOLATION.jsonl').read_text().splitlines()]
        assert logs[-1]['event']=='complete' and logs[0]['cpu']==14 and st['samples']==logs[-1]['samples']
        samples.append(st)
        for f in [d]+[d/f'slot{i}' for i in range(16)]:
            a=x.read(f/'START.json');assert a['auth']==x.sha(O/(h+'.json'))
            ids.append(old(a))
    for pins in [pre['pins'],reg['sources'],get('cold/AUTH')['pins']]:verify(pins,g)
    x.write(O/'SERVICE_EXIT.json',dict(service=s,service_identity=get('SERVICE'),elapsed_s=dt,sampling=samples,retired=ids,resource=g.stats(),**x.identity()))
    paths=[f for f in O.rglob('*') if f.is_file()]+[E/('t1137_'+n+'.py') for n in ('io','score','independent')]
    pins=dict(reg['sources']);pins.update({rel(p):x.sha(p) for p in paths})
    A.mkdir()
    x.write(A/'PLAN.json',dict(pins=pins,new=128,prior=128,natural='archived summary only',start_step=601,seconds_per_route=210,physics_added=0,**x.identity(),**x.BASE))
    print('readout registered',len(pins),dt,c)
def run(fn):
    with x.locked(),ExitStack() as stack:
        lock=stack.enter_context((R.parent/'.stage_native_exclusive.lock').open('rb'))
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not subprocess.check_output(['systemctl','--user','list-units','stage*.service','--state=running,activating','--no-legend'],text=True).strip()
        assert not (O/'STOP').exists() and not (O/'RECEIPT.sha256').exists() and not list(O.rglob('*FAIL*'))
        g=x.Guard()
        if fn is not register:
            plan=x.read(A/'PLAN.json');old(plan);verify(plan['pins'],g)
            assert x.sha(STATUS)==x.read(P)['prior_status']
        try:fn(g,stack)
        except BaseException:
            x.write(O/('READOUT_FAIL_'+str(time.time_ns())+'.json'),dict(trace=traceback.format_exc(),**x.identity(),**x.BASE))
            raise
if __name__=='__main__':run(register)

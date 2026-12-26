"""Pre-launch manifest. Old B0 sources are immutable. No native state or Actor instantiated here."""
import sys,fcntl,subprocess,traceback,time
from pathlib import Path
import t1091_r1_exporter as x
import t1130_turn as t
import t1130_cold as c
P=x.DOC/'T1130_TURN_PROTOCOL.md'
def rel(p):return str(p.relative_to(x.ROOT))
def register(g):
    assert x.sha(P)=='31364d5299c23886da33e03adb9ab15b5235d4bb01b83a05d41c04196a675098'
    assert not t.O.exists() and not t.PRE.exists()
    assert not subprocess.check_output(['systemctl','--user','list-units','stage*.service','--state=running','--no-legend'],text=True).strip()
    assert subprocess.check_output(['systemctl','--user','show','stage-t1130-turn.service','-p','LoadState','--value'],text=True).strip()=='not-found'
    for cpu in t.CPUS:assert Path(f'/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list').read_text().strip()==f'{cpu%16},{cpu%16+16}'
    prev=x.read(t.BASE/'LOCAL_READBACK.json')
    assert prev['entry']=='PASS' and prev['observability']=='PASS_SEEN_ONLY'
    retired=prev['retired']+[[prev['pid'],prev['ticks']]]
    for pid,ticks in retired:
        f=Path('/proc',str(pid),'stat')
        assert not f.exists() or int(f.read_text().rsplit(')',1)[1].split()[19])!=int(ticks)
    files=set();prior={}
    for folder in (t.BASE,x.RUNS/'t1124_two',x.RUNS/'t1126_prefix'):
        assert x.sha(folder/'SHA256.txt')==x.read(folder/'LOCAL_READBACK.json')['sha256_list']
        for h,k in [s.split('  ',1) for s in (folder/'RECEIPT.sha256').read_text().splitlines()]:assert x.sha(x.ROOT/k)==h
        for h,k in [s.split('  ',1) for s in (folder/'SHA256.txt').read_text().splitlines()]:
            if k in prior:assert prior[k]==h,k
            prior[k]=h
        files.update(folder/k for k in ('SHA256.txt','RECEIPT.sha256','LOCAL_READBACK.json'))
    cards=t.design()
    assert set(cards)==set(t.reference()) and len(cards)==64
    assert len(t.partition()['TRAIN'])==8 and x.read(t.BASE/'INDEPENDENT.json')['entry']=='PASS'
    assert x.read(t.BASE/'RESULT.json')['status']=='PASS'
    assert x.read(t.BASE/'REGISTRATION.json')['actor']==t.HASH
    assert x.read(t.BASE/'REGISTRATION.json')['actions']==[list(a) for a in t.ACTIONS]
    assert x.read(t.BASE/'REGISTRATION.json')['radius']==.0618029965255788
    synthetic=t.synthetic()
    for b in range(3):
        for k in range(18):
            assert t.command(b,k,[.25,-.27])==c.expected(b,k,[.25,-.27])
    from t1095_gate_v2 import sources
    files.update(x.ROOT/k for k in sources())
    files.update(x.ROOT/k for k in x.read(t.BASE/'REGISTRATION.json')['pins'] if k.endswith(('.py','.npz','.mjb','.mjb.gz','.sh')))
    files.update(t.BASE/k for k in ['REGISTRATION.json','RESULT.json','INDEPENDENT.json','NATIVE.jsonl'])
    files.update(x.HERE/k for k in ['t1124_workers.py','t1129_independent.py','t1128_guard.py','t1096_geometry_audit.py',
                  't1102_packet.py','t1123_independent.py','t1091_r1_export_contract_validator.py','t1130_cold.py','t1130_turn.py','t1130_run.sh'])
    files.update([P,Path(__file__).resolve(),t.assembly.O/'ASSEMBLY_CONTRACT.json',t.assembly.O/'patched.mjb',x.RUNS.parent/'t444_paired_retention/geometry.mjb.gz',
                  x.DOC/'T1129_ENTRY_REPORT.md',x.DOC/'T895_OPEN_SIDE_DESIGN.json',x.RUNS/'memory_weighted_fork/training_geometry_inventory/main_result.json',
                  x.RUNS/'t1098_readout/preflight/support_contract.json'])
    org={k[:-2]:v for k,v in cards.items() if k.endswith('_O')}
    for name in ['t1109_fork','t1111_early']:
        folder=x.RUNS/name;r=x.read(folder/'REGISTRATION.json')
        assert r['actor_sha']==t.HASH and r['cards']==org and r['reward_terms']==t.TERMS
        assert r['units']==x.sha(folder/'FIELD_UNIT_MAP.json') and r['zero']==x.sha(folder/'zero/RESULT.json')==x.sha(folder/'verify/RESULT.json')
        cold=x.read(folder/'cold/RESULT.json')
        assert cold['status']=='PASS' and cold['source_sha']==x.sha(folder/'cold/AUTH.json')
        files.update(folder/k for k in ['REGISTRATION.json','FIELD_UNIT_MAP.json','zero/RESULT.json','verify/RESULT.json','cold/AUTH.json','cold/RESULT.json'])
        known=x.read(folder/'cold/AUTH.json')['pins']
        for i,n in enumerate(sorted(org)):
            for f in ('ticks.jsonl.gz','decisions.jsonl','DONE.json'):
                p=folder/'physical'/f'slot{i%16}'/(n+'-B0')/f
                assert known[rel(p)]==prior[rel(p)]==x.sha(p),p
                files.add(p)
    assert x.sha(x.RUNS/'t1098_readout/preflight/support_contract.json')=='290d3bea631135930b8a6d017b57efe7efb6ba50b9e168e18bee4a5ba5495d49'
    for p in files:
        g.check()
        assert p.is_file() and p.resolve().is_relative_to(x.ROOT),p
        if rel(p) in prior:assert x.sha(p)==prior[rel(p)],p
    assert len([p for p in files if p.name=='ticks.jsonl.gz'])==64
    assert all(rel(p) in prior for p in [t.ACT,t.assembly.O/'patched.mjb',x.HERE/'t1129_independent.py',x.HERE/'t1124_workers.py'])
    assert not t.O.exists()
    x.write(t.PRE,dict(cards=cards,unit='stage-t1130-turn.service',actor=t.HASH,cpu=list(t.CPUS),synthetic=synthetic,
        pins={rel(p):x.sha(p) for p in files},registrar=x.identity(),prior_retired=retired,arms=['N','L','R'],roles=['zero','verify','physical','cold'],
        new_episodes=128,old_episodes=64,cap=230400,per_slot=14400,wall=7200,memory_GiB=16,bytes_limit=256*2**20,resources=g.stats(),**x.BASE))
    print('registration sealed',x.sha(t.PRE),len(files),synthetic)
if __name__=='__main__':
    with x.locked(),(x.RUNS.parent/'.stage_native_exclusive.lock').open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not t.O.exists() and not t.PRE.exists()
        try:register(x.Guard())
        except BaseException:
            x.write(x.DOC/('T1130_PRECHECK_FAILED_'+str(time.time_ns())+'.json'),dict(trace=traceback.format_exc(),**x.identity(),**x.BASE))
            raise

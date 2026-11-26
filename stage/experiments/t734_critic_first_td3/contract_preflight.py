"""Additional zero-update contracts; never repeat consumed optimizer preflight."""
from pathlib import Path
import sys,importlib.util,time,copy,subprocess
HERE=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('t734_contract_controller',HERE/'run.py');C=importlib.util.module_from_spec(s);s.loader.exec_module(C)
import learner as L
import acquisition_native as RN

def main():
 C.old_stopped();p=C.read(C.OUT/'prepared.json');assert C.read(C.DOC/'PREFLIGHT.json')['state']=='PASS';assert C.read(C.ROOT/'stage/docs/day_20261126/t732/CLOCK_CONTRACT.json')['state']=='PASS'
 assert (HERE/'receive_guard.py').read_bytes()==(C.ROOT/'stage/experiments/t729_remaining_after_partition/receive_guard.py').read_bytes()
 r=p['shared_first_round_rows'][0];a=RN.Base.C.E.N.S.arrays(r['path']);x=L.Replay();y=L.Replay();x.append(a,r,p);y.append(a,r,p);assert x.phash()==y.phash() and x.total==len(a['states']) and x.arrays['discount'][x.position-1]==0
 bad=dict(r,administrative_censor=True)
 try:y.append(a,bad,p)
 except AssertionError:pass
 else:raise AssertionError('Administrative censor admitted')
 bad=copy.deepcopy(a);bad['actions'][0,0]=L.np.float32(.123456)
 try:RN.inspect(p,bad,r)
 except AssertionError:pass
 else:raise AssertionError('Corrupt executed action accepted')
 # A single terminal is forbidden before the last transition.
 bad=copy.deepcopy(a);bad['end_flags'][0,0]=1
 try:y.append(bad,r,p)
 except AssertionError:pass
 else:raise AssertionError('Early terminal admitted')
 # Independent boundary masks: goal/contact/timeout at the cap have zero bootstrap.
 for flag in [(1,0,0),(0,1,0),(0,0,1)]:
  b=copy.deepcopy(a);b['end_flags'][-1]=flag;buf=L.Replay();buf.append(b,r,p);assert buf.arrays['discount'][buf.position-1]==0
 folder=C.OUT/'helper_preflight';folder.mkdir();(C.DOC/'helper_preflight').mkdir();C.save(folder/'protocol.json',dict(absolute_all_stop=time.time()+2));C.save(folder/'status.json',dict(child_pid=None))
 cmd=['systemd-run','--user','--unit=stage-t734-helper-test','--collect','--wait','--pipe','--property=Type=exec','--property=AllowedCPUs=8 9 10 11 12 13 14 15','--property=CPUQuota=100%','--property=Nice=19','--property=MemoryMax=128M','--property=MemorySwapMax=0','--property=RuntimeMaxSec=10',f'--property=WorkingDirectory={C.ROOT}','/usr/bin/python3',str(HERE/'run.py'),'helper','preflight']
 z=subprocess.run(cmd,capture_output=True,text=True);assert z.returncode==0,z.stderr
 C.save(C.DOC/'CONTRACT_PREFLIGHT.json',dict(state='PASS',real_resource_helper=True,replay_rebuild_digest_exact=True,admin_censor_rejected=True,early_terminal_rejected=True,all_finite_terminal_bootstrap_zero=True,corrupt_action_rejected=True,receiver_equals_verified_redgreen_source=True,clock119_is_not_remaining_clock=True,remaining_clock112_verified=True,new_optimizer=0,new_native=0))
 print('T734_CONTRACT_PASS',flush=True)
if __name__=='__main__':main()

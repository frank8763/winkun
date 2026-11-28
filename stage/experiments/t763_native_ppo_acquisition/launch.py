"""One registered launch; local source commit required, no scientific retry."""
import os
import subprocess
import sys
import time
import t763_common as C

def main():
    os.sched_setaffinity(0, {15})
    assert time.time() < C.read(C.DOC/'AUTHORIZATION.json')['preparation_stop']
    assert C.read(C.DOC/'REGISTERED.json')['state'] == 'REGISTERED_NOT_LAUNCHED'
    assert C.read(C.DOC/'PREFLIGHT.json')['state'] == 'PASS'
    assert not (C.OUT/'launch.json').exists() and not (C.OUT/'DRIVER_STARTED.json').exists()
    C.guard(full=True)
    commit = subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip()
    assert commit == sys.argv[1]
    paths = ['stage/experiments/t763_native_ppo_acquisition',
             'stage/experiments/weekend_20261127_29_restart/monday_deadline.py',
             'stage/docs/weekend_20261127_29/t763',
             'stage/docs/weekend_20261127_29/extension_until_monday',
             'stage/docs/weekend_20261127_29/REGISTERED_UNITS.json']
    assert not subprocess.check_output(['git','diff','HEAD','--',*paths], text=True)
    p = C.read(C.HERE/'protocol.json')
    unit = 'stage-t763.service'
    state = subprocess.check_output(['systemctl','--user','show',unit,'-p','MainPID','-p','ActiveState'], text=True)
    assert 'MainPID=0' in state and 'ActiveState=inactive' in state
    seconds = int(p['absolute_all_stop']-time.time())
    assert seconds > 23000
    argv = ['systemd-run','--user','--collect','--unit='+unit,
            '--property=Type=exec','--property=AllowedCPUs=8-15',
            '--property=CPUQuota=800%','--property=CPUWeight=10','--property=Nice=19',
            '--property=MemoryMax=8G','--property=MemorySwapMax=0',
            '--property=KillMode=control-group','--property=TimeoutStopSec=5',
            '--property=RuntimeMaxSec='+str(seconds),
            '--property=WorkingDirectory='+str(C.ROOT),
            '--property=StandardOutput=append:'+str(C.OUT/'driver.log'),
            '--property=StandardError=inherit','--setenv=CUDA_VISIBLE_DEVICES=',
            '--setenv=OMP_NUM_THREADS=1','--setenv=OPENBLAS_NUM_THREADS=1',
            str(C.ROOT/'run_stage.sh'),str(C.HERE/'run.py'),'driver']
    C.save(C.OUT/'launch.json',dict(epoch=time.time(),unit=unit,argv=argv,
        commit=commit,tree=subprocess.check_output(['git','rev-parse','HEAD^{tree}'],text=True).strip(),
        remote='DEFERRED',transport=0,protocol_sha256=C.sha(C.HERE/'protocol.json'),
        input_manifest_sha256=C.sha(C.HERE/'inputs.json')))
    subprocess.run(argv,check=True)
    print(subprocess.check_output(['systemctl','--user','show',unit,'-p','MainPID','-p','ActiveState','-p','ControlGroup'],text=True))

if __name__ == '__main__':
    main()

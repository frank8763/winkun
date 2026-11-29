"""Require an exact pushed source commit for the single registered main run."""
import os
import subprocess
import sys
import time
import t765_common as C


def main():
    os.sched_setaffinity(0, {15})
    C.guard(full=True)
    assert time.time() < C.read(C.DOC / 'AUTHORIZATION.json')['preparation_stop']
    assert C.read(C.DOC / 'REGISTERED.json')['state'] == 'REGISTERED_NOT_LAUNCHED'
    assert not (C.OUT / 'launch.json').exists() and not (C.OUT / 'DRIVER_STARTED.json').exists()
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    assert commit == sys.argv[1]
    remote = subprocess.check_output(['git', 'ls-remote', '--exit-code', 'origin', 'refs/heads/main'], text=True).split()[0]
    assert remote == commit
    paths = [str(C.HERE.relative_to(C.ROOT)), str(C.DOC.relative_to(C.ROOT))]
    assert not subprocess.check_output(['git', 'diff', 'HEAD', '--', *paths], text=True)
    state = subprocess.check_output(
        ['systemctl', '--user', 'show', 'stage-t765.service', '-pMainPID', '-pActiveState'], text=True)
    assert 'MainPID=0' in state and 'ActiveState=inactive' in state
    protocol = C.read(C.HERE / 'protocol.json')
    assert time.time()+5700+60 < protocol['absolute_learning_stop']
    seconds = int(protocol['absolute_all_stop']-time.time())
    argv = ['systemd-run', '--user', '--collect', '--unit=stage-t765.service',
            '--property=Type=exec', '--property=AllowedCPUs=8-15', '--property=CPUQuota=800%',
            '--property=CPUWeight=10', '--property=Nice=19', '--property=MemoryMax=8G',
            '--property=MemorySwapMax=0', '--property=KillMode=control-group',
            '--property=TimeoutStopSec=5', '--property=RuntimeMaxSec='+str(seconds),
            '--property=WorkingDirectory='+str(C.ROOT),
            '--property=StandardOutput=append:'+str(C.OUT / 'driver.log'),
            '--property=StandardError=inherit', '--setenv=CUDA_VISIBLE_DEVICES=',
            '--setenv=OMP_NUM_THREADS=1', '--setenv=OPENBLAS_NUM_THREADS=1',
            str(C.ROOT / 'run_stage.sh'), str(C.HERE / 'run.py'), 'driver']
    C.save(C.OUT / 'launch.json', dict(
        epoch=time.time(), unit='stage-t765.service', argv=argv, commit=commit,
        source_remote_lsremote_verified=True, protocol_sha256=C.sha(C.HERE / 'protocol.json'),
        input_manifest_sha256=C.sha(C.HERE / 'inputs.json')))
    subprocess.run(argv, check=True)


if __name__ == '__main__':
    main()

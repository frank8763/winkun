"""Dispatch one pre-registered unit, enforce its allowance and record real exit."""
import argparse
import subprocess
import time
from pathlib import Path

import t772_common as C

CAPS=C.CAPS


def show(unit):
    keys=['Id','MainPID','ActiveState','Result','InvocationID','ExecMainStatus','ExecMainStartTimestampMonotonic',
          'ExecMainExitTimestampMonotonic','AllowedCPUs','MemoryMax','MemorySwapMax','RuntimeMaxUSec']
    text=subprocess.check_output(['systemctl','--user','show',unit,*['-p'+k for k in keys]],text=True)
    return dict(line.split('=',1) for line in text.splitlines() if '=' in line)


def action(mode):
    a=C.read(C.DOC/'AUTHORIZATION.json')
    C.exited(a['prior_units'])
    C.exited([unit for key,unit in a['units'].items() if key!=mode])
    reg=C.read(C.DOC/'REGISTERED.json')
    assert reg['authorization_sha256']==C.sha(C.DOC/'AUTHORIZATION.json')
    assert not (C.DOC/f'ACTUAL_{mode.upper()}_LAUNCH.json').exists()
    start=time.time()
    latest=a['phase_latest_stop'][mode]
    end=min(start+CAPS[mode],latest)
    seconds=CAPS[mode]
    if mode=='preflight':
        attempt=C.DOC/'preflight_attempt_001/ACTUAL_PREFLIGHT_EXIT.json'
        if attempt.exists():
            seconds-=int(C.read(attempt)['wall_launch_to_confirmed_exit_s'])+1
            end=min(start+seconds,latest)
    assert end-start>=seconds-0.25
    unit=a['units'][mode]
    log=C.DOC/f'{mode}.log'
    cpu='8,9,15' if mode in ('preflight','main') else '15'
    command=['systemd-run','--user','--quiet','--unit='+unit,'-p','Type=exec',
             '-p','CPUAffinity='+cpu,'-p','AllowedCPUs='+cpu,'-p','CPUQuota=800%',
             '-p','CPUWeight=10','-p','Nice=19','-p','MemoryMax='+('512M' if mode=='sync' else '8G'),
             '-p','MemorySwapMax=0','-p',f'RuntimeMaxSec={seconds}','-p','TimeoutStopSec=1',
             '-p','KillMode=control-group','-p',f'StandardOutput=append:{log}',
             '-p',f'StandardError=append:{log}','--setenv=CUDA_VISIBLE_DEVICES=',
             f'--setenv=T772_ACTION_STOP={end}']
    if mode=='sync':
        C.save(C.DOC/'evidence_sync/AUTHORIZATION.json',dict(epoch=start,transport_stop=end,
               maximum_seconds=120,unit=unit,new_science=0,originals_deleted=0))
        command+=['/usr/bin/python3',str(C.HERE/'transport.py')]
    else:
        command += [str(C.ROOT/'run_stage.sh'),str(C.HERE/'run.py'),mode]
    before=time.monotonic()
    subprocess.run(command,check=True)
    launched=show(unit)
    if launched['MainPID']!='0':
        proc=Path('/proc',launched['MainPID'])
        try:
            launched['startticks']=(proc/'stat').read_text().split()[21]
            launched['cgroup']=(proc/'cgroup').read_text().strip()
        except FileNotFoundError:
            pass
    C.save(C.DOC/f'ACTUAL_{mode.upper()}_LAUNCH.json',
           dict(launched,epoch=start,action_stop=end,maximum_seconds=CAPS[mode]))
    if mode=='preflight':
        attempt=C.DOC/'preflight_attempt_001/ACTUAL_PREFLIGHT_EXIT.json'
        if attempt.exists():
            seconds-=int(C.read(attempt)['wall_launch_to_confirmed_exit_s'])+1
            end=min(start+seconds,latest)
    while True:
        state=show(unit)
        if state['MainPID']=='0' and state['ActiveState'] in ('inactive','failed'):
            break
        if time.time()>end+2:
            if state['InvocationID']==launched['InvocationID'] and state['MainPID']==launched['MainPID']:
                subprocess.run(['systemctl','--user','stop',unit],check=True)
            raise TimeoutError(mode)
        time.sleep(.2)
    result=dict(state,wall_launch_to_confirmed_exit_s=time.monotonic()-before,epoch=time.time())
    C.save(C.DOC/f'ACTUAL_{mode.upper()}_EXIT.json',result)
    print(result,flush=True)
    assert state['Result']=='success', result


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=CAPS)
    action(parser.parse_args().mode)

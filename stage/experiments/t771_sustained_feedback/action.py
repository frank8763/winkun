"""Dispatch one pre-registered unit, enforce its allowance and record real exit."""
import argparse
import math
import os
import subprocess
import time
from pathlib import Path

import t771_common as C

CAPS={'preflight':28,'main':240,'audit':20,'sync':120}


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
    latest=dict(preflight=a['preflight_latest_stop'],main=a['absolute_native_stop'],
                audit=a['absolute_all_stop'],sync=a['absolute_all_stop'])[mode]
    end=min(start+CAPS[mode],latest)
    assert end-start>=CAPS[mode]-1, ('insufficient phase window',mode)
    seconds=int(end-start)
    unit=a['units'][mode]
    log=C.DOC/f'{mode}.log'
    cpu='8,9,15' if mode in ('preflight','main') else '15'
    command=['systemd-run','--user','--quiet','--unit='+unit,'-p','Type=exec',
             '-p','CPUAffinity='+cpu,'-p','AllowedCPUs='+cpu,'-p','CPUQuota=800%',
             '-p','CPUWeight=10','-p','Nice=19','-p','MemoryMax='+('512M' if mode=='sync' else '8G'),
             '-p','MemorySwapMax=0','-p',f'RuntimeMaxSec={seconds}','-p','TimeoutStopSec=1',
             '-p','KillMode=control-group','-p',f'StandardOutput=append:{log}',
             '-p',f'StandardError=append:{log}','--setenv=CUDA_VISIBLE_DEVICES=',
             f'--setenv=T771_ACTION_STOP={end}']
    if mode=='sync':
        C.save(C.DOC/'evidence_sync/AUTHORIZATION.json',dict(epoch=start,transport_stop=end,
               maximum_seconds=120,unit=unit,new_science=0,originals_deleted=0))
        command+=['/usr/bin/python3',str(C.HERE/'transport.py')]
    else:
        command += [str(C.ROOT/'run_stage.sh'),str(C.HERE/'t771_run.py'),mode]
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

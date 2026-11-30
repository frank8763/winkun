"""New daytime root controls. Never edits or restarts historical services."""
import argparse
import os
import subprocess
import sys
import time
import traceback
from run import ROOT, DOC, OUT, HERE, read, save_new, service_state
RECEIPTS = DOC / 'execution_after_import_fix'


def stop_owned(a):
    # Exact new unit names only, always validate invocation when one was saved.
    for key in ['main', 'audit', 'transport']:
        unit = a['units'][key]
        state = service_state(unit)
        if state['MainPID'] == '0':
            continue
        record = RECEIPTS / f'ACTUAL_{key.upper()}_LAUNCH.json'
        assert record.exists(), ('Unknown invocation; refuse to touch', unit)
        assert read(record)['InvocationID'] == state['InvocationID']
        subprocess.run(['systemctl','--user','stop',unit],check=True)


def driver():
    a = read(DOC / 'AUTHORIZATION.json')
    children = []
    try:
        assert read(DOC / 'PREFLIGHT_AFTER_AFFINITY_FIX.json')['state'] == 'PASS'
        assert read(DOC / 'REGISTERED.json')['state'] == 'REGISTERED'
        for mode in ['main','audit']:
            if mode == 'audit' and not any((OUT / name).exists() for name in ['main_summary.json','main_failure.json']):
                raise AssertionError('No scientific record to independently audit')
            assert time.time() < a['absolute_learning_stop']
            unit = a['units'][mode]
            seconds = a['main_seconds'] if mode == 'main' else a['audit_seconds']
            assert time.time() + seconds < a['absolute_learning_stop']
            log = OUT / f'{mode}.log'
            cmd = ['systemd-run','--user','--quiet','--unit='+unit,
                   '-p','Type=exec','-p','CPUAffinity=15','-p','AllowedCPUs=15',
                   '-p','CPUQuota=100%','-p','CPUWeight=10','-p','Nice=19',
                   '-p','MemoryMax=8G','-p','MemorySwapMax=0',
                   '-p',f'RuntimeMaxSec={seconds}','-p','TimeoutStopSec=5',
                   '-p','KillMode=control-group','-p',f'StandardOutput=append:{log}',
                   '-p',f'StandardError=append:{log}','--setenv=CUDA_VISIBLE_DEVICES=',
                   str(ROOT/'run_stage.sh'),str(HERE/'run.py'),mode,
                   '--authorization',str(DOC/'AUTHORIZATION.json')]
            start = time.monotonic(); subprocess.run(cmd,check=True)
            state = service_state(unit)
            if state['MainPID'] != '0':
                state.update(startticks=__import__('pathlib').Path('/proc',state['MainPID'],'stat').read_text().split()[21])
            state.update(epoch=time.time(), action=mode)
            save_new(RECEIPTS / f'ACTUAL_{mode.upper()}_LAUNCH.json',state)
            while True:
                state = service_state(unit)
                if state['MainPID'] == '0' and state['ActiveState'] in ('inactive','failed'):
                    break
                assert time.time() < a['absolute_all_stop']
                time.sleep(2)
            child = dict(mode=mode,elapsed_seconds=time.monotonic()-start,actual_final=state)
            children.append(child)
            save_new(RECEIPTS / f'ACTUAL_{mode.upper()}_EXIT.json',child)
        save_new(RECEIPTS / 'DRIVER_DONE.json',dict(state='COMPLETE_ACTIONS_EXITED',children=children,epoch=time.time()))
    except BaseException:
        save_new(RECEIPTS / 'DRIVER_FAILURE.json',dict(state='FAILED_NO_RETRY',children=children,error=traceback.format_exc(),epoch=time.time()))
        stop_owned(a)
        raise


def deadline():
    a = read(DOC / 'AUTHORIZATION.json')
    while time.time() < a['absolute_all_stop']:
        time.sleep(min(10,a['absolute_all_stop']-time.time()))
    stop_owned(a)
    save_new(RECEIPTS / 'DEADLINE_REACHED.json',dict(epoch=time.time(),exact_owned_units_stopped=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['driver','deadline'])
    arg = parser.parse_args()
    {'driver':driver,'deadline':deadline}[arg.mode]()

"""Launch the two locked, read-only-input offline branches in one bounded slice."""
from pathlib import Path
import json,subprocess,time
import t781_common as C

KEYS=['Id','MainPID','ActiveState','Result','InvocationID','ExecMainStatus','ExecMainStartTimestampMonotonic','ExecMainExitTimestampMonotonic','AllowedCPUs','Nice','MemoryMax','MemorySwapMax','RuntimeMaxUSec','CPUUsageNSec']

def show(unit):
    raw=subprocess.check_output(['systemctl','--user','show',unit,*['-p'+x for x in KEYS]],text=True)
    return dict(line.split('=',1) for line in raw.splitlines() if '=' in line)

def main():
    a=C.read(C.DOC/'AUTHORIZATION.json')
    C.exited(a['prior_units'])
    C.exited(list(a['units'].values()))
    C.verify_inputs(); C.resources_and_space()
    assert not (C.DOC/'ACTUAL_PAIR_LAUNCH.json').exists()
    subprocess.run(['systemctl','--user','set-property','stageovernight.slice','AllowedCPUs=8-15','CPUQuota=800%','MemoryMax=8G','MemorySwapMax=0'],check=True)
    receipts={}
    for mode,cpu in [('main',8),('audit',9)]:
        end=min(time.time()+C.CAPS[mode],C.read(C.DOC/'REPAIR.json')['fixed_pair_stop'])
        assert end-time.time()>100
        command=['systemd-run','--user','--quiet','--unit='+a['units'][mode].replace('.service','-repaired.service'),
            '-p','Type=exec','-p','Slice=stageovernight.slice','-p','AllowedCPUs='+str(cpu),
            '-p','CPUAffinity='+str(cpu),'-p','CPUQuota=100%','-p','Nice=19',
            '-p','MemoryMax=4G','-p','MemorySwapMax=0','-p',f'RuntimeMaxSec={end-time.time()}',
            '-p','TimeoutStopSec=2','-p','KillMode=control-group',
            '-p',f'StandardOutput=append:{C.DOC/(mode+".log")}',
            '-p',f'StandardError=append:{C.DOC/(mode+".log")}',
            '--setenv=CUDA_VISIBLE_DEVICES=',f'--setenv=T781_ACTION_STOP={end}',
            str(C.ROOT/'run_stage.sh'),str(C.HERE/'run.py'),mode]
        before=time.time()
        subprocess.run(command,check=True)
        state=show(a['units'][mode].replace('.service','-repaired.service')); pid=state['MainPID']
        assert pid!='0'
        proc=Path('/proc',pid)
        state.update(epoch=before,action_stop=end,startticks=(proc/'stat').read_text().split()[21],cgroup=(proc/'cgroup').read_text())
        receipts[mode]=state
        C.save(C.DOC/f'ACTUAL_{mode.upper()}_LAUNCH.json',state)
    C.save(C.DOC/'ACTUAL_PAIR_LAUNCH.json',dict(epoch=time.time(),branches=receipts,aggregate_memory_bytes=8*2**30))
    print(json.dumps(receipts),flush=True)

if __name__=='__main__': main()

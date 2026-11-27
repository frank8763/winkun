"""One helper-interpreter fix; only unconsumed original T753 role actions.

Original FAILED/protocol/error/raw remain immutable. Scientific geometry is
the exact original source module, with unchanged inputs and absolute stops.
"""
from pathlib import Path
import importlib.util, json, os, subprocess, sys, time
ROOT=Path(__file__).resolve().parents[3]; HERE=Path(__file__).resolve().parent
ORIGINAL=ROOT/'stage/experiments/t753_protected_option_initiation'
OLDOUT=ROOT/'stage/runs/t753_protected_option_initiation'
OLDDOC=ROOT/'stage/docs/weekend_20261127_29/t753'
OUT=ROOT/'stage/runs/t753_unexecuted_helper_recovery'
DOC=OLDDOC/'unexecuted_helper_recovery'
UNIT='stage-t753-unexecuted.service'
s=importlib.util.spec_from_file_location('t753_original_geometry_controller_immutable',ORIGINAL/'run.py')
C=importlib.util.module_from_spec(s); s.loader.exec_module(C)
C.OUT,C.DOC,C.HERE,C.UNIT=OUT,DOC,HERE,UNIT
read,save,sha=C.read,C.save,C.sha
REAL_POPEN=subprocess.Popen
REAL_SAVE=C.save


def save_account(path,value):
    if Path(path)==OUT/'LEDGER.json':
        value['totals']['science_seconds']-=600
        value['totals']['preparation_upper_once']=0
        value['totals']['preparation_charged_only_in_original_root']=600
        value['original_root_unchanged']=str(OLDOUT)
    return REAL_SAVE(path,value)
C.save=save_account


def fixed_helper_interpreter(cmd,*args,**kwargs):
    if cmd==['/usr/bin/python3',str(HERE/'run.py'),'helper']:
        cmd=[sys.executable,str(HERE/'run.py'),'helper']
    return REAL_POPEN(cmd,*args,**kwargs)


def old_exit():
    C.previous()
    for unit in ['stage-t753.service','stage-t753-offline-finalizer.service','stage-t753-preflight-finish.service']:
        C.unit_stopped(unit)
    for f in [OLDOUT/'DRIVER_STARTED.json',OLDDOC/'FINALIZER_STARTED.json']:
        assert not Path('/proc',str(read(f)['pid'])).exists()
    old=read(OLDOUT/'SEALED.json')
    assert old['state']=='FAILED' and old['helper_stopped'] and old['all_scientific_processes_stopped']
    assert not (OLDOUT/'construction_calls.jsonl').exists(),'No consumed scientific role may be repeated'
    assert all(not Path('/proc',str(pid)).exists() for pid in old['scientific_pids'])


def register():
    old_exit(); C.unit_stopped(UNIT); C.unit_stopped('stage-t753-unexecuted-offline-finalizer.service')
    assert not OUT.exists() and not (HERE/'protocol.json').exists()
    original=C.read(OLDOUT/'protocol.json')
    assert time.time()+original['main_seconds']+original['audit_seconds']+120<original['absolute_learning_stop']
    assert read(DOC/'HELPER_IMPORT_GREEN.json')['state']=='GREEN_ACTUAL_HELPER'
    OUT.mkdir()
    p=dict(original);p.update(out=str(OUT),engineering_continuation=True,original_failed_root=str(OLDOUT),
        original_protocol_sha256=sha(OLDOUT/'protocol.json'),only_unconsumed_roles=['live','shadow','independent'],
        max_bytes=original['max_bytes']-C.used(OLDOUT),preparation_charged_in_original=True,
        registration_epoch=time.time())
    inputs={f:h for f,h,size,stamp in read(original['_input_manifest']['path'])}
    for folder in [OLDOUT,ORIGINAL]:
        inputs.update({str(f):sha(f) for f in folder.rglob('*') if f.is_file()})
    for name in ['FINALIZER_STARTED.json','FINALIZER_FAILURE.json','HELPER_IMPORT_RED.json']:
        inputs[str(OLDDOC/name)]=sha(OLDDOC/name)
    inputs.update({str(f):sha(f) for f in HERE.glob('*.py')})
    inputs.update({str(f):sha(f) for f in DOC.glob('*') if f.is_file()})
    entries=[[f,h,Path(f).stat().st_size,Path(f).stat().st_mtime_ns] for f,h in sorted(inputs.items())]
    save(HERE/'inputs.json',entries);p['_input_manifest']=dict(path=str(HERE/'inputs.json'),sha256=sha(HERE/'inputs.json'))
    blob=json.dumps(p,separators=(',',':'))+'\n';(HERE/'protocol.json').write_text(blob);(OUT/'protocol.json').write_text(blob)
    C.verify(p,True)
    save(DOC/'REGISTERED.json',dict(state='REGISTERED_UNEXECUTED_ENGINEERING_CONTINUATION',inputs=len(entries),
        original_FAILED_unchanged=True,absolute_learning_stop=p['absolute_learning_stop'],absolute_all_stop=p['absolute_all_stop'],new_native=0,new_optimizer=0))
    print('T753_UNEXECUTED_CONTINUATION_REGISTERED',len(entries),flush=True)


def launch():
    old_exit();C.unit_stopped(UNIT);p=C.protocol();C.verify(p,True)
    assert not (OUT/'launch.json').exists()
    assert time.time()+p['main_seconds']+p['audit_seconds']+60<p['absolute_learning_stop']
    source=read(DOC/'LOCAL_SOURCE_SNAPSHOT.json')
    assert source['root_tree']==subprocess.check_output(['git','rev-parse','HEAD^{tree}'],text=True).strip()
    cmd=['systemd-run','--user','--collect','--unit=stage-t753-unexecuted','--slice=stage-weekend-20261127.slice',
        '--property=Type=exec','--property=CPUQuota=100%','--property=AllowedCPUs=15','--property=Nice=19',
        '--property=MemoryMax=8G','--property=MemorySwapMax=0','--property=KillMode=control-group','--property=TimeoutStopSec=5',
        f'--property=RuntimeMaxSec={int(p["absolute_all_stop"]-time.time()-3)}',f'--property=WorkingDirectory={ROOT}',
        f'--property=StandardOutput=append:{OUT}/driver.log','--property=StandardError=inherit','--setenv=CUDA_VISIBLE_DEVICES=',
        str(ROOT/'run_stage.sh'),str(HERE/'run.py'),'driver']
    r=subprocess.run(cmd,capture_output=True,text=True);assert r.returncode==0,r.stderr
    save(OUT/'launch.json',dict(epoch=time.time(),unit=UNIT,local_commit=source['local_commit'],remote='DEFERRED'))


def helper_test():
    # Same helper path/interpreter/cgroup as science; no scientific construction.
    C.OUT=DOC/'helper_probe'; C.DOC=DOC/'helper_probe'; C.UNIT='stage-t753-unexecuted-helper-test.service'
    C.helper()


if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='import_probe': print('T753_HELPER_DISPATCH_IMPORT_GREEN',sys.executable)
    elif mode=='helper_test':helper_test()
    elif mode=='role': C.role(sys.argv[2])
    elif mode=='driver':
        subprocess.Popen=fixed_helper_interpreter
        C.driver()
    elif mode=='helper':C.helper()
    elif mode=='register':register()
    elif mode=='launch':launch()
    else:raise ValueError(mode)

"""Fail-closed handoff from T905 to a single author reference run."""
import os,sys,time,subprocess,hashlib
from pathlib import Path
import t905_panel as t

def unit():
    data=subprocess.check_output(['systemctl','--user','show','stage-t905-night.service','-p','MainPID','-p','ActiveState','-p','Result','-p','InvocationID'],text=True)
    return dict(s.split('=',1) for s in data.strip().splitlines())

def main():
    assert __debug__
    here=Path(__file__).resolve().parent
    code={here/f:t.fixed.sha(here/f) for f in ('t905_report.py','t906_author.py')}
    assert code==dict(zip(code,sys.argv[2:],strict=True))
    deadline=time.monotonic()+10800
    while True:
        u=unit()
        if u['ActiveState']=='active':
            assert u['InvocationID']==sys.argv[1] and time.monotonic()<deadline
            time.sleep(6)
            continue
        assert u['ActiveState']=='inactive' and u['Result']=='success' and u['MainPID']=='0',u
        break
    assert all(t.read(t.base.BASE/n/'PROGRESS.json')['state']=='COMPLETE' for n in t.NAMES)
    for name,role in [('t905_report.py',None),*(('t906_author.py',mode) for mode in ('register','first','cold','collect','audit'))]:
        f=here/name
        assert t.fixed.sha(f)==code[f]
        t.guard()
        print('begin',name,role,flush=True)
        subprocess.run([sys.executable,'-B',str(f)]+([role] if role else []),check=True,timeout=315)
        print('passed',name,role,flush=True)

if __name__=='__main__':main()

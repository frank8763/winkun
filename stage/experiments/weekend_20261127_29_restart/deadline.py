"""Independent restarted-weekend hard stop. Standard library/metadata only."""
from pathlib import Path
import json,os,subprocess,time
ROOT=Path(__file__).resolve().parents[3]
WEEK=ROOT/'stage/docs/weekend_20261127_29';DOC=WEEK/'restart_until_sunday'

def read(p):return json.loads(Path(p).read_text())
def save(p,v):
    p=Path(p);q=Path(str(p)+'.writing');q.write_text(json.dumps(v,indent=2)+'\n');q.replace(p)
def props(unit):
    return subprocess.check_output(['systemctl','--user','show',unit,'-p','MainPID','-p','ActiveState'],text=True)
def stop(unit):
    assert unit.startswith('stage-') and unit.endswith('.service')
    r=subprocess.run(['systemctl','--user','stop',unit],capture_output=True,text=True,timeout=15)
    v=props(unit);return dict(unit=unit,returncode=r.returncode,status=v,stopped='MainPID=0' in v)

def main():
    p=read(DOC/'AUTHORIZATION.json');save(DOC/'WATCHDOG_STARTED.json',dict(pid=os.getpid(),epoch=time.time(),all_stop=p['all_stop']))
    done=set()
    while time.time()<p['all_stop']:
        if (DOC/'USER_STOP.json').exists():break
        # Every future learning/native owner must register its complete scope
        # and phase here before launch, in addition to its own RuntimeMaxSec.
        scopes=read(DOC/'SCIENTIFIC_OWNER_PHASES.json')['owners'];now=time.time()
        for unit,phase in scopes.items():
            cutoff=p['learning_stop'] if phase=='learning' else p['native_stop'] if phase=='native' else p['all_stop']
            if now>=cutoff and unit not in done:
                result=stop(unit);save(DOC/('STOP_'+unit+'.json'),result);done.add(unit)
        time.sleep(min(10,max(.01,p['all_stop']-time.time())))
    units=read(WEEK/'REGISTERED_UNITS.json')['units']
    controls=read(DOC/'CONTROL_UNITS.json')['units']
    results=[stop(u) for u in units]
    results.extend(stop(u) for u in controls if u!='stage-weekend-restart-deadline.service')
    save(DOC/'WATCHDOG_DONE.json',dict(epoch=time.time(),results=results,all_stopped=all(v['stopped'] for v in results),
        no_new_native=0,no_new_learning=0))

if __name__=='__main__':main()

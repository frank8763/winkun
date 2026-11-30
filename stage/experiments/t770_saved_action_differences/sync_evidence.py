"""Only new saved-analysis originals; inherited bounded RAM/readback transport."""
from pathlib import Path
import importlib.util,json,subprocess,time,traceback
ROOT=Path(__file__).resolve().parents[3];DOC=ROOT/'stage/docs/day_20261130/t770';OUT=ROOT/'stage/runs/t770_saved_action_differences'
def read(p):return json.loads(p.read_text())
def main():
    spec=importlib.util.spec_from_file_location('t770_backup',ROOT/'stage/experiments/completed_run_sync/sync.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);m.DOC=DOC/'evidence_sync';m.TAG='stage-t770-saved-action-differences-2026-11-30'
    def guard():
        a=read(DOC/'AUTHORIZATION.json');assert time.time()<min(a['absolute_all_stop'],read(m.DOC/'AUTHORIZATION.json')['transport_stop'])
        units=a['exited_previous_units']+[a['units']['main'],a['units']['audit']]
        text=subprocess.check_output(['systemctl','--user','show',*units,'-pMainPID','-pActiveState'],text=True)
        assert text.count('MainPID=0')==len(units) and text.count('ActiveState=inactive')+text.count('ActiveState=failed')==len(units)
    def inventory():
        guard();files=[]
        for p in sorted(OUT.rglob('*')):
            if p.is_file() and not p.is_symlink():
                s=p.stat();files.append(dict(path=str(p.relative_to(ROOT)),bytes=s.st_size,mtime_ns=s.st_mtime_ns,sha256=m.file_sha(p),prior_verified=False))
        m.save(m.DOC/'INVENTORY.json',dict(epoch=time.time(),files=files,originals_deleted=0,scope='New T770 saved-analysis outputs only'))
        return files
    m.guard=guard;m.inventory=inventory;request=m.request
    def retry(method,url,*args,**kwargs):
        for attempt in range(3 if method=='GET' else 1):
            guard()
            try:return request(method,url,*args,**kwargs)
            except (OSError,TimeoutError):
                if method!='GET' or attempt==2:raise
                time.sleep(1+attempt)
    m.request=retry
    try:m.main()
    except BaseException:
        m.save(m.DOC/'FAILURE.json',dict(epoch=time.time(),error=traceback.format_exc(),originals_deleted=0,partial_assets_preserved=True,original_stop=read(m.DOC/'AUTHORIZATION.json')['transport_stop']))
        raise
if __name__=='__main__':main()

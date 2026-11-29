"""New T764 evidence only. Never resumes the expired historical backup action."""
from pathlib import Path
import importlib.util
import json
import os
import subprocess
import time
import traceback

ROOT=Path(__file__).resolve().parents[3]
DOC=ROOT/'stage/docs/weekend_20261127_29/t764/evidence_sync'
WEEK=DOC.parents[1]
UNIT='stage-t764-evidence-sync.service'


def main():
    spec=importlib.util.spec_from_file_location('t764_bounded_backup_library',ROOT/'stage/experiments/completed_run_sync/sync.py')
    S=importlib.util.module_from_spec(spec);spec.loader.exec_module(S)
    assert (DOC/'AUTHORIZATION.json').exists(),'Fixed new transfer authorization required before unit launch'
    S.DOC=DOC
    S.TAG='stage-t764-correlated-ppo-2026-11-29'
    def guard():
        assert time.time()<S.read(DOC/'AUTHORIZATION.json')['transport_stop']
        assert not (WEEK/'extension_until_monday/USER_STOP.json').exists()
        units=[u for u in S.read(WEEK/'REGISTERED_UNITS.json')['units'] if u!=UNIT]
        result=subprocess.check_output(['systemctl','--user','show',*units,'-pMainPID','-pActiveState'],text=True)
        assert result.count('MainPID=0')==len(units)
        assert result.count('ActiveState=inactive')+result.count('ActiveState=failed')==len(units)
    S.guard=guard
    def inventory():
        guard();rows=[]
        for folder in [ROOT/'stage/runs/t764_correlated_ppo',ROOT/'stage/runs/t763_collision_review_20261129']:
            for p in sorted(folder.rglob('*')):
                if not p.is_file() or p.is_symlink() or p.suffix in ['.lock','.pyc']:continue
                st=p.stat();rows.append(dict(path=str(p.relative_to(ROOT)),bytes=st.st_size,
                    mtime_ns=st.st_mtime_ns,sha256=S.file_sha(p),prior_verified=False))
        S.save(DOC/'INVENTORY.json',dict(epoch=time.time(),files=rows,originals_deleted=0,
            scope='T764 and this new saved collision analysis only; no historical remaining manifest resumed'))
        return rows
    S.inventory=inventory
    request=S.request
    def retried(method,url,*args,**kwargs):
        attempts=3 if method=='GET' else 1
        for attempt in range(attempts):
            guard()
            try:return request(method,url,*args,**kwargs)
            except (OSError,TimeoutError):
                if attempt+1==attempts:raise
                time.sleep(1+attempt)
    S.request=retried
    try:
        S.main()
    except BaseException:
        S.save(DOC/'FAILURE.json',dict(epoch=time.time(),error=traceback.format_exc(),
            original_fixed_stop=S.read(DOC/'AUTHORIZATION.json')['transport_stop'],
            originals_deleted=0,partial_assets_preserved=True,no_restart_or_stop_extension=True))
        raise


if __name__=='__main__':main()
